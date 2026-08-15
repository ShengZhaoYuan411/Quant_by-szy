// M4 三关防线(本地版):GET 展示三关 + POST 过三关,放行则跳转 /trade
// 系统只卡关,不替人决策;所有动作最终由人在券商 App 执行。

use askama::Template;
use axum::response::{Html, IntoResponse, Redirect};
use serde::Deserialize;

use crate::AppState;
use crate::strategy::guard_rules::{cooldown_status, run_rules, RuleCheck};
use crate::strategy::latest_signal_for;
use crate::templates::{GuardTemplate, GuardView};

#[derive(Debug, Deserialize)]
pub struct GuardQuery {
    pub symbol: Option<String>,
    pub intent: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct GuardForm {
    pub ts_code: String,
    pub intent: String,
    pub counter1: Option<String>,
    pub counter2: Option<String>,
    pub counter3: Option<String>,
    pub price: Option<f64>,
    pub qty: Option<f64>,
}

fn today_string() -> String {
    chrono::Local::now().format("%Y-%m-%d").to_string()
}

fn watch_opts(conn: &rusqlite::Connection) -> Vec<(String, String)> {
    let syms = crate::strategy::watch_symbols(conn)
        .unwrap_or_else(|_| crate::strategy::WATCH_SYMBOLS.iter().map(|s| s.to_string()).collect());
    syms.iter()
        .map(|s| (s.clone(), crate::strategy::symbol_name(s)))
        .collect()
}

// 写防线日志(guard_log 表)
fn log_guard(
    conn: &rusqlite::Connection,
    ts_code: &str,
    intent: &str,
    stage: &str,
    counters: &[String],
    rules: &[RuleCheck],
    final_action: &str,
) -> Result<(), String> {
    let counter_json = serde_json::json!(counters).to_string();
    let rule_json = serde_json::json!(
        rules
            .iter()
            .map(|r| serde_json::json!({
                "name": r.name, "pass": r.pass, "block": r.block, "detail": r.detail
            }))
            .collect::<Vec<_>>()
    )
    .to_string();
    conn.execute(
        "INSERT INTO guard_log(ts_code,intent,requested_at,stage,counter_args,rule_result,final_action,created_at) \
         VALUES(?,?,datetime('now','localtime'),?,?,?,?,datetime('now','localtime'))",
        rusqlite::params![ts_code, intent, stage, counter_json, rule_json, final_action],
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

fn recent_guards(conn: &rusqlite::Connection, ts_code: &str) -> Result<Vec<GuardView>, String> {
    let mut stmt = conn
        .prepare(
            "SELECT id,intent,stage,final_action,requested_at FROM guard_log \
             WHERE ts_code=? ORDER BY id DESC LIMIT 6",
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map([ts_code], |r| {
            Ok(GuardView {
                id: r.get(0)?,
                intent: r.get(1)?,
                stage: r.get(2)?,
                action: r.get(3)?,
                requested: r.get(4)?,
            })
        })
        .map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for x in rows {
        out.push(x.map_err(|e| e.to_string())?);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn render_guard(
    state: &AppState,
    conn: &rusqlite::Connection,
    sym: &str,
    intent: &str,
    today: &str,
    price: f64,
    qty: f64,
    c1: &str,
    c2: &str,
    c3: &str,
    passed: bool,
    stage: Option<&str>,
    msg: Option<&str>,
) -> Html<String> {
    let sig = latest_signal_for(conn, sym).ok().flatten();
    let (cd_ready, cd_msg) = cooldown_status(conn, sym, today).unwrap_or((false, "冷却期判定失败".into()));
    let rules = run_rules(conn, sym, intent, price, qty, today, &state.config).unwrap_or_default();
    let guards = recent_guards(conn, sym).unwrap_or_default();
    let t = GuardTemplate {
        today: today.to_string(),
        symbol: sym.to_string(),
        intent: intent.to_string(),
        signal: sig.map(|s| s.signal).unwrap_or_else(|| "无".into()),
        cooldown_ready: cd_ready,
        cooldown_msg: cd_msg,
        rules,
        guards,
        watch_symbols: watch_opts(&conn),
        price,
        qty,
        counter1: c1.to_string(),
        counter2: c2.to_string(),
        counter3: c3.to_string(),
        passed,
        result_stage: stage.map(|s| s.to_string()),
        result_msg: msg.map(|s| s.to_string()),
    };
    Html(t.render().unwrap_or_else(|e| format!("模板渲染失败: {e}")))
}

pub async fn guard_page(
    state: axum::extract::State<AppState>,
    axum::extract::Query(q): axum::extract::Query<GuardQuery>,
) -> Html<String> {
    let today = today_string();
    let sym = q.symbol.clone().unwrap_or_else(|| "sh588000".into());
    let intent = q.intent.clone().unwrap_or_else(|| "BUY".into());
    let conn = match state.db.conn.lock() {
        Ok(c) => c,
        Err(_) => return Html("数据库锁失败".into()),
    };
    render_guard(
        &state, &conn, &sym, &intent, &today, 0.0, 0.0, "", "", "", false, None, None,
    )
}

pub async fn guard_post(
    state: axum::extract::State<AppState>,
    axum::extract::Form(f): axum::extract::Form<GuardForm>,
) -> impl IntoResponse {
    let today = today_string();
    let conn = match state.db.conn.lock() {
        Ok(c) => c,
        Err(_) => return Html::<String>("数据库锁失败".to_string()).into_response(),
    };
    let counters: Vec<String> = [f.counter1.clone(), f.counter2.clone(), f.counter3.clone()]
        .iter()
        .filter_map(|o| o.clone().filter(|s| !s.trim().is_empty()))
        .collect();
    let c1 = f.counter1.clone().unwrap_or_default();
    let c2 = f.counter2.clone().unwrap_or_default();
    let c3 = f.counter3.clone().unwrap_or_default();
    let price = f.price.unwrap_or(0.0);
    let qty = f.qty.unwrap_or(0.0);

    // 第1关 冷却期(信号生效 ≥ COOLDOWN_DAYS 个交易日)
    let (cd_ready, cd_msg) = cooldown_status(&conn, &f.ts_code, &today).unwrap_or((false, String::new()));
    if !cd_ready {
        let _ = log_guard(&conn, &f.ts_code, &f.intent, "COOLDOWN", &counters, &[], "WAIT_24H");
        return render_guard(
            &state, &conn, &f.ts_code, &f.intent, &today, price, qty, &c1, &c2, &c3,
            false, Some("COOLDOWN"),
            Some(&format!("⛔ 冷却期未过。{}", cd_msg)),
        )
        .into_response();
    }

    // 第2关 反向举证(至少 2 条)
    if counters.len() < 2 {
        let _ = log_guard(&conn, &f.ts_code, &f.intent, "COUNTER", &counters, &[], "BLOCKED");
        return render_guard(
            &state, &conn, &f.ts_code, &f.intent, &today, price, qty, &c1, &c2, &c3,
            false, Some("COUNTER"),
            Some("⛔ 反向举证不足:至少写 2 条“现在不该操作”的理由才能继续(填不出 = 情绪单)。"),
        )
        .into_response();
    }

    // 第3关 规则检查(硬规则 block 未过即拦截)
    let rules = run_rules(&conn, &f.ts_code, &f.intent, price, qty, &today, &state.config).unwrap_or_default();
    if let Some(r) = rules.iter().find(|r| r.block && !r.pass) {
        let _ = log_guard(&conn, &f.ts_code, &f.intent, "RULE", &counters, &rules, "BLOCKED");
        return render_guard(
            &state, &conn, &f.ts_code, &f.intent, &today, price, qty, &c1, &c2, &c3,
            false, Some("RULE"),
            Some(&format!("⛔ 规则检查未过:【{}】 {}", r.name, r.detail)),
        )
        .into_response();
    }

    // 三关全过 → 放行,跳转成交录入(人仍最终负责)
    let _ = log_guard(&conn, &f.ts_code, &f.intent, "PASSED", &counters, &rules, "EXECUTE");
    Redirect::to(&format!("/trade?guard=ok&symbol={}&intent={}", f.ts_code, f.intent)).into_response()
}
