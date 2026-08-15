// 决策路由: /decision 决策面板, /watchlist 监控池/选股榜, /backtest 规则回测

use askama::Template;
use axum::extract::{Query, State};
use axum::response::{Html, Redirect};
use axum::Form;
use serde::Deserialize;

use crate::decision::{self, BacktestResult, Decision};
use crate::AppState;

#[derive(Template)]
#[template(path = "decision.html")]
pub struct DecisionTemplate {
    pub today: String,
    pub decisions: Vec<Decision>,
    pub free_cash: f64,
    pub initial_cash: f64,
}

#[derive(Template)]
#[template(path = "watchlist.html")]
pub struct WatchlistTemplate {
    pub today: String,
    pub decisions: Vec<Decision>,
    pub entries: Vec<WatchEntry>,
    pub ok_msg: Option<String>,
    pub err_msg: Option<String>,
}

pub struct WatchEntry {
    pub ts_code: String,
    pub name: String,
    pub added_date: String,
    pub status: String,
    pub eval_summary: String,
}

#[derive(Template)]
#[template(path = "backtest.html")]
pub struct BacktestTemplate {
    pub today: String,
    pub results: Vec<BacktestResult>,
}

#[derive(Debug, Deserialize)]
pub struct AddWatchForm {
    pub ts_code: String,
    pub status: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct RemoveWatchForm {
    pub ts_code: String,
    pub added_date: String,
}

pub async fn decision_page(State(state): State<AppState>) -> Html<String> {
    let (decisions, free_cash) = match state.db.conn.lock() {
        Ok(conn) => {
            let free = crate::ledger::open_positions(&conn)
                .map(|ps| ps.iter().map(|p| p.market_value).sum::<f64>())
                .map(|mv| (state.config.trade.initial_cash - mv).max(0.0))
                .unwrap_or(state.config.trade.initial_cash);
            (
                decision::compute_decisions(&conn, &state.config).unwrap_or_default(),
                free,
            )
        }
        Err(_) => (Vec::new(), state.config.trade.initial_cash),
    };
    let tmpl = DecisionTemplate {
        today: chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        decisions,
        free_cash,
        initial_cash: state.config.trade.initial_cash,
    };
    Html(tmpl.render().unwrap_or_else(|e| format!("模板渲染失败: {e}")))
}

pub async fn watchlist_page(
    State(state): State<AppState>,
    Query(q): Query<std::collections::HashMap<String, String>>,
) -> Html<String> {
    let (decisions, entries) = match state.db.conn.lock() {
        Ok(conn) => (
            decision::compute_decisions(&conn, &state.config).unwrap_or_default(),
            query_watch_entries(&conn).unwrap_or_default(),
        ),
        Err(_) => (Vec::new(), Vec::new()),
    };
    let tmpl = WatchlistTemplate {
        today: chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        decisions,
        entries,
        ok_msg: q.get("ok").cloned(),
        err_msg: q.get("err").cloned(),
    };
    Html(tmpl.render().unwrap_or_else(|e| format!("模板渲染失败: {e}")))
}

pub async fn add_watch(State(state): State<AppState>, Form(form): Form<AddWatchForm>) -> Redirect {
    let today = chrono::Local::now().format("%Y-%m-%d").to_string();
    let ts_code = form.ts_code.trim().to_string();
    if ts_code.is_empty() {
        return Redirect::to("/watchlist?err=标的代码不能为空");
    }
    let status = form.status.unwrap_or_else(|| "WATCH".to_string());
    let name = crate::strategy::symbol_name(&ts_code).to_string();
    let result = {
        let conn = match state.db.conn.lock() {
            Ok(c) => c,
            Err(e) => return Redirect::to(&format!("/watchlist?err={e}")),
        };
        conn.execute(
            "INSERT INTO watchlist(ts_code,name,added_date,status,eval_summary) VALUES(?,?,?,?,?)
             ON CONFLICT(ts_code,added_date) DO UPDATE SET status=excluded.status, name=excluded.name",
            rusqlite::params![ts_code, name, today, status, "手动加入"],
        )
        .map_err(|e| e.to_string())
    };
    match result {
        Ok(_) => Redirect::to(&format!("/watchlist?ok=已加入 {}", ts_code)),
        Err(e) => Redirect::to(&format!("/watchlist?err={e}")),
    }
}

pub async fn remove_watch(State(state): State<AppState>, Form(form): Form<RemoveWatchForm>) -> Redirect {
    let result = {
        let conn = match state.db.conn.lock() {
            Ok(c) => c,
            Err(e) => return Redirect::to(&format!("/watchlist?err={e}")),
        };
        conn.execute(
            "DELETE FROM watchlist WHERE ts_code=? AND added_date=?",
            rusqlite::params![form.ts_code, form.added_date],
        )
        .map_err(|e| e.to_string())
    };
    match result {
        Ok(_) => Redirect::to("/watchlist?ok=已移除"),
        Err(e) => Redirect::to(&format!("/watchlist?err={e}")),
    }
}

fn query_watch_entries(conn: &rusqlite::Connection) -> Result<Vec<WatchEntry>, String> {
    let mut stmt = conn
        .prepare(
            "SELECT ts_code, name, added_date, status, COALESCE(eval_summary,'')
             FROM watchlist ORDER BY added_date DESC, ts_code"
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map([], |r| {
            Ok(WatchEntry {
                ts_code: r.get(0)?,
                name: r.get(1)?,
                added_date: r.get(2)?,
                status: r.get(3)?,
                eval_summary: r.get(4)?,
            })
        })
        .map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r.map_err(|e| e.to_string())?);
    }
    Ok(out)
}

pub async fn backtest_page(State(state): State<AppState>) -> Html<String> {
    let results = match state.db.conn.lock() {
        Ok(conn) => decision::backtest_ma20(&conn).unwrap_or_default(),
        Err(_) => Vec::new(),
    };
    let tmpl = BacktestTemplate {
        today: chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        results,
    };
    Html(tmpl.render().unwrap_or_else(|e| format!("模板渲染失败: {e}")))
}
