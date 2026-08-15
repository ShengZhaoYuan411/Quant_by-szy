// 成交录入 + 持仓跟踪路由
// GET  /trade : 录入表单 + 当前持仓跟踪 + 最近成交
// POST /trade : 写 trade_record + 维护 position, 完成后重定向
// 支持 ?ticket=<id> 预填指令单, 提交成功后自动把指令单标记为 EXECUTED。

use askama::Template;
use axum::extract::State;
use axum::response::{Html, Redirect};
use axum::Form;
use serde::Deserialize;

use crate::ledger;
use crate::ticket;
use crate::AppState;

#[derive(Template)]
#[template(path = "trade.html")]
pub struct TradeTemplate {
    pub position: Option<ledger::PositionView>,
    pub trades: Vec<ledger::TradeRow>,
    pub initial_cash: f64,
    pub today: String,
    pub ok_msg: Option<String>,
    pub err_msg: Option<String>,
    pub prefill: Option<TradePrefill>,
}

#[derive(Debug, Clone)]
pub struct TradePrefill {
    pub ticket_id: i64,
    pub ts_code: String,
    pub side: String,
    pub price: String,
    pub qty: String,
    pub note: String,
}

#[derive(Debug, Deserialize)]
pub struct TradeForm {
    pub ts_code: String,
    pub side: String,
    pub price: String,
    pub qty: String,
    pub fee: String,
    pub trade_date: String,
    pub note: String,
    pub ticket: Option<i64>,
}

pub async fn trade_page(
    State(state): State<AppState>,
    axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Html<String> {
    let ok_msg = q.get("ok").cloned();
    let err_msg = q.get("err").cloned();
    let conn = match state.db.conn.lock() {
        Ok(c) => c,
        Err(e) => return Html(format!("数据库锁失败: {e}")),
    };
    let position = ledger::open_position(&conn).unwrap_or(None);
    let trades = ledger::recent_trades(&conn, 20).unwrap_or_default();

    let prefill = q.get("ticket").and_then(|s| s.parse::<i64>().ok()).and_then(|id| {
        ticket::get(&conn, id).ok().flatten().map(|t| TradePrefill {
            ticket_id: t.id,
            ts_code: t.ts_code,
            side: t.side,
            price: format!("{:.3}", t.price),
            qty: t.qty.to_string(),
            note: t.reason,
        })
    });

    let tmpl = TradeTemplate {
        position,
        trades,
        initial_cash: state.config.trade.initial_cash,
        today: chrono::Local::now().format("%Y-%m-%d").to_string(),
        ok_msg,
        err_msg,
        prefill,
    };
    Html(tmpl.render().unwrap_or_else(|e| format!("模板渲染失败: {e}")))
}

pub async fn trade_post(
    State(state): State<AppState>,
    Form(form): Form<TradeForm>,
) -> Redirect {
    // 解析数值
    let price: f64 = form.price.trim().parse().unwrap_or(0.0);
    let qty: i64 = form.qty.trim().parse().unwrap_or(0);
    let fee: f64 = form.fee.trim().parse().unwrap_or(0.0);

    let trade_date = if form.trade_date.trim().is_empty() {
        chrono::Local::now().format("%Y-%m-%d").to_string()
    } else {
        form.trade_date.trim().to_string()
    };

    let result = {
        let conn = match state.db.conn.lock() {
            Ok(c) => c,
            Err(e) => {
                return Redirect::to(&format!("/trade?err={}", urlencode(&e.to_string())));
            }
        };
        ledger::apply_trade(
            &conn,
            form.ts_code.trim(),
            form.side.trim(),
            price,
            qty,
            fee,
            &trade_date,
            form.note.trim(),
            state.config.trade.stop_loss_pct,
            state.config.trade.take_profit_pct,
        )
    };

    match result {
        Ok(()) => {
            // 如果来自指令单, 自动标记已执行
            if let Some(ticket_id) = form.ticket {
                if let Ok(conn) = state.db.conn.lock() {
                    let _ = ticket::mark_executed(&conn, ticket_id);
                }
            }
            Redirect::to(&format!(
                "/trade?ok={}",
                urlencode(&format!(
                    "已记录 {} {} {} 份 @ {:.3}({})",
                    form.ts_code, form.side, qty, price, trade_date
                ))
            ))
        }
        Err(e) => Redirect::to(&format!("/trade?err={}", urlencode(&e))),
    }
}

/// 极简 URL 编码(中文/空格/标点, 本地单用户足够)
fn urlencode(s: &str) -> String {
    let mut out = String::new();
    for b in s.as_bytes() {
        match *b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}
