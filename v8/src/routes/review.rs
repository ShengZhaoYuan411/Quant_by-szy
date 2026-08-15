// 决策复盘: 系统指令单 vs 实际成交, 帮助判断“系统建议准不准、人有没有执行”

use askama::Template;
use axum::response::Html;
use axum::extract::State;

use crate::ticket;
use crate::AppState;

#[derive(Template)]
#[template(path = "review.html")]
pub struct ReviewTemplate {
    pub today: String,
    pub rows: Vec<ReviewRow>,
}

pub struct ReviewRow {
    pub id: i64,
    pub ts_code: String,
    pub name: String,
    pub side: String,
    pub price: f64,
    pub qty: i64,
    pub status: String,
    pub created_at: String,
    pub actual_trades: i64,
    pub actual_qty: i64,
    pub actual_avg_price: f64,
    pub note: String,
}

pub async fn review_page(State(state): State<AppState>) -> Html<String> {
    let rows = match state.db.conn.lock() {
        Ok(conn) => build_rows(&conn).unwrap_or_default(),
        Err(_) => Vec::new(),
    };
    let tmpl = ReviewTemplate {
        today: chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        rows,
    };
    Html(tmpl.render().unwrap_or_else(|e| format!("模板渲染失败: {e}")))
}

fn build_rows(conn: &rusqlite::Connection) -> Result<Vec<ReviewRow>, String> {
    let tickets = ticket::list(conn, None)?;
    let mut out = Vec::new();
    for t in tickets {
        let day = t.created_at.chars().take(10).collect::<String>();
        let (cnt, qty, avg) = match t.side.as_str() {
            "BUY" | "SELL" | "REDUCE" => {
                let side = if t.side == "REDUCE" { "SELL" } else { t.side.as_str() };
                query_trades(conn, &t.ts_code, side, &day)?
            }
            _ => (0, 0, 0.0),
        };
        let note = if t.status == "EXECUTED" {
            if cnt > 0 { "已执行并有回录".to_string() } else { "已标记执行但未找到对应成交记录".to_string() }
        } else if t.status == "CANCELLED" {
            "已取消".to_string()
        } else {
            "待执行".to_string()
        };
        out.push(ReviewRow {
            id: t.id,
            ts_code: t.ts_code.clone(),
            name: t.name.clone(),
            side: t.side.clone(),
            price: t.price,
            qty: t.qty,
            status: t.status.clone(),
            created_at: t.created_at.clone(),
            actual_trades: cnt,
            actual_qty: qty,
            actual_avg_price: avg,
            note,
        });
    }
    Ok(out)
}

fn query_trades(
    conn: &rusqlite::Connection,
    ts_code: &str,
    side: &str,
    since_day: &str,
) -> Result<(i64, i64, f64), String> {
    let mut stmt = conn.prepare(
        "SELECT COUNT(*), COALESCE(SUM(qty),0), COALESCE(AVG(price),0)
         FROM trade_record
         WHERE ts_code=? AND side=? AND trade_date >= ?"
    ).map_err(|e| e.to_string())?;
    let row = stmt.query_row(
        rusqlite::params![ts_code, side, since_day],
        |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, f64>(2)?)),
    ).map_err(|e| e.to_string())?;
    Ok(row)
}
