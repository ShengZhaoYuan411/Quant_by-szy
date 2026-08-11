// 首页路由:日报视图(数据库概览 + 最新信号 + AI 状态)

use axum::response::Html;
use askama::Template;
use crate::templates::{DashboardTemplate, SignalView};
use crate::AppState;

pub async fn dashboard(state: axum::extract::State<AppState>) -> Html<String> {
    let table_counts = state.db.table_counts().unwrap_or_default();

    // 查最新信号(各标的最新一条)
    let signals = latest_signals(&state).unwrap_or_default();

    let tmpl = DashboardTemplate {
        today: chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        table_counts,
        signals,
        ai_enabled: state.config.ai_api_key().is_some(),
        ai_model: state.config.ai.model.clone(),
    };
    Html(tmpl.render().unwrap_or_else(|e| format!("模板渲染失败: {e}")))
}

fn latest_signals(state: &AppState) -> Result<Vec<SignalView>, String> {
    let conn = state.db.conn.lock().map_err(|e| format!("锁失败: {e}"))?;
    let mut rows = conn
        .prepare(
            "SELECT s.ts_code, s.trade_date, s.close, s.ma20, s.signal
             FROM etf_signal s
             JOIN (SELECT ts_code, MAX(trade_date) AS d
                   FROM etf_signal GROUP BY ts_code) m
               ON s.ts_code = m.ts_code AND s.trade_date = m.d
             ORDER BY s.ts_code",
        )
        .map_err(|e| format!("查询信号失败: {e}"))?;

    let result = rows
        .query_map([], |row| {
            let ts_code: String = row.get(0)?;
            let trade_date: String = row.get(1)?;
            let close: f64 = row.get(2)?;
            let ma20: f64 = row.get(3)?;
            let signal: String = row.get(4)?;
            let dev = if ma20 > 0.0 { (close / ma20 - 1.0) * 100.0 } else { 0.0 };
            Ok(SignalView {
                ts_code,
                trade_date,
                close: format!("{close:.3}"),
                ma20: format!("{ma20:.3}"),
                deviation: format!("{dev:+.2}%"),
                signal,
            })
        })
        .map_err(|e| format!("读取信号行失败: {e}"))?;

    result
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("收集信号失败: {e}"))
}
