// 首页路由:日报视图(数据库概览 + 最新信号 + AI 状态)
// M1: 信号改用 strategy 模块(Rust 自算),保持与信号面板一致

use askama::Template;
use axum::response::Html;
use crate::templates::DashboardTemplate;
use crate::strategy;
use crate::AppState;

pub async fn dashboard(state: axum::extract::State<AppState>) -> Html<String> {
    let table_counts = state.db.table_counts().unwrap_or_default();

    // 用 strategy 模块算信号(Rust 自算)
    let signals = match state.db.conn.lock() {
        Ok(conn) => match strategy::latest_signals(&conn, &strategy::WATCH_SYMBOLS) {
            Ok(sigs) => sigs
                .iter()
                .map(|s| crate::templates::SignalView {
                    ts_code: s.ts_code.clone(),
                    trade_date: s.trade_date.clone(),
                    close: format!("{:.3}", s.close),
                    ma20: format!("{:.3}", s.ma20),
                    deviation: format!("{:+.2}%", s.deviation_pct),
                    signal: s.signal.clone(),
                })
                .collect(),
            Err(_) => Vec::new(),
        },
        Err(_) => Vec::new(),
    };

    let tmpl = DashboardTemplate {
        today: chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        table_counts,
        signals,
        ai_enabled: state.config.ai_api_key().is_some(),
        ai_model: state.config.ai.model.clone(),
    };
    Html(tmpl.render().unwrap_or_else(|e| format!("模板渲染失败: {e}")))
}
