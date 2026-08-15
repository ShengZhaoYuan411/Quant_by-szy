// 首页路由:日报视图(今日信号总览 + 588000 主攻区 + 数据状态)
// 信号由 strategy 模块 Rust 自算, 与信号面板同源

use askama::Template;
use axum::response::{Html, Redirect};
use crate::reminder;
use crate::templates::DashboardTemplate;
use crate::strategy;
use crate::AppState;

pub async fn dashboard(state: axum::extract::State<AppState>) -> Html<String> {
    let table_counts = state.db.table_counts().unwrap_or_default();

    // 用 strategy 模块算信号(Rust 自算)
    let signals = match state.db.conn.lock() {
        Ok(conn) => match strategy::latest_signals(&conn, &strategy::watch_symbols(&conn).unwrap_or_default()) {
            Ok(sigs) => sigs
                .iter()
                .map(|s| crate::templates::SignalView {
                    ts_code: s.ts_code.clone(),
                    name: strategy::symbol_name(&s.ts_code).to_string(),
                    trade_date: s.trade_date.clone(),
                    close: format!("{:.3}", s.close),
                    ma20: format!("{:.3}", s.ma20),
                    deviation: format!("{:+.2}%", s.deviation_pct),
                    deviation_pos: s.deviation_pct >= 0.0,
                    signal: s.signal.clone(),
                })
                .collect(),
            Err(_) => Vec::new(),
        },
        Err(_) => Vec::new(),
    };

    // 主攻标的 588000 的 60 日曲线
    let focus_chart = match state.db.conn.lock() {
        Ok(conn) => strategy::chart_svg_data(&conn, "sh588000", 60).ok().flatten(),
        Err(_) => None,
    };

    // 持仓跟踪(若有) + 资产估算
    let (position, total_pnl, total_assets) = match state.db.conn.lock() {
        Ok(conn) => {
            let positions = crate::ledger::open_positions(&conn).unwrap_or_default();
            let pnl: f64 = positions.iter().map(|p| p.pnl).sum();
            let pos = crate::ledger::open_position(&conn).unwrap_or(None);
            (pos, pnl, state.config.trade.initial_cash + pnl)
        }
        Err(_) => (None, 0.0, state.config.trade.initial_cash),
    };

    // 今日未读提醒(M3 本地降级:首页红标)
    let today_date = chrono::Local::now().format("%Y-%m-%d").to_string();
    let reminders = match state.db.conn.lock() {
        Ok(conn) => reminder::unacked_today(&conn, &today_date).unwrap_or_default(),
        Err(_) => Vec::new(),
    };

    let data_date = signals
        .iter()
        .map(|s| s.trade_date.clone())
        .next()
        .unwrap_or_else(|| "—".to_string());

    let tmpl = DashboardTemplate {
        today: chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        data_date,
        table_counts,
        signals,
        focus_chart,
        position,
        reminders,
        total_assets,
        total_pnl,
    };
    Html(tmpl.render().unwrap_or_else(|e| format!("模板渲染失败: {e}")))
}

/// 标记提醒已读(首页红标"知道了")
pub async fn ack_reminder(
    state: axum::extract::State<AppState>,
    axum::extract::Path(id): axum::extract::Path<i64>,
) -> Redirect {
    if let Ok(conn) = state.db.conn.lock() {
        let _ = reminder::ack(&conn, id);
    }
    Redirect::to("/")
}
