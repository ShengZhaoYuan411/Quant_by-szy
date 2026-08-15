// 决策路由: /decision 决策面板, /watchlist 监控池/选股榜, /backtest 规则回测

use askama::Template;
use axum::response::Html;
use axum::extract::State;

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
}

#[derive(Template)]
#[template(path = "backtest.html")]
pub struct BacktestTemplate {
    pub today: String,
    pub results: Vec<BacktestResult>,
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

pub async fn watchlist_page(State(state): State<AppState>) -> Html<String> {
    let decisions = match state.db.conn.lock() {
        Ok(conn) => decision::compute_decisions(&conn, &state.config).unwrap_or_default(),
        Err(_) => Vec::new(),
    };
    let tmpl = WatchlistTemplate {
        today: chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        decisions,
    };
    Html(tmpl.render().unwrap_or_else(|e| format!("模板渲染失败: {e}")))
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
