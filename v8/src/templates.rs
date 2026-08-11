// ETF 交易辅助系统 v8 — askama 模板定义

use askama::Template;

#[derive(Debug, Template)]
#[template(path = "dashboard.html")]
pub struct DashboardTemplate {
    pub today: String,
    pub table_counts: Vec<(String, i64)>,
    pub signals: Vec<SignalView>,
    pub ai_enabled: bool,
    pub ai_model: String,
}

#[derive(Debug, Clone)]
pub struct SignalView {
    pub ts_code: String,
    pub trade_date: String,
    pub close: String,
    pub ma20: String,
    pub deviation: String,
    pub signal: String,
}
