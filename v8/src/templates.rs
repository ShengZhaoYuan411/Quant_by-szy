// ETF 交易辅助系统 v8 — askama 模板定义

use askama::Template;

#[derive(Debug, Template)]
#[template(path = "dashboard.html")]
pub struct DashboardTemplate {
    pub today: String,
    pub data_date: String,
    pub table_counts: Vec<(String, i64)>,
    pub signals: Vec<SignalView>,
    pub focus_chart: Option<crate::strategy::ChartData>,
    pub position: Option<crate::ledger::PositionView>,
}

#[derive(Debug, Clone)]
pub struct SignalView {
    pub ts_code: String,
    pub name: String,
    pub trade_date: String,
    pub close: String,
    pub ma20: String,
    pub deviation: String,
    pub deviation_pos: bool,
    pub signal: String,
}
