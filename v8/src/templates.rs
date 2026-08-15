// ETF 交易辅助系统 v8 — askama 模板定义

use askama::Template;

use crate::reminder::ReminderRow;
use crate::strategy::guard_rules::RuleCheck;

#[derive(Debug, Template)]
#[template(path = "dashboard.html")]
pub struct DashboardTemplate {
    pub today: String,
    pub data_date: String,
    pub table_counts: Vec<(String, i64)>,
    pub signals: Vec<SignalView>,
    pub focus_chart: Option<crate::strategy::ChartData>,
    pub position: Option<crate::ledger::PositionView>,
    pub reminders: Vec<ReminderRow>,
    pub total_assets: f64,
    pub total_pnl: f64,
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

#[derive(Debug, Clone)]
pub struct GuardView {
    pub id: i64,
    pub intent: String,
    pub stage: String,
    pub action: String,
    pub requested: String,
}

#[derive(Debug, Template)]
#[template(path = "guard.html")]
pub struct GuardTemplate {
    pub today: String,
    pub symbol: String,
    pub intent: String,
    pub signal: String,
    pub cooldown_ready: bool,
    pub cooldown_msg: String,
    pub rules: Vec<RuleCheck>,
    pub guards: Vec<GuardView>,
    pub watch_symbols: Vec<(String, String)>,
    pub price: f64,
    pub qty: f64,
    pub counter1: String,
    pub counter2: String,
    pub counter3: String,
    pub passed: bool,
    pub result_stage: Option<String>,
    pub result_msg: Option<String>,
}
