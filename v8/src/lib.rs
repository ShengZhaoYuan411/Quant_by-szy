// ETF 交易辅助系统 v8 — 库 crate(网页版与桌面版共用后端)
//
// 共享后端(strategy / ledger / reminder / guard_rules / db / config / cli)
// 两个 bin(etf-v8 网页, etf-v8-desktop 桌面)复用。
// 分端模块(routes/templates=网页, desktop=桌面)由 cargo feature 隔离,
// 避免桌面端编译 axum/askama、网页端编译 eframe。

pub mod ai;
pub mod cli;
pub mod config;
pub mod db;
pub mod ledger;
pub mod reminder;
pub mod data_refresh;
pub mod decision;
pub mod ticket;
pub mod strategy;

#[cfg(feature = "web")]
pub mod routes;
#[cfg(feature = "web")]
pub mod templates;

#[cfg(feature = "desktop")]
pub mod desktop;

use std::path::PathBuf;
use std::sync::Arc;

/// 应用全局状态(网页版 axum State / 桌面版持有)
#[derive(Clone)]
pub struct AppState {
    pub db: Arc<db::Db>,
    pub config: config::Config,
    pub project_root: PathBuf,
}

/// 项目根: CARGO_MANIFEST_DIR 指向 v8/(crate 根), 项目根是它的父目录
pub fn detect_project_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_default())
}
