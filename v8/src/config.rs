// ETF 交易辅助系统 v8 — 配置加载
// 从 etf_v8.toml 读取;NV API key 走环境变量,不硬编码

use serde::Deserialize;
use std::path::PathBuf;

#[derive(Debug, Deserialize, Clone)]
pub struct Config {
    pub server: ServerConfig,
    pub database: DatabaseConfig,
    pub ai: AiConfig,
    pub trade: TradeConfig,
}

#[derive(Debug, Deserialize, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
}

#[derive(Debug, Deserialize, Clone)]
pub struct DatabaseConfig {
    pub path: String,
}

#[derive(Debug, Deserialize, Clone)]
pub struct AiConfig {
    pub endpoint: String,
    pub model: String,
    pub api_key_env: String,
    pub temperature: f32,
    pub max_tokens: u32,
    pub timeout_secs: u64,
}

#[derive(Debug, Deserialize, Clone)]
pub struct TradeConfig {
    /// 止损参考线百分比(负值, 如 -10.0)
    pub stop_loss_pct: f64,
    /// 止盈参考线百分比(正值, 如 17.0)
    pub take_profit_pct: f64,
    /// 实盘预算
    pub initial_cash: f64,
}

impl Config {
    /// 从 toml 文件加载配置。
    /// project_root 用于把 database.path 解析成绝对路径。
    pub fn load(toml_path: &str, project_root: &PathBuf) -> Result<Self, String> {
        let content = std::fs::read_to_string(toml_path)
            .map_err(|e| format!("读取配置失败 {toml_path}: {e}"))?;
        let mut cfg: Config = toml::from_str(&content)
            .map_err(|e| format!("解析配置失败: {e}"))?;

        // 把相对的 DB 路径转成绝对路径(相对 project_root)
        let db_path = PathBuf::from(&cfg.database.path);
        if db_path.is_relative() {
            cfg.database.path = project_root.join(&db_path)
                .to_string_lossy()
                .to_string();
        }
        Ok(cfg)
    }

    /// 从环境变量读 NVIDIA API key;缺失则返回 None(AI 功能降级)。
    pub fn ai_api_key(&self) -> Option<String> {
        std::env::var(&self.ai.api_key_env).ok().filter(|s| !s.is_empty())
    }
}
