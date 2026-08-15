// AI / 模型信号读表层(共享后端, 网页端与桌面端都用)
//
// 职责: 读取 Python 研究侧(模型/v8_etf_signal)写入 etf.db 的 etf_ai_signal 表,
// 供 guard_rules 第 4 关做状态过滤。表缺失或无行时一律降级为 None(退回纯 MA20 规则)。
//
// 本模块只"读表 + 解析", 不训练、不调用模型(模型在 Python 侧, 见策划书 §3.3)。

pub mod client;

use rusqlite::Connection;

/// 市场状态(由 Python 侧 _classify_market_regime 判定)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Regime {
    Bull,    // 多方态
    Bear,    // 空方态
    Neutral, // 中性态
}

impl Regime {
    pub fn from_str(s: &str) -> Option<Regime> {
        match s {
            "bull" => Some(Regime::Bull),
            "bear" => Some(Regime::Bear),
            "neutral" => Some(Regime::Neutral),
            _ => None,
        }
    }
    pub fn as_str(&self) -> &'static str {
        match self {
            Regime::Bull => "bull",
            Regime::Bear => "bear",
            Regime::Neutral => "neutral",
        }
    }
}

/// 读某标的最新 AI 状态与打分。
/// 返回 None 表示表缺失 / 无该行 → 调用方应跳过第 4 关(降级到纯 MA20)。
pub fn regime_for(conn: &Connection, ts_code: &str) -> Option<(Regime, Option<f64>)> {
    let res = conn.query_row(
        "SELECT regime, ai_score FROM etf_ai_signal WHERE ts_code = ? ORDER BY trade_date DESC LIMIT 1",
        [ts_code],
        |r| {
            let regime: String = r.get(0)?;
            let score: Option<f64> = r.get(1)?;
            Ok((regime, score))
        },
    );
    match res {
        Ok((regime, score)) => Regime::from_str(&regime).map(|rg| (rg, score)),
        // 表不存在或无行 → 降级
        Err(_) => None,
    }
}
