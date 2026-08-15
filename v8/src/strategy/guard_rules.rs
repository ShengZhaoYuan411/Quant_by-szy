// ETF 交易辅助系统 v8 — M4 三关防线(本地版,无外部通道)
//
// 三关(防上头铁律,系统只卡关不替决策):
//   第1关 冷却期  — 信号出现后须过 ≥ COOLDOWN_DAYS 个完整交易日(睡一觉再动)
//   第2关 反向举证 — 至少写 2 条"现在不该操作"的反面理由(填不出 = 情绪单)
//   第3关 规则检查 — 自动跑纪律规则,block=true 的硬规则未过即拦截
//
// 阈值集中在此(注释清晰),后续可迁 [guard] 配置项。

use chrono::{Datelike, NaiveDate};
use rusqlite::Connection;

use crate::config::Config;
use crate::ledger::position_for;
use crate::strategy::{latest_signal_for, recent_signals, SignalStrength};

pub const COOLDOWN_DAYS: i64 = 1; // 信号生效起至少过 1 个完整交易日
pub const MAX_TRADES_PER_WEEK: i64 = 3; // 周成交笔数上限(防过度交易)
pub const SINGLE_SYMBOL_CAP_PCT: f64 = 60.0; // 单一标的拟投入 ≤ 预算的 60%
pub const ADD_LOSS_LIMIT_PCT: f64 = 5.0; // 加仓浮亏 > 5% 禁止摊薄

#[derive(Debug, Clone)]
pub struct RuleCheck {
    pub name: String,
    pub pass: bool,
    pub block: bool, // true = 硬规则,未过即拦截
    pub detail: String,
}

fn parse_date(s: &str) -> Option<NaiveDate> {
    NaiveDate::parse_from_str(s, "%Y-%m-%d").ok()
}

fn days_between(from: &str, to: &str) -> i64 {
    match (parse_date(from), parse_date(to)) {
        (Some(a), Some(b)) => (b - a).num_days(),
        _ => 0,
    }
}

fn monday_of(today: &str) -> String {
    match parse_date(today) {
        Some(d) => {
            let wd = d.weekday().num_days_from_monday() as i64;
            (d - chrono::Duration::days(wd))
                .format("%Y-%m-%d")
                .to_string()
        }
        None => today.to_string(),
    }
}

/// 当前信号自何时起生效(回扫最近 120 日找上次翻转)
pub fn signal_since_date(conn: &Connection, ts_code: &str) -> Result<Option<String>, String> {
    let rows = recent_signals(conn, ts_code, 120)?;
    if rows.is_empty() {
        return Ok(None);
    }
    let current = rows[0].signal.clone();
    for i in 1..rows.len() {
        if rows[i].signal != current {
            return Ok(Some(rows[i - 1].trade_date.clone()));
        }
    }
    Ok(rows.last().map(|r| r.trade_date.clone()))
}

/// 第1关状态:(是否已过冷静期, 说明)
pub fn cooldown_status(
    conn: &Connection,
    ts_code: &str,
    today: &str,
) -> Result<(bool, String), String> {
    let current = match latest_signal_for(conn, ts_code)? {
        Some(s) => s.signal.clone(),
        None => return Ok((true, "无信号历史,无法判定冷却期".into())),
    };
    match signal_since_date(conn, ts_code)? {
        None => Ok((true, "无信号历史".into())),
        Some(since) => {
            let days = days_between(&since, today);
            let ready = days >= COOLDOWN_DAYS;
            let msg = format!(
                "当前信号 {} 自 {} 起生效,已 {} 天(防线要求 ≥ {} 天冷静期)",
                current, since, days, COOLDOWN_DAYS
            );
            Ok((ready, msg))
        }
    }
}

/// 第3关:跑全部纪律规则
pub fn run_rules(
    conn: &Connection,
    ts_code: &str,
    intent: &str,
    price: f64,
    qty: f64,
    today: &str,
    cfg: &Config,
) -> Result<Vec<RuleCheck>, String> {
    let mut checks: Vec<RuleCheck> = Vec::new();
    let sig = latest_signal_for(conn, ts_code)?;
    let pos = position_for(conn, ts_code)?;

    // R1 信号 / 持仓一致性
    match intent {
        "BUY" => {
            let ok = matches!(&sig, Some(s) if s.signal == "BUY");
            let sig_str = sig.as_ref().map(|s| s.signal.to_string()).unwrap_or_else(|| "无".to_string());
            checks.push(RuleCheck {
                name: "信号一致性".into(),
                pass: ok,
                block: false,
                detail: if ok {
                    "当前信号为 BUY,方向一致".into()
                } else {
                    format!(
                        "当前信号为 {},非 BUY。逆信号买入须有充分理由并在第2关写清反向举证",
                        sig_str
                    )
                },
            });
        }
        "SELL" | "ADD" => {
            let ok = pos.is_some();
            checks.push(RuleCheck {
                name: "持仓一致性".into(),
                pass: ok,
                block: true,
                detail: if ok {
                    "存在对应持仓,可操作".into()
                } else {
                    format!("未持有 {},无法 {}", ts_code, intent)
                },
            });
        }
        _ => {}
    }

    // R1b 趋势质量(软提示, 不拦截): 信号强度 + 连续站上/跌破天数
    if let Some(s) = &sig {
        let dir_word = if s.signal == "BUY" { "站上" } else { "跌破" };
        let consec = s.consec_above.abs();
        let trend_note = if s.consec_above == 0 {
            "最新收在均线附近,方向未明".to_string()
        } else {
            format!("已连续 {} 日{} MA20", consec, dir_word)
        };
        let quality = match s.strength {
            SignalStrength::Strong => "强(趋势明确,偏离度大)",
            SignalStrength::Mid => "中(温和背离)",
            SignalStrength::Weak => "弱(贴着均线,信号脆弱)",
        };
        // 弱信号 + 逆向意图 → 提示风险; 强信号顺向 → 增强信心
        let note = format!(
            "信号强度:{} | 趋势:{} | 偏离 {:+.2}%",
            quality, trend_note, s.deviation_pct
        );
        checks.push(RuleCheck {
            name: "趋势质量".into(),
            pass: s.strength != SignalStrength::Weak,
            block: false,
            detail: note,
        });
    }

    // R2 加仓浮亏禁令
    if intent == "ADD" {
        if let Some(p) = &pos {
            let fail = p.pnl_pct < -ADD_LOSS_LIMIT_PCT;
            checks.push(RuleCheck {
                name: "加仓纪律".into(),
                pass: !fail,
                block: true,
                detail: if fail {
                    format!(
                        "浮亏 {:.2}% 已超过 {:.1}% 限制,禁止加仓摊薄(越跌越买是上头)",
                        p.pnl_pct, ADD_LOSS_LIMIT_PCT
                    )
                } else {
                    format!("浮亏 {:.2}%,未超 {:.1}% 限制", p.pnl_pct, ADD_LOSS_LIMIT_PCT)
                },
            });
        }
    }

    // R3 周成交频率
    let mon = monday_of(today);
    let week_count: i64 = conn
        .query_row(
            "SELECT count(*) FROM trade_record WHERE trade_date >= ? AND trade_date <= ?",
            rusqlite::params![mon, today],
            |r| r.get(0),
        )
        .map_err(|e| e.to_string())?;
    let over = week_count >= MAX_TRADES_PER_WEEK;
    checks.push(RuleCheck {
        name: "周频率".into(),
        pass: !over,
        block: false,
        detail: format!(
            "本周(自 {})已成交 {} 笔,上限 {} 笔",
            mon, week_count, MAX_TRADES_PER_WEEK
        ),
    });

    // R4 单一标的预算
    if intent == "BUY" || intent == "ADD" {
        let invest = price * qty;
        let cap = cfg.trade.initial_cash * SINGLE_SYMBOL_CAP_PCT / 100.0;
        let skip = price <= 0.0 || qty <= 0.0;
        let ok = skip || invest <= cap;
        checks.push(RuleCheck {
            name: "单一标的预算".into(),
            pass: ok,
            block: false,
            detail: if skip {
                "未填写价格/份额,预算检查跳过".into()
            } else {
                format!(
                    "拟投入 {:.0} 元,单一标的上限 {:.0} 元(预算 {:.0} 的 {:.0}%)",
                    invest, cap, cfg.trade.initial_cash, SINGLE_SYMBOL_CAP_PCT
                )
            },
        });
    }

    // R5 止损尊重
    if let Some(p) = &pos {
        let broke = p.latest_close < p.stop_loss;
        if broke {
            let (ok, block, note) = match intent {
                "SELL" => (true, false, "应执行止损卖出"),
                _ => (false, true, "禁止对同标的加仓/买入"),
            };
            checks.push(RuleCheck {
                name: "止损尊重".into(),
                pass: ok,
                block,
                detail: format!(
                    "现价 {:.3} 已跌破止损线 {:.3},{}",
                    p.latest_close, p.stop_loss, note
                ),
            });
        }
    }

    Ok(checks)
}

/// 写防线日志(guard_log 表)。网页端与桌面端共用,规则结果以 JSON 字符串传入。
pub fn log_guard(
    conn: &Connection,
    ts_code: &str,
    intent: &str,
    stage: &str,
    counters: &[String],
    rules_json: &str,
    final_action: &str,
) -> Result<(), String> {
    let counter_json = serde_json::to_string(counters).map_err(|e| e.to_string())?;
    conn.execute(
        "INSERT INTO guard_log(ts_code,intent,requested_at,stage,counter_args,rule_result,final_action,created_at) \
         VALUES(?,?,datetime('now','localtime'),?,?,?,?,datetime('now','localtime'))",
        rusqlite::params![ts_code, intent, stage, counter_json, rules_json, final_action],
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}
