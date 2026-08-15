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

use crate::ai::{regime_for, Regime};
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

    // R6 第4关 模型/状态过滤(软规则, 不硬拦截, 仅降权/提示)
    // 读取 AI 判定市场状态; etf_ai_signal 表缺失/无行 → regime_for 返回 None → 不插入此关,
    // 自动降级退回纯 MA20(不报错)。详见策划书 M4 / §3.2。
    {
        let strength = sig.as_ref().map(|s| s.strength).unwrap_or(SignalStrength::Weak);
        if let Some(check) = regime_filter_rule(intent, regime_for(conn, ts_code), strength) {
            checks.push(check);
        }
    }

    Ok(checks)
}

/// 第4关状态过滤(软规则, 不硬拦截)。
///
/// 读取 AI 判定的市场状态 `regime`, 对买入意图在空方/中性态下降权提示:
///   - BUY & Bear      → pass=false, "模型判空方态,弱市慎发买入"
///   - BUY & Neutral   → pass=(信号非弱), 弱信号则提示"中性态且信号偏弱,暂缓买入"
///   - 其余意图/状态    → pass=true(状态过滤通过, 不限制 SELL/ADD, 也不限制 bull 买入)
///
/// `regime = None`(etf_ai_signal 缺表/缺行)时返回 `None`, 调用方不插入此关,
/// 即自动降级退回纯 MA20。`block` 恒为 false: 第4关只降权/提示, 绝不硬拦截。
fn regime_filter_rule(
    intent: &str,
    regime: Option<(Regime, Option<f64>)>,
    strength: SignalStrength,
) -> Option<RuleCheck> {
    let (regime, score) = regime?;
    let (pass, base) = match (intent, regime) {
        ("BUY", Regime::Bear) => (false, "模型判空方态,弱市慎发买入"),
        ("BUY", Regime::Neutral) => {
            let ok = strength != SignalStrength::Weak;
            let msg = if ok {
                "中性态,强信号可考虑买入"
            } else {
                "中性态且信号偏弱,暂缓买入"
            };
            (ok, msg)
        }
        _ => (true, "状态过滤通过"),
    };
    let detail = match score {
        Some(s) => format!("{} | 模型分 {:.2}", base, s),
        None => base.to_string(),
    };
    Some(RuleCheck {
        name: "状态过滤(第4关)".into(),
        pass,
        block: false,
        detail,
    })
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{AiConfig, Config, DatabaseConfig, ServerConfig, TradeConfig};
    use rusqlite::Connection;

    // ── 第4关纯逻辑单测(无需数据库) ──

    #[test]
    fn regime_filter_buy_bear_fails_soft() {
        let c = regime_filter_rule("BUY", Some((Regime::Bear, None)), SignalStrength::Strong);
        let c = c.expect("bear 应插入第4关");
        assert!(!c.pass, "空方态买入应降权(pass=false)");
        assert!(!c.block, "第4关是软规则,绝不硬拦截");
        assert!(c.detail.contains("空方态"), "detail 应说明空方态: {}", c.detail);
    }

    #[test]
    fn regime_filter_buy_neutral_weak_fails() {
        let c = regime_filter_rule("BUY", Some((Regime::Neutral, None)), SignalStrength::Weak);
        let c = c.expect("neutral 应插入第4关");
        assert!(!c.pass, "中性态 + 弱信号 应降权");
        assert!(!c.block);
        assert!(c.detail.contains("偏弱"), "应提示信号偏弱: {}", c.detail);
    }

    #[test]
    fn regime_filter_buy_neutral_mid_passes() {
        let c = regime_filter_rule("BUY", Some((Regime::Neutral, None)), SignalStrength::Mid);
        let c = c.expect("neutral 应插入第4关");
        assert!(c.pass, "中性态 + 非弱信号 应通过");
        assert!(!c.block);
    }

    #[test]
    fn regime_filter_buy_bull_passes() {
        let c = regime_filter_rule("BUY", Some((Regime::Bull, None)), SignalStrength::Weak);
        let c = c.expect("bull 应插入第4关");
        assert!(c.pass, "多方态买入应通过");
        assert!(!c.block);
    }

    #[test]
    fn regime_filter_sell_ignores_regime() {
        // SELL/ADD 不受第4关状态限制(止损另由 R5 硬规则管)
        let c = regime_filter_rule("SELL", Some((Regime::Bear, None)), SignalStrength::Weak);
        let c = c.expect("SELL 仍插入第4关(仅提示)");
        assert!(c.pass, "卖出意图不应被状态过滤拦截");
        assert!(!c.block);

        let c2 = regime_filter_rule("ADD", Some((Regime::Neutral, None)), SignalStrength::Weak);
        let c2 = c2.expect("ADD 仍插入第4关(仅提示)");
        assert!(c2.pass);
        assert!(!c2.block);
    }

    #[test]
    fn regime_filter_none_degrades() {
        // 表缺失/无行 → regime=None → 不插入第4关(自动降级纯 MA20)
        assert!(
            regime_filter_rule("BUY", None, SignalStrength::Weak).is_none(),
            "无 AI 状态时应降级跳过第4关"
        );
    }

    #[test]
    fn regime_filter_includes_score() {
        let c = regime_filter_rule("BUY", Some((Regime::Bear, Some(0.23))), SignalStrength::Strong);
        let c = c.expect("bear 应插入第4关");
        assert!(c.detail.contains("模型分 0.23"), "应携带模型分: {}", c.detail);
    }

    // ── etf_ai_signal 降级路径(用真实内存库验证 regime_for 行为) ──

    #[test]
    fn regime_for_missing_table_degrades_to_none() {
        let conn = Connection::open_in_memory().unwrap();
        // 未建 etf_ai_signal 表
        assert!(
            crate::ai::regime_for(&conn, "sh588000").is_none(),
            "表缺失必须降级为 None(不报错)"
        );
    }

    #[test]
    fn regime_for_empty_table_degrades_to_none() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute(
            "CREATE TABLE etf_ai_signal (ts_code TEXT, trade_date TEXT, regime TEXT, ai_score REAL)",
            [],
        )
        .unwrap();
        // 表存在但无该标的行
        assert!(
            crate::ai::regime_for(&conn, "sh588000").is_none(),
            "无行必须降级为 None"
        );
    }

    #[test]
    fn regime_for_reads_latest_row_with_score() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute(
            "CREATE TABLE etf_ai_signal (ts_code TEXT, trade_date TEXT, regime TEXT, ai_score REAL)",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO etf_ai_signal VALUES ('sh588000','2024-01-01','bull',0.9)",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO etf_ai_signal VALUES ('sh588000','2024-02-01','bear',0.2)",
            [],
        )
        .unwrap();
        let got = crate::ai::regime_for(&conn, "sh588000").expect("应读到最新行");
        assert_eq!(got.0, Regime::Bear, "应取 trade_date 最新一行(bear)");
        assert_eq!(got.1, Some(0.2));
    }

    // ── run_rules 端到端: 第4关接入 + 缺失表降级不报错 ──

    /// 建最小可跑 run_rules 的内存库(daily_bar / trade_record / position 必须存在,
    /// 否则 latest_signal_for / trade_record 计数会报 SQL 错)。etf_ai_signal 按需建。
    fn scaffold(conn: &Connection, with_ai_signal: bool) {
        conn.execute(
            "CREATE TABLE daily_bar (ts_code TEXT, trade_date TEXT, close REAL, ma20 REAL)",
            [],
        )
        .unwrap();
        conn.execute(
            "CREATE TABLE trade_record (ts_code TEXT, side TEXT, price REAL, qty REAL, fee REAL, trade_date TEXT, note TEXT)",
            [],
        )
        .unwrap();
        conn.execute(
            "CREATE TABLE position (ts_code TEXT PRIMARY KEY, name TEXT, buy_price REAL, buy_qty INTEGER, buy_date TEXT, stop_loss_price REAL, target_price REAL, status TEXT)",
            [],
        )
        .unwrap();
        if with_ai_signal {
            conn.execute(
                "CREATE TABLE etf_ai_signal (ts_code TEXT, trade_date TEXT, regime TEXT, ai_score REAL)",
                [],
            )
            .unwrap();
        }
    }

    fn test_config() -> Config {
        Config {
            server: ServerConfig {
                host: "127.0.0.1".into(),
                port: 8080,
            },
            database: DatabaseConfig {
                path: ":memory:".into(),
            },
            ai: AiConfig {
                endpoint: "".into(),
                model: "".into(),
                api_key_env: "".into(),
                temperature: 0.0,
                max_tokens: 0,
                timeout_secs: 0,
            },
            trade: TradeConfig {
                stop_loss_pct: -10.0,
                take_profit_pct: 17.0,
                initial_cash: 100_000.0,
            },
        }
    }

    #[test]
    fn run_rules_degrades_when_etf_ai_signal_absent() {
        let conn = Connection::open_in_memory().unwrap();
        scaffold(&conn, false);
        let cfg = test_config();
        // 缺失 etf_ai_signal 表时, 第4关应自动降级, 全程不报错, 且不插入"状态过滤"检查
        let checks = run_rules(&conn, "sh588000", "BUY", 1.0, 100.0, "2024-03-01", &cfg)
            .expect("降级路径不应报错");
        assert!(
            !checks.iter().any(|c| c.name.contains("状态过滤")),
            "etf_ai_signal 缺表时必须降级, 不应出现第4关检查"
        );
    }

    #[test]
    fn run_rules_applies_state_filter_with_bear_signal() {
        let conn = Connection::open_in_memory().unwrap();
        scaffold(&conn, true);
        conn.execute(
            "INSERT INTO etf_ai_signal VALUES ('sh588000','2024-03-01','bear',0.15)",
            [],
        )
        .unwrap();
        let cfg = test_config();
        let checks = run_rules(&conn, "sh588000", "BUY", 1.0, 100.0, "2024-03-02", &cfg)
            .expect("带 etf_ai_signal 不应报错");
        let c = checks
            .iter()
            .find(|c| c.name.contains("状态过滤"))
            .expect("应插入第4关状态过滤检查");
        assert!(!c.pass, "bear 态 BUY 应降权");
        assert!(!c.block, "第4关软规则不硬拦截");
    }
}
