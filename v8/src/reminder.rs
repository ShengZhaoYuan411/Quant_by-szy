// ETF 交易辅助系统 v8 — M3 每日提醒(本地降级:库存储 + 终端打印 + 页面标红)
//
// 提醒只做"把该看的推到眼前",不替人决策:
//   - 信号翻转(flip)  / 偏离度超阈(dev)  → 趋势风险
//   - 持仓破止损线(stop) / 达止盈线(target) → 纪律施压(复用防线通道)
//   - 空仓 + BUY 信号(build)             → 建仓提示(须过三关防线)
// 通道先本地降级:写入 daily_reminder 表 → 首页红标 + CLI 终端打印,不依赖外部凭证。

use rusqlite::{Connection, OptionalExtension};
use std::collections::HashSet;

use crate::ledger::open_positions;
use crate::strategy::{latest_signal_for, recent_signals, symbol_name};

#[derive(Debug, Clone)]
pub struct Reminder {
    pub ts_code: String,
    pub kind: String,
    pub severity: String,
    pub title: String,
    pub body: String,
}

#[derive(Debug, Clone)]
pub struct ReminderRow {
    pub id: i64,
    pub severity: String,
    pub title: String,
    pub body: String,
    pub ack: i64,
}

// 偏离度标红阈值(%)
const DEV_WARN_PCT: f64 = 8.0;
// 建议建仓候选:用 MA20 择时的趋势 ETF(黄金/300 不择时,不在此列)
const BUILD_CANDIDATES: &[&str] = &["sh588000", "sz159915"];

/// 计算今日全部提醒(纯函数,不写库)
pub fn compute(conn: &Connection, _today: &str) -> Result<Vec<Reminder>, String> {
    let mut out: Vec<Reminder> = Vec::new();

    // 1) 信号翻转 + 偏离度(逐标的)
    let syms: Vec<String> = crate::strategy::watch_symbols(conn)
        .unwrap_or_else(|_| crate::strategy::WATCH_SYMBOLS.iter().map(|s| s.to_string()).collect());
    for sym in &syms {
        let ts = sym.clone();
        let sig = match latest_signal_for(conn, sym)? {
            Some(s) => s,
            None => continue,
        };
        // 翻转:与昨日信号不同
        if let Some(prev) = recent_signals(conn, &ts, 2)?.into_iter().nth(1) {
            if prev.signal != sig.signal {
                let (adv, sev) = if sig.signal == "BUY" {
                    ("可考虑建仓,但须先过三关防线 (按 [G])", "ALERT")
                } else {
                    ("趋势转弱,持仓者评估止盈/离场", "ALERT")
                };
                out.push(Reminder {
                    ts_code: ts.clone(),
                    kind: "flip".into(),
                    severity: sev.into(),
                    title: format!("⚡ {} 信号翻转 {} → {}", symbol_name(&ts), prev.signal, sig.signal),
                    body: format!("{} · 收盘 {} / MA20 {}", adv, sig.close, sig.ma20),
                });
            }
        }
        // 偏离度
        let dev = if sig.ma20 > 0.0 {
            (sig.close - sig.ma20) / sig.ma20 * 100.0
        } else {
            0.0
        };
        if dev.abs() >= DEV_WARN_PCT {
            out.push(Reminder {
                ts_code: ts.clone(),
                kind: "dev".into(),
                severity: "WARN".into(),
                title: format!("⚠️ {} 偏离 MA20 {:.1}%", symbol_name(&ts), dev),
                body: if dev > 0.0 {
                    "高位追涨风险,确认量能配合再加仓".into()
                } else {
                    "破位风险,关注是否触发止损纪律".into()
                },
            });
        }
    }

    // 2) 持仓:止损 / 止盈(防线纪律施压)
    let positions = open_positions(conn)?;
    for p in &positions {
        if p.latest_close < p.stop_loss {
            out.push(Reminder {
                ts_code: p.ts_code.clone(),
                kind: "stop".into(),
                severity: "ALERT".into(),
                title: format!("🚨 {} 已跌破止损参考线 {:.3}", p.name, p.stop_loss),
                body: format!(
                    "现价 {:.3},距止损 {:.2}%。请按三关防线评估止损,勿扛单",
                    p.latest_close, p.dist_stop_pct
                ),
            });
        } else if p.latest_close >= p.target {
            out.push(Reminder {
                ts_code: p.ts_code.clone(),
                kind: "target".into(),
                severity: "INFO".into(),
                title: format!("🎯 {} 已达止盈目标 {:.3}", p.name, p.target),
                body: format!("现价 {:.3},可考虑分批止盈(需过防线)", p.latest_close),
            });
        }
    }

    // 3) 建仓建议(空仓 + BUY 信号)
    let held: HashSet<String> = positions.iter().map(|p| p.ts_code.clone()).collect();
    for sym in BUILD_CANDIDATES {
        let ts = sym.to_string();
        if held.contains(&ts) {
            continue;
        }
        if let Some(s) = latest_signal_for(conn, &ts)? {
            if s.signal == "BUY" {
                out.push(Reminder {
                    ts_code: ts.clone(),
                    kind: "build".into(),
                    severity: "INFO".into(),
                    title: format!("📈 {} 发出 BUY 信号", symbol_name(&ts)),
                    body: format!(
                        "空仓可关注,但下单前须过三关防线 (按 [G]) · 偏离 {:+.2}%",
                        s.deviation_pct
                    ),
                });
            }
        }
    }

    Ok(out)
}

/// 发布提醒:同日报(key)已存在则保留已读状态,但标题/正文有变化时自动更新
pub fn publish(conn: &Connection, today: &str, reminders: &[Reminder]) -> Result<usize, String> {
    let mut inserted = 0;
    for r in reminders {
        let key = format!("{}:{}", r.kind, r.ts_code);
        let existing: Option<(String, String)> = conn
            .query_row(
                "SELECT title, body FROM daily_reminder WHERE report_date=? AND key=?",
                rusqlite::params![today, key],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        match existing {
            None => {
                conn.execute(
                    "INSERT INTO daily_reminder(report_date,severity,kind,title,body,key,ack,created_at) \
                     VALUES(?,?,?,?,?,?,0,datetime('now','localtime'))",
                    rusqlite::params![today, r.severity, r.kind, r.title, r.body, key],
                )
                .map_err(|e| e.to_string())?;
                inserted += 1;
            }
            Some((old_title, old_body)) if old_title != r.title || old_body != r.body => {
                conn.execute(
                    "UPDATE daily_reminder SET title=?, body=? WHERE report_date=? AND key=?",
                    rusqlite::params![r.title, r.body, today, key],
                )
                .map_err(|e| e.to_string())?;
            }
            _ => {}
        }
    }
    Ok(inserted)
}

/// 今日未读提醒(供首页红标)
pub fn unacked_today(conn: &Connection, today: &str) -> Result<Vec<ReminderRow>, String> {
    let mut stmt = conn
        .prepare(
            "SELECT id,severity,title,body,ack FROM daily_reminder \
             WHERE report_date=? AND ack=0 \
             ORDER BY CASE severity WHEN 'ALERT' THEN 0 WHEN 'WARN' THEN 1 ELSE 2 END, id",
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map(rusqlite::params![today], |r| {
            Ok(ReminderRow {
                id: r.get(0)?,
                severity: r.get(1)?,
                title: r.get(2)?,
                body: r.get(3)?,
                ack: r.get(4)?,
            })
        })
        .map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for rr in rows {
        out.push(rr.map_err(|e| e.to_string())?);
    }
    Ok(out)
}

/// 标记已读
pub fn ack(conn: &Connection, id: i64) -> Result<(), String> {
    conn.execute("UPDATE daily_reminder SET ack=1 WHERE id=?", rusqlite::params![id])
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// 渲染纯文本(供 CLI 日报打印)
pub fn to_text(reminders: &[Reminder]) -> String {
    if reminders.is_empty() {
        return "今日提醒:无".to_string();
    }
    let mut s = String::from("今日提醒:");
    for r in reminders {
        s.push_str(&format!("\n  [{}] {}", r.severity, r.title));
        s.push_str(&format!("\n        {}", r.body));
    }
    s
}
