// MA20 信号 — Rust 自算,核对 etf_signal 表一致性
// 规则: 收盘价 > MA20 → BUY(持有), 否则 → WAIT(空仓)
// 无前视: 窗口只取当前行及之前 19 行, 不含未来数据

use rusqlite::Connection;

pub const MA_WINDOW: usize = 20;

/// v8 监控的 4 只宽基/商品 ETF(与 etf_signal 表一致)
pub const WATCH_SYMBOLS: [&str; 4] = ["sh588000", "sz159915", "sh518880", "sh510300"];

/// 标的中文名(日报/页面展示用)
pub fn symbol_name(ts_code: &str) -> &'static str {
    match ts_code {
        "sh588000" => "科创50ETF",
        "sz159915" => "创业板ETF",
        "sh518880" => "黄金ETF",
        "sh510300" => "沪深300ETF",
        _ => "未知",
    }
}

/// 单标的最新 MA20 信号
#[derive(Debug, Clone)]
pub struct MaSignal {
    pub ts_code: String,
    pub trade_date: String,
    pub close: f64,
    pub ma20: f64,
    pub deviation_pct: f64, // (close/ma20 - 1) * 100
    pub signal: String,     // "BUY" / "WAIT"
}

/// 从 daily_bar 自算 MA20, 返回各标的最新一条信号。
/// 纯 Rust 计算, 不依赖 etf_signal 表(可用于核对)。
pub fn latest_signals(conn: &Connection, symbols: &[&str]) -> Result<Vec<MaSignal>, String> {
    let mut out = Vec::new();
    for &sym in symbols {
        let signal = latest_signal_for(conn, sym)?;
        if let Some(s) = signal {
            out.push(s);
        }
    }
    Ok(out)
}

pub fn latest_signal_for(conn: &Connection, ts_code: &str) -> Result<Option<MaSignal>, String> {
    // 取最近 MA_WINDOW 个交易日的 close
    let mut stmt = conn
        .prepare(
            "SELECT trade_date, close FROM daily_bar
             WHERE ts_code = ? AND close IS NOT NULL
             ORDER BY trade_date DESC LIMIT ?",
        )
        .map_err(|e| format!("查询 {ts_code} 失败: {e}"))?;

    let rows: Vec<(String, f64)> = stmt
        .query_map([ts_code, MA_WINDOW.to_string().as_str()], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?))
        })
        .map_err(|e| format!("读取 {ts_code} 行失败: {e}"))?
        .collect::<Result<_, _>>()
        .map_err(|e| format!("收集 {ts_code} 失败: {e}"))?;

    if rows.len() < MA_WINDOW {
        return Ok(None); // 不足 20 日, 不出信号
    }

    // rows 是倒序(最新在前), 最新在 rows[0]
    let ma20 = rows.iter().take(MA_WINDOW).map(|(_, c)| c).sum::<f64>() / MA_WINDOW as f64;
    let (trade_date, close) = &rows[0];
    let close = *close;
    let deviation_pct = if ma20 > 0.0 { (close / ma20 - 1.0) * 100.0 } else { 0.0 };
    let signal = if close > ma20 { "BUY" } else { "WAIT" };

    Ok(Some(MaSignal {
        ts_code: ts_code.to_string(),
        trade_date: trade_date.clone(),
        close,
        ma20,
        deviation_pct,
        signal: signal.to_string(),
    }))
}

/// 核对: Rust 自算 vs etf_signal 表, 返回不一致数(0 = 完全一致)
pub fn verify_against_table(conn: &Connection, symbols: &[&str]) -> Result<usize, String> {
    let rust_signals = latest_signals(conn, symbols)?;
    let mut mismatches = 0;
    for s in &rust_signals {
        let db_row: Option<(f64, f64, String)> = conn
            .query_row(
                "SELECT close, ma20, signal FROM etf_signal
                 WHERE ts_code = ? AND trade_date = ?",
                [&s.ts_code, &s.trade_date],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .ok();
        match db_row {
            Some((db_close, db_ma20, db_signal)) => {
                let close_diff = (db_close - s.close).abs();
                let ma20_diff = (db_ma20 - s.ma20).abs();
                if close_diff > 0.001 || ma20_diff > 0.001 || db_signal != s.signal {
                    tracing::warn!(
                        "核对不一致 {}:  Rust({}, {}, {}) vs DB({}, {}, {})",
                        s.ts_code, s.close, s.ma20, s.signal,
                        db_close, db_ma20, db_signal
                    );
                    mismatches += 1;
                }
            }
            None => {
                tracing::warn!("核对: {} 在 etf_signal 表中无对应记录", s.ts_code);
                mismatches += 1;
            }
        }
    }
    Ok(mismatches)
}

/// 近 N 日走势(用于信号页面展示)
pub fn recent_signals(conn: &Connection, ts_code: &str, days: usize) -> Result<Vec<MaSignal>, String> {
    // 取最近 days + MA_WINDOW - 1 行, 滑动算 MA20
    let total = days + MA_WINDOW - 1;
    let mut stmt = conn
        .prepare(
            "SELECT trade_date, close FROM daily_bar
             WHERE ts_code = ? AND close IS NOT NULL
             ORDER BY trade_date DESC LIMIT ?",
        )
        .map_err(|e| format!("查询 {ts_code} 近期失败: {e}"))?;

    let rows: Vec<(String, f64)> = stmt
        .query_map([ts_code, total.to_string().as_str()], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?))
        })
        .map_err(|e| format!("读取 {ts_code} 近期失败: {e}"))?
        .collect::<Result<_, _>>()
        .map_err(|e| format!("收集 {ts_code} 近期失败: {e}"))?;

    if rows.len() < MA_WINDOW {
        return Ok(Vec::new());
    }

    // rows 倒序(最新在前), 反转为正序方便滑动窗口
    let all: Vec<(String, f64)> = rows.into_iter().rev().collect();
    let mut out = Vec::new();
    for i in (MA_WINDOW - 1)..all.len() {
        let window = &all[(i + 1 - MA_WINDOW)..=i];
        let ma20 = window.iter().map(|(_, c)| *c).sum::<f64>() / MA_WINDOW as f64;
        let (date, close) = &all[i];
        let close = *close;
        let deviation_pct = if ma20 > 0.0 { (close / ma20 - 1.0) * 100.0 } else { 0.0 };
        let signal = if close > ma20 { "BUY" } else { "WAIT" };
        out.push(MaSignal {
            ts_code: ts_code.to_string(),
            trade_date: date.clone(),
            close,
            ma20,
            deviation_pct,
            signal: signal.to_string(),
        });
    }
    // 取最新 days 条, 再次反转为倒序(最新在前)
    out.reverse();
    out.truncate(days);
    Ok(out)
}
