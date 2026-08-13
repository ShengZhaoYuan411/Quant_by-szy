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

// ── SVG 图表数据(服务端内联 SVG, 零前端依赖) ──

/// 供 askama 模板渲染内联 SVG 折线图的预处理数据。
/// 坐标已按 viewBox 缩放, 模板只做字符串拼接。
#[derive(Debug, Clone)]
pub struct ChartData {
    pub close_points: String, // "x,y x,y ..."
    pub ma20_points: String,
    pub y_ticks: Vec<YTick>,
    pub x_labels: Vec<XLabel>,
}

#[derive(Debug, Clone)]
pub struct YTick {
    pub y: f64,
    pub label_y: f64, // 文本基线 y(比线低 3px, 预存避免模板算术)
    pub label: String,
}

#[derive(Debug, Clone)]
pub struct XLabel {
    pub x: f64,
    pub label: String, // "MM-DD"
}

const CHART_W: f64 = 600.0;
const CHART_H: f64 = 200.0;
const CHART_PAD_L: f64 = 8.0;
const CHART_PAD_R: f64 = 8.0;
const CHART_PAD_T: f64 = 14.0;
const CHART_PAD_B: f64 = 28.0;

/// 取近 days 日的 close+MA20 序列, 转成 SVG 坐标。
/// 返回 None 表示数据不足(少于 2 日)。
pub fn chart_svg_data(conn: &Connection, ts_code: &str, days: usize) -> Result<Option<ChartData>, String> {
    let sigs = recent_signals(conn, ts_code, days)?; // 最新在前
    if sigs.len() < 2 {
        return Ok(None);
    }
    let pts: Vec<&MaSignal> = sigs.iter().rev().collect(); // 正序

    // 全序列 min/max(close 与 ma20 合并考虑), 留 4% 上下余量
    let mut min_v = f64::MAX;
    let mut max_v = f64::MIN;
    for p in &pts {
        min_v = min_v.min(p.close).min(p.ma20);
        max_v = max_v.max(p.close).max(p.ma20);
    }
    let span = (max_v - min_v).max(1e-9);
    let pad = span * 0.04;
    min_v -= pad;
    max_v += pad;

    let plot_w = CHART_W - CHART_PAD_L - CHART_PAD_R;
    let plot_h = CHART_H - CHART_PAD_T - CHART_PAD_B;
    let n = pts.len();

    let scale = |v: f64, i: usize| -> (f64, f64) {
        let x = CHART_PAD_L + plot_w * i as f64 / (n - 1) as f64;
        let y = CHART_PAD_T + plot_h * (max_v - v) / (max_v - min_v);
        (x, y)
    };

    let mut close_pts = Vec::with_capacity(n);
    let mut ma20_pts = Vec::with_capacity(n);
    for (i, p) in pts.iter().enumerate() {
        let (x, yc) = scale(p.close, i);
        let (_, ym) = scale(p.ma20, i);
        close_pts.push(format!("{x:.1},{yc:.1}"));
        ma20_pts.push(format!("{x:.1},{ym:.1}"));
    }

    // y 轴 4 个刻度(从上到下)
    let mut y_ticks = Vec::new();
    for k in 0..4 {
        let v = max_v - span_total(max_v, min_v) * k as f64 / 3.0;
        let (_, y) = scale(v, 0);
        y_ticks.push(YTick { y, label_y: y + 3.0, label: format!("{v:.3}") });
    }

    // x 轴首/中/尾 3 个日期标签
    let label_idx = [0usize, n / 2, n - 1];
    let mut x_labels = Vec::new();
    for &i in &label_idx {
        let (x, _) = scale(0.0, i);
        let date = &pts[i].trade_date;
        let short = if date.len() >= 10 { &date[5..10] } else { date };
        x_labels.push(XLabel { x, label: short.to_string() });
    }

    Ok(Some(ChartData {
        close_points: close_pts.join(" "),
        ma20_points: ma20_pts.join(" "),
        y_ticks,
        x_labels,
    }))
}

/// 注意: y 轴刻度用的 total span 应包含 padding, 与 scale 的 min/max 一致
fn span_total(max_v: f64, min_v: f64) -> f64 {
    max_v - min_v
}
