// MA20 信号 — Rust 自算,核对 etf_signal 表一致性
// 规则: 收盘价 > MA20 → BUY(持有), 否则 → WAIT(空仓)
// 无前视: 窗口只取当前行及之前 19 行, 不含未来数据

use rusqlite::Connection;

pub const MA_WINDOW: usize = 20;

// ── 信号分级阈值(偏离度 %, 绝对值)。集中于此,后续可迁配置 ──
/// 偏离度绝对值超过该值视为"强"信号(趋势明确)
pub const STRONG_DEV_PCT: f64 = 3.0;
/// 偏离度绝对值超过该值视为"中"信号
pub const MID_DEV_PCT: f64 = 1.0;
// 低于 MID_DEV_PCT 即为"弱"信号(贴着均线,方向模糊)

/// M4 三关防线规则(冷却期 / 规则检查 / 信号生效日)
pub mod guard_rules;

/// M1 量价因子(Q4 低换手 / Q1 动量 / Q6 相对强弱), 从 daily_bar 自算, 无前视
pub mod factors;

/// v8 默认监控池(兜底用):当 daily_bar 表为空或数据库不可用时使用。
/// 正常运行时优先用 watch_symbols() 从 daily_bar 动态枚举全部标的。
pub const WATCH_SYMBOLS: [&str; 4] = ["sh588000", "sz159915", "sh518880", "sh510300"];

/// 动态枚举当前数据库里所有可监控标的。
/// 从 daily_bar 读取 DISTINCT ts_code(按代码升序);若表为空或查询失败,
/// 回退到 WATCH_SYMBOLS 常量,保证任何环境下都有可用标的。
pub fn watch_symbols(conn: &Connection) -> Result<Vec<String>, String> {
    let mut stmt = conn
        .prepare("SELECT DISTINCT ts_code FROM daily_bar ORDER BY ts_code ASC")
        .map_err(|e| format!("读取标的列表失败: {e}"))?;
    let rows = stmt
        .query_map([], |r| r.get::<_, String>(0))
        .map_err(|e| format!("枚举标的失败: {e}"))?
        .collect::<Result<Vec<String>, _>>()
        .map_err(|e| format!("收集标的失败: {e}"))?;
    if rows.is_empty() {
        Ok(WATCH_SYMBOLS.iter().map(|s| s.to_string()).collect())
    } else {
        Ok(rows)
    }
}

/// 信号强度分级(基于收盘价偏离 MA 的幅度)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignalStrength {
    Weak,  // 贴着均线,方向模糊
    Mid,   // 温和背离
    Strong, // 明显趋势
}

impl SignalStrength {
    pub fn as_str(&self) -> &'static str {
        match self {
            SignalStrength::Weak => "弱",
            SignalStrength::Mid => "中",
            SignalStrength::Strong => "强",
        }
    }
}

/// 按偏离度绝对值归级
pub fn strength_of(deviation_pct: f64) -> SignalStrength {
    let d = deviation_pct.abs();
    if d >= STRONG_DEV_PCT {
        SignalStrength::Strong
    } else if d >= MID_DEV_PCT {
        SignalStrength::Mid
    } else {
        SignalStrength::Weak
    }
}

/// 由 close/ma 计算偏离度 %((close/ma - 1) * 100)
pub fn deviation(close: f64, ma: f64) -> f64 {
    if ma > 0.0 {
        (close / ma - 1.0) * 100.0
    } else {
        0.0
    }
}

/// 信号方向(close > ma → BUY, 否则 WAIT)
pub fn signal_of(close: f64, ma: f64) -> &'static str {
    if close > ma {
        "BUY"
    } else {
        "WAIT"
    }
}

/// 标的中文名(日报/页面展示用)
pub fn symbol_name(ts_code: &str) -> String {
    match ts_code {
        "sh588000" => "科创50ETF".to_string(),
        "sz159915" => "创业板ETF".to_string(),
        "sh518880" => "黄金ETF".to_string(),
        "sh510300" => "沪深300ETF".to_string(),
        // 扩展 ETF 简称(2026-08-15 扩大选股面)
        "sh510050" => "上证50ETF".to_string(),
        "sh510500" => "中证500ETF".to_string(),
        "sh512100" => "中证1000ETF".to_string(),
        "sz159949" => "创业板50ETF".to_string(),
        "sh512010" => "医药ETF".to_string(),
        "sh512690" => "酒ETF".to_string(),
        "sh512760" => "半导体ETF".to_string(),
        "sh512880" => "证券ETF".to_string(),
        "sh515030" => "新能源车ETF".to_string(),
        "sh515790" => "光伏ETF".to_string(),
        "sh516160" => "新能源ETF".to_string(),
        "sz159928" => "消费ETF".to_string(),
        "sz159992" => "创新药ETF".to_string(),
        "sh513100" => "纳指ETF".to_string(),
        "sh513500" => "标普500ETF".to_string(),
        // 扩展指数/ETF 简称(来自 daily_bar 枚举)
        "cybz" => "创业板指".to_string(),
        "hs300" => "沪深300".to_string(),
        "sh_cz" => "上证指数".to_string(),
        "sz50" => "上证50".to_string(),
        "sz_cz" => "深证成指".to_string(),
        "zz1000" => "中证1000".to_string(),
        "zz500" => "中证500".to_string(),
        "zz_qz" => "中证全指".to_string(),
        other => other.to_string(),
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
    pub strength: SignalStrength, // 信号强度(基于偏离度绝对值)
    /// 连续站上(close>ma)或跌破(close<ma) MA 的天数(最新日计入)。
    /// 正=连续站上, 负=连续跌破, 0=正好在均线上(无连续方向)。
    pub consec_above: i32,
}

/// 从 daily_bar 自算 MA20, 返回各标的最新一条信号。
/// 纯 Rust 计算, 不依赖 etf_signal 表(可用于核对)。
pub fn latest_signals<S: AsRef<str>>(conn: &Connection, symbols: &[S]) -> Result<Vec<MaSignal>, String> {
    let mut out = Vec::new();
    for sym in symbols {
        let signal = latest_signal_for(conn, sym.as_ref())?;
        if let Some(s) = signal {
            out.push(s);
        }
    }
    Ok(out)
}

pub fn latest_signal_for(conn: &Connection, ts_code: &str) -> Result<Option<MaSignal>, String> {
    // 取最近 MA_WINDOW + 60 个交易日的 close(多取用于连续站上/跌破计数)
    let fetch = MA_WINDOW + 60;
    let mut stmt = conn
        .prepare(
            "SELECT trade_date, close FROM daily_bar
             WHERE ts_code = ? AND close IS NOT NULL
             ORDER BY trade_date DESC LIMIT ?",
        )
        .map_err(|e| format!("查询 {ts_code} 失败: {e}"))?;

    let rows: Vec<(String, f64)> = stmt
        .query_map([ts_code, fetch.to_string().as_str()], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?))
        })
        .map_err(|e| format!("读取 {ts_code} 行失败: {e}"))?
        .collect::<Result<_, _>>()
        .map_err(|e| format!("收集 {ts_code} 失败: {e}"))?;

    if rows.len() < MA_WINDOW {
        return Ok(None); // 不足 20 日, 不出信号
    }

    // 数值健壮性: 序列含非有限值(脏数据)则不出信号, 避免污染 MA/偏离度
    if !rows.iter().all(|(_, c)| c.is_finite()) {
        return Ok(None);
    }

    // rows 是倒序(最新在前), 最新在 rows[0]
    let ma20 = rows.iter().take(MA_WINDOW).map(|(_, c)| c).sum::<f64>() / MA_WINDOW as f64;
    let trade_date = rows[0].0.clone();
    let close = rows[0].1;
    let deviation_pct = deviation(close, ma20);
    let signal = signal_of(close, ma20).to_string();

    // 连续站上/跌破天数: 需先算每条的 MA20(正序滑窗)
    let all: Vec<(String, f64)> = rows.into_iter().rev().collect(); // 正序
    let consec = consecutive_dir(&all, MA_WINDOW);

    Ok(Some(MaSignal {
        ts_code: ts_code.to_string(),
        trade_date,
        close,
        ma20,
        deviation_pct,
        signal,
        strength: strength_of(deviation_pct),
        consec_above: consec,
    }))
}

/// 计算"连续站上(close>ma)或跌破(close<ma) MA"的天数, 以最新交易日为起点往回数。
/// 正=连续站上, 负=连续跌破, 0=最新日正好收在均线上(无方向)或数据不足。
/// 内部对 all(正序, 最新在末位)做滑窗, 仅当窗口够 MA_WINDOW 才参与判定。
fn consecutive_dir(all: &[(String, f64)], window: usize) -> i32 {
    let n = all.len();
    if n < window {
        return 0;
    }
    // 末位(最新)方向
    let last_ma = mean(&all[(n - window)..n]);
    let last_close = all[n - 1].1;
    let mut prev_above = last_close > last_ma;
    let mut count = 1i32;
    // 从倒数第二日往回, 与上一条方向一致则累加(严格大于/小于等于判定)
    for i in (window..(n - 1)).rev() {
        let ma = mean(&all[(i + 1 - window)..=i]);
        let above = all[i].1 > ma;
        if above == prev_above {
            count += 1;
            prev_above = above;
        } else {
            break;
        }
    }
    if prev_above {
        count
    } else {
        -count
    }
}

/// 切片均值(辅助)
fn mean(s: &[(String, f64)]) -> f64 {
    if s.is_empty() {
        0.0
    } else {
        s.iter().map(|(_, c)| *c).sum::<f64>() / s.len() as f64
    }
}

/// 核对: Rust 自算 vs etf_signal 表, 返回不一致数(0 = 完全一致)
pub fn verify_against_table<S: AsRef<str>>(conn: &Connection, symbols: &[S]) -> Result<usize, String> {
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

    // 数值健壮性: 含非有限值则不参与信号序列(脏数据隔离)
    if !rows.iter().all(|(_, c)| c.is_finite()) {
        return Ok(Vec::new());
    }

    // rows 倒序(最新在前), 反转为正序方便滑动窗口
    let all: Vec<(String, f64)> = rows.into_iter().rev().collect();
    let last_idx = all.len() - 1; // 最新日索引(用于连续方向计数)
    let mut out = Vec::new();
    for i in (MA_WINDOW - 1)..all.len() {
        let window = &all[(i + 1 - MA_WINDOW)..=i];
        let ma20 = window.iter().map(|(_, c)| *c).sum::<f64>() / MA_WINDOW as f64;
        let (date, close) = &all[i];
        let close = *close;
        let deviation_pct = deviation(close, ma20);
        let signal = signal_of(close, ma20).to_string();
        // 仅最新一条计算连续站上/跌破天数(历史条无需, 避免 O(n^2))
        let consec = if i == last_idx {
            consecutive_dir(&all, MA_WINDOW)
        } else {
            0
        };
        out.push(MaSignal {
            ts_code: ts_code.to_string(),
            trade_date: date.clone(),
            close,
            ma20,
            deviation_pct,
            signal,
            strength: strength_of(deviation_pct),
            consec_above: consec,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strength_buckets() {
        assert_eq!(strength_of(0.5), SignalStrength::Weak);
        assert_eq!(strength_of(-0.9), SignalStrength::Weak);
        assert_eq!(strength_of(1.0), SignalStrength::Mid);
        assert_eq!(strength_of(-2.9), SignalStrength::Mid);
        assert_eq!(strength_of(3.0), SignalStrength::Strong);
        assert_eq!(strength_of(-6.27), SignalStrength::Strong);
    }

    #[test]
    fn deviation_and_signal() {
        assert!((deviation(1.833, 1.821) - 0.6591).abs() < 1e-3);
        assert_eq!(signal_of(1.833, 1.821), "BUY");
        assert_eq!(signal_of(3.0, 3.5), "WAIT");
    }

    #[test]
    fn consecutive_dir_detects_streak() {
        // 前 25 日低价(8.0), 后 5 日站上(9.0 > 局部 MA)
        let mut all: Vec<(String, f64)> = Vec::new();
        for i in 0..25 {
            all.push((format!("2024-01-{:02}", i), 8.0));
        }
        for i in 25..30 {
            all.push((format!("2024-02-{:02}", i), 9.0));
        }
        let c = consecutive_dir(&all, MA_WINDOW);
        assert!(c > 0, "最新应连续站上, got {c}");
        assert_eq!(c, 5, "最新连续 5 日站上 MA, got {c}");
    }

    #[test]
    fn consecutive_dir_negative_streak() {
        // 前 25 日递增(明确站上), 后 4 日跌破(9.0 < 局部 MA)
        let mut all: Vec<(String, f64)> = Vec::new();
        for i in 0..25 {
            all.push((format!("2024-01-{:02}", i), 10.0 + i as f64 * 0.05));
        }
        for i in 25..29 {
            all.push((format!("2024-02-{:02}", i), 9.0));
        }
        let c = consecutive_dir(&all, MA_WINDOW);
        assert!(c < 0, "最新应连续跌破, got {c}");
        assert_eq!(c, -4, "最新连续 4 日跌破 MA, got {c}");
    }

    #[test]
    fn robustness_non_finite_safe() {
        // 纯函数层对 NaN/Inf 不 panic(守卫在 latest_signal_for/recent_signals 取数后拦截)
        // 这里验证下游可能被注入非有限值时的纯函数行为确定性
        let d = deviation(f64::NAN, 1.0);
        assert!(d.is_nan() || d.is_finite(), "deviation 不应 panic");
        // strength_of(NaN): NaN.abs() 比较全 false → 归 Weak, 不 panic
        assert_eq!(strength_of(f64::NAN), SignalStrength::Weak);
        // signal_of(NaN, ma): NaN > ma 为 false → WAIT, 不 panic
        assert_eq!(signal_of(f64::NAN, 1.0), "WAIT");
        assert_eq!(signal_of(f64::INFINITY, 1.0), "BUY");

        // consecutive_dir 对含 NaN 的序列不应 panic(下方执行即验证)
        let mut all: Vec<(String, f64)> = Vec::new();
        for i in 0..25 {
            all.push((format!("2024-01-{:02}", i), 10.0));
        }
        all[10].1 = f64::NAN; // 注入脏值
        let _ = consecutive_dir(&all, MA_WINDOW); // 不 panic 即通过
    }
}
