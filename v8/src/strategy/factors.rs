// M1 — 量价因子骨架(Rust 自算, 零外部依赖, 无前视)
//
// 复现策划书 §5 M1 指定的量价因子, 全部从 daily_bar 计算, 只用当日及之前数据:
//   · Q4 低换手  (low turnover)  — 换手 = 成交量 / 近 20 日成交量均值;
//                                   再用近 60 日换手分布做 z 值, 越负 = 越缩量(低换手)。
//   · Q1 动量    (momentum)      — 近 20 / 60 日收益率(close/close_N日前 - 1)。
//   · Q6 相对强弱 (relative strength, 重定义) — close / 近 60 日 MA - 1,
//                                    即价格相对自身中期趋势的强弱位置。
//
// 因子结论并入 strength 体系风格: 每个因子给出量值 + 标签 + 色调(利好/中性/利空)。
// 无前视: 所有窗口只取当前行及之前, 不含未来数据。

use rusqlite::Connection;

/// 成交量均线窗口(低换手比率分母)
pub const VOL_MA_WINDOW: usize = 20;
/// 低换手 z 值参照窗口(近 60 日换手分布)
pub const TURNOVER_Z_WINDOW: usize = 60;
/// 短期动量窗口(交易日)
pub const MOM_SHORT: usize = 20;
/// 长期动量窗口(交易日)
pub const MOM_LONG: usize = 60;
/// 相对强弱均线窗口(交易日)
pub const MA60_WINDOW: usize = 60;

/// 单标的因子快照
#[derive(Debug, Clone)]
pub struct Factors {
    pub ts_code: String,
    pub trade_date: String,

    // ── Q4 低换手 ──
    /// 换手比率 = 当日成交量 / 近 20 日成交量均值(>1 放量, <1 缩量)。
    /// 无成交量数据时为 NaN。
    pub turnover_ratio: f64,
    /// 低换手 z 值 = (当日换手 - 近 60 日换手均值) / 标准差(越负越缩量)。
    /// 近 60 日换手无波动或缺失时为 NaN。
    pub turnover_z: f64,

    // ── Q1 动量 ──
    /// 短期动量 = 近 20 日收益率(%)。
    pub momentum_short: f64,
    /// 长期动量 = 近 60 日收益率(%)。
    pub momentum_long: f64,

    // ── Q6 相对强弱(重定义) ──
    /// 相对强弱 = close / 近 60 日 MA - 1(%), 价格相对中期趋势的位置。
    pub rel_strength: f64,
}

/// 因子色调(利好 / 中性 / 利空), 供页面着色, 与 strength 体系同构。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Good,    // 利好(本 app 约定着色为红/pos)
    Neutral, // 中性
    Bad,     // 利空(着色为绿/neg)
}

impl Factors {
    /// 低换手标签: 缩量(低换手) / 常态 / 放量 / 无量数据。
    pub fn turnover_label(&self) -> &'static str {
        if self.turnover_z.is_nan() {
            return "无量数据";
        }
        if self.turnover_z <= -1.0 {
            "低换手(缩量)"
        } else if self.turnover_z >= 1.0 {
            "放量"
        } else {
            "常态"
        }
    }

    /// 低换手色调: 越缩量越利好(红)。
    pub fn turnover_tone(&self) -> Tone {
        if self.turnover_z.is_nan() {
            return Tone::Neutral;
        }
        if self.turnover_z <= -1.0 {
            Tone::Good
        } else if self.turnover_z >= 1.0 {
            Tone::Bad
        } else {
            Tone::Neutral
        }
    }

    /// 动量标签: 强 / 中 / 弱(按长期动量)。
    pub fn momentum_label(&self) -> &'static str {
        if self.momentum_long >= 0.03 {
            "强"
        } else if self.momentum_long <= -0.03 {
            "弱"
        } else {
            "中"
        }
    }

    /// 动量色调: 上涨利好(红)。
    pub fn momentum_tone(&self) -> Tone {
        if self.momentum_long >= 0.03 {
            Tone::Good
        } else if self.momentum_long <= -0.03 {
            Tone::Bad
        } else {
            Tone::Neutral
        }
    }

    /// 相对强弱标签: 强 / 中 / 弱(按相对中期趋势位置)。
    pub fn rel_label(&self) -> &'static str {
        if self.rel_strength >= 0.05 {
            "强"
        } else if self.rel_strength <= -0.05 {
            "弱"
        } else {
            "中"
        }
    }

    /// 相对强弱色调: 站上中期趋势利好(红)。
    pub fn rel_tone(&self) -> Tone {
        if self.rel_strength >= 0.05 {
            Tone::Good
        } else if self.rel_strength <= -0.05 {
            Tone::Bad
        } else {
            Tone::Neutral
        }
    }
}

/// 由色调映射到模板 CSS class(pos/neg/空)。
pub fn tone_class(t: Tone) -> &'static str {
    match t {
        Tone::Good => "pos",
        Tone::Bad => "neg",
        Tone::Neutral => "",
    }
}

/// 取最近若干交易日的 (trade_date, close, volume) 序列(正序, 最新在末位)。
/// volume 可能为 NULL(老数据无该列), 以 Option 表示。
fn fetch_bars(conn: &Connection, ts_code: &str, limit: usize) -> Result<Vec<(String, f64, Option<f64>)>, String> {
    let mut stmt = conn
        .prepare(
            "SELECT trade_date, close, volume FROM daily_bar
             WHERE ts_code = ? AND close IS NOT NULL
             ORDER BY trade_date DESC LIMIT ?",
        )
        .map_err(|e| format!("查询因子数据 {ts_code} 失败: {e}"))?;

    let rows: Vec<(String, f64, Option<f64>)> = stmt
        .query_map([ts_code, limit.to_string().as_str()], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?, r.get::<_, Option<f64>>(2)?))
        })
        .map_err(|e| format!("读取因子行 {ts_code} 失败: {e}"))?
        .collect::<Result<_, _>>()
        .map_err(|e| format!("收集因子行 {ts_code} 失败: {e}"))?;

    // 倒序(最新在前) → 正序(最新在末位), 方便按索引滑窗
    let mut out: Vec<(String, f64, Option<f64>)> = rows.into_iter().rev().collect();
    // 去掉尾部(最新)任何 close 非有限脏值, 保证末位可用
    while let Some((_, c, _)) = out.last() {
        if !c.is_finite() {
            out.pop();
        } else {
            break;
        }
    }
    Ok(out)
}

/// 切片均值(忽略 None / 非有限)
fn mean_opt(s: &[Option<f64>]) -> Option<f64> {
    let mut sum = 0.0;
    let mut n = 0;
    for v in s {
        if let Some(x) = v {
            if x.is_finite() {
                sum += *x;
                n += 1;
            }
        }
    }
    if n > 0 {
        Some(sum / n as f64)
    } else {
        None
    }
}

/// 切片样本标准差(忽略 None / 非有限); 返回 None 表示不足或全等。
fn std_opt(s: &[Option<f64>], mean: f64) -> Option<f64> {
    let mut acc = 0.0;
    let mut n = 0;
    for v in s {
        if let Some(x) = v {
            if x.is_finite() {
                let d = x - mean;
                acc += d * d;
                n += 1;
            }
        }
    }
    if n > 1 {
        Some((acc / (n - 1) as f64).sqrt())
    } else {
        None
    }
}

/// 计算低换手因子(换手比率 + z 值)。
/// 需要近 VOL_MA_WINDOW 日成交量齐全且为正; 否则比率 = NaN。
/// z 值需近 TURNOVER_Z_WINDOW 日成交量有波动; 否则 = NaN。
fn compute_turnover(vols: &[Option<f64>], n: usize) -> (f64, f64) {
    let last = n - 1;
    let vol_today = match vols[last] {
        Some(v) if v.is_finite() && v > 0.0 => v,
        _ => return (f64::NAN, f64::NAN),
    };

    // 换手比率: 近 20 日均值
    let ratio = if n >= VOL_MA_WINDOW {
        match mean_opt(&vols[(n - VOL_MA_WINDOW)..n]) {
            Some(m) if m > 0.0 => vol_today / m,
            _ => f64::NAN,
        }
    } else {
        f64::NAN
    };

    // z 值: 近 60 日分布
    let z = if n >= TURNOVER_Z_WINDOW {
        let window = &vols[(n - TURNOVER_Z_WINDOW)..n];
        match mean_opt(window) {
            Some(m) => match std_opt(window, m) {
                Some(s) if s > 0.0 => (vol_today - m) / s,
                _ => f64::NAN,
            },
            None => f64::NAN,
        }
    } else {
        f64::NAN
    };

    (ratio, z)
}

/// 单标的因子快照: 从 daily_bar 计算 Q4 低换手 / Q1 动量 / Q6 相对强弱。
/// 数据不足(少于 MOM_LONG+1 个交易日)返回 Ok(None)(降级, 不报错)。
/// 成交量缺失时低换手因子为 NaN, 其余因子正常计算。
pub fn factors_for(conn: &Connection, ts_code: &str) -> Result<Option<Factors>, String> {
    // 需取到 MOM_LONG 日前, 再多留缓冲; z 窗口(60)与动量(60)取最大, 加 20 缓冲
    let limit = MOM_LONG + 20;
    let bars = fetch_bars(conn, ts_code, limit)?;
    let n = bars.len();
    if n < MOM_LONG + 1 {
        return Ok(None); // 不足 61 日, 不出因子
    }

    let closes: Vec<f64> = bars.iter().map(|(_, c, _)| *c).collect();
    let vols: Vec<Option<f64>> = bars.iter().map(|(_, _, v)| *v).collect();

    let last = n - 1;
    let close_t = closes[last];
    let trade_date = bars[last].0.clone();

    // Q1 动量: 近 20 / 60 日收益率
    let momentum_short = if n > MOM_SHORT {
        let base = closes[last - MOM_SHORT];
        if base > 0.0 { close_t / base - 1.0 } else { f64::NAN }
    } else {
        f64::NAN
    };
    let momentum_long = if n > MOM_LONG {
        let base = closes[last - MOM_LONG];
        if base > 0.0 { close_t / base - 1.0 } else { f64::NAN }
    } else {
        f64::NAN
    };

    // Q6 相对强弱: close / 近 60 日 MA - 1
    let rel_strength = if n >= MA60_WINDOW {
        let window = &closes[(n - MA60_WINDOW)..n];
        let m = window.iter().copied().sum::<f64>() / window.len() as f64;
        if m > 0.0 { close_t / m - 1.0 } else { f64::NAN }
    } else {
        f64::NAN
    };

    // Q4 低换手
    let (turnover_ratio, turnover_z) = compute_turnover(&vols, n);

    Ok(Some(Factors {
        ts_code: ts_code.to_string(),
        trade_date,
        turnover_ratio,
        turnover_z,
        momentum_short,
        momentum_long,
        rel_strength,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusqlite::Connection;

    /// 建内存表并灌入 (date, close, volume) 序列
    fn setup() -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE daily_bar (
                ts_code TEXT NOT NULL,
                trade_date TEXT NOT NULL,
                open REAL, high REAL, low REAL, close REAL,
                volume REAL, amount REAL, amount2 REAL, adj_factor REAL,
                PRIMARY KEY (ts_code, trade_date)
            )",
        )
        .unwrap();
        conn
    }

    /// 插入线性上涨的 close 与给定 volume 序列(日期 2024-01-01 起)
    fn insert(conn: &Connection, ts: &str, closes: &[f64], vols: &[Option<f64>]) {
        for (i, (c, v)) in closes.iter().zip(vols.iter()).enumerate() {
            let day = i + 1;
            let date = format!("2024-01-{day:02}");
            conn.execute(
                "INSERT INTO daily_bar (ts_code, trade_date, close, volume) VALUES (?,?,?,?)",
                (ts, date, *c, *v),
            )
            .unwrap();
        }
    }

    #[test]
    fn momentum_up_when_price_rises() {
        let conn = setup();
        // 61 日: close 1.00 → 1.10 线性, 涨幅 10%
        let closes: Vec<f64> = (0..61).map(|i| 1.0 + i as f64 * 0.10 / 60.0).collect();
        let vols: Vec<Option<f64>> = vec![Some(1000.0); 61];
        insert(&conn, "X", &closes, &vols);

        let f = factors_for(&conn, "X").unwrap().expect("应有因子");
        // 近 60 日收益率 ≈ 1.10/1.00 - 1 = 0.10
        assert!((f.momentum_long - 0.10).abs() < 1e-6, "mom_long={}", f.momentum_long);
        // 近 20 日: close[60]/close[40] -1 = 1.10/1.0667-1 ≈ 0.03125
        assert!(f.momentum_short > 0.0, "短期动量应为正, got {}", f.momentum_short);
        // 相对强弱: close/MA60 -1 > 0(上涨中价格高于中期均线)
        assert!(f.rel_strength > 0.0, "rel_strength 应为正, got {}", f.rel_strength);
        // 动量标签应为"强"
        assert_eq!(f.momentum_label(), "强");
    }

    #[test]
    fn low_turnover_detected_when_volume_drops() {
        let conn = setup();
        let closes: Vec<f64> = vec![10.0; 61]; // 价格平稳, 排除动量干扰
        // 近 60 日成交量围绕 1000 波动, 今日骤降到 100(明显缩量)
        let mut vols: Vec<Option<f64>> = (0..61) // 占位
            .map(|i| Some(1000.0 + ((i % 3) as f64 - 1.0) * 50.0))
            .collect();
        vols[60] = Some(100.0);
        insert(&conn, "Y", &closes, &vols);

        let f = factors_for(&conn, "Y").unwrap().expect("应有因子");
        // 低换手: 今日 100 远小于均值 ~1000 → z 显著为负
        assert!(f.turnover_z < 0.0, "turnover_z 应为负(缩量), got {}", f.turnover_z);
        assert!(f.turnover_z <= -1.0, "应为低换手区间, got {}", f.turnover_z);
        assert_eq!(f.turnover_label(), "低换手(缩量)");
        assert_eq!(f.turnover_tone(), Tone::Good);
        // 比率 = 100 / 近 20 日均值(<1)
        assert!(f.turnover_ratio < 1.0, "turnover_ratio 应<1, got {}", f.turnover_ratio);
    }

    #[test]
    fn high_turnover_detected_when_volume_spikes() {
        let conn = setup();
        let closes: Vec<f64> = vec![10.0; 61];
        let mut vols: Vec<Option<f64>> = (0..61)
            .map(|i| Some(1000.0 + ((i % 3) as f64 - 1.0) * 50.0))
            .collect();
        vols[60] = Some(3000.0); // 今日放量
        insert(&conn, "Z", &closes, &vols);

        let f = factors_for(&conn, "Z").unwrap().expect("应有因子");
        assert!(f.turnover_z > 0.0, "turnover_z 应为正(放量), got {}", f.turnover_z);
        assert_eq!(f.turnover_label(), "放量");
        assert_eq!(f.turnover_tone(), Tone::Bad);
    }

    #[test]
    fn insufficient_data_returns_none() {
        let conn = setup();
        let closes: Vec<f64> = vec![10.0; 10]; // 仅 10 日, 不足 61
        let vols: Vec<Option<f64>> = vec![Some(1000.0); 10];
        insert(&conn, "S", &closes, &vols);

        assert!(factors_for(&conn, "S").unwrap().is_none());
    }

    #[test]
    fn missing_volume_yields_nan_turnover_but_other_factors_ok() {
        let conn = setup();
        let closes: Vec<f64> = (0..61).map(|i| 1.0 + i as f64 * 0.001).collect();
        let vols: Vec<Option<f64>> = vec![None; 61]; // 无成交量数据
        insert(&conn, "N", &closes, &vols);

        let f = factors_for(&conn, "N").unwrap().expect("应有因子");
        assert!(f.turnover_ratio.is_nan());
        assert!(f.turnover_z.is_nan());
        assert_eq!(f.turnover_label(), "无量数据");
        // 动量 / 相对强弱仍应正常
        assert!(f.momentum_long.is_finite() && f.momentum_long > 0.0);
        assert!(f.rel_strength.is_finite());
    }

    #[test]
    fn rel_strength_sign_follows_trend() {
        let conn = setup();
        // 下跌行情: close 从 10 → 9, 价格应低于中期均线 → rel_strength < 0
        let closes: Vec<f64> = (0..61).map(|i| 10.0 - i as f64 * 1.0 / 60.0).collect();
        let vols: Vec<Option<f64>> = vec![Some(1000.0); 61];
        insert(&conn, "D", &closes, &vols);

        let f = factors_for(&conn, "D").unwrap().expect("应有因子");
        assert!(f.rel_strength < 0.0, "下跌中 rel_strength 应为负, got {}", f.rel_strength);
        assert!(f.momentum_long < 0.0, "下跌中动量应为负, got {}", f.momentum_long);
        assert_eq!(f.rel_label(), "弱");
        assert_eq!(f.momentum_tone(), Tone::Bad);
    }
}
