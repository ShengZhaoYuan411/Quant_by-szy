// 信号面板路由:4 标的 MA20 信号 + 日线曲线(SVG) + 近 5 日走势 + Rust/DB 核对

use axum::response::Html;
use askama::Template;
use crate::AppState;
use crate::strategy;
use crate::strategy::factors;

/// 曲线显示窗口(交易日)
const CHART_DAYS: usize = 60;

#[derive(Template)]
#[template(path = "signal.html")]
pub struct SignalTemplate {
    pub today: String,
    pub signals: Vec<signal_view::SignalCard>,
    pub verify_ok: bool,
    pub verify_mismatches: usize,
}

mod signal_view {
    use super::strategy;
    use super::strategy::factors::{self, Factors};

    pub struct SignalCard {
        pub ts_code: String,
        pub name: String,
        pub trade_date: String,
        pub close: String,
        pub ma20: String,
        pub deviation: String,
        pub deviation_pos: bool, // true = 站上(红/正), false = 之下
        pub signal: String,
        pub strength: String,
        /// 连续站上/跌破 MA20 天数(正=站上, 负=跌破, 0=未明)
        pub consec_above: i32,
        /// consec_above 的绝对值(模板展示用)
        pub consec_abs: i32,
        /// 信号变化:前一日信号 → 当日信号(None = 无变化)
        pub change_from: Option<String>,
        pub change_to: Option<String>,
        pub chart: Option<strategy::ChartData>,
        pub recent: Vec<RecentDay>,
        /// M1 量价因子快照(低换手 / 动量 / 相对强弱); 数据不足时为 None
        pub factors: Option<FactorView>,
    }

    /// 因子展示视图(已格式化的字符串 + 色调 class)
    pub struct FactorView {
        pub turnover_ratio: String,
        pub turnover_label: String,
        pub turnover_tone: String,
        pub momentum_short: String,
        pub momentum_long: String,
        pub momentum_label: String,
        pub momentum_tone: String,
        pub rel_strength: String,
        pub rel_label: String,
        pub rel_tone: String,
    }

    impl FactorView {
        fn from_factors(f: &Factors) -> FactorView {
            FactorView {
                turnover_ratio: if f.turnover_ratio.is_finite() {
                    format!("{:.2}", f.turnover_ratio)
                } else {
                    "—".to_string()
                },
                turnover_label: f.turnover_label().to_string(),
                turnover_tone: factors::tone_class(f.turnover_tone()).to_string(),
                momentum_short: if f.momentum_short.is_finite() {
                    format!("{:+.2}%", f.momentum_short * 100.0)
                } else {
                    "—".to_string()
                },
                momentum_long: if f.momentum_long.is_finite() {
                    format!("{:+.2}%", f.momentum_long * 100.0)
                } else {
                    "—".to_string()
                },
                momentum_label: f.momentum_label().to_string(),
                momentum_tone: factors::tone_class(f.momentum_tone()).to_string(),
                rel_strength: if f.rel_strength.is_finite() {
                    format!("{:+.2}%", f.rel_strength * 100.0)
                } else {
                    "—".to_string()
                },
                rel_label: f.rel_label().to_string(),
                rel_tone: factors::tone_class(f.rel_tone()).to_string(),
            }
        }
    }

    pub struct RecentDay {
        pub date: String,
        pub close: String,
        pub ma20: String,
        pub signal: String,
    }

    pub fn from(
        sig: &strategy::MaSignal,
        recent: &[strategy::MaSignal],
        chart: Option<strategy::ChartData>,
        factors: Option<&Factors>,
    ) -> SignalCard {
        // recent 最新在前: [0] = 当日, [1] = 前一日
        let (change_from, change_to) = if recent.len() >= 2 && recent[0].signal != recent[1].signal {
            (Some(recent[1].signal.clone()), Some(recent[0].signal.clone()))
        } else {
            (None, None)
        };

        SignalCard {
            ts_code: sig.ts_code.clone(),
            name: strategy::symbol_name(&sig.ts_code).to_string(),
            trade_date: sig.trade_date.clone(),
            close: format!("{:.3}", sig.close),
            ma20: format!("{:.3}", sig.ma20),
            deviation: format!("{:+.2}%", sig.deviation_pct),
            deviation_pos: sig.deviation_pct >= 0.0,
            signal: sig.signal.clone(),
            strength: sig.strength.as_str().to_string(),
            consec_above: sig.consec_above,
            consec_abs: sig.consec_above.abs(),
            change_from,
            change_to,
            chart,
            recent: recent
                .iter()
                .map(|r| RecentDay {
                    date: r.trade_date.clone(),
                    close: format!("{:.3}", r.close),
                    ma20: format!("{:.3}", r.ma20),
                    signal: r.signal.clone(),
                })
                .collect(),
            factors: factors.map(FactorView::from_factors),
        }
    }
}

pub async fn signal_page(state: axum::extract::State<AppState>) -> Html<String> {
    let conn = match state.db.conn.lock() {
        Ok(c) => c,
        Err(e) => return Html(format!("数据库锁失败: {e}")),
    };

    let syms: Vec<String> = strategy::watch_symbols(&conn)
        .unwrap_or_else(|_| strategy::WATCH_SYMBOLS.iter().map(|s| s.to_string()).collect());
    let mut cards = Vec::new();
    for sym in &syms {
        if let Ok(Some(latest)) = strategy::latest_signal_for(&conn, sym) {
            let recent = strategy::recent_signals(&conn, sym, 5).unwrap_or_default();
            let chart = strategy::chart_svg_data(&conn, sym, CHART_DAYS).ok().flatten();
            let factors = factors::factors_for(&conn, sym).ok().flatten();
            cards.push(signal_view::from(&latest, &recent, chart, factors.as_ref()));
        }
    }

    let mismatches = strategy::verify_against_table(&conn, &syms).unwrap_or(999);

    let tmpl = SignalTemplate {
        today: chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        signals: cards,
        verify_ok: mismatches == 0,
        verify_mismatches: mismatches,
    };

    Html(tmpl.render().unwrap_or_else(|e| format!("模板渲染失败: {e}")))
}
