// 信号面板路由:4 标的 MA20 信号 + 近 5 日走势 + Rust/DB 核对

use axum::response::Html;
use askama::Template;
use crate::AppState;
use crate::strategy;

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

    pub struct SignalCard {
        pub ts_code: String,
        pub trade_date: String,
        pub close: String,
        pub ma20: String,
        pub deviation: String,
        pub signal: String,
        pub recent: Vec<RecentDay>,
    }

    pub struct RecentDay {
        pub date: String,
        pub close: String,
        pub ma20: String,
        pub signal: String,
    }

    pub fn from(sig: &strategy::MaSignal, recent: &[strategy::MaSignal]) -> SignalCard {
        SignalCard {
            ts_code: sig.ts_code.clone(),
            trade_date: sig.trade_date.clone(),
            close: format!("{:.3}", sig.close),
            ma20: format!("{:.3}", sig.ma20),
            deviation: format!("{:+.2}%", sig.deviation_pct),
            signal: sig.signal.clone(),
            recent: recent
                .iter()
                .map(|r| RecentDay {
                    date: r.trade_date.clone(),
                    close: format!("{:.3}", r.close),
                    ma20: format!("{:.3}", r.ma20),
                    signal: r.signal.clone(),
                })
                .collect(),
        }
    }
}

pub async fn signal_page(state: axum::extract::State<AppState>) -> Html<String> {
    let conn = match state.db.conn.lock() {
        Ok(c) => c,
        Err(e) => return Html(format!("数据库锁失败: {e}")),
    };

    let mut cards = Vec::new();
    for sym in strategy::WATCH_SYMBOLS {
        if let Ok(Some(latest)) = strategy::latest_signal_for(&conn, &sym) {
            let recent = strategy::recent_signals(&conn, &sym, 5).unwrap_or_default();
            cards.push(signal_view::from(&latest, &recent));
        }
    }

    let mismatches = strategy::verify_against_table(&conn, &strategy::WATCH_SYMBOLS).unwrap_or(999);

    let tmpl = SignalTemplate {
        today: chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        signals: cards,
        verify_ok: mismatches == 0,
        verify_mismatches: mismatches,
    };

    Html(tmpl.render().unwrap_or_else(|e| format!("模板渲染失败: {e}")))
}
