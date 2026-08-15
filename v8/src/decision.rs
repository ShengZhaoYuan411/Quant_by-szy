// ETF 交易辅助系统 v8 — 决策引擎(系统给建议,人负责执行)
//
// 目标: 把 MA20 信号、量价因子、AI 状态、持仓/风控整合成一张“买卖决策卡”。
// 这不是自动交易: 只输出建议、参考价、建议份额; 最终下单由人在券商执行。

use rusqlite::Connection;

use crate::ai::{regime_for, Regime};
use crate::config::Config;
use crate::ledger::{open_positions, position_for};
use crate::strategy::factors::{self, Tone};
use crate::strategy::{latest_signal_for, symbol_name, watch_symbols};

/// 决策动作(页面展示 + 后续防线/指令单复用)
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    Buy,
    Sell,
    Reduce,
    Hold,
    Wait,
}

impl Action {
    pub fn as_str(&self) -> &'static str {
        match self {
            Action::Buy => "BUY",
            Action::Sell => "SELL",
            Action::Reduce => "REDUCE",
            Action::Hold => "HOLD",
            Action::Wait => "WAIT",
        }
    }
}

/// 单标的决策卡
#[derive(Debug, Clone)]
pub struct Decision {
    pub ts_code: String,
    pub name: String,
    pub trade_date: String,
    pub close: f64,
    pub ma20: f64,
    pub signal: String,
    pub strength: String,
    pub score: i32,
    pub action: String,
    pub price: f64,
    pub qty: i64,
    pub reasons: Vec<String>,
    pub has_position: bool,
    pub pnl_pct: Option<f64>,
    pub regime: Option<String>,
    pub turnover_label: Option<String>,
    pub momentum_label: Option<String>,
    pub rel_label: Option<String>,
}

/// 回测结果(简单 MA20 规则, 无手续费, 全仓进出)
#[derive(Debug, Clone)]
pub struct BacktestResult {
    pub ts_code: String,
    pub name: String,
    pub trades: i64,
    pub win_rate: f64,
    pub total_return: f64,
    pub buy_hold_return: f64,
    pub max_drawdown: f64,
    pub final_note: String,
}

/// 获取当前所有标的的决策建议(按评分降序)
pub fn compute_decisions(conn: &Connection, cfg: &Config) -> Result<Vec<Decision>, String> {
    let syms = watch_symbols(conn).unwrap_or_else(|_| crate::strategy::WATCH_SYMBOLS.iter().map(|s| s.to_string()).collect());
    let positions = open_positions(conn).unwrap_or_default();
    let total_mv: f64 = positions.iter().map(|p| p.market_value).sum();
    let free_cash = (cfg.trade.initial_cash - total_mv).max(0.0);

    let mut out = Vec::new();
    for sym in syms {
        let Some(sig) = latest_signal_for(conn, &sym)? else { continue };
        let fac = factors::factors_for(conn, &sym).ok().flatten();
        let regime = regime_for(conn, &sym);
        let pos = position_for(conn, &sym).ok().flatten();

        let mut score = 0i32;
        let mut reasons = Vec::new();

        // 1) MA20 信号
        if sig.signal == "BUY" {
            score += 2;
            reasons.push(format!(
                "MA20 信号 BUY: 收盘 {:.3} 站上 MA20 {:.3} (偏离 {:+.2}%)",
                sig.close, sig.ma20, sig.deviation_pct
            ));
        } else {
            score -= 1;
            reasons.push(format!(
                "MA20 信号 WAIT: 收盘 {:.3} 在 MA20 {:.3} 之下 (偏离 {:+.2}%)",
                sig.close, sig.ma20, sig.deviation_pct
            ));
        }

        // 2) 量价因子
        let mut turnover_label = None;
        let mut momentum_label = None;
        let mut rel_label = None;
        if let Some(f) = &fac {
            turnover_label = Some(f.turnover_label().to_string());
            momentum_label = Some(f.momentum_label().to_string());
            rel_label = Some(f.rel_label().to_string());
            match f.turnover_tone() {
                Tone::Good => { score += 1; reasons.push(format!("Q4 低换手利好: {}", f.turnover_label())); }
                Tone::Bad => { score -= 1; reasons.push(format!("Q4 放量偏风险: {}", f.turnover_label())); }
                Tone::Neutral => {}
            }
            match f.momentum_tone() {
                Tone::Good => { score += 1; reasons.push(format!("Q1 动量利好: {}", f.momentum_label())); }
                Tone::Bad => { score -= 1; reasons.push(format!("Q1 动量偏弱: {}", f.momentum_label())); }
                Tone::Neutral => {}
            }
            match f.rel_tone() {
                Tone::Good => { score += 1; reasons.push(format!("Q6 相对强弱利好: {}", f.rel_label())); }
                Tone::Bad => { score -= 1; reasons.push(format!("Q6 相对强弱偏弱: {}", f.rel_label())); }
                Tone::Neutral => {}
            }
        }

        // 3) AI 状态(etf_ai_signal 表, 缺失降级)
        let regime_str = match regime {
            Some((Regime::Bull, _)) => { score += 1; Some("bull".to_string()) }
            Some((Regime::Neutral, _)) => { Some("neutral".to_string()) }
            Some((Regime::Bear, _)) => { score -= 1; Some("bear".to_string()) }
            None => None,
        };
        if let Some(r) = &regime_str {
            reasons.push(format!("AI 状态: {}", r));
        }

        // 4) 持仓 & 风控
        let action;
        let mut qty = 0i64;
        let mut price = sig.close;
        let pnl_pct = pos.as_ref().map(|p| p.pnl_pct);

        if let Some(p) = &pos {
            // 已持仓: 先看止损/止盈
            if p.latest_close < p.stop_loss {
                action = Action::Sell;
                qty = p.buy_qty;
                reasons.push(format!(
                    "已跌破止损参考线 {:.3}, 当前 {:.3}, 建议卖出",
                    p.stop_loss, p.latest_close
                ));
            } else if p.latest_close >= p.target {
                action = Action::Reduce;
                qty = (p.buy_qty as f64 * 0.5).max(100.0) as i64;
                reasons.push(format!(
                    "已达止盈目标 {:.3}, 建议减仓一半",
                    p.target
                ));
            } else if sig.signal == "WAIT" {
                action = Action::Sell;
                qty = p.buy_qty;
                reasons.push("MA20 已转 WAIT, 趋势走弱, 建议卖出离场".to_string());
            } else {
                action = Action::Hold;
                reasons.push(format!(
                    "持仓浮盈 {:.2}%, 信号仍 BUY, 建议持有",
                    p.pnl_pct
                ));
            }
        } else if sig.signal == "BUY" && score >= 3 {
            action = Action::Buy;
            // 简单仓位: 用可用资金的 30%, 按 100 份取整
            let notional = free_cash * 0.30;
            if sig.close > 0.0 && notional > 0.0 {
                qty = ((notional / sig.close) / 100.0).floor() as i64 * 100;
            }
            reasons.push(format!(
                "综合评分 {} ≥ 3, 建议买入; 可用资金约 {:.0} 元, 建议投入约 {:.0} 元",
                score, free_cash, notional
            ));
        } else if sig.signal == "BUY" {
            action = Action::Wait;
            reasons.push(format!("MA20 为 BUY 但综合评分 {} 不足, 建议继续观察", score));
        } else {
            action = Action::Wait;
            reasons.push("无持仓且信号 WAIT, 建议空仓等待".to_string());
        }

        // 参考价: 买入用现价附近, 卖出用现价
        if action == Action::Buy {
            price = sig.close;
        }

        out.push(Decision {
            ts_code: sym.clone(),
            name: symbol_name(&sym).to_string(),
            trade_date: sig.trade_date.clone(),
            close: sig.close,
            ma20: sig.ma20,
            signal: sig.signal.clone(),
            strength: format!("{:?}", sig.strength),
            score,
            action: action.as_str().to_string(),
            price,
            qty,
            reasons,
            has_position: pos.is_some(),
            pnl_pct,
            regime: regime_str,
            turnover_label,
            momentum_label,
            rel_label,
        });
    }

    out.sort_by(|a, b| b.score.cmp(&a.score));
    Ok(out)
}

/// 简单 MA20 规则回测: 收盘 > MA20 买入, 收盘 < MA20 卖出, 全仓, 无手续费。
/// 返回每个标的的回测结果。
pub fn backtest_ma20(conn: &Connection) -> Result<Vec<BacktestResult>, String> {
    let syms = watch_symbols(conn).unwrap_or_else(|_| crate::strategy::WATCH_SYMBOLS.iter().map(|s| s.to_string()).collect());
    let mut out = Vec::new();

    for sym in syms {
        let mut stmt = conn.prepare(
            "SELECT trade_date, close FROM daily_bar WHERE ts_code = ? AND close IS NOT NULL ORDER BY trade_date ASC"
        ).map_err(|e| format!("回测查询失败 {}: {}", sym, e))?;
        let rows: Vec<(String, f64)> = stmt
            .query_map([&sym], |r| Ok((r.get(0)?, r.get(1)?)))
            .map_err(|e| e.to_string())?
            .collect::<Result<_, _>>()
            .map_err(|e| e.to_string())?;

        if rows.len() < 20 {
            continue;
        }

        let mut cash = 1.0f64;
        let mut shares = 0.0f64;
        let mut entry_price = 0.0f64;
        let mut trades = 0i64;
        let mut wins = 0i64;
        let mut peak = 1.0f64;
        let mut max_dd = 0.0f64;

        for i in 19..rows.len() {
            let window = &rows[(i - 19)..=i];
            let ma: f64 = window.iter().map(|(_, c)| c).sum::<f64>() / 20.0;
            let (date, close) = &rows[i];
            let _ = date;

            // 更新净值曲线
            let total = if shares > 0.0 { shares * close } else { cash };
            if total > peak { peak = total; }
            let dd = (peak - total) / peak;
            if dd > max_dd { max_dd = dd; }

            if shares == 0.0 && *close > ma {
                // 买入
                shares = cash / close;
                entry_price = *close;
                cash = 0.0;
            } else if shares > 0.0 && *close < ma {
                // 卖出
                let pnl = (close / entry_price - 1.0) * 100.0;
                cash = shares * close;
                shares = 0.0;
                trades += 1;
                if pnl > 0.0 { wins += 1; }
            }
        }

        // 期末强制平仓
        if shares > 0.0 {
            if let Some((_, last_close)) = rows.last() {
                let pnl = (last_close / entry_price - 1.0) * 100.0;
                cash = shares * last_close;
                trades += 1;
                if pnl > 0.0 { wins += 1; }
            }
        }

        let total_return = (cash - 1.0) * 100.0;
        let win_rate = if trades > 0 { wins as f64 / trades as f64 * 100.0 } else { 0.0 };
        let buy_hold_return = if rows.len() >= 2 && rows[0].1 > 0.0 {
            (rows[rows.len() - 1].1 / rows[0].1 - 1.0) * 100.0
        } else {
            0.0
        };
        out.push(BacktestResult {
            ts_code: sym.clone(),
            name: symbol_name(&sym).to_string(),
            trades,
            win_rate,
            total_return,
            buy_hold_return,
            max_drawdown: max_dd * 100.0,
            final_note: format!("期末净值 {:.3}", cash),
        });
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusqlite::Connection;

    fn setup() -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE daily_bar (
                ts_code TEXT NOT NULL,
                trade_date TEXT NOT NULL,
                open REAL, high REAL, low REAL, close REAL,
                volume REAL, amount REAL, amount2 REAL, adj_factor REAL,
                PRIMARY KEY (ts_code, trade_date)
            );
            CREATE TABLE position (
                ts_code TEXT PRIMARY KEY,
                name TEXT, buy_price REAL, buy_qty INTEGER,
                buy_date TEXT, stop_loss_price REAL, target_price REAL,
                status TEXT DEFAULT 'OPEN'
            );
            CREATE TABLE trade_record (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_code TEXT, side TEXT, price REAL, qty INTEGER,
                fee REAL, trade_date TEXT, note TEXT
            );
            CREATE TABLE etf_ai_signal (
                ts_code TEXT NOT NULL, trade_date TEXT NOT NULL,
                regime TEXT NOT NULL, ai_score REAL, factors TEXT, model_ver TEXT,
                PRIMARY KEY (ts_code, trade_date)
            );
            CREATE TABLE daily_reminder (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                report_date TEXT, severity TEXT, kind TEXT,
                title TEXT, body TEXT, key TEXT, ack INTEGER, created_at TEXT
            );
            CREATE TABLE watchlist (
                ts_code TEXT NOT NULL, name TEXT, added_date TEXT NOT NULL,
                eval_summary TEXT, status TEXT DEFAULT 'WATCH',
                PRIMARY KEY (ts_code, added_date)
            );
            CREATE TABLE guard_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_code TEXT, intent TEXT, requested_at TEXT, stage TEXT,
                counter_args TEXT, rule_result TEXT, final_action TEXT, created_at TEXT
            );
            CREATE TABLE deep_research (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_code TEXT, requested_at TEXT, valuation TEXT,
                fund_flow TEXT, technical TEXT, consensus TEXT,
                decided TEXT, created_at TEXT
            );
        ").unwrap();
        conn
    }

    #[test]
    fn backtest_works_on_uptrend() {
        let conn = setup();
        for i in 0..80 {
            let date = format!("2024-01-{:02}", i + 1);
            let close = 1.0 + i as f64 * 0.01;
            conn.execute(
                "INSERT INTO daily_bar(ts_code,trade_date,close) VALUES('X',?,?)",
                rusqlite::params![date, close],
            ).unwrap();
        }
        let results = backtest_ma20(&conn).unwrap();
        assert_eq!(results.len(), 1);
        assert!(results[0].total_return > 0.0);
    }
}
