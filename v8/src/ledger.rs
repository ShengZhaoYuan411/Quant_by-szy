// ETF 交易辅助系统 v8 — 账本: 成交录入 + 持仓推导 + 跟踪指标
// 只做辅助提示(止损/止盈为参考线, 不自动执行; 回测证明机械止损无效, 决策由人做)

use rusqlite::Connection;

/// 录入一笔成交: 写 trade_record, 并维护 position(加权成本)。
/// BUY 新建/累加持仓并重算参考线; SELL 减仓, 清零则 CLOSED。
pub fn apply_trade(
    conn: &Connection,
    ts_code: &str,
    side: &str,
    price: f64,
    qty: i64,
    fee: f64,
    trade_date: &str,
    note: &str,
    stop_pct: f64,
    target_pct: f64,
) -> Result<(), String> {
    if side != "BUY" && side != "SELL" {
        return Err(format!("非法方向: {side}(只允许 BUY/SELL)"));
    }
    if price <= 0.0 || qty <= 0 {
        return Err("价格与份额必须为正数".to_string());
    }

    let tx = conn.unchecked_transaction().map_err(|e| format!("开启事务失败: {e}"))?;

    // 1. 写成交流水
    tx.execute(
        "INSERT INTO trade_record (ts_code, side, price, qty, fee, trade_date, note)
         VALUES (?, ?, ?, ?, ?, ?, ?)",
        rusqlite::params![ts_code, side, price, qty, fee, trade_date, note],
    )
    .map_err(|e| format!("写入 trade_record 失败: {e}"))?;

    // 2. 维护持仓
    let existing: Option<(f64, i64)> = tx
        .query_row(
            "SELECT buy_price, buy_qty FROM position WHERE ts_code = ? AND status = 'OPEN'",
            [ts_code],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .ok();

    if side == "BUY" {
        let (new_cost, new_qty) = match existing {
            Some((old_cost, old_qty)) => {
                // 加权平均成本
                let cost =
                    (old_cost * old_qty as f64 + price * qty as f64) / (old_qty + qty) as f64;
                (cost, old_qty + qty)
            }
            None => (price, qty),
        };
        let stop = round2(new_cost * (1.0 + stop_pct / 100.0));
        let target = round2(new_cost * (1.0 + target_pct / 100.0));
        let name = crate::strategy::symbol_name(ts_code);
        tx.execute(
            "INSERT INTO position (ts_code, name, buy_price, buy_qty, buy_date, stop_loss_price, target_price, status)
             VALUES (?, ?, ?, ?, ?, ?, ?, 'OPEN')
             ON CONFLICT(ts_code) DO UPDATE SET
                name = excluded.name,
                buy_price = excluded.buy_price,
                buy_qty = excluded.buy_qty,
                buy_date = excluded.buy_date,
                stop_loss_price = excluded.stop_loss_price,
                target_price = excluded.target_price,
                status = 'OPEN'",
            rusqlite::params![ts_code, name, new_cost, new_qty, trade_date, stop, target],
        )
        .map_err(|e| format!("写入 position 失败: {e}"))?;
    } else {
        // SELL
        let (_, old_qty) = existing.ok_or("卖出失败: 当前无该标的持仓")?;
        if qty > old_qty {
            return Err(format!("卖出份额 {qty} 超过持仓 {old_qty}"));
        }
        let remain = old_qty - qty;
        if remain == 0 {
            tx.execute(
                "UPDATE position SET buy_qty = 0, status = 'CLOSED' WHERE ts_code = ? AND status = 'OPEN'",
                [ts_code],
            )
            .map_err(|e| format!("更新 position 失败: {e}"))?;
        } else {
            tx.execute(
                "UPDATE position SET buy_qty = ? WHERE ts_code = ? AND status = 'OPEN'",
                rusqlite::params![remain, ts_code],
            )
            .map_err(|e| format!("更新 position 失败: {e}"))?;
        }
    }

    tx.commit().map_err(|e| format!("提交事务失败: {e}"))
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// 持仓跟踪视图(供页面/日报渲染)
#[derive(Debug, Clone)]
pub struct PositionView {
    pub ts_code: String,
    pub name: String,
    pub buy_price: f64,
    pub buy_qty: i64,
    pub buy_date: String,
    pub stop_loss: f64,
    pub target: f64,
    pub status: String,
    pub latest_date: String,
    pub latest_close: f64,
    pub market_value: f64,
    pub pnl: f64,
    pub pnl_pct: f64,
    pub hold_days: i64,
    pub dist_stop_pct: f64,   // 现价距止损线还有多少(正=安全, 负=已破)
    pub dist_target_pct: f64, // 现价距目标线还差多少
}

/// 由持仓原始字段 + 最新行情, 推导跟踪指标(被 open_position / open_positions / position_for 复用)
fn position_metrics(
    conn: &Connection,
    ts_code: &str,
    name: &str,
    buy_price: f64,
    buy_qty: i64,
    buy_date: &str,
    stop: f64,
    target: f64,
    status: &str,
) -> PositionView {
    let latest: Option<(String, f64)> = conn
        .query_row(
            "SELECT trade_date, close FROM daily_bar WHERE ts_code = ? AND close IS NOT NULL
             ORDER BY trade_date DESC LIMIT 1",
            [ts_code],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .ok();
    let (latest_date, latest_close) = latest.unwrap_or((buy_date.to_string(), buy_price));
    let market_value = latest_close * buy_qty as f64;
    let pnl = (latest_close - buy_price) * buy_qty as f64;
    let pnl_pct = if buy_price > 0.0 { (latest_close / buy_price - 1.0) * 100.0 } else { 0.0 };
    let hold_days = day_diff(buy_date, &latest_date);
    let dist_stop_pct = if stop > 0.0 { (latest_close / stop - 1.0) * 100.0 } else { 0.0 };
    let dist_target_pct = if target > 0.0 { (latest_close / target - 1.0) * 100.0 } else { 0.0 };
    PositionView {
        ts_code: ts_code.to_string(),
        name: name.to_string(),
        buy_price,
        buy_qty,
        buy_date: buy_date.to_string(),
        stop_loss: stop,
        target,
        status: status.to_string(),
        latest_date,
        latest_close,
        market_value,
        pnl,
        pnl_pct,
        hold_days,
        dist_stop_pct,
        dist_target_pct,
    }
}

/// 取唯一 OPEN 持仓 + 跟踪指标。无持仓返回 None。
pub fn open_position(conn: &Connection) -> Result<Option<PositionView>, String> {
    let row: Option<(String, String, f64, i64, String, f64, f64, String)> = conn
        .query_row(
            "SELECT ts_code, name, buy_price, buy_qty, buy_date, stop_loss_price, target_price, status
             FROM position WHERE status = 'OPEN' ORDER BY buy_date DESC LIMIT 1",
            [],
            |r| {
                Ok((
                    r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?,
                    r.get(7)?,
                ))
            },
        )
        .ok();
    Ok(row.map(|(ts, name, bp, bq, bd, stop, tgt, st)| {
        position_metrics(conn, &ts, &name, bp, bq, &bd, stop, tgt, &st)
    }))
}

/// 全部 OPEN 持仓(提醒/防线复用)
pub fn open_positions(conn: &Connection) -> Result<Vec<PositionView>, String> {
    let mut stmt = conn
        .prepare(
            "SELECT ts_code, name, buy_price, buy_qty, buy_date, stop_loss_price, target_price, status
             FROM position WHERE status = 'OPEN' ORDER BY ts_code",
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, f64>(2)?,
                r.get::<_, i64>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, f64>(5)?,
                r.get::<_, f64>(6)?,
                r.get::<_, String>(7)?,
            ))
        })
        .map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for row in rows {
        let (ts, name, bp, bq, bd, stop, tgt, st) = row.map_err(|e| e.to_string())?;
        out.push(position_metrics(conn, &ts, &name, bp, bq, &bd, stop, tgt, &st));
    }
    Ok(out)
}

/// 指定标的的 OPEN 持仓(无则 None)
pub fn position_for(conn: &Connection, ts_code: &str) -> Result<Option<PositionView>, String> {
    let row: Option<(String, String, f64, i64, String, f64, f64, String)> = conn
        .query_row(
            "SELECT ts_code, name, buy_price, buy_qty, buy_date, stop_loss_price, target_price, status
             FROM position WHERE ts_code = ? AND status = 'OPEN' ORDER BY buy_date DESC LIMIT 1",
            [ts_code],
            |r| {
                Ok((
                    r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?,
                    r.get(7)?,
                ))
            },
        )
        .ok();
    Ok(row.map(|(ts, name, bp, bq, bd, stop, tgt, st)| {
        position_metrics(conn, &ts, &name, bp, bq, &bd, stop, tgt, &st)
    }))
}

/// 最近成交流水(倒序)
pub fn recent_trades(conn: &Connection, limit: usize) -> Result<Vec<TradeRow>, String> {
    let mut stmt = conn
        .prepare(
            "SELECT trade_date, ts_code, side, price, qty, fee, note FROM trade_record
             ORDER BY trade_date DESC, id DESC LIMIT ?",
        )
        .map_err(|e| format!("查询成交失败: {e}"))?;
    let rows = stmt
        .query_map([limit.to_string().as_str()], |r| {
            Ok(TradeRow {
                trade_date: r.get(0)?,
                ts_code: r.get(1)?,
                side: r.get(2)?,
                price: r.get(3)?,
                qty: r.get(4)?,
                fee: r.get(5)?,
                note: r.get(6)?,
            })
        })
        .map_err(|e| format!("读取成交失败: {e}"))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("收集成交失败: {e}"))?;
    Ok(rows)
}

#[derive(Debug, Clone)]
pub struct TradeRow {
    pub trade_date: String,
    pub ts_code: String,
    pub side: String,
    pub price: f64,
    pub qty: i64,
    pub fee: f64,
    pub note: String,
}

/// 两个 YYYY-MM-DD 之间的日历天数差
fn day_diff(a: &str, b: &str) -> i64 {
    let parse = |s: &str| chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d").ok();
    match (parse(a), parse(b)) {
        (Some(x), Some(y)) => (y - x).num_days().max(0),
        _ => 0,
    }
}
