// ETF 交易辅助系统 v8 — 指令单(系统生成 → 人执行 → 回录)
//
// 这是“系统建议”和“人工执行”之间的桥梁:
// 决策面板生成指令单 → 用户到券商执行 → 在 /tickets 标记已执行 → 去 /trade 录入成交。

use rusqlite::Connection;

#[derive(Debug, Clone)]
pub struct Ticket {
    pub id: i64,
    pub ts_code: String,
    pub name: String,
    pub side: String,
    pub price: f64,
    pub qty: i64,
    pub reason: String,
    pub status: String,
    pub created_at: String,
    pub executed_at: Option<String>,
}

/// 新建指令单
pub fn create(
    conn: &Connection,
    ts_code: &str,
    side: &str,
    price: f64,
    qty: i64,
    reason: &str,
) -> Result<i64, String> {
    if price <= 0.0 || qty <= 0 {
        return Err("价格与份额必须为正数".to_string());
    }
    conn.execute(
        "INSERT INTO order_ticket(ts_code, side, price, qty, reason, status)
         VALUES (?,?,?,?,?,'PENDING')",
        rusqlite::params![ts_code, side, price, qty, reason],
    )
    .map_err(|e| format!("创建指令单失败: {e}"))?;
    Ok(conn.last_insert_rowid())
}

/// 列出指令单, 可按状态过滤(None=全部)
pub fn list(conn: &Connection, status: Option<&str>) -> Result<Vec<Ticket>, String> {
    let sql = if let Some(_st) = status {
        "SELECT id, ts_code, side, price, qty, reason, status, created_at, executed_at
         FROM order_ticket WHERE status = ? ORDER BY id DESC"
    } else {
        "SELECT id, ts_code, side, price, qty, reason, status, created_at, executed_at
         FROM order_ticket ORDER BY id DESC"
    };
    let mut stmt = conn.prepare(sql).map_err(|e| e.to_string())?;
    let rows = match status {
        Some(st) => stmt.query_map([st], row_to_ticket).map_err(|e| e.to_string())?,
        None => stmt.query_map([], row_to_ticket).map_err(|e| e.to_string())?,
    };
    let mut out = Vec::new();
    for r in rows {
        out.push(r.map_err(|e| e.to_string())?);
    }
    Ok(out)
}

fn row_to_ticket(r: &rusqlite::Row) -> rusqlite::Result<Ticket> {
    Ok(Ticket {
        id: r.get(0)?,
        ts_code: r.get(1)?,
        name: crate::strategy::symbol_name(&r.get::<_, String>(1)?).to_string(),
        side: r.get(2)?,
        price: r.get(3)?,
        qty: r.get(4)?,
        reason: r.get(5)?,
        status: r.get(6)?,
        created_at: r.get(7)?,
        executed_at: r.get(8)?,
    })
}

/// 按 ID 获取单个指令单
pub fn get(conn: &Connection, id: i64) -> Result<Option<Ticket>, String> {
    let mut stmt = conn
        .prepare(
            "SELECT id, ts_code, side, price, qty, reason, status, created_at, executed_at
             FROM order_ticket WHERE id = ?"
        )
        .map_err(|e| e.to_string())?;
    let mut rows = stmt
        .query_map([id], row_to_ticket)
        .map_err(|e| e.to_string())?;
    match rows.next() {
        Some(r) => Ok(Some(r.map_err(|e| e.to_string())?)),
        None => Ok(None),
    }
}

/// 标记已执行
pub fn mark_executed(conn: &Connection, id: i64) -> Result<(), String> {
    conn.execute(
        "UPDATE order_ticket SET status='EXECUTED', executed_at=datetime('now','localtime') WHERE id=? AND status='PENDING'",
        [id],
    )
    .map_err(|e| format!("更新指令单失败: {e}"))?;
    Ok(())
}

/// 取消指令单
pub fn cancel(conn: &Connection, id: i64) -> Result<(), String> {
    conn.execute(
        "UPDATE order_ticket SET status='CANCELLED' WHERE id=? AND status='PENDING'",
        [id],
    )
    .map_err(|e| format!("取消指令单失败: {e}"))?;
    Ok(())
}

/// 待执行数量(页面角标)
pub fn pending_count(conn: &Connection) -> Result<i64, String> {
    conn.query_row(
        "SELECT COUNT(*) FROM order_ticket WHERE status='PENDING'",
        [],
        |r| r.get(0),
    )
    .map_err(|e| e.to_string())
}
