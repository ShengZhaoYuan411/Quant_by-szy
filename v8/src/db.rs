// ETF 交易辅助系统 v8 — 数据库连接与迁移
// rusqlite bundled 直连 etf.db(复用 Python 侧已建的库),只读既有 4 表 + 建新 4 表

use rusqlite::Connection;
use std::sync::Mutex;

/// 应用级数据库句柄。axum State 需要 Send + Sync。
/// 用 Mutex 包 Connection(rusqlite Connection 非 Sync)。
pub struct Db {
    pub conn: Mutex<Connection>,
}

impl Db {
    /// 打开 etf.db,应用 PRAGMA(与 Python 侧 init_db.py 保持一致),跑 v8 迁移。
    pub fn open(path: &str) -> Result<Self, String> {
        let conn = Connection::open(path)
            .map_err(|e| format!("打开数据库失败 {path}: {e}"))?;

        // 与 Python 侧一致的 PRAGMA(connection 级)
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA cache_size = -8000;
             PRAGMA foreign_keys = ON;",
        )
        .map_err(|e| format!("设置 PRAGMA 失败: {e}"))?;

        // 跑 v8 新表迁移(幂等)
        let sql = include_str!("../migrations/001_v8_tables.sql");
        conn.execute_batch(sql)
            .map_err(|e| format!("v8 迁移失败: {e}"))?;
        let sql2 = include_str!("../migrations/002_daily_reminder.sql");
        conn.execute_batch(sql2)
            .map_err(|e| format!("v8 迁移002失败: {e}"))?;
        let sql3 = include_str!("../migrations/003_exogenous.sql");
        conn.execute_batch(sql3)
            .map_err(|e| format!("v8 迁移003失败: {e}"))?;
        let sql4 = include_str!("../migrations/004_order_ticket.sql");
        conn.execute_batch(sql4)
            .map_err(|e| format!("v8 迁移004失败: {e}"))?;

        Ok(Db { conn: Mutex::new(conn) })
    }

    /// 既有表行数统计(首页展示用)
    pub fn table_counts(&self) -> Result<Vec<(String, i64)>, String> {
        let conn = self.conn.lock().map_err(|e| format!("锁失败: {e}"))?;
        let tables = [
            "daily_bar", "etf_signal", "trade_record", "data_source",
            "watchlist", "deep_research", "position", "guard_log", "order_ticket",
        ];
        let mut out = Vec::new();
        for t in &tables {
            let n: i64 = conn
                .query_row(&format!("SELECT COUNT(*) FROM {t}"), [], |r| r.get(0))
                .map_err(|e| format!("统计 {t} 失败: {e}"))?;
            out.push((t.to_string(), n));
        }
        Ok(out)
    }
}
