-- P2 指令单: 系统生成买卖指令, 人执行后回录/标记
CREATE TABLE IF NOT EXISTS order_ticket (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_code     TEXT NOT NULL,
    side        TEXT NOT NULL,            -- BUY / SELL / REDUCE
    price       REAL NOT NULL,
    qty         INTEGER NOT NULL,
    reason      TEXT,
    status      TEXT NOT NULL DEFAULT 'PENDING',  -- PENDING / EXECUTED / CANCELLED
    created_at  TEXT NOT NULL DEFAULT (datetime('now','localtime')),
    executed_at TEXT,
    trade_id    INTEGER
);
CREATE INDEX IF NOT EXISTS idx_order_ticket_status ON order_ticket(status, created_at);
