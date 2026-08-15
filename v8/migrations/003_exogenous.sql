-- P1 外生因子表: 每个因子一行一个交易日, 由 Python/手工导入
CREATE TABLE IF NOT EXISTS exogenous_factor (
    factor_name TEXT NOT NULL,
    trade_date  TEXT NOT NULL,
    value       REAL NOT NULL,
    source      TEXT,
    created_at  TEXT NOT NULL DEFAULT (datetime('now','localtime')),
    PRIMARY KEY (factor_name, trade_date)
);
CREATE INDEX IF NOT EXISTS idx_exogenous_name ON exogenous_factor(factor_name, trade_date);
