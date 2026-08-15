-- M3 每日提醒(本地降级:库存储 + 终端打印 + 页面标红)
CREATE TABLE IF NOT EXISTS daily_reminder (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    report_date TEXT NOT NULL,                    -- 归属交易日 YYYY-MM-DD
    severity    TEXT NOT NULL DEFAULT 'INFO',     -- INFO / WARN / ALERT
    kind        TEXT NOT NULL,                    -- flip / dev / stop / target / build
    title       TEXT NOT NULL,
    body        TEXT,
    key         TEXT NOT NULL,                    -- 同日报内去重键: kind:ts_code
    ack         INTEGER NOT NULL DEFAULT 0,       -- 0 未读 1 已读(已读当日不再标红)
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_daily_reminder_date ON daily_reminder(report_date, ack);
