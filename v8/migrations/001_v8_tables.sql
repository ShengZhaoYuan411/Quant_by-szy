-- v8 新表:监控池 / 深度调研 / 持仓 / 操作拦截日志
-- 幂等:全部 IF NOT EXISTS,可重复执行
-- 不污染既有 4 表(daily_bar / etf_signal / trade_record / data_source)

-- 监控池:每周日扫描的候选 ETF
CREATE TABLE IF NOT EXISTS watchlist (
    ts_code      TEXT NOT NULL,
    name         TEXT,
    added_date   TEXT NOT NULL,
    eval_summary TEXT,
    status       TEXT DEFAULT 'WATCH',   -- WATCH/DEEP/BUY/HOLD/SELL/REMOVE
    PRIMARY KEY (ts_code, added_date)
);
CREATE INDEX IF NOT EXISTS idx_watchlist_added ON watchlist(added_date);

-- 深度调研结果:三 agent 共识矩阵
CREATE TABLE IF NOT EXISTS deep_research (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_code      TEXT NOT NULL,
    requested_at TEXT NOT NULL,
    valuation    TEXT,   -- Agent A 估值面 JSON
    fund_flow    TEXT,   -- Agent B 资金面 JSON
    technical    TEXT,   -- Agent C 技术面 JSON
    consensus    TEXT,    -- 共识/分歧矩阵 JSON
    decided      TEXT,    -- BUY/WAIT/REMOVE(用户拍板,可空)
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_research_ts_code ON deep_research(ts_code);

-- 持仓:买入后激活跟踪
CREATE TABLE IF NOT EXISTS position (
    ts_code         TEXT PRIMARY KEY,
    name            TEXT,
    buy_price       REAL,
    buy_qty         INTEGER,
    buy_date        TEXT,
    stop_loss_price REAL,
    target_price    REAL,
    status          TEXT DEFAULT 'OPEN'   -- OPEN/CLOSED
);

-- 操作拦截日志:三关防线每次触发记录
CREATE TABLE IF NOT EXISTS guard_log (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_code      TEXT NOT NULL,
    intent       TEXT NOT NULL,  -- BUY/SELL/ADD
    requested_at TEXT NOT NULL,
    stage        TEXT,           -- COOLDOWN/COUNTER/RULE/PASSED/BLOCKED
    counter_args TEXT,           -- 反向举证三条 JSON(可空)
    rule_result  TEXT,           -- 规则检查结果 JSON(可空)
    final_action TEXT,           -- EXECUTE/BLOCKED/WAIT_24H
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_guard_ts_code ON guard_log(ts_code);
