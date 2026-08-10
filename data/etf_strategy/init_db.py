#!/usr/bin/env python3
"""
ETF 策略数据库 — 建库初始化
============================
库文件: data/etf_strategy/etf.db (SQLite)

设计要点:
- 幂等: 全部 DDL 用 IF NOT EXISTS, 可重复执行, 不破坏已有数据
- 每次连接统一走 connect(), 保证 PRAGMA 一致(WAL / synchronous / cache / 外键)
- 其他脚本一律 `from init_db import connect` 复用, 禁止各自裸开 sqlite3.connect

用法:
    env -u PYTHONPATH -u VIRTUAL_ENV python3.14 data/etf_strategy/init_db.py
"""
import os
import sqlite3

DB_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(DB_DIR, "etf.db")

# 每次连接都执行的 PRAGMA。
# journal_mode=WAL 是写入数据库文件的持久属性, 其余为连接级设置, 必须每连必设。
PRAGMAS = (
    "PRAGMA journal_mode = WAL",      # 读写不互相阻塞, cron 写入时仍可查询
    "PRAGMA synchronous = NORMAL",    # WAL 下的推荐档位: 兼顾安全与速度
    "PRAGMA cache_size = -8000",      # 负值=KB, 即 8MB 页缓存
    "PRAGMA foreign_keys = ON",       # 外键约束生效(为后续关联表预留)
)

SCHEMA = [
    # ---- 日线行情: 指数与 ETF 共用一张表, 靠 ts_code 区分 ----
    """
    CREATE TABLE IF NOT EXISTS daily_bar (
        ts_code    TEXT NOT NULL,          -- 标的代码, 如 'sh588000' / 'hs300'
        trade_date TEXT NOT NULL,          -- 交易日 'YYYY-MM-DD'
        open       REAL,
        high       REAL,
        low        REAL,
        close      REAL,
        volume     REAL,
        amount     REAL,                   -- 成交额, 老 CSV 无此列 → NULL
        adj_factor REAL,                   -- 复权因子, 未取到 → NULL
        PRIMARY KEY (ts_code, trade_date)
    )
    """,
    # ---- 信号表: MA20 规则的每日判定结果 ----
    """
    CREATE TABLE IF NOT EXISTS etf_signal (
        ts_code    TEXT NOT NULL,
        trade_date TEXT NOT NULL,
        close      REAL,
        ma20       REAL,
        signal     TEXT,                   -- 'BUY' / 'WAIT'
        PRIMARY KEY (ts_code, trade_date)
    )
    """,
    # 主键前缀是 ts_code, 「按日期查全部 ETF 信号」用不上主键索引, 故单独建
    "CREATE INDEX IF NOT EXISTS idx_etf_signal_trade_date ON etf_signal(trade_date)",
    # ---- 成交记录: 实盘手工成交流水 ----
    """
    CREATE TABLE IF NOT EXISTS trade_record (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        ts_code    TEXT NOT NULL,
        side       TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
        price      REAL,
        qty        INTEGER,
        fee        REAL,
        trade_date TEXT,
        note       TEXT
    )
    """,
    # ---- 数据来源: 每次拉取的批次留痕, 用于回溯「某天数据是怎么来的」 ----
    """
    CREATE TABLE IF NOT EXISTS data_source (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        source          TEXT,              -- 接口名, 如 'akshare.fund_etf_hist_sina'
        params          TEXT,              -- 调用参数 JSON
        akshare_version TEXT,
        pulled_at       TEXT,              -- 拉取时刻 ISO8601
        rows            INTEGER            -- 本批次落库行数
    )
    """,
]


def connect(db_path: str = DB_PATH) -> sqlite3.Connection:
    """打开连接并应用全部 PRAGMA。所有脚本统一用这个入口。"""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    for pragma in PRAGMAS:
        conn.execute(pragma)
    return conn


def init_db(db_path: str = DB_PATH) -> sqlite3.Connection:
    """建表建索引, 幂等。返回已初始化的连接。"""
    conn = connect(db_path)
    with conn:
        for ddl in SCHEMA:
            conn.execute(ddl)
    return conn


def main() -> None:
    conn = init_db()
    print(f"[init_db] 数据库: {DB_PATH}")

    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    sync = conn.execute("PRAGMA synchronous").fetchone()[0]
    cache = conn.execute("PRAGMA cache_size").fetchone()[0]
    fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
    print(f"[init_db] PRAGMA journal_mode={mode} synchronous={sync} "
          f"cache_size={cache} foreign_keys={fk}")

    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND name NOT LIKE 'sqlite_%' ORDER BY name"
    )]
    print(f"[init_db] 表 ({len(tables)}): {', '.join(tables)}")
    for t in tables:
        n = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"           - {t:<12} {n:>7,} 行")

    idx = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='index' "
        "AND name NOT LIKE 'sqlite_%' ORDER BY name"
    )]
    print(f"[init_db] 索引: {', '.join(idx) if idx else '(无)'}")
    print("[init_db] 完成(幂等, 可重复执行)")
    conn.close()


if __name__ == "__main__":
    main()
