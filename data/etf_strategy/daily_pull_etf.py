#!/usr/bin/env python3
"""
ETF 日线每日增量拉取 — akshare(新浪源) → SQLite
================================================
标的: sh588000 科创50 / sz159915 创业板 / sh518880 黄金 / sh510300 沪深300

接口说明:
    akshare 1.18.84 的 fund_etf_hist_sina 签名为 (symbol: str)，**只有 symbol 一个参数**,
    没有 period / start_date / end_date, 传旧参数会 TypeError。返回全量历史,
    列: date, open, high, low, close, volume, amount, postVol, postAmt。
    该源不提供复权因子, adj_factor 落库为 NULL。

- 幂等: UPSERT, 每天重复跑只会刷新已有日期 + 补上新日期
- 留痕: 每次运行往 data_source 写一条批次记录(来源/参数/akshare版本/时间/行数)
- 限流或接口异常: 打印错误并以非 0 退出码结束(便于 cron 感知失败)

用法:
    env -u PYTHONPATH -u VIRTUAL_ENV python3.14 data/etf_strategy/daily_pull_etf.py
"""
import json
import os
import sys
import time
from datetime import datetime

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from init_db import init_db, DB_PATH  # noqa: E402

SYMBOLS = {
    # 宽基
    "sh510050": "上证50ETF",
    "sh510300": "沪深300ETF",
    "sh510500": "中证500ETF",
    "sh512100": "中证1000ETF",
    "sh588000": "科创50ETF",
    "sz159915": "创业板ETF",
    "sz159949": "创业板50ETF",
    # 行业/主题
    "sh512010": "医药ETF",
    "sh512690": "酒ETF",
    "sh512760": "半导体ETF",
    "sh512880": "证券ETF",
    "sh515030": "新能源车ETF",
    "sh515790": "光伏ETF",
    "sh516160": "新能源ETF",
    "sz159928": "消费ETF",
    "sz159992": "创新药ETF",
    # 商品/海外
    "sh518880": "黄金ETF",
    "sh513100": "纳指ETF",
    "sh513500": "标普500ETF",
}
SLEEP_SEC = 0.5   # 新浪源限流保护, 与项目既有抓取脚本保持一致
SOURCE_NAME = "akshare.fund_etf_hist_sina"

UPSERT_SQL = """
INSERT INTO daily_bar (ts_code, trade_date, open, high, low, close, volume, amount, adj_factor)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(ts_code, trade_date) DO UPDATE SET
    open       = excluded.open,
    high       = excluded.high,
    low        = excluded.low,
    close      = excluded.close,
    volume     = excluded.volume,
    amount     = COALESCE(excluded.amount, daily_bar.amount),
    adj_factor = COALESCE(excluded.adj_factor, daily_bar.adj_factor)
"""


def normalize(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """把新浪返回的 DataFrame 规范成 daily_bar 字段顺序。"""
    out = pd.DataFrame()
    out["ts_code"] = [symbol] * len(df)
    out["trade_date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(df[col], errors="coerce")
    out["amount"] = pd.to_numeric(df["amount"], errors="coerce") if "amount" in df.columns else None
    out["adj_factor"] = None  # 新浪 ETF 接口不提供复权因子
    return out.drop_duplicates(subset=["ts_code", "trade_date"], keep="last")


def main() -> int:
    try:
        import akshare as ak
    except ImportError as e:
        print(f"[pull] akshare 未安装: {e}", file=sys.stderr)
        return 1

    ak_version = getattr(ak, "__version__", "unknown")
    started_at = datetime.now().isoformat(timespec="seconds")

    conn = init_db()
    print(f"[pull] 数据库: {DB_PATH}")
    print(f"[pull] akshare {ak_version} | 源: {SOURCE_NAME} | 标的 {len(SYMBOLS)} 只\n")

    total_rows = 0
    ok_symbols = []

    for i, (symbol, name) in enumerate(SYMBOLS.items()):
        if i:
            time.sleep(SLEEP_SEC)
        try:
            raw = ak.fund_etf_hist_sina(symbol=symbol)   # 注意: 只接受 symbol
        except Exception as e:
            # 限流 / 网络 / 接口变更 → 立刻失败, 不写半截数据
            print(f"[pull] ❌ {symbol} {name} 拉取失败: {type(e).__name__}: {e}",
                  file=sys.stderr)
            print("[pull] 可能为接口限流或网络异常, 稍后重试。", file=sys.stderr)
            conn.close()
            return 1

        if raw is None or raw.empty:
            print(f"[pull] ❌ {symbol} {name} 返回空数据(疑似限流)", file=sys.stderr)
            conn.close()
            return 1

        df = normalize(raw, symbol)
        before = conn.execute(
            "SELECT COUNT(*) FROM daily_bar WHERE ts_code = ?", (symbol,)
        ).fetchone()[0]
        with conn:
            conn.executemany(UPSERT_SQL, df.itertuples(index=False, name=None))
        after = conn.execute(
            "SELECT COUNT(*) FROM daily_bar WHERE ts_code = ?", (symbol,)
        ).fetchone()[0]

        total_rows += len(df)
        ok_symbols.append(symbol)
        print(f"[pull] ✅ {symbol} {name:<10} 拉取 {len(df):>5,} 行 | "
              f"新增 {after - before:>4,} | 库内 {after:>5,} | "
              f"最新 {df['trade_date'].max()}")

    # 批次留痕: 一次运行一条记录, 便于回溯某天数据的来源与版本
    with conn:
        conn.execute(
            "INSERT INTO data_source (source, params, akshare_version, pulled_at, rows) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                SOURCE_NAME,
                json.dumps({"symbols": ok_symbols, "sleep_sec": SLEEP_SEC},
                           ensure_ascii=False),
                ak_version,
                started_at,
                total_rows,
            ),
        )
    batch_id = conn.execute("SELECT MAX(id) FROM data_source").fetchone()[0]

    print(f"\n[pull] data_source 批次 #{batch_id} 已记录 "
          f"(pulled_at={started_at}, rows={total_rows:,})")
    print(f"[pull] daily_bar 总行数: "
          f"{conn.execute('SELECT COUNT(*) FROM daily_bar').fetchone()[0]:,}")
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
