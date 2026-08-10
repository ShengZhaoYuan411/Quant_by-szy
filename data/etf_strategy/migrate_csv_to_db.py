#!/usr/bin/env python3
"""
CSV → SQLite 迁移 — 数据/*.csv 8 个宽基指数日线导入 daily_bar
==============================================================
- 源 CSV 列: date,open,high,low,close,volume(无代码列, 无成交额, 无复权因子)
- ts_code 取法: CSV 里没有代码列, 故用文件名前缀作为标的标识
    hs300 / cybz / sh_cz / sz50 / sz_cz / zz1000 / zz500 / zz_qz
  这些是「指数别名」而非交易所真实代码(如沪深300真实代码为 000300.SH)。
  之所以先存别名: v6 每日 cron 增量写的就是这批文件名, 保持可追溯;
  后续若补全真实代码映射, 再做一次 UPDATE ts_code 即可, 不影响主键结构。
  ETF 数据(daily_pull_etf.py)则直接存新浪 symbol, 如 'sh588000'。
- 幂等: UPSERT(ON CONFLICT DO UPDATE), 重复执行不会产生重复行

用法:
    env -u PYTHONPATH -u VIRTUAL_ENV python3.14 data/etf_strategy/migrate_csv_to_db.py
"""
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from init_db import init_db, DB_PATH  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSV_DIR = os.path.join(REPO_ROOT, "数据")

UPSERT_SQL = """
INSERT INTO daily_bar (ts_code, trade_date, open, high, low, close, volume, amount, adj_factor)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(ts_code, trade_date) DO UPDATE SET
    open       = excluded.open,
    high       = excluded.high,
    low        = excluded.low,
    close      = excluded.close,
    volume     = excluded.volume,
    -- 老 CSV 没有 amount/adj_factor, 用 COALESCE 避免把已有值覆盖成 NULL
    amount     = COALESCE(excluded.amount, daily_bar.amount),
    adj_factor = COALESCE(excluded.adj_factor, daily_bar.adj_factor)
"""


def load_csv(path: str) -> pd.DataFrame:
    """读单个 CSV 并规范化为 daily_bar 的字段顺序。"""
    df = pd.read_csv(path)
    # 若将来 CSV 补了代码列, 优先用真实代码; 否则回落到文件名前缀
    code_col = next((c for c in ("ts_code", "code", "symbol") if c in df.columns), None)
    stem = os.path.splitext(os.path.basename(path))[0]

    df["ts_code"] = df[code_col].astype(str) if code_col else stem
    # 统一成 'YYYY-MM-DD' 文本, 保证 MA20 的排序与跨源 JOIN 不出错
    df["trade_date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    for col in ("amount", "adj_factor"):
        if col not in df.columns:
            df[col] = None

    cols = ["ts_code", "trade_date", "open", "high", "low", "close",
            "volume", "amount", "adj_factor"]
    return df[cols]


def main() -> int:
    files = sorted(glob.glob(os.path.join(CSV_DIR, "*.csv")))
    if not files:
        print(f"[migrate] 未找到 CSV: {CSV_DIR}", file=sys.stderr)
        return 1

    conn = init_db()
    print(f"[migrate] 数据库: {DB_PATH}")
    print(f"[migrate] 源目录: {CSV_DIR}  ({len(files)} 个文件)\n")

    total_csv_rows = 0      # CSV 原始行数之和
    total_unique_rows = 0   # 去掉「同一标的同一天」重复后的行数
    dup_report = []
    migrated_codes = []     # 本次迁移涉及的 ts_code, 用于精确校验

    print(f"{'文件':<14} {'ts_code':<10} {'CSV行数':>8} {'去重后':>8}  {'日期区间'}")
    print("-" * 72)

    for path in files:
        df = load_csv(path)
        n_raw = len(df)

        before = len(df)
        df = df.drop_duplicates(subset=["ts_code", "trade_date"], keep="last")
        n_dup = before - len(df)
        if n_dup:
            dup_report.append((os.path.basename(path), n_dup))

        with conn:
            conn.executemany(UPSERT_SQL, df.itertuples(index=False, name=None))

        total_csv_rows += n_raw
        total_unique_rows += len(df)
        migrated_codes.extend(df["ts_code"].unique().tolist())
        print(f"{os.path.basename(path):<14} {df['ts_code'].iloc[0]:<10} "
              f"{n_raw:>8,} {len(df):>8,}  "
              f"{df['trade_date'].min()} ~ {df['trade_date'].max()}")

    # 只统计本次迁移的 ts_code, 避免把 ETF 数据(daily_pull_etf.py 写入)算进来
    placeholders = ",".join("?" * len(migrated_codes))
    migrated_rows = conn.execute(
        f"SELECT COUNT(*) FROM daily_bar WHERE ts_code IN ({placeholders})",
        migrated_codes,
    ).fetchone()[0]
    db_rows = conn.execute("SELECT COUNT(*) FROM daily_bar").fetchone()[0]
    db_codes = conn.execute("SELECT COUNT(DISTINCT ts_code) FROM daily_bar").fetchone()[0]

    print("-" * 72)
    print(f"{'合计':<25} {total_csv_rows:>8,} {total_unique_rows:>8,}")

    if dup_report:
        print("[migrate] CSV 内重复(同标的同一天, 保留最后一条):")
        for name, n in dup_report:
            print(f"           - {name}: {n} 行")

    print(f"\n[migrate] daily_bar 全表: {db_rows:,} 行 / {db_codes} 个标的"
          f"(含 ETF 等其他来源)")
    print(f"[migrate] 其中 CSV 来源 : {migrated_rows:,} 行 / {len(migrated_codes)} 个标的")

    # 校验: CSV 来源的库内行数应精确等于「各 CSV 去重后行数之和」
    if migrated_rows == total_unique_rows:
        print(f"[migrate] ✅ 行数校验通过: 库内 {migrated_rows:,} == CSV 合计 {total_unique_rows:,}")
        rc = 0
    else:
        diff = migrated_rows - total_unique_rows
        print(f"[migrate] ❌ 行数校验失败: 库内 {migrated_rows:,} "
              f"vs CSV {total_unique_rows:,} (差 {diff:+,})")
        rc = 1

    conn.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())
