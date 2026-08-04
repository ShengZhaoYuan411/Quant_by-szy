#!/usr/bin/env python3
"""
任务1.2 最终版 — 统一数据源(新浪)拉取软件开发板块 130 只 + 沪深300基准
========================================================================
统一用新浪接口,保证全部股票前复权口径一致。
输出:
  data/computer_software/daily_20260804.parquet  (130只, 统一口径)
  data/benchmark/hs300_000300.parquet            (沪深300基准)
"""
import os, sys, time
import warnings
warnings.filterwarnings("ignore")
import akshare as ak
import pandas as pd
from datetime import datetime

BASE = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.join(os.path.dirname(BASE), "benchmark")
os.makedirs(BENCH_DIR, exist_ok=True)
START, END = "2016-01-01", "2026-08-04"

def to_sina(code):
    """转新浪代码格式: sh/sz + 6位"""
    return ("sh" if code.startswith(("6", "9", "5")) else "sz") + code

def fetch_sina(code, retries=3):
    for attempt in range(retries):
        try:
            df = ak.stock_zh_a_daily(symbol=to_sina(code), start_date=START, end_date=END, adjust="qfq")
            if df is not None and len(df) > 0:
                return df
        except Exception as e:
            print(f"    attempt {attempt+1}: {type(e).__name__}")
        time.sleep(1.5 * (attempt + 1))
    return None

def stdize(df, code, name, is_index=False):
    """标准化列名, 统一 schema"""
    df = df.copy()
    df["trade_date"] = pd.to_datetime(df["date"])
    df = df.rename(columns={"open": "open", "high": "high", "low": "low",
                            "close": "close", "volume": "volume", "amount": "amount"})
    out = pd.DataFrame({
        "trade_date": df["trade_date"],
        "open": df["open"], "high": df["high"], "low": df["low"], "close": df["close"],
        "volume": df["volume"],
        "amount": df["amount"] if "amount" in df.columns else float("nan"),
        "turnover_rate": df["turnover"] if "turnover" in df.columns else float("nan"),
        "stock_code": code, "stock_name": name,
    })
    return out

def main():
    print("=" * 55)
    print("  软件开发板块 130 只 + 沪深300 — 统一新浪数据源")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 55)

    members = pd.read_csv(os.path.join(BASE, "members_20260804.csv"), encoding="utf-8-sig", dtype={"证券代码": str})
    members["证券代码"] = members["证券代码"].str.zfill(6)
    stocks = list(zip(members["证券代码"], members["证券名称"]))
    print(f"[1] 成分股: {len(stocks)} 只")

    all_df, failed = [], []
    t0 = time.time()
    for i, (code, name) in enumerate(stocks):
        df = fetch_sina(code)
        if df is None:
            failed.append(code)
            print(f"  ✗ [{i+1}/{len(stocks)}] {code} {name} — 失败")
        else:
            all_df.append(stdize(df, code, name))
            if (i + 1) % 20 == 0 or i == len(stocks) - 1:
                print(f"  ✓ 已完成 {i+1}/{len(stocks)} (用时 {time.time()-t0:.0f}s, 失败 {len(failed)})")
        time.sleep(0.5)
    print(f"[2] 成功: {len(all_df)} | 失败: {len(failed)}")
    if failed:
        print(f"    失败: {failed}")

    if all_df:
        out = pd.concat(all_df, ignore_index=True).sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
        p = os.path.join(BASE, "daily_20260804.parquet")
        out.to_parquet(p, index=False)
        print(f"[3] 板块数据已保存: {p} | {len(out):,} 行 / {out['stock_code'].nunique()} 只")

    # 沪深300基准
    print("\n[3] 沪深300基准...")
    b = None
    for attempt in range(3):
        try:
            b = ak.stock_zh_index_daily(symbol="sh000300")
            break
        except Exception as e:
            print(f"    attempt {attempt+1}: {type(e).__name__}")
        time.sleep(2)
    if b is not None:
        b = b[b["date"] >= pd.Timestamp(START)]
        b = stdize(b, "000300", "沪深300", is_index=True)
        bp = os.path.join(BENCH_DIR, "hs300_000300.parquet")
        b.to_parquet(bp, index=False)
        print(f"  ✓ 沪深300: {len(b):,} 行 | {b['trade_date'].min().date()} ~ {b['trade_date'].max().date()} | {bp}")

    print(f"\n完成。总用时 {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
