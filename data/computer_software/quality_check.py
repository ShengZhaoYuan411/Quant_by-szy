#!/usr/bin/env python3
"""
数据质量检查 — 软件开发板块 + 沪深300基准
========================================
输出: 每只股票条数分布 / ±11% 异常 / 缺失值 / 与基准的时间对齐
"""
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np

MAIN = "data/computer_software/daily_20260804.parquet"
BENCH = "data/benchmark/hs300_000300.parquet"

df = pd.read_parquet(MAIN)
print(f"=== 软件开发板块 ===")
print(f"总行数: {len(df):,} | 股票数: {df['stock_code'].nunique()} | 时间: {df['trade_date'].min().date()} ~ {df['trade_date'].max().date()}")

print(f"\n[1] 每只股票数据条数")
cnt = df.groupby("stock_code")["trade_date"].count()
print(f"    min={cnt.min()} max={cnt.max()} mean={cnt.mean():.0f} median={cnt.median():.0f}")
print(f"    条数<2000: {(cnt<2000).sum()} 只 | 条数>=2000: {(cnt>=2000).sum()} 只")
print(f"    最少5只: {cnt.nsmallest(5).to_dict()}")

print(f"\n[2] 单日涨跌幅 ±11% 异常")
df["ret"] = df.groupby("stock_code")["close"].pct_change()
anom = df[df["ret"].abs() > 0.11]
print(f"    异常记录: {len(anom):,} 条 / {len(df):,} 总 ({len(anom)/len(df)*100:.2f}%)")
if len(anom):
    print(f"    涉及股票: {anom['stock_code'].nunique()} 只")
    print(f"    按股票 top5: {anom.groupby('stock_code').size().nlargest(5).to_dict()}")
    # 检查是否集中在上市首日/复权边界
    first_days = df.groupby("stock_code")["trade_date"].min()
    anom_days = anom.set_index(["stock_code","trade_date"]).index
    is_first = [ (c, d) in zip(anom["stock_code"], anom["trade_date"]) and first_days.get(c) == d for c, d in zip(anom["stock_code"], anom["trade_date"]) ]
    print(f"    其中上市首日: {sum(1 for x in anom_days if x[1]==first_days.get(x[0]))} 条")

print(f"\n[3] 缺失值")
nulls = df.isnull().sum()
print(f"    总缺失单元格: {nulls.sum():,}")
print(nulls[nulls > 0].to_string() if (nulls > 0).any() else "    无缺失 ✅")

print(f"\n[4] 与沪深300基准对齐")
try:
    b = pd.read_parquet(BENCH)
    print(f"    基准行数: {len(b):,} | {b['trade_date'].min().date()} ~ {b['trade_date'].max().date()}")
    common = set(df["trade_date"]).intersection(set(b["trade_date"]))
    print(f"    板块与基准共同交易日: {len(common)} 天")
    only_bench = set(b["trade_date"]) - set(df["trade_date"])
    only_sec = set(df["trade_date"]) - set(b["trade_date"])
    print(f"    仅在基准: {len(only_bench)} 天 | 仅在板块: {len(only_sec)} 天")
except FileNotFoundError:
    print("    基准文件尚未生成")
