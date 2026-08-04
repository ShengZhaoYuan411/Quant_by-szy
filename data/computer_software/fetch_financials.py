#!/usr/bin/env python3
"""
拉取 130 只成分股季度财务报表(F1/F2/F3/F4 因子数据源)
=========================================================
每只: 现金流量表(NETCASH_OPERATE) + 利润表(OPERATE_INCOME/SALE_EXPENSE/RESEARCH_EXPENSE/NETPROFIT)
输出: data/computer_software/financials/quarterly_20260804.parquet (长表)
"""
import os, sys, time, json
import warnings
warnings.filterwarnings("ignore")
import akshare as ak
import pandas as pd
from datetime import datetime

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "financials")
os.makedirs(OUT_DIR, exist_ok=True)

members = pd.read_csv(os.path.join(BASE, "members_20260804.csv"), encoding="utf-8-sig", dtype={"证券代码": str})
members["证券代码"] = members["证券代码"].str.zfill(6)
stocks = list(zip(members["证券代码"], members["证券名称"]))
print(f"成分股: {len(stocks)} 只", flush=True)

def sina_symbol(code):
    return ("sh" if code.startswith(("6", "9", "5")) else "sz") + code

def fetch_retry(api, symbol, retries=3):
    for a in range(retries):
        try:
            df = getattr(ak, api)(symbol=symbol)
            if df is not None and len(df) > 0:
                return df
        except Exception as e:
            print(f"    {api} {symbol} attempt{a+1}: {type(e).__name__}", flush=True)
        time.sleep(2 * (a + 1))
    return None

def extract(df, field):
    if df is None or field not in df.columns:
        return None
    v = df[["REPORT_DATE", field]].dropna().copy()
    if len(v) == 0:
        return None
    v["REPORT_DATE"] = pd.to_datetime(v["REPORT_DATE"])
    v = v.sort_values("REPORT_DATE")
    return v

rows = []
failed = []
t0 = time.time()
for i, (code, name) in enumerate(stocks):
    sym = sina_symbol(code).upper()
    cf = fetch_retry("stock_cash_flow_sheet_by_report_em", sym)
    ps = fetch_retry("stock_profit_sheet_by_report_em", sym)
    n_cf = extract(cf, "NETCASH_OPERATE")
    n_oi = extract(ps, "OPERATE_INCOME")
    n_se = extract(ps, "SALE_EXPENSE")
    n_re = extract(ps, "RESEARCH_EXPENSE")
    n_np = extract(ps, "NETPROFIT")
    if n_cf is None and n_oi is None:
        failed.append(code)
        print(f"  ✗ [{i+1}/{len(stocks)}] {code} {name} 拉取失败", flush=True)
    else:
        for label, dfv in [("netcash_operate", n_cf), ("operate_income", n_oi),
                           ("sale_expense", n_se), ("research_expense", n_re), ("netprofit", n_np)]:
            if dfv is not None:
                for _, r in dfv.iterrows():
                    rows.append({"stock_code": code, "report_date": r["REPORT_DATE"], label: r[dfv.columns[1]]})
        if (i + 1) % 20 == 0 or i == len(stocks) - 1:
            print(f"  ✓ [{i+1}/{len(stocks)}] 用时{time.time()-t0:.0f}s 失败{len(failed)}", flush=True)
    time.sleep(0.3)

if rows:
    df = pd.DataFrame(rows)
    # 长表转宽表: 每股票每季度一行
    wide = df.pivot_table(index=["stock_code", "report_date"], values=["netcash_operate", "operate_income",
                                                                      "sale_expense", "research_expense", "netprofit"],
                          aggfunc="first").reset_index()
    path = os.path.join(OUT_DIR, "quarterly_20260804.parquet")
    wide.to_parquet(path, index=False)
    print(f"\n财务数据已保存: {path} | {len(wide):,} 行 (股票{wide['stock_code'].nunique()}只)", flush=True)
    print(f"时间范围: {wide['report_date'].min().date()} ~ {wide['report_date'].max().date()}", flush=True)
print(f"失败: {failed if failed else '无'}", flush=True)
print(f"总用时: {time.time()-t0:.0f}s", flush=True)
