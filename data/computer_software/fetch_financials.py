#!/usr/bin/env python3
"""
拉取 130 只成分股季度财务报表(F1/F2/F3/F4 因子数据源)
=========================================================
数据源: akshare 新浪接口 stock_financial_report_sina(合并期末)
  - 利润表: 营业总收入 / 销售费用 / 净利润
  - 现金流量表: 经营活动产生的现金流量净额
输出: data/computer_software/financials/quarterly_20260804.parquet (长表)

无前视纪律:
  - 新浪返回值为"年初至报告期累计(YTD)"口径, 本脚本将其转换为 TTM(滚动12个月):
      TTM(q,Y) = cum(q,Y) + annual(Y-1) - cum(q,Y-1)
    TTM 仅引用历史已披露数据, 无未来信息。
  - 同时记录 公告日期(利润表/现金流量表取较晚者), factor_test 按公告日期前向填充,
    确保 T 日只能用已公告的财报(无前视)。

注: 原东方财富 stock_*_sheet_by_report_em 接口已于 2026-08 失效(页面 302 改版,
akshare 解析 hidctype 报错), 故改用新浪源。
"""
import os, sys, time, json
import warnings
warnings.filterwarnings("ignore")
import akshare as ak
import numpy as np
import pandas as pd
from datetime import datetime

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "financials")
os.makedirs(OUT_DIR, exist_ok=True)

members = pd.read_csv(os.path.join(BASE, "members_20260804.csv"), encoding="utf-8-sig", dtype={"证券代码": str})
members["证券代码"] = members["证券代码"].str.zfill(6)
stocks = list(zip(members["证券代码"], members["证券名称"]))
print(f"成分股: {len(stocks)} 只", flush=True)

# 新浪接口代码: sh/sz 前缀(小写) + 6位代码
def sina_symbol(code):
    return ("sh" if code.startswith(("6", "9", "5")) else "sz") + code

def fetch_retry(symbol, sheet, retries=3):
    """sheet: '利润表' / '现金流量表'"""
    for a in range(retries):
        try:
            df = ak.stock_financial_report_sina(stock=symbol, symbol=sheet)
            if df is not None and len(df) > 0:
                return df
        except Exception as e:
            print(f"    {sheet} {symbol} attempt{a+1}: {type(e).__name__}", flush=True)
        time.sleep(2 * (a + 1))
    return None

def pick(df, col):
    """取列, 缺失返回 None; 公告日期解析为日期(便于无前视映射)"""
    if df is None or col not in df.columns:
        return None
    v = df[["报告日", "公告日期", col]].copy()
    v["公告日期"] = pd.to_datetime(v["公告日期"], format="%Y%m%d", errors="coerce")
    if len(v) == 0:
        return None
    return v

def to_ttm(grp):
    """grp: 单股票 [report_date, year, qtr, val] 已按报告日排序; 返回带 ttm 列"""
    grp = grp.sort_values("report_date").reset_index(drop=True)
    annual = grp[grp["qtr"] == 4].set_index("year")["val"]      # year -> 年报累计
    cum = grp.set_index(["year", "qtr"])["val"]                 # (year,qtr) -> 累计
    ttm = np.full(len(grp), np.nan)
    for i, r in grp.iterrows():
        Y, q, v = r["year"], r["qtr"], r["val"]
        if q == 4:
            ttm[i] = v                                            # 年报本身即 TTM
        else:
            fp = annual.get(Y - 1, np.nan)
            sq = cum.get((Y - 1, q), np.nan)
            if np.isfinite(fp) and np.isfinite(sq):
                ttm[i] = v + fp - sq
    grp = grp.copy()
    grp["ttm"] = ttm
    return grp

rows = []
failed = []
t0 = time.time()
for i, (code, name) in enumerate(stocks):
    sym = sina_symbol(code)
    pl = fetch_retry(sym, "利润表")
    cf = fetch_retry(sym, "现金流量表")
    # 利润表字段
    rev = pick(pl, "营业总收入")
    se = pick(pl, "销售费用")
    npf = pick(pl, "净利润")
    # 现金流量表字段
    ocf = pick(cf, "经营活动产生的现金流量净额")

    if rev is None and ocf is None:
        failed.append(code)
        print(f"  ✗ [{i+1}/{len(stocks)}] {code} {name} 拉取失败", flush=True)
        continue

    # 统一到 report_date 维度: 数值列 outer 合并, 公告日期单独取 max(更保守, 无前视)
    parts = [d for d in [rev, se, npf, ocf] if d is not None]
    val_frames = [d[["报告日", d.columns[2]]] for d in parts]   # 各数值列
    ann_frames = [d[["报告日", "公告日期"]] for d in parts]
    base = val_frames[0]
    for vf in val_frames[1:]:
        base = base.merge(vf, on="报告日", how="outer")
    ann = ann_frames[0].rename(columns={"公告日期": "ann_0"})
    for j, a in enumerate(ann_frames[1:], start=1):
        ann = ann.merge(a.rename(columns={"公告日期": f"ann_{j}"}), on="报告日", how="outer")
    base = base.sort_values("报告日")
    ann = ann.sort_values("报告日")
    base["ann_date"] = ann[[c for c in ann.columns if c != "报告日"]].max(axis=1)
    # 重命名数值列
    ren = {}
    if rev is not None: ren["营业总收入"] = "revenue_cum"
    if se is not None: ren["销售费用"] = "sale_exp_cum"
    if npf is not None: ren["净利润"] = "net_profit_cum"
    if ocf is not None: ren["经营活动产生的现金流量净额"] = "ocf_cum"
    base = base.rename(columns=ren)

    base["report_date"] = pd.to_datetime(base["报告日"], format="%Y%m%d")
    base["ann_date"] = pd.to_datetime(base["ann_date"], format="%Y%m%d", errors="coerce")
    base["year"] = base["report_date"].dt.year
    base["qtr"] = base["report_date"].dt.month // 3

    # TTM 转换(逐指标)
    for cum_col, ttm_col in [("revenue_cum", "ttm_revenue"), ("sale_exp_cum", "ttm_sale_exp"),
                             ("net_profit_cum", "ttm_net_profit"), ("ocf_cum", "ttm_ocf")]:
        if cum_col in base.columns:
            t = to_ttm(base[["report_date", "year", "qtr", cum_col]].rename(columns={cum_col: "val"}))
            base[ttm_col] = t["ttm"].values
        else:
            base[ttm_col] = np.nan

    base["stock_code"] = code
    keep = ["stock_code", "report_date", "ann_date", "revenue_cum", "sale_exp_cum",
            "net_profit_cum", "ocf_cum", "ttm_revenue", "ttm_sale_exp", "ttm_net_profit", "ttm_ocf"]
    out = base[[c for c in keep if c in base.columns]].copy()
    rows.append(out)
    if (i + 1) % 20 == 0 or i == len(stocks) - 1:
        print(f"  ✓ [{i+1}/{len(stocks)}] 用时{time.time()-t0:.0f}s 失败{len(failed)}", flush=True)
    time.sleep(0.3)

if rows:
    df = pd.concat(rows, ignore_index=True)
    df = df.sort_values(["stock_code", "report_date"]).reset_index(drop=True)
    path = os.path.join(OUT_DIR, "quarterly_20260804.parquet")
    df.to_parquet(path, index=False)
    print(f"\n财务数据已保存: {path} | {len(df):,} 行 (股票{df['stock_code'].nunique()}只)", flush=True)
    print(f"报告期范围: {df['report_date'].min().date()} ~ {df['report_date'].max().date()}", flush=True)
    print(f"公告期范围: {df['ann_date'].min().date()} ~ {df['ann_date'].max().date()}", flush=True)
    # TTM 覆盖概览
    for c in ["ttm_revenue", "ttm_sale_exp", "ttm_net_profit", "ttm_ocf"]:
        nonnull = df[c].notna().sum()
        print(f"  {c}: 非空 {nonnull:,}/{len(df):,}")
print(f"失败: {failed if failed else '无'}", flush=True)
print(f"总用时: {time.time()-t0:.0f}s", flush=True)
