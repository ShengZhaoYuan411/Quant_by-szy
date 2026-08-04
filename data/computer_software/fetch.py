#!/usr/bin/env python3
"""
任务 1.2 — 拉取申万二级"软件开发"板块日线数据
================================================
数据源: akshare
成分股: ak.index_component_sw(symbol="801104")  # 申万二级 软件开发, 130只
输出:   data/computer_software/daily_YYYYMMDD.parquet
        data/computer_software/members_YYYYMMDD.csv (成分股列表)
用法:   python3 data/computer_software/fetch.py [--start 20160101] [--end 20260804]
"""
import sys, os, time, argparse
import warnings
warnings.filterwarnings("ignore")

import akshare as ak
import pandas as pd
import numpy as np
from datetime import datetime

SECTOR_CODE = "801104"          # 申万二级: 软件开发
SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)))

def get_members():
    """获取申万软件开发成分股(带缓存,当天不重复请求)"""
    today = datetime.now().strftime("%Y%m%d")
    cache = os.path.join(SAVE_DIR, f"members_{today}.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache, dtype={"证券代码": str})
    df = ak.index_component_sw(symbol=SECTOR_CODE)
    df["证券代码"] = df["证券代码"].astype(str).str.zfill(6)
    df.to_csv(cache, index=False, encoding="utf-8-sig")
    return df

def fetch_one(code, name, start, end, retries=2):
    """拉取单只股票日线,失败重试"""
    for attempt in range(retries + 1):
        try:
            df = ak.stock_zh_a_hist(
                symbol=code, period="daily",
                start_date=start, end_date=end, adjust="qfq",
            )
            if df is not None and len(df) > 0:
                return df
        except Exception:
            pass
        time.sleep(1.0 + attempt)  # 退避
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20160101")
    ap.add_argument("--end", default=datetime.now().strftime("%Y%m%d"))
    args = ap.parse_args()

    print("=" * 55)
    print("  任务1.2: 软件开发板块数据拉取")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  区间 {args.start} ~ {args.end}")
    print("=" * 55)

    # Step 1: 成分股
    members = get_members()
    stock_list = members["证券代码"].tolist()
    names = dict(zip(members["证券代码"], members["证券名称"]))
    print(f"[1] 成分股: {len(stock_list)} 只 (申万二级 801104 软件开发)")

    # Step 2: 逐只拉取
    all_data, failed = [], []
    t0 = time.time()
    for i, code in enumerate(stock_list):
        df = fetch_one(code, names.get(code, code), args.start, args.end)
        if df is None:
            failed.append(code)
            print(f"  ✗ [{i+1}/{len(stock_list)}] {code} {names.get(code,'')} — 失败")
        else:
            df["stock_code"] = code
            df["stock_name"] = names.get(code, "")
            all_data.append(df)
            if (i + 1) % 20 == 0 or i == len(stock_list) - 1:
                el = time.time() - t0
                print(f"  已完成 {i+1}/{len(stock_list)} (用时 {el:.0f}s, 失败 {len(failed)})")
        time.sleep(0.4)  # 限流

    print(f"\n[2] 成功: {len(all_data)} | 失败: {len(failed)}")
    if failed:
        print(f"    失败列表: {failed}")

    if not all_data:
        print("  无任何数据,退出")
        sys.exit(1)

    # Step 3: 合并 + 标准化
    df_all = pd.concat(all_data, ignore_index=True)
    df_all = df_all.rename(columns={
        "日期": "trade_date", "开盘": "open", "收盘": "close",
        "最高": "high", "最低": "low", "成交量": "volume", "成交额": "amount",
        "振幅": "amplitude", "涨跌幅": "pct_change", "涨跌额": "change",
        "换手率": "turnover_rate",
    })
    df_all["trade_date"] = pd.to_datetime(df_all["trade_date"])
    df_all = df_all.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    # 存储
    save_path = os.path.join(SAVE_DIR, f"daily_{datetime.now():%Y%m%d}.parquet")
    df_all.to_parquet(save_path, index=False)
    print(f"\n[3] 已保存: {save_path}")
    print(f"    总行数: {len(df_all):,} | 股票数: {df_all['stock_code'].nunique()}")

    # Step 4: 验证
    print("\n[4] 数据验证")
    cnt = df_all.groupby("stock_code")["trade_date"].count()
    print(f"    每只记录数: min={cnt.min()} max={cnt.max()} mean={cnt.mean():.0f} | 少于2000条的: {(cnt<2000).sum()} 只")
    print(f"    时间范围: {df_all['trade_date'].min().date()} ~ {df_all['trade_date'].max().date()}")
    print(f"    缺失值: {df_all.isnull().sum().sum():,} 个单元格")
    df_all["ret"] = df_all.groupby("stock_code")["close"].pct_change()
    anomalies = df_all[df_all["ret"].abs() > 0.11]
    print(f"    异常涨跌幅(>±11%): {len(anomalies):,} 条 (含新股上市首日/复权边界)")

if __name__ == "__main__":
    main()
