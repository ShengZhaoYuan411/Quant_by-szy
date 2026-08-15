#!/usr/bin/env python3
"""
P1/M3 外生因子 IC 检验
=======================
对 exogenous_factor 表中每个因子, 与 daily_bar 中各 ETF/指数的未来 5/10/20 日收益做 IC 检验。
输出 Pearson / Spearman 相关与样本数; IC 显著且方向稳定才考虑接入决策。

用法:
    env -u PYTHONPATH -u VIRTUAL_ENV python3.14 data/etf_strategy/ic_test_exogenous.py
"""
import os
import sqlite3

import numpy as np
import pandas as pd

from init_db import connect, DB_PATH

FUTURE_DAYS = [5, 10, 20]


def load_daily(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT ts_code, trade_date, close FROM daily_bar WHERE close IS NOT NULL",
        conn,
    )


def load_factors(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT factor_name, trade_date, value, source FROM exogenous_factor",
        conn,
    )


def compute_ic(df: pd.DataFrame, factor: str, horizon: int) -> dict:
    # 每个标的内部计算未来收益
    df = df.sort_values(["ts_code", "trade_date"]).copy()
    df["fwd_ret"] = df.groupby("ts_code")["close"].transform(
        lambda s: s.shift(-horizon) / s - 1.0
    )
    sub = df[["trade_date", "value", "fwd_ret"]].dropna()
    if len(sub) < 30:
        return {"factor": factor, "horizon": horizon, "n": len(sub), "pearson": np.nan, "spearman": np.nan}
    pearson = sub["value"].corr(sub["fwd_ret"], method="pearson")
    spearman = sub["value"].corr(sub["fwd_ret"], method="spearman")
    return {
        "factor": factor,
        "horizon": horizon,
        "n": len(sub),
        "pearson": pearson,
        "spearman": spearman,
    }


def main() -> None:
    conn = connect()
    daily = load_daily(conn)
    factors = load_factors(conn)
    if factors.empty:
        print("[ic_test_exogenous] exogenous_factor 表为空, 请先导入数据。")
        print("  可用 import_exogenous.py <csv_path> 导入。")
        return

    print(f"[ic_test_exogenous] 因子数: {factors['factor_name'].nunique()}, 记录数: {len(factors)}")
    # 按因子+日期去重, 防止同因子同日多行
    factors = factors.drop_duplicates(["factor_name", "trade_date"])

    merged = daily.merge(factors, on="trade_date", how="inner")
    if merged.empty:
        print("[ic_test_exogenous] 因子与日线没有重叠日期。")
        return

    rows = []
    for factor, g in merged.groupby("factor_name"):
        for h in FUTURE_DAYS:
            rows.append(compute_ic(g, factor, h))

    out = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
