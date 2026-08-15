#!/usr/bin/env python3
"""
P1 决策回测对比: Buy&Hold / MA20 / MA20+量价因子评分
=====================================================
用法:
    env -u PYTHONPATH -u VIRTUAL_ENV python3.14 data/etf_strategy/backtest_compare.py [ts_code]

默认 sh588000。输出三种规则的总收益、最大回撤、交易次数、胜率。
评分规则与 v8/src/decision.rs 保持一致:
    MA20 BUY +2 / WAIT -1
    Q4 低换手: z<=-1 +1, z>=1 -1
    Q1 动量: 60日>=3% +1, <=-3% -1
    Q6 相对强弱: >=5% +1, <=-5% -1
    可选 AI regime: bull +1, bear -1 (若 etf_ai_signal 有数据)
"""
import os
import sys

import numpy as np
import pandas as pd

from init_db import connect, DB_PATH

FUTURE_DAYS = [5, 10, 20]


def load_daily(conn, ts_code: str) -> pd.DataFrame:
    df = pd.read_sql_query(
        "SELECT trade_date, close, volume FROM daily_bar WHERE ts_code=? AND close IS NOT NULL ORDER BY trade_date",
        conn,
        params=(ts_code,),
    )
    return df


def load_regime(conn, ts_code: str) -> pd.DataFrame:
    try:
        df = pd.read_sql_query(
            "SELECT trade_date, regime FROM etf_ai_signal WHERE ts_code=? ORDER BY trade_date",
            conn,
            params=(ts_code,),
        )
        return df
    except Exception:
        return pd.DataFrame(columns=["trade_date", "regime"])


def add_features(df: pd.DataFrame, regime: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ma20"] = df["close"].rolling(20).mean()
    df["ma60"] = df["close"].rolling(60).mean()
    df["mom20"] = df["close"] / df["close"].shift(20) - 1.0
    df["mom60"] = df["close"] / df["close"].shift(60) - 1.0
    df["rel"] = df["close"] / df["ma60"] - 1.0
    vol_ma = df["volume"].rolling(20).mean()
    df["turnover_ratio"] = df["volume"] / vol_ma
    # 换手 z: 近 60 日滚动 z-score
    def zscore(s: pd.Series) -> pd.Series:
        return (s - s.rolling(60).mean()) / s.rolling(60).std()
    df["turnover_z"] = zscore(df["turnover_ratio"])

    # 评分
    score = np.zeros(len(df))
    score[df["close"] > df["ma20"]] += 2
    score[df["close"] <= df["ma20"]] -= 1
    score[df["turnover_z"] <= -1.0] += 1
    score[df["turnover_z"] >= 1.0] -= 1
    score[df["mom60"] >= 0.03] += 1
    score[df["mom60"] <= -0.03] -= 1
    score[df["rel"] >= 0.05] += 1
    score[df["rel"] <= -0.05] -= 1
    df["score"] = score

    if not regime.empty:
        regime_map = {"bull": 1, "neutral": 0, "bear": -1}
        df = df.merge(regime, on="trade_date", how="left")
        df["regime_score"] = df["regime"].map(regime_map).fillna(0)
        df["score"] = df["score"] + df["regime_score"]
    else:
        df["regime_score"] = 0.0

    return df


def simulate(df: pd.DataFrame, mode: str, buy_threshold: int = 3) -> dict:
    """mode: 'bh' / 'ma20' / 'ma20_score'"""
    df = df.dropna(subset=["close"]).reset_index(drop=True)
    if mode == "bh":
        if len(df) < 2:
            return {"mode": mode, "total_return": 0.0, "max_drawdown": 0.0, "trades": 0, "win_rate": 0.0}
        ret = df["close"].iloc[-1] / df["close"].iloc[0] - 1.0
        equity = df["close"] / df["close"].iloc[0]
        dd = (equity.cummax() - equity).max()
        return {"mode": mode, "total_return": ret * 100, "max_drawdown": dd * 100, "trades": 0, "win_rate": 0.0}

    cash = 1.0
    shares = 0.0
    entry = 0.0
    trades = 0
    wins = 0
    peak = 1.0
    max_dd = 0.0

    for i in range(len(df)):
        close = df["close"].iloc[i]
        ma20 = df["ma20"].iloc[i]
        score = df["score"].iloc[i]
        if np.isnan(ma20):
            continue

        total = shares * close if shares > 0 else cash
        if total > peak:
            peak = total
        dd = (peak - total) / peak if peak > 0 else 0
        max_dd = max(max_dd, dd)

        if mode == "ma20":
            buy_signal = close > ma20
            sell_signal = close < ma20
        else:  # ma20_score
            buy_signal = close > ma20 and score >= buy_threshold
            sell_signal = close < ma20 or score <= -1

        if shares == 0 and buy_signal:
            shares = cash / close
            entry = close
            cash = 0.0
        elif shares > 0 and sell_signal:
            pnl = close / entry - 1.0
            cash = shares * close
            shares = 0.0
            trades += 1
            if pnl > 0:
                wins += 1

    if shares > 0:
        last = df["close"].iloc[-1]
        pnl = last / entry - 1.0
        cash = shares * last
        trades += 1
        if pnl > 0:
            wins += 1

    return {
        "mode": mode,
        "total_return": (cash - 1.0) * 100,
        "max_drawdown": max_dd * 100,
        "trades": trades,
        "win_rate": wins / trades * 100 if trades else 0.0,
    }


def main() -> None:
    ts_code = sys.argv[1] if len(sys.argv) > 1 else "sh588000"
    conn = connect()
    daily = load_daily(conn, ts_code)
    if daily.empty:
        print(f"[backtest_compare] {ts_code} 无数据")
        return
    regime = load_regime(conn, ts_code)
    df = add_features(daily, regime)
    print(f"[backtest_compare] {ts_code} 数据 {len(df)} 行, 区间 {df['trade_date'].iloc[0]} ~ {df['trade_date'].iloc[-1]}")
    results = []
    for mode in ["bh", "ma20", "ma20_score"]:
        r = simulate(df, mode)
        results.append(r)
        print(f"  {mode:<12} 收益 {r['total_return']:8.2f}%  回撤 {r['max_drawdown']:6.2f}%  "
              f"交易 {r['trades']:4d}  胜率 {r['win_rate']:5.1f}%")


if __name__ == "__main__":
    main()
