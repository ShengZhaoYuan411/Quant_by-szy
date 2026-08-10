"""
prices.py — 行情拉取(个股 / ETF / 逆回购)
==========================================
统一入口:给定代码 → 最近交易日收盘价 / 涨跌幅 / 历史序列。
数据源:akshare。逆回购用当日利率,不适用"收盘价"概念。
"""
from datetime import datetime, timedelta
from functools import lru_cache

import pandas as pd

# 沪市逆回购代码段:204001~204182
SSE_REPO = {"204001", "204002", "204003", "204004", "204007", "204014",
            "204028", "204091", "204182"}
# 深市逆回购代码段:131810~131910 等
SZSE_REPO = {"131810", "131811", "131800", "131809", "131801", "131802",
             "131803", "131805", "131806", "131807", "131808"}


def is_repo(code: str) -> bool:
    return code in SSE_REPO or code in SZSE_REPO


def is_etf(code: str) -> bool:
    """5/15/16 开头 6 位为 ETF 常见(510/511/512/513/515/516/518/159...)"""
    return len(code) == 6 and code.startswith(("5", "15", "16"))


def _last_trade_date() -> str:
    """最近一个工作日(简化;节假日由行情缺失兜底)"""
    d = datetime.now()
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.strftime("%Y%m%d")


@lru_cache(maxsize=64)
def get_hist(code: str, days: int = 120) -> pd.DataFrame:
    """
    返回日线 DataFrame:date, open, high, low, close, volume(按日期升序)。
    个股/ETF 用 akshare;逆回购返回利率序列(字段统一 close=年化利率%)。
    """
    import akshare as ak

    end = _last_trade_date()
    start = (datetime.now() - timedelta(days=days * 2)).strftime("%Y%m%d")

    if is_repo(code):
        df = ak.bond_buy_back_hist_em(symbol=code)
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.rename(columns={"日期": "date", "收盘": "close"})
        df["date"] = pd.to_datetime(df["date"])
        return df[["date", "close"]].sort_values("date").tail(days).reset_index(drop=True)

    if is_etf(code):
        df = ak.fund_etf_hist_em(symbol=code, period="daily",
                                 start_date=start, end_date=end, adjust="qfq")
    else:
        df = ak.stock_zh_a_hist(symbol=code, period="daily",
                                start_date=start, end_date=end, adjust="qfq")
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.rename(columns={"日期": "date", "开盘": "open", "最高": "high",
                            "最低": "low", "收盘": "close", "成交量": "volume"})
    df["date"] = pd.to_datetime(df["date"])
    cols = [c for c in ["date", "open", "high", "low", "close", "volume"] if c in df.columns]
    return df[cols].sort_values("date").tail(days).reset_index(drop=True)


def last_close(code: str):
    """最近交易日收盘价;逆回购返回最近年化利率(%)。无数据返回 None。"""
    df = get_hist(code, days=5)
    if df.empty:
        return None
    return float(df["close"].iloc[-1])


def last_day_change(code: str) -> float:
    """最近交易日涨跌幅(小数,如 0.0123=+1.23%);不足两天返回 0"""
    df = get_hist(code, days=5)
    if len(df) < 2 or "close" not in df:
        return 0.0
    prev, last = float(df["close"].iloc[-2]), float(df["close"].iloc[-1])
    return (last / prev - 1.0) if prev else 0.0


if __name__ == "__main__":
    for code in ["510300", "159915", "000001", "204001"]:
        c = last_close(code)
        chg = last_day_change(code)
        print(f"{code}: close={c} chg={chg:+.2%}")
