"""
================================================================
紫金矿业 (601899.SH) — 分钟级盘中监控
================================================================
功能: 获取5分钟K线 → 计算15+项实时指标 → 输出当前状态
用法: python notebooks/intraday_monitor.py

输出:
  - outputs/intraday/intraday_indicators.csv  (今日全部分钟指标, Excel可打开)
  - 终端打印当前最新一根K线的指标状态
================================================================
"""
import sys, os, warnings
warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'

from pathlib import Path
PROJECT_ROOT = Path(os.getcwd())
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
from datetime import datetime
import akshare as ak

# ================================================================
# 1. Get today's minute data (5-min bars)
# ================================================================
print("=" * 60)
print("  紫金矿业 (601899) — 分钟级盘中监控")
print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 60)

# Fetch 5-min data (Sina source covers ~recent 2 months)
print("\n[1] 获取 5分钟K线数据...")
df = ak.stock_zh_a_minute(symbol="sh601899", period="5")
df["day"] = pd.to_datetime(df["day"])
df = df.sort_values("day").reset_index(drop=True)

# Convert all numeric columns (Sina returns strings)
for col in ["open", "high", "low", "close", "volume", "amount"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Filter to today only
today = datetime.now()
today_date = today.date()
today_mask = df["day"].dt.date == today_date
df_today = df[today_mask].copy().reset_index(drop=True)

if len(df_today) == 0:
    # If no data for today yet, show last available day
    last_date = df["day"].dt.date.max()
    df_today = df[df["day"].dt.date == last_date].copy().reset_index(drop=True)
    is_live = False
    print(f"  今日暂无分钟数据, 显示最近交易日: {last_date}")
else:
    is_live = True
    print(f"  获取成功: {len(df_today)} 根K线 (今日 {today_date})")

recent = df[df["day"] >= df["day"].max() - pd.Timedelta(days=30)].copy()

# ================================================================
# 2. Compute Intraday Indicators
# ================================================================
print("\n[2] 计算分钟级技术指标...")

c = df_today["close"]
h = df_today["high"]
l = df_today["low"]
v = df_today["volume"]

# ---- 2.1 VWAP (成交量加权均价) ----
df_today["vwap"] = (df_today["amount"].cumsum() / v.cumsum()).fillna(c)

# ---- 2.2 Intraday Returns ----
df_today["ret_from_open"] = (c - c.iloc[0]) / c.iloc[0] * 100  # 相对开盘涨跌幅
df_today["ret_5min"] = c.pct_change() * 100  # 5分钟涨跌幅
df_today["ret_15min"] = c.pct_change(3) * 100  # 15分钟涨跌幅

# ---- 2.3 Moving Averages: use MULTI-DAY data (recent DF) for continuity ----
# Step A: compute indicators on the FULL recent dataset (cross-day continuity)
rc = recent["close"]

# MA on multi-day data
for period in [5, 10, 20, 60]:
    recent[f"ma_{period}"] = rc.rolling(period).mean()

# Bollinger Bands on multi-day
recent["bb_mid"] = rc.rolling(20).mean()
bb_std = rc.rolling(20).std()
recent["bb_upper"] = recent["bb_mid"] + 2 * bb_std
recent["bb_lower"] = recent["bb_mid"] - 2 * bb_std

# RSI on multi-day
delta_full = rc.diff()
gain_full = delta_full.clip(lower=0)
loss_full = (-delta_full).clip(lower=0)
avg_gain = gain_full.rolling(14).mean()
avg_loss = loss_full.rolling(14).mean()
rs_full = avg_gain / avg_loss.replace(0, np.nan)
recent["rsi_14"] = (100 - 100 / (1 + rs_full))

# MACD on multi-day
ema12_full = rc.ewm(span=12, adjust=False).mean()
ema26_full = rc.ewm(span=26, adjust=False).mean()
recent["macd"] = ema12_full - ema26_full
recent["macd_signal"] = recent["macd"].ewm(span=9, adjust=False).mean()
recent["macd_hist"] = recent["macd"] - recent["macd_signal"]

# Step B: copy today's portion from the multi-day result
today_idx = recent["day"].dt.date == today_date
indicator_cols = ["ma_5","ma_10","ma_20","ma_60",
                  "bb_mid","bb_upper","bb_lower",
                  "rsi_14","macd","macd_signal","macd_hist"]
for col_name in indicator_cols:
    if col_name in recent.columns:
        df_today[col_name] = recent.loc[today_idx, col_name].values

# Step C: derive dependent metrics on today's data
df_today["ma_5_dev"]  = (c - df_today["ma_5"])  / df_today["ma_5"]  * 100
df_today["ma_20_dev"] = (c - df_today["ma_20"]) / df_today["ma_20"] * 100
df_today["ma_60_dev"] = (c - df_today["ma_60"]) / df_today["ma_60"] * 100

df_today["bb_position"] = ((c - df_today["bb_lower"]) /
                            (df_today["bb_upper"] - df_today["bb_lower"]).replace(0, np.nan) * 100)
df_today["bb_width"] = (df_today["bb_upper"] - df_today["bb_lower"]) / df_today["bb_mid"] * 100

# ---- 2.7 Volume Analysis ----
# Volume relative to same time-of-day average (from recent days)
df_today["time_idx"] = range(len(df_today))  # bar index within day
df_today["vol_ma_5"] = v.rolling(5).mean()
df_today["vol_ratio"] = v / df_today["vol_ma_5"].replace(0, np.nan)
df_today["cum_volume"] = v.cumsum()

# Compare with recent days' average volume at same bar
recent["time_of_day"] = recent["day"].dt.strftime("%H:%M")
recent["day_date"] = recent["day"].dt.date
# Average volume by time of day
avg_vol_by_time = recent.groupby("time_of_day")["volume"].mean()
df_today["time_label"] = df_today["day"].dt.strftime("%H:%M")
df_today["vol_vs_avg"] = df_today.apply(
    lambda r: r["volume"] / avg_vol_by_time.get(r["time_label"], r["volume"])
    if avg_vol_by_time.get(r["time_label"], 0) > 0 else 1.0,
    axis=1
)

# ---- 2.8 Support/Resistance ----
# Today's high/low as intraday S/R
today_high = h.max()
today_low = l.min()
df_today["dist_from_high"] = (today_high - c) / c * 100
df_today["dist_from_low"] = (c - today_low) / c * 100

# ================================================================
# 3. Daily Fair Value Overlay (from valuation model)
# ================================================================
print("\n[3] 加载每日估值模型对比...")
try:
    import joblib
    md = PROJECT_ROOT / "outputs" / "models"
    fair_value = None

    # Try to load latest fair value from daily output
    daily_csv = PROJECT_ROOT / "outputs" / "daily" / "valuation_history.csv"
    if daily_csv.exists():
        val_hist = pd.read_csv(daily_csv)
        val_hist["date"] = pd.to_datetime(val_hist["date"])
        latest_val = val_hist[val_hist["date"].dt.date == val_hist["date"].dt.date.max()]
        if len(latest_val) > 0:
            fair_value = latest_val["fair_value"].iloc[-1]
            resid_std_pct = abs(latest_val["residual_pct"]).std() * 2  # approximate
            print(f"  公允估值: {fair_value:.2f} CNY (日期: {latest_val['date'].iloc[-1].date()})")
            df_today["fair_value"] = fair_value
            df_today["dev_from_fair"] = (c - fair_value) / fair_value * 100
except Exception as e:
    print(f"  估值数据不可用: {e}")
    fair_value = None

# ================================================================
# 4. Latest Bar Status
# ================================================================
latest = df_today.iloc[-1]
prev = df_today.iloc[-2] if len(df_today) > 1 else latest

print()
print("=" * 60)
print(f"  {'当前K线状态':^56s}")
print(f"  {latest['day'].strftime('%Y-%m-%d %H:%M'):^56s}")
print("=" * 60)

def indicator_row(label, value, signal="", unit=""):
    """Format a monitoring row with optional signal."""
    if isinstance(value, float):
        v = f"{value:>10.2f}"
    else:
        v = f"{str(value):>10s}"
    print(f"  {label:<24s} {v} {unit:<6s} {signal}")

def trend_signal(val, thresholds=(-0.5, 0.5)):
    if val < thresholds[0]: return "🔻"
    elif val > thresholds[1]: return "🔺"
    return "➡️"

def rsi_signal(val):
    if val < 30: return "超卖 ⚠"
    elif val > 70: return "超买 ⚠"
    elif val < 50: return "偏弱"
    return "偏强"

def macd_signal(hist, prev_hist):
    if hist > 0 and prev_hist <= 0: return "金叉 🟢"
    elif hist < 0 and prev_hist >= 0: return "死叉 🔴"
    elif hist > prev_hist: return "走强 ↑"
    return "走弱 ↓"

def vol_signal(ratio):
    if ratio > 2.0: return "放量 🔥"
    elif ratio > 1.5: return "温和放量"
    elif ratio < 0.5: return "缩量 💤"
    return "正常"

# --- Price ---
print(f"\n  {'─'*56}")
print(f"  📊 价格")
print(f"  {'─'*56}")
indicator_row("最新价", latest["close"], trend_signal(latest["ret_5min"]), "CNY")
indicator_row("最高价 (今日)", today_high, "", "CNY")
indicator_row("最低价 (今日)", today_low, "", "CNY")
indicator_row("开盘价", c.iloc[0], "", "CNY")
indicator_row("相对开盘涨跌", latest["ret_from_open"],
              "🔺" if latest["ret_from_open"]>0 else "🔻" if latest["ret_from_open"]<0 else "", "%")
indicator_row("VWAP (均价)", latest["vwap"],
              "高于均价" if latest["close"]>latest["vwap"] else "低于均价", "CNY")

# --- Volume ---
print(f"\n  {'─'*56}")
print(f"  📈 成交量")
print(f"  {'─'*56}")
indicator_row("本根成交量", latest["volume"]/10000, vol_signal(latest["vol_ratio"]), "万股")
indicator_row("相对5根均量", latest["vol_ratio"], "", "倍")
indicator_row("相对历史同时段", latest["vol_vs_avg"],
              "放量" if latest["vol_vs_avg"]>1.5 else "正常", "倍")
indicator_row("累计成交量", latest["cum_volume"]/1e8, "", "亿股")

# --- Moving Averages ---
print(f"\n  {'─'*56}")
print(f"  📐 均线系统 (分钟级)")
print(f"  {'─'*56}")
for p in [5, 10, 20, 60]:
    dev = latest.get(f"ma_{p}_dev", np.nan)
    if not np.isnan(dev):
        ma_val = latest.get(f"ma_{p}", np.nan)
        pos = "价格在MA上方" if dev > 0 else "价格在MA下方"
        indicator_row(f"MA{p} ({p*5}分钟)", ma_val, pos, "CNY")

# --- Bollinger ---
print(f"\n  {'─'*56}")
print(f"  📏 布林带 (20期)")
print(f"  {'─'*56}")
if not np.isnan(latest["bb_position"]):
    bb_pos = latest["bb_position"]
    if bb_pos > 80: bb_sig = "触及上轨 ⚠"
    elif bb_pos < 20: bb_sig = "触及下轨 ⚠"
    elif bb_pos > 60: bb_sig = "偏强"
    elif bb_pos < 40: bb_sig = "偏弱"
    else: bb_sig = "中轨附近"
    indicator_row("上轨", latest["bb_upper"], "", "CNY")
    indicator_row("中轨", latest["bb_mid"], "", "CNY")
    indicator_row("下轨", latest["bb_lower"], "", "CNY")
    indicator_row("布林带位置", bb_pos, bb_sig, "%")
    indicator_row("带宽", latest["bb_width"],
                  "宽幅震荡" if latest["bb_width"]>3 else "窄幅整理", "%")

# --- RSI ---
print(f"\n  {'─'*56}")
print(f"  📉 RSI (14期)")
print(f"  {'─'*56}")
if not np.isnan(latest["rsi_14"]):
    indicator_row("RSI-14", latest["rsi_14"], rsi_signal(latest["rsi_14"]), "")

# --- MACD ---
print(f"\n  {'─'*56}")
print(f"  📊 MACD")
print(f"  {'─'*56}")
if not np.isnan(latest["macd"]):
    indicator_row("MACD", latest["macd"], "", "")
    indicator_row("Signal", latest["macd_signal"], "", "")
    indicator_row("Histogram", latest["macd_hist"],
                  macd_signal(latest["macd_hist"], prev.get("macd_hist", 0)), "")

# --- Valuation Overlay ---
if fair_value is not None:
    print(f"\n  {'─'*56}")
    print(f"  💰 估值对比 (日线模型)")
    print(f"  {'─'*56}")
    dev = latest.get("dev_from_fair", np.nan)
    if dev > 10: val_sig = "显著高估 🔴"
    elif dev > 0: val_sig = "略高于公允值"
    elif dev > -10: val_sig = "略低于公允值"
    else: val_sig = "显著低估 🟢"
    indicator_row("公允估值", fair_value, "", "CNY")
    indicator_row("偏离公允估值", dev, val_sig, "%")

# ================================================================
# 5. Multi-timeframe summary
# ================================================================
print(f"\n  {'─'*56}")
print(f"  ⏱️ 多周期趋势汇总")
print(f"  {'─'*56}")

# Intraday trend
bars_20 = min(20, len(df_today))
ret_short = (c.iloc[-1] / c.iloc[-bars_20] - 1) * 100 if len(df_today) >= bars_20 else 0
bars_60 = min(60, len(df_today))
ret_long = (c.iloc[-1] / c.iloc[-bars_60] - 1) * 100 if len(df_today) >= bars_60 else 0

# Check 5-min, 15-min, 30-min, 60-min trends
for mins, bars in [("5分钟", 1), ("15分钟", 3), ("30分钟", 6), ("60分钟", 12), ("全日", len(df_today)-1)]:
    idx = max(0, len(df_today) - 1 - bars)
    if idx < len(df_today):
        ret = (c.iloc[-1] / c.iloc[idx] - 1) * 100 if idx != len(df_today)-1 else 0
        arrow = "🔺" if ret > 0.1 else "🔻" if ret < -0.1 else "➡️"
        indicator_row(mins, ret, arrow, "%")

# ================================================================
# 6. Export to CSV
# ================================================================
print(f"\n[4] 导出数据...")
out_dir = PROJECT_ROOT / "outputs" / "intraday"
out_dir.mkdir(parents=True, exist_ok=True)

# Select key columns for export
export_cols = [
    "day", "open", "high", "low", "close", "volume", "amount",
    "vwap", "ret_from_open", "ret_5min",
    "ma_5", "ma_20", "ma_60",
    "ma_5_dev", "ma_20_dev", "ma_60_dev",
    "bb_upper", "bb_mid", "bb_lower", "bb_position", "bb_width",
    "rsi_14", "macd", "macd_signal", "macd_hist",
    "vol_ratio", "vol_vs_avg",
]
if fair_value is not None:
    export_cols += ["fair_value", "dev_from_fair"]

available_cols = [c for c in export_cols if c in df_today.columns]
df_export = df_today[available_cols].copy()

csv_path = out_dir / f"intraday_{today_date}.csv"
df_export.to_csv(str(csv_path), index=False, encoding="utf-8-sig")
print(f"  已保存: {csv_path} ({len(df_export)} 行 x {len(available_cols)} 列)")
print(f"  可用 Excel 打开查看全部每分钟指标")

# Also save recent full data for back-reference
recent_csv = out_dir / "intraday_recent_30days.csv"
recent[[c for c in ["day", "open", "high", "low", "close", "volume"] if c in recent.columns]].to_csv(
    str(recent_csv), index=False, encoding="utf-8-sig")
print(f"  近30日数据: {recent_csv}")

print()
print("=" * 60)
print("  盘中监控完成。")
print("=" * 60)
