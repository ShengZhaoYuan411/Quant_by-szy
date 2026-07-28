"""
================================================================
紫金矿业 — 实时动态估值监控 (铜/金/银分钟级联动)
================================================================
核心改进: fair_value 不再是一个静态的 28.42, 而是根据
铜/金/银期货的实时分钟价格, 通过 Ridge 模型动态计算。
每分钟的 fair_value 都会随商品价格波动而变化。

用法: python notebooks/intraday_live_value.py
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
from scipy.stats import mstats
import joblib
import akshare as ak

print("=" * 60)
print("  紫金矿业 — 实时动态估值监控")
print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 60)

# ================================================================
# 1. Fetch minute data for stock + 3 futures
# ================================================================
print("\n[1] 获取分钟级数据 (股票+铜+金+银)...")

# Stock 5-min
df_stock = ak.stock_zh_a_minute(symbol="sh601899", period="5")
df_stock["datetime"] = pd.to_datetime(df_stock["day"])
for c in ["open","high","low","close","volume","amount"]:
    df_stock[c] = pd.to_numeric(df_stock[c], errors="coerce")

# Gold futures 5-min
df_au = ak.futures_zh_minute_sina(symbol="AU0", period="5")
df_au["datetime"] = pd.to_datetime(df_au["datetime"])
df_au = df_au.rename(columns={c: f"au_{c}" for c in ["open","high","low","close","volume"]})

# Copper futures 5-min
df_cu = ak.futures_zh_minute_sina(symbol="CU0", period="5")
df_cu["datetime"] = pd.to_datetime(df_cu["datetime"])
df_cu = df_cu.rename(columns={c: f"cu_{c}" for c in ["open","high","low","close","volume"]})

# Silver futures 5-min
df_ag = ak.futures_zh_minute_sina(symbol="AG0", period="5")
df_ag["datetime"] = pd.to_datetime(df_ag["datetime"])
df_ag = df_ag.rename(columns={c: f"ag_{c}" for c in ["open","high","low","close","volume"]})

print(f"  Stock: {df_stock.shape[0]} bars ({df_stock['datetime'].min()} ~ {df_stock['datetime'].max()})")
print(f"  AU0:   {df_au.shape[0]} bars  |  CU0: {df_cu.shape[0]} bars  |  AG0: {df_ag.shape[0]} bars")

# ================================================================
# 2. Get "static" data: bonds + fundamentals (daily only)
# ================================================================
print("\n[2] 获取债券+基本面 (日频, 不变)...")

# Bonds (latest daily)
df_bond = ak.bond_zh_us_rate()
df_bond["date"] = pd.to_datetime(df_bond["日期"])
df_bond = df_bond.rename(columns={
    "中国国债收益率10年":"cn_10y","美国国债收益率10年":"us_10y",
    "美国国债收益率2年":"us_2y","美国国债收益率10年-2年":"us_10y2y"
})[["date","cn_10y","us_10y","us_2y","us_10y2y"]].sort_values("date")
bond_latest = df_bond.iloc[-1]

# Fundamentals (latest quarter)
df_fr = ak.stock_financial_abstract(symbol="601899")
fin_data = {}
KEYS = {11:"roe",12:"roa",13:"gross_margin",14:"net_margin",
        16:"debt_ratio",54:"revenue_growth",55:"profit_growth",
        63:"current_ratio",64:"quick_ratio"}
for idx, name in KEYS.items():
    row = df_fr.iloc[idx]
    for dc in df_fr.columns[2:]:
        try:
            d = pd.to_datetime(dc); v = pd.to_numeric(row[dc], errors="coerce")
            if d not in fin_data: fin_data[d] = {}
            fin_data[d][name] = v
        except: pass
df_fin = pd.DataFrame.from_dict(fin_data, orient="index").sort_index()
fin_latest = df_fin.iloc[-1]

# Also need index/sector daily data
from src.data.fetcher import fetch_sh_index, fetch_nonferrous_index
df_idx = fetch_sh_index(start_date="20260701")
df_sec = fetch_nonferrous_index(start_date="20260701")

print(f"  Bonds: {bond_latest['date'].date()} | 10Y={bond_latest['us_10y']:.2f}%")
print(f"  Fundamental: {fin_latest.name.date()} | ROE={fin_latest['roe']:.2f}%")

# ================================================================
# 3. Merge stock + futures by 5-min timestamp
# ================================================================
print("\n[3] 对齐时间戳, 构建分钟级特征矩阵...")

df = df_stock.merge(df_au[["datetime","au_close","au_open","au_high","au_low","au_volume"]],
                     on="datetime", how="left")
df = df.merge(df_cu[["datetime","cu_close","cu_open","cu_high","cu_low","cu_volume"]],
               on="datetime", how="left")
df = df.merge(df_ag[["datetime","ag_close","ag_open","ag_high","ag_low","ag_volume"]],
               on="datetime", how="left")

# Forward fill (in case futures have slight timestamp mismatch)
df = df.ffill().dropna().reset_index(drop=True)

# Add static bond/fundamental values
for bc in ["cn_10y","us_10y","us_2y","us_10y2y"]:
    df[bc] = bond_latest[bc]
for fc in KEYS.values():
    df[fc] = fin_latest[fc]

# Add index/sector (latest daily close)
df["idx_close"] = df_idx["idx_close"].iloc[-1]
df["nf_close"] = df_sec["nf_close"].iloc[-1]
# Approximate daily change for sector/index features
df["idx_open"] = df_idx["idx_open"].iloc[-1]
df["nf_open"] = df_sec["nf_open"].iloc[-1]

print(f"  Merged: {df.shape[0]} rows x {df.shape[1]} cols")
print(f"  Time range: {df['datetime'].min()} ~ {df['datetime'].max()}")

# ================================================================
# 4. Compute ALL 53 Ridge model features from minute data
# ================================================================
print("\n[4] 计算53维Ridge模型特征 (使用分钟级商品价格)...")

c = df["close"]
dt = df["datetime"]

# --- 4a. 商品价格特征 (分钟级!) ---
for metal, col in [("cu","cu_close"),("gold","au_close"),("ag","ag_close")]:
    df[f"{metal}_price"] = df[col]
    df[f"{metal}_ret_5d"] = df[col].pct_change(5)
    df[f"{metal}_ret_20d"] = df[col].pct_change(20)
    ma20 = df[col].rolling(20).mean()
    df[f"{metal}_ma20_dev"] = (df[col] - ma20) / ma20

df["au_ag_ratio"] = df["au_close"] / df["ag_close"]
df["au_ag_ratio_ma20"] = df["au_ag_ratio"].rolling(20).mean()
df["au_ag_ratio_dev"] = (df["au_ag_ratio"] - df["au_ag_ratio_ma20"]) / df["au_ag_ratio_ma20"]

df["cu_au_ratio"] = df["cu_close"] / df["au_close"]
df["cu_au_ratio_ma20"] = df["cu_au_ratio"].rolling(20).mean()
df["cu_au_ratio_dev"] = (df["cu_au_ratio"] - df["cu_au_ratio_ma20"]) / df["cu_au_ratio_ma20"]

# --- 4b. 债券特征 ---
for bc in ["us_10y","us_2y","us_10y2y","cn_10y"]:
    df[f"{bc}_level"] = df[bc]
    df[f"{bc}_d5"] = df[bc].diff(5)
    df[f"{bc}_d20"] = df[bc].diff(20)

# --- 4c. 技术特征 ---
df["volume_ma20"] = df["volume"].rolling(20).mean()
df["vol_ratio"] = df["volume"] / df["volume_ma20"]

delta = c.diff()
df["rsi_14"] = 100 - 100/(1 + delta.clip(lower=0).rolling(14).mean() /
                          (-delta).clip(lower=0).rolling(14).mean().replace(0, np.nan))
df["hist_vol_20d"] = c.pct_change().rolling(20).std()

for w in [5, 10, 20]:
    df[f"mom_{w}d"] = c.pct_change(w)

df["sector_mom_5d"] = df["nf_close"].pct_change(5)
df["sector_mom_20d"] = df["nf_close"].pct_change(20)
df["index_ret_5d"] = df["idx_close"].pct_change(5)

# --- 4d. 基本面YoY变化 ---
for fc in ["roe","gross_margin","net_margin","debt_ratio"]:
    df[f"{fc}_yoy"] = df[fc].diff(4)

# ================================================================
# 5. Load model and predict dynamic fair value
# ================================================================
print("\n[5] 加载Ridge模型, 计算动态估值...")

md = PROJECT_ROOT / "outputs" / "models"
saved_features = joblib.load(md / "valuation_features_v2.pkl")
scaler = joblib.load(md / "valuation_scaler_v2.pkl")
resid_std = joblib.load(md / "valuation_resid_std_v2.pkl")

# Use saved features (53 columns)
X_live = df[saved_features].copy()

# Winsorize + Scale
for col in saved_features:
    X_live[col] = mstats.winsorize(X_live[col], limits=(0.01, 0.01))
X_scaled = scaler.transform(X_live)

# Load Ridge model
try:
    model = joblib.load(md / "valuation_model_v2.pkl")
except:
    print("  Model not found, training quick Ridge...")
    from sklearn.linear_model import Ridge
    # Drop NaN rows for training
    valid_mask = ~X_live.isnull().any(axis=1)
    X_valid = X_live[valid_mask]
    model = Ridge(alpha=11.8196)
    model.fit(scaler.transform(X_valid), c[valid_mask])

# Handle NaN: keep only rows where ALL 53 features are valid
valid_mask = ~X_live.isnull().any(axis=1)
n_dropped = (~valid_mask).sum()
if n_dropped > 0:
    print(f"  Dropping {n_dropped} rows with NaN (rolling windows not yet filled)")

X_scaled_valid = scaler.transform(X_live[valid_mask])
df_valid = df[valid_mask].copy()
df_valid = df_valid.reset_index(drop=True)
X_scaled_valid = pd.DataFrame(X_scaled_valid, columns=saved_features)

# Predict dynamic fair value
df_valid["fair_value_dynamic"] = model.predict(X_scaled_valid)
df_valid["residual_dynamic"] = df_valid["close"] - df_valid["fair_value_dynamic"]
df_valid["residual_pct_dynamic"] = df_valid["residual_dynamic"] / df_valid["fair_value_dynamic"] * 100

# Use df_valid as our dataframe going forward
df = df_valid

# Also compute static fair value for comparison
# (using today's average commodity price as fixed input)
static_fv = df["fair_value_dynamic"].iloc[0] if len(df) > 0 else 28.42
df["fair_value_static"] = static_fv

resid_pct_std = resid_std / c.mean() * 100

print(f"  动态估值范围: {df['fair_value_dynamic'].min():.2f} ~ {df['fair_value_dynamic'].max():.2f}")
print(f"  静态估值(开盘): {static_fv:.2f}")
print(f"  波动带: +/-{resid_pct_std:.2f}%")

# ================================================================
# 6. Filter to today only + output
# ================================================================
today_mask = df["datetime"].dt.date == datetime.now().date()
if today_mask.sum() == 0:
    today_mask = df["datetime"].dt.date == df["datetime"].dt.date.max()

df_today = df[today_mask].copy().reset_index(drop=True)
print(f"\n  今日K线: {len(df_today)} 根")

# ================================================================
# 7. Display latest status
# ================================================================
latest = df_today.iloc[-1]
rp_dyn = latest["residual_pct_dynamic"]

if rp_dyn > resid_pct_std: zone, flag = "OVERVALUED (超涨)", "🔴"
elif rp_dyn < -resid_pct_std: zone, flag = "UNDERVALUED (超跌)", "🟢"
else: zone, flag = "FAIR VALUE (合理)", "⚪"

print()
print("=" * 60)
print(f"  {latest['datetime'].strftime('%Y-%m-%d %H:%M')}  实时动态估值")
print("=" * 60)
print(f"  紫金矿业股价:    {latest['close']:>8.2f} CNY")
print(f"  动态公允估值:    {latest['fair_value_dynamic']:>8.2f} CNY  ← 基于实时商品价格")
print(f"  静态公允估值:    {latest['fair_value_static']:>8.2f} CNY  ← 开盘时不变")
print(f"  动态偏离:        {rp_dyn:>+8.2f} %")
print(f"  状态:            [{flag}] {zone}")
print()
print(f"  --- 实时商品价格 ---")
print(f"  沪金 (AU0):      {latest['au_close']:>10.2f} 元/克")
print(f"  沪铜 (CU0):      {latest['cu_close']:>10.0f} 元/吨")
print(f"  沪银 (AG0):      {latest['ag_close']:>10.0f} 元/千克")
print(f"  铜金比:          {latest['cu_au_ratio']:>10.2f}")
print(f"  金银比:          {latest['au_ag_ratio']:>10.4f}")

print(f"\n  --- 动态估值 vs 静态估值 ---")
print(f"  静态估值全天固定为开盘时的 {static_fv:.2f}")
print(f"  动态估值随商品价格波动: {df_today['fair_value_dynamic'].min():.2f} ~ {df_today['fair_value_dynamic'].max():.2f}")
print(f"  估值变化幅度: {(df_today['fair_value_dynamic'].max() - df_today['fair_value_dynamic'].min()):.2f} CNY")

# ================================================================
# 8. Show dynamic vs static comparison (last 10 bars)
# ================================================================
print(f"\n  {'时间':<8s} {'股价':>7s} {'动态估值':>8s} {'静态估值':>8s} {'动态偏离%':>9s}")
print(f"  {'-'*48}")
for idx in range(max(0, len(df_today)-15), len(df_today)):
    row = df_today.iloc[idx]
    t = row["datetime"].strftime("%H:%M")
    marker = " ←" if idx == len(df_today)-1 else ""
    print(f"  {t:<8s} {row['close']:>6.2f} {row['fair_value_dynamic']:>7.2f}  {row['fair_value_static']:>7.2f}  {row['residual_pct_dynamic']:>+8.2f}%{marker}")

# ================================================================
# 9. Export
# ================================================================
out_dir = PROJECT_ROOT / "outputs" / "intraday"
out_dir.mkdir(parents=True, exist_ok=True)

export_cols = [
    "datetime", "open", "high", "low", "close", "volume", "amount",
    "au_close", "cu_close", "ag_close",
    "cu_au_ratio", "au_ag_ratio",
    "fair_value_dynamic", "fair_value_static",
    "residual_dynamic", "residual_pct_dynamic",
    "rsi_14", "vol_ratio",
]
available = [c for c in export_cols if c in df_today.columns]
df_export = df_today[available].copy()
# Drop rows where fair_value_dynamic is unreliable (first 20 bars)
df_export = df_export.iloc[20:]

csv_path = out_dir / f"live_value_{datetime.now().strftime('%Y%m%d')}.csv"
df_export.to_csv(str(csv_path), index=False, encoding="utf-8-sig")
print(f"\n  已导出: {csv_path}")
print(f"  列: {list(df_export.columns)}")

print()
print("=" * 60)
print("  动态估值监控完成。")
print(f"  关键改进: fair_value 从静态 {static_fv:.2f} → 动态跟随商品价格")
print("=" * 60)
