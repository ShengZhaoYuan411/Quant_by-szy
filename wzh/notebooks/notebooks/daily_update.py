"""
============================================================================
紫金矿业估值模型 — 每日增量更新脚本
============================================================================
使用方式: 每天收盘后运行一次
  cd c:/量化交易
  source venv/Scripts/activate
  python notebooks/daily_update.py

输出:
  - 终端打印今日估值信号
  - outputs/daily/valuation_history.csv   (所有历史估值, Excel可打开)
  - outputs/daily/today_signal.txt        (纯文本今日信号)
  - outputs/daily/today_signal.json       (JSON格式今日信号)
============================================================================
设计原则:
  - 只从 akshare API 拉取最新几天的新数据 (轻量)
  - 历史数据从本地 CSV 加载 (无需API)
  - 模型从 pkl 文件加载 (无需重训)
  - 所有输出均为人类可读的 CSV/JSON/TXT 格式
============================================================================
"""
import sys, os, warnings
warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'

from pathlib import Path
PROJECT_ROOT = Path(os.getcwd())
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy.stats import mstats
from sklearn.preprocessing import StandardScaler
import joblib
import json

# ================================================================
# CONFIG: 可修改参数
# ================================================================
STOCK_SYMBOL = "sh601899"
STOCK_NAME   = "紫金矿业"
MODEL_DIR    = PROJECT_ROOT / "outputs" / "models"
DATA_DIR     = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR   = PROJECT_ROOT / "outputs" / "daily"
MODEL_ALPHA  = 11.8196  # Ridge alpha from Optuna

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ================================================================
# STEP 1: Load data via fetcher (uses parquet cache internally)
# ================================================================
print("=" * 55)
print(f"  紫金矿业估值模型 — 每日更新")
print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
print("=" * 55)

# 导入 fetcher 模块 (内部管理 parquet 缓存, 自动增量更新)
sys.path.insert(0, str(PROJECT_ROOT))
from src.data.fetcher import (
    fetch_zijin_daily, fetch_gold_futures,
    fetch_sh_index, fetch_nonferrous_index,
)

today = datetime.now()
today_str = today.strftime("%Y%m%d")

print("\n[1] 加载/更新数据 (parquet缓存, 仅拉新日期)...")
# use_cache=False 强制检查最新日期; use_cache=True 当天第二次运行秒级加载
df_stock  = fetch_zijin_daily(start_date="20150101", end_date=today_str, adjust="qfq")
df_gold   = fetch_gold_futures(start_date="20150101", end_date=today_str)
df_index  = fetch_sh_index(start_date="20150101", end_date=today_str)
df_sector = fetch_nonferrous_index(start_date="20150101", end_date=today_str)

for name, df in [("Stock", df_stock), ("Gold", df_gold),
                  ("Index", df_index), ("Sector", df_sector)]:
    print(f"  {name:8s}: {len(df):5d} rows, latest={df['date'].max().date()}")

last_local_date = df_stock["date"].max()
print(f"\n  数据最新日期: {last_local_date.date()}")

# ================================================================
# STEP 2: Fetch commodity/bond/fundamental data (lightweight calls)
# ================================================================
print(f"\n[2] 获取商品/债券/基本面数据...")
import akshare as ak

# Copper & Silver are fresh each time (no cache needed, fast)
df_cu = ak.futures_zh_daily_sina(symbol="CU0")
df_cu["date"] = pd.to_datetime(df_cu["date"])
df_cu = df_cu.rename(columns={"open":"cu_o","high":"cu_h","low":"cu_l","close":"cu_c","volume":"cu_v"})
df_cu = df_cu[["date","cu_o","cu_h","cu_l","cu_c","cu_v"]].sort_values("date")

df_ag = ak.futures_zh_daily_sina(symbol="AG0")
df_ag["date"] = pd.to_datetime(df_ag["date"])
df_ag = df_ag.rename(columns={"open":"ag_o","high":"ag_h","low":"ag_l","close":"ag_c","volume":"ag_v"})
df_ag = df_ag[["date","ag_o","ag_h","ag_l","ag_c","ag_v"]].sort_values("date")

df_bond = ak.bond_zh_us_rate()
df_bond["date"] = pd.to_datetime(df_bond["日期"])
df_bond = df_bond.rename(columns={
    "中国国债收益率10年":"cn_10y","美国国债收益率10年":"us_10y",
    "美国国债收益率2年":"us_2y","美国国债收益率10年-2年":"us_10y2y"
})[["date","cn_10y","us_10y","us_2y","us_10y2y"]].sort_values("date")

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
df_fin.index.name = "date"; df_fin = df_fin.reset_index()

print(f"  Copper: {len(df_cu)} | Silver: {len(df_ag)} | Bond: {len(df_bond)} | Fin: {len(df_fin)} quarterly")

# ================================================================
# STEP 3: Merge + Feature Engineering
# ================================================================
print(f"\n[4] 特征工程...")

# Merge
dfs = [df_stock, df_gold, df_cu, df_ag, df_index, df_sector, df_bond]
df = dfs[0]
for right in dfs[1:]:
    df = df.merge(right, on="date", how="left")
df = df.ffill()
df = df.merge(df_fin, on="date", how="left")
for fc in df_fin.columns.drop("date"):
    df[fc] = df[fc].ffill()
df = df.ffill().dropna().reset_index(drop=True)

# Features
c = df["close"]
for metal, col in [("cu","cu_c"),("gold","gold_close"),("ag","ag_c")]:
    df[f"{metal}_price"] = df[col]
    df[f"{metal}_ret_5d"] = df[col].pct_change(5)
    df[f"{metal}_ret_20d"] = df[col].pct_change(20)
    ma20 = df[col].rolling(20).mean()
    df[f"{metal}_ma20_dev"] = (df[col]-ma20)/ma20

df["au_ag_ratio"] = df["gold_close"]/df["ag_c"]
df["au_ag_ratio_ma20"] = df["au_ag_ratio"].rolling(20).mean()
df["au_ag_ratio_dev"] = (df["au_ag_ratio"]-df["au_ag_ratio_ma20"])/df["au_ag_ratio_ma20"]
df["cu_au_ratio"] = df["cu_c"]/df["gold_close"]
df["cu_au_ratio_ma20"] = df["cu_au_ratio"].rolling(20).mean()
df["cu_au_ratio_dev"] = (df["cu_au_ratio"]-df["cu_au_ratio_ma20"])/df["cu_au_ratio_ma20"]

for bc in ["us_10y","us_2y","us_10y2y","cn_10y"]:
    if bc in df.columns:
        df[f"{bc}_level"] = df[bc]
        df[f"{bc}_d5"] = df[bc].diff(5)
        df[f"{bc}_d20"] = df[bc].diff(20)

df["volume_ma20"] = df["volume"].rolling(20).mean()
df["vol_ratio"] = df["volume"]/df["volume_ma20"]
delta = c.diff()
df["rsi_14"] = 100-100/(1+delta.clip(lower=0).rolling(14).mean()/(-delta).clip(lower=0).rolling(14).mean().replace(0,np.nan))
df["hist_vol_20d"] = c.pct_change().rolling(20).std()
for w in [5,10,20]: df[f"mom_{w}d"] = c.pct_change(w)
df["sector_mom_5d"] = df["nf_close"].pct_change(5)
df["sector_mom_20d"] = df["nf_close"].pct_change(20)
df["index_ret_5d"] = df["idx_close"].pct_change(5)
for fc in ["roe","gross_margin","net_margin","debt_ratio"]:
    if fc in df.columns: df[f"{fc}_yoy"] = df[fc].diff(4)

df = df.dropna().reset_index(drop=True)
print(f"  Feature matrix: {df.shape}")

# ================================================================
# STEP 5: Load model & predict
# ================================================================
print(f"\n[4] 加载模型并预测...")

# Load saved feature list and model
saved_features = joblib.load(MODEL_DIR / "valuation_features_v2.pkl")
scaler = joblib.load(MODEL_DIR / "valuation_scaler_v2.pkl")
resid_std = joblib.load(MODEL_DIR / "valuation_resid_std_v2.pkl")

# Try loading saved model, or retrain if missing
try:
    from sklearn.linear_model import Ridge
    model = joblib.load(MODEL_DIR / "valuation_model_v2.pkl")
    print(f"  Model loaded from disk.")
except:
    print(f"  Model not found, retraining Ridge...")
    EXCLUDE_RAW = [
        "date","open","high","low","close","volume","amount",
        "outstanding_share","turnover","pct_change","amplitude",
        "gold_open","gold_high","gold_low","gold_close","gold_volume",
        "cu_o","cu_h","cu_l","cu_c","cu_v",
        "ag_o","ag_h","ag_l","ag_c","ag_v",
        "idx_open","idx_high","idx_low","idx_close","idx_volume",
        "nf_open","nf_high","nf_low","nf_close","nf_volume",
        "us_10y","us_2y","us_10y2y","cn_10y",
    ]
    feature_cols = [c for c in df.columns if c not in EXCLUDE_RAW]
    X_all = df[feature_cols].copy()
    y_all = df["close"]
    for col in feature_cols: X_all[col] = mstats.winsorize(X_all[col], limits=(0.01,0.01))
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_all)
    model = Ridge(alpha=MODEL_ALPHA)
    model.fit(X_s, y_all)
    resid_std = (y_all - model.predict(X_s)).std()
    joblib.dump(model, MODEL_DIR / "valuation_model_v2.pkl")
    joblib.dump(scaler, MODEL_DIR / "valuation_scaler_v2.pkl")
    saved_features = feature_cols

# Use saved feature set
X_all = df[saved_features].copy()
for col in saved_features:
    X_all[col] = mstats.winsorize(X_all[col], limits=(0.01, 0.01))
X_s = scaler.transform(X_all)

df["fair_value"] = model.predict(X_s)
df["residual"] = df["close"] - df["fair_value"]
df["residual_pct"] = df["residual"] / df["fair_value"] * 100

resid_pct_std = resid_std / df["close"].mean() * 100

# ================================================================
# STEP 6: Today's signal
# ================================================================
today_row = df.iloc[-1]
rp = today_row["residual_pct"]

if rp > resid_pct_std:
    zone, flag = "OVERVALUED", "超涨"
elif rp < -resid_pct_std:
    zone, flag = "UNDERVALUED", "超跌"
else:
    zone, flag = "FAIR VALUE", "合理"

print()
print("=" * 55)
print(f"  {STOCK_NAME} ({STOCK_SYMBOL}) — {today_row['date'].strftime('%Y-%m-%d')}")
print("=" * 55)
print(f"  实际收盘价:     {today_row['close']:>10.2f} CNY")
print(f"  模型公允估值:   {today_row['fair_value']:>10.2f} CNY")
print(f"  估值偏离:       {rp:>+10.2f} %")
print(f"  合理波动带:     +/-{resid_pct_std:.2f}%")
print(f"  状态:           [{flag}] {zone}")
print()
print(f"  关键驱动因子:")
for label, col in [
    ("沪铜", "cu_c"), ("沪金", "gold_close"), ("沪银", "ag_c"),
    ("铜金比", "cu_au_ratio"), ("金银比", "au_ag_ratio"),
]:
    val = df[col].iloc[-1]
    print(f"    {label:<8s}: {val:>12.2f}")
print(f"    {'美债10Y':<8s}: {df['us_10y'].iloc[-1]:>12.2f}%")
print(f"    {'ROE':<8s}: {df['roe'].iloc[-1]:>12.2f}%")

# ================================================================
# STEP 7: Save outputs
# ================================================================
# 7a. Full valuation history (CSV, Excel 可打开)
history_cols = ["date", "close", "fair_value", "residual", "residual_pct",
                "cu_c", "gold_close", "ag_c", "au_ag_ratio", "cu_au_ratio",
                "us_10y", "cn_10y", "roe", "gross_margin", "debt_ratio"]
history = df[history_cols].copy()
history.to_csv(str(OUTPUT_DIR / "valuation_history.csv"), index=False, encoding="utf-8-sig")
print(f"\n[5] 输出已保存:")

# 7b. Today's signal (TXT)
signal_txt = f"""紫金矿业 (601899.SH) 估值信号
日期: {today_row['date'].strftime('%Y-%m-%d')}
================================
实际股价:  {today_row['close']:.2f} CNY
公允估值:  {today_row['fair_value']:.2f} CNY
估值偏离:  {rp:+.2f}%
合理波动:  +/-{resid_pct_std:.2f}%
状态:      {flag} ({zone})
"""
with open(str(OUTPUT_DIR / "today_signal.txt"), "w", encoding="utf-8") as f:
    f.write(signal_txt)

# 7c. Today's signal (JSON)
signal_json = {
    "date": today_row["date"].strftime("%Y-%m-%d"),
    "stock": STOCK_NAME,
    "symbol": STOCK_SYMBOL,
    "close_price": float(today_row["close"]),
    "fair_value": float(today_row["fair_value"]),
    "residual_pct": float(rp),
    "sigma_band_pct": float(resid_pct_std),
    "zone": zone,
    "flag": flag,
    "drivers": {
        "copper": float(df["cu_c"].iloc[-1]),
        "gold": float(df["gold_close"].iloc[-1]),
        "silver": float(df["ag_c"].iloc[-1]),
        "au_ag_ratio": float(df["au_ag_ratio"].iloc[-1]),
        "cu_au_ratio": float(df["cu_au_ratio"].iloc[-1]),
        "us_10y": float(df["us_10y"].iloc[-1]),
        "roe": float(df["roe"].iloc[-1]),
    }
}
with open(str(OUTPUT_DIR / "today_signal.json"), "w", encoding="utf-8") as f:
    json.dump(signal_json, f, ensure_ascii=False, indent=2)

vcsv = str(OUTPUT_DIR / "valuation_history.csv")
vtxt = str(OUTPUT_DIR / "today_signal.txt")
vjson = str(OUTPUT_DIR / "today_signal.json")
print(f"  {vcsv}  — 全部历史估值 (Excel可打开)")
print(f"  {vtxt}  — 今日信号 (纯文本)")
print(f"  {vjson}  — 今日信号 (JSON)")

# Summary
print()
print("=" * 55)
print(f"  每日更新完成。下次直接运行:")
print(f"    python notebooks/daily_update.py")
print("=" * 55)
