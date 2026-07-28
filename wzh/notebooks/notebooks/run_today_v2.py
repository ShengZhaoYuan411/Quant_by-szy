"""Train Ridge + output today's valuation signal."""
import sys, os, warnings
warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'

from pathlib import Path
PROJECT_ROOT = Path(os.getcwd())
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd, numpy as np
from datetime import datetime
from scipy.stats import mstats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_squared_error
import joblib, akshare as ak
from src.data.fetcher import (
    fetch_zijin_daily, fetch_gold_futures,
    fetch_sh_index, fetch_nonferrous_index,
)

# ================================================================
# 1. Fetch
# ================================================================
START = "20150101"
TODAY = datetime.now().strftime("%Y%m%d")
print(f"Fetching data: {START} ~ {TODAY}")

df_stock = fetch_zijin_daily(start_date=START, adjust="qfq", use_cache=False)
df_gold  = fetch_gold_futures(start_date=START, use_cache=False)
df_idx   = fetch_sh_index(start_date=START)
df_sec   = fetch_nonferrous_index(start_date=START)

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
bm = {"中国国债收益率10年":"cn_10y","美国国债收益率10年":"us_10y",
      "美国国债收益率2年":"us_2y","美国国债收益率10年-2年":"us_10y2y"}
df_bond = df_bond.rename(columns=bm)[["date","cn_10y","us_10y","us_2y","us_10y2y"]].sort_values("date")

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

# Merge
dfs = [df_stock, df_gold, df_cu, df_ag, df_idx, df_sec, df_bond]
df = dfs[0]
for right in dfs[1:]: df = df.merge(right, on="date", how="left")
df = df.ffill()
df = df.merge(df_fin, on="date", how="left")
for fc in df_fin.columns.drop("date"): df[fc] = df[fc].ffill()
df = df.ffill().dropna().reset_index(drop=True)
print(f"  Data: {df.shape} | {df['date'].min().date()} ~ {df['date'].max().date()}")

# ================================================================
# 2. Features
# ================================================================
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
        df[f"{bc}_d5"] = df[bc].diff(5); df[f"{bc}_d20"] = df[bc].diff(20)

df["volume_ma20"] = df["volume"].rolling(20).mean()
df["vol_ratio"] = df["volume"]/df["volume_ma20"]
delta = c.diff()
df["rsi_14"] = 100-100/(1+delta.clip(lower=0).rolling(14).mean()/(-delta).clip(lower=0).rolling(14).mean().replace(0,np.nan))
df["hist_vol_20d"] = c.pct_change().rolling(20).std()
for w in [5,10,20]: df[f"mom_{w}d"] = c.pct_change(w)
df["sector_mom_5d"] = df["nf_close"].pct_change(5)
df["sector_mom_20d"] = df["nf_close"].pct_change(20)
df["index_ret_5d"] = df["idx_close"].pct_change(5)
fund_cols = df_fin.columns.drop("date").tolist()
for fc in ["roe","gross_margin","net_margin","debt_ratio"]:
    if fc in df.columns: df[f"{fc}_yoy"] = df[fc].diff(4)

df["target_price"] = c
df = df.dropna().reset_index(drop=True)

EXCLUDE_RAW = [
    "date","target_price","open","high","low","close","volume","amount",
    "outstanding_share","turnover","pct_change","amplitude",
    "gold_open","gold_high","gold_low","gold_close","gold_volume",
    "cu_o","cu_h","cu_l","cu_c","cu_v",
    "ag_o","ag_h","ag_l","ag_c","ag_v",
    "idx_open","idx_high","idx_low","idx_close","idx_volume",
    "nf_open","nf_high","nf_low","nf_close","nf_volume",
    "us_10y","us_2y","us_10y2y","cn_10y",
]
feature_cols = [c for c in df.columns if c not in EXCLUDE_RAW]

# ================================================================
# 3. Train Ridge
# ================================================================
date_s = df["date"]
split_d = pd.Timestamp("2024-01-01")
tr = date_s < split_d; te = date_s >= split_d

X_all = df[feature_cols].copy(); y_all = df["target_price"]
for col in feature_cols: X_all[col] = mstats.winsorize(X_all[col], limits=(0.01,0.01))
X_tr, X_te = X_all[tr], X_all[te]; y_tr, y_te = y_all[tr], y_all[te]

scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr); X_te_s = scaler.transform(X_te)

model = Ridge(alpha=11.8196)
model.fit(X_tr_s, y_tr)
yp_tr = model.predict(X_tr_s); yp_te = model.predict(X_te_s)
r2_tr = r2_score(y_tr, yp_tr); r2_te = r2_score(y_te, yp_te)
rmse = np.sqrt(mean_squared_error(y_te, yp_te))
print(f"  Ridge: Train R2={r2_tr:.4f}, Test R2={r2_te:.4f}, RMSE={rmse:.2f} CNY")

# Full prediction
X_all_s = scaler.transform(X_all)
df["fair_value"] = model.predict(X_all_s)
df["residual"] = df["target_price"] - df["fair_value"]
df["residual_pct"] = df["residual"] / df["fair_value"] * 100

resid_std = (y_tr - yp_tr).std()
resid_pct_std = resid_std / y_tr.mean() * 100

# ================================================================
# 4. TODAY OUTPUT
# ================================================================
today = df.iloc[-1]
rp = today["residual_pct"]
if rp > resid_pct_std: zone, emoji = "OVERVALUED (超涨)", "!!"
elif rp < -resid_pct_std: zone, emoji = "UNDERVALUED (超跌)", "!!"
else: zone, emoji = "FAIR VALUE (合理)", "OK"

print()
print("=" * 58)
print(f"  紫金矿业 (601899.SH) — {today['date'].strftime('%Y-%m-%d')} 估值信号")
print("=" * 58)
print(f"  实际收盘价:     {today['target_price']:>10.2f} CNY")
print(f"  模型公允估值:   {today['fair_value']:>10.2f} CNY")
print(f"  估值偏离:       {rp:>+10.2f} %")
print(f"  1-sigma 波动带: +/-{resid_pct_std:.2f}%")
print(f"  STATUS:         [{emoji}] {zone}")
print()
print(f"  --- 今日关键驱动因子 ---")
for label, col, unit in [
    ("沪铜主力 (CU0)",       "cu_c",          "元/吨"),
    ("沪金主力 (AU0)",       "gold_close",    "元/克"),
    ("沪银主力 (AG0)",       "ag_c",          "元/千克"),
    ("金银比",              "au_ag_ratio",   ""),
    ("铜金比",              "cu_au_ratio",   ""),
    ("美国 10Y 国债",       "us_10y",        "%"),
    ("美国 2Y 国债",        "us_2y",         "%"),
    ("美债 10Y-2Y 利差",    "us_10y2y",      "%"),
    ("中国 10Y 国债",       "cn_10y",        "%"),
    ("ROE (净资产收益率)",   "roe",           "%"),
    ("毛利率",              "gross_margin",  "%"),
    ("资产负债率",          "debt_ratio",    "%"),
]:
    val = df[col].iloc[-1] if col in df.columns else None
    v = f"{val:>12.2f}" if isinstance(val,(int,float)) and not np.isnan(val) else f"{'N/A':>12s}"
    print(f"  {label:<24s} {v} {unit}")

# ================================================================
# 5. Recent history
# ================================================================
print()
print(f"  --- 近 15 个交易日估值历史 ---")
print(f"  {'日期':<12s} {'股价':>7s} {'估值':>7s} {'残差%':>7s}  {'区间':<10s}")
print(f"  {'-'*46}")
N = 15
for idx in range(max(0, len(df)-N), len(df)):
    row = df.iloc[idx]
    rp_i = row["residual_pct"]
    if rp_i > resid_pct_std: z = "超涨"
    elif rp_i < -resid_pct_std: z = "超跌"
    else: z = "合理"
    marker = " <-- TODAY" if idx == len(df)-1 else ""
    print(f"  {row['date'].strftime('%Y-%m-%d'):<12s} {row['target_price']:>6.2f} {row['fair_value']:>6.2f} {rp_i:>+6.2f}% {z:<10s}{marker}")

# ================================================================
# 6. Top feature contributions today
# ================================================================
coef = model.coef_
imp = np.abs(coef)
top_idx = np.argsort(imp)[::-1][:10]
print()
print(f"  --- 今日估值的主要贡献因子 (Top 10 |coef|) ---")
for rank, idx in enumerate(top_idx, 1):
    feat = feature_cols[idx]
    feat_val = X_all[feat].iloc[-1]
    contrib = coef[idx] * X_all_s[-1, idx]
    direction = "+" if contrib > 0 else "-"
    print(f"  {rank:2d}. {feat:<30s} |coef|={imp[idx]:.3f}  value={feat_val:+8.4f}  contrib={contrib:+7.3f}")

# Save
md = PROJECT_ROOT / "outputs" / "models"
md.mkdir(parents=True, exist_ok=True)
joblib.dump(model, md / "valuation_model_v2.pkl")
joblib.dump(scaler, md / "valuation_scaler_v2.pkl")
joblib.dump(feature_cols, md / "valuation_features_v2.pkl")
joblib.dump(resid_std, md / "valuation_resid_std_v2.pkl")
print(f"\n  模型已保存: {md}")
print("=" * 58)
