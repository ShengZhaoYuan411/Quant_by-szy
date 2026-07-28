"""
Run today's valuation signal using saved Ridge model from v2.
Re-fetches all data to include latest trading day.
"""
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
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.data.fetcher import (
    fetch_zijin_daily, fetch_gold_futures,
    fetch_sh_index, fetch_nonferrous_index,
)
import akshare as ak

# ================================================================
# 1. Fetch latest data
# ================================================================
print("Fetching latest data...")
START = "20150101"
TODAY = datetime.now().strftime("%Y%m%d")
print(f"  Date range: {START} ~ {TODAY}")

df_stock  = fetch_zijin_daily(start_date=START, adjust="qfq", use_cache=False)
df_gold   = fetch_gold_futures(start_date=START, use_cache=False)
df_idx    = fetch_sh_index(start_date=START, use_cache=False)
df_sec    = fetch_nonferrous_index(start_date=START, use_cache=False)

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

# Fundamentals (re-fetch to get latest quarter)
df_fr = ak.stock_financial_abstract(symbol="601899")
fin_data = {}
RATIO_KEYS = {11:"roe",12:"roa",13:"gross_margin",14:"net_margin",
              16:"debt_ratio",54:"revenue_growth",55:"profit_growth",
              63:"current_ratio",64:"quick_ratio"}
for idx, name in RATIO_KEYS.items():
    row = df_fr.iloc[idx]
    for dc in df_fr.columns[2:]:
        try:
            d = pd.to_datetime(dc); v = pd.to_numeric(row[dc], errors='coerce')
            if d not in fin_data: fin_data[d] = {}
            fin_data[d][name] = v
        except: pass
df_fin = pd.DataFrame.from_dict(fin_data, orient='index').sort_index()
df_fin.index.name = 'date'
df_fin = df_fin.reset_index()

# Merge
dfs = [df_stock, df_gold, df_cu, df_ag, df_idx, df_sec, df_bond]
df = dfs[0]
for right in dfs[1:]:
    df = df.merge(right, on="date", how="left")
df = df.ffill()
df = df.merge(df_fin, on="date", how="left")
for fc in df_fin.columns.drop("date"):
    df[fc] = df[fc].ffill()
df = df.ffill().dropna().reset_index(drop=True)

print(f"  Merged: {df.shape} | {df['date'].min().date()} ~ {df['date'].max().date()}")

# ================================================================
# 2. Feature Engineering (same as v2)
# ================================================================
print("Engineering features...")
c = df['close']

for metal, col in [('cu','cu_c'), ('gold','gold_close'), ('ag','ag_c')]:
    df[f'{metal}_price'] = df[col]
    df[f'{metal}_ret_5d'] = df[col].pct_change(5)
    df[f'{metal}_ret_20d'] = df[col].pct_change(20)
    ma20 = df[col].rolling(20).mean()
    df[f'{metal}_ma20_dev'] = (df[col] - ma20) / ma20

df['au_ag_ratio'] = df['gold_close'] / df['ag_c']
df['au_ag_ratio_ma20'] = df['au_ag_ratio'].rolling(20).mean()
df['au_ag_ratio_dev'] = (df['au_ag_ratio'] - df['au_ag_ratio_ma20']) / df['au_ag_ratio_ma20']

df['cu_au_ratio'] = df['cu_c'] / df['gold_close']
df['cu_au_ratio_ma20'] = df['cu_au_ratio'].rolling(20).mean()
df['cu_au_ratio_dev'] = (df['cu_au_ratio'] - df['cu_au_ratio_ma20']) / df['cu_au_ratio_ma20']

for bc in ['us_10y','us_2y','us_10y2y','cn_10y']:
    if bc in df.columns:
        df[f'{bc}_level'] = df[bc]
        df[f'{bc}_d5'] = df[bc].diff(5)
        df[f'{bc}_d20'] = df[bc].diff(20)

df['volume_ma20'] = df['volume'].rolling(20).mean()
df['vol_ratio'] = df['volume'] / df['volume_ma20']

delta = c.diff()
df['rsi_14'] = 100 - 100/(1 + delta.clip(lower=0).rolling(14).mean() / (-delta).clip(lower=0).rolling(14).mean().replace(0, np.nan))
df['hist_vol_20d'] = c.pct_change().rolling(20).std()

for w in [5, 10, 20]:
    df[f'mom_{w}d'] = c.pct_change(w)

df['sector_mom_5d'] = df['nf_close'].pct_change(5)
df['sector_mom_20d'] = df['nf_close'].pct_change(20)
df['index_ret_5d'] = df['idx_close'].pct_change(5)

fund_cols = df_fin.columns.drop("date").tolist()
for fc in ['roe','gross_margin','net_margin','debt_ratio']:
    if fc in df.columns:
        df[f'{fc}_yoy'] = df[fc].diff(4)

df['target_price'] = c
df = df.dropna().reset_index(drop=True)

# Feature columns (same EXCLUDE list as v2)
EXCLUDE_RAW = [
    'date','target_price',
    'open','high','low','close','volume','amount','outstanding_share','turnover','pct_change','amplitude',
    'gold_open','gold_high','gold_low','gold_close','gold_volume',
    'cu_o','cu_h','cu_l','cu_c','cu_v',
    'ag_o','ag_h','ag_l','ag_c','ag_v',
    'idx_open','idx_high','idx_low','idx_close','idx_volume',
    'nf_open','nf_high','nf_low','nf_close','nf_volume',
    'us_10y','us_2y','us_10y2y','cn_10y',
]
feature_cols = [c for c in df.columns if c not in EXCLUDE_RAW]
print(f"  Features: {len(feature_cols)}")

# ================================================================
# 3. Scale + Predict
# ================================================================
print("Loading model and predicting...")

# Load saved artifacts
md = PROJECT_ROOT / 'outputs' / 'models'
model = joblib.load(md / 'valuation_model_v2.pkl')
saved_features = joblib.load(md / 'valuation_features_v2.pkl')
scaler = joblib.load(md / 'valuation_scaler_v2.pkl')
resid_std = joblib.load(md / 'valuation_resid_std_v2.pkl')

# Ensure feature columns match saved
missing = set(saved_features) - set(feature_cols)
extra = set(feature_cols) - set(saved_features)
if missing:
    print(f"  WARNING: Missing features: {missing}")
if extra:
    print(f"  WARNING: Extra features: {extra}")

# Use only saved features
X = df[saved_features].copy()
y = df['target_price']
date_s = df['date']

# Winsorize + Scale
for col in saved_features:
    X[col] = mstats.winsorize(X[col], limits=(0.01, 0.01))

X_scaled = scaler.transform(X)

# Full-sample predictions
y_pred = model.predict(X_scaled)
df['fair_value'] = y_pred
df['residual'] = df['target_price'] - df['fair_value']
df['residual_pct'] = df['residual'] / df['fair_value'] * 100

# ================================================================
# 4. Today's signal + recent context
# ================================================================
today_row = df.iloc[-1]
yesterday_row = df.iloc[-2]
week_ago_idx = max(0, len(df) - 6)
week_ago_row = df.iloc[week_ago_idx]

print()
print("=" * 65)
print(f"  紫金矿业 (601899.SH) 估值信号 — {today_row['date'].strftime('%Y-%m-%d')}")
print("=" * 65)
print()
print(f"  {'指标':<20s} {'数值':>12s}")
print(f"  {'-'*34}")
print(f"  {'实际股价':<20s} {today_row['target_price']:>10.2f} CNY")
print(f"  {'模型估值':<20s} {today_row['fair_value']:>10.2f} CNY")
print(f"  {'估值残差':<20s} {today_row['residual_pct']:>+9.2f} %")
print(f"  {'残差标准差(训练集)':<20s} {resid_std/y.mean()*100:>9.2f} %")

# Zone
resid_pct = today_row['residual_pct']
std_pct = resid_std / y.mean() * 100
if resid_pct > std_pct:
    zone = "超涨 OVERVALUED"
    zc = "🔴"
elif resid_pct < -std_pct:
    zone = "超跌 UNDERVALUED"
    zc = "🟢"
else:
    zone = "合理 FAIR VALUE"
    zc = "⚪"

print(f"  {'估值区间':<20s} {zc} {zone}")

# Key drivers today
print()
print(f"  {'关键驱动因子 (今日)':<30s} {'数值':>12s}")
print(f"  {'-'*44}")
for label, col, unit in [
    ('沪铜主力', 'cu_c', '元/吨'),
    ('沪金主力', 'gold_close', '元/克'),
    ('沪银主力', 'ag_c', '元/千克'),
    ('金银比', 'au_ag_ratio', ''),
    ('铜金比', 'cu_au_ratio', ''),
    ('美债10Y', 'us_10y', '%'),
    ('美债2Y', 'us_2y', '%'),
    ('美债10Y-2Y利差', 'us_10y2y', '%'),
    ('中国10Y', 'cn_10y', '%'),
    ('ROE', 'roe', '%'),
    ('毛利率', 'gross_margin', '%'),
    ('资产负债率', 'debt_ratio', '%'),
]:
    val = df[col].iloc[-1] if col in df.columns else 'N/A'
    print(f"  {label:<30s} {str(val):>12s} {unit}")

# Recent history comparison
print()
print(f"  Recent Valuation History:")
print(f"  {'日期':<12s} {'股价':>8s} {'估值':>8s} {'残差%':>8s} {'区间':<16s}")
print(f"  {'-'*54}")
for idx in range(max(0, len(df)-20), len(df)):
    row = df.iloc[idx]
    rp = row['residual_pct']
    if rp > std_pct:
        z = "超涨"
    elif rp < -std_pct:
        z = "超跌"
    else:
        z = "合理"
    marker = "← TODAY" if idx == len(df)-1 else ""
    print(f"  {row['date'].strftime('%Y-%m-%d'):<12s} {row['target_price']:>7.2f} {row['fair_value']:>7.2f} {rp:>+7.2f}% {z:<16s} {marker}")

# ================================================================
# 5. Quick chart
# ================================================================
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Price vs Fair Value (last 2 years)
cutoff = df['date'].max() - pd.Timedelta(days=730)
recent = df[df['date'] >= cutoff]
ax = axes[0]
ax.plot(recent['date'], recent['target_price'], color='#1f77b4', linewidth=1.2, label='Actual Price')
ax.plot(recent['date'], recent['fair_value'], color='#ff7f0e', linewidth=1.2, linestyle='--', label='Fair Value (Ridge)')
ax.fill_between(recent['date'], recent['fair_value'] - resid_std,
                recent['fair_value'] + resid_std, alpha=0.15, color='gray', label=f'+/-{std_pct:.1f}% band')
ax.set_title('Zijin Mining: Price vs Model Fair Value', fontsize=13, fontweight='bold')
ax.legend(fontsize=9); ax.grid(alpha=0.3)
ax.set_ylabel('Price (CNY)')

# Residual %
ax = axes[1]
rp = recent['residual_pct']
colors = ['#2ca02c' if v < -std_pct else '#d62728' if v > std_pct else '#7f7f7f' for v in rp]
ax.bar(range(len(recent)), rp.values, color=colors, width=1.0, alpha=0.7)
ax.axhline(y=0, color='black', linewidth=1)
ax.axhline(y=std_pct, color='red', linestyle='--', linewidth=0.8, alpha=0.6)
ax.axhline(y=-std_pct, color='green', linestyle='--', linewidth=0.8, alpha=0.6)
ax.set_title('Valuation Residual % (Green=Undervalued, Red=Overvalued)', fontsize=13, fontweight='bold')
ax.set_ylabel('Residual %')
ax.grid(alpha=0.3)

plt.tight_layout()
out_dir = PROJECT_ROOT / 'outputs' / 'figures'
out_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(out_dir / 'today_valuation.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"\n  Chart saved: outputs/figures/today_valuation.png")

print()
print("=" * 65)
print("  Done.")
print("=" * 65)
