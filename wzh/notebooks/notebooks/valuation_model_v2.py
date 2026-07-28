"""
================================================================
紫金矿业 估值模型 v2 — 去特征泄露版
核心修正: 移除bps/eps等每股绝对指标, 仅用外部因子+比率型基本面
================================================================
设计原则:
  KEEP: 商品绝对价格 (驱动营收) + 债券绝对利率 (驱动贴现率)
  KEEP: 基本面比率 (ROE/毛利率/负债率等 — 影响估值倍数)
  KEEP: 增长率 (YoY增速 — 影响未来预期)
  REMOVE: bps, eps, net_profit, revenue (绝对每股指标 = 股价衍生)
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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.data.fetcher import (
    fetch_zijin_daily, fetch_gold_futures,
    fetch_sh_index, fetch_nonferrous_index,
)
import akshare as ak

# ===================================================================
# 1. Data
# ===================================================================
START = "20150101"

df_stock  = fetch_zijin_daily(start_date=START, adjust="qfq")
df_gold   = fetch_gold_futures(start_date=START)

df_cu = ak.futures_zh_daily_sina(symbol="CU0")
df_cu["date"] = pd.to_datetime(df_cu["date"])
df_cu = df_cu.rename(columns={"open":"cu_o","high":"cu_h","low":"cu_l","close":"cu_c","volume":"cu_v"})
df_cu = df_cu[["date","cu_o","cu_h","cu_l","cu_c","cu_v"]].sort_values("date")

df_ag = ak.futures_zh_daily_sina(symbol="AG0")
df_ag["date"] = pd.to_datetime(df_ag["date"])
df_ag = df_ag.rename(columns={"open":"ag_o","high":"ag_h","low":"ag_l","close":"ag_c","volume":"ag_v"})
df_ag = df_ag[["date","ag_o","ag_h","ag_l","ag_c","ag_v"]].sort_values("date")

df_idx  = fetch_sh_index(start_date=START)
df_sec  = fetch_nonferrous_index(start_date=START)

df_bond = ak.bond_zh_us_rate()
df_bond["date"] = pd.to_datetime(df_bond["日期"])
bm = {"中国国债收益率10年":"cn_10y","美国国债收益率10年":"us_10y",
      "美国国债收益率2年":"us_2y","美国国债收益率10年-2年":"us_10y2y"}
df_bond = df_bond.rename(columns=bm)[["date","cn_10y","us_10y","us_2y","us_10y2y"]].sort_values("date")

# Fundamentals
df_fr = ak.stock_financial_abstract(symbol="601899")
fin_data = {}
# --- KEY CHANGE: only RATIOS and GROWTH, no per-share absolutes ---
RATIO_KEYS = {
    11:"roe", 12:"roa", 13:"gross_margin", 14:"net_margin",
    16:"debt_ratio", 54:"revenue_growth", 55:"profit_growth",
    63:"current_ratio", 64:"quick_ratio",
}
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
print(f"[1] Merged: {df.shape} | {df['date'].min().date()} ~ {df['date'].max().date()}")

# ===================================================================
# 2. Feature Engineering (NO price leakage)
# ===================================================================
c = df['close']  # we only use close for: lag returns, volatility, RSI, target

# ---- 2.1 Commodity: absolute levels + returns + ratios ----
for metal, col in [('cu','cu_c'), ('gold','gold_close'), ('ag','ag_c')]:
    # Absolute level as driver
    df[f'{metal}_price'] = df[col]
    # Returns (momentum signal)
    df[f'{metal}_ret_5d'] = df[col].pct_change(5)
    df[f'{metal}_ret_20d'] = df[col].pct_change(20)
    # Rolling mean deviation
    ma20 = df[col].rolling(20).mean()
    df[f'{metal}_ma20_dev'] = (df[col] - ma20) / ma20

# Gold-Silver & Copper-Gold ratios
df['au_ag_ratio'] = df['gold_close'] / df['ag_c']
df['au_ag_ratio_ma20'] = df['au_ag_ratio'].rolling(20).mean()
df['au_ag_ratio_dev'] = (df['au_ag_ratio'] - df['au_ag_ratio_ma20']) / df['au_ag_ratio_ma20']

df['cu_au_ratio'] = df['cu_c'] / df['gold_close']
df['cu_au_ratio_ma20'] = df['cu_au_ratio'].rolling(20).mean()
df['cu_au_ratio_dev'] = (df['cu_au_ratio'] - df['cu_au_ratio_ma20']) / df['cu_au_ratio_ma20']

# ---- 2.2 Macro: bond yields (absolute + changes) ----
for bc in ['us_10y','us_2y','us_10y2y','cn_10y']:
    if bc in df.columns:
        df[f'{bc}_level'] = df[bc]
        df[f'{bc}_d5'] = df[bc].diff(5)
        df[f'{bc}_d20'] = df[bc].diff(20)

# ---- 2.3 Technical (no current price!) ----
df['volume_ma20'] = df['volume'].rolling(20).mean()
df['vol_ratio'] = df['volume'] / df['volume_ma20']

delta = c.diff()
df['rsi_14'] = 100 - 100/(1 + delta.clip(lower=0).rolling(14).mean() / (-delta).clip(lower=0).rolling(14).mean().replace(0, np.nan))
df['hist_vol_20d'] = c.pct_change().rolling(20).std()

for w in [5, 10, 20]:
    df[f'mom_{w}d'] = c.pct_change(w)  # past return: momentum signal

df['sector_mom_5d'] = df['nf_close'].pct_change(5)
df['sector_mom_20d'] = df['nf_close'].pct_change(20)

# Index relative performance
df['index_ret_5d'] = df['idx_close'].pct_change(5)

# ---- 2.4 Fundamental: ratios + growth only ----
fund_cols = df_fin.columns.drop("date").tolist()
# Add YoY change in ratios
for fc in ['roe','gross_margin','net_margin','debt_ratio']:
    if fc in df.columns:
        df[f'{fc}_yoy'] = df[fc].diff(4)

# ---- Target ----
df['target_price'] = c

# ---- Clean ----
df = df.dropna().reset_index(drop=True)

# --- Define feature columns (exclude raw price/proxy columns) ---
EXCLUDE_RAW = [
    'date','target_price',
    'open','high','low','close','volume','amount','outstanding_share','turnover','pct_change','amplitude',
    'gold_open','gold_high','gold_low','gold_close','gold_volume',
    'cu_o','cu_h','cu_l','cu_c','cu_v',
    'ag_o','ag_h','ag_l','ag_c','ag_v',
    'idx_open','idx_high','idx_low','idx_close','idx_volume',
    'nf_open','nf_high','nf_low','nf_close','nf_volume',
    # Exclude raw bond levels (we have _level versions)
    'us_10y','us_2y','us_10y2y','cn_10y',
]

feature_cols = [c for c in df.columns if c not in EXCLUDE_RAW]
print(f"[2] Features: {len(feature_cols)}")
for cat, pats in [
    ('Commodity (Au/Cu/Ag prices+ratios)', ['cu_','gold_','ag_','au_ag','cu_au']),
    ('Macro (Bond yields)', ['us_','cn_']),
    ('Technical (Vol/RSI/Mom)', ['vol_ratio','rsi','hist_vol','mom_','sector_mom','index_ret']),
    ('Fundamental (Ratios)', fund_cols + ['_yoy']),
]:
    n = sum(1 for c in feature_cols if any(p in c for p in pats))
    print(f"  {cat:40s}: {n}")

# ===================================================================
# 3. Preprocessing
# ===================================================================
from scipy.stats import mstats
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit

date_s = df['date']
split_d = pd.Timestamp('2024-01-01')
tr_msk = date_s < split_d
te_msk = date_s >= split_d

X_all = df[feature_cols].copy()
y_all = df['target_price']

for col in feature_cols:
    X_all[col] = mstats.winsorize(X_all[col], limits=(0.01, 0.01))

X_tr, X_te = X_all[tr_msk], X_all[te_msk]
y_tr, y_te = y_all[tr_msk], y_all[te_msk]

scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_te_s = scaler.transform(X_te)

print(f"\n[3] Train: {X_tr.shape} ({date_s[tr_msk].min().date()}~{date_s[tr_msk].max().date()})")
print(f"    Test:  {X_te.shape} ({date_s[te_msk].min().date()}~{date_s[te_msk].max().date()})")

# ===================================================================
# 4. Models
# ===================================================================
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

print(); print("=" * 60)
print("PART 4: Multi-Model Training")
print("=" * 60)

models = {
    'Ridge': Ridge(alpha=1.0),
    'Lasso': Lasso(alpha=0.001, max_iter=5000),
    'RandomForest': RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42, n_jobs=-1),
    'XGBoost': xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.1,
                                 subsample=0.8, colsample_bytree=0.8,
                                 random_state=42, n_jobs=-1, verbosity=0),
    'LightGBM': lgb.LGBMRegressor(n_estimators=300, max_depth=6, learning_rate=0.1,
                                   random_state=42, n_jobs=-1, verbose=-1),
    'CatBoost': CatBoostRegressor(iterations=300, depth=6, learning_rate=0.1,
                                   random_seed=42, verbose=0, thread_count=-1),
}

results = []
print(f"\n  {'Model':15s} {'Train R2':>10s} {'Test R2':>10s} {'RMSE':>10s} {'MAE':>10s}")
print(f"  {'-'*57}")

for name, model in models.items():
    model.fit(X_tr_s, y_tr)
    yp_tr = model.predict(X_tr_s)
    yp_te = model.predict(X_te_s)

    r2_tr = r2_score(y_tr, yp_tr)
    r2_te = r2_score(y_te, yp_te)
    rmse  = np.sqrt(mean_squared_error(y_te, yp_te))
    mae   = mean_absolute_error(y_te, yp_te)

    results.append((name, r2_tr, r2_te, rmse, mae))
    overfit = "⚠ OVERFIT" if r2_tr - r2_te > 0.3 else ""
    print(f"  {name:15s} {r2_tr:>10.4f} {r2_te:>10.4f} {rmse:>10.4f} {mae:>10.4f} {overfit}")

# Best model (by test R2)
best = sorted(results, key=lambda x: x[2], reverse=True)[0]
print(f"\n  Best: {best[0]} (Test R2={best[2]:.4f}, RMSE={best[3]:.4f})")

# ===================================================================
# 5. Optuna for best model
# ===================================================================
print(); print("=" * 60)
print("PART 5: Optuna Tuning (Ridge)")
print("=" * 60)

# Ridge is the best linear model — tune alpha
def ridge_objective(trial):
    alpha = trial.suggest_float('alpha', 0.001, 100, log=True)
    tscv = TimeSeriesSplit(n_splits=5)
    scores = []
    for ti, vi in tscv.split(X_tr_s):
        m = Ridge(alpha=alpha)
        m.fit(X_tr_s[ti], y_tr.iloc[ti])
        scores.append(r2_score(y_tr.iloc[vi], m.predict(X_tr_s[vi])))
    return float(np.mean(scores))

study_ridge = optuna.create_study(direction='maximize')
study_ridge.optimize(ridge_objective, n_trials=30, show_progress_bar=True)

ridge_opt = Ridge(alpha=study_ridge.best_params['alpha'])
ridge_opt.fit(X_tr_s, y_tr)
yp_r = ridge_opt.predict(X_te_s)
r2_ridge = r2_score(y_te, yp_r)
rmse_ridge = np.sqrt(mean_squared_error(y_te, yp_r))

print(f"\n  Ridge Optuna: alpha={study_ridge.best_params['alpha']:.4f}, Test R2={r2_ridge:.4f}, RMSE={rmse_ridge:.4f}")

# Also tune XGBoost
print(); print("--- XGBoost Optuna ---")

def xgb_objective(trial):
    p = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 500, step=50),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 20),
        'gamma': trial.suggest_float('gamma', 0, 3),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 5),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
        'random_state': 42, 'n_jobs': -1, 'verbosity': 0,
    }
    tscv = TimeSeriesSplit(n_splits=5)
    ss = []
    for ti, vi in tscv.split(X_tr_s):
        m = xgb.XGBRegressor(**p)
        m.fit(X_tr_s[ti], y_tr.iloc[ti])
        ss.append(r2_score(y_tr.iloc[vi], m.predict(X_tr_s[vi])))
    return float(np.mean(ss))

study_xgb = optuna.create_study(direction='maximize')
study_xgb.optimize(xgb_objective, n_trials=50, show_progress_bar=True)

bp = study_xgb.best_params.copy()
bp.update({'random_state':42, 'n_jobs':-1, 'verbosity':0})
xgb_opt = xgb.XGBRegressor(**bp)
xgb_opt.fit(X_tr_s, y_tr)
yp_x = xgb_opt.predict(X_te_s)
r2_xgb = r2_score(y_te, yp_x)
rmse_xgb = np.sqrt(mean_squared_error(y_te, yp_x))

print(f"\n  XGBoost Optuna: Test R2={r2_xgb:.4f}, RMSE={rmse_xgb:.4f}")

# Select final best model
if r2_ridge >= r2_xgb:
    best_model = ridge_opt
    model_name = 'Ridge'
    yp_best = yp_r
else:
    best_model = xgb_opt
    model_name = 'XGBoost'
    yp_best = yp_x

r2_best = max(r2_ridge, r2_xgb)
rmse_best = np.sqrt(mean_squared_error(y_te, yp_best))
print(f"\n  FINAL MODEL: {model_name} (R2={r2_best:.4f}, RMSE={rmse_best:.4f})")

# ===================================================================
# 6. Feature Importance (from best model)
# ===================================================================
print(); print("=" * 60)
print("PART 6: Feature Importance & Category Analysis")
print("=" * 60)

if model_name == 'Ridge':
    imp = np.abs(ridge_opt.coef_)
    imp_df = pd.DataFrame({'feature': feature_cols, 'importance': imp}).sort_values('importance', ascending=False)
else:
    imp = xgb_opt.feature_importances_
    imp_df = pd.DataFrame({'feature': feature_cols, 'importance': imp}).sort_values('importance', ascending=False)

print(f"\n  Top 20 Features ({model_name}):")
for _, row in imp_df.head(20).iterrows():
    bar = '#' * int(row['importance'] / imp_df['importance'].max() * 40)
    print(f"  {row['feature']:35s} {row['importance']:.4f} {bar}")

# Category importance
cats = {
    'Commodity (Au/Cu/Ag)': ['cu_','gold_','ag_','au_ag','cu_au'],
    'Macro (Bond Yields)': ['us_','cn_'],
    'Technical': ['vol_ratio','rsi','hist_vol','mom_','sector_mom','index_ret'],
    'Fundamental': fund_cols + ['_yoy'],
}
total = imp_df['importance'].sum()
print(f"\n  Category Importance:")
for name, pats in cats.items():
    v = imp_df[imp_df['feature'].apply(lambda x: any(p in x for p in pats))]['importance'].sum()
    print(f"  {name:35s}: {v/total*100:5.1f}%")

# ===================================================================
# 7. Residual Analysis (Valuation Signal)
# ===================================================================
print(); print("=" * 60)
print("PART 7: 估值残差分析")
print("=" * 60)

# Full-sample predictions
y_all_pred = best_model.predict(np.vstack([X_tr_s, X_te_s]))
all_dates = pd.concat([date_s[tr_msk], date_s[te_msk]])
all_actual = pd.concat([y_tr, y_te])

df_val = pd.DataFrame({
    'date': all_dates.values,
    'price': all_actual.values,
    'fair_value': y_all_pred,
})
df_val['residual'] = df_val['price'] - df_val['fair_value']
df_val['residual_pct'] = df_val['residual'] / df_val['fair_value'] * 100

# Zones based on residual std
y_tr_pred = best_model.predict(X_tr_s)
resid_std = (y_tr - y_tr_pred).std()
resid_pct_std = resid_std / y_tr.mean() * 100

df_val['zone'] = pd.cut(
    df_val['residual_pct'],
    bins=[-np.inf, -resid_pct_std, resid_pct_std, np.inf],
    labels=['Undervalued', 'Fair Value', 'Overvalued']
)

test_val = df_val[df_val['date'] >= split_d]
print(f"\n  Residual Std: {resid_std:.4f} CNY ({resid_pct_std:.2f}%)")
print(f"\n  Test Set Zone Distribution ({len(test_val)} days):")
for z in ['Undervalued', 'Fair Value', 'Overvalued']:
    n = (test_val['zone'] == z).sum()
    print(f"    {z:15s}: {n:4d} days ({n/len(test_val)*100:5.1f}%)")

# Latest signal
latest = df_val.iloc[-1]
print(f"\n  ╔══════════════════════════════════╗")
print(f"  ║  LATEST VALUATION SIGNAL         ║")
print(f"  ║  Date:    {latest['date'].strftime('%Y-%m-%d'):20s} ║")
print(f"  ║  Price:   {latest['price']:>8.2f} CNY            ║")
print(f"  ║  Fair Val:{latest['fair_value']:>8.2f} CNY            ║")
print(f"  ║  Residual:{latest['residual_pct']:>+7.2f}%                 ║")
print(f"  ║  STATUS:  {latest['zone']:20s} ║")
print(f"  ╚══════════════════════════════════╝")

# ===================================================================
# 8. SHAP Analysis (XGBoost only)
# ===================================================================
if model_name == 'XGBoost':
    print(); print("=" * 60)
    print("PART 8: SHAP 因子影响机制分析")
    print("=" * 60)

    import shap
    explainer = shap.TreeExplainer(xgb_opt, feature_perturbation="tree_path_dependent")
    ns = min(300, len(X_te_s))
    si = np.random.choice(len(X_te_s), ns, replace=False)
    Xs = pd.DataFrame(X_te_s, columns=feature_cols).iloc[si]
    sv = explainer.shap_values(Xs)

    # SHAP summary
    fig = plt.figure(figsize=(12, 10))
    shap.summary_plot(sv, Xs, feature_names=feature_cols, max_display=20, show=False)
    plt.title(f"SHAP Feature Impact — {model_name} Valuation Model", fontsize=14, fontweight='bold')
    plt.tight_layout()
    od = PROJECT_ROOT / 'outputs' / 'figures'
    od.mkdir(parents=True, exist_ok=True)
    plt.savefig(od / 'valuation_shap_v2.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Category SHAP
    print("\n  Factor Category |SHAP| Impact:")
    for name, pats in cats.items():
        cols = [c for c in feature_cols if any(p in c for p in pats)]
        idxs = [list(feature_cols).index(c) for c in cols if c in feature_cols]
        if idxs:
            impact = np.abs(sv[:, idxs]).mean()
            bar = '#' * int(impact * 200)
            print(f"  {name:35s}: {impact:.4f} {bar}")

    # Individual top features
    print("\n  Top 15 Individual Feature |SHAP| Impact:")
    shap_mean = np.abs(sv).mean(axis=0)
    shap_rk = pd.DataFrame({'feature':feature_cols, 'shap':shap_mean}).sort_values('shap', ascending=False)
    for _, row in shap_rk.head(15).iterrows():
        bar = '#' * int(row['shap'] / shap_rk['shap'].max() * 40)
        print(f"  {row['feature']:35s}: {row['shap']:.4f} {bar}")

    # Directional analysis for key factors
    print("\n  Factor Direction Analysis (SHAP dependence):")
    key_factors = ['cu_price','gold_price','us_10y_level','roe','gross_margin']
    for kf in key_factors:
        if kf in feature_cols:
            idx = feature_cols.index(kf)
            corr = np.corrcoef(Xs[kf].values, sv[:, idx])[0, 1]
            direction = "POSITIVE → higher = higher valuation" if corr > 0 else "NEGATIVE → higher = lower valuation"
            print(f"  {kf:25s}: r={corr:+.3f} — {direction}")

# ===================================================================
# 9. Visualization
# ===================================================================
print(); print("=" * 60)
print("PART 9: Visualization")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(18, 12))

# 9.1 Price vs Fair Value
ax = axes[0,0]
ax.plot(df_val.loc[~te_msk,'date'], df_val.loc[~te_msk,'price'],
        color='#1f77b4', alpha=0.15, linewidth=0.3)
ax.plot(df_val.loc[te_msk,'date'], df_val.loc[te_msk,'price'],
        color='#1f77b4', linewidth=1.5, label='Actual Price')
ax.plot(df_val.loc[te_msk,'date'], df_val.loc[te_msk,'fair_value'],
        color='#ff7f0e', linewidth=1.5, linestyle='--', label=f'Fair Value ({model_name})')
ax.axvline(x=split_d, color='gray', linestyle=':', alpha=0.5)
ax.set_title(f'Price vs Fair Value ({model_name})', fontsize=13, fontweight='bold')
ax.legend(fontsize=9); ax.grid(alpha=0.3)

# 9.2 Residual %
ax = axes[0,1]
zones_c = {'Undervalued':'#2ca02c','Fair Value':'#7f7f7f','Overvalued':'#d62728'}
for z, clr in zones_c.items():
    m = test_val['zone'] == z
    ax.scatter(test_val.loc[m,'date'], test_val.loc[m,'residual_pct'],
               c=clr, s=12, alpha=0.6, label=z)
ax.axhline(y=0, color='black', linewidth=1)
ax.axhline(y=resid_pct_std, color='gray', linestyle='--', alpha=0.5)
ax.axhline(y=-resid_pct_std, color='gray', linestyle='--', alpha=0.5)
ax.set_title('Valuation Residual % (Over/Under Valued)', fontsize=13, fontweight='bold')
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# 9.3 Residual histogram
ax = axes[1,0]
ax.hist(test_val['residual_pct'], bins=40, color='#9467bd', edgecolor='white', alpha=0.8)
ax.axvline(x=0, color='black', linewidth=1.5)
ax.axvline(x=resid_pct_std, color='red', linestyle='--', linewidth=1)
ax.axvline(x=-resid_pct_std, color='green', linestyle='--', linewidth=1)
ax.set_title('Residual Distribution (Test Set)', fontsize=13, fontweight='bold')
ax.set_xlabel('Residual %'); ax.set_ylabel('Frequency')

# 9.4 Category importance pie
ax = axes[1,1]
cat_vals = []
cat_labels = []
for name, pats in cats.items():
    v = imp_df[imp_df['feature'].apply(lambda x: any(p in x for p in pats))]['importance'].sum()
    if v > 0:
        cat_vals.append(v)
        cat_labels.append(name.split('(')[0].strip())
colors_pie = ['#ff7f0e','#2ca02c','#1f77b4','#d62728']
wedges, texts, autotexts = ax.pie(cat_vals, labels=cat_labels, autopct='%1.1f%%',
                                    colors=colors_pie[:len(cat_vals)], startangle=90)
ax.set_title(f'Feature Category Importance ({model_name})', fontsize=13, fontweight='bold')

od2 = PROJECT_ROOT / 'outputs' / 'figures'
od2.mkdir(parents=True, exist_ok=True)

plt.tight_layout()
plt.savefig(od2 / 'valuation_analysis_v2.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: outputs/figures/valuation_analysis_v2.png")
if model_name == 'XGBoost':
    print(f"  Saved: outputs/figures/valuation_shap_v2.png")

# ===================================================================
# 10. Save
# ===================================================================
import joblib
md = PROJECT_ROOT / 'outputs' / 'models'
md.mkdir(parents=True, exist_ok=True)
joblib.dump(best_model, md / 'valuation_model_v2.pkl')
joblib.dump(scaler, md / 'valuation_scaler_v2.pkl')
joblib.dump(feature_cols, md / 'valuation_features_v2.pkl')
joblib.dump(resid_std, md / 'valuation_resid_std_v2.pkl')

print(); print("=" * 60)
print(f"  VALUATION MODEL v2 COMPLETE")
print(f"  Model: {model_name} | R2={r2_best:.4f} | RMSE={rmse_best:.4f} CNY")
print(f"  Features: {len(feature_cols)} | Residual Std: {resid_pct_std:.2f}%")
print(f"  Latest: {latest['zone']} ({latest['residual_pct']:+.2f}%)")
print("=" * 60)
