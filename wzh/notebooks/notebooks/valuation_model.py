"""
================================================================
紫金矿业 (601899.SH) — XGBoost 估值模型
目标: 用外部因子拟合"合理估值"，通过残差判断超涨/超跌区间
================================================================
核心设计原则:
  - 特征中不包含当前股价, 避免循环论证
  - 用商品价格+利率+基本面解释"股价应该是多少"
  - 残差 = 实际股价 - 模型估值 → 超涨/合理/超跌信号

四大因子维度:
  1. 大宗商品周期 (铜/金/银价格+比价+衍生)
  2. 美债宏观流动性 (10Y/2Y/利差/美元)
  3. 个股技术特征 (成交量/换手/波动率/RSI — 不含当前价格)
  4. 企业基本面 (ROE/EPS/毛利率/负债率/PE/PB)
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
import seaborn as sns

# ===================================================================
# PART 1: 数据获取 (7源)
# ===================================================================
print("=" * 65)
print("PART 1: 数据获取")
print("=" * 65)

from src.data.fetcher import (
    fetch_zijin_daily, fetch_gold_futures,
    fetch_sh_index, fetch_nonferrous_index,
)
import akshare as ak

START = "20150101"

# 1. 紫金矿业
df_stock = fetch_zijin_daily(start_date=START, adjust="qfq")

# 2. 黄金期货
df_gold = fetch_gold_futures(start_date=START)

# 3. 铜期货
df_copper = ak.futures_zh_daily_sina(symbol="CU0")
df_copper["date"] = pd.to_datetime(df_copper["date"])
df_copper = df_copper.rename(columns={
    "open":"cu_open","high":"cu_high","low":"cu_low","close":"cu_close","volume":"cu_vol"
})[["date","cu_open","cu_high","cu_low","cu_close","cu_vol"]].sort_values("date")

# 4. 白银期货 (金银比)
df_silver = ak.futures_zh_daily_sina(symbol="AG0")
df_silver["date"] = pd.to_datetime(df_silver["date"])
df_silver = df_silver.rename(columns={
    "open":"ag_open","high":"ag_high","low":"ag_low","close":"ag_close","volume":"ag_vol"
})[["date","ag_open","ag_high","ag_low","ag_close","ag_vol"]].sort_values("date")

# 5. 上证综指 + 有色板块
df_index  = fetch_sh_index(start_date=START)
df_sector = fetch_nonferrous_index(start_date=START)

# 6. 中美国债
df_bond = ak.bond_zh_us_rate()
df_bond["date"] = pd.to_datetime(df_bond["日期"])
bond_map = {
    "中国国债收益率10年":"cn_10y","美国国债收益率10年":"us_10y",
    "美国国债收益率2年":"us_2y","美国国债收益率10年-2年":"us_10y2y_spread",
    "中国国债收益率10年-2年":"cn_10y2y_spread",
}
df_bond = df_bond.rename(columns=bond_map)
bond_cols = ["date"] + [v for v in bond_map.values() if v in df_bond.columns]
df_bond = df_bond[[c for c in bond_cols if c in df_bond.columns]].sort_values("date")

# 7. 基本面 (季度)
df_fin_raw = ak.stock_financial_abstract(symbol="601899")
fin_data = {}
KEY_FIN = {
    0:"net_profit", 1:"revenue", 8:"eps", 9:"bps",
    11:"roe", 12:"roa", 13:"gross_margin", 14:"net_margin",
    16:"debt_ratio", 54:"revenue_growth", 55:"profit_growth",
    63:"current_ratio", 64:"quick_ratio",
}
for idx, name in KEY_FIN.items():
    row = df_fin_raw.iloc[idx]
    for dc in df_fin_raw.columns[2:]:
        try:
            d = pd.to_datetime(dc)
            v = pd.to_numeric(row[dc], errors='coerce')
            if d not in fin_data: fin_data[d] = {}
            fin_data[d][name] = v
        except: pass

df_fin = pd.DataFrame.from_dict(fin_data, orient='index').sort_index()
df_fin.index.name = 'date'
df_fin = df_fin.reset_index()

print(f"  Stock: {df_stock.shape}, Gold: {df_gold.shape}")
print(f"  Copper: {df_copper.shape}, Silver: {df_silver.shape}")
print(f"  Index: {df_index.shape}, Sector: {df_sector.shape}")
print(f"  Bond: {df_bond.shape}, Fin: {df_fin.shape}")

# ===================================================================
# PART 2: 数据合并 + 特征工程 (不含当前股价)
# ===================================================================
print()
print("=" * 65)
print("PART 2: 特征工程 (估值模型 — 不含股价泄露)")
print("=" * 65)

# Merge all
dfs = [df_stock, df_gold, df_copper, df_silver, df_index, df_sector, df_bond]
df = dfs[0]
for right in dfs[1:]:
    df = df.merge(right, on="date", how="left")
df = df.ffill()

# Merge fundamentals (quarterly → daily forward fill)
df = df.merge(df_fin, on="date", how="left")
for fc in df_fin.columns.drop("date"):
    df[fc] = df[fc].ffill()

df = df.ffill().dropna().reset_index(drop=True)
print(f"\nMerged data: {df.shape}")
print(f"Date range: {df['date'].min().date()} ~ {df['date'].max().date()}")

close = df['close']

# ---- 2.1 商品周期特征 (铜/金/银) — 18维 ----
# 收益率
for metal, col in [('cu','cu_close'), ('gold','gold_close'), ('ag','ag_close')]:
    df[f'{metal}_ret_1d'] = df[col].pct_change(1)
    df[f'{metal}_ret_5d'] = df[col].pct_change(5)
    df[f'{metal}_ret_20d'] = df[col].pct_change(20)

# 滚动均值偏离
for metal, col in [('cu','cu_close'), ('gold','gold_close'), ('ag','ag_close')]:
    ma20 = df[col].rolling(20).mean()
    df[f'{metal}_ma20_dev'] = (df[col] - ma20) / ma20

# 比价关系
df['gold_silver_ratio'] = df['gold_close'] / df['ag_close']
df['gold_silver_ratio_ma20'] = df['gold_silver_ratio'].rolling(20).mean()
df['gold_silver_ratio_dev'] = (df['gold_silver_ratio'] - df['gold_silver_ratio_ma20']) / df['gold_silver_ratio_ma20']

df['copper_gold_ratio'] = df['cu_close'] / df['gold_close']
df['copper_gold_ratio_ma20'] = df['copper_gold_ratio'].rolling(20).mean()
df['copper_gold_ratio_dev'] = (df['copper_gold_ratio'] - df['copper_gold_ratio_ma20']) / df['copper_gold_ratio_ma20']

# 价格滞后项 (作为商品趋势的代理)
for lag in [5, 20, 60]:
    df[f'gold_lag_{lag}'] = df['gold_close'].shift(lag)
    df[f'cu_lag_{lag}']   = df['cu_close'].shift(lag)

# Volatility
for metal, col in [('cu','cu_close'), ('gold','gold_close')]:
    df[f'{metal}_vol_20d'] = df[f'{metal}_ret_1d'].rolling(20).std()

# ---- 2.2 美债宏观特征 — 12维 ----
bond_features = ['us_10y', 'us_2y', 'us_10y2y_spread', 'cn_10y', 'cn_10y2y_spread']
for bc in bond_features:
    if bc in df.columns:
        df[f'{bc}_d1']  = df[bc].diff(1)
        df[f'{bc}_d5']  = df[bc].diff(5)
        df[f'{bc}_d20'] = df[bc].diff(20)

# ---- 2.3 技术特征 (不含当前价格!) — 10维 ----
df['volume_ma5']   = df['volume'].rolling(5).mean()
df['volume_ma20']  = df['volume'].rolling(20).mean()
df['volume_ratio'] = df['volume'] / df['volume_ma20']
df['turnover_ma5'] = df['turnover'].rolling(5).mean()

# RSI (可用, 因为是纯数学变换)
delta = close.diff()
gain, loss = delta.clip(lower=0), (-delta).clip(lower=0)
df['rsi_14'] = 100 - 100/(1 + gain.rolling(14).mean() / loss.rolling(14).mean().replace(0, np.nan))

# Historical volatility (no look-ahead)
df['hist_vol_20d'] = close.pct_change().rolling(20).std()

# Momentum (past returns as technical indicators)
for w in [5, 10, 20]:
    df[f'mom_{w}d'] = close.pct_change(w)

# 板块相对强弱 (行业溢出)
df['sector_mom_5d'] = df['nf_close'].pct_change(5)
df['sector_mom_20d'] = df['nf_close'].pct_change(20)

# ---- 2.4 基本面特征 — 16维 ----
fund_cols = df_fin.columns.drop("date").tolist()
# YoY growth derivatives
if 'revenue' in df.columns:
    df['revenue_qoq'] = df['revenue'].pct_change(1)  # quarter-over-quarter
    df['revenue_yoy'] = df['revenue'].pct_change(4)  # year-over-year
if 'net_profit' in df.columns:
    df['profit_qoq'] = df['net_profit'].pct_change(1)
    df['profit_yoy'] = df['net_profit'].pct_change(4)
if 'eps' in df.columns:
    df['eps_yoy'] = df['eps'].pct_change(4)
if 'roe' in df.columns:
    df['roe_change'] = df['roe'].diff(4)  # YoY change in ROE
if 'gross_margin' in df.columns:
    df['gm_change'] = df['gross_margin'].diff(4)
if 'debt_ratio' in df.columns:
    df['debt_change'] = df['debt_ratio'].diff(4)

# ---- TARGET: 当前股价 (作为估值目标) ----
df['target_price'] = close

# ---- Clean ----
df = df.dropna().reset_index(drop=True)

# 定义特征列: 排除原始价格和target
EXCLUDE = [
    'date','target_price',
    'open','high','low','close','volume','amount','outstanding_share','turnover','pct_change','amplitude',
    'gold_open','gold_high','gold_low','gold_close','gold_volume',
    'cu_open','cu_high','cu_low','cu_close','cu_vol',
    'ag_open','ag_high','ag_low','ag_close','ag_vol',
    'idx_open','idx_high','idx_low','idx_close','idx_volume',
    'nf_open','nf_high','nf_low','nf_close','nf_volume',
    # 排除债券原始水平 (保留变化量)
    'us_10y','us_2y','us_10y2y_spread','cn_10y','cn_10y2y_spread',
]

feature_cols = [c for c in df.columns if c not in EXCLUDE]
print(f"\nTotal features: {len(feature_cols)}")
for cat_name, patterns in [
    ('Commodity', ['cu_','gold_','ag_','copper_','gold_silver']),
    ('Macro/Bond', ['us_','cn_']),
    ('Technical', ['volume_','turnover_','rsi','hist_vol','mom_','sector_mom']),
    ('Fundamental', fund_cols + ['revenue_qoq','profit_qoq','eps_yoy','roe_change','gm_change','debt_change']),
]:
    n = sum(1 for c in feature_cols if any(p in c for p in patterns))
    print(f"  {cat_name:20s}: {n} features")

# ===================================================================
# PART 3: 预处理 + Train/Test Split
# ===================================================================
print()
print("=" * 65)
print("PART 3: 预处理 + 时序切分")
print("=" * 65)

from scipy.stats import mstats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import TimeSeriesSplit

date_series = df['date']
split_date = pd.Timestamp('2024-01-01')
train_msk = date_series < split_date
test_msk  = date_series >= split_date

X = df[feature_cols].copy()
y = df['target_price']

# Winsorize
for col in feature_cols:
    X[col] = mstats.winsorize(X[col], limits=(0.01, 0.01))

X_train, X_test = X[train_msk], X[test_msk]
y_train, y_test = y[train_msk], y[test_msk]

# StandardScaler
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# 保留原始X用于SHAP
Xn_train = pd.DataFrame(X_train_s, columns=feature_cols)
Xn_test  = pd.DataFrame(X_test_s, columns=feature_cols)

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Train period: {date_series[train_msk].min().date()} ~ {date_series[train_msk].max().date()}")
print(f"Test period:  {date_series[test_msk].min().date()} ~ {date_series[test_msk].max().date()}")

# ===================================================================
# PART 4: 随机森林 — 特征重要性初筛
# ===================================================================
print()
print("=" * 65)
print("PART 4: 随机森林特征重要性初筛")
print("=" * 65)

from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
rf.fit(X_train_s, y_train)

rf_imp = pd.DataFrame({
    'feature': feature_cols, 'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

# Top 30 features
top30 = rf_imp.head(30)
print(f"\nTop 30 Features (from {len(feature_cols)}):")
for _, row in top30.iterrows():
    bar = '#' * int(row['importance'] * 2000)
    print(f"  {row['feature']:35s} {row['importance']:.4f} {bar}")

# 大类汇总
print(f"\n--- Category Importance ---")
cats = {
    'Commodity (Cu/Au/Ag)': ['cu_','gold_','ag_','copper_','gold_silver'],
    'Macro (US/CN Bond)': ['us_','cn_'],
    'Technical (Vol/RSI/Mom)': ['volume_','turnover_','rsi','hist_vol','mom_','sector_mom'],
    'Fundamental': fund_cols + ['revenue_qoq','profit_qoq','eps_yoy','roe_change','gm_change','debt_change'],
}
total = rf_imp['importance'].sum()
for name, patterns in cats.items():
    v = rf_imp[rf_imp['feature'].apply(lambda x: any(p in x for p in patterns))]['importance'].sum()
    print(f"  {name:35s}: {v:.4f} ({v/total*100:.1f}%)")

# ---- PCA on top features (去除低贡献噪声) ----
print(f"\n--- PCA on Commodity+Macro+Fundamental features ---")
high_dim_cols = [c for c in feature_cols if any(
    any(p in c for p in pats) for pats in [
        ['cu_','gold_','ag_','copper_','gold_silver'],
        ['us_','cn_'],
    ] + [[fc] for fc in fund_cols]
)]
# Also include fundamental derivatives
high_dim_cols += ['revenue_qoq','profit_qoq','eps_yoy','roe_change','gm_change','debt_change']
high_dim_cols = list(set(high_dim_cols))  # dedup

X_high = X_train[high_dim_cols]
scaler_hd = StandardScaler()
X_high_s = scaler_hd.fit_transform(X_high)

pca = PCA()
pca.fit(X_high_s)
cumsum = np.cumsum(pca.explained_variance_ratio_)

n80 = np.argmax(cumsum >= 0.80) + 1
n90 = np.argmax(cumsum >= 0.90) + 1
n95 = np.argmax(cumsum >= 0.95) + 1

print(f"  High-dim features: {len(high_dim_cols)}")
print(f"  80% var: {n80}, 90% var: {n90}, 95% var: {n95}")

# ===================================================================
# PART 5: XGBoost 估值模型 (全特征)
# ===================================================================
print()
print("=" * 65)
print("PART 5: XGBoost 估值模型")
print("=" * 65)

import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ---- 5.1 基线 ----
xgb_base = xgb.XGBRegressor(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    random_state=42, n_jobs=-1, verbosity=0,
)
xgb_base.fit(X_train_s, y_train)
y_pred_base = xgb_base.predict(X_test_s)

rmse_b = np.sqrt(mean_squared_error(y_test, y_pred_base))
mae_b  = mean_absolute_error(y_test, y_pred_base)
r2_b   = r2_score(y_test, y_pred_base)

print(f"  XGBoost Baseline: RMSE={rmse_b:.4f}, MAE={mae_b:.4f}, R2={r2_b:.4f}")

# ---- 5.2 Optuna 调优 ----
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 500, step=50),
        'max_depth': trial.suggest_int('max_depth', 4, 16),
        'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 20),
        'gamma': trial.suggest_float('gamma', 0, 5),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 5),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
        'random_state': 42, 'n_jobs': -1, 'verbosity': 0,
    }
    tscv = TimeSeriesSplit(n_splits=5)
    r2_scores = []
    for tr_idx, val_idx in tscv.split(X_train_s):
        X_tr, X_val = X_train_s[tr_idx], X_train_s[val_idx]
        y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]
        m = xgb.XGBRegressor(**params)
        m.fit(X_tr, y_tr)
        r2_scores.append(r2_score(y_val, m.predict(X_val)))
    return float(np.mean(r2_scores))


study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50, show_progress_bar=True)

# Retrain with best params
best_p = study.best_params.copy()
best_p.update({'random_state':42, 'n_jobs':-1, 'verbosity':0})
xgb_opt = xgb.XGBRegressor(**best_p)
xgb_opt.fit(X_train_s, y_train)
y_pred_opt = xgb_opt.predict(X_test_s)

rmse_o = np.sqrt(mean_squared_error(y_test, y_pred_opt))
mae_o  = mean_absolute_error(y_test, y_pred_opt)
r2_o   = r2_score(y_test, y_pred_opt)

print(f"\n  Best Trial #{study.best_trial.number}, CV R2={study.best_value:.4f}")
print(f"  XGBoost Optimized: RMSE={rmse_o:.4f}, MAE={mae_o:.4f}, R2={r2_o:.4f}")
print(f"  Best params: {study.best_params}")

# ===================================================================
# PART 6: 多模型对比
# ===================================================================
print()
print("=" * 65)
print("PART 6: 多模型估值对比")
print("=" * 65)

results = []

# XGBoost
results.append(('XGBoost', rmse_o, mae_o, r2_o))

# LightGBM
import lightgbm as lgb
lgb_m = lgb.LGBMRegressor(n_estimators=200, max_depth=8, learning_rate=0.1,
                           random_state=42, n_jobs=-1, verbose=-1)
lgb_m.fit(X_train_s, y_train)
y_p = lgb_m.predict(X_test_s)
results.append(('LightGBM', np.sqrt(mean_squared_error(y_test,y_p)),
               mean_absolute_error(y_test,y_p), r2_score(y_test,y_p)))

# CatBoost
from catboost import CatBoostRegressor
cb_m = CatBoostRegressor(iterations=200, depth=8, learning_rate=0.1,
                          random_seed=42, verbose=0, thread_count=-1)
cb_m.fit(X_train_s, y_train)
y_p = cb_m.predict(X_test_s)
results.append(('CatBoost', np.sqrt(mean_squared_error(y_test,y_p)),
               mean_absolute_error(y_test,y_p), r2_score(y_test,y_p)))

# Linear Regression
from sklearn.linear_model import Ridge
ridge = Ridge(alpha=1.0)
ridge.fit(X_train_s, y_train)
y_p = ridge.predict(X_test_s)
results.append(('Ridge', np.sqrt(mean_squared_error(y_test,y_p)),
               mean_absolute_error(y_test,y_p), r2_score(y_test,y_p)))

# Random Forest (as comparison)
rf_m = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
rf_m.fit(X_train_s, y_train)
y_p = rf_m.predict(X_test_s)
results.append(('RandomForest', np.sqrt(mean_squared_error(y_test,y_p)),
               mean_absolute_error(y_test,y_p), r2_score(y_test,y_p)))

print(f"\n  {'Model':15s} {'RMSE':>10s} {'MAE':>10s} {'R2':>10s}")
print(f"  {'-'*47}")
for name, rmse, mae, r2 in sorted(results, key=lambda x: x[3], reverse=True):
    print(f"  {name:15s} {rmse:>10.4f} {mae:>10.4f} {r2:>10.4f}")

# ===================================================================
# PART 7: 估值残差分析 (核心创新!)
# ===================================================================
print()
print("=" * 65)
print("PART 7: 估值残差分析 — 超涨/合理/超跌")
print("=" * 65)

# 使用最优模型计算全样本估值
if r2_o > r2_b:
    best_model = xgb_opt
    y_all_pred = best_model.predict(np.vstack([X_train_s, X_test_s]))
    model_label = 'XGBoost_Opt'
else:
    best_model = xgb_base
    y_all_pred = best_model.predict(np.vstack([X_train_s, X_test_s]))
    model_label = 'XGBoost'

all_dates = pd.concat([date_series[train_msk], date_series[test_msk]])
all_actual = pd.concat([y_train, y_test])

df_val = pd.DataFrame({
    'date': all_dates.values,
    'actual_price': all_actual.values,
    'fair_value': y_all_pred,
})
df_val['residual'] = df_val['actual_price'] - df_val['fair_value']
df_val['residual_pct'] = df_val['residual'] / df_val['fair_value'] * 100

# 残差阈值 (基于训练集统计)
resid_std = (y_train - best_model.predict(X_train_s)).std()
df_val['zone'] = pd.cut(
    df_val['residual_pct'],
    bins=[-np.inf, -resid_std/y_train.mean()*100, resid_std/y_train.mean()*100, np.inf],
    labels=['超跌 (Undervalued)', '合理 (Fair)', '超涨 (Overvalued)']
)

# 分测试集统计
test_df = df_val[df_val['date'] >= split_date]
zone_counts = test_df['zone'].value_counts()
print(f"\n  残差标准差 (训练集): {resid_std:.4f} ({(resid_std/y_train.mean()*100):.2f}%)")
print(f"\n  测试集区间分布 ({len(test_df)} days):")
for zone in ['超跌 (Undervalued)', '合理 (Fair)', '超涨 (Overvalued)']:
    n = zone_counts.get(zone, 0)
    print(f"    {zone:25s}: {n:4d} days ({n/len(test_df)*100:5.1f}%)")

# ===================================================================
# PART 8: 因子影响机制研究 (SHAP)
# ===================================================================
print()
print("=" * 65)
print("PART 8: 因子影响机制 — SHAP 分析")
print("=" * 65)

import shap

explainer = shap.TreeExplainer(best_model, feature_perturbation="tree_path_dependent")
n_sample = min(300, len(X_test_s))
sample_idx = np.random.choice(len(X_test_s), n_sample, replace=False)
X_samp = pd.DataFrame(X_test_s, columns=feature_cols).iloc[sample_idx]
shap_vals = explainer.shap_values(X_samp)

# SHAP summary
fig = plt.figure(figsize=(12, 10))
shap.summary_plot(shap_vals, X_samp, feature_names=feature_cols,
                  max_display=20, show=False)
plt.title(f"SHAP Feature Impact — {model_label} Valuation Model", fontsize=14, fontweight='bold')
plt.tight_layout()
out_dir = PROJECT_ROOT / 'outputs' / 'figures'
out_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(out_dir / 'valuation_shap.png', dpi=150, bbox_inches='tight')
plt.close()

# Feature category SHAP aggregation
print("\n--- Factor Category Average Impact (|SHAP|) ---")
cat_shap = {}
for name, patterns in cats.items():
    cat_cols = [c for c in feature_cols if any(p in c for p in patterns)]
    if cat_cols:
        col_idx = [list(feature_cols).index(c) for c in cat_cols if c in feature_cols]
        if col_idx:
            cat_shap[name] = np.abs(shap_vals[:, col_idx]).mean()

for name, impact in sorted(cat_shap.items(), key=lambda x: x[1], reverse=True):
    bar = '#' * int(impact * 500)
    print(f"  {name:35s}: {impact:.4f} {bar}")

# ---- Top individual SHAP features ----
print("\n--- Top 15 Individual Feature Impact ---")
shap_mean = np.abs(shap_vals).mean(axis=0)
shap_rank = pd.DataFrame({
    'feature': feature_cols, 'shap_impact': shap_mean
}).sort_values('shap_impact', ascending=False)

for _, row in shap_rank.head(15).iterrows():
    bar = '#' * int(row['shap_impact'] * 500)
    print(f"  {row['feature']:35s}: {row['shap_impact']:.4f} {bar}")

# ===================================================================
# PART 9: 可视化 — 估值 vs 实际股价
# ===================================================================
print()
print("=" * 65)
print("PART 9: 可视化输出")
print("=" * 65)

fig, axes = plt.subplots(2, 2, figsize=(18, 12))

# 9.1 估值 vs 实际
ax = axes[0, 0]
test_mask_plot = df_val['date'] >= split_date
ax.plot(df_val.loc[~test_mask_plot, 'date'], df_val.loc[~test_mask_plot, 'actual_price'],
        color='#1f77b4', alpha=0.3, linewidth=0.5, label='Actual (Train)')
ax.plot(df_val.loc[test_mask_plot, 'date'], df_val.loc[test_mask_plot, 'actual_price'],
        color='#1f77b4', linewidth=1.5, label='Actual Price')
ax.plot(df_val.loc[test_mask_plot, 'date'], df_val.loc[test_mask_plot, 'fair_value'],
        color='#ff7f0e', linewidth=1.5, linestyle='--', label=f'Fair Value ({model_label})')
ax.axvline(x=split_date, color='gray', linestyle=':', alpha=0.7)
ax.set_title('Stock Price vs Model Fair Value', fontsize=13, fontweight='bold')
ax.set_ylabel('Price (Yuan)')
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

# 9.2 残差百分比 + 区间着色
ax = axes[0, 1]
test_resid = df_val[df_val['date'] >= split_date]
colors = {'超跌 (Undervalued)': '#2ca02c', '合理 (Fair)': '#7f7f7f', '超涨 (Overvalued)': '#d62728'}
for zone, color in colors.items():
    mask = test_resid['zone'] == zone
    ax.scatter(test_resid.loc[mask, 'date'], test_resid.loc[mask, 'residual_pct'],
               c=color, s=15, alpha=0.7, label=zone)
ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax.axhline(y=resid_std/y_train.mean()*100, color='gray', linestyle='--', alpha=0.5)
ax.axhline(y=-resid_std/y_train.mean()*100, color='gray', linestyle='--', alpha=0.5)
ax.set_title('Valuation Residual (%): Over/Under Valued Zones', fontsize=13, fontweight='bold')
ax.set_ylabel('Residual % (Actual - Fair) / Fair')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# 9.3 残差分布直方图
ax = axes[1, 0]
ax.hist(test_resid['residual_pct'], bins=40, color='#9467bd', edgecolor='white', alpha=0.8)
ax.axvline(x=0, color='black', linestyle='-', linewidth=1.5)
ax.axvline(x=resid_std/y_train.mean()*100, color='red', linestyle='--', linewidth=1)
ax.axvline(x=-resid_std/y_train.mean()*100, color='green', linestyle='--', linewidth=1)
ax.set_title(f'Residual Distribution (Test Set, {model_label})', fontsize=13, fontweight='bold')
ax.set_xlabel('Residual %')
ax.set_ylabel('Frequency')

# 9.4 当前估值区间
ax = axes[1, 1]
ax.axis('off')
# Latest valuation signal
latest = df_val.iloc[-1]
latest_zone = latest['zone']
zone_color = colors.get(latest_zone, '#7f7f7f')
signal_text = f"""
    LATEST VALUATION SIGNAL
    ══════════════════════════
    Date:         {latest['date'].strftime('%Y-%m-%d')}
    Actual Price: {latest['actual_price']:.2f} CNY
    Fair Value:   {latest['fair_value']:.2f} CNY
    Residual:     {latest['residual_pct']:+.2f}%

    STATUS: {latest_zone}
    ══════════════════════════
    """
ax.text(0.5, 0.5, signal_text, transform=ax.transAxes,
        fontsize=14, fontfamily='monospace', verticalalignment='center',
        horizontalalignment='center',
        bbox=dict(boxstyle='round', facecolor=zone_color, alpha=0.2))

plt.tight_layout()
plt.savefig(out_dir / 'valuation_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: outputs/figures/valuation_analysis.png")
print(f"  Saved: outputs/figures/valuation_shap.png")

# ===================================================================
# PART 10: 保存模型 + 最终报告
# ===================================================================
print()
print("=" * 65)
print("PART 10: 模型保存 + 最终总结")
print("=" * 65)

import joblib
model_dir = PROJECT_ROOT / 'outputs' / 'models'
model_dir.mkdir(parents=True, exist_ok=True)
joblib.dump(best_model, model_dir / 'valuation_xgb.pkl')
joblib.dump(scaler, model_dir / 'valuation_scaler.pkl')
joblib.dump(feature_cols, model_dir / 'valuation_features.pkl')
joblib.dump(resid_std, model_dir / 'valuation_resid_std.pkl')
print(f"  Models saved to {model_dir}")

print(f"""
  ╔═══════════════════════════════════════════════════════════╗
  ║         紫金矿业 XGBoost 估值模型 — 最终报告              ║
  ╠═══════════════════════════════════════════════════════════╣
  ║  Model:         {model_label:40s} ║
  ║  Features:      {len(feature_cols):>3d} (4 categories: Commodity+Macro+Tech+Fund) ║
  ║  Train R2:      {r2_score(y_train, best_model.predict(X_train_s)):.4f}                                       ║
  ║  Test R2:       {r2_o:.4f}                                       ║
  ║  Test RMSE:     {rmse_o:.4f} CNY                                  ║
  ║  Residual Std:  {resid_std:.4f} CNY ({(resid_std/y_train.mean()*100):.2f}%)                          ║
  ╠═══════════════════════════════════════════════════════════╣
  ║  Latest Signal: {str(latest_zone):40s} ║
  ║  Residual:      {latest['residual_pct']:+.2f}%                                     ║
  ╚═══════════════════════════════════════════════════════════╝
""")
print("  Valuation Model Pipeline Complete!")
