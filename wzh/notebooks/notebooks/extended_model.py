"""
================================================================
紫金矿业 (601899.SH) — 多维特征扩展 + 多模型对比 + PCA降维
================================================================
新增: 铜价期货、美债收益率、公司基本面指标
模型: XGBoost / LightGBM / CatBoost 对比 + Optuna 超参优化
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
# PART 1: 多数据源获取
# ===================================================================
print("=" * 60)
print("PART 1: 获取 7 大数据源")
print("=" * 60)

from src.data.fetcher import (
    fetch_zijin_daily, fetch_gold_futures,
    fetch_sh_index, fetch_nonferrous_index,
)
import akshare as ak

START_DATE = "20150101"
df_zijin = fetch_zijin_daily(start_date=START_DATE, adjust="qfq")
df_gold  = fetch_gold_futures(start_date=START_DATE)
df_index = fetch_sh_index(start_date=START_DATE)
df_sector = fetch_nonferrous_index(start_date=START_DATE)

# ---- NEW: 铜期货 (CU0) ----
print("[NEW] Fetching copper futures (CU0)...")
df_copper = ak.futures_zh_daily_sina(symbol="CU0")
df_copper["date"] = pd.to_datetime(df_copper["date"])
df_copper = df_copper.rename(columns={
    "open": "cu_open", "high": "cu_high", "low": "cu_low",
    "close": "cu_close", "volume": "cu_volume",
})
cu_cols = ["date", "cu_open", "cu_high", "cu_low", "cu_close", "cu_volume"]
df_copper = df_copper[cu_cols].sort_values("date")
start_dt = pd.to_datetime(START_DATE)
df_copper = df_copper[df_copper["date"] >= start_dt].reset_index(drop=True)
print(f"  Copper futures: {df_copper.shape}")

# ---- NEW: 中美国债收益率 ----
print("[NEW] Fetching China-US bond yields...")
df_bond = ak.bond_zh_us_rate()
df_bond["date"] = pd.to_datetime(df_bond["日期"])
# Rename key columns (中国10年期, 美国10年期, 美国2年期, 10Y-2Y spread)
bond_col_map = {
    "中国国债收益率10年": "cn_bond_10y",
    "美国国债收益率10年": "us_bond_10y",
    "美国国债收益率2年":  "us_bond_2y",
    "美国国债收益率10年-2年": "us_bond_10y2y_spread",
    "中国国债收益率10年-2年": "cn_bond_10y2y_spread",
}
df_bond = df_bond.rename(columns=bond_col_map)
bond_cols = ["date"] + list(bond_col_map.values())
df_bond = df_bond[[c for c in bond_cols if c in df_bond.columns]].sort_values("date")
df_bond = df_bond[df_bond["date"] >= start_dt].reset_index(drop=True)
print(f"  Bond yields: {df_bond.shape}")

# ---- NEW: 公司基本面指标 (季度) ----
print("[NEW] Fetching fundamental indicators...")
df_fin_raw = ak.stock_financial_abstract(symbol="601899")

# 转置: 列为日期, 行为指标
fin_data = {}
KEY_INDICATORS = {
    0:  "net_profit_parent",      # 归母净利润
    1:  "revenue",                # 营业总收入
    8:  "eps",                    # 基本每股收益
    9:  "bps",                    # 每股净资产
    11: "roe",                    # ROE
    12: "roa",                    # ROA
    13: "gross_margin",           # 毛利率
    14: "net_margin",             # 销售净利率
    16: "debt_ratio",             # 资产负债率
    54: "revenue_growth",         # 营收增长率
    55: "profit_growth",          # 归母净利润增长率
    63: "current_ratio",          # 流动比率
    64: "quick_ratio",            # 速动比率
}

for idx, col_name in KEY_INDICATORS.items():
    row = df_fin_raw.iloc[idx]
    for date_col in df_fin_raw.columns[2:]:  # skip '选项' and '指标'
        try:
            q_date = pd.to_datetime(date_col)
            val = pd.to_numeric(row[date_col], errors='coerce')
            if q_date not in fin_data:
                fin_data[q_date] = {}
            fin_data[q_date][col_name] = val
        except:
            pass

df_fin = pd.DataFrame.from_dict(fin_data, orient='index').sort_index()
df_fin.index.name = 'date'
df_fin = df_fin.reset_index()
df_fin = df_fin.dropna(subset=['revenue']).reset_index(drop=True)
print(f"  Fundamentals: {df_fin.shape}, columns={list(df_fin.columns)}")

# ---- Merge all sources ----
dfs = [df_zijin, df_gold, df_index, df_sector, df_copper, df_bond]
df = dfs[0]
for right in dfs[1:]:
    df = df.merge(right, on="date", how="left")
df = df.ffill().dropna().reset_index(drop=True)

# Merge fundamentals (quarterly, forward-fill to daily)
df = df.merge(df_fin, on="date", how="left")
fund_cols = df_fin.columns.drop("date").tolist()
df[fund_cols] = df[fund_cols].ffill()

# Forward-fill fundamentals within each quarter
df = df.ffill().dropna().reset_index(drop=True)
print(f"\n[OK] Final merged data: {df.shape}")
print(f"  Date range: {df['date'].min().date()} ~ {df['date'].max().date()}")

# ===================================================================
# PART 2: 扩展特征工程 (60+ features)
# ===================================================================
print()
print("=" * 60)
print("PART 2: 扩展特征工程 (60+ features)")
print("=" * 60)

close = df["close"]

# ---- 2.1 价格衍生 (12) ----
df['return_1d']  = close.pct_change(1)
df['return_5d']  = close.pct_change(5)
df['return_10d'] = close.pct_change(10)
df['return_20d'] = close.pct_change(20)
df['volatility_5d']  = df['return_1d'].rolling(5).std()
df['volatility_10d'] = df['return_1d'].rolling(10).std()
df['volatility_20d'] = df['return_1d'].rolling(20).std()
df['gap'] = (df['open'] - close.shift(1)) / close.shift(1)
df['high_low_ratio'] = (df['high'] - df['low']) / close.shift(1)
df['volume_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
df['turnover_acc_5d'] = df['turnover'].rolling(5).sum()

# ---- 2.2 技术指标 (12) ----
delta = close.diff()
gain = delta.clip(lower=0)
loss = (-delta).clip(lower=0)
for p in [14, 28]:
    avg_g = gain.rolling(p).mean()
    avg_l = loss.rolling(p).mean()
    rs = avg_g / avg_l.replace(0, np.nan)
    df[f'rsi_{p}'] = 100 - 100/(1+rs)

ema_12 = close.ewm(span=12, adjust=False).mean()
ema_26 = close.ewm(span=26, adjust=False).mean()
df['macd'] = ema_12 - ema_26
df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
df['macd_hist'] = df['macd'] - df['macd_signal']

ma_20  = close.rolling(20).mean()
std_20 = close.rolling(20).std()
bb_u, bb_l = ma_20 + 2*std_20, ma_20 - 2*std_20
df['bb_position'] = (close - bb_l) / (bb_u - bb_l).replace(0, np.nan)
df['bb_width'] = (bb_u - bb_l) / ma_20

for w in [5, 10, 20, 60]:
    df[f'ma_{w}'] = (close - close.rolling(w).mean()) / close.rolling(w).mean()

tr = pd.concat([
    df['high']-df['low'],
    (df['high']-close.shift(1)).abs(),
    (df['low']-close.shift(1)).abs()
], axis=1).max(axis=1)
df['atr_14'] = tr.rolling(14).mean() / close

# ---- 2.3 市场联动因子: 黄金 + 大盘 + 板块 (原有, 8) ----
df['gold_return_1d'] = df['gold_close'].pct_change(1)
df['gold_return_5d'] = df['gold_close'].pct_change(5)
df['index_return_1d'] = df['idx_close'].pct_change(1)
df['index_return_5d'] = df['idx_close'].pct_change(5)
df['sector_return_1d'] = df['nf_close'].pct_change(1)
df['sector_return_5d'] = df['nf_close'].pct_change(5)
df['relative_strength_5d'] = df['return_5d'] - df['sector_return_5d']
df['gold_stock_ratio'] = df['gold_close'] / close
df['gold_stock_ratio_change'] = df['gold_stock_ratio'].pct_change(5)

# ---- 2.4 NEW: 铜价联动因子 (6) ----
df['cu_return_1d'] = df['cu_close'].pct_change(1)
df['cu_return_5d'] = df['cu_close'].pct_change(5)
df['cu_return_10d'] = df['cu_close'].pct_change(10)
df['cu_volatility_5d'] = df['cu_return_1d'].rolling(5).std()
df['cu_stock_ratio'] = df['cu_close'] / close
df['cu_stock_ratio_change'] = df['cu_stock_ratio'].pct_change(5)

# ---- 2.5 NEW: 美债利率因子 (6) ----
bond_yield_cols = [c for c in bond_col_map.values() if c in df.columns]
for bc in bond_yield_cols:
    if bc in df.columns:
        df[f'{bc}_change'] = df[bc].diff(1)
        df[f'{bc}_change_5d'] = df[bc].diff(5)

# ---- 2.6 NEW: 基本面因子 (13 → derivative features) ----
fund_feature_cols = df_fin.columns.drop("date").tolist()
for fc in fund_feature_cols:
    if fc in df.columns:
        # YoY growth where applicable
        if fc == 'revenue':
            df['revenue_yoy'] = df['revenue'].pct_change(4)  # 4 quarters = 1 year
        if fc == 'net_profit_parent':
            df['profit_yoy'] = df['net_profit_parent'].pct_change(4)
        if fc == 'eps':
            df['eps_yoy'] = df['eps'].pct_change(4)

# ---- 2.7 时序滞后 (8) ----
for lag in [3, 5, 10, 20]:
    df[f'return_lag_{lag}'] = df['return_1d'].shift(lag)

# ---- 2.8 成交量/资金流 (4) ----
df['volume_change_5d'] = df['volume'].pct_change(5)
df['amount_ma_5'] = df['amount'].rolling(5).mean()
df['amount_ratio'] = df['amount'] / df['amount_ma_5']
df['amplitude_ma_5'] = df['amplitude'].rolling(5).mean()

# ---- Target ----
df['target_return'] = df['return_1d'].shift(-1)
df['target_direction'] = (df['target_return'] > 0).astype(int)

# ---- Clean ----
df = df.dropna().reset_index(drop=True)

EXCLUDE_COLS = [
    'date', 'target_return', 'target_direction',
    'open', 'high', 'low', 'close', 'volume', 'amount',
    'outstanding_share', 'turnover', 'pct_change', 'amplitude',
    'gold_open', 'gold_high', 'gold_low', 'gold_close', 'gold_volume',
    'idx_open', 'idx_high', 'idx_low', 'idx_close', 'idx_volume',
    'nf_open', 'nf_high', 'nf_low', 'nf_close', 'nf_volume',
    'cu_open', 'cu_high', 'cu_low', 'cu_close', 'cu_volume',
    # Bond raw levels (keep changes only)
    'cn_bond_10y', 'us_bond_10y', 'us_bond_2y',
    'us_bond_10y2y_spread', 'cn_bond_10y2y_spread',
]

feature_cols = [c for c in df.columns if c not in EXCLUDE_COLS]
print(f"Total features: {len(feature_cols)}")
print(f"  Categories: price={sum('return_' in c or 'volatility' in c or c in ['gap','high_low_ratio'] for c in feature_cols)}")
print(f"              technical={sum(any(p in c for p in ['rsi','macd','bb_','ma_','atr']) for c in feature_cols)}")
print(f"              market={sum(any(p in c for p in ['gold_','index_','sector_','cu_','bond']) for c in feature_cols)}")
print(f"              fundamental={sum(any(p in c for p in fund_feature_cols) for c in feature_cols)}")
print(f"              lag={sum('return_lag' in c for c in feature_cols)}")

# ===================================================================
# PART 3: Train/Test Split + Preprocessing
# ===================================================================
print()
print("=" * 60)
print("PART 3: Split + Preprocessing + PCA")
print("=" * 60)

date_series = df['date']
split_date = pd.Timestamp('2024-01-01')
train_msk = date_series < split_date
test_msk  = date_series >= split_date

X_train_raw = df.loc[train_msk, feature_cols].copy()
y_train = df.loc[train_msk, 'target_return']
y_train_dir = df.loc[train_msk, 'target_direction']
X_test_raw = df.loc[test_msk, feature_cols].copy()
y_test = df.loc[test_msk, 'target_return']
y_test_dir = df.loc[test_msk, 'target_direction']

print(f"Train: {X_train_raw.shape}, Test: {X_test_raw.shape}")

# Preprocessing
from scipy.stats import mstats
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.decomposition import PCA

for col in feature_cols:
    X_train_raw[col] = mstats.winsorize(X_train_raw[col], limits=(0.01, 0.01))
    X_test_raw[col]  = mstats.winsorize(X_test_raw[col], limits=(0.01, 0.01))

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw)
X_test_scaled  = scaler.transform(X_test_raw)

Xn_train = pd.DataFrame(X_train_scaled, columns=feature_cols)
Xn_test  = pd.DataFrame(X_test_scaled, columns=feature_cols)

# ---- PCA Analysis ----
print()
print("--- PCA 降维分析 ---")
pca_full = PCA()
pca_full.fit(X_train_scaled)

# Cumulative explained variance
cumsum = np.cumsum(pca_full.explained_variance_ratio_)
n_80 = np.argmax(cumsum >= 0.80) + 1
n_90 = np.argmax(cumsum >= 0.90) + 1
n_95 = np.argmax(cumsum >= 0.95) + 1
n_99 = np.argmax(cumsum >= 0.99) + 1

print(f"  Total components: {len(cumsum)}")
print(f"  80% variance: {n_80} components ({n_80/len(cumsum)*100:.1f}%)")
print(f"  90% variance: {n_90} components ({n_90/len(cumsum)*100:.1f}%)")
print(f"  95% variance: {n_95} components ({n_95/len(cumsum)*100:.1f}%)")
print(f"  99% variance: {n_99} components ({n_99/len(cumsum)*100:.1f}%)")

# Top PCA loadings
print()
print("--- Top 10 PCA Components Loadings (PC1) ---")
loadings = pd.DataFrame(
    pca_full.components_.T,
    index=feature_cols,
    columns=[f'PC{i+1}' for i in range(len(feature_cols))]
)
top_loadings = loadings['PC1'].abs().sort_values(ascending=False).head(10)
for feat, val in top_loadings.items():
    print(f"  {feat:35s}: {val:.4f}")

# ===================================================================
# PART 4: XGBoost Baseline + 特征重要性
# ===================================================================
print()
print("=" * 60)
print("PART 4: XGBoost Baseline Model")
print("=" * 60)

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score
import xgboost as xgb

xgb_base = xgb.XGBRegressor(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    random_state=42, n_jobs=-1, verbosity=0,
)
xgb_base.fit(X_train_scaled, y_train)
y_pred_xgb = xgb_base.predict(X_test_scaled)

rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
mae_xgb  = mean_absolute_error(y_test, y_pred_xgb)
r2_xgb   = r2_score(y_test, y_pred_xgb)
dir_xgb  = accuracy_score(y_test_dir, (y_pred_xgb > 0).astype(int))

print(f"  XGBoost Baseline:")
print(f"    RMSE={rmse_xgb:.6f}, MAE={mae_xgb:.6f}, R2={r2_xgb:.4f}, DirAcc={dir_xgb:.2%}")

# Feature Importance
print()
print("--- Top 20 XGBoost Feature Importance ---")
xgb_imp = pd.DataFrame({
    'feature': feature_cols,
    'importance': xgb_base.feature_importances_
}).sort_values('importance', ascending=False)

for _, row in xgb_imp.head(20).iterrows():
    bar = '#' * int(row['importance'] * 2000)
    print(f"  {row['feature']:38s} {row['importance']:.4f} {bar}")

# Feature category summary
print()
print("--- Feature Category Importance ---")
categories = {
    'Technical (RSI/MACD/BB/MA/ATR)': ['rsi_','macd','bb_','ma_','atr'],
    'Market-Gold': ['gold_'],
    'Market-Copper': ['cu_'],
    'Market-Index/Sector': ['index_','sector_'],
    'Market-Bond': ['cn_bond','us_bond'],
    'Fundamental': fund_feature_cols,
    'Price Derived': ['return_','volatility','gap','high_low','volume_ratio','turnover_acc','volume_change','amount_','amplitude'],
    'Lag Returns': ['return_lag'],
}
total_imp = xgb_imp['importance'].sum()
for cat_name, patterns in categories.items():
    cat_sum = xgb_imp[xgb_imp['feature'].apply(
        lambda x: any(p in x for p in patterns)
    )]['importance'].sum()
    if cat_sum > 0.001:
        print(f"  {cat_name:35s}: {cat_sum:.4f} ({cat_sum/total_imp*100:.1f}%)")

# ===================================================================
# PART 5: 多模型对比 (XGBoost vs LightGBM vs CatBoost)
# ===================================================================
print()
print("=" * 60)
print("PART 5: 多模型对比")
print("=" * 60)

models = {}

# XGBoost
models['XGBoost'] = xgb.XGBRegressor(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    random_state=42, n_jobs=-1, verbosity=0,
)

# LightGBM
try:
    import lightgbm as lgb
    models['LightGBM'] = lgb.LGBMRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, verbose=-1,
    )
except Exception as e:
    print(f"  LightGBM unavailable: {e}")

# CatBoost
try:
    from catboost import CatBoostRegressor
    models['CatBoost'] = CatBoostRegressor(
        iterations=200, depth=6, learning_rate=0.1,
        random_seed=42, verbose=0, thread_count=-1,
    )
except Exception as e:
    print(f"  CatBoost unavailable: {e}")

# Train & evaluate all models
results = []
for name, model in models.items():
    print(f"  Training {name}...")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)
    dir_acc = accuracy_score(y_test_dir, (y_pred > 0).astype(int))

    results.append({
        'Model': name, 'RMSE': rmse, 'MAE': mae,
        'R2': r2, 'DirAcc': dir_acc,
    })
    print(f"    RMSE={rmse:.6f}, R2={r2:.4f}, DirAcc={dir_acc:.2%}")

# Comparison table
print()
print("=" * 65)
print("  Model Comparison Summary")
print("=" * 65)
print(f"  {'Model':12s} {'RMSE':>10s} {'MAE':>10s} {'R2':>10s} {'DirAcc':>10s}")
print(f"  {'-'*55}")
for r in sorted(results, key=lambda x: x['R2'], reverse=True):
    print(f"  {r['Model']:12s} {r['RMSE']:>10.6f} {r['MAE']:>10.6f} {r['R2']:>10.4f} {r['DirAcc']:>9.2%}")
print(f"  {'-'*55}")
print(f"  {'Baseline':12s} {'(always up)':>10s} {'':>10s} {'':>10s} {max(y_test_dir.value_counts(normalize=True)):>9.2%}")

# ===================================================================
# PART 6: Optuna Tuning for best model
# ===================================================================
print()
print("=" * 60)
print("PART 6: Optuna Hyperparameter Tuning (XGBoost)")
print("=" * 60)

import optuna
from sklearn.model_selection import TimeSeriesSplit

optuna.logging.set_verbosity(optuna.logging.WARNING)


def direction_score(y_true, y_pred):
    actual = (pd.Series(y_true).diff() > 0).astype(int).iloc[1:]
    pred = (pd.Series(y_pred).diff() > 0).astype(int).iloc[1:]
    return accuracy_score(actual, pred)


def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 500, step=50),
        'max_depth': trial.suggest_int('max_depth', 3, 15),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 20),
        'gamma': trial.suggest_float('gamma', 0, 5),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 5),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 5),
        'random_state': 42,
        'n_jobs': -1,
        'verbosity': 0,
    }

    tscv = TimeSeriesSplit(n_splits=5)
    scores = []

    for tr_idx, val_idx in tscv.split(X_train_scaled):
        X_tr, X_val = X_train_scaled[tr_idx], X_train_scaled[val_idx]
        y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]

        model = xgb.XGBRegressor(**params)
        model.fit(X_tr, y_tr)
        y_val_pred = model.predict(X_val)
        scores.append(direction_score(y_val, y_val_pred))

    return float(np.mean(scores))


study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50, show_progress_bar=True)

# Best model
best_params = study.best_params.copy()
best_params['random_state'] = 42
best_params['n_jobs'] = -1
best_params['verbosity'] = 0

xgb_opt = xgb.XGBRegressor(**best_params)
xgb_opt.fit(X_train_scaled, y_train)
y_pred_opt = xgb_opt.predict(X_test_scaled)

rmse_opt = np.sqrt(mean_squared_error(y_test, y_pred_opt))
mae_opt  = mean_absolute_error(y_test, y_pred_opt)
r2_opt   = r2_score(y_test, y_pred_opt)
dir_opt  = accuracy_score(y_test_dir, (y_pred_opt > 0).astype(int))

print()
print(f"  Best Trial:    #{study.best_trial.number}")
print(f"  Best CV Score: {study.best_value:.4f}")
print()
print("  Best Parameters:")
for k, v in study.best_params.items():
    print(f"    {k:22s} = {v}")
print()
print("  Optimized XGBoost on Test Set:")
print(f"    RMSE={rmse_opt:.6f}, MAE={mae_opt:.6f}, R2={r2_opt:.4f}, DirAcc={dir_opt:.2%}")

# ===================================================================
# PART 7: PCA-Reduced Model Comparison
# ===================================================================
print()
print("=" * 60)
print("PART 7: PCA 降维后模型对比 (90% variance)")
print("=" * 60)

pca_90 = PCA(n_components=n_90)
X_train_pca = pca_90.fit_transform(X_train_scaled)
X_test_pca  = pca_90.transform(X_test_scaled)

print(f"  PCA dimensions: {X_train_scaled.shape[1]} -> {n_90}")

# Retrain XGBoost on PCA features
xgb_pca = xgb.XGBRegressor(**best_params)
xgb_pca.fit(X_train_pca, y_train)
y_pred_pca = xgb_pca.predict(X_test_pca)

rmse_pca = np.sqrt(mean_squared_error(y_test, y_pred_pca))
mae_pca  = mean_absolute_error(y_test, y_pred_pca)
r2_pca   = r2_score(y_test, y_pred_pca)
dir_pca  = accuracy_score(y_test_dir, (y_pred_pca > 0).astype(int))

print(f"  PCA+XGBoost: RMSE={rmse_pca:.6f}, R2={r2_pca:.4f}, DirAcc={dir_pca:.2%}")

# ===================================================================
# PART 8: Final Summary
# ===================================================================
print()
print("=" * 65)
print("  FINAL SUMMARY")
print("=" * 65)
print()
print("  Model                    RMSE       R2       DirAcc")
print("  " + "-" * 55)

all_results = [
    ("RF Baseline (prev)", 0.0269, -0.2014, 0.5200),
    ("XGBoost Baseline",   rmse_xgb, r2_xgb, dir_xgb),
]
all_results += [(r['Model'], r['RMSE'], r['R2'], r['DirAcc']) for r in results]
all_results.append(("XGBoost Optuna", rmse_opt, r2_opt, dir_opt))
all_results.append((f"XGBoost+PCA({n_90}d)", rmse_pca, r2_pca, dir_pca))

for name, rmse, r2, dacc in sorted(all_results, key=lambda x: x[2], reverse=True):
    print(f"  {name:25s} {rmse:>8.4f}  {r2:>8.4f}  {dacc:>7.2%}")

print()
print("  Feature Count:     ", len(feature_cols))
print("  Train Period:      ", date_series[train_msk].min().date(), "~", date_series[train_msk].max().date())
print("  Test Period:       ", date_series[test_msk].min().date(), "~", date_series[test_msk].max().date())

# Save models
import joblib
model_dir = PROJECT_ROOT / 'outputs' / 'models'
model_dir.mkdir(parents=True, exist_ok=True)
joblib.dump(xgb_opt, model_dir / 'xgb_zijin_optimized.pkl')
joblib.dump(scaler, model_dir / 'scaler_extended.pkl')
joblib.dump(pca_90, model_dir / 'pca_90.pkl')
joblib.dump(feature_cols, model_dir / 'feature_cols_extended.pkl')

# Save optimization history plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Optuna history
vals = [t.value for t in study.trials]
axes[0].plot(range(len(vals)), vals, 'o', alpha=0.4, markersize=4, color='#1f77b4')
axes[0].plot(range(len(vals)), np.maximum.accumulate(vals), '-', linewidth=2, color='#d62728')
axes[0].set_xlabel('Trial')
axes[0].set_ylabel('Direction Accuracy (CV)')
axes[0].set_title('Optuna Optimization (XGBoost)')
axes[0].grid(alpha=0.3)

# PCA explained variance
axes[1].plot(range(1, 51), cumsum[:50] * 100, 'o-', markersize=3, color='#2ca02c')
axes[1].axhline(y=80, color='gray', linestyle='--', alpha=0.7, label='80%')
axes[1].axhline(y=90, color='gray', linestyle='--', alpha=0.7, label='90%')
axes[1].axhline(y=95, color='gray', linestyle='--', alpha=0.7, label='95%')
axes[1].axvline(x=n_90, color='red', linestyle='--', alpha=0.7, label=f'n={n_90}')
axes[1].set_xlabel('Number of Components')
axes[1].set_ylabel('Cumulative Explained Variance (%)')
axes[1].set_title('PCA Explained Variance')
axes[1].legend(fontsize=9)
axes[1].grid(alpha=0.3)

plt.tight_layout()
out_dir = PROJECT_ROOT / 'outputs' / 'figures'
out_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(out_dir / 'extended_model_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print()
print(f"  Models saved to {model_dir}")
print(f"  Figures saved to {out_dir}")
print()
print("=" * 65)
print("  Extended pipeline complete!")
print("=" * 65)
