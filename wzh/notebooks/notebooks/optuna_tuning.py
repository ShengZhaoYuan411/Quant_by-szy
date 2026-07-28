"""Optuna 超参数优化 - 紫金矿业涨跌方向预测"""
import sys, os, warnings
warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'

from pathlib import Path
PROJECT_ROOT = Path(os.getcwd())
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd, numpy as np
from src.data.fetcher import (
    fetch_zijin_daily, fetch_gold_futures,
    fetch_sh_index, fetch_nonferrous_index,
)

# ===================================================================
# 1-2. 数据获取 + 特征工程 (复用 run_improved_model.py 逻辑)
# ===================================================================
START_DATE = '20150101'
df_zijin = fetch_zijin_daily(start_date=START_DATE, adjust='qfq')
df_gold  = fetch_gold_futures(start_date=START_DATE)
df_index = fetch_sh_index(start_date=START_DATE)
df_sector= fetch_nonferrous_index(start_date=START_DATE)

dfs = [df_zijin, df_gold, df_index, df_sector]
df = dfs[0]
for right in dfs[1:]:
    df = df.merge(right, on='date', how='left')
df = df.ffill().dropna().reset_index(drop=True)

close = df['close']

df['return_1d'] = close.pct_change(1)
df['return_5d'] = close.pct_change(5)
df['return_10d'] = close.pct_change(10)
df['return_20d'] = close.pct_change(20)
df['volatility_5d'] = df['return_1d'].rolling(5).std()
df['volatility_10d'] = df['return_1d'].rolling(10).std()
df['volatility_20d'] = df['return_1d'].rolling(20).std()
df['gap'] = (df['open'] - close.shift(1)) / close.shift(1)
df['high_low_ratio'] = (df['high'] - df['low']) / close.shift(1)
df['volume_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
df['turnover_acc_5d'] = df['turnover'].rolling(5).sum()

delta = close.diff()
gain, loss = delta.clip(lower=0), (-delta).clip(lower=0)
df['rsi_14'] = 100 - (100/(1 + gain.rolling(14).mean() / loss.rolling(14).mean().replace(0, np.nan)))
df['rsi_28'] = 100 - (100/(1 + gain.rolling(28).mean() / loss.rolling(28).mean().replace(0, np.nan)))

ema_12 = close.ewm(span=12, adjust=False).mean()
ema_26 = close.ewm(span=26, adjust=False).mean()
df['macd'] = ema_12 - ema_26
df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
df['macd_hist'] = df['macd'] - df['macd_signal']

ma_20 = close.rolling(20).mean()
std_20 = close.rolling(20).std()
bb_upper, bb_lower = ma_20 + 2*std_20, ma_20 - 2*std_20
df['bb_position'] = (close - bb_lower) / (bb_upper - bb_lower).replace(0, np.nan)
df['bb_width'] = (bb_upper - bb_lower) / ma_20

for w in [5, 10, 20, 60]:
    df[f'ma_{w}'] = (close - close.rolling(w).mean()) / close.rolling(w).mean()

tr = pd.concat([df['high']-df['low'], (df['high']-close.shift(1)).abs(), (df['low']-close.shift(1)).abs()], axis=1).max(axis=1)
df['atr_14'] = tr.rolling(14).mean()

df['gold_return_1d'] = df['gold_close'].pct_change(1)
df['gold_return_5d'] = df['gold_close'].pct_change(5)
df['index_return_1d'] = df['idx_close'].pct_change(1)
df['index_return_5d'] = df['idx_close'].pct_change(5)
df['sector_return_1d'] = df['nf_close'].pct_change(1)
df['sector_return_5d'] = df['nf_close'].pct_change(5)
df['relative_strength_5d'] = df['return_5d'] - df['sector_return_5d']
df['gold_stock_ratio'] = df['gold_close'] / close
df['gold_stock_ratio_change'] = df['gold_stock_ratio'].pct_change(5)

for lag in [3, 5, 10, 20]:
    df[f'return_lag_{lag}'] = df['return_1d'].shift(lag)
    df[f'volume_lag_{lag}'] = df['volume'].shift(lag)

df['volume_change_5d'] = df['volume'].pct_change(5)
df['amount_ma_5'] = df['amount'].rolling(5).mean()
df['amount_ratio'] = df['amount'] / df['amount_ma_5']
df['amplitude_ma_5'] = df['amplitude'].rolling(5).mean()

df['target_return'] = df['return_1d'].shift(-1)
df['target_direction'] = (df['target_return'] > 0).astype(int)
df = df.dropna().reset_index(drop=True)

# ===================================================================
# 3. Train/Test Split
# ===================================================================
EXCLUDE = [
    'date', 'target_return', 'target_direction',
    'open', 'high', 'low', 'close', 'volume', 'amount',
    'outstanding_share', 'turnover', 'pct_change', 'amplitude',
    'gold_open', 'gold_high', 'gold_low', 'gold_close', 'gold_volume',
    'idx_open', 'idx_high', 'idx_low', 'idx_close', 'idx_volume',
    'nf_open', 'nf_high', 'nf_low', 'nf_close', 'nf_volume',
]
feature_cols = [c for c in df.columns if c not in EXCLUDE]
date_series = df['date']

split_date = pd.Timestamp('2024-01-01')
train_mask = date_series < split_date
test_mask = date_series >= split_date

X_train_raw = df.loc[train_mask, feature_cols].copy()
y_train = df.loc[train_mask, 'target_return']
y_train_dir = df.loc[train_mask, 'target_direction']
X_test_raw  = df.loc[test_mask, feature_cols].copy()
y_test = df.loc[test_mask, 'target_return']
y_test_dir = df.loc[test_mask, 'target_direction']

# ===================================================================
# 4. Preprocessing
# ===================================================================
from scipy.stats import mstats
from sklearn.preprocessing import RobustScaler

for col in feature_cols:
    X_train_raw[col] = mstats.winsorize(X_train_raw[col], limits=(0.01, 0.01))
    X_test_raw[col]  = mstats.winsorize(X_test_raw[col], limits=(0.01, 0.01))

scaler = RobustScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test  = scaler.transform(X_test_raw)

print(f'Data ready: Train={X_train.shape}, Test={X_test.shape}')
print(f'Features: {len(feature_cols)}')

# ===================================================================
# 5. Optuna Optimization
# ===================================================================
import optuna
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score

optuna.logging.set_verbosity(optuna.logging.WARNING)


def direction_accuracy(y_true, y_pred):
    """Calculate direction accuracy"""
    actual = (pd.Series(y_true).diff() > 0).astype(int).iloc[1:]
    pred   = (pd.Series(y_pred).diff() > 0).astype(int).iloc[1:]
    return accuracy_score(actual, pred)


def objective(trial, direction='maximize'):
    """Optuna objective: maximize TimeSeriesSplit direction accuracy"""
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 500, step=50),
        'max_depth': trial.suggest_int('max_depth', 5, 30),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 15),
        'max_features': trial.suggest_float('max_features', 0.3, 1.0),
        'bootstrap': trial.suggest_categorical('bootstrap', [True, False]),
        'random_state': 42,
        'n_jobs': -1,
    }

    tscv = TimeSeriesSplit(n_splits=5)
    scores = []

    # Use training data only for CV
    for tr_idx, val_idx in tscv.split(X_train):
        X_tr, X_val = X_train[tr_idx], X_train[val_idx]
        y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]

        rf = RandomForestRegressor(**params)
        rf.fit(X_tr, y_tr)
        y_val_pred = rf.predict(X_val)

        score = direction_accuracy(y_val, y_val_pred)
        # If all predictions are same direction, skip
        if not np.isnan(score):
            scores.append(score)

    return float(np.mean(scores)) if scores else 0.5


print()
print('=' * 55)
print('  Optuna 贝叶斯超参数优化')
print('  Trials: 50 | CV: 5-fold TimeSeriesSplit')
print('  Objective: Maximize Direction Accuracy')
print('=' * 55)
print()

study = optuna.create_study(direction='maximize')
study.optimize(lambda trial: objective(trial), n_trials=50, show_progress_bar=True)

# ===================================================================
# 6. Results
# ===================================================================
print()
print('=' * 55)
print('  Optuna Optimization Results')
print('=' * 55)
print(f'  Best Trial:     #{study.best_trial.number}')
print(f'  Best CV Score:  {study.best_value:.4f}')
print()
print('  Best Parameters:')
for k, v in study.best_params.items():
    print(f'    {k:20s} = {v}')

# ===================================================================
# 7. Retrain with best params & evaluate on test set
# ===================================================================
best_params = study.best_params.copy()
best_params['random_state'] = 42
best_params['n_jobs'] = -1

rf_opt = RandomForestRegressor(**best_params)
rf_opt.fit(X_train, y_train)
y_pred_opt = rf_opt.predict(X_test)

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

rmse_opt = np.sqrt(mean_squared_error(y_test, y_pred_opt))
mae_opt  = mean_absolute_error(y_test, y_pred_opt)
r2_opt   = r2_score(y_test, y_pred_opt)
dir_acc_opt = direction_accuracy(y_test, y_pred_opt)

# Baseline comparison
from sklearn.ensemble import RandomForestRegressor as RF
rf_base = RF(n_estimators=200, max_depth=10, min_samples_split=10,
             min_samples_leaf=5, random_state=42, n_jobs=-1)
rf_base.fit(X_train, y_train)
y_pred_base = rf_base.predict(X_test)

rmse_base = np.sqrt(mean_squared_error(y_test, y_pred_base))
mae_base  = mean_absolute_error(y_test, y_pred_base)
r2_base   = r2_score(y_test, y_pred_base)
dir_acc_base = direction_accuracy(y_test, y_pred_base)

print()
print('=' * 55)
print('  Baseline vs Optimized Model Comparison')
print('=' * 55)
print(f'  {"Metric":25s} {"Baseline":>10s} {"Optimized":>10s} {"Change":>10s}')
print(f'  {"-"*55}')
print(f'  {"RMSE":25s} {rmse_base:>10.6f} {rmse_opt:>10.6f} {-(rmse_opt-rmse_base)/rmse_base*100:>+9.1f}%')
print(f'  {"MAE":25s} {mae_base:>10.6f} {mae_opt:>10.6f} {-(mae_opt-mae_base)/mae_base*100:>+9.1f}%')
print(f'  {"R2":25s} {r2_base:>10.4f} {r2_opt:>10.4f} {r2_opt-r2_base:>+10.4f}')
print(f'  {"Direction Accuracy":25s} {dir_acc_base:>9.2%} {dir_acc_opt:>9.2%} {(dir_acc_opt-dir_acc_base)*100:>+9.1f}pp')

# ===================================================================
# 8. Feature importance from optimized model
# ===================================================================
importances = rf_opt.feature_importances_
feat_imp = pd.DataFrame({
    'feature': feature_cols, 'importance': importances
}).sort_values('importance', ascending=False)

print()
print('=== Optimized Model: Top 15 Features ===')
for _, row in feat_imp.head(15).iterrows():
    bar = '#' * int(row['importance'] * 2000)
    print(f'  {row["feature"]:30s}  {row["importance"]:.4f}  {bar}')

# ===================================================================
# 9. Optimization history plot
# ===================================================================
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Optimization history
trials = range(len(study.trials))
values = [t.value for t in study.trials]
best_so_far = np.maximum.accumulate(values)
axes[0].plot(trials, values, 'o', alpha=0.4, markersize=4, color='#1f77b4')
axes[0].plot(trials, best_so_far, '-', linewidth=2, color='#d62728', label='Best so far')
axes[0].set_xlabel('Trial', fontsize=12)
axes[0].set_ylabel('Direction Accuracy (CV)', fontsize=12)
axes[0].set_title('Optuna Optimization History', fontsize=13, fontweight='bold')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Parameter importance
param_importances = optuna.importance.get_param_importances(study)
params = list(param_importances.keys())
imps = list(param_importances.values())
colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(params)))
axes[1].barh(range(len(params)), imps, color=colors)
axes[1].set_yticks(range(len(params)))
axes[1].set_yticklabels(params, fontsize=11)
axes[1].invert_yaxis()
axes[1].set_xlabel('Importance', fontsize=12)
axes[1].set_title('Hyperparameter Importance', fontsize=13, fontweight='bold')

plt.tight_layout()
out_dir = PROJECT_ROOT / 'outputs' / 'figures'
out_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(out_dir / 'optuna_optimization.png', dpi=150, bbox_inches='tight')
plt.close()
print(f'\nOptimization plot saved to outputs/figures/optuna_optimization.png')

# Save optimized model
import joblib
joblib.dump(rf_opt, PROJECT_ROOT / 'outputs' / 'models' / 'rf_zijin_optimized.pkl')
print('Optimized model saved to outputs/models/rf_zijin_optimized.pkl')
print()
print('Optuna optimization complete!')
