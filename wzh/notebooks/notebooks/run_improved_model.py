"""改进版紫金矿业建模 — 预测下一日收益率 + 涨跌方向"""
import sys, os, warnings
warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'

from pathlib import Path
PROJECT_ROOT = Path(os.getcwd())
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.data.fetcher import (
    fetch_zijin_daily, fetch_gold_futures,
    fetch_sh_index, fetch_nonferrous_index,
)

# ===================================================================
# 1. 数据获取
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
print(f'[1] 数据合并: {df.shape}')

# ===================================================================
# 2. 特征工程 (改进版: 预测收益率而非绝对价格)
# ===================================================================
close = df['close']

# ---- 价格衍生特征 ----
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

# ---- 技术指标 ----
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
bb_upper = ma_20 + 2*std_20
bb_lower = ma_20 - 2*std_20
df['bb_position'] = (close - bb_lower) / (bb_upper - bb_lower).replace(0, np.nan)
df['bb_width'] = (bb_upper - bb_lower) / ma_20

for w in [5, 10, 20, 60]:
    df[f'ma_{w}'] = (close - close.rolling(w).mean()) / close.rolling(w).mean()

tr = pd.concat([
    df['high']-df['low'],
    (df['high']-close.shift(1)).abs(),
    (df['low']-close.shift(1)).abs()
], axis=1).max(axis=1)
df['atr_14'] = tr.rolling(14).mean()

# ---- 市场联动因子 ----
df['gold_return_1d'] = df['gold_close'].pct_change(1)
df['gold_return_5d'] = df['gold_close'].pct_change(5)
df['index_return_1d'] = df['idx_close'].pct_change(1)
df['index_return_5d'] = df['idx_close'].pct_change(5)
df['sector_return_1d'] = df['nf_close'].pct_change(1)
df['sector_return_5d'] = df['nf_close'].pct_change(5)
df['relative_strength_5d'] = df['return_5d'] - df['sector_return_5d']
df['gold_stock_ratio'] = df['gold_close'] / close
df['gold_stock_ratio_change'] = df['gold_stock_ratio'].pct_change(5)

# ---- 时序滞后 (收益率而非绝对价格) ----
for lag in [3, 5, 10, 20]:
    df[f'return_lag_{lag}'] = df['return_1d'].shift(lag)
    df[f'volume_lag_{lag}'] = df['volume'].shift(lag)

df['volume_change_5d'] = df['volume'].pct_change(5)
df['amount_ma_5'] = df['amount'].rolling(5).mean()
df['amount_ratio'] = df['amount'] / df['amount_ma_5']
df['amplitude_ma_5'] = df['amplitude'].rolling(5).mean()

# ---- Target: 下一日收益率 + 涨跌方向 ----
df['target_return'] = df['return_1d'].shift(-1)
df['target_direction'] = (df['target_return'] > 0).astype(int)

df = df.dropna().reset_index(drop=True)
print(f'[2] 特征工程: {df.shape[1]}列 x {df.shape[0]}行')

# ===================================================================
# 3. Train/Test Split (时序切分)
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

X_train = df.loc[train_mask, feature_cols]
y_train = df.loc[train_mask, 'target_return']
X_test  = df.loc[test_mask, feature_cols]
y_test  = df.loc[test_mask, 'target_return']
y_test_dir = df.loc[test_mask, 'target_direction']

print(f'[3] Train={X_train.shape}, Test={X_test.shape}')
print(f'    Target: next-day return, mean={y_train.mean():.5f}, std={y_train.std():.5f}')
print(f'    Train period: {date_series[train_mask].min().date()} ~ {date_series[train_mask].max().date()}')
print(f'    Test period:  {date_series[test_mask].min().date()} ~ {date_series[test_mask].max().date()}')

# ===================================================================
# 4. 预处理
# ===================================================================
from scipy.stats import mstats
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, classification_report,
)

for col in feature_cols:
    X_train[col] = mstats.winsorize(X_train[col], limits=(0.01, 0.01))
    X_test[col]  = mstats.winsorize(X_test[col], limits=(0.01, 0.01))

scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ===================================================================
# 5. 模型训练 + 评估
# ===================================================================

# ---- 5.1 回归: 预测下一日收益率 ----
rf_reg = RandomForestRegressor(
    n_estimators=200, max_depth=10,
    min_samples_split=10, min_samples_leaf=5,
    random_state=42, n_jobs=-1,
)
rf_reg.fit(X_train_scaled, y_train)
y_pred_return = rf_reg.predict(X_test_scaled)

rmse = np.sqrt(mean_squared_error(y_test, y_pred_return))
mae  = mean_absolute_error(y_test, y_pred_return)
r2   = r2_score(y_test, y_pred_return)
y_pred_dir = (y_pred_return > 0).astype(int)
dir_acc_reg = accuracy_score(y_test_dir, y_pred_dir)

print()
print('=' * 55)
print('  Random Forest -- 下一日收益率预测')
print('=' * 55)
print(f'  RMSE:          {rmse:.6f}')
print(f'  MAE:           {mae:.6f}')
print(f'  R2:            {r2:.4f}')
print(f'  方向准确率:     {dir_acc_reg:.2%}')
print(f'  基准(多数类):   {max(y_test_dir.value_counts(normalize=True)):.2%}')

# ---- 5.2 分类: 直接预测涨跌 ----
rf_clf = RandomForestClassifier(
    n_estimators=200, max_depth=10,
    min_samples_split=10, min_samples_leaf=5,
    random_state=42, n_jobs=-1, class_weight='balanced',
)
rf_clf.fit(X_train_scaled, df.loc[train_mask, 'target_direction'])
y_pred_clf = rf_clf.predict(X_test_scaled)
clf_acc = accuracy_score(y_test_dir, y_pred_clf)

print()
print('  --- 分类模型 (直接预测涨跌) ---')
print(f'  分类准确率:     {clf_acc:.2%}')
print(f'  基准(多数类):   {max(y_test_dir.value_counts(normalize=True)):.2%}')
print(f'  Classification Report:')
print(classification_report(y_test_dir, y_pred_clf, target_names=['Down', 'Up']))

# ===================================================================
# 6. 特征重要性分析
# ===================================================================
importances = rf_reg.feature_importances_
feat_imp = pd.DataFrame({
    'feature': feature_cols, 'importance': importances
}).sort_values('importance', ascending=False)

print()
print('=' * 55)
print('  Top 20 特征重要性')
print('=' * 55)
for _, row in feat_imp.head(20).iterrows():
    bar = '#' * int(row['importance'] * 2000)
    print(f'  {row["feature"]:30s}  {row["importance"]:.4f}  {bar}')

# 大类汇总
print()
print('=== 特征大类重要性占比 ===')
cats = {
    '技术指标(RSI/MACD/BB/MA/ATR)': ['rsi_','macd','bb_','ma_','atr_'],
    '市场联动(黄金/大盘/板块)': ['gold_','index_','sector_','relative_strength','gold_stock_ratio'],
    '价格衍生(return/vol/gap)': ['return_','volatility_','gap','high_low_ratio'],
    '成交量/资金流': ['volume_ratio','volume_change','amount_','turnover_acc','volume_lag'],
    '滞后特征(return_lag)': ['return_lag_'],
}
total = feat_imp['importance'].sum()
for name, patterns in cats.items():
    val = feat_imp[feat_imp['feature'].apply(
        lambda x: any(p in x for p in patterns)
    )]['importance'].sum()
    print(f'  {name}: {val:.4f} ({val/total*100:.1f}%)')

# ===================================================================
# 7. SHAP 分析
# ===================================================================
import shap
print()
print('Computing SHAP values...')
explainer = shap.TreeExplainer(rf_reg, feature_perturbation="tree_path_dependent")
n_sample = min(200, len(X_test_scaled))
sample_idx = np.random.choice(len(X_test_scaled), n_sample, replace=False)
X_sample = pd.DataFrame(X_test_scaled, columns=feature_cols).iloc[sample_idx]
shap_values = explainer.shap_values(X_sample)

# SHAP 摘要图 (保存为文件)
fig = plt.figure(figsize=(11, 8))
shap.summary_plot(shap_values, X_sample, feature_names=feature_cols,
                  max_display=15, show=False)
plt.title("SHAP Feature Impact Summary (Top 15)", fontsize=14, fontweight='bold')
plt.tight_layout()
out_dir = PROJECT_ROOT / 'outputs' / 'figures'
out_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(out_dir / 'shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print(f'SHAP plot saved to outputs/figures/shap_summary.png')

# ===================================================================
# 8. 保存模型
# ===================================================================
import joblib
model_dir = PROJECT_ROOT / 'outputs' / 'models'
model_dir.mkdir(parents=True, exist_ok=True)
joblib.dump(rf_reg, model_dir / 'rf_zijin_return.pkl')
joblib.dump(rf_clf, model_dir / 'rf_zijin_classifier.pkl')
joblib.dump(scaler, model_dir / 'scaler.pkl')
joblib.dump(feature_cols, model_dir / 'feature_cols.pkl')

print()
print('=' * 55)
print('  模型已保存:')
print(f'    rf_zijin_return.pkl     -- 收益率回归')
print(f'    rf_zijin_classifier.pkl -- 涨跌分类')
print(f'    scaler.pkl              -- RobustScaler')
print(f'    feature_cols.pkl        -- {len(feature_cols)} 特征列名')
print()
print('  模型训练完成!')
print('=' * 55)
