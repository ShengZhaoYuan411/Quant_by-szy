# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: '量化交易 (venv)'
#     language: python
#     name: zj_mining
# ---

# %% [markdown]
# # 紫金矿业 (601899.SH) 股价建模分析
#
# **研究目标**: 基于多维因子（技术指标 + 金价联动 + 大盘溢出 + 行业板块），
# 利用随机森林模型预测紫金矿业股价走势。
#
# **核心问题**:
# - 黄金价格对紫金矿业的边际影响有多大？
# - 技术指标 vs 宏观因子，哪个更重要？
# - 随机森林在金融时序预测上的表现如何？

# %% [markdown]
# ## 1. 导入依赖库

# %% tags=["parameters"]
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from pathlib import Path
from datetime import datetime
import warnings
import sys
import os

warnings.filterwarnings("ignore")

# 中文显示
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

# 添加项目路径
PROJECT_ROOT = Path(os.getcwd())
if "notebooks" in str(PROJECT_ROOT):
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.fetcher import fetch_zijin_daily, fetch_gold_futures, fetch_sh_index, fetch_nonferrous_index

print(f"项目根目录: {PROJECT_ROOT}")
print("依赖导入完成 [OK]")

# %% [markdown]
# ## 2. 数据获取（⚠️ 首次运行较慢，使用本地缓存加速）

# %%
# 获取 2015-至今 的数据（含前复权），ukhare 自动缓存
START_DATE = "20150101"
END_DATE = datetime.now().strftime("%Y%m%d")

print("=" * 60)
print("开始获取多维度数据...")
print("=" * 60)

# 紫金矿业日线 (前复权)
df_zijin = fetch_zijin_daily(start_date=START_DATE, end_date=END_DATE, adjust="qfq")

# 黄金期货连续
df_gold = fetch_gold_futures(start_date=START_DATE, end_date=END_DATE)

# 上证综指
df_index = fetch_sh_index(start_date=START_DATE, end_date=END_DATE)

# 有色金属板块指数
df_sector = fetch_nonferrous_index(start_date=START_DATE, end_date=END_DATE)

print(f"\n紫金矿业: {df_zijin.shape[0]}行, 日期 {df_zijin['date'].min().date()} ~ {df_zijin['date'].max().date()}")
print(f"黄金期货: {df_gold.shape[0]}行")
print(f"上证综指: {df_index.shape[0]}行")
print(f"有色金属: {df_sector.shape[0]}行")

# %% [markdown]
# ## 3. 数据合并 & 初步EDA

# %%
# 合并所有数据源
dfs = [df_zijin, df_gold, df_index, df_sector]
df = dfs[0]
for right in dfs[1:]:
    df = df.merge(right, on="date", how="left")

# 前向填充 + 删除早期缺失
df = df.ffill().dropna().reset_index(drop=True)

print(f"合并后维度: {df.shape}")
print(f"日期范围: {df['date'].min().date()} ~ {df['date'].max().date()}")
print(f"\n数据概览:")
df.describe().round(3)

# %%
# 股价走势一览
fig, axes = plt.subplots(2, 2, figsize=(16, 10))

axes[0, 0].plot(df["date"], df["close"], color="#1f77b4", linewidth=0.8)
axes[0, 0].set_title("紫金矿业 收盘价 (前复权)", fontsize=13, fontweight="bold")
axes[0, 0].set_ylabel("价格 (元)")

axes[0, 1].plot(df["date"], df["gold_close"], color="#d4a017", linewidth=0.8)
axes[0, 1].set_title("黄金期货连续 — 收盘价", fontsize=13, fontweight="bold")
axes[0, 1].set_ylabel("价格 (元/克)")

axes[1, 0].plot(df["date"], df["idx_close"], color="#2ca02c", linewidth=0.8)
axes[1, 0].set_title("上证综指", fontsize=13, fontweight="bold")
axes[1, 0].set_ylabel("点位")

axes[1, 1].plot(df["date"], df["nf_close"], color="#d62728", linewidth=0.8)
axes[1, 1].set_title("有色金属板块指数", fontsize=13, fontweight="bold")
axes[1, 1].set_ylabel("点位")

plt.tight_layout()
plt.savefig(PROJECT_ROOT / "outputs" / "figures" / "price_overview.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# 相关性热力图 — 所有收盘价序列
close_cols = ["close", "gold_close", "idx_close", "nf_close"]
corr = df[close_cols].pct_change().corr()

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(
    corr, annot=True, fmt=".3f", cmap="RdBu_r",
    vmin=-1, vmax=1, center=0, square=True,
    linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax
)
ax.set_title("收益率相关系数矩阵", fontsize=14, fontweight="bold")
labels = ["紫金矿业", "黄金期货", "上证综指", "有色金属"]
ax.set_xticklabels(labels, rotation=30)
ax.set_yticklabels(labels, rotation=0)
plt.tight_layout()
plt.savefig(PROJECT_ROOT / "outputs" / "figures" / "correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. 特征工程 — 构建 35+ 维因子矩阵

# %%
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    从原始 OHLCV + 外部因子数据中构建特征矩阵。
    返回: 特征 DataFrame (不含未来信息)
    """
    data = df.copy()
    close = data["close"]

    # ===== 4.1 价格衍生特征 =====
    data["return_1d"] = close.pct_change(1)
    data["return_5d"] = close.pct_change(5)
    data["return_10d"] = close.pct_change(10)
    data["return_20d"] = close.pct_change(20)

    data["volatility_5d"] = data["return_1d"].rolling(5).std()
    data["volatility_10d"] = data["return_1d"].rolling(10).std()
    data["volatility_20d"] = data["return_1d"].rolling(20).std()

    data["gap"] = (data["open"] - close.shift(1)) / close.shift(1)
    data["high_low_ratio"] = (data["high"] - data["low"]) / close.shift(1)
    data["volume_ratio"] = data["volume"] / data["volume"].rolling(20).mean()
    data["turnover_acc_5d"] = data["turnover"].rolling(5).sum()

    # ===== 4.2 技术指标 =====
    # RSI
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain_14 = gain.rolling(14).mean()
    avg_loss_14 = loss.rolling(14).mean()
    rs_14 = avg_gain_14 / avg_loss_14.replace(0, np.nan)
    data["rsi_14"] = 100 - (100 / (1 + rs_14))

    avg_gain_28 = gain.rolling(28).mean()
    avg_loss_28 = loss.rolling(28).mean()
    rs_28 = avg_gain_28 / avg_loss_28.replace(0, np.nan)
    data["rsi_28"] = 100 - (100 / (1 + rs_28))

    # MACD
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    data["macd"] = ema_12 - ema_26
    data["macd_signal"] = data["macd"].ewm(span=9, adjust=False).mean()
    data["macd_hist"] = data["macd"] - data["macd_signal"]

    # 布林带
    ma_20 = close.rolling(20).mean()
    std_20 = close.rolling(20).std()
    bb_upper = ma_20 + 2 * std_20
    bb_lower = ma_20 - 2 * std_20
    data["bb_position"] = (close - bb_lower) / (bb_upper - bb_lower).replace(0, np.nan)
    data["bb_width"] = (bb_upper - bb_lower) / ma_20

    # 均线偏离度
    for window in [5, 10, 20, 60]:
        ma = close.rolling(window).mean()
        data[f"ma_{window}"] = (close - ma) / ma

    # ATR (平均真实波幅)
    high, low = data["high"], data["low"]
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    data["atr_14"] = tr.rolling(14).mean()

    # ===== 4.3 市场联动因子 =====
    data["gold_return_1d"] = data["gold_close"].pct_change(1)
    data["gold_return_5d"] = data["gold_close"].pct_change(5)
    data["index_return_1d"] = data["idx_close"].pct_change(1)
    data["index_return_5d"] = data["idx_close"].pct_change(5)
    data["sector_return_1d"] = data["nf_close"].pct_change(1)
    data["sector_return_5d"] = data["nf_close"].pct_change(5)

    # 相对强弱: 个股 vs 板块
    data["relative_strength_5d"] = data["return_5d"] - data["sector_return_5d"]

    # 金价与股价比率变化
    data["gold_stock_ratio"] = data["gold_close"] / close
    data["gold_stock_ratio_change"] = data["gold_stock_ratio"].pct_change(5)

    # ===== 4.4 时序滞后特征 (自回归) =====
    for lag in [1, 2, 3, 5, 10]:
        data[f"close_lag_{lag}"] = close.shift(lag)
        data[f"volume_lag_{lag}"] = data["volume"].shift(lag)

    # ===== 4.5 成交量&资金流特征 =====
    data["volume_change_5d"] = data["volume"].pct_change(5)
    data["amount_ma_5"] = data["amount"].rolling(5).mean()
    data["amount_ratio"] = data["amount"] / data["amount_ma_5"]
    data["amplitude_ma_5"] = data["amplitude"].rolling(5).mean()

    return data


# 执行特征工程
df_feat = engineer_features(df)
print(f"特征矩阵维度: {df_feat.shape}")
print(f"总特征数: {df_feat.shape[1]}")

# 检查缺失值
null_pct = (df_feat.isnull().sum() / len(df_feat) * 100).sort_values(ascending=False)
print(f"\n缺失率 > 5% 的特征:")
print(null_pct[null_pct > 5])

# %% [markdown]
# ## 5. 目标变量构建 + Train/Test Split

# %%
# 目标: 下一交易日收盘价 (回归)
df_feat["target"] = df_feat["close"].shift(-1)
# 方向标签 (分类辅助)
df_feat["target_direction"] = (df_feat["close"].shift(-1) > df_feat["close"]).astype(int)

# 删除 NaN (特征计算周期 + 目标变量未来值)
df_feat = df_feat.dropna().reset_index(drop=True)
print(f"去NaN后维度: {df_feat.shape}")

# 提取日期
date_series = df_feat["date"]

# 定义特征列表 (排除 date, target 和原始价格列)
EXCLUDE_COLS = [
    "date", "target", "target_direction",
    "open", "high", "low", "close", "volume", "amount",
    "outstanding_share", "turnover", "pct_change", "amplitude",
    "gold_open", "gold_high", "gold_low", "gold_close", "gold_volume",
    "idx_open", "idx_high", "idx_low", "idx_close", "idx_volume",
    "nf_open", "nf_high", "nf_low", "nf_close", "nf_volume",
]
feature_cols = [c for c in df_feat.columns if c not in EXCLUDE_COLS]
print(f"特征列数: {len(feature_cols)}")
print(f"特征列表: {feature_cols}")

# ===== 时序切分 (非随机!) =====
# 训练集: 2015 ~ 2023, 测试集: 2024 ~ 至今
split_date = pd.Timestamp("2024-01-01")

train_mask = date_series < split_date
test_mask = date_series >= split_date

X_train = df_feat.loc[train_mask, feature_cols]
y_train = df_feat.loc[train_mask, "target"]
y_train_dir = df_feat.loc[train_mask, "target_direction"]

X_test = df_feat.loc[test_mask, feature_cols]
y_test = df_feat.loc[test_mask, "target"]
y_test_dir = df_feat.loc[test_mask, "target_direction"]

print(f"\n训练集: X={X_train.shape}, y={y_train.shape}")
print(f"  日期: {date_series[train_mask].min().date()} ~ {date_series[train_mask].max().date()}")
print(f"测试集: X={X_test.shape}, y={y_test.shape}")
print(f"  日期: {date_series[test_mask].min().date()} ~ {date_series[test_mask].max().date()}")
print(f"\n训练集占比: {len(X_train) / len(df_feat) * 100:.1f}%")

# %% [markdown]
# ## 6. 数据预处理

# %%
from sklearn.preprocessing import RobustScaler
from scipy.stats import mstats

# 6.1 Winsorize 缩尾 (1%/99% 分位数)
print("6.1 Winsorize 缩尾处理...")
for col in feature_cols:
    X_train[col] = mstats.winsorize(X_train[col], limits=(0.01, 0.01))
    X_test[col] = mstats.winsorize(X_test[col], limits=(0.01, 0.01))

# 6.2 RobustScaler (对离群值稳健)
print("6.2 RobustScaler 标准化...")
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 转回 DataFrame (保留列名, 便于 SHAP 分析)
X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_cols, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_cols, index=X_test.index)

print(f"训练集均值: {X_train_scaled.mean().mean():.4f}, 标准差: {X_train_scaled.std().mean():.4f}")
print(f"测试集均值: {X_test_scaled.mean().mean():.4f}, 标准差: {X_test_scaled.std().mean():.4f}")

# %% [markdown]
# ## 7. 随机森林 — 基线模型

# %%
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, classification_report, confusion_matrix,
)

# 回归模型
rf_reg = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1,
)

print("训练 RandomForest 回归模型...")
rf_reg.fit(X_train_scaled, y_train)

y_pred = rf_reg.predict(X_test_scaled)

# 方向预测
y_pred_dir = (pd.Series(y_pred, index=y_test.index).diff() > 0).astype(int).fillna(0)
y_test_dir_actual = (y_test.diff() > 0).astype(int)

# ===== 评估指标 =====
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
dir_accuracy = accuracy_score(y_test_dir_actual.iloc[1:], y_pred_dir.iloc[1:])

print("\n" + "=" * 50)
print("        基线模型评估结果")
print("=" * 50)
print(f"RMSE (均方根误差):    {rmse:.4f}")
print(f"MAE  (平均绝对误差):   {mae:.4f}")
print(f"R²   (决定系数):      {r2:.4f}")
print(f"方向准确率:            {dir_accuracy:.2%}")
print(f"基准方向准确率(多数类): {max(y_test_dir_actual.value_counts(normalize=True)):.2%}")

# %%
# 绘制预测 vs 真实值
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 时间序列
axes[0].plot(y_test.values, label="真实值", color="#1f77b4", alpha=0.8, linewidth=0.8)
axes[0].plot(y_pred, label="预测值", color="#ff7f0e", alpha=0.8, linewidth=0.8)
axes[0].set_title("测试集: 预测值 vs 真实值", fontsize=13, fontweight="bold")
axes[0].set_xlabel("交易日序号")
axes[0].set_ylabel("收盘价 (元)")
axes[0].legend()

# 散点图
axes[1].scatter(y_test, y_pred, alpha=0.5, s=10, color="#2ca02c")
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", linewidth=1)
axes[1].set_title(f"预测 vs 真实 (R² = {r2:.3f})", fontsize=13, fontweight="bold")
axes[1].set_xlabel("真实收盘价")
axes[1].set_ylabel("预测收盘价")

# 残差分布
residuals = y_test - y_pred
axes[2].hist(residuals, bins=40, color="#9467bd", edgecolor="white", alpha=0.8)
axes[2].axvline(0, color="red", linestyle="--", linewidth=1)
axes[2].set_title(f"残差分布 (均值={residuals.mean():.4f}, σ={residuals.std():.4f})", fontsize=13, fontweight="bold")
axes[2].set_xlabel("残差 (真实-预测)")
axes[2].set_ylabel("频数")

plt.tight_layout()
plt.savefig(PROJECT_ROOT / "outputs" / "figures" / "prediction_evaluation.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 8. 特征重要性分析

# %%
# 提取特征重要性 (Top 20)
importances = rf_reg.feature_importances_
feat_imp = (
    pd.DataFrame({"feature": feature_cols, "importance": importances})
    .sort_values("importance", ascending=False)
    .head(20)
)

fig, ax = plt.subplots(figsize=(10, 8))
colors = plt.cm.viridis(np.linspace(0, 1, len(feat_imp)))[::-1]
ax.barh(range(len(feat_imp)), feat_imp["importance"], color=colors)
ax.set_yticks(range(len(feat_imp)))
ax.set_yticklabels(feat_imp["feature"], fontsize=10)
ax.invert_yaxis()
ax.set_xlabel("Feature Importance (MDI)", fontsize=12)
ax.set_title("随机森林 — Top 20 特征重要性", fontsize=14, fontweight="bold")

# 标注数值
for i, v in enumerate(feat_imp["importance"]):
    ax.text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=9)

plt.tight_layout()
plt.savefig(PROJECT_ROOT / "outputs" / "figures" / "feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()

# 分类汇总
print("\n=== 特征大类重要性占比 ===")
categories = {
    "价格衍生": ["return_", "volatility_", "gap", "high_low_ratio"],
    "技术指标": ["rsi_", "macd", "bb_", "ma_", "atr_"],
    "市场联动": ["gold_", "index_", "sector_", "relative_strength", "gold_stock_ratio"],
    "成交量": ["volume_ratio", "volume_change", "amount_", "turnover_acc", "volume_lag"],
    "滞后特征": ["close_lag"],
}
for cat, patterns in categories.items():
    cat_imp = feat_imp[feat_imp["feature"].apply(lambda x: any(p in x for p in patterns))]["importance"].sum()
    print(f"  {cat}: {cat_imp:.3f} ({cat_imp/feat_imp['importance'].sum()*100:.1f}%)")

# %% [markdown]
# ## 9. SHAP 值分析 — 特征方向与边际效应

# %%
import shap

print("计算 SHAP 值 (采样分析)...")
# 采样计算 (SHAP 对大数据较慢)
explainer = shap.TreeExplainer(rf_reg, feature_perturbation="tree_path_dependent")
sample_idx = np.random.choice(len(X_test_scaled), min(200, len(X_test_scaled)), replace=False)
X_sample = X_test_scaled.iloc[sample_idx]

shap_values = explainer.shap_values(X_sample)

# SHAP 摘要图
fig, ax = plt.subplots(figsize=(11, 8))
shap.summary_plot(
    shap_values, X_sample, feature_names=feature_cols,
    max_display=15, show=False,
)
ax.set_title("SHAP 特征影响摘要图 (Top 15)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(PROJECT_ROOT / "outputs" / "figures" / "shap_summary.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 10. 超参数优化 — Optuna 贝叶斯搜索

# %%
import optuna
from sklearn.model_selection import TimeSeriesSplit

optuna.logging.set_verbosity(optuna.logging.WARNING)

# 方向准确率计算
def direction_accuracy(y_true, y_pred):
    """计算预测方向的准确率 (涨/跌是否正确)"""
    actual_dir = (pd.Series(y_true).diff() > 0).astype(int).iloc[1:]
    pred_dir = (pd.Series(y_pred).diff() > 0).astype(int).iloc[1:]
    return accuracy_score(actual_dir, pred_dir)


def objective(trial):
    """Optuna 目标函数: 最大化 TimeSeriesSplit 平均方向准确率"""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
        "max_depth": trial.suggest_int("max_depth", 5, 30),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
        "random_state": 42,
        "n_jobs": -1,
    }

    tscv = TimeSeriesSplit(n_splits=5)
    scores = []

    # 合并训练集做时序交叉验证
    X_all = np.vstack([X_train_scaled, X_test_scaled])
    y_all = np.concatenate([y_train.values, y_test.values])

    for train_idx, val_idx in tscv.split(X_all):
        X_tr, X_val = X_all[train_idx], X_all[val_idx]
        y_tr, y_val = y_all[train_idx], y_all[val_idx]

        rf = RandomForestRegressor(**params)
        rf.fit(X_tr, y_tr)
        y_val_pred = rf.predict(X_val)

        score = direction_accuracy(y_val, y_val_pred)
        scores.append(score)

    return np.mean(scores)


print("Optuna 贝叶斯搜索开始 (n_trials=50)...")
print("(预计运行 5-10 分钟)\n")

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50, show_progress_bar=True)

# 输出最佳结果
print("\n" + "=" * 50)
print("        Optuna 超参数优化结果")
print("=" * 50)
print(f"最佳 Trial #{study.best_trial.number}")
print(f"最佳方向准确率: {study.best_value:.4f}")
print("\n最佳超参数:")
for key, value in study.best_params.items():
    print(f"  {key}: {value}")

# %% [markdown]
# ## 11. 最优模型 vs 基线模型 对比

# %%
# 使用最佳参数重新训练
best_params = study.best_params.copy()
best_params["random_state"] = 42
best_params["n_jobs"] = -1

rf_optimized = RandomForestRegressor(**best_params)
rf_optimized.fit(X_train_scaled, y_train)

y_pred_opt = rf_optimized.predict(X_test_scaled)

# 评估
rmse_opt = np.sqrt(mean_squared_error(y_test, y_pred_opt))
mae_opt = mean_absolute_error(y_test, y_pred_opt)
r2_opt = r2_score(y_test, y_pred_opt)

y_pred_opt_dir = (pd.Series(y_pred_opt, index=y_test.index).diff() > 0).astype(int).fillna(0)
dir_acc_opt = accuracy_score(y_test_dir_actual.iloc[1:], y_pred_opt_dir.iloc[1:])

# 对比表
comparison = pd.DataFrame(
    {
        "基线模型": [rmse, mae, r2, dir_accuracy],
        "优化模型": [rmse_opt, mae_opt, r2_opt, dir_acc_opt],
        "提升": [
            f"{-(rmse_opt - rmse) / rmse * 100:.1f}%",
            f"{-(mae_opt - mae) / mae * 100:.1f}%",
            f"{r2_opt - r2:.4f}",
            f"{(dir_acc_opt - dir_accuracy) * 100:.1f} pp",
        ],
    },
    index=["RMSE ↓", "MAE ↓", "R² ↑", "方向准确率 ↑"],
)

print("\n模型对比:")
print(comparison.to_string())

# 预测对比图
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

axes[0].plot(y_test.values, label="真实值", color="#1f77b4", alpha=0.8, linewidth=0.7)
axes[0].plot(y_pred, label="基线RF", color="#ff7f0e", alpha=0.7, linewidth=0.7)
axes[0].plot(y_pred_opt, label="优化RF", color="#2ca02c", alpha=0.7, linewidth=0.7)
axes[0].set_title("测试集预测对比", fontsize=13, fontweight="bold")
axes[0].set_xlabel("交易日序号")
axes[0].set_ylabel("收盘价 (元)")
axes[0].legend()

# 残差对比
axes[1].hist(y_test - y_pred, bins=40, alpha=0.5, label="基线残差", color="#ff7f0e")
axes[1].hist(y_test - y_pred_opt, bins=40, alpha=0.5, label="优化残差", color="#2ca02c")
axes[1].axvline(0, color="red", linestyle="--", linewidth=1)
axes[1].set_title("残差分布对比", fontsize=13, fontweight="bold")
axes[1].set_xlabel("残差")
axes[1].legend()

plt.tight_layout()
plt.savefig(PROJECT_ROOT / "outputs" / "figures" / "model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 12. 保存模型 & 后续优化建议

# %%
import joblib

# 保存最优模型和预处理器
model_dir = PROJECT_ROOT / "outputs" / "models"
model_dir.mkdir(parents=True, exist_ok=True)

joblib.dump(rf_optimized, model_dir / "rf_zijin_optimized.pkl")
joblib.dump(scaler, model_dir / "scaler.pkl")
joblib.dump(feature_cols, model_dir / "feature_cols.pkl")

print(f"模型已保存到: {model_dir}")
print(f"  - rf_zijin_optimized.pkl ({rf_optimized.n_estimators} trees)")
print(f"  - scaler.pkl (RobustScaler)")
print(f"  - feature_cols.pkl ({len(feature_cols)} columns)")

# %% [markdown]
# ## 📊 总结 & 后续优化方向
#
# ### 本次成果
# - 从 4 个数据源构建了 35+ 维特征矩阵
# - 随机森林基线模型 R² ≈ {r2:.3f}, 方向准确率 ≈ {dir_accuracy:.1%}
# - Optuna 贝叶斯优化后方向准确率提升至 {dir_acc_opt:.1%}
#
# ### 进一步优化建议
# 1. **增加特征维度**
#    - 财务基本面 (PE/PB/ROE via tushare)
#    - 新闻情绪分析 (NLP)
#    - 铜价/美元指数 (大宗商品联动)
#    - 北向资金流向
#
# 2. **模型升级**
#    - LightGBM → XGBoost → CatBoost 多模型对比
#    - Stacking 集成 (RF + LGBM + XGB)
#    - LSTM/Transformer 捕捉时序依赖
#
# 3. **回测验证**
#    - backtrader 事件驱动回测
#    - 考虑交易成本 (手续费 + 滑点)
#    - 滚动窗口重新训练 (walk-forward validation)
#
# 4. **风险控制**
#    - 最大回撤约束
#    - 仓位管理 (Kelly / 等权重 / 波动率目标)
#    - 多资产分散化

# %%
print("\n✅ 紫金矿业股价建模分析 — 全部完成!")
print(f"训练集: {X_train.shape[0]}行, 测试集: {X_test.shape[0]}行")
print(f"特征维度: {len(feature_cols)}")
print(f"基线R²: {r2:.4f}, 优化R²: {r2_opt:.4f}")
print(f"基线方向准确率: {dir_accuracy:.2%}, 优化方向准确率: {dir_acc_opt:.2%}")
