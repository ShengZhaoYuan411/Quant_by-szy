#!/usr/bin/env python3
"""
任务1.3 数据探索 — 用眼睛看数据
================================
① 板块等权指数 vs 沪深300 (归一化 2016-01-04=100)
② "没动"三态标记(20日滚动窗口): 滞涨/抗跌/活跃
③ 个股日收益率分布: 直方图 + Q-Q图
输出: data/computer_software/exploration_20260804/*.png
"""
import os, sys
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "exploration_20260804")
os.makedirs(OUT, exist_ok=True)

df = pd.read_parquet(os.path.join(BASE, "daily_20260804.parquet"))
bench = pd.read_parquet(os.path.join(os.path.dirname(BASE), "benchmark", "hs300_000300.parquet"))

# 日收益率
df["ret"] = df.groupby("stock_code")["close"].pct_change()
bench["ret"] = bench["close"].pct_change()

# ============ ① 板块等权指数 ============
print("[1] 构建板块等权指数...")
ret_pivot = df.pivot_table(index="trade_date", columns="stock_code", values="ret")
sec_ret = ret_pivot.mean(axis=1)           # 当日等权收益(仅上市股票)
sec_idx = (1 + sec_ret).cumprod() * 100    # 起点 100
sec_idx = sec_idx.rename("板块等权指数")

b = bench.set_index("trade_date")[["close", "ret"]]
bench_idx = (1 + b["ret"]).cumprod() * 100
bench_idx = b["close"] / b["close"].iloc[0] * 100

common = sec_idx.index.intersection(bench_idx.index)
fig, ax = plt.subplots(2, 1, figsize=(14, 9), sharex=True,
                       gridspec_kw={"height_ratios": [3, 1]})
ax[0].plot(common, sec_idx.loc[common], label="软件开发板块(130只等权)", color="#e67e22", lw=1.5)
ax[0].plot(common, bench_idx.loc[common], label="沪深300", color="#2c3e50", lw=1.5)
ax[0].set_title("软件开发板块等权指数 vs 沪深300 (2016-01-04 = 100)", fontsize=14)
ax[0].legend(); ax[0].grid(alpha=0.3)

excess = sec_idx.loc[common] / bench_idx.loc[common] * 100
ax[1].plot(common, excess, color="#8e44ad", lw=1)
ax[1].axhline(100, color="gray", ls="--", lw=0.8)
ax[1].fill_between(common, 100, excess, where=(excess >= 100), color="#27ae60", alpha=0.3)
ax[1].fill_between(common, 100, excess, where=(excess < 100), color="#e74c3c", alpha=0.3)
ax[1].set_title("相对强弱 (板块/沪深300 × 100, >100 跑赢)")
ax[1].grid(alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(OUT, "01_板块vs沪深300.png"), dpi=130)
print("  ✓ 01_板块vs沪深300.png")

# ============ ② "没动"三态标记 ============
print("[2] '没动'状态标记(20日滚动窗口)...")
W = 20
r_sec = sec_idx.pct_change(W)
r_b = bench_idx.pct_change(W)
ex = (r_sec - r_b) * 100   # 超额(百分点)

# 状态定义(可调阈值, 请导师校正):
#   活跃: 超额 >= +3%
#   滞涨: 大盘涨>=+2% 且 超额 <= -2%  (大盘在涨, 板块掉队)
#   抗跌: 大盘跌<=-2% 且 超额 >= +2%  (大盘在跌, 板块扛住)
#   其他: 中性
state = pd.Series("中性", index=ex.index)
state[(ex >= 3.0)] = "活跃"
state[(r_b >= 0.02) & (ex <= -2.0)] = "滞涨"
state[(r_b <= -0.02) & (ex >= 2.0)] = "抗跌"
print(f"  状态占比: {state.value_counts(normalize=True).round(3).to_dict()}")

colors = {"活跃": "#e74c3c", "滞涨": "#f39c12", "抗跌": "#27ae60", "中性": "#bdc3c7"}
fig, ax = plt.subplots(2, 1, figsize=(14, 9), sharex=True,
                       gridspec_kw={"height_ratios": [2.5, 1]})
ax[0].plot(common, sec_idx.loc[common], color="#34495e", lw=1.2, label="板块等权指数")
ax[0].plot(common, bench_idx.loc[common], color="#95a5a6", lw=1.0, label="沪深300")
ax[0].set_title(f"板块 vs 沪深300 与'没动'状态 ({W}日滚动窗口)", fontsize=14)
ax[0].legend(); ax[0].grid(alpha=0.3)

for s, c in colors.items():
    m = state.loc[common] == s
    ax[1].scatter(common[m], np.ones(m.sum()), c=c, s=8, label=s, marker="s")
ax[1].set_yticks([])
ax[1].set_ylim(0.8, 1.2)
ax[1].set_title("状态: 红=活跃 橙=滞涨 绿=抗跌 灰=中性")
ax[1].legend(loc="upper left", ncol=4, fontsize=9)
plt.tight_layout()
fig.savefig(os.path.join(OUT, "02_没动状态时序.png"), dpi=130)
print("  ✓ 02_没动状态时序.png")

# ============ ③ 收益率分布 ============
print("[3] 收益率分布...")
rets = df["ret"].dropna()
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
# 3a: 全板块合并直方图
ax = axes[0, 0]
ax.hist(rets * 100, bins=150, density=True, color="#3498db", alpha=0.7)
xs = np.linspace(rets.min() * 100, rets.max() * 100, 300)
ax.plot(xs, stats.norm.pdf(xs, rets.mean() * 100, rets.std() * 100), "r-", lw=1.5, label="正态拟合")
ax.set_title(f"全板块日收益率分布 (n={len(rets):,}, 均值={rets.mean()*100:.3f}%, 标准差={rets.std()*100:.2f}%)")
ax.set_xlabel("日收益率 %"); ax.legend()
# 3a 放大看主体
ax = axes[1, 0]
body = rets[(rets.abs() < 0.11)] * 100
ax.hist(body, bins=120, density=True, color="#3498db", alpha=0.7)
xs = np.linspace(body.min(), body.max(), 300)
ax.plot(xs, stats.norm.pdf(xs, body.mean(), body.std()), "r-", lw=1.5, label="正态拟合")
ax.set_title("放大: ±11% 以内主体 (肥尾在两端被截断)")
ax.set_xlabel("日收益率 %"); ax.legend()
# 3b: Q-Q 图
ax = axes[0, 1]
stats.probplot(rets.sample(min(50000, len(rets)), random_state=42), dist="norm", plot=ax)
ax.set_title("Q-Q 图: 全板块日收益率 vs 正态 (50k 样本)")
# 3c: 代表个股 Q-Q(科大讯飞 002230)
ax = axes[1, 1]
zj = df[df["stock_code"] == "002230"]["ret"].dropna()
stats.probplot(zj, dist="norm", plot=ax)
ax.set_title(f"Q-Q 图: 科大讯飞(002230) 日收益率 (n={len(zj)})")
plt.tight_layout()
fig.savefig(os.path.join(OUT, "03_收益率分布.png"), dpi=130)
print("  ✓ 03_收益率分布.png")

# 统计指标
kurt = stats.kurtosis(rets, fisher=True)
print(f"  全板块收益率: 偏度={stats.skew(rets):.3f} 峰度(超额)={kurt:.1f} (正态=0)")
print(f"  肥尾证据: 极端日(|ret|>5%) 占 {100*(rets.abs()>0.05).mean():.3f}%")
print(f"  图已保存至 {OUT}")
