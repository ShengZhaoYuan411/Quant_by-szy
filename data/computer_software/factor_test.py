#!/usr/bin/env python3
"""
M2-2.2 因子检验 — 第一批: 长窗口 Q1-Q6 + F1-F2
================================================
- 月度调仓(每月第一个交易日), 持有 20 日
- Spearman Rank IC + 5分位分组回测(等权, 单边成本千三)
- 因子处理: 非对称winsorize(0.01/0.05) → 截面rank[0,1] → 市值中性化(OLS残差)
- 流通市值代理: close × volume / turnover_rate
"""
import os, sys, json
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.stats as stats

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "factor_results")
os.makedirs(OUT, exist_ok=True)

# ── 参数 ──
HOLD = 20
COST = 0.003
LONG_WIN = ("2016-01-01", "2026-06-30")
MIN_LIST_DAYS = 60   # 最小上市天数过滤

# ── 加载数据 ──
df = pd.read_parquet(os.path.join(BASE, "daily_20260804.parquet"))
df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
df["ret"] = df.groupby("stock_code")["close"].pct_change()
df["list_days"] = df.groupby("stock_code").cumcount() + 1
# 流通市值代理: close × volume / turnover_rate
df["mktcap"] = df["close"] * df["volume"] / df["turnover_rate"].replace(0, np.nan)
df = df[(df["trade_date"] >= LONG_WIN[0]) & (df["trade_date"] <= LONG_WIN[1])]

# 板块等权 20 日收益(用于 Q6)
sector_ret = df.groupby("trade_date")["ret"].mean()
df = df.merge(sector_ret.rename("sector_ret"), on="trade_date", how="left")

# ── 因子计算(逐股) ──
def compute_factors(g):
    g = g.sort_values("trade_date")
    out = pd.DataFrame({"trade_date": g["trade_date"]})
    out["Q1_mom"] = g["close"] / g["close"].shift(20) - 1
    out["Q2_rev"] = -(g["close"] / g["close"].shift(20) - 1)
    out["Q3_vol"] = np.log1p(g["ret"].rolling(20).std())
    out["Q4_turn"] = g["turnover_rate"].rolling(20).mean()
    pc = g["close"] / g["close"].shift(20) - 1
    vc = g["volume"].rolling(5).mean() / g["volume"].shift(20).rolling(5).mean() - 1
    out["Q5_div"] = pc.rank() - vc.rank()
    out["Q6_rs"] = (g["close"] / g["close"].shift(20) - 1) - g["sector_ret"].rolling(20).mean()
    out["fwd_ret"] = g["close"].shift(-HOLD) / g["close"] - 1
    out["mktcap"] = g["mktcap"]
    return out

facts = df.groupby("stock_code").apply(compute_factors, include_groups=False).reset_index()
facts = facts[facts["list_days"].gt(0)] if "list_days" in facts.columns else facts
# 上市天数过滤
lst = df[["stock_code", "trade_date", "list_days"]]
facts = facts.merge(lst, on=["stock_code", "trade_date"], how="left")
facts = facts[facts["list_days"] >= MIN_LIST_DAYS]

FACTORS = {
    "Q1_mom": ("20日动量", False),   # 高动量优先: 做多高值端
    "Q2_rev": ("20日反转", False),   # 值=-ret, 值大=跌多, 做多高值端
    "Q3_vol": ("20日波动率", True),  # 低波优先: 做多低值端
    "Q4_turn": ("20日换手率", True), # 低换手优先: 做多低值端
    "Q5_div": ("量价背离", False),   # 方向待验证, IC负则翻转(报告注明)
    "Q6_rs": ("相对强弱", False),    # 强者优先
}

# ── 月度调仓日(每月第一个交易日) ──
all_dates = sorted(df["trade_date"].unique())
cal = pd.DataFrame({"trade_date": all_dates})
cal["ym"] = cal["trade_date"].dt.to_period("M")
rebal = cal.groupby("ym")["trade_date"].first().reset_index(drop=True)
rebal = rebal[(rebal >= LONG_WIN[0]) & (rebal <= LONG_WIN[1])]
print(f"调仓日: {len(rebal)} 个 (月度, {rebal.iloc[0].date()} ~ {rebal.iloc[-1].date()})")

def neutralize(fv, mc):
    """市值中性化: 因子对 log(市值) OLS 残差"""
    mask = fv.notna() & mc.notna() & (mc > 0) & np.isfinite(fv)
    f = fv[mask].values; m = np.log(mc[mask]).values
    if len(f) < 5: return fv
    X = np.column_stack([np.ones_like(m), m])
    beta, *_ = np.linalg.lstsq(X, f, rcond=None)
    resid = pd.Series(np.nan, index=fv.index)
    resid.loc[mask] = f - X @ beta
    return resid

def process_factor(fv, mc, flip=False):
    """winsorize(0.01/0.05) → 截面rank[0,1] → 市值中性化 → 再rank
    flip=True 表示做多低值端(低波/低换手优先)"""
    lo, hi = fv.quantile(0.01), fv.quantile(0.95)
    clipped = fv.clip(lo, hi)
    ranked = clipped.rank(pct=True)
    if flip:
        ranked = 1 - ranked  # 做多低值端
    neut = neutralize(ranked, mc)
    return neut.rank(pct=True)

# ── 主循环 ──
ic_series = {k: [] for k in FACTORS}
ic_dates = []
group_returns = {k: pd.DataFrame() for k in FACTORS}  # 每期 5 组收益

for t in rebal:
    fv_t = facts[facts["trade_date"] == t]
    if len(fv_t) < 30: continue
    fwd = fv_t.set_index("stock_code")["fwd_ret"]
    mc = fv_t.set_index("stock_code")["mktcap"]
    ic_dates.append(t)
    for k in FACTORS:
        name, flip = FACTORS[k]
        raw = fv_t.set_index("stock_code")[k]
        score = process_factor(raw, mc, flip=flip)
        # IC
        valid = pd.concat([score.rename("s"), fwd.rename("f")], axis=1).dropna()
        if len(valid) >= 15:
            ic, _ = stats.spearmanr(valid["s"], valid["f"])
        else:
            ic = np.nan
        ic_series[k].append(ic)
        # 5分位
        q = pd.qcut(score.rank(method="first"), 5, labels=[1,2,3,4,5], duplicates="drop")
        grp = pd.DataFrame({"score": score, "fwd": fwd, "q": q}).dropna()
        if len(grp) >= 20:
            gmean = grp.groupby("q")["fwd"].mean()
            gmean.index = [f"G{i}" for i in range(1, 6)]
            group_returns[k][str(t.date())] = gmean

# ── 结果汇总 ──
ic_df = pd.DataFrame(ic_series, index=ic_dates)
stats_rows = []
for k, (name, flip) in FACTORS.items():
    s = ic_df[k].dropna()
    n = len(s)
    ic_mean = s.mean(); ic_std = s.std(ddof=1)
    icir = ic_mean / ic_std if ic_std > 0 else np.nan
    tval = ic_mean / ic_std * np.sqrt(n) if ic_std > 0 else np.nan
    pos = (s > 0).mean()
    stats_rows.append({"因子": k, "名称": name, "IC均值": round(ic_mean,4), "IC标准差": round(ic_std,4),
                       "ICIR": round(icir,3), "t值": round(tval,3), "正IC占比": round(pos,3), "样本数": n,
                       "方向": "低值端" if flip else "高值端"})
stat_tbl = pd.DataFrame(stats_rows)
stat_tbl.to_csv(os.path.join(OUT, "ic_stats_long.csv"), index=False, encoding="utf-8-sig")
print("\n=== IC 统计表(长窗口 2016-2026) ===")
print(stat_tbl.to_string(index=False))

# ── 图1: IC 时间序列 ──
fig, axes = plt.subplots(3, 2, figsize=(15, 11))
for ax, (k, name) in zip(axes.flat, FACTORS.items()):
    s = ic_df[k].dropna()
    ax.plot(s.index, s.values, lw=0.8, color="#2c3e50")
    ax.axhline(0, color="gray", ls="--", lw=0.7)
    ax.axhline(s.mean(), color="#e74c3c", ls="-.", lw=1)
    ax.set_title(f"{name} ({k}) | IC均值={s.mean():.3f} ICIR={s.mean()/s.std(ddof=1):.2f}")
    ax.grid(alpha=0.3)
fig.suptitle("IC 时间序列 — 长窗口(2016-2026) 月度调仓", fontsize=14)
plt.tight_layout()
fig.savefig(os.path.join(OUT, "ic_timeseries_long.png"), dpi=120)
print("\n已保存 ic_timeseries_long.png")

# ── 图2: 5分位累计收益 + 多空 ──
fig, axes = plt.subplots(3, 2, figsize=(15, 13))
for ax, (k, name) in zip(axes.flat, FACTORS.items()):
    gr = group_returns[k]
    if gr.empty: continue
    gr = gr.T.sort_index()
    dates = pd.to_datetime(gr.index)
    cum = (1 + gr).cumprod()
    for gi in range(1, 6):
        ax.plot(dates, cum[f"G{gi}"], lw=1.2, label=f"G{gi}")
    ls = (1 + (gr["G5"] - gr["G1"]) - COST).cumprod()  # 多空减成本
    ax.plot(dates, ls, lw=2, color="#e74c3c", label="多空G5-G1(扣成本)")
    ax.axhline(1.0, color="gray", ls="--", lw=0.7)
    ax.set_title(f"{name} ({k})")
    ax.legend(fontsize=7, ncol=3)
    ax.grid(alpha=0.3)
fig.suptitle("5分位累计收益 — 长窗口(等权, 单边成本千三)", fontsize=14)
plt.tight_layout()
fig.savefig(os.path.join(OUT, "quintile_long.png"), dpi=120)
print("已保存 quintile_long.png")

# ── 最终多空统计 ──
print("\n=== 多空(G5-G1, 扣成本)年化与夏普 ===")
for k, (name, flip) in FACTORS.items():
    gr = group_returns[k]
    if gr.empty: continue
    gr = gr.T.sort_index()
    seq = (1 + gr["G5"] - gr["G1"] - COST).dropna()
    total = seq.prod() - 1
    years = len(seq) / 12
    ann = (seq.prod()) ** (1/years) - 1 if years > 0 and seq.prod() > 0 else np.nan
    m = seq.mean() - 1
    sd = seq.std(ddof=1)
    sharpe = m / sd * np.sqrt(12) if sd > 0 else np.nan
    print(f"  {k:8s} {name}: 累计={total*100:+.1f}% 年化={ann*100:+.1f}% 月均={m*100:+.2f}% 月std={sd*100:.2f}% 夏普={sharpe:.2f}")
