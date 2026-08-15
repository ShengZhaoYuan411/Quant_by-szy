#!/usr/bin/env python3
"""
v8 ETF AI 信号 — M2:Python 研究侧接入 v8 数据
==============================================
策划书:`指引计划/v8模型接入优化策划书.md` §3.3 / §5 M2

管道
    daily_bar(etf.db) → _load_and_align → v5.6 长线特征
                      → _classify_market_regime → etf_ai_signal

复用而非复制
    `模型/v5.6.0_长线特征/strategy.py` 的 `_build_longterm_features` 与
    `_classify_market_regime` 用 importlib 按文件路径导入(目录名含 '.' 和中文,
    不是合法模块名),v5.6 源码零改动 —— 符合 AGENTS.md「`模型/` 冻结区只读复用」。

无前视保证(AGENTS.md 铁律 §五.1 / §五.4)
    1. 只用 `_build_longterm_features`:其全部特征都是 rolling(N) 窗口
       (= 当前行 + 过去 N-1 行),`corr_avg` 取 c[d-21:d](截止 d-1),
       `breadth_20d` 比 close[d] 与 close[d-20],均为「T 日收盘后可算」的量。
    2. **不用** `_build_lgb_features`:它含 `future_ret`(未来 20 日收益)与
       全样本波动率均值 `mean_v20`,两者都是前视量,只能用于训练期打标,
       不能进日频信号。
    3. regime 逐日调用 `_classify_market_regime(..., day=d)`,天然 point-in-time /
       expanding window,不存在随机交叉验证。
    4. 特征未成熟(NaN)的早期交易日整行跳过,不填充、不外推(短历史不填充纪律)。

两套 universe
    etf   — 4 只 ETF,`breadth` 为 4 只口径,供 Rust 第 4 关读取(策划书 §3.2)。
    index — 8 只宽基指数,`breadth` 为 8 只口径,作为大盘状态参照。
    两者独立对齐、独立落表,互不污染(交集对齐后日期范围不同)。

regime 口径
    `regime`  列 = 单标的自身状态(以 `indices=[code]` 调用,用该标的自己的
                  ma_align / trend_consistency / dev_ma250)—— Rust
                  `ai::regime_for` 按 ts_code 取最新行,故必须逐标的判定
                  (黄金 518880 与科创 588000 的状态本就不同)。
    `factors.market_regime` = 全 universe 平均状态,仅作解释/调试。

用法
    env -u PYTHONPATH -u VIRTUAL_ENV python3.14 模型/v8_etf_signal/etf_signal_model.py
    ... --universe etf     # 只跑 4 只 ETF(默认 both)
    ... --dry-run          # 只计算不落库
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.dirname(HERE)                 # ~/Projects/Quant/模型
QUANT_ROOT = os.path.dirname(MODEL_DIR)           # ~/Projects/Quant
ETF_DATA_DIR = os.path.join(QUANT_ROOT, "data", "etf_strategy")
V56_STRATEGY = os.path.join(MODEL_DIR, "v5.6.0_长线特征", "strategy.py")

# 复用 ETF 数据层的连接入口(统一 PRAGMA,禁止裸开 sqlite3.connect)
sys.path.insert(0, ETF_DATA_DIR)
from init_db import DB_PATH, connect  # noqa: E402

# ── universe 定义 ──
UNIVERSES = {
    # 策划书 §3.3 的 4 只 ETF,与 data/etf_strategy/daily_pull_etf.py 的 SYMBOLS 一致
    "etf": ("sh510300", "sh518880", "sh588000", "sz159915"),
    # 8 只宽基指数(v6 基线数据,数据/*.csv 已 migrate 进 daily_bar)
    "index": ("cybz", "hs300", "sh_cz", "sz50", "sz_cz", "zz1000", "zz500", "zz_qz"),
}

MIN_BARS = 500      # 与 v5.6 _load_and_align 一致:历史不足 500 根的标的不入池
WARMUP = 250        # dev_ma250 / breadth_20d 成熟所需交易日;前 250 日不出信号

# `_classify_market_regime` + ai_score 实际消费的特征,缺一不可(缺则跳过该行)
REQUIRED_FEATURES = ("ma_align", "trend_consistency", "dev_ma250", "pct_500d")
# 落进 factors JSON 的全部单标的特征
PER_IDX_FEATURES = ("dev_ma60", "dev_ma120", "dev_ma250",
                    "ma_align", "pct_500d", "trend_consistency")

DDL = """
CREATE TABLE IF NOT EXISTS etf_ai_signal (
    ts_code    TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    regime     TEXT NOT NULL,   -- 'bull' | 'bear' | 'neutral'
    ai_score   REAL,            -- 模型打分(状态置信度), 可空
    factors    TEXT,            -- JSON: 各因子值(调试/可解释用)
    model_ver  TEXT,            -- 如 'v5.6+etf'
    PRIMARY KEY (ts_code, trade_date)
)
"""

UPSERT = """
INSERT INTO etf_ai_signal (ts_code, trade_date, regime, ai_score, factors, model_ver)
VALUES (?, ?, ?, ?, ?, ?)
ON CONFLICT(ts_code, trade_date) DO UPDATE SET
    regime    = excluded.regime,
    ai_score  = excluded.ai_score,
    factors   = excluded.factors,
    model_ver = excluded.model_ver
"""

_V56_CACHE = None


def load_v56():
    """按文件路径导入 v5.6 strategy.py(目录名 'v5.6.0_长线特征' 不是合法模块名)。

    延迟 + 缓存:v5.6 顶层 import torch / lightgbm 较慢,只在真正要算特征时付这个成本。
    """
    global _V56_CACHE
    if _V56_CACHE is None:
        if not os.path.exists(V56_STRATEGY):
            raise FileNotFoundError(f"未找到 v5.6 策略源码: {V56_STRATEGY}")
        spec = importlib.util.spec_from_file_location("v56_strategy", V56_STRATEGY)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _V56_CACHE = mod
    return _V56_CACHE


# ==================== 1. 数据加载(v5.6 的 _load_and_align 改读 SQLite) ====================

def _load_and_align(conn, codes):
    """daily_bar → dict {ts_code: DataFrame(date 索引 + OHLCV 列)}

    对齐逻辑与 v5.6 `_load_and_align` 等价,只把数据源从 CSV 目录换成 etf.db
    (策划书 §3.3):取各标的交易日**交集**,再 ffill().dropna()。

    交集对齐不引入前视:成员名单与交易日历都是事前已知量,单日特征仍只看过去。
    """
    price_dfs = {}
    for code in codes:
        df = pd.read_sql_query(
            "SELECT trade_date, open, high, low, close, volume "
            "FROM daily_bar WHERE ts_code = ? ORDER BY trade_date",
            conn, params=(code,),
        )
        if df.empty:
            print(f"[load] ⚠ {code} 无 daily_bar 数据, 跳过", file=sys.stderr)
            continue
        df["date"] = pd.to_datetime(df["trade_date"])
        df = df.drop(columns=["trade_date"]).dropna(subset=["close"])
        if len(df) < MIN_BARS:
            print(f"[load] ⚠ {code} 仅 {len(df)} 根 K 线 (< {MIN_BARS}), 跳过",
                  file=sys.stderr)
            continue
        price_dfs[code] = df.set_index("date")[["open", "high", "low", "close", "volume"]]

    if not price_dfs:
        return {}

    kept = [c for c in codes if c in price_dfs]
    common_idx = price_dfs[kept[0]].index
    for code in kept[1:]:
        common_idx = common_idx.intersection(price_dfs[code].index)
    return {code: price_dfs[code].reindex(common_idx).ffill().dropna() for code in kept}


# ==================== 2. regime 判定 + 置信度打分 ====================

def _ai_score(feat, breadth):
    """状态置信度 ∈ [0,1]:多头证据的加权合成。

    M2 不训练模型(策划书 §7:旧个股权重不复用),这里是**无拟合参数**的线性合成,
    只为 Rust 第 4 关提供强弱刻度;权重待 M3 用 IC 检验后再调整。
    每个分量先归一化再截断到 [0,1],权重和为 1。
    """
    parts = (
        (0.30, feat["ma_align"] / 4.0),                      # 多头排列 0~4 档
        (0.25, (feat["trend_consistency"] - 0.35) / 0.30),   # 60 日上涨占比 .35~.65
        (0.20, (feat["dev_ma250"] + 0.20) / 0.40),           # 年线偏离 -20%~+20%
        (0.15, feat["pct_500d"]),                            # 500 日分位, 已是 0~1
        (0.10, breadth),                                     # 市场广度, 已是 0~1
    )
    return round(float(sum(w * min(max(v, 0.0), 1.0) for w, v in parts)), 4)


def _jnum(x):
    """factors JSON 用:NaN/inf → None,其余保留 6 位小数。"""
    return None if x is None or not np.isfinite(x) else round(float(x), 6)


def compute_regimes(price_dfs, codes, universe):
    """逐日、逐标的算 regime → (rows, stats)

    rows: list[tuple] 直接喂 UPSERT
    """
    v56 = load_v56()
    per_idx, market = v56._build_longterm_features(price_dfs, codes)

    dates = price_dfs[codes[0]].index
    n_days = len(dates)
    model_ver = f"v5.6+{universe}"

    rows, skipped = [], 0
    dist = {code: {"bull": 0, "bear": 0, "neutral": 0} for code in codes}

    for d in range(WARMUP, n_days):
        trade_date = dates[d].strftime("%Y-%m-%d")
        breadth = market["breadth_20d"][d]
        corr = market["corr_avg"][d]
        if not np.isfinite(breadth):
            skipped += len(codes)
            continue
        # 全 universe 平均状态(解释用):以完整 codes 调用
        market_regime = v56._classify_market_regime(per_idx, market, codes, d)

        for code in codes:
            feat = {k: per_idx[k][code][d] for k in PER_IDX_FEATURES}
            # 特征未成熟 → 整行跳过, 不填充(否则 nanmean 会把全 NaN 误判成 neutral)
            if any(not np.isfinite(feat[k]) for k in REQUIRED_FEATURES):
                skipped += 1
                continue
            # 单标的状态:indices=[code] → 只用该标的自身特征
            regime = v56._classify_market_regime(per_idx, market, [code], d)
            dist[code][regime] += 1

            factors = {k: _jnum(feat[k]) for k in PER_IDX_FEATURES}
            factors.update({
                "breadth_20d": _jnum(breadth),
                "corr_avg": _jnum(corr),
                "market_regime": market_regime,
                "universe": universe,
                "universe_size": len(codes),
                "freq": "1d",          # 策划书 §4.1:频率需标注, M2 全为日频
            })
            rows.append((
                code, trade_date, regime, _ai_score(feat, breadth),
                json.dumps(factors, ensure_ascii=False), model_ver,
            ))

    stats = {
        "universe": universe,
        "codes": list(codes),
        "date_from": dates[0].strftime("%Y-%m-%d"),
        "date_to": dates[-1].strftime("%Y-%m-%d"),
        "aligned_days": n_days,
        "rows": len(rows),
        "skipped": skipped,
        "dist": dist,
        "model_ver": model_ver,
    }
    return rows, stats


# ==================== 3. 落表 ====================

def write_signals(conn, rows):
    """建表(幂等)+ UPSERT。表结构严格按策划书 §3.1。"""
    with conn:
        conn.execute(DDL)
        conn.executemany(UPSERT, rows)
    return len(rows)


# ==================== 4. CLI ====================

def _run_universe(conn, universe, dry_run):
    codes = UNIVERSES[universe]
    print(f"\n{'=' * 72}\n[{universe}] 标的 {len(codes)} 只: {', '.join(codes)}\n{'=' * 72}")

    price_dfs = _load_and_align(conn, codes)
    if not price_dfs:
        print(f"[{universe}] ❌ 无可用数据, 跳过", file=sys.stderr)
        return None
    kept = sorted(price_dfs.keys())
    if len(kept) < len(codes):
        print(f"[{universe}] ⚠ 实际入池 {len(kept)} 只: {', '.join(kept)}", file=sys.stderr)

    first = price_dfs[kept[0]]
    print(f"[{universe}] 交集对齐 {len(first)} 个交易日 "
          f"({first.index[0]:%Y-%m-%d} ~ {first.index[-1]:%Y-%m-%d}), "
          f"预热 {WARMUP} 日不出信号")

    print(f"[{universe}] 构建 v5.6 长线特征 + 逐日 regime 判定 ...", flush=True)
    rows, stats = compute_regimes(price_dfs, kept, universe)
    if not rows:
        print(f"[{universe}] ❌ 无可落表行(历史不足 {WARMUP} 日?)", file=sys.stderr)
        return stats

    if dry_run:
        print(f"[{universe}] --dry-run: 计算出 {len(rows):,} 行, 未写库")
    else:
        n = write_signals(conn, rows)
        print(f"[{universe}] etf_ai_signal UPSERT {n:,} 行 (model_ver={stats['model_ver']})")
    if stats["skipped"]:
        print(f"[{universe}] 特征未成熟跳过 {stats['skipped']:,} 行(不填充)")

    print(f"\n[{universe}] regime 分布:")
    print(f"  {'ts_code':<10} {'bull':>7} {'neutral':>8} {'bear':>7}   {'bull占比':>8}")
    print("  " + "-" * 46)
    for code in kept:
        dd = stats["dist"][code]
        tot = max(sum(dd.values()), 1)
        print(f"  {code:<10} {dd['bull']:>7,} {dd['neutral']:>8,} {dd['bear']:>7,}"
              f"   {dd['bull'] / tot * 100:>7.1f}%")
    return stats


def report_latest(conn):
    """最新 regime + 与 etf_signal 的日期对齐核查(M2 验收项)。"""
    rows = conn.execute(
        """
        SELECT a.ts_code, a.trade_date, a.regime, a.ai_score, a.model_ver,
               s.signal, s.close, s.ma20,
               (SELECT MAX(trade_date) FROM etf_signal e WHERE e.ts_code = a.ts_code)
        FROM etf_ai_signal a
        JOIN (SELECT ts_code, MAX(trade_date) AS d FROM etf_ai_signal GROUP BY ts_code) m
          ON a.ts_code = m.ts_code AND a.trade_date = m.d
        LEFT JOIN etf_signal s
          ON s.ts_code = a.ts_code AND s.trade_date = a.trade_date
        ORDER BY a.model_ver, a.ts_code
        """
    ).fetchall()

    print(f"\n{'=' * 72}\n=== 最新 regime × MA20 信号(与 etf_signal 同日对照)===\n{'=' * 72}")
    print(f"{'ts_code':<10} {'trade_date':<12} {'regime':<8} {'score':>6} "
          f"{'MA20':<6} {'close':>9} {'ma20':>9} {'model_ver':<12} {'signal最新':<12}")
    print("-" * 104)
    for code, date, regime, score, ver, sig, close, ma20, sig_last in rows:
        flag = "" if sig_last == date else f" ← 滞后 {sig_last}"
        print(f"{code:<10} {date:<12} {regime:<8} "
              f"{('%.4f' % score) if score is not None else '   -':>6} "
              f"{(sig or '-'):<6} {(('%.3f' % close) if close else '-'):>9} "
              f"{(('%.3f' % ma20) if ma20 else '-'):>9} {ver:<12} {(sig_last or '-'):<12}{flag}")

    # 对齐核查:etf_ai_signal 的每个 (ts_code, trade_date) 都应能在 etf_signal 找到
    orphan = conn.execute(
        """
        SELECT COUNT(*) FROM etf_ai_signal a
        LEFT JOIN etf_signal s
          ON s.ts_code = a.ts_code AND s.trade_date = a.trade_date
        WHERE s.ts_code IS NULL
        """
    ).fetchone()[0]
    total = conn.execute("SELECT COUNT(*) FROM etf_ai_signal").fetchone()[0]
    n_code = conn.execute("SELECT COUNT(DISTINCT ts_code) FROM etf_ai_signal").fetchone()[0]
    print(f"\n[verify] etf_ai_signal 共 {total:,} 行 / {n_code} 个标的")
    print(f"[verify] 日期对齐: 无法在 etf_signal 找到同日行的记录数 = {orphan}"
          f"{'  ✅ 完全对齐' if orphan == 0 else '  ⚠ 存在孤立行'}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="v8 M2: daily_bar → v5.6 长线特征 → regime → etf_ai_signal")
    ap.add_argument("--universe", choices=("etf", "index", "both"), default="both",
                    help="计算范围:4 只 ETF / 8 只宽基指数 / 两者(默认)")
    ap.add_argument("--dry-run", action="store_true", help="只计算不写库")
    ap.add_argument("--db", default=DB_PATH, help=f"SQLite 路径(默认 {DB_PATH})")
    args = ap.parse_args()

    if not os.path.exists(args.db):
        print(f"[main] ❌ 数据库不存在: {args.db}", file=sys.stderr)
        return 1

    conn = connect(args.db)
    print(f"[main] 数据库: {args.db}")
    if not conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='daily_bar'"
    ).fetchone()[0]:
        print("[main] ❌ daily_bar 表不存在, 请先跑 data/etf_strategy/init_db.py",
              file=sys.stderr)
        conn.close()
        return 1
    print(f"[main] v5.6 复用源: {V56_STRATEGY}")

    targets = ("etf", "index") if args.universe == "both" else (args.universe,)
    ok = 0
    for universe in targets:
        if _run_universe(conn, universe, args.dry_run) is not None:
            ok += 1

    if ok == 0:
        conn.close()
        return 1
    if not args.dry_run:
        report_latest(conn)
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
