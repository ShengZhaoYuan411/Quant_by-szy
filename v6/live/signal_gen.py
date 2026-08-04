"""
signal.py — 信号生成（基于 v6 实际模型）
输入日期 → 拉数据 → 模型推理 → 风控 → 生成信号
"""
import sys, json, yaml, logging
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from v6.config import DATA_DIR, ACTIVE_MODEL, INDICES, RISK_PARAMS, LEDGER_INIT_CASH
from v6.model.adapter import predict as model_predict, _load_and_align
from v6.portfolio.module_4_portfolio import optimize, apply_risk_controls
from v6.ledger.module_5_ledger import PaperLedger

CONFIG_DIR = ROOT / 'v6' / 'config'
logger = logging.getLogger(__name__)


@dataclass
class Action:
    idx: str
    direction: str  # buy | sell | hold
    weight: float
    reason: str


@dataclass
class Signal:
    date: str
    regime: str
    actions: list
    confidence: float
    risk_state: dict
    raw_scores: dict
    nav: float
    cash: float
    positions: dict


def _load_params():
    with open(CONFIG_DIR / 'params.yaml') as f:
        return yaml.safe_load(f)


def _classify_regime(price_dfs, indices):
    """市场状态判定 — 复用 v5.6 策略"""
    _strat_dir = str(ROOT / '模型' / ACTIVE_MODEL)
    sys.path.insert(0, _strat_dir)
    from strategy import _classify_market_regime, _build_longterm_features
    lt_per_idx, _ = _build_longterm_features(price_dfs, indices)
    last_day = len(price_dfs[indices[0]]) - 1
    regime = _classify_market_regime(lt_per_idx, {}, indices, last_day)
    # 清理
    for _ in range(2):
        if _strat_dir in sys.path:
            sys.path.remove(_strat_dir)
    return regime


def generate_signal(target_date: str = None) -> Signal:
    """
    主入口：给定日期 → 生成完整信号。
    默认使用最新数据日期。
    """
    # 1. 加载数据
    price_dfs = _load_and_align(str(DATA_DIR))
    indices = sorted(price_dfs.keys())

    if target_date is None:
        target_date = str(price_dfs[indices[0]].index[-1])[:10]

    # 2. 市场状态 + 动态参数
    regime = _classify_regime(price_dfs, indices)
    params = _load_params()
    rp = params['regime_params'].get(regime, params['regime_params']['neutral'])
    logger.info(f"市场状态: {regime} → vol={rp['vol_target']} max_per={rp['max_per']}")

    # 3. 模型推理
    scores_result = model_predict(price_dfs=price_dfs, return_full=True, verbose=False)
    scores = scores_result['scores']

    # 4. 组合优化
    close_map = {idx: price_dfs[idx]['close'] for idx in indices}
    returns_df = pd.DataFrame(close_map).pct_change().dropna()
    cov_matrix = returns_df.iloc[-252:].cov().values

    weights = optimize(
        scores, returns_df=returns_df.iloc[-252:],
        cov_matrix=cov_matrix, max_per=rp['max_per'], method='hrp',
    )

    # 5. 风控
    ledger = PaperLedger(init_cash=LEDGER_INIT_CASH)
    nav_series = pd.Series(ledger.nav_history)
    weights_adj, risk_metrics = apply_risk_controls(
        weights, nav_series,
        vol_target=rp['vol_target'],
        max_dd=RISK_PARAMS['max_dd'],
        dd_floor=RISK_PARAMS['dd_floor'],
    )

    # 6. 生成 actions
    actions = []
    sorted_idx = sorted(weights_adj.items(), key=lambda x: -x[1])
    for idx, w in sorted_idx:
        if w > 0.05:
            actions.append(Action(idx=idx, direction='buy' if w > 0.1 else 'hold',
                                  weight=w, reason=f'评分 {scores.get(idx, 0):.3f}'))
    for idx in indices:
        if idx not in weights_adj or weights_adj.get(idx, 0) < 0.01:
            actions.append(Action(idx=idx, direction='sell', weight=0,
                                  reason=f'评分过低 {scores.get(idx, 0):.3f}'))

    # 7. 置信度（分数标准差归一化）
    score_vals = list(scores.values())
    confidence = float(np.std(score_vals)) * 3 if len(score_vals) > 1 else 0.5
    confidence = min(confidence, 1.0)

    signal = Signal(
        date=target_date,
        regime=regime,
        actions=actions,
        confidence=confidence,
        risk_state={'vol_target': rp['vol_target'], 'max_per': rp['max_per'],
                    'dd': risk_metrics.get('dd', 0), 'cash_factor': risk_metrics.get('cash_factor', 1.0)},
        raw_scores=scores,
        nav=ledger.nav_history[-1],
        cash=ledger.cash,
        positions=ledger.positions,
    )
    return signal
