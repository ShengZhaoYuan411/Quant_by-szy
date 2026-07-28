"""
module_4_portfolio.py  — 组合优化
===============================
基于 Riskfolio-Lib 的风险预算 / Black-Litterman 权重分配。
替换 v5.5 手写的 _risk_budget_weights + _apply_risk_controls。

用法:
    from portfolio.module_4_portfolio import optimize
    weights = optimize(scores, cov_matrix, max_per=0.40)
"""
import numpy as np
import pandas as pd

try:
    import riskfolio as rp
    HAS_RISKFOLIO = True
except ImportError:
    HAS_RISKFOLIO = False
    print('[portfolio] ⚠️  riskfolio-lib 未安装，回退到简易优化')


def optimize(scores, returns_df=None, cov_matrix=None, max_per=0.40,
             method='hrp', cash_weight=0.0):
    """
    组合优化主入口。

    参数:
        scores: dict {idx: float} — 模型输出的置信度得分
        returns_df: pd.DataFrame — 各指数历史收益率 (index=date, columns=indices)
        cov_matrix: np.ndarray — 协方差矩阵 (n_idx x n_idx)
        max_per: float — 单指数最大权重
        method: str — 优化方法: 'hrp'(层次风险平价) | 'risk_parity' | 'bl'(Black-Litterman)
        cash_weight: float — 现金权重 (0~1)

    返回:
        dict {idx: target_weight}
    """
    indices = list(scores.keys())
    n_idx = len(indices)

    if HAS_RISKFOLIO and returns_df is not None and len(returns_df) > 20:
        return _riskfolio_optimize(scores, returns_df, indices, max_per, method, cash_weight)
    else:
        return _simple_optimize(scores, cov_matrix, indices, max_per, cash_weight)


def _simple_optimize(scores, cov_matrix, indices, max_per=0.40, cash_weight=0.0):
    """简易优化：softmax 得分 + 波动率倒数调整（v5.5 原逻辑简化版）"""
    n_idx = len(indices)
    s = np.exp(np.clip(list(scores.values()), -10, 10))
    w = s / s.sum()

    if cov_matrix is not None:
        vols = np.sqrt(np.diag(cov_matrix) + 1e-9)
        iv = 1.0 / (vols + 1e-9)
        w_rc = iv / iv.sum()
        w = 0.6 * w + 0.4 * w_rc
        w = w / w.sum()

    w = np.clip(w, 0, max_per)
    w = w / w.sum()
    w = w * (1.0 - cash_weight)

    return {idx: float(w[i]) for i, idx in enumerate(indices)}


def _riskfolio_optimize(scores, returns_df, indices, max_per=0.40,
                        method='hrp', cash_weight=0.0):
    """基于 Riskfolio-Lib 的组合优化。"""
    if not HAS_RISKFOLIO:
        return _simple_optimize(scores, None, indices, max_per, cash_weight)

    # 将得分作为预期收益率
    mu = np.array([scores[idx] for idx in indices])
    mu_rel = mu - mu.mean()  # 去均值 -> 相对观点

    if method == 'hrp':
        # 层次风险平价 (Hierarchical Risk Parity)
        hcp = rp.HCPortfolio(returns=returns_df)
        w = hcp.optimization(
            model='HRP',
            codependence='pearson',
            obj='MinRisk',
            rm='MV',
            l=2,
            linkage='single',
            leaf_order=True,
        )
        # HCPortfolio.optimization 返回 DataFrame，取 'weights' 列
        if isinstance(w, pd.DataFrame) and 'weights' in w.columns:
            w_series = w['weights']
        else:
            w_series = w

    elif method == 'risk_parity':
        # 风险平价（等风险贡献）
        port = rp.Portfolio(returns=returns_df)
        port.assets_stats(method_mu='hist', method_cov='hist')
        try:
            w = port.rp_optimization(model='Classic', rm='MV')
            w_series = w
        except Exception:
            return _simple_optimize(scores, None, indices, max_per, cash_weight)

    elif method == 'bl':
        # Black-Litterman
        port = rp.Portfolio(returns=returns_df)
        port.assets_stats(method_mu='hist', method_cov='hist')
        # 修复协方差矩阵的正定性
        port.cov = rp.cov_fix(port.cov, factor=0.5)
        port.bl_views = pd.DataFrame({
            'Asset': indices,
            'Return': mu_rel,
        })
        try:
            w = port.optimization(model='BL', rm='MV', obj='Sharpe')
            # optimization 返回 Series
            w_series = w
        except Exception:
            return _simple_optimize(scores, None, indices, max_per, cash_weight)

    else:
        return _simple_optimize(scores, None, indices, max_per, cash_weight)

    # 转为 dict，应用 max_per 约束
    result = {}
    for idx in indices:
        weight = float(w_series.get(idx, 0.0)) if hasattr(w_series, 'get') else float(w_series[idx])
        weight = min(weight, max_per)
        if weight > 0:
            result[idx] = weight

    # 归一化 + 现金
    total = sum(result.values())
    if total > 0:
        for k in result:
            result[k] = result[k] / total * (1.0 - cash_weight)

    return result


def apply_risk_controls(weights, nav_series, vol_target=0.25, max_dd=0.30, dd_floor=0.50):
    """
    风控叠加（与 v5.5 _apply_risk_controls 一致）
    返回: (调整后权重, 风控指标 dict)
    """
    if len(nav_series) < 5:
        return weights, {'dd': 0, 'cash_factor': 1.0}

    peak = nav_series.cummax()
    dd = (nav_series.iloc[-1] / peak.iloc[-1]) - 1
    cash_factor = 1.0

    if dd < -max_dd:
        cash_factor = dd_floor

    if len(nav_series) >= 20:
        daily_vol = nav_series.pct_change().iloc[-20:].std()
        ann_vol = daily_vol * np.sqrt(252)
        if ann_vol > vol_target:
            cash_factor = min(cash_factor, vol_target / ann_vol)

    if cash_factor < 1.0:
        for k in weights:
            weights[k] = weights[k] * cash_factor

    return weights, {'dd': float(dd), 'cash_factor': float(cash_factor)}


# ============ 冒烟测试 ============
if __name__ == '__main__':
    print('=== portfolio 冒烟测试 ===')
    test_scores = {'hs300': 0.8, 'sz50': 0.3, 'zz500': 0.6, 'zz1000': 0.2,
                   'cybz': -0.1, 'sz_cz': 0.1, 'sh_cz': 0.0, 'zz_qz': 0.4}
    w = optimize(test_scores, max_per=0.40)
    total = sum(w.values())
    print(f'权重: {w}')
    print(f'总和: {total:.4f}')
    assert abs(total - 1.0) < 0.01, f'权重和不为1: {total}'
    print('✅ 测试通过')
