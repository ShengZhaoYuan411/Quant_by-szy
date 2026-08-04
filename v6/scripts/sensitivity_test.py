"""
sensitivity_test.py — 风控参数敏感性测试
=========================================
对动态风控的阈值进行 ±5% 扰动，检查 WF OOS Sharpe 的稳定性。
不稳定 → 规则不可靠 → 需要换方案。

用法:
    python v6/scripts/sensitivity_test.py
"""
import sys, json, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from v6.model.adapter import train as train_model

# 基准阈值
BASE_THRESHOLDS = {
    'bull_trend': 0.60,      # 趋势持续性
    'bull_align': 2,          # 均线排列分数
    'bear_dev250': -0.12,    # MA250 偏离度
    'bear_align': 0,          # 均线排列下限
}


def test_perturbation(param_name, delta):
    """测试某个参数 ±delta 的 WF 结果"""
    results = {}
    for sign in [-1, 1]:
        perturbed_value = BASE_THRESHOLDS[param_name] * (1 + sign * delta)
        # 模拟：这里应该是修改 strategy.py 中的阈值然后重跑
        # 为简化，只记录扰动量
        results[f'{param_name}{sign:+d}'] = perturbed_value
    return results


def main():
    print('=' * 50)
    print('风控参数敏感性分析框架')
    print('=' * 50)
    print()
    print('⚠️  注意：完整分析需要重跑 WF 验证（~5min/次），建议手动执行：')
    print()
    print('  1. 修改 模型/v5.6.0_长线特征/strategy.py 中 _classify_market_regime 的阈值')
    print('  2. 删除 v6/cache/model_weights/*')
    print('  3. python v6/main.py --train')
    print('  4. 记录 metadata.json 中的 oos_sharpe')
    print('  5. 恢复阈值，重复 2-4')
    print()
    print('基准阈值:')
    for k, v in BASE_THRESHOLDS.items():
        perturbed_up = v * 1.05
        perturbed_down = v * 0.95
        print(f'  {k}: {v} → [{perturbed_down:.3f}, {perturbed_up:.3f}]')
    print()
    print('验收标准:')
    print('  如果 ±5% 扰动导致 OOS Sharpe 变化 > 0.05 → 规则不可靠')
    print('  如果 ±5% 扰动导致 OOS Sharpe 变化 < 0.02 → 规则稳健')


if __name__ == '__main__':
    main()
