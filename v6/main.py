"""
main.py  — v6 每日调度器 (v6.0.1)
=========================
按序执行: 账本检查 → 数据 → 模型 → 组合优化 → 风控 → 账本更新 → 报告

用法:
    python main.py              # 每日运行（数据最新日期）
    python main.py --date 2026-07-28  # 指定日期回填
    python main.py --train      # 强制重训模型
    python main.py --repair     # 修复账本（从报告恢复）
"""
import sys, os, argparse, json, time
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

# 加入项目根目录
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from v6.config import (DATA_DIR, REPORTS_DIR, ACTIVE_MODEL, INDICES,
                       RISK_PARAMS, LEDGER_INIT_CASH, RETRAIN_INTERVAL)
from v6.model.adapter import train as train_model, predict as model_predict, METADATA_PATH
from v6.portfolio.module_4_portfolio import optimize, apply_risk_controls
from v6.ledger.module_5_ledger import PaperLedger

REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_data(data_dir):
    """从 CSV 加载最新数据"""
    from v6.model.adapter import _load_and_align
    price_dfs = _load_and_align(data_dir)
    if not price_dfs:
        raise ValueError('无有效数据')
    return price_dfs


def get_returns_df(price_dfs, indices):
    """构建收益率 DataFrame 供 Riskfolio-Lib 使用"""
    close_map = {idx: price_dfs[idx]['close'] for idx in indices}
    df = pd.DataFrame(close_map)
    returns = df.pct_change().dropna()
    return returns


def get_latest_prices(price_dfs, indices):
    """获取各指数最新收盘价"""
    return {idx: float(price_dfs[idx]['close'].iloc[-1]) for idx in indices}


def pipeline(date=None, force_retrain=False):
    """
    完整流水线:
    0. 检查/恢复账本状态
    1. 加载数据
    2. 如果需要，重训模型
    3. 模型推理 → 得分
    4. 组合优化 → 目标权重
    5. 风控检查
    6. 更新模拟账本 → 保存报告
    """
    if date is None:
        date = datetime.now().strftime('%Y-%m-%d')

    print(f"\n{'='*50}")
    print(f"  v6 每日流水线 · {date}")
    print(f"{'='*50}\n")

    # ── 0. 账本状态（加载时自动检测损坏并尝试从报告恢复） ──
    print(f'[0/7] 加载账本状态...')
    ledger = PaperLedger(init_cash=LEDGER_INIT_CASH)
    print(f'      历史记录: {len(ledger.nav_history)} 天, 持仓: {len(ledger.positions)} 个指数')
    print(f'      现金: ¥{ledger.cash:,.0f}, 净值: {ledger.nav_history[-1]:.4f}')

    # ── 1. 数据 ──
    print(f'[1/7] 加载数据...')
    price_dfs = load_data(str(DATA_DIR))
    indices = sorted(price_dfs.keys())
    print(f'      指数: {indices}')

    # ── 2. 模型 ──
    need_retrain = force_retrain or not METADATA_PATH.exists()
    if not need_retrain and METADATA_PATH.exists():
        with open(METADATA_PATH) as f:
            meta = json.load(f)
        trained_date = meta.get('trained_at', '')[:10]
        # 简单的间隔判断：如果训练时间距今超过 RETRAIN_INTERVAL 天则重训
        if trained_date:
            try:
                days_since = (datetime.now() - datetime.strptime(trained_date, '%Y-%m-%d')).days
                need_retrain = days_since >= RETRAIN_INTERVAL
            except:
                pass

    if need_retrain:
        print(f'[2/7] 训练模型...')
        result = train_model(str(DATA_DIR))
        if result.get('error'):
            print(f'      ❌ 训练失败: {result["error"]}')
            return
        wf_sharpe = result.get('wf_sharpe', '?')
        wf_ret = result.get('wf_ann_ret', '?')
        wf_dd = result.get('wf_max_dd', '?')
        print(f'      ✅ Walk-Forward OOS — Sharpe: {wf_sharpe}  年化: {wf_ret}%  回撤: {wf_dd}%')

    # ── 3. 推理 ──
    print(f'[3/7] 模型推理...')
    scores = model_predict(price_dfs=price_dfs, return_full=True)
    print(f'      得分: {scores["scores"]}')

    # ── 4. 组合优化（v6.1.0: 动态 max_per 基于市场状态） ──
    print(f'[4/7] 组合优化...')
    # 市场状态判定
    _strat_dir = ROOT / '模型' / ACTIVE_MODEL
    sys.path.insert(0, str(_strat_dir))
    from strategy import _classify_market_regime, _build_longterm_features
    sys.path.pop(0)
    lt_per_idx, _ = _build_longterm_features(price_dfs, indices)
    last_day = len(price_dfs[indices[0]]) - 1
    regime = _classify_market_regime(lt_per_idx, {}, indices, last_day)
    if regime == 'bull':
        dyn_max_per = 0.50; dyn_vol = 0.35
    elif regime == 'bear':
        dyn_max_per = 0.25; dyn_vol = 0.15
    else:
        dyn_max_per = RISK_PARAMS['max_per_idx']; dyn_vol = RISK_PARAMS['vol_target']

    returns_df = get_returns_df(price_dfs, indices)
    cov_matrix = returns_df.iloc[-252:].cov().values
    weights = optimize(
        scores['scores'],
        returns_df=returns_df.iloc[-252:],
        cov_matrix=cov_matrix,
        max_per=dyn_max_per,
        method='hrp',
    )
    regime_label = '强势' if regime == 'bull' else '弱势' if regime == 'bear' else '震荡'
    print(f'      市场: {regime_label} → max_per={dyn_max_per} vol={dyn_vol}')
    print(f'      权重: {weights}')

    # ── 5. 风控 ──
    print(f'[5/7] 风控检查...')
    nav_series = pd.Series(ledger.nav_history)
    weights_adj, risk_metrics = apply_risk_controls(
        weights, nav_series,
        vol_target=dyn_vol,
        max_dd=RISK_PARAMS['max_dd'],
        dd_floor=RISK_PARAMS['dd_floor'],
    )
    print(f'      回撤: {risk_metrics["dd"]:.2%}, 现金因子: {risk_metrics["cash_factor"]:.2f}')

    # ── 6. 账本 ──
    print(f'[6/7] 更新模拟账本...')
    prices = get_latest_prices(price_dfs, indices)
    ledger_update = ledger.update(weights_adj, prices, date=date)
    print(f'      净值: {ledger_update["nav"]:.4f}')
    print(f'      持仓: {ledger_update["position_count"]} 个指数')

    # ── 报告 ──
    print(f'\n{"="*50}')
    print(f'  {ledger.summary(window=60)}')
    print(f'{"="*50}')

    # 保存报告
    report = {
        'date': date,
        'model': ACTIVE_MODEL,
        'scores': scores['scores'],
        'weights': weights_adj,
        'ledger': ledger.to_dict(),
        'risk_metrics': risk_metrics,
        'risk_params': RISK_PARAMS,
    }
    report_path = REPORTS_DIR / f'daily_{date.replace("-", "")}.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    print(f'\n报告已保存: {report_path}')

    # 推送
    try:
        from v6.scripts.notifier import send_report
        sent = send_report(report)
        if sent:
            print('📱 推送成功')
    except Exception:
        pass

    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='v6 每日量化流水线')
    parser.add_argument('--date', type=str, default=None, help='运行日期 (YYYY-MM-DD)')
    parser.add_argument('--train', action='store_true', help='强制重训模型')
    parser.add_argument('--repair', action='store_true', help='强制从报告恢复账本状态')
    args = parser.parse_args()

    # ── 修复模式：只恢复账本，不跑流水线 ──
    if args.repair:
        print('🔧 修复模式：从报告恢复账本状态...')
        from v6.ledger.module_5_ledger import PaperLedger
        ok = PaperLedger.restore_from_reports(REPORTS_DIR,
                                              state_file=ROOT/'v6'/'ledger'/'ledger_state.json',
                                              nav_file=ROOT/'v6'/'ledger'/'nav_history.csv')
        print('✅ 账本已从报告恢复' if ok else '❌ 恢复失败：无可用报告')
        sys.exit(0 if ok else 1)

    t0 = time.time()
    try:
        report = pipeline(date=args.date, force_retrain=args.train)
        elapsed = time.time() - t0
        print(f'\n总耗时: {elapsed:.1f} 秒')
        print('✅ 流水线完成')
    except Exception as e:
        print(f'\n❌ 流水线失败: {e}')
        import traceback
        traceback.print_exc()
        sys.exit(1)
