"""
backfill_ledger.py — 回填模拟账本历史 (v6.2.0 批量引擎)
========================================================
LGB+LSTM 一次性批量推理 + checkpoint 恢复 + 参数网格支持。

用法:
    python v6/scripts/backfill_ledger.py                        # 完整回填
    python v6/scripts/backfill_ledger.py --start 2024-01-01     # 指定范围
    python v6/scripts/backfill_ledger.py --preset conservative   # 参数预设
    python v6/scripts/backfill_ledger.py --resume                # 从 checkpoint 恢复
    python v6/scripts/backfill_ledger.py --dry-run               # 预览
"""
import sys, os, argparse, json, time
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from v6.config import (DATA_DIR, ACTIVE_MODEL, INDICES, RISK_PARAMS, LEDGER_INIT_CASH)
from v6.model.adapter import (
    METADATA_PATH, _load_and_align, _build_lgb_features, _build_lstm_sequences,
    IndexLSTMWithAttention, LGB_WEIGHTS_PATH, LSTM_WEIGHTS_PATH,
)
from v6.portfolio.module_4_portfolio import optimize, apply_risk_controls
from v6.ledger.module_5_ledger import PaperLedger

# ── 预设参数组合 ──
PARAM_PRESETS = {
    'conservative': {'vol_target': 0.15, 'max_per': 0.25, 'max_dd': 0.20, 'dd_floor': 0.40, 'label': '保守'},
    'baseline':     {'vol_target': 0.25, 'max_per': 0.40, 'max_dd': 0.30, 'dd_floor': 0.50, 'label': '基准'},
    'aggressive':   {'vol_target': 0.35, 'max_per': 0.50, 'max_dd': 0.35, 'dd_floor': 0.60, 'label': '激进'},
    'extreme':      {'vol_target': 0.45, 'max_per': 0.60, 'max_dd': 0.40, 'dd_floor': 0.70, 'label': '极限'},
}

CHECKPOINT_DIR = ROOT / 'v6' / 'ledger' / 'checkpoints'
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


# ═════════════════════════════════════════════════════
# 数据加载
# ═════════════════════════════════════════════════════

def load_full_data():
    price_dfs = _load_and_align(str(DATA_DIR))
    if not price_dfs:
        raise ValueError('无有效数据')
    return price_dfs


def get_trading_dates(price_dfs):
    dates = set(price_dfs[INDICES[0]].index)
    for idx in INDICES[1:]:
        dates &= set(price_dfs[idx].index)
    return sorted(dates)


def truncate_data(price_dfs, target_date):
    truncated = {}
    for idx in sorted(price_dfs.keys()):
        df = price_dfs[idx]
        mask = df.index <= pd.Timestamp(target_date)
        truncated[idx] = df[mask].copy()
    return truncated


def get_current_prices(price_dfs, target_date, indices_list):
    prices = {}
    for idx in indices_list:
        df = price_dfs[idx]
        mask = df.index <= pd.Timestamp(target_date)
        valid = df[mask]
        if len(valid) > 0:
            prices[idx] = float(valid['close'].iloc[-1])
    return prices


# ═════════════════════════════════════════════════════
# 批量推理
# ═════════════════════════════════════════════════════

def batch_predict_all(price_dfs, meta):
    """一次性对所有日期做 LGB + LSTM 推理，返回 {date_str: {idx: score}}"""
    indices = meta['indices']
    lgb_cols = meta['lgb_cols']
    lookback = meta.get('lookback', 60)

    t0 = time.time()

    # ── LGB: 构建全量特征 → 逐日查表预测 ──
    print('  [LGB] 构建全量特征...')
    df_feat = _build_lgb_features(price_dfs, indices)
    lgb_model = lgb.Booster(model_file=str(LGB_WEIGHTS_PATH))
    unique_dates = sorted(df_feat['date'].unique())
    print(f'  [LGB] {len(unique_dates)} 个日期, 批量预测...')
    # 按日期分批预测
    lgb_scores_by_date = {}
    for d in unique_dates:
        rows = df_feat[df_feat['date'] == d]
        if len(rows) < len(indices):
            continue
        preds = lgb_model.predict(rows[lgb_cols].values)
        score_map = {}
        for _, row in rows.iterrows():
            score_map[row['index_name']] = float(preds[list(rows['index_name']).index(row['index_name'])])
        lgb_scores_by_date[str(d)[:10]] = score_map

    # ── LSTM: 构建全量序列 → 按 end_date 索引 ──
    print('  [LSTM] 构建序列...')
    X_all, y_all, dates_all = _build_lstm_sequences(price_dfs, indices, lookback, forward=20)
    if X_all is None:
        raise ValueError('LSTM 数据不足')

    lstm_model = IndexLSTMWithAttention(n_indices=len(indices), feat_dim=X_all.shape[-1])
    lstm_model.load_state_dict(torch.load(LSTM_WEIGHTS_PATH, map_location='cpu'))
    lstm_model.eval()

    # 按日期索引序列
    seq_by_date = {}
    for i, d in enumerate(dates_all):
        seq_by_date[str(pd.Timestamp(d))[:10]] = X_all[i]

    print(f'  [LSTM] {len(seq_by_date)} 个序列, 逐日预测...')
    lstm_scores_by_date = {}
    with torch.no_grad():
        for d_str, seq in seq_by_date.items():
            out = lstm_model(torch.FloatTensor(seq[None, ...]))
            scores = out.squeeze(0).numpy()
            lstm_scores_by_date[d_str] = {idx: float(scores[i]) for i, idx in enumerate(indices)}

    # ── 融合（60% LSTM + 40% LGB，softmax） ──
    def softmax(x):
        e = np.exp(np.array(x) - np.max(x))
        return e / e.sum()

    all_scores = {}
    common_dates = set(lgb_scores_by_date.keys()) & set(lstm_scores_by_date.keys())
    for d in sorted(common_dates):
        lgb_s = np.array([lgb_scores_by_date[d].get(idx, 0) for idx in indices])
        lstm_s = np.array([lstm_scores_by_date[d].get(idx, 0) for idx in indices])
        blended = 0.6 * softmax(lstm_s) + 0.4 * softmax(lgb_s)
        all_scores[d] = {idx: float(blended[i]) for i, idx in enumerate(indices)}

    print(f'   ✅ 批量推理完成 ({time.time()-t0:.1f}s), {len(all_scores)} 天')
    return all_scores


# ═════════════════════════════════════════════════════
# 单组参数回填
# ═════════════════════════════════════════════════════

def run_single(price_dfs, all_scores, dates, params, label='', resume=False, state_file=None):
    """用一组参数跑完整回填，返回 (ledger, metrics)"""
    indices_list = sorted(price_dfs.keys())
    commission = 0.0003   # 万三佣金
    slippage = 0.0005     # 万五滑点
    total_cost_rate = commission + slippage

    # checkpoint 文件
    ckpt_path = CHECKPOINT_DIR / f'ckpt_{label}.json' if label else CHECKPOINT_DIR / 'ckpt_default.json'

    # 恢复或初始化
    if resume and ckpt_path.exists():
        with open(ckpt_path) as f:
            ckpt = json.load(f)
        ledger_state = ROOT / 'v6' / 'ledger' / f'ledger_state_{label}.json' if label else None
        ledger = PaperLedger(init_cash=LEDGER_INIT_CASH, commission=total_cost_rate, **( {'state_file': state_file} if state_file else {} ))
        ledger.cash = ckpt['cash']
        ledger.positions = ckpt['positions']
        ledger.nav_history = ckpt['nav_history']
        ledger.dates = ckpt['dates']
        start_idx = ckpt['last_idx'] + 1
        print(f'  ↻ 从 checkpoint 恢复: {start_idx}/{len(dates)}')
    else:
        ledger = PaperLedger(init_cash=LEDGER_INIT_CASH, commission=total_cost_rate, **( {'state_file': state_file} if state_file else {} ))
        start_idx = 0

    # ── 逐日循环（纯计算，无模型调用） ──
    t_start = time.time()
    errors = 0

    for i in range(start_idx, len(dates)):
        date = dates[i]
        date_str = str(date)[:10]

        try:
            scores = all_scores.get(date_str)
            if scores is None:
                continue

            # 组合优化
            truncated = truncate_data(price_dfs, date_str)
            close_map = {idx: truncated[idx]['close'] for idx in indices_list}
            returns_df = pd.DataFrame(close_map).pct_change().dropna()
            if len(returns_df) < 60:
                continue
            cov_matrix = returns_df.iloc[-252:].cov().values

            weights = optimize(
                scores, returns_df=returns_df.iloc[-252:],
                cov_matrix=cov_matrix, max_per=params['max_per'], method='hrp',
            )

            # 风控
            nav_series = pd.Series(ledger.nav_history)
            weights_adj, _ = apply_risk_controls(
                weights, nav_series,
                vol_target=params['vol_target'],
                max_dd=params['max_dd'],
                dd_floor=params['dd_floor'],
            )

            # 获取价格并更新账本
            prices = get_current_prices(price_dfs, date_str, indices_list)
            ledger.update(weights_adj, prices, date=date_str, save=False)
        except Exception as e:
            errors += 1
            if errors <= 3:
                print(f'  ⚠️ {date_str}: {e}')
            continue

        # checkpoint 每 200 天
        if (i + 1) % 200 == 0:
            ckpt_data = {
                'cash': ledger.cash, 'positions': ledger.positions,
                'nav_history': ledger.nav_history, 'dates': ledger.dates,
                'last_idx': i,
            }
            with open(ckpt_path, 'w') as f:
                json.dump(ckpt_data, f, default=str)
            elapsed = time.time() - t_start
            eta = elapsed / (i - start_idx + 1) * (len(dates) - i - 1)
            print(f'  [{i+1}/{len(dates)}] {date_str} |'
                  f' 净值={ledger.nav_history[-1]:.4f} |'
                  f' 耗时={elapsed:.0f}s | 预计剩余={eta/60:.0f}分钟'
                  f'{" | ⚠️"+str(errors) if errors else ""}')

    # 保存最终状态
    ledger._save()
    ledger._save_nav_csv()
    if ckpt_path.exists():
        ckpt_path.unlink()  # 清理 checkpoint

    return ledger, {
        'label': label,
        'params': params,
        'nav': ledger.nav_history[-1],
        'total_ret': ledger.nav_history[-1] - 1,
        **ledger.calculate_metrics(window=252),
    }


def _worker_run_single(scores_dict, date_strs, params, label):
    """多进程 worker：重新加载数据 + 跑回填（独立 state 文件）"""
    import tempfile, os
    price_dfs = load_full_data()
    dates = [pd.Timestamp(d) for d in date_strs]
    scores = {pd.Timestamp(k) if len(k)==10 else k: v for k, v in scores_dict.items()}
    # 每个进程用独立的 ledger 文件
    tmpdir = tempfile.mkdtemp(prefix=f'backfill_{label}_')
    state_file = os.path.join(tmpdir, 'state.json')
    ledger, metrics = run_single(price_dfs, scores, dates, params, label=label, state_file=state_file)
    return metrics


# ═════════════════════════════════════════════════════
# 主入口
# ═════════════════════════════════════════════════════

def main(start_date=None, end_date=None, dry_run=False, presets=None, resume=False):
    print('📦 加载数据...')
    price_dfs = load_full_data()
    all_dates = get_trading_dates(price_dfs)
    print(f'   {len(all_dates)} 个交易日, {all_dates[0]} ~ {all_dates[-1]}')

    if start_date is None:
        start_date = all_dates[max(312, 0)]
    if end_date is None:
        end_date = all_dates[-1]

    dates = [d for d in all_dates if str(start_date) <= str(d)[:10] <= str(end_date)]
    dates_str = [str(d)[:10] for d in dates]
    print(f'📅 回填: {dates_str[0]} ~ {dates_str[-1]} ({len(dates)} 天)')

    if dry_run:
        print('🔍 预览完成')
        return

    if not METADATA_PATH.exists():
        print('❌ 模型未训练，请先 python v6/main.py --train')
        return
    with open(METADATA_PATH) as f:
        meta = json.load(f)

    print('🧠 批量推理（LGB+LSTM）...')
    all_scores = batch_predict_all(price_dfs, meta)

    # 参数组合
    if presets:
        param_list = [(PARAM_PRESETS[p], p) for p in presets if p in PARAM_PRESETS]
    else:
        param_list = [({'vol_target': RISK_PARAMS['vol_target'],
                        'max_per': RISK_PARAMS['max_per_idx'],
                        'max_dd': RISK_PARAMS['max_dd'],
                        'dd_floor': RISK_PARAMS['dd_floor']}, 'default')]

    # 串行跑（多进程有 join 问题，暂用串行，每组循环 < 1 分钟）
    if len(param_list) > 1:
        print(f'\n🔧 串行对比 {len(param_list)} 组参数')
    results = []
    for params, label in param_list:
        print(f'\n{"="*50}')
        print(f' {label} — vol={params["vol_target"]} max_per={params["max_per"]}')
        print(f'{"="*50}')
        ledger, metrics = run_single(price_dfs, all_scores, dates, params, label=label)
        results.append(metrics)

    # ── 汇总 ──
    print(f'\n{"="*60}')
    print('参数组对比')
    print(f'{"="*60}')
    print(f'{"预设":<12} {"净值":>8} {"年化":>8} {"夏普":>8} {"回撤":>8} {"胜率":>8}')
    results.sort(key=lambda x: -x.get('夏普比率', 0))
    for r in results:
        print(f'{r["label"]:<12} {r["nav"]:>8.4f} {r.get("年化收益率%",0):>+7.2f}% {r.get("夏普比率",0):>+7.3f} {r.get("最大回撤%",0):>+7.2f}% {r.get("胜率%",0):>+7.1f}%')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='v6 回填引擎')
    parser.add_argument('--start', type=str, default=None)
    parser.add_argument('--end', type=str, default=None)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--preset', type=str, nargs='*', default=None,
                        help=f'参数预设: {list(PARAM_PRESETS.keys())}')
    parser.add_argument('--resume', action='store_true', help='从 checkpoint 恢复')
    args = parser.parse_args()

    main(start_date=args.start, end_date=args.end, dry_run=args.dry_run,
         presets=args.preset, resume=args.resume)
