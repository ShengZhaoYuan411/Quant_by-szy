"""
v6 模型适配器
============
桥接 v5.x strategy.py（单体回测）和 v6 模块化系统。
提供两个入口: train() 训练模型, predict() 输出今日信号得分。

用法:
    from model.adapter import train, predict
    train(DATA_DIR)          # 训练并保存权重
    scores = predict(DATA_DIR)  # 加载最新权重 → 输出 8 指数得分
"""
import sys, os, json, warnings, pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import lightgbm as lgb

warnings.filterwarnings('ignore')

# ── 策略代码复用 ──
# 直接从 ACTIVE_MODEL 导入特征工程和模型定义（见 v6/config.py）
from v6.config import ACTIVE_MODEL as _ACTIVE_MODEL
_V5_DIR = Path(__file__).resolve().parent.parent.parent / '模型' / _ACTIVE_MODEL
sys.path.insert(0, str(_V5_DIR))

from strategy import (
    _load_and_align,
    _build_lgb_features,
    _build_lstm_sequences,
    IndexLSTMWithAttention,
)

V6_DIR = Path(__file__).resolve().parent.parent
MODEL_WEIGHTS_DIR = V6_DIR / 'cache' / 'model_weights'
MODEL_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

LGB_WEIGHTS_PATH = MODEL_WEIGHTS_DIR / 'lgb_model.txt'
LSTM_WEIGHTS_PATH = MODEL_WEIGHTS_DIR / 'lstm_weights.pt'
METADATA_PATH = MODEL_WEIGHTS_DIR / 'metadata.json'


def _get_feature_cols(df):
    """从特征 DataFrame 提取纯特征列名（排除标签列），避免硬编码"""
    exclude = {'future_ret', 'rank_label', 'date', 'index_name'}
    return [c for c in df.columns if c not in exclude]


def _prepare_lgb(price_dfs, indices, lookback=60, forward=20):
    """准备 LGB 训练数据（直接使用 _build_lgb_features 输出的 DataFrame）"""
    df_feat = _build_lgb_features(price_dfs, indices)
    if df_feat is None or len(df_feat) < 100:
        return None, None, None, None

    lgb_cols = _get_feature_cols(df_feat)

    # Lambdarank: 使用 rank_label 作为目标
    train_df = df_feat.copy()
    X_lgb = train_df[lgb_cols].values.astype(np.float32)
    y_lgb = train_df['rank_label'].values.astype(np.int32)

    # 按日期计算 group (每天 8 个指数)
    # group 是每 query 的样本数数组
    unique_dates = train_df['date'].unique()
    n_idx = len(indices)
    group = np.full(len(unique_dates), n_idx, dtype=np.int32)

    return X_lgb, y_lgb, group, lgb_cols


def train(data_dir, lookback=60, forward=20, lgb_params=None, lstm_epochs=8):
    """
    训练 LGB + LSTM 并保存权重到 cache/model_weights/
    返回训练指标摘要
    """
    from sklearn.metrics import mean_squared_error
    print('[train] 加载数据...')
    price_dfs = _load_and_align(data_dir)
    if not price_dfs:
        return {'error': '无有效数据'}
    indices = sorted(price_dfs.keys())
    print(f'[train] 指数: {indices}')

    # ── Walk-Forward 验证（样本外可信指标） ──
    print('[train] Walk-Forward 验证...')
    wf_metrics = _walkforward_validate(price_dfs, indices, lgb_params or None,
                                       lookback, forward, lstm_epochs)
    if wf_metrics:
        print(f'  Walk-Forward OOS 结果:')
        print(f'  样本外夏普: {wf_metrics.get("oos_sharpe", "?"):.4f}')
        print(f'  样本外年化: {wf_metrics.get("oos_ann_ret", "?"):+.2f}%')
        print(f'  样本外回撤: {wf_metrics.get("oos_max_dd", "?"):+.2f}%')
        print(f'  样本外净值: {wf_metrics.get("oos_final_nav", "?"):.4f}')
    else:
        print('  ⚠️  Walk-Forward 数据不足，跳过')

    # ── 3. 全量训练（最终模型，用于每日推理） ──
    print('[train] 全量训练最终模型...')
    _train_full(price_dfs, indices, lgb_params, lookback, forward, lstm_epochs)

    # ── 保存元数据（先构建特征提取列名） ──
    df_feat = _build_lgb_features(price_dfs, indices)
    lgb_cols = _get_feature_cols(df_feat)

    # v6.2.0: 特征重要性
    lgb_model = lgb.Booster(model_file=str(LGB_WEIGHTS_PATH))
    importance = lgb_model.feature_importance(importance_type='gain')
    top_idx = np.argsort(importance)[::-1]
    print('\n  📊 特征重要性 TOP10:')
    for rank, idx in enumerate(top_idx[:10]):
        print(f'     {rank+1:2d}. {lgb_cols[idx]:<20s}  gain={importance[idx]:.0f}')
    print(f'  ⚠️  BOTTOM5 (候选剔除):')
    for idx in top_idx[-5:]:
        print(f'       {lgb_cols[idx]:<20s}  gain={importance[idx]:.0f}')

    meta = {
        'indices': indices,
        'trained_at': datetime.now().isoformat(),
        'lookback': lookback,
        'forward': forward,
        'lgb_cols': lgb_cols,
        'wf_metrics': wf_metrics,
        'feature_importance': {lgb_cols[i]: int(importance[i]) for i in range(len(lgb_cols))},
    }
    with open(METADATA_PATH, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f'[train] 完成。模型权重已保存。')
    if wf_metrics:
        print(f'[train] Walk-Forward OOS Sharpe = {wf_metrics["oos_sharpe"]:.4f}')

    ret = {'indices': indices}
    if wf_metrics:
        ret['wf_sharpe'] = wf_metrics['oos_sharpe']
        ret['wf_ann_ret'] = wf_metrics['oos_ann_ret']
        ret['wf_max_dd'] = wf_metrics['oos_max_dd']
    return ret


def _train_full(price_dfs, indices, lgb_params, lookback, forward, lstm_epochs):
    """全量数据训练最终模型（与原有 train() 逻辑一致）"""
    # 先构建特征再提取列名
    df_feat = _build_lgb_features(price_dfs, indices)
    lgb_cols = _get_feature_cols(df_feat)

    # LGB
    if df_feat is not None and len(df_feat) > 100:
        X = df_feat[lgb_cols].values.astype(np.float32)
        y = df_feat['rank_label'].values.astype(np.int32)
        unique_dates = df_feat['date'].unique()
        group = np.full(len(unique_dates), len(indices), dtype=np.int32)
        params = lgb_params or {
            'objective': 'lambdarank', 'metric': 'ndcg', 'ndcg_eval_at': [3],
            'boosting_type': 'gbdt', 'num_leaves': 63, 'learning_rate': 0.05,
            'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 5,
            'min_data_in_leaf': 50, 'verbosity': -1, 'num_threads': 8, 'seed': 42,
        }
        lgb_model = lgb.LGBMRanker(**params)
        lgb_model.fit(X, y, group=group)
        lgb_model.booster_.save_model(str(LGB_WEIGHTS_PATH))

    # LSTM
    X_lstm, y_lstm, _ = _build_lstm_sequences(price_dfs, indices, lookback, forward)
    if X_lstm is not None and len(X_lstm) > 50:
        n_idx = len(indices)
        feat_dim = X_lstm.shape[-1]
        model = IndexLSTMWithAttention(n_indices=n_idx, feat_dim=feat_dim)
        split = int(len(X_lstm) * 0.9)
        train_X, val_X = X_lstm[:split], X_lstm[split:]
        train_y, val_y = y_lstm[:split], y_lstm[split:]
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
        criterion = nn.CrossEntropyLoss()
        best_val_loss = float('inf')
        for epoch in range(lstm_epochs):
            model.train()
            perm = np.random.permutation(len(train_X))
            for i in range(0, len(train_X), 64):
                batch_idx = perm[i:i + 64]
                bx = torch.FloatTensor(train_X[batch_idx])
                by = torch.LongTensor(train_y[batch_idx])
                optimizer.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                val_loss = criterion(model(torch.FloatTensor(val_X)), torch.LongTensor(val_y)).item()
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), LSTM_WEIGHTS_PATH)
        # 恢复最优权重
        model.load_state_dict(torch.load(LSTM_WEIGHTS_PATH, map_location='cpu'))
        torch.save(model.state_dict(), LSTM_WEIGHTS_PATH)


def _walkforward_validate(price_dfs, indices, lgb_params, lookback, forward, lstm_epochs):
    """
    Walk-Forward 验证：
    按年滑窗，每年用之前的数据训练，预测当年。
    返回 OOS 综合得分 + 模拟净值指标。
    """
    # 先构建一次特征以获取列名
    df_feat = _build_lgb_features(price_dfs, indices)
    if df_feat is None:
        return None
    lgb_cols = _get_feature_cols(df_feat)
    n_idx = len(indices)

    # LSTM 数据
    X_lstm, y_lstm, dates_lstm = _build_lstm_sequences(price_dfs, indices, lookback, forward)
    if X_lstm is None or len(X_lstm) < 100:
        return None

    # 按年份提取
    year_to_idx = {}
    for i, d in enumerate(dates_lstm):
        yr = pd.Timestamp(d).year
        if yr not in year_to_idx:
            year_to_idx[yr] = []
        year_to_idx[yr].append(i)

    years = sorted(year_to_idx.keys())
    if len(years) < 3:
        return None

    # 用年份滑窗：2010-2013→2014, 2010-2014→2015, ...
    # 至少 3 年训练，测试 1 年
    oos_scores = []  # 累积 OOS 混合得分
    oos_dates = []

    for test_year in years[3:]:  # 从第 4 年开始测试
        train_years = [y for y in years if y < test_year]
        train_idx = []
        for y in train_years:
            train_idx.extend(year_to_idx[y])
        test_idx = year_to_idx[test_year]

        if len(train_idx) < 50 or len(test_idx) < 5:
            continue

        # 训练 LGB
        df_feat = _build_lgb_features(price_dfs, indices)
        if df_feat is None:
            continue
        train_mask = df_feat['date'].dt.year < test_year
        train_df = df_feat[train_mask]
        if len(train_df) < n_idx * 10:
            continue
        X_lgb_train = train_df[lgb_cols].values.astype(np.float32)
        y_lgb_train = train_df['rank_label'].values.astype(np.int32)
        unique_dates = train_df['date'].unique()
        g = np.full(len(unique_dates), n_idx, dtype=np.int32)
        params = lgb_params or {
            'objective': 'lambdarank', 'metric': 'ndcg', 'ndcg_eval_at': [3],
            'boosting_type': 'gbdt', 'num_leaves': 63, 'learning_rate': 0.05,
            'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 5,
            'min_data_in_leaf': 50, 'verbosity': -1, 'num_threads': 8, 'seed': 42,
        }
        lgb_model = lgb.LGBMRanker(**params)
        lgb_model.fit(X_lgb_train, y_lgb_train, group=g)

        # 训练 LSTM
        lstm_model = IndexLSTMWithAttention(n_indices=n_idx, feat_dim=X_lstm.shape[-1])
        train_X_lstm = X_lstm[train_idx]
        train_y_lstm = y_lstm[train_idx]
        test_X_lstm = X_lstm[test_idx]
        test_y_lstm = y_lstm[test_idx]
        optimizer = torch.optim.Adam(lstm_model.parameters(), lr=1e-3, weight_decay=1e-3)
        criterion = nn.CrossEntropyLoss()
        for epoch in range(min(lstm_epochs, 4)):  # 快速训练
            lstm_model.train()
            perm = np.random.permutation(len(train_X_lstm))
            for i in range(0, len(train_X_lstm), 64):
                batch_idx = perm[i:i + 64]
                bx = torch.FloatTensor(train_X_lstm[batch_idx])
                by = torch.LongTensor(train_y_lstm[batch_idx])
                optimizer.zero_grad()
                loss = criterion(lstm_model(bx), by)
                loss.backward()
                optimizer.step()

        # 在测试集上预测
        lstm_model.eval()
        with torch.no_grad():
            test_out = lstm_model(torch.FloatTensor(test_X_lstm))
            lstm_probs = torch.softmax(test_out, dim=1).numpy()

        # 对每个测试样本的每个指数，用 LGB 预测得分
        # 简化：用 LSTM 概率作为综合得分
        for j, idx_in_window in enumerate(test_idx):
            # LSTM 得分 = 该指数被选为 best 的概率
            scores = lstm_probs[j]
            # 用 softmax 归一化
            e = np.exp(scores - scores.max())
            norm_scores = e / e.sum()
            oos_scores.append(norm_scores)
            oos_dates.append(dates_lstm[idx_in_window])

    if len(oos_scores) < 10:
        return None

    # 模拟 OOS 投资组合：每天选得分最高的指数
    oos_scores = np.array(oos_scores)
    oos_dates = np.array(oos_dates)
    close_map = {idx: price_dfs[idx]['close'].values for idx in indices}
    date_index = price_dfs[indices[0]].index

    daily_navs = [1.0]
    prev_best = None
    for d_idx in range(len(oos_scores)):
        # 找对应日期
        dt = oos_dates[d_idx]
        try:
            pos = list(date_index).index(dt)
        except ValueError:
            continue

        # 选得分最高的指数
        best_idx = oos_scores[d_idx].argmax()
        best_name = indices[best_idx]

        # 计算日收益率
        if prev_best is not None and pos > 0:
            ret = close_map[best_name][pos] / close_map[best_name][pos - 1] - 1
            daily_navs.append(daily_navs[-1] * (1 + ret))
        prev_best = best_name

    if len(daily_navs) < 20:
        return None

    # 计算指标
    nav_series = pd.Series(daily_navs)
    returns = nav_series.pct_change().dropna()
    ann_ret = (nav_series.iloc[-1] ** (252 / max(len(returns), 1)) - 1) * 100
    ann_vol = returns.std() * np.sqrt(252) * 100
    sharpe = (returns.mean() / (returns.std() + 1e-9)) * np.sqrt(252)
    peak = nav_series.cummax()
    max_dd = ((nav_series - peak) / peak).min() * 100

    return {
        'oos_sharpe': round(float(sharpe), 4),
        'oos_ann_ret': round(float(ann_ret), 2),
        'oos_ann_vol': round(float(ann_vol), 2),
        'oos_max_dd': round(float(max_dd), 2),
        'oos_days': len(returns),
        'oos_final_nav': round(float(nav_series.iloc[-1]), 4),
    }


def predict(data_dir=None, price_dfs=None, return_full=False, verbose=True,
           _preloaded_models=None, _prebuilt_df_feat=None, _target_date=None):
    """
    加载已训练的模型 → 输出 8 指数得分。
    输入: data_dir (从 CSV 读) 或 price_dfs (直接从内存传入)
    输出: dict {idx: score}
    
    _preloaded_models: dict {'lgb': model, 'lstm_model': model, 'meta': dict}
        用于批量回填时避免重复加载模型。
    _prebuilt_df_feat: 预计算的特征 DataFrame（避免重复 _build_lgb_features）
    _target_date: 指定预测日期（用于回填，取该日而非最新日）
    """
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f'模型未训练，请先运行 train()。路径: {METADATA_PATH}')

    if _preloaded_models:
        meta = _preloaded_models['meta']
        lgb_model = _preloaded_models['lgb']
        lstm_class = _preloaded_models['lstm_class']
    else:
        with open(METADATA_PATH) as f:
            meta = json.load(f)
    indices = meta['indices']
    lookback = meta.get('lookback', 60)

    # 加载数据
    if price_dfs is None:
        if data_dir is None:
            raise ValueError('需要提供 data_dir 或 price_dfs')
        price_dfs = _load_and_align(data_dir)
    if not price_dfs:
        raise ValueError('无有效数据')

    # 过滤到训练时用到的指数
    price_dfs = {k: v for k, v in price_dfs.items() if k in indices}
    indices = sorted(price_dfs.keys())

    # ── LGB 推理 ──
    if not _preloaded_models:
        if verbose: print('[predict] 加载 LGB...')
        lgb_model = lgb.Booster(model_file=str(LGB_WEIGHTS_PATH))
    lgb_cols = meta.get('lgb_cols', [])

    if _prebuilt_df_feat is not None:
        df_feat = _prebuilt_df_feat
    else:
        df_feat = _build_lgb_features(price_dfs, indices)

    # 取目标日期（或最新一天）的 8 行数据（每个指数一行）
    if _target_date is not None:
        target = pd.Timestamp(_target_date)
        date_feat = df_feat[df_feat['date'] == target]
    else:
        latest_date = df_feat['date'].max()
        date_feat = df_feat[df_feat['date'] == latest_date]
    if len(date_feat) < len(indices):
        # 退而求其次
        dates_unique = sorted(df_feat['date'].unique(), reverse=True)
        for d in dates_unique:
            date_feat = df_feat[df_feat['date'] == d]
            if len(date_feat) >= len(indices):
                break
    lgb_scores = lgb_model.predict(date_feat[lgb_cols].values)

    # ── LSTM 推理 ──
    if not _preloaded_models:
        if verbose: print('[predict] 加载 LSTM...')
    close_map = {idx: price_dfs[idx]['close'].values for idx in indices}
    n_days = len(close_map[indices[0]])
    n_idx = len(indices)

    X_lstm_full, _, _ = _build_lstm_sequences(price_dfs, indices, lookback, forward=20)
    if X_lstm_full is None:
        raise ValueError('LSTM 数据不足')

    if _preloaded_models:
        lstm_model = _preloaded_models['lstm_model']
    else:
        lstm_model = IndexLSTMWithAttention(n_indices=n_idx, feat_dim=X_lstm_full.shape[-1])
        lstm_model.load_state_dict(torch.load(LSTM_WEIGHTS_PATH, map_location='cpu'))
        lstm_model.eval()

    with torch.no_grad():
        last_seq = X_lstm_full[-1:]  # (1, 8, 60, 32)
        lstm_out = lstm_model(torch.FloatTensor(last_seq))  # (1, 8)
        lstm_scores = lstm_out.squeeze(0).numpy()

    # ── 融合得分（60% LSTM + 40% LGB） ──
    # 用 softmax 归一化到可比较尺度
    def softmax(x):
        e = np.exp(x - x.max())
        return e / e.sum()

    lgb_norm = softmax(lgb_scores)
    lstm_norm = softmax(lstm_scores)
    blended = 0.6 * lstm_norm + 0.4 * lgb_norm

    result = {idx: float(blended[i]) for i, idx in enumerate(indices)}

    if return_full:
        return {
            'scores': result,
            'lgb_raw': {idx: float(lgb_scores[i]) for i, idx in enumerate(indices)},
            'lstm_raw': {idx: float(lstm_scores[i]) for i, idx in enumerate(indices)},
            'indices': indices,
        }
    return result


# ============ 冒烟测试 ============
if __name__ == '__main__':
    print('=== adapter 冒烟测试 ===')
    DATA_DIR = Path(__file__).resolve().parent.parent.parent / '数据'
    # 如果已有权重，直接测 predict
    if METADATA_PATH.exists():
        result = predict(data_dir=str(DATA_DIR))
        print(f'得分: {result}')
    else:
        print('无已训练模型，请先运行 train()')
        print(f'  python -c "from model.adapter import train; train(str(DATA_DIR))"')
