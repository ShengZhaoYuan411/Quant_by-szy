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
# 直接从 v5.5.0 导入特征工程和模型定义
_V5_DIR = Path(__file__).resolve().parent.parent.parent / '模型' / 'v5.5.0_分批建仓'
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


def _prepare_lgb(price_dfs, indices, lookback=60, forward=20):
    """准备 LGB 训练数据（直接使用 _build_lgb_features 输出的 DataFrame）"""
    df_feat = _build_lgb_features(price_dfs, indices)
    if df_feat is None or len(df_feat) < 100:
        return None, None, None, None

    lgb_cols = ['mom_5', 'mom_10', 'mom_20', 'mom_60', 'mom_120',
                'vol_20', 'vol_ratio', 'ma_cross_5_20', 'ma_cross_10_60', 'drawdown_20',
                'cs_mom_5', 'cs_mom_10', 'cs_mom_20', 'cs_mom_60', 'cs_mom_120',
                'cs_vol_20', 'cs_vol_ratio', 'cs_ma_cross_5_20', 'cs_ma_cross_10_60', 'cs_drawdown_20']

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

    # ── 1. LGB 训练 ──
    print('[train] 准备 LGB 数据...')
    X_lgb, y_lgb, group, lgb_cols = _prepare_lgb(price_dfs, indices, lookback, forward)
    if X_lgb is None:
        return {'error': 'LGB 数据不足'}

    params = lgb_params or {
        'objective': 'lambdarank',
        'metric': 'ndcg',
        'ndcg_eval_at': [3],
        'boosting_type': 'gbdt',
        'num_leaves': 63,
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'min_data_in_leaf': 50,
        'verbosity': -1,
        'num_threads': 8,
        'seed': 42,
    }

    print(f'[train] LGB 训练: {len(X_lgb)} 样本...')
    lgb_model = lgb.LGBMRanker(**params)
    lgb_model.fit(X_lgb, y_lgb, group=group)
    lgb_model.booster_.save_model(str(LGB_WEIGHTS_PATH))
    print(f'[train] LGB 已保存: {LGB_WEIGHTS_PATH}')

    # ── 2. LSTM 训练 ──
    print('[train] 准备 LSTM 数据...')
    X_lstm, y_lstm, dates_lstm = _build_lstm_sequences(price_dfs, indices, lookback, forward)
    if X_lstm is None:
        return {'error': 'LSTM 数据不足'}

    n_idx = len(indices)
    feat_dim = X_lstm.shape[-1]
    model = IndexLSTMWithAttention(n_indices=n_idx, feat_dim=feat_dim)

    # 拆分训练/验证
    split = int(len(X_lstm) * 0.85)
    train_X, val_X = X_lstm[:split], X_lstm[split:]
    train_y, val_y = y_lstm[:split], y_lstm[split:]

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    criterion = nn.CrossEntropyLoss()

    print(f'[train] LSTM 训练: {len(train_X)} 样本, {lstm_epochs} epochs...')
    for epoch in range(lstm_epochs):
        model.train()
        perm = np.random.permutation(len(train_X))
        epoch_loss = 0
        for i in range(0, len(train_X), 64):
            batch_idx = perm[i:i + 64]
            bx = torch.FloatTensor(train_X[batch_idx])
            by = torch.LongTensor(train_y[batch_idx])
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        # 验证
        model.eval()
        with torch.no_grad():
            val_out = model(torch.FloatTensor(val_X))
            val_loss = criterion(val_out, torch.LongTensor(val_y))
            val_acc = (val_out.argmax(1) == torch.LongTensor(val_y)).float().mean().item()
        print(f'  epoch {epoch+1}/{lstm_epochs}  loss={epoch_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}')

    torch.save(model.state_dict(), LSTM_WEIGHTS_PATH)
    print(f'[train] LSTM 已保存: {LSTM_WEIGHTS_PATH}')

    # ── 保存元数据 ──
    meta = {
        'indices': indices,
        'trained_at': datetime.now().isoformat(),
        'lookback': lookback,
        'forward': forward,
        'lgb_samples': len(X_lgb),
        'lstm_samples': len(X_lstm),
        'lgb_cols': lgb_cols,
    }
    with open(METADATA_PATH, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f'[train] 完成。模型权重已保存。')

    return {'indices': indices, 'lgb_samples': len(X_lgb), 'lstm_samples': len(X_lstm)}


def predict(data_dir=None, price_dfs=None, return_full=False):
    """
    加载已训练的模型 → 输出 8 指数得分。
    输入: data_dir (从 CSV 读) 或 price_dfs (直接从内存传入)
    输出: dict {idx: score}
    """
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f'模型未训练，请先运行 train()。路径: {METADATA_PATH}')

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
    print('[predict] 加载 LGB...')
    lgb_model = lgb.Booster(model_file=str(LGB_WEIGHTS_PATH))
    lgb_cols = meta.get('lgb_cols', [])
    df_feat = _build_lgb_features(price_dfs, indices)

    # 取最新一天的 8 行数据（每个指数一行）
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
    print('[predict] 加载 LSTM...')
    close_map = {idx: price_dfs[idx]['close'].values for idx in indices}
    n_days = len(close_map[indices[0]])
    n_idx = len(indices)

    # 只取最后 lookback 天
    X_lstm_full, _, _ = _build_lstm_sequences(price_dfs, indices, lookback, forward=20)
    if X_lstm_full is None:
        raise ValueError('LSTM 数据不足')

    model = IndexLSTMWithAttention(n_indices=n_idx, feat_dim=X_lstm_full.shape[-1])
    model.load_state_dict(torch.load(LSTM_WEIGHTS_PATH, map_location='cpu'))
    model.eval()

    with torch.no_grad():
        last_seq = X_lstm_full[-1:]  # (1, 8, 60, 32)
        lstm_out = model(torch.FloatTensor(last_seq))  # (1, 8)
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
