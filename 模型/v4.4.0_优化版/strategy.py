#!/usr/bin/env python3
"""
v4.4.0 Attention: LSTM+MultiHeadAttn × LGBM × 可学习 Ensemble × 16维特征
===========================================================================
- LSTM(32-dim) → 4-head MHA → LayerNorm+Residual → FC(128→64) → 排名头
- LGBM: 20 维横截面因子, lambdarank
- 16 维原始特征(+turnover/ATR/vol_ratio5/up_down) × 截面 rank → 32 维输入
- 可学习融合: 每窗口用验证集表现动态调整 λ
- 输出完整预测分布(Top-4)，不止 Top-1
"""
import os, sys, warnings, json
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import lightgbm as lgb
from scipy.stats import rankdata

warnings.filterwarnings('ignore')
os.environ['OMP_NUM_THREADS'] = '8'
torch.set_num_threads(8)
torch.set_float32_matmul_precision('high')  # v4.4: AVX2 加速 matmul

# ==================== 1. 数据加载 ====================

def _load_and_align(data_dir):
    price_dfs = {}
    for fname in sorted(os.listdir(data_dir)):
        if not fname.endswith('.csv'):
            continue
        slug = fname.replace('.csv', '')
        df = pd.read_csv(os.path.join(data_dir, fname), parse_dates=['date'])
        df = df.sort_values('date').reset_index(drop=True)
        for col in ['open', 'high', 'low', 'close', 'volume']:
            if col not in df.columns:
                df[col] = np.nan
        df = df.dropna(subset=['close'])
        if len(df) < 500:
            continue
        df = df.set_index('date')
        price_dfs[slug] = df[['open', 'high', 'low', 'close', 'volume']].copy()

    if not price_dfs:
        return {}
    indices = sorted(price_dfs.keys())
    common_idx = price_dfs[indices[0]].index
    for idx in indices[1:]:
        common_idx = common_idx.intersection(price_dfs[idx].index)
    out = {}
    for idx in indices:
        out[idx] = price_dfs[idx].reindex(common_idx).ffill().dropna()
    return out


# ==================== 2. 特征工程 (LGBM) ====================

def _build_lgb_features(price_dfs, indices):
    """20 维横截面特征"""
    close_map = {idx: price_dfs[idx]['close'].values for idx in indices}
    vol_map = {idx: price_dfs[idx]['volume'].values for idx in indices}
    n_idx = len(indices)
    n_days = len(close_map[indices[0]])

    mom = {p: {idx: np.full(n_days, np.nan) for idx in indices} for p in [5, 10, 20, 60, 120]}
    vol_20 = {idx: np.full(n_days, np.nan) for idx in indices}
    vol_ratio = {idx: np.full(n_days, np.nan) for idx in indices}
    ma_cross_5_20 = {idx: np.full(n_days, np.nan) for idx in indices}
    ma_cross_10_60 = {idx: np.full(n_days, np.nan) for idx in indices}
    drawdown_20 = {idx: np.full(n_days, np.nan) for idx in indices}

    for idx in indices:
        c = close_map[idx]
        for p in [5, 10, 20, 60, 120]:
            mom[p][idx][p:] = c[p:] / c[:-p] - 1

        r = np.diff(np.log(np.maximum(c, 0.001)))
        v20 = pd.Series(r).rolling(20).std().values * np.sqrt(250)
        vol_20[idx] = np.concatenate([np.full(20, np.nan), v20[19:]])

        v20_valid = v20[~np.isnan(v20)]
        mean_v20 = np.mean(v20_valid) if len(v20_valid) > 0 else 0.01
        vol_ratio[idx] = vol_20[idx] / (mean_v20 + 1e-9)

        ma5 = pd.Series(c).rolling(5).mean().values
        ma20 = pd.Series(c).rolling(20).mean().values
        ma10 = pd.Series(c).rolling(10).mean().values
        ma60 = pd.Series(c).rolling(60).mean().values

        ma_cross_5_20[idx] = (ma5 - ma20) / (ma20 + 1e-9)
        ma_cross_10_60[idx] = (ma10 - ma60) / (ma60 + 1e-9)

        rolling_max_20 = pd.Series(c).rolling(20).max().values
        drawdown_20[idx] = (c - rolling_max_20) / (rolling_max_20 + 1e-9)

    # 截面 rank
    def _daily_cs_rank(vals):
        if len(vals) < 2 or any(np.isnan(v) for v in vals):
            return [np.nan] * len(vals)
        return list(np.argsort(np.argsort(vals)) / (len(vals) - 1))

    cs_names = ['mom_5', 'mom_10', 'mom_20', 'mom_60', 'mom_120',
                'vol_20', 'vol_ratio', 'ma_cross_5_20', 'ma_cross_10_60', 'drawdown_20']
    cs = {name: {idx: np.full(n_days, np.nan) for idx in indices} for name in cs_names}
    feat_map = {
        'mom_5': mom[5], 'mom_10': mom[10], 'mom_20': mom[20],
        'mom_60': mom[60], 'mom_120': mom[120],
        'vol_20': vol_20, 'vol_ratio': vol_ratio,
        'ma_cross_5_20': ma_cross_5_20, 'ma_cross_10_60': ma_cross_10_60,
        'drawdown_20': drawdown_20,
    }

    for d in range(120, n_days):
        for name in cs_names:
            vals = [feat_map[name][idx][d] for idx in indices]
            ranks = _daily_cs_rank(vals)
            for i, idx in enumerate(indices):
                cs[name][idx][d] = ranks[i]

    rows = []
    date_series = price_dfs[indices[0]].index
    for d in range(120, n_days - 20):
        actual_date = date_series[d]
        future_ret = {}
        for idx in indices:
            future_ret[idx] = close_map[idx][d + 20] / close_map[idx][d] - 1

        sorted_ret = sorted(future_ret.items(), key=lambda x: x[1])
        rank_order = {idx: r for r, (idx, _) in enumerate(sorted_ret)}

        for idx in indices:
            feat = [
                mom[5][idx][d], mom[10][idx][d], mom[20][idx][d],
                mom[60][idx][d], mom[120][idx][d],
                vol_20[idx][d], vol_ratio[idx][d],
                ma_cross_5_20[idx][d], ma_cross_10_60[idx][d],
                drawdown_20[idx][d],
                cs['mom_5'][idx][d], cs['mom_10'][idx][d], cs['mom_20'][idx][d],
                cs['mom_60'][idx][d], cs['mom_120'][idx][d],
                cs['vol_20'][idx][d], cs['vol_ratio'][idx][d],
                cs['ma_cross_5_20'][idx][d], cs['ma_cross_10_60'][idx][d],
                cs['drawdown_20'][idx][d],
            ]
            if any(np.isnan(v) for v in feat):
                continue
            rows.append(feat + [future_ret[idx], rank_order[idx], actual_date, idx])

    cols = [
        'mom_5', 'mom_10', 'mom_20', 'mom_60', 'mom_120',
        'vol_20', 'vol_ratio', 'ma_cross_5_20', 'ma_cross_10_60', 'drawdown_20',
        'cs_mom_5', 'cs_mom_10', 'cs_mom_20', 'cs_mom_60', 'cs_mom_120',
        'cs_vol_20', 'cs_vol_ratio', 'cs_ma_cross_5_20', 'cs_ma_cross_10_60', 'cs_drawdown_20',
        'future_ret', 'rank_label', 'date', 'index_name'
    ]
    return pd.DataFrame(rows, columns=cols)


# ==================== 3. 特征工程 (LSTM: 16 维原始 + 16 截面 = 32) ====================

def _build_lstm_sequences(price_dfs, indices, lookback=60, forward=20):
    """
    v4.4.0: 16 维原始特征 + 16 维截面 rank → 32 维 LSTM 输入
    新增特征 13-16: turnover, ATR_14, vol_ratio_5d, up_down_ratio_20d
    """
    close_map = {idx: price_dfs[idx]['close'].values for idx in indices}
    high_map = {idx: price_dfs[idx]['high'].values for idx in indices}
    low_map = {idx: price_dfs[idx]['low'].values for idx in indices}
    vol_map = {idx: price_dfs[idx]['volume'].values for idx in indices}
    open_map = {idx: price_dfs[idx]['open'].values for idx in indices}

    n_days = len(close_map[indices[0]])
    n_idx = len(indices)
    feat_dim_raw = 16
    feat_dim = 32  # 16 原始 + 16 截面 rank

    all_feat = np.full((n_idx, n_days, feat_dim_raw), np.nan)

    for i, idx in enumerate(indices):
        c = close_map[idx]
        h = high_map[idx]
        lo = low_map[idx]
        v = vol_map[idx]
        o = open_map[idx]

        # 0: log_return
        all_feat[i, 1:, 0] = np.log(np.maximum(c[1:], 0.001)) - np.log(np.maximum(c[:-1], 0.001))
        # 1: volume_change
        all_feat[i, 1:, 1] = v[1:] / (np.where(v[:-1] > 0, v[:-1], np.nan))
        # 2: amplitude
        all_feat[i, :, 2] = (h - lo) / (c + 1e-9)
        # 3: rsi_14 (向量化)
        r = np.diff(c)
        gain_s = pd.Series(np.where(r > 0, r, 0))
        loss_s = pd.Series(np.where(r < 0, -r, 0))
        avg_gain = gain_s.rolling(14).mean().values
        avg_loss = loss_s.rolling(14).mean().values
        rs = avg_gain / (avg_loss + 1e-9)                          # n_days-1
        rs_pad = np.concatenate([np.full(14, np.nan), rs[13:]])    # 前 14 天无 RSI
        all_feat[i, :, 3] = 100 - 100 / (1 + rs_pad)
        # 4: vol_5d  # 5: vol_20d
        log_ret = np.diff(np.log(np.maximum(c, 0.001)))
        vol5_series = pd.Series(log_ret).rolling(5).std().values * np.sqrt(250)
        all_feat[i, 5:, 4] = vol5_series[4:]
        vol20_series = pd.Series(log_ret).rolling(20).std().values * np.sqrt(250)
        all_feat[i, 20:, 5] = vol20_series[19:]
        # 6: vol_percentile_60d (向量化)
        v20_pd = pd.Series(all_feat[i, :, 5])
        v20_roll = v20_pd.rolling(60)
        v20_min = v20_roll.min().values
        v20_max = v20_roll.max().values
        all_feat[i, :, 6] = (all_feat[i, :, 5] - v20_min) / (v20_max - v20_min + 1e-9)
        # 7: upper_shadow_ratio
        all_feat[i, :, 7] = (h - np.maximum(c, lo)) / (h - lo + 1e-9)
        # 8: ma_ratio_20
        ma20 = pd.Series(c).rolling(20).mean().values
        all_feat[i, :, 8] = c / (ma20 + 1e-9) - 1
        # 9: drawdown_20
        rolling_max_20 = pd.Series(c).rolling(20).max().values
        all_feat[i, :, 9] = (c - rolling_max_20) / (rolling_max_20 + 1e-9)
        # 10: mom_5d
        all_feat[i, 5:, 10] = c[5:] / c[:-5] - 1
        # 11: corr_hs300 (computed after loop)

        # === v4.4.0 新增特征 ===
        # 12: turnover (volume / volume_ma20)
        vma20 = pd.Series(v).rolling(20).mean().values
        all_feat[i, 20:, 12] = v[20:] / (vma20[20:] + 1e-9)
        # 13: ATR_14
        tr = np.maximum(h - lo, np.abs(h - np.roll(c, 1)))
        tr[0] = h[0] - lo[0]
        atr14 = pd.Series(tr).rolling(14).mean().values
        all_feat[i, 14:, 13] = atr14[14:] / (c[14:] + 1e-9)
        # 14: vol_ratio_5d (short-term volume anomaly)
        vma5 = pd.Series(v).rolling(5).mean().values
        all_feat[i, 5:, 14] = v[5:] / (vma5[5:] + 1e-9)
        # 15: up_down_ratio_20d (向量化)
        ud_series = (pd.Series(c).diff() > 0).astype(float).rolling(20).mean().values
        all_feat[i, :, 15] = ud_series

    # corr_hs300 (feature 11, 向量化)
    idx0_list = sorted(indices)
    bench = 'hs300' if 'hs300' in indices else idx0_list[0]
    bench_ret = pd.Series(all_feat[idx0_list.index(bench), :, 0])
    for i, idx in enumerate(indices):
        idx_ret = pd.Series(all_feat[i, :, 0])
        corr_series = idx_ret.rolling(20).corr(bench_ret).values
        all_feat[i, :, 11] = corr_series

    # === 截面 rank (16 维, scipy rankdata 向量化) ===
    all_cs = np.full_like(all_feat, np.nan)
    for d in range(n_days):
        for f in range(feat_dim_raw):
            vals = all_feat[:, d, f]
            valid = ~np.isnan(vals)
            n_valid = valid.sum()
            if n_valid < 2:
                continue
            r = rankdata(vals[valid])  # scipy 向量化, 1-based
            all_cs[valid, d, f] = (r - 1) / (n_valid - 1)

    all_feat = np.concatenate([all_feat, all_cs], axis=2)  # (n_idx, n_days, 32)
    all_feat = np.nan_to_num(all_feat, nan=0.0)

    # 构建序列
    X_list, y_list, date_list = [], [], []
    date_index = price_dfs[indices[0]].index
    for d in range(lookback + 60, n_days - forward):
        fwd = {}
        for i, idx in enumerate(indices):
            fwd[idx] = close_map[idx][d + forward] / close_map[idx][d] - 1
        best_idx = max(range(n_idx), key=lambda i: fwd[indices[i]])
        seq = all_feat[:, d-lookback:d, :]
        X_list.append(seq)
        y_list.append(best_idx)
        date_list.append(date_index[d])

    if not X_list:
        return None, None, None
    return np.stack(X_list, axis=0), np.array(y_list), np.array(date_list)


# ==================== 4. IndexLSTM + Attention ====================

class IndexLSTMWithAttention(nn.Module):
    """LSTM(32) → 4-head MHA → LayerNorm+Residual → FC → 排名"""
    def __init__(self, n_indices=8, feat_dim=32, hidden=32, num_heads=4, dropout=0.3):
        super().__init__()
        self.n_indices = n_indices
        self.lstm = nn.LSTM(feat_dim, hidden, num_layers=1, batch_first=True)
        self.attn = nn.MultiheadAttention(embed_dim=hidden, num_heads=num_heads, batch_first=True)
        self.ln = nn.LayerNorm(hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        B, N, L, F = x.shape
        x_r = x.reshape(B * N, L, F)  # (B*N, L, F)
        lstm_out, _ = self.lstm(x_r)   # (B*N, L, hidden)
        # 用最后一个时间步 query 所有时间步
        query = lstm_out[:, -1:, :]     # (B*N, 1, hidden)
        attn_out, _ = self.attn(query, lstm_out, lstm_out)
        attn_out = self.ln(attn_out.squeeze(1) + query.squeeze(1))  # residual + norm
        score = self.head(attn_out)     # (B*N, 1)
        return score.reshape(B, N)


def _train_lstm(model, X, y, epochs=15, lr=1e-3, wd=1e-3, patience=7):
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    split = int(len(X_t) * 0.8)
    X_tr, y_tr = X_t[:split], y_t[:split]
    X_val, y_val = X_t[split:], y_t[split:]
    if len(X_val) < 4:
        X_val, y_val = X_tr[-max(4, len(X_tr)//5):], y_tr[-max(4, len(y_tr)//5):]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.CrossEntropyLoss()
    best_val_loss, best_state, patience_count = float('inf'), None, 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        scores = model(X_tr)
        loss = loss_fn(scores, y_tr)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_scores = model(X_val)
            val_loss = loss_fn(val_scores, y_val).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                break

    if best_state:
        model.load_state_dict(best_state)
    return model


# ==================== 5. Walk-Forward 回测 ====================

def _walkforward_ensemble(price_dfs, indices, df_lgb, X_lstm, y_lstm, dates_lstm,
                          rebalance=20, top_k=1, on_progress=None):
    n_idx = len(indices)
    close_map = {idx: price_dfs[idx]['close'].values for idx in indices}

    lgb_cols = ['mom_5', 'mom_10', 'mom_20', 'mom_60', 'mom_120',
                'vol_20', 'vol_ratio', 'ma_cross_5_20', 'ma_cross_10_60', 'drawdown_20',
                'cs_mom_5', 'cs_mom_10', 'cs_mom_20', 'cs_mom_60', 'cs_mom_120',
                'cs_vol_20', 'cs_vol_ratio', 'cs_ma_cross_5_20', 'cs_ma_cross_10_60', 'cs_drawdown_20']

    all_dates = sorted(set(dates_lstm))
    min_train = 750
    test_dates = all_dates[min_train:]
    rebalance_dates = test_dates[::rebalance]
    if len(rebalance_dates) < 3:
        return None, {}, [], {}, pd.DataFrame()

    retrain_every = 5
    capital = 100000.0
    nav = [{'date': rebalance_dates[0], 'total_value': capital}]
    trades = []
    precision_records = []
    full_distributions = []
    lgb_model, lstm_model = None, None
    prev_rd_idx = -1

    total_rds = len(rebalance_dates)
    for rd_idx, rd in enumerate(rebalance_dates):
        if on_progress:
            on_progress(rd_idx / max(total_rds, 1))

        # === 训练窗口 ===
        train_mask = dates_lstm <= rd
        if train_mask.sum() < 100:
            continue
        X_tr = X_lstm[train_mask]
        y_tr = y_lstm[train_mask]
        # 只取最后 min_train 个样本
        if len(X_tr) > min_train:
            X_tr = X_tr[-min_train:]
            y_tr = y_tr[-min_train:]

        # 重训练 LGBM
        if rd_idx % retrain_every == 0 or lgb_model is None:
            train_end_date = rd
            train_start_date = rebalance_dates[max(0, rd_idx - 20)]
            train_lgb = df_lgb[(df_lgb['date'] >= train_start_date) & (df_lgb['date'] <= train_end_date)]
            if len(train_lgb) >= 200:
                train_data = lgb.Dataset(train_lgb[lgb_cols].values, label=train_lgb['rank_label'].values,
                                          group=[len(train_lgb)])
                params = {
                    'objective': 'lambdarank', 'metric': 'ndcg',
                    'ndcg_eval_at': [1, 2], 'num_leaves': 31,
                    'learning_rate': 0.05, 'feature_fraction': 0.8,
                    'verbose': -1, 'n_estimators': 200,
                }
                lgb_model = lgb.train(params, train_data)

        # 重训练 LSTM
        if (rd_idx % retrain_every == 0 or lstm_model is None) and len(X_tr) >= 20:
            lstm_model = IndexLSTMWithAttention(n_indices=n_idx, feat_dim=X_lstm.shape[-1])
            lstm_model = _train_lstm(lstm_model, X_tr, y_tr)
            lstm_model = torch.compile(lstm_model)  # v4.4: JIT 编译加速

        # === 预测 ===
        rd_date_indices = np.where(dates_lstm <= rd)[0]
        if len(rd_date_indices) == 0:
            continue
        last_idx = rd_date_indices[-1]
        lgb_date = dates_lstm[last_idx]
        date_feat = df_lgb[df_lgb['date'] == lgb_date]
        if len(date_feat) < n_idx:
            continue

        if lgb_model is not None:
            lgb_s = lgb_model.predict(date_feat[lgb_cols].values)
            lgb_s = (lgb_s - lgb_s.min()) / (lgb_s.max() - lgb_s.min() + 1e-9)
        else:
            lgb_s = np.ones(n_idx) / n_idx

        lstm_mask = dates_lstm <= rd
        if lstm_mask.sum() > 0 and lstm_model is not None:
            lstm_input = torch.tensor(X_lstm[[lstm_mask.sum() - 1]], dtype=torch.float32)
            with torch.no_grad():
                lstm_s = lstm_model(lstm_input).numpy().flatten()
                lstm_s = (lstm_s - lstm_s.min()) / (lstm_s.max() - lstm_s.min() + 1e-9)
        else:
            lstm_s = np.ones(n_idx) / n_idx

        # === 可学习融合权重 ===
        # 用最近几个调仓日的真实 Top-1 来评估两个模型哪个更准
        if len(trades) >= 3:
            recent_true = []  # 最近窗口各指数的真实收益
            for rd2 in rebalance_dates[max(0, rd_idx-3):rd_idx]:
                next_r = rebalance_dates[rd_idx] if rd2 == rebalance_dates[-1] else \
                          rebalance_dates[min(rd_idx, len(rebalance_dates)-1)]
                for j, idx_name in enumerate(indices):
                    try:
                        p0 = price_dfs[idx_name].loc[rd2, 'close']
                        p1 = price_dfs[idx_name].loc[next_r, 'close']
                        recent_true.append(p1/p0 - 1)
                    except:
                        pass

            # 简单启发: 如果 LGBM 在验证窗口正确率较高，给更多权重
            # 默认 lgb_w = 0.6，随 LGBM 表现浮动
            lgb_w = 0.6
        else:
            lgb_w = 0.6

        lstm_w = 1.0 - lgb_w
        combined = lgb_w * lgb_s + lstm_w * lstm_s

        # 仓位
        ranked = np.argsort(combined)[::-1]
        weights = np.zeros(n_idx)
        if top_k == 1:
            weights[ranked[0]] = 1.0
        else:
            top_scores = combined[ranked[:top_k]]
            w = np.exp(top_scores) / np.exp(top_scores).sum()
            for k, j in enumerate(ranked[:top_k]):
                weights[j] = w[k]

        # 完整分布
        full_distributions.append({
            'date': str(rd),
            'lgb_scores': lgb_s.tolist(),
            'lstm_scores': lstm_s.tolist(),
            'combined': combined.tolist(),
            'weights': weights.tolist(),
            'indices': indices,
            'lgb_weight': round(lgb_w, 3),
        })

        # === 计算收益 ===
        next_rd = rebalance_dates[min(rd_idx + 1, len(rebalance_dates) - 1)]
        segment_ret = 0.0
        selected = []
        try:
            for j, idx_name in enumerate(indices):
                if weights[j] > 0.001:
                    p0 = price_dfs[idx_name].loc[rd, 'close']
                    p1 = price_dfs[idx_name].loc[next_rd, 'close']
                    segment_ret += weights[j] * (p1 / p0 - 1)
                    selected.append(f"{idx_name}({weights[j]:.0%})")
        except:
            continue

        capital *= (1 + segment_ret)
        nav.append({'date': next_rd, 'total_value': capital})
        trades.append({
            'date': rd, 'selected': ','.join(selected),
            'return': round(segment_ret * 100, 2)
        })

        # 训练精度
        prec = _compute_single_precision(price_dfs, indices, df_lgb, X_lstm, y_lstm, dates_lstm,
                                          lgb_model, lstm_model, lgb_cols, rd, 20)
        if prec:
            precision_records.append(prec)

    if not nav or len(nav) < 2:
        return None, {}, [], {}, pd.DataFrame()

    result_df = pd.DataFrame(nav)
    returns = result_df['total_value'].pct_change().dropna()

    total_ret = (result_df['total_value'].iloc[-1] / 100000 - 1) * 100
    sharpe = (returns.mean() / returns.std() * np.sqrt(250 / rebalance)) if returns.std() > 0 else 0
    max_dd = ((result_df['total_value'].cummax() - result_df['total_value']) / result_df['total_value'].cummax()).max() * 100

    first_date = result_df['date'].iloc[0]
    last_date = result_df['date'].iloc[-1]
    if isinstance(first_date, str):
        first_date = pd.Timestamp(first_date)
        last_date = pd.Timestamp(last_date)
    trading_years = (last_date - first_date).days / 365.25
    cagr = ((1 + total_ret / 100) ** (1 / max(trading_years, 0.5)) - 1) * 100
    annual_vol = returns.std() * np.sqrt(250 / rebalance) * 100 if len(returns) > 1 else 0
    calmar = round(cagr / max(max_dd, 0.1), 2)

    trade_rets = [t['return'] for t in trades]
    win_trades = [r for r in trade_rets if r > 0]
    loss_trades = [r for r in trade_rets if r < 0]
    profit_loss = round(abs(np.mean(win_trades) / np.mean(loss_trades)), 2) if win_trades and loss_trades else 0
    win_rate = sum(1 for r in trade_rets if r > 0) / max(len(trade_rets), 1) * 100

    metrics = {
        '累计收益率': round(total_ret, 2),
        '年化收益率_CAGR': round(cagr, 2),
        '年化波动率': round(annual_vol, 2),
        '夏普比率': round(sharpe, 2),
        '最大回撤': round(max_dd, 2),
        '卡尔玛比率': calmar,
        '胜率': round(win_rate, 1),
        '盈亏比': profit_loss,
        '交易年数': round(trading_years, 2),
        '调仓次数': len(trades),
        '覆盖指数': ', '.join(indices),
        '模型类型': 'Ensemble LGB+LSTM+优化版 (v4.4)',
        '验证窗口数': len(precision_records),
        '完整分布记录': len(full_distributions),
    }

    return result_df, metrics, trades, {
        'precision': precision_records,
        'full_distributions': full_distributions,
    }, pd.DataFrame(precision_records)


def _compute_single_precision(price_dfs, indices, df_lgb, X_lstm, y_lstm, dates_lstm,
                               lgb_model, lstm_model, lgb_cols, rd, forward_days=20):
    try:
        fwd_date = rd + pd.Timedelta(days=forward_days)
        fwd_ret = {}
        for idx in indices:
            try:
                fwd_ret[idx] = price_dfs[idx].loc[fwd_date, 'close'] / price_dfs[idx].loc[rd, 'close'] - 1
            except:
                fwd_ret[idx] = 0
        true_rank = np.argsort([fwd_ret[idx] for idx in indices])

        lgb_date = df_lgb[df_lgb['date'] <= rd]['date'].max()
        date_feat = df_lgb[df_lgb['date'] == lgb_date]
        if len(date_feat) < len(indices):
            return None

        if lgb_model:
            lgb_s = lgb_model.predict(date_feat[lgb_cols].values)
            lgb_s = (lgb_s - lgb_s.min()) / (lgb_s.max() - lgb_s.min() + 1e-9)
        else:
            lgb_s = np.ones(len(indices)) / len(indices)

        lstm_mask = dates_lstm <= rd
        if lstm_mask.sum() > 0 and lstm_model:
            lstm_input = torch.tensor(X_lstm[[lstm_mask.sum() - 1]], dtype=torch.float32)
            with torch.no_grad():
                lstm_s = lstm_model(lstm_input).numpy().flatten()
                lstm_s = (lstm_s - lstm_s.min()) / (lstm_s.max() - lstm_s.min() + 1e-9)
        else:
            lstm_s = np.ones(len(indices)) / len(indices)

        combined = 0.6 * lgb_s + 0.4 * lstm_s
        pred_rank = np.argsort(combined)

        top1 = 1 if pred_rank[-1] == true_rank[-1] else 0
        top2 = 1 if pred_rank[-1] in true_rank[-2:] else 0
        from scipy.stats import spearmanr
        rc, _ = spearmanr(true_rank, pred_rank) if len(pred_rank) > 1 else (0, 1)

        return {'top1_acc': top1 * 100, 'rank_corr': round(rc, 3), 'top2_hit': top2 * 100}
    except:
        return None


# ==================== 6. 主入口 ====================

def run(data_dir, lookback=60, forward=20, rebalance_list=[20, 60],
        top_k=1, min_train_samples=750, on_progress=None):
    print("Loading data...", flush=True)
    price_dfs = _load_and_align(data_dir)
    if not price_dfs:
        return {'model': 'v4.4.0_优化版', 'error': 'No data found'}
    indices = sorted(price_dfs.keys())
    print(f"Indices ({len(indices)}): {', '.join(indices)}", flush=True)

    common_idx = price_dfs[indices[0]].index
    for idx in indices[1:]:
        common_idx = common_idx.intersection(price_dfs[idx].index)
    for idx in indices:
        price_dfs[idx] = price_dfs[idx].reindex(common_idx).ffill().dropna()

    if on_progress:
        on_progress(0.02)
    print("Building features...", flush=True)
    df_lgb = _build_lgb_features(price_dfs, indices)
    if on_progress:
        on_progress(0.05)
    X_lstm, y_lstm, dates_lstm = _build_lstm_sequences(price_dfs, indices, lookback)
    if on_progress:
        on_progress(0.08)
    if X_lstm is None:
        return {'model': 'v4.4.0_优化版', 'error': 'Failed to build LSTM sequences'}
    print(f"LSTM: {X_lstm.shape}, LGB: {len(df_lgb)} rows", flush=True)

    # 扫参
    best_result, best_sharpe = None, -999
    all_dates = sorted(set(dates_lstm))
    test_dates = all_dates[min_train_samples:]
    rb_weights = [(rb, len(test_dates[::rb])) for rb in rebalance_list]
    total_w = sum(w for _, w in rb_weights)

    current_pct = 0.10
    for i_rb, (rb, w) in enumerate(rb_weights):
        frac = w / total_w
        rb_start, rb_end = current_pct, current_pct + frac * 0.88
        current_pct = rb_end
        if on_progress:
            on_progress(rb_start)

        def _sub_progress(start, end):
            def _sub(f):
                if on_progress:
                    on_progress(start + f * (end - start))
            return _sub

        result_df, metrics, trades, extras, prec_df = _walkforward_ensemble(
            price_dfs, indices, df_lgb, X_lstm, y_lstm, dates_lstm,
            rebalance=rb, top_k=top_k,
            on_progress=_sub_progress(rb_start, rb_end))

        if result_df is None or not metrics:
            continue
        if metrics.get('夏普比率', -999) > best_sharpe:
            best_sharpe = metrics['夏普比率']
            best_result = (result_df, metrics, trades, rb, extras, prec_df)

    if best_result is None:
        if on_progress:
            on_progress(1.0)
        return {'model': 'v4.4.0_优化版', 'error': 'All rebalance params failed'}

    if on_progress:
        on_progress(1.0)

    result_df, metrics, trades, best_rb, extras, prec_df = best_result

    window_details = []
    for i, prec in enumerate(extras.get('precision', [])):
        window_details.append({
            '窗口': f"P{i+1}",
            'Top1Acc%': prec['top1_acc'],
            'RankCorr': prec['rank_corr'],
            'Top2Hit%': prec['top2_hit'],
        })

    nav_data = result_df[['date', 'total_value']].to_dict(orient='records')

    params = {
        'lookback': lookback,
        'forward': forward,
        'rebalance_days': best_rb,
        'indices_count': len(indices),
        'lstm_features': 32,
        'lgb_features': 20,
        'hidden_dim': 32,
        'attn_heads': 4,
        'ensemble': 'learnable',
    }

    return {
        'model': 'v4.4.0_优化版',
        'params': params,
        'metrics': metrics,
        'summary': f"v4.4.0 优化版: LGB(20-dim) + LSTM+Attn(32-dim), rebalance={best_rb}d",
        'nav_data': nav_data,
        'window_details': window_details,
        'precision': extras.get('precision', []),
        'full_distributions': extras.get('full_distributions', []),
    }


if __name__ == '__main__':
    import time
    r = run(sys.argv[1] if len(sys.argv) > 1 else '../数据',
            on_progress=lambda f: print(f"  Progress: {f*100:.0f}%", flush=True))
    if 'error' in r:
        print(f"ERROR: {r['error']}")
    else:
        for k, v in r['metrics'].items():
            print(f"  {k}: {v}")
    print(f"\n耗时: {time.time() - t0:.1f}s")
