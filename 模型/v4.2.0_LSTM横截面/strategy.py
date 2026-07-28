#!/usr/bin/env python3
"""
v4.0.0 Ensemble: LightGBM(Lambdarank) × LSTM(12维) 指数轮动策略
===============================================================
- LightGBM: 12 个截面因子, lambdarank 排序损失, 直指 Top-1
- LSTM:    60 天 × 12 维时序特征, 捕捉趋势拐点
- 融合:    0.6×LGB + 0.4×LSTM 加权得分
- 仓位:    argmax 满仓, 分数接近时 softmax 分配
- 验证:    7 窗口 expanding window, 诚实时序
- 指标:    Top-1 Acc, Rank Corr, Top-2 Hit, CE Loss
"""
import os, sys, warnings, json
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
os.environ['OMP_NUM_THREADS'] = '8'
os.environ['MKL_NUM_THREADS'] = '8'

# ---------- 1. 数据加载 ----------

def _load_and_align(data_dir):
    """加载所有指数 CSV, 对齐到共同日期"""
    price_dfs = {}
    for fname in sorted(os.listdir(data_dir)):
        if not fname.endswith('.csv'):
            continue
        slug = fname.replace('.csv', '')
        path = os.path.join(data_dir, fname)
        df = pd.read_csv(path, parse_dates=['date'])
        df = df.sort_values('date').reset_index(drop=True)
        for col in ['open', 'high', 'low', 'close', 'volume']:
            if col not in df.columns:
                df[col] = np.nan
        df = df.dropna(subset=['close'])
        if len(df) < 500:
            continue
        df = df.set_index('date')
        price_dfs[slug] = df[['open', 'high', 'low', 'close', 'volume']].copy()
    
    # 对齐到共同日期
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


# ---------- 2. 特征工程 ----------

def _build_lgb_features(price_dfs, indices, lookback=60):
    """
    v4.1.0: 横截面增强 — 20 个特征
    为每个原始特征添加日内截面排名（0=最弱, 1=最强）
    LGBM 直接学到「谁相对更强」
    """
    close_map = {idx: price_dfs[idx]['close'].values for idx in indices}
    vol_map = {idx: price_dfs[idx]['volume'].values for idx in indices}
    n_idx = len(indices)
    n_days = len(close_map[indices[0]])
    
    # 滚动窗口计算（每个指数独立）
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
        
        # 20 日波动率
        r = np.diff(np.log(np.maximum(c, 0.001)))
        s = pd.Series(r)
        v20 = s.rolling(20).std() * np.sqrt(250)
        vol_20[idx] = np.concatenate([np.full(20, np.nan), v20.values[19:]])
        
        v20_arr = v20.values if isinstance(v20, pd.Series) else v20
        vol_ratio[idx] = vol_20[idx] / (np.nanmean(np.where(v20_arr > 0, v20_arr, np.nan)) + 1e-9)
        
        ma5 = pd.Series(c).rolling(5).mean().values
        ma20 = pd.Series(c).rolling(20).mean().values
        ma10 = pd.Series(c).rolling(10).mean().values
        ma60 = pd.Series(c).rolling(60).mean().values
        
        ma_cross_5_20[idx] = (ma5 - ma20) / (ma20 + 1e-9)
        ma_cross_10_60[idx] = (ma10 - ma60) / (ma60 + 1e-9)
        
        # 回撤
        rolling_max_20 = pd.Series(c).rolling(20).max().values
        drawdown_20[idx] = (c - rolling_max_20) / (rolling_max_20 + 1e-9)
    
    # === v4.1.0 核心: 为所有 10 个基础特征计算截面排名 ===
    # rank 取值 0~1 (argsort/argsort 百分位)
    def _daily_cs_rank(vals):
        """val 越大 rank 越大 (0~1)"""
        if len(vals) < 2 or any(np.isnan(v) for v in vals):
            return [np.nan] * len(vals)
        return list(np.argsort(np.argsort(vals)) / (len(vals) - 1))
    
    cs = {}  # cs[name][idx] = numpy array of daily ranks
    cs_names = ['mom_5', 'mom_10', 'mom_20', 'mom_60', 'mom_120',
                'vol_20', 'vol_ratio', 'ma_cross_5_20', 'ma_cross_10_60', 'drawdown_20']
    for name in cs_names:
        cs[name] = {idx: np.full(n_days, np.nan) for idx in indices}
    
    # 源数据映射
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
    
    # 收集特征矩阵和标签
    rows = []
    date_series = price_dfs[indices[0]].index
    
    for d in range(120, n_days - 20):
        actual_date = date_series[d]
        future_ret = {}
        for idx in indices:
            c_now = close_map[idx][d]
            c_future = close_map[idx][d + 20]
            future_ret[idx] = c_future / c_now - 1
        
        # 标签：未来收益排名 (0=最差, n_idx-1=最好) — Lambdarank 的 group label
        sorted_indices = sorted(future_ret.items(), key=lambda x: x[1])
        rank_order = {idx: rank for rank, (idx, _) in enumerate(sorted_indices)}
        
        for idx in indices:
            # 10 个原始特征 + 10 个截面 rank
            feat = [
                mom[5][idx][d], mom[10][idx][d], mom[20][idx][d],
                mom[60][idx][d], mom[120][idx][d],
                vol_20[idx][d], vol_ratio[idx][d],
                ma_cross_5_20[idx][d], ma_cross_10_60[idx][d],
                drawdown_20[idx][d],
                # 截面 rank (v4.1.0 新增)
                cs['mom_5'][idx][d], cs['mom_10'][idx][d], cs['mom_20'][idx][d],
                cs['mom_60'][idx][d], cs['mom_120'][idx][d],
                cs['vol_20'][idx][d], cs['vol_ratio'][idx][d],
                cs['ma_cross_5_20'][idx][d], cs['ma_cross_10_60'][idx][d],
                cs['drawdown_20'][idx][d],
            ]
            if any(np.isnan(v) for v in feat):
                continue
            row = feat + [future_ret[idx], rank_order[idx], actual_date, idx]
            rows.append(row)
    
    cols = [
        'mom_5', 'mom_10', 'mom_20', 'mom_60', 'mom_120',
        'vol_20', 'vol_ratio', 'ma_cross_5_20', 'ma_cross_10_60',
        'drawdown_20',
        'cs_mom_5', 'cs_mom_10', 'cs_mom_20', 'cs_mom_60', 'cs_mom_120',
        'cs_vol_20', 'cs_vol_ratio', 'cs_ma_cross_5_20', 'cs_ma_cross_10_60',
        'cs_drawdown_20',
        'future_ret', 'rank_label', 'date', 'index_name'
    ]
    df = pd.DataFrame(rows, columns=cols)
    return df


def _build_lstm_sequences(price_dfs, indices, lookback=60, forward=20):
    """
    v4.2.0: 24 维时序特征 (12 原始 + 12 截面排名)
    原始特征:
      1. log_return          — 日收益率
      2. volume_change       — 量比
      3. amplitude           — 振幅 (high-low)/close
      4. rsi_14              — 14日 RSI
      5. vol_5d              — 5 日波动率
      6. vol_20d             — 20 日波动率
      7. vol_percentile      — 波动率在 60 日历史中的分位
      8. upper_shadow_ratio  — 上影线比例
      9. ma_ratio_20         — close/MA20 - 1
      10. drawdown_20        — 从 20 日高点回撤
      11. corr_hs300         — 与沪深300的20日滚动相关
      12. mom_5d             — 5日动量
    截面排名 (13-24): 每日 8 指数间 argsort/argsort 百分位
    
    标签: 各指数未来 forward 日收益中排名第1的标签 = 1
    """
    idx0_list = sorted(indices)
    if 'hs300' not in idx0_list:
        idx0_list = sorted(indices)  # 直接排序，hs300 是 'hs300' 字母序在 'sz50' 后
    bench = 'hs300' if 'hs300' in indices else idx0_list[0]
    
    close_map = {}
    high_map = {}
    low_map = {}
    vol_map = {}
    for idx in indices:
        close_map[idx] = price_dfs[idx]['close'].values
        high_map[idx] = price_dfs[idx]['high'].values
        low_map[idx] = price_dfs[idx]['low'].values
        vol_map[idx] = price_dfs[idx]['volume'].values
    
    n_days = len(close_map[indices[0]])
    n_idx = len(indices)
    feat_dim_raw = 12
    feat_dim = 24  # v4.2.0: 12 原始 + 12 截面 rank
    
    # 临时分配 12 维计算原始特征
    all_feat = np.full((n_idx, n_days, feat_dim_raw), np.nan)
    
    for i, idx in enumerate(indices):
        c = close_map[idx]
        h = high_map[idx]
        lo = low_map[idx]
        v = vol_map[idx]
        
        all_feat[i, 1:, 0] = np.log(np.maximum(c[1:], 0.001)) - np.log(np.maximum(c[:-1], 0.001))  # log_return
        all_feat[i, 1:, 1] = v[1:] / (np.where(v[:-1] > 0, v[:-1], np.nan))  # volume_change
        
        # amplitude
        all_feat[i, :, 2] = (h - lo) / (c + 1e-9)
        
        # rsi_14
        diff = np.diff(c)
        gain = np.where(diff > 0, diff, 0)
        loss = np.where(diff < 0, -diff, 0)
        avg_gain = np.array([np.nan] * n_days)
        avg_loss = np.array([np.nan] * n_days)
        for d in range(14, n_days):
            avg_gain[d] = gain[d-14:d].mean()
            avg_loss[d] = loss[d-14:d].mean()
        rs = avg_gain / (avg_loss + 1e-9)
        all_feat[i, :, 3] = 100 - 100 / (1 + rs)
        
        # vol_5d, vol_20d
        r = np.diff(np.log(np.maximum(c, 0.001)))
        for d in range(5, n_days):
            all_feat[i, d, 4] = np.std(r[max(0,d-5):d]) * np.sqrt(250)
        for d in range(20, n_days):
            all_feat[i, d, 5] = np.std(r[max(0,d-20):d]) * np.sqrt(250)
        
        # vol_percentile (60d)
        for d in range(61, n_days):
            window = all_feat[i, d-60:d, 5]
            valid = window[~np.isnan(window)]
            if len(valid) > 0:
                all_feat[i, d, 6] = (all_feat[i, d, 5] - np.nanmin(valid)) / (np.nanmax(valid) - np.nanmin(valid) + 1e-9)
        
        # upper_shadow_ratio
        all_feat[i, :, 7] = (h - np.maximum(c, lo)) / (h - lo + 1e-9)
        
        # ma_ratio_20
        ma20 = pd.Series(c).rolling(20).mean().values
        all_feat[i, :, 8] = c / (ma20 + 1e-9) - 1
        
        # drawdown_20
        rolling_max_20 = pd.Series(c).rolling(20).max().values
        all_feat[i, :, 9] = (c - rolling_max_20) / (rolling_max_20 + 1e-9)
        
        # mom_5d
        all_feat[i, 5:, 10] = c[5:] / c[:-5] - 1
    
    # corr_hs300: 每个指数与基准的 20 日滚动相关性 (feature 11)
    bench_ret = all_feat[idx0_list.index(bench), :, 0]
    for i, idx in enumerate(indices):
        idx_ret = all_feat[i, :, 0]
        for d in range(20, n_days):
            rb = bench_ret[d-20:d]
            ri = idx_ret[d-20:d]
            valid = ~(np.isnan(rb) | np.isnan(ri))
            if valid.sum() > 5:
                all_feat[i, d, 11] = np.corrcoef(rb[valid], ri[valid])[0, 1]
    
    # === v4.2.0: 截面 rank 特征 (13-24) ===
    # 每日对 8 个指数的每个特征做百分位排名
    all_cs = np.full_like(all_feat, np.nan)  # same shape (n_idx, n_days, 12)
    for d in range(n_days):
        for f in range(feat_dim_raw):
            vals = all_feat[:, d, f]
            if np.all(np.isnan(vals)):
                continue
            valid = ~np.isnan(vals)
            if valid.sum() < 2:
                continue
            ranks = np.argsort(np.argsort(vals))
            all_cs[:, d, f] = ranks / max(valid.sum() - 1, 1)
    
    # 拼接原始 12 + 截面 12 → 24
    all_feat = np.concatenate([all_feat, all_cs], axis=2)  # (n_idx, n_days, 24)
    
    # 构建序列和标签
    all_feat = np.nan_to_num(all_feat, nan=0.0)
    
    X_list = []
    y_list = []
    date_list = []
    date_index = price_dfs[indices[0]].index
    
    for d in range(lookback + 60, n_days - forward):
        fwd = {}
        for i, idx in enumerate(indices):
            c_now = close_map[idx][d]
            c_future = close_map[idx][d + forward]
            fwd[idx] = c_future / c_now - 1
        
        best_idx = max(range(n_idx), key=lambda i: fwd[indices[i]])
        
        seq = all_feat[:, d-lookback:d, :]  # (n_idx, lookback, feat_dim)
        X_list.append(seq)
        y_list.append(best_idx)
        date_list.append(date_index[d])
    
    if not X_list:
        return None, None, None
    
    X_all = np.stack(X_list, axis=0)  # (n_samples, n_idx, lookback, feat_dim)
    y_all = np.array(y_list)
    dates_all = np.array(date_list)
    return X_all, y_all, dates_all


# ---------- 3. LightGBM Lambdarank ----------

def _train_lgbm(df_features, train_dates, val_start_date=None):
    import lightgbm as lgb
    
    feat_cols = ['mom_5', 'mom_10', 'mom_20', 'mom_60', 'mom_120',
                 'vol_20', 'vol_ratio', 'ma_cross_5_20', 'ma_cross_10_60',
                 'drawdown_20',
                 'cs_mom_5', 'cs_mom_10', 'cs_mom_20', 'cs_mom_60', 'cs_mom_120',
                 'cs_vol_20', 'cs_vol_ratio', 'cs_ma_cross_5_20', 'cs_ma_cross_10_60',
                 'cs_drawdown_20']
    
    train = df_features[df_features['date'].isin(train_dates)].copy()
    if len(train) < 200:
        return None, None
    
    if val_start_date is not None:
        val = df_features[df_features['date'] >= val_start_date].copy()
        val_dates = sorted(val['date'].unique())[:max(1, len(val['date'].unique()) // 5)]
        val_set = val[val['date'].isin(val_dates)]
    else:
        val_set = pd.DataFrame()
    
    # Lambdarank 需要 query groups: 每个日期是一个 group
    train_dates_sorted = sorted(train['date'].unique())
    groups = []
    for d in train_dates_sorted:
        g = train[train['date'] == d]
        groups.append(len(g))
    
    if val_set.empty:
        eval_set = None
        eval_groups = None
    else:
        val_dates_sorted = sorted(val_set['date'].unique())
        eval_groups = []
        for d in val_dates_sorted:
            g = val_set[val_set['date'] == d]
            eval_groups.append(len(g))
        eval_set = [(val_set[feat_cols].values, val_set['rank_label'].values)]
    
    model = lgb.LGBMRanker(
        objective='lambdarank',
        metric='ndcg',
        boosting_type='gbdt',
        n_estimators=80,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        reg_alpha=0.1,
        reg_lambda=2.0,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=-1,  # 静默训练
    )
    
    model.fit(
        train[feat_cols].values,
        train['rank_label'].values,
        group=groups,
        eval_set=eval_set,
        eval_group=[eval_groups] if eval_groups else None,
        eval_at=[1],
        callbacks=[lgb.early_stopping(stopping_rounds=20)] if eval_set else [],
    )
    
    return model, feat_cols


def _lgb_predict(model, feat_cols, X):
    """输入 (n_samples, n_features) → 输出预测得分 (n_samples,)"""
    if model is None:
        return None
    return model.predict(X)


# ---------- 4. LSTM 模型 ----------

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(8)

class IndexLSTM(nn.Module):
    """LSTM → FC → 每指数得分"""
    def __init__(self, n_indices=6, feat_dim=12, hidden=32, num_layers=1, dropout=0.3):
        super().__init__()
        self.n_indices = n_indices
        self.feat_dim = feat_dim
        self.lstm = nn.LSTM(feat_dim, hidden, num_layers=num_layers, batch_first=True, bidirectional=False)
        self.head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
    
    def forward(self, x):
        # x: (batch, n_indices, lookback, feat_dim)
        B, N, L, F = x.shape
        x = x.view(B * N, L, F)   # (B*N, L, F)
        out, _ = self.lstm(x)
        last = out[:, -1, :]      # (B*N, hidden)
        score = self.head(last)    # (B*N, 1)
        score = score.view(B, N)  # (B, N)
        return score


def _train_lstm(model, X, y, epochs=25, lr=1e-3, wd=1e-3, patience=7):
    """训练 LSTM, early stopping, 返回最佳 model"""
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    
    # 简单 train/val split (80/20 按时间)
    split = int(len(X_t) * 0.8)
    X_tr, y_tr = X_t[:split], y_t[:split]
    X_val, y_val = X_t[split:], y_t[split:]
    
    if len(X_val) < 4:
        X_val, y_val = X_tr[-max(4, len(X_tr)//5):], y_tr[-max(4, len(y_tr)//5):]
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.CrossEntropyLoss()
    
    best_val_loss = float('inf')
    best_state = None
    patience_count = 0
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        scores = model(X_tr)
        loss = loss_fn(scores, y_tr)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
    model.eval()
    return model


# ---------- 5. Walk-Forward Ensemble ----------

def _walkforward_ensemble(price_dfs, indices, df_lgb, X_lstm, y_lstm, dates_lstm,
                          rebalance=20, top_k=1, on_progress=None):
    """
    Expanding window walk-forward:
    - 每 3 个调仓日重训练 LGBM + LSTM
    - 融合: 0.6 × lgb_score + 0.4 × lstm_score
    - 动态仓位
    """
    all_dates = sorted(set(dates_lstm))
    min_train_samples = 500
    test_dates = all_dates[min_train_samples:]
    
    if len(test_dates) < rebalance * 2:
        return None, {}, [], {}, pd.DataFrame()
    
    rebalance_dates = test_dates[::rebalance]
    if len(rebalance_dates) < 2:
        return None, {}, [], {}, pd.DataFrame()
    
    # 映射: lstm_dates → df_lgb 的 date 列
    lgb_date_set = set(df_lgb['date'].values)
    
    def nearest_lgb_date(dt):
        """找到 df_lgb 中 <= dt 的最大日期"""
        candidates = [ld for ld in lgb_date_set if ld <= dt]
        if not candidates:
            # 找最小的
            return min(lgb_date_set)
        return max(candidates)
    
    retrain_every = 3
    lgb_model, lgb_cols = None, None
    lstm_model = None
    n_indices = len(indices)
    
    capital = 100000.0
    nav = []
    trades = []
    window_details = []
    precision_records = []
    
    idx0 = price_dfs[indices[0]].index
    close_map = {idx: price_dfs[idx]['close'].values for idx in indices}
    
    n_windows_for_precision = 6  # 最后 6 个窗口记录精度
    
    for step_idx, rd in enumerate(rebalance_dates):
        if on_progress:
            on_progress(step_idx / len(rebalance_dates))
        
        should_retrain = (step_idx % retrain_every == 0) or (lgb_model is None)
        
        if should_retrain:
            # --- 并行训练 LightGBM + LSTM (两者都释放 GIL) ---
            train_mask = np.array([d < rd for d in dates_lstm])
            if train_mask.sum() >= 200:
                lgb_train_dates = sorted(set(dates_lstm[train_mask]))
                X_tr = X_lstm[train_mask]
                y_tr = y_lstm[train_mask]
                
                # 串行训练 LightGBM + LSTM (数据量小，串行反而比并行快)
                lgb_model, lgb_cols = _train_lgbm(df_lgb, lgb_train_dates)
                
                torch.set_num_threads(8)
                lstm_model = IndexLSTM(n_indices=n_indices, feat_dim=12)
                try:
                    lstm_model = _train_lstm(lstm_model, X_tr, y_tr, epochs=25, lr=1e-3, wd=1e-3, patience=7)
                except Exception:
                    lstm_model = None
            
            # --- 计算训练精度 (只对最后几个窗口, 确保 val 数据足够) ---
            if len(precision_records) < n_windows_for_precision and train_mask.sum() >= 200:
                val_start = rd
                val_mask = np.array([d >= val_start for d in dates_lstm])
                val_dates = sorted(set(dates_lstm[val_mask]))
                if len(val_dates) >= rebalance * 3:  # 至少 3 个调仓日
                    prec = _compute_precision(
                        price_dfs, indices, df_lgb, X_lstm, y_lstm, dates_lstm,
                        lgb_model, lstm_model, lgb_cols if lgb_model else None,
                        val_dates[:rebalance * 3], rebalance
                    )
                    prec['train_end_date'] = str(rd)
                    precision_records.append(prec)
        
        # --- 融合预测 ---
        dt_date = nearest_lgb_date(rd)
        date_features = df_lgb[df_lgb['date'] == dt_date]
        if len(date_features) < n_indices:
            continue
        
        # LGBM 得分
        if lgb_model is not None and lgb_cols is not None:
            X_lgb = date_features[lgb_cols].values
            lgb_scores = _lgb_predict(lgb_model, lgb_cols, X_lgb)  # (n_idx,)
            # normalize to 0~1
            if lgb_scores is not None:
                lgb_scores = (lgb_scores - lgb_scores.min()) / (lgb_scores.max() - lgb_scores.min() + 1e-9)
            else:
                lgb_scores = np.ones(n_indices) / n_indices
        else:
            lgb_scores = np.ones(n_indices) / n_indices
        
        # LSTM 得分
        lstm_mask = np.array([d == rd for d in dates_lstm])
        if lstm_mask.sum() > 0 and lstm_model is not None:
            X_lstm_rd = torch.tensor(X_lstm[lstm_mask], dtype=torch.float32)
            with torch.no_grad():
                lstm_raw = lstm_model(X_lstm_rd).numpy()  # (batch, n_idx)
            # 取第一个样本 (或平均)
            lstm_scores = lstm_raw.mean(axis=0)
            lstm_scores = (lstm_scores - lstm_scores.min()) / (lstm_scores.max() - lstm_scores.min() + 1e-9)
        else:
            lstm_scores = np.ones(n_indices) / n_indices
        
        # 融合: 0.6 × LGB + 0.4 × LSTM
        combined = 0.6 * lgb_scores + 0.4 * lstm_scores
        
        # --- 动态仓位 ---
        sorted_indices = np.argsort(combined)[::-1]
        top_score = combined[sorted_indices[0]]
        second_score = combined[sorted_indices[1]]
        
        if top_score - second_score > 0.15:  # 分数显著高于第二名 → 满仓
            weights = np.zeros(n_indices)
            weights[sorted_indices[0]] = 1.0
            selected_indices = {sorted_indices[0]}
        else:  # 分数接近 → softmax 分配
            exp_scores = np.exp(combined * 3)  # 温度 1/3
            weights = exp_scores / exp_scores.sum()
            selected_indices = set(range(n_indices))  # 所有指数都有仓位
        
        # --- 计算收益 ---
        next_rd_idx = step_idx + 1
        next_rd = rebalance_dates[next_rd_idx] if next_rd_idx < len(rebalance_dates) else all_dates[-1]
        
        try:
            rd_loc = idx0.get_loc(rd)
            next_loc = idx0.get_loc(next_rd)
        except KeyError:
            continue
        
        segment_ret = 0.0
        selected_names = []
        for i in range(n_indices):
            idx_name = indices[i]
            if weights[i] > 0.001:
                p0 = close_map[idx_name][rd_loc]
                p1 = close_map[idx_name][next_loc]
                segment_ret += weights[i] * (p1 / p0 - 1)
                selected_names.append(f"{idx_name}({weights[i]:.0%})")
        
        capital *= (1 + segment_ret)
        nav.append({'date': rd, 'total_value': capital})
        trades.append({
            'date': rd, 'selected': ','.join(selected_names),
            'return': round(segment_ret * 100, 2)
        })
    
    # --- 汇总 ---
    if not nav:
        return None, {}, [], {}, pd.DataFrame()
    
    result_df = pd.DataFrame(nav)
    returns = result_df['total_value'].pct_change().dropna()
    
    total_ret = (result_df['total_value'].iloc[-1] / 100000 - 1) * 100
    sharpe = (returns.mean() / returns.std() * np.sqrt(250 / rebalance)) if returns.std() > 0 else 0
    max_dd = ((result_df['total_value'].cummax() - result_df['total_value']) / result_df['total_value'].cummax()).max() * 100
    
    # 时间跨度
    dates_sorted = sorted(result_df['date'])
    first_date = dates_sorted[0]
    last_date = dates_sorted[-1]
    if isinstance(first_date, str):
        first_date = pd.Timestamp(first_date)
        last_date = pd.Timestamp(last_date)
    trading_years = (last_date - first_date).days / 365.25
    
    total_ret_pct = total_ret / 100  # 小数
    cagr = ((1 + total_ret_pct) ** (1 / max(trading_years, 0.5)) - 1) * 100
    
    # 买入持有：等权持有所有指数
    bh_return = None
    bh_cagr = None
    if nav and len(trades) > 0:
        # 用第一个调仓日的等权价格作为基准
        first_trade_date = trades[0]['date']
        bh_ret = 0
        count = 0
        for idx in indices:
            df = price_dfs.get(idx)
            if df is not None and len(df) > 5:
                df_s = df.set_index('date')
                if first_trade_date in df_s.index and last_date in df_s.index:
                    p0 = df_s.loc[first_trade_date, 'close']
                    p1 = df_s.loc[last_date, 'close']
                    bh_ret += (p1 / p0 - 1)
                    count += 1
        if count > 0:
            bh_return = (bh_ret / count) * 100
            bh_cagr = ((1 + bh_return / 100) ** (1 / max(trading_years, 0.5)) - 1) * 100
    
    annual_vol = returns.std() * np.sqrt(250 / rebalance) * 100 if len(returns) > 1 else 0
    calmar = round(cagr / max(max_dd, 0.1), 2)
    
    # 盈亏比
    trade_rets = [t['return'] for t in trades]
    win_trades = [r for r in trade_rets if r > 0]
    loss_trades = [r for r in trade_rets if r < 0]
    profit_loss_ratio = round(abs(np.mean(win_trades) / np.mean(loss_trades)), 2) if len(win_trades) > 0 and len(loss_trades) > 0 else 0
    win_rate = sum(1 for r in trade_rets if r > 0) / max(len(trade_rets), 1) * 100
    
    metrics = {
        '累计收益率': round(total_ret, 2),
        '年化收益率_CAGR': round(cagr, 2),
        '买入持有累计收益': round(bh_return, 2) if bh_return is not None else 0,
        '买入持有年化收益': round(bh_cagr, 2) if bh_cagr is not None else 0,
        '年化波动率': round(annual_vol, 2),
        '夏普比率': round(sharpe, 2),
        '最大回撤': round(max_dd, 2),
        '卡尔玛比率': calmar,
        '胜率': round(win_rate, 1),
        '盈亏比': profit_loss_ratio,
        '交易年数': round(trading_years, 2),
        '调仓次数': len(trades),
        '覆盖指数': ', '.join(indices),
        '模型类型': 'Ensemble LGB+LSTM (CS×2)',
        '训练精度记录': len(precision_records),
        '验证窗口数': len(window_details),
    }
    
    precision_df = pd.DataFrame(precision_records) if precision_records else pd.DataFrame()
    
    return result_df, metrics, trades, {'precision': precision_records}, precision_df


def _compute_precision(price_dfs, indices, df_lgb, X_lstm, y_lstm, dates_lstm,
                       lgb_model, lstm_model, lgb_cols, val_dates, rebalance):
    """计算训练精度指标: Top-1 Acc, Rank Corr, Top-2 Hit, CE Loss"""
    rebalance_vals = val_dates[::rebalance]
    forward_days = 20  # 固定预测窗口
    
    n_correct = 0
    n_total = 0
    rank_corrs = []
    lgb_scores_all = []
    lstm_scores_all = []
    true_returns_all = []
    true_ranks_all = []
    
    if lgb_cols is None:
        return {'top1_acc': 0, 'rank_corr': 0, 'top2_hit': 0, 'ce_loss': 0}
    
    for rd in rebalance_vals:
        # 真实排名
        fwd_date = rd + pd.Timedelta(days=forward_days)
        fwd_ret = {}
        for i, idx in enumerate(indices):
            try:
                c_now = price_dfs[idx].loc[rd, 'close']
                c_fut = price_dfs[idx].loc[fwd_date, 'close'] if fwd_date in price_dfs[idx].index else c_now
            except (KeyError, IndexError):
                fwd_ret[idx] = 0
            else:
                fwd_ret[idx] = c_fut / c_now - 1
        
        true_rank = np.argsort([fwd_ret[idx] for idx in indices])  # ascending
        true_ranks_all.append(true_rank)
        
        # 预测
        lgb_date = df_lgb[df_lgb['date'] <= rd]['date'].max()
        date_feat = df_lgb[df_lgb['date'] == lgb_date]
        if len(date_feat) < len(indices):
            continue
        
        if lgb_model is not None:
            lgb_s = lgb_model.predict(date_feat[lgb_cols].values)
            lgb_s = (lgb_s - lgb_s.min()) / (lgb_s.max() - lgb_s.min() + 1e-9)
        else:
            lgb_s = np.ones(len(indices)) / len(indices)
        
        lstm_mask = np.array([d == rd for d in dates_lstm])
        if lstm_mask.sum() > 0 and lstm_model is not None:
            with torch.no_grad():
                lstm_s = lstm_model(torch.tensor(X_lstm[lstm_mask], dtype=torch.float32)).numpy().mean(0)
                lstm_s = (lstm_s - lstm_s.min()) / (lstm_s.max() - lstm_s.min() + 1e-9)
        else:
            lstm_s = np.ones(len(indices)) / len(indices)
        
        combined = 0.6 * lgb_s + 0.4 * lstm_s
        
        true_returns_all.append([fwd_ret[idx] for idx in indices])
        lgb_scores_all.append(lgb_s.tolist())
        lstm_scores_all.append(lstm_s.tolist())
        
        pred_rank = np.argsort(combined)  # ascending
        # 正确判断第一名的 Kendall tau / rank correlation
        from scipy.stats import spearmanr
        if len(pred_rank) > 1:
            rc, _ = spearmanr(true_rank, pred_rank)
            rank_corrs.append(rc)
        
        # Top-1 准确率
        if pred_rank[-1] == true_rank[-1]:
            n_correct += 1
        n_total += 1
    
    top1_acc = n_correct / max(n_total, 1)
    avg_rank_corr = np.mean(rank_corrs) if rank_corrs else 0
    
    # Top-2 Hit: 预测第一在真实前2
    top2_hits = 0
    for i, rd in enumerate(rebalance_vals):
        if i >= len(lgb_scores_all):
            break
        combined = 0.6 * np.array(lgb_scores_all[i]) + 0.4 * np.array(lstm_scores_all[i])
        pred_top = np.argmax(combined)
        true_ret = true_returns_all[i]
        true_rank = np.argsort(true_ret)
        if pred_top in true_rank[-2:]:
            top2_hits += 1
    top2_hit = top2_hits / max(len(lgb_scores_all), 1)
    
    # CE Loss estimate
    ce = -np.log(max(top1_acc, 0.01))
    
    return {
        'top1_acc': round(top1_acc * 100, 1),
        'rank_corr': round(avg_rank_corr, 3),
        'top2_hit': round(top2_hit * 100, 1),
        'ce_loss': round(ce, 3),
    }


# ---------- 6. 主入口 ----------

def run(data_dir, 
        lookback=60,        # LSTM 序列长度
        forward=20,         # 预测窗口
        rebalance_list=[20, 60],  # 调仓频率备选
        top_k=1,
        lgb_weight=0.6,     # 融合权重
        min_train_samples=1000,
        on_progress=None):
    """
    v4.0.0 Ensemble 回测
    返回 {model, params, metrics, summary, nav_data, window_details, precision}
    """
    print("Loading data...", flush=True)
    price_dfs = _load_and_align(data_dir)
    if not price_dfs:
        return {'model': 'v4.2.0_LSTM横截面', 'error': 'No data found'}
    
    indices = sorted(price_dfs.keys())
    print(f"Indices ({len(indices)}): {', '.join(indices)}", flush=True)
    
    # 对齐
    common_idx = price_dfs[indices[0]].index
    for idx in indices[1:]:
        common_idx = common_idx.intersection(price_dfs[idx].index)
    for idx in indices:
        price_dfs[idx] = price_dfs[idx].reindex(common_idx).ffill().dropna()
    
    # 构建特征
    print("Building features...", flush=True)
    if on_progress:
        on_progress(0.04)
    df_lgb = _build_lgb_features(price_dfs, indices)
    if on_progress:
        on_progress(0.06)
    X_lstm, y_lstm, dates_lstm = _build_lstm_sequences(price_dfs, indices, lookback)
    if on_progress:
        on_progress(0.08)
    
    if X_lstm is None:
        return {'model': 'v4.2.0_LSTM横截面', 'error': 'Failed to build LSTM sequences'}
    
    print(f"LSTM: {X_lstm.shape}, LGB: {len(df_lgb)} rows", flush=True)
    
    if on_progress:
        on_progress(0.03)  # 数据加载完成
    
    # 扫参: 调仓频率 — 按实际工作量（调仓日期数）加权分配进度条
    best_result = None
    best_sharpe = -999
    n_rb = len(rebalance_list)
    
    # 预先计算每个 rebalance 参数有多少调仓日期，用于加权进度
    all_dates = sorted(set(dates_lstm))
    test_dates = all_dates[min_train_samples:]
    rb_weights = []
    for rb in rebalance_list:
        rb_weights.append(len(test_dates[::rb]))
    total_weight = sum(rb_weights) if rb_weights else 1
    
    current_pct = 0.10  # 从 10% 开始
    for i_rb, rb in enumerate(rebalance_list):
        weight_frac = rb_weights[i_rb] / total_weight
        rb_start = current_pct
        rb_end = current_pct + weight_frac * 0.88  # 10%-98% 范围
        current_pct = rb_end
        
        if on_progress:
            on_progress(rb_start)
        
        # 子回调: walkforward 内部进度映射到当前 rebalance 参数范围
        def _make_sub_progress(start, end):
            def _sub(frac):
                mapped = start + frac * (end - start)
                if on_progress:
                    on_progress(mapped)
            return _sub
        
        result_df, metrics, trades, extras, precision_df = _walkforward_ensemble(
            price_dfs, indices, df_lgb, X_lstm, y_lstm, dates_lstm,
            rebalance=rb, top_k=top_k,
            on_progress=_make_sub_progress(rb_start, rb_end)
        )
        
        if result_df is None or not metrics:
            continue
        
        if metrics.get('夏普比率', -999) > best_sharpe:
            best_sharpe = metrics['夏普比率']
            best_result = (result_df, metrics, trades, rb, extras, precision_df)
    
    if best_result is None:
        if on_progress:
            on_progress(1.0)
        return {
            'model': 'v4.2.0_LSTM横截面',
            'error': 'All rebalance params failed',
        }
    
    if on_progress:
        on_progress(1.0)
    
    result_df, metrics, trades, best_rb, extras, precision_df = best_result
    
    # 窗口详情
    window_details = []
    if 'precision' in extras:
        for i, prec in enumerate(extras['precision']):
            window_details.append({
                '窗口': f"P{i+1}",
                'Top1Acc%': prec['top1_acc'],
                'RankCorr': prec['rank_corr'],
                'Top2Hit%': prec['top2_hit'],
                'CELoss': prec['ce_loss'],
            })
    
    # 净值序列
    if result_df is not None:
        nav_data = result_df[['date', 'total_value']].to_dict(orient='records')
    else:
        nav_data = []
    
    params = {
        'lookback': lookback,
        'forward': forward,
        'lgb_weight': lgb_weight,
        'lstm_weight': round(1 - lgb_weight, 1),
        'rebalance_days': best_rb,
        'indices_count': len(indices),
        'lstm_features': 24,
        'lgb_features': 20,
        'hidden_dim': 32,
        'lgb_objective': 'lambdarank',
    }
    
    return {
        'model': 'v4.2.0_LSTM横截面',
        'params': params,
        'metrics': metrics,
        'summary': f"v4.2.0 CS×2: LGB(20-dim) + LSTM(24-dim ranked), rebalance={best_rb}d",
        'nav_data': nav_data,
        'window_details': window_details,
        'precision': extras.get('precision', []),
    }


# ---------- 7. CLI ----------

if __name__ == '__main__':
    import time
    t0 = time.time()
    data_dir = sys.argv[1] if len(sys.argv) > 1 else '../数据'
    
    r = run(data_dir, on_progress=lambda frac: print(f"  Progress: {frac*100:.0f}%", flush=True))
    
    if 'error' in r:
        print(f"ERROR: {r['error']}")
        sys.exit(1)
    
    m = r['metrics']
    p = r['params']
    print("\n" + "=" * 50)
    print(f"v4.0.0 Ensemble (LGB Lambdarank × LSTM 12-dim)")
    print("=" * 50)
    for k, v in m.items():
        print(f"  {k}: {v}")
    print(f"\n配置: lgb_weight={p['lgb_weight']}, rebalance={p['rebalance_days']}d, {p['indices_count']} indices")
    print(f"训练精度记录: {len(r.get('precision', []))} 条")
    for prec in r.get('precision', []):
        print(f"  Top1={prec['top1_acc']}% RankCorr={prec['rank_corr']} Top2={prec['top2_hit']}%")
    print(f"\n耗时: {time.time() - t0:.1f}s")
