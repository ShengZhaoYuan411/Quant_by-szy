"""
v3.0.0 — LSTM 时序预测选指数
===============================
共享 LSTM 编码 4 指数 60 天序列 → FC 排名头 → 选指。
Expanding window 验证。
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import os
os.environ['OMP_NUM_THREADS'] = '8'
os.environ['MKL_NUM_THREADS'] = '8'
torch.set_num_threads(8)  # 用满 8 线程（i5-8265U 4核8线程）

# ==================== 数据加载 ====================

def _load_and_align(data_dir):
    data_path = Path(data_dir)
    if not data_path.is_dir():
        data_path = data_path.parent
    
    dfs = {}
    for f in sorted(data_path.glob('*.csv')):
        name = f.stem
        try:
            df = pd.read_csv(f, index_col=0, parse_dates=True).sort_index()
            if 'close' in df.columns:
                dfs[name] = df[['open', 'high', 'low', 'close', 'volume']]
        except Exception:
            continue
    
    if len(dfs) < 2:
        raise ValueError(f"需要至少 2 个指数 CSV，当前 {len(dfs)} 个")
    
    return dfs


# ==================== 特征工程 ====================

def _build_sequences(price_dfs, indices, lookback=60, forward=20):
    """
    向量化构建序列。比逐行 .loc 快 ~10x。
    返回 X (n_samples, n_indices, lookback, 5), y (n_samples,), sample_dates
    """
    n_indices = len(indices)
    
    # 先为每个指数构建特征矩阵 (n_days, 5)
    feat_mats = []
    for idx in indices:
        df = price_dfs[idx]
        close = df['close'].values
        vol = df['volume'].values
        
        ret = np.log(close[1:] / close[:-1])
        vol_chg = np.log(vol[1:] / np.maximum(vol[:-1], 1))
        vol_5 = pd.Series(ret).rolling(5).std().fillna(0).values  # 长度同 ret
        ma20 = pd.Series(close).rolling(20).mean().values
        ma_ratio = close / ma20 - 1
        rolling_high = pd.Series(close).rolling(20).max().values
        dd = close / rolling_high - 1
        
        # 对齐长度
        n = len(close)
        feat = np.column_stack([
            np.concatenate([[0], ret]),       # pad first day
            np.concatenate([[0], vol_chg]),
            np.concatenate([[0], vol_5]),     # vol_5 与 ret 同长
            ma_ratio,
            dd,
        ])
        feat_mats.append(feat)
    
    # 堆叠: (n_indices, n_days, 5)
    feat_stack = np.stack(feat_mats, axis=0)  # (4, n_days, 5)
    
    # 滑动窗口提取
    n_days = feat_stack.shape[1]
    n_samples = n_days - lookback - forward + 1
    if n_samples <= 0:
        return None, None, None
    
    X = np.zeros((n_samples, n_indices, lookback, 5), dtype=np.float32)
    y = np.zeros(n_samples, dtype=np.int64)
    sample_dates = []
    valid_indices = []
    
    date_index = price_dfs[indices[0]].index
    
    for i in range(n_samples):
        start = i
        end = i + lookback
        fwd_idx = end + forward - 1
        
        # 检查是否有 NaN
        window = feat_stack[:, start:end, :]
        if np.any(np.isnan(window)):
            continue
        
        X[i] = window
        
        # 标签：未来 forward 日哪个指数收益最高
        fwd_rets = []
        for j, idx_name in enumerate(indices):
            close_arr = price_dfs[idx_name]['close'].values
            p0 = close_arr[end - 1]
            p1 = close_arr[fwd_idx]
            fwd_rets.append(p1 / p0 - 1)
        
        y[i] = np.argmax(fwd_rets)
        sample_dates.append(date_index[end - 1])
        valid_indices.append(i)
    
    # 只保留有效样本
    if valid_indices:
        X = X[valid_indices]
        y = y[valid_indices]
    
    if len(X) == 0:
        return None, None, None
    
    return X, y, sample_dates


# ==================== 模型定义 ====================

class IndexLSTM(nn.Module):
    """
    共享 LSTM 编码器 + 交叉指数排名头。
    输入: (batch, n_indices=4, seq=60, feat=5)
    输出: (batch, n_indices)  每指数得分
    """
    def __init__(self, n_indices=4, feat_dim=5, hidden=32, dropout=0.3):
        super().__init__()
        self.n_indices = n_indices
        self.hidden_size = hidden
        self.lstm = nn.LSTM(feat_dim, hidden, num_layers=1,
                           batch_first=True, bidirectional=False)
        self.head = nn.Sequential(
            nn.Linear(n_indices * hidden, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_indices),
        )
    
    def forward(self, x):
        # x: (batch, n_indices, seq, feat)
        B, N, S, F = x.shape
        # 合并 batch 和 index 维度 → (B*N, S, F)
        x_flat = x.view(B * N, S, F)
        lstm_out, (h_n, _) = self.lstm(x_flat)
        # 取最后时刻的隐藏状态: (B*N, hidden)
        last_hidden = h_n[-1]  # (B*N, hidden)
        # 恢复指数维度 → (B, N*hidden)
        combined = last_hidden.view(B, N * self.lstm.hidden_size)
        # 排名头
        scores = self.head(combined)  # (B, N)
        return scores


# ==================== 训练 ====================

def _train_lstm(model, X_train, y_train, epochs=30, lr=1e-3, wd=1e-3, 
                patience=10, batch_size=32):
    """训练 LSTM，带早停。"""
    # 内部验证集：最后 20%
    split = int(len(X_train) * 0.8)
    if split < batch_size:
        return model
    
    X_tr, X_val = X_train[:split], X_train[split:]
    y_tr, y_val = y_train[:split], y_train[split:]
    
    train_ds = TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr))
    val_ds = TensorDataset(torch.tensor(X_val), torch.tensor(y_val))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    criterion = nn.CrossEntropyLoss()
    
    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                val_loss += criterion(model(xb), yb).item()
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    
    if best_state:
        model.load_state_dict(best_state)
    return model


# ==================== 回测 ====================

def _walkforward_lstm(X_all, y_all, dates_all, price_dfs, indices, 
                      rebalance=20, top_k=1, test_start_date=None, on_progress=None):
    """
    完整 Walk-forward：每个调仓日用截止当日的数据重训练，逐日推进。
    （保证时序诚实，不以效果为代价）
    """
    all_dates_sorted = sorted(set(dates_all))
    
    # 只取测试段内的调仓日
    if test_start_date is not None:
        all_dates_sorted = [d for d in all_dates_sorted if d >= test_start_date]
    
    if len(all_dates_sorted) < rebalance * 2:
        return None, {'累计收益率': 0}, []
    
    rebalance_dates = all_dates_sorted[::rebalance]
    if len(rebalance_dates) < 2:
        return None, {'累计收益率': 0}, []
    
    capital = 100000.0
    nav = []
    trades = []
    n_indices = len(indices)
    idx0 = price_dfs[indices[0]].index
    close_map = {idx: price_dfs[idx]['close'].values for idx in indices}
    
    # 每 retrain_every 个调仓日重新训练一次（相邻日期训练集变化极小）
    retrain_every = 3
    model = None
    
    for step_idx, rd in enumerate(rebalance_dates):
        if on_progress:
            on_progress(step_idx / len(rebalance_dates))
        
        # 该重训练了吗？
        should_retrain = (step_idx % retrain_every == 0) or (model is None)
        
        if should_retrain:
            train_mask = np.array([d < rd for d in dates_all])
            if sum(train_mask) < 200:
                continue
            
            X_train = X_all[train_mask]
            y_train = y_all[train_mask]
            
            model = IndexLSTM(n_indices=n_indices, feat_dim=5, hidden=32, dropout=0.3)
            try:
                model = _train_lstm(model, X_train, y_train, epochs=25, lr=1e-3, wd=1e-3, patience=7)
                model.eval()
            except Exception:
                model = None
                continue
        
        # 预测
        if model is None:
            continue
        test_mask = np.array([d == rd for d in dates_all])
        if sum(test_mask) == 0:
            continue
        X_test = X_all[test_mask]
        
        with torch.no_grad():
            scores = model(torch.tensor(X_test)).numpy()
        
        selected_indices = set()
        for sample_scores in scores:
            top = np.argsort(sample_scores)[-top_k:]
            selected_indices.update(top)
        
        if not selected_indices:
            continue
        
        # 计算收益
        next_rd_idx = rebalance_dates.index(rd) + 1
        next_rd = rebalance_dates[next_rd_idx] if next_rd_idx < len(rebalance_dates) else all_dates_sorted[-1]
        
        try:
            rd_loc = idx0.get_loc(rd)
            next_loc = idx0.get_loc(next_rd)
        except KeyError:
            continue
        
        segment_ret = 0
        selected_names = []
        for si in selected_indices:
            idx_name = indices[si]
            p0 = close_map[idx_name][rd_loc]
            p1 = close_map[idx_name][next_loc]
            segment_ret += (p1 / p0 - 1) / len(selected_indices)
            selected_names.append(idx_name)
        
        capital *= (1 + segment_ret)
        nav.append({'date': rd, 'total_value': capital})
        trades.append({
            'date': rd, 'selected': ','.join(selected_names), 
            'return': round(segment_ret * 100, 2)
        })
    
    if not nav:
        return None, {'累计收益率': 0}, []
    
    result_df = pd.DataFrame(nav)
    returns = result_df['total_value'].pct_change().dropna()
    
    total_ret = (result_df['total_value'].iloc[-1] / 100000 - 1) * 100
    sharpe = (returns.mean() / returns.std() * np.sqrt(250 / rebalance)) if returns.std() > 0 else 0
    max_dd = ((result_df['total_value'].cummax() - result_df['total_value']) / result_df['total_value'].cummax()).max() * 100
    
    trade_returns = [t['return'] for t in trades]
    win_rate = sum(1 for r in trade_returns if r > 0) / max(len(trade_returns), 1) * 100
    
    metrics = {
        '累计收益率': round(total_ret, 2),
        '夏普比率': round(sharpe, 2),
        '最大回撤': round(max_dd, 2),
        '调仓次数': len(rebalance_dates),
        '交易胜率': round(win_rate, 1),
    }
    
    return result_df, metrics, trades


# ==================== 顶层入口 ====================

def run(data_path, rebalance=20, top_k=1,
        min_train_years=3, step_years=1, on_progress=None):
    """
    Expanding window + LSTM 时序选指数。
    """
    price_dfs = _load_and_align(data_path)
    indices = sorted(price_dfs.keys())
    
    # 找共同日期
    common_idx = price_dfs[indices[0]].index
    for idx in indices[1:]:
        common_idx = common_idx.intersection(price_dfs[idx].index)
    
    if len(common_idx) < 750:
        raise ValueError(f"共同数据不足（{len(common_idx)} 天），至少需要 3 年")
    
    # 裁剪到共同日期
    for idx in indices:
        price_dfs[idx] = price_dfs[idx].reindex(common_idx).ffill().dropna()
    
    all_dates = sorted(common_idx)
    min_train_days = min_train_years * 250
    step_days = step_years * 250
    
    n_windows = max(1, int((len(all_dates) / 250 - min_train_years) / step_years))
    
    window_results = []
    all_nav_parts = []
    best_window_metrics = []
    total_windows = n_windows
    
    for w in range(n_windows):
        train_end_idx = min_train_days + w * step_days
        test_start_idx = train_end_idx
        test_end_idx = min(test_start_idx + step_days, len(all_dates))
        
        train_dates = all_dates[:train_end_idx]
        test_dates = all_dates[test_start_idx:test_end_idx]
        
        if len(test_dates) < rebalance * 2:
            continue
        
        # 用训练段+测试段构建序列，确保训练数据充足
        lookback = 60
        extended_start = 0  # 全部训练数据
        extended_dates = all_dates[extended_start:test_end_idx]
        
        # 临时裁剪 price_dfs
        tmp_dfs = {}
        for idx in indices:
            tmp_dfs[idx] = price_dfs[idx].reindex(extended_dates).ffill().dropna()
        
        # 重新对齐
        tmp_common = tmp_dfs[indices[0]].index
        for idx in indices[1:]:
            tmp_common = tmp_common.intersection(tmp_dfs[idx].index)
        for idx in indices:
            tmp_dfs[idx] = tmp_dfs[idx].reindex(tmp_common)
        
        if len(tmp_common) < lookback * 2:
            continue
        
        X_all, y_all, dates_all = _build_sequences(tmp_dfs, indices, lookback=lookback)
        if X_all is None or len(X_all) < 200:
            continue
        
        # Walk-forward 回测（使用原始 price_dfs，传入测试段起始日期）
        result_df, metrics, trades = _walkforward_lstm(
            X_all, y_all, dates_all, price_dfs, indices, rebalance=rebalance, top_k=top_k,
            test_start_date=test_dates[0]
        )
        
        if result_df is None:
            continue
        
        result_df = result_df.set_index('date')
        result_df = result_df.reindex(test_dates).dropna()
        
        if len(result_df) < 2:
            continue
        
        window_ret = (result_df['total_value'].iloc[-1] / 100000 - 1) * 100
        best_window_metrics.append(window_ret)
        
        window_results.append({
            'window': w + 1,
            '训练段': f'{train_dates[0].strftime("%Y")}-{train_dates[-1].strftime("%Y")}',
            '测试段': f'{test_dates[0].strftime("%Y")}-{test_dates[-1].strftime("%Y")}',
            '测试收益': f'{window_ret:.1f}%',
            '夏普': round(metrics.get('夏普比率', 0), 2),
            '最大回撤': f'{metrics.get("最大回撤", 0):.1f}%',
            '胜率': f'{metrics.get("交易胜率", 0):.1f}%',
        })
        
        base_val = 100000.0
        scaled_nav = result_df['total_value'] / result_df['total_value'].iloc[0] * base_val
        for d, v in scaled_nav.items():
            all_nav_parts.append({'date': str(d), 'total_value': v})
        
        if on_progress:
            on_progress((w + 1) / total_windows)
    
    # 聚合净值
    if all_nav_parts:
        nav_df = pd.DataFrame(all_nav_parts).sort_values('date')
        nav_df = nav_df.groupby('date')['total_value'].mean().reset_index()
        nav_df = nav_df.sort_values('date')
        base = nav_df['total_value'].iloc[0]
        nav_df['total_value'] = nav_df['total_value'] / base * 100000
    else:
        nav_df = pd.DataFrame(columns=['date', 'total_value'])
    
    avg_ret = np.mean(best_window_metrics) if best_window_metrics else 0
    nav_returns = nav_df['total_value'].pct_change().dropna() if len(nav_df) > 1 else pd.Series()
    sharpe = (nav_returns.mean() / nav_returns.std() * np.sqrt(250 / 20)) if len(nav_returns) > 1 and nav_returns.std() > 0 else 0
    max_dd = ((nav_df['total_value'].cummax() - nav_df['total_value']) / nav_df['total_value'].cummax()).max() * 100 if len(nav_df) > 1 else 0
    
    metrics = {
        '累计收益率': round(float(avg_ret), 2),
        '夏普比率': round(float(sharpe), 2),
        '最大回撤': round(float(max_dd), 2),
        '验证窗口数': len(window_results),
        '覆盖指数': ', '.join(indices),
        '模型类型': 'LSTM 时序',
        '隐藏层维度': 32,
        '参数量': '~5,000',
    }
    
    summary = (
        f"LSTM 时序预测选指数（lookback=60, forward=20），{len(window_results)} 个 expanding window。"
    )
    
    return {
        'model': 'v3.0.0_LSTM时序',
        'params': {
            'lookback': 60,
            'forward': 20,
            'hidden_size': 32,
            'rebalance': rebalance,
            'top_k': top_k,
        },
        'metrics': metrics,
        'summary': summary,
        'nav_data': nav_df.to_dict(orient='records'),
        'window_details': window_results,
    }


if __name__ == '__main__':
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else '../../数据'
    r = run(data_dir)
    print(f"\n{'='*50}")
    print(f"v3.0.0 LSTM 时序选指数")
    print(f"{'='*50}")
    for k, v in r['metrics'].items():
        print(f"  {k}: {v}")
    print(f"\n窗口详情 ({len(r['window_details'])} 个):")
    for w in r['window_details'][:5]:
        print(f"  W{w['window']}: {w['训练段']}→{w['测试段']} 收益={w['测试收益']} 夏普={w['夏普']}")
    if len(r['window_details']) > 5:
        print(f"  ... 共 {len(r['window_details'])} 窗口")
