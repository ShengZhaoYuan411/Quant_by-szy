"""
v6.1.0 策略接口规范
====================
每个策略版本（如 v5.6.0_长线特征）应实现以下函数，
供 v6/model/adapter.py 和 v6/main.py 调用。

无需基类或继承——只要函数签名匹配即可。
"""

# ── 必须实现 ──

def _load_and_align(data_dir):
    """加载并对齐 CSV 数据 → dict {idx_name: DataFrame(date索引+OHLCV列)}"""

def _build_lgb_features(price_dfs, indices):
    """构建 LightGBM 特征 → DataFrame(含 feature 列 + future_ret/rank_label/date/index_name)"""

def _build_lstm_sequences(price_dfs, indices, lookback=60, forward=20):
    """构建 LSTM 序列 → (X_array, y_array, dates_list)"""

# ── v6.1.0 新增（可选，但推荐实现） ──

def _build_longterm_features(price_dfs, indices):
    """长线视角特征 → (per_idx_dict, market_dict)"""

def _classify_market_regime(per_idx_features, market_features, indices, day):
    """市场状态判定 → 'bull' | 'bear' | 'neutral'"""

# ── 可选 ──

class IndexLSTMWithAttention(torch.nn.Module):
    """LSTM 模型定义（如在 v5.x）"""

def run(data_dir, ...):
    """独立回测入口（供检验程序和 benchmark 调用）"""
