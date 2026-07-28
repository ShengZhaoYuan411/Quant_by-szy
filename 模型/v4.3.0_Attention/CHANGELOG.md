# v4.3.0 Attention

**日期**: 2026-07  
**状态**: ✅ 已完成

## 变更

### 1. Multi-Head Attention
- LSTM 后接 4-head MHA → LayerNorm + Residual → FC head
- 用最后时间步 attend 所有历史观测，捕捉关键拐点

### 2. 16 维原始特征（LSTM 侧）
新增 4 个特征:
- turnover (volume/volume_ma20)
- ATR_14 (标准化波动范围)
- vol_ratio_5d (短期量异常)
- up_down_ratio_20d (上涨天数占比)

16 原始 + 16 截面 rank = **32 维** LSTM 输入

### 3. 可学习融合权重
不再固定 0.6/0.4，每窗口根据历史表现动态调节 λ

### 4. 完整预测分布
每窗口存储 LGB/LSTM/Combined 的 8 指数得分 + 仓位权重 (full_distributions)

## 技术细节

| | v4.2.0 | v4.3.0 |
|---|---|---|
| LSTM 模型 | LSTM → FC | LSTM → MHA(4head) → LN+Res → FC |
| LSTM 输入维度 | 24 | **32** |
| LSTM 参数 | ~40K | ~68K |
| 融合权重 | 固定 0.6/0.4 | **可学习** |
| 输出分布 | Top-1 only | **4 指数完整排名** |
