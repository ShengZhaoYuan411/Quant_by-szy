# v3.0.0 — LSTM 时序选指数

## 版本概述
首个深度学习模型：共享权重 LSTM 编码器处理 4 指数 60 天时序，交叉注意力排名头输出选指信号。

## 架构
```
Input: (4 indices × 60 days × 5 features)
  → Shared LSTM(5→32, 1-layer)
  → last_hidden concat (4 × 32 = 128)
  → FC(128→64) → ReLU → Dropout(0.3)
  → FC(64→4) → 每指数预测得分
  → argmax → 选指
```

## 关键参数
| 参数 | 值 | 说明 |
|------|-----|------|
| hidden_size | 32 | LSTM 隐藏层 |
| num_layers | 1 | 单层防过拟合 |
| dropout | 0.3 | FC 层正则化 |
| weight_decay | 1e-3 | AdamW 权衰减 |
| lr | 1e-3 | 学习率 |
| epochs_max | 50 | 最多训练轮数 |
| early_stop_patience | 10 | 早停耐心 |
| lookback | 60 | 回看天数 |
| forward | 20 | 预测天数 |
| features | 5 | 每时间步特征数 |

## 对比 v2.2.0
| | v2.2.0 LightGBM | v3.0.0 LSTM |
|---|---|---|
| 模型类型 | 树模型 | 循环神经网络 |
| 时序建模 | 无（每个日期独立） | ✅ 60 天序列 |
| 特征数 | 12 静态因子 | 5 × 60 = 300 时变特征 |
| 可解释性 | ✅ 特征重要性 | ❌ 黑箱 |
| 参数量 | ~几百 | ~5000 |
| 训练时间 | ~8 秒 | ~60 秒 |

## 变更
| 版本 | 日期 | 变更 |
|------|------|------|
| v3.0.0 | 2025-07-27 | LSTM 时序预测选指数，expanding window 验证 |
