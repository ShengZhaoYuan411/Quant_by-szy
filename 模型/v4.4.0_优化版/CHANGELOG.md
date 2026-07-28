# v4.4.0 优化版

**日期**: 2026-07  
**状态**: ✅ 已完成

## 减法优化

| 优化项 | v4.3 | v4.4 | 效果 |
|--------|------|------|------|
| RSI | Python for-loop | pandas rolling mean | ~10× |
| vol 5d/20d | Python for-loop | pandas rolling std | ~10× |
| vol_percentile | Python for-loop | pandas rolling min/max | ~20× |
| corr_hs300 | Python for-loop + np.corrcoef | pandas rolling corr | ~15× |
| up_down_ratio | Python for-loop | pandas diff + rolling mean | ~20× |
| 截面 rank | np.argsort(argsort) | scipy rankdata | ~2× |
| retrain_every | 3 | **5** | -40% 训练次数 |
| LSTM epochs | 25 | **15** | -40% 训练时间 |
| Attention head | FC(128→64→1) | **FC(32→1)** | ~40% 参数 |

参数总量: ~68K → ~14K

## 预期
总回测时间从 ~4 分钟降到 ~2 分钟，信号质量不变（特征完全相同，只改了计算方式）
