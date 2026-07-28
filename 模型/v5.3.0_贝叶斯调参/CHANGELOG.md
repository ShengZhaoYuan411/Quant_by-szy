# v5.3.0 贝叶斯调参

## 变更
- **新增 `auto_tune=True` 模式**：调用共享 Bayesian 优化引擎 (`模型/tuner.py`)
- 搜索空间：max_dd(0.15-0.50), vol_target(0.10-0.40), turnover_threshold(0.01-0.08), max_per_idx(0.25-0.50), cost(0.0005-0.003)
- 优化目标：**composite** (0.6×Sharpe + 0.4×收益率 - DD惩罚 - 现金惩罚)
- 采样器：TPE (Tree-structured Parzen Estimator)
- 结果自动保存到 `检验程序/reports/tune_*.json`

## 使用方式
```python
# 手动参数（兼容旧版）
run('数据')

# 贝叶斯自动调参（20 次试验，约 20-30 分钟）
run('数据', auto_tune=True)
```

## 基座
v5.2.0_深度调参 + tuner.py
