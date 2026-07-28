# v2.2.0 — LightGBM + 正则化 + 早停

## 版本概述
在 v2.1.0 基础上引入 L1/L2 正则化、early stopping、min_child_samples 和类别平衡，解决小样本过拟合问题。

## 对比 v2.1.0
| 参数 | v2.1.0 | v2.2.0 |
|------|--------|--------|
| reg_alpha | 0（无） | 0.1 |
| reg_lambda | 0（无） | 2.0 |
| min_child_samples | 20（默认） | 30 |
| n_estimators | 80（固定） | 300（早停截断） |
| early_stopping | 无 | 30 轮 |
| class_weight | 无 | balanced |
| 内部验证集 | 无 | 训练段最后 25% |
| 最小训练样本 | 100 | 200 |
| 特征重要性 | 无 | 返回 top-5 |

## 变更
| 版本 | 日期 | 变更 |
|------|------|------|
| v2.2.0 | 2025-07-27 | L1/L2 正则化 + early stopping + 特征重要性 |
