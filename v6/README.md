# v6 量化研究系统

> 多指数轮动 · LGB + LSTM Ensemble · Riskfolio-Lib 组合优化 · 每日自动模拟

---

## 一、系统架构

```
┌─────────────────────────────────────────────────────────┐
│                   main.py (每日调度器)                    │
│  cron 触发 → 按序执行 6 步流水线                        │
└────────────────────────────┬────────────────────────────┘
                             │
     ┌───────────────────────┼───────────────────────┐
     ▼                       ▼                       ▼
┌────────────┐ ┌─────────────────┐ ┌──────────────────┐
│  数据层     │ │   策略层         │ │   执行层          │
│ config.py  │ │ model/adapter.py │ │ main.py (编排)   │
│ (配置中心) │ │ (LGB+LSTM 模型) │ │                  │
└────────────┘ └─────────────────┘ └──────────────────┘
                    │                     │
                    ▼                     ▼
          ┌─────────────────┐  ┌──────────────────────┐
          │ 组合优化层       │  │ 账本层               │
          │ portfolio/      │  │ ledger/              │
          │ module_4.py     │  │ module_5_ledger.py   │
          │ (Riskfolio-Lib) │  │ (PaperLedger)        │
          └─────────────────┘  └──────────────────────┘
```

### 模块职责

| 模块 | 文件 | 职责 |
|------|------|------|
| 配置中心 | `config.py` | 全局参数：模型选择、指数列表、风险参数 |
| 模型适配器 | `model/adapter.py` | 训练 LGB+LSTM、推理输出 8 指数得分 |
| 组合优化 | `portfolio/module_4_portfolio.py` | Riskfolio-Lib 封装：HRP / Risk Parity / BL |
| 模拟账本 | `ledger/module_5_ledger.py` | 虚拟 100 万资金，每日记账，持久化状态 |
| 调度器 | `main.py` | 6 步流水线编排：数据→模型→优化→风控→账本→报告 |

---

## 二、目录结构

```
Quant/v6/
├── config.py                          ← [必读] 全局配置，一行切换模型
├── main.py                            ← [入口] 每日运行入口
│
├── model/
│   └── adapter.py                     ← 模型训练和推理
│
├── portfolio/
│   └── module_4_portfolio.py          ← 组合优化
│
├── ledger/
│   └── module_5_ledger.py             ← 模拟账本
│
├── reports/                           ← 每日报告（JSON）
│   └── daily_20260728.json
│
└── cache/
    └── model_weights/                 ← 模型权重缓存
        ├── lgb_model.txt              ← LightGBM 模型
        ├── lstm_weights.pt            ← LSTM 权重
        └── metadata.json              ← 训练元数据
```

### 不动的外部目录（保持兼容）

```
Quant/
├── 模型/v5.5.0_分批建仓/strategy.py   ← 策略代码源（adapter 引用其特征工程函数）
├── 数据/hs300.csv ...                 ← 8 指数 CSV 数据
├── 检验程序/app.py                    ← Flask Web 后端（独立运行）
└── 模型/tuner.py                      ← 贝叶斯调参工具
```

---

## 三、快速开始

### 首次运行（训练 + 推理）

```bash
cd Quant
python3 v6/main.py --train
```

全过程约 **3-4 分钟**（LSTM 8 epochs）。执行后：

1. 加载 8 指数历史数据
2. 训练 LightGBM（Lambdarank，19272 样本）
3. 训练 LSTM + Attention（2409 样本）
4. 模型推理 → 8 指数得分
5. Riskfolio-Lib HRP → 目标权重
6. 风控检查 → 更新模拟账本
7. 报告写入 `v6/reports/`

### 日常运行（仅推理）

```bash
python3 v6/main.py
# 或指定日期
python3 v6/main.py --date 2026-07-28
```

耗时约 **5 秒**（模型已训练好，只做推理）。

### 强制重训

```bash
python3 v6/main.py --train
```

当模型需要更新时使用（默认每 5 天自动触发一次重训）。

---

## 四、配置说明

所有可调参数集中在 `config.py`，常用修改项：

```python
# 切换活跃模型（一行切换）
ACTIVE_MODEL = 'v5.5.0_分批建仓'   # 可选: 'v4.4.0_优化版', ...

# 风险偏好
RISK_PARAMS = {
    'max_per_idx': 0.40,    # 单个指数最大仓位（调低 = 更分散）
    'vol_target': 0.25,     # 年化波动率目标（调低 = 更保守）
    'max_dd': 0.30,         # 最大回撤容忍度（调低 = 更容易触发止损）
}

# 重训频率
RETRAIN_INTERVAL = 5        # 每 N 天重训一次模型
```

---

## 五、数据流详解

### 每日流水线（6 步）

```
Step 1: 数据加载
  _load_and_align('数据/')
  → 8 指数 DataFrame，日期对齐
  → 耗时 < 0.5s

Step 2: 模型状态检查
  检查 cache/model_weights/metadata.json
  如果不存在 / 距离上次训练 > RETRAIN_INTERVAL 天 → 触发 Step 2.5（训练）
  否则跳过

Step 2.5: 训练（仅在需要时执行）
  adapter.train() → LGB + LSTM 训练
  → 保存权重到 cache/model_weights/
  → 耗时 3-4 分钟

Step 3: 模型推理
  adapter.predict() → 8 指数得分
  → 读取已训练权重 + 计算特征 + LSTM/LGB 前向传播
  → 耗时 < 1s

Step 4: 组合优化
  portfolio.optimize(method='hrp')
  → Riskfolio-Lib HCPortfolio 计算层次风险平价权重
  → 耗时 < 2s

Step 5: 风控检查
  portfolio.apply_risk_controls()
  → 回撤止损 + 波动率目标缩放
  → 耗时 < 0.1s

Step 6: 账本更新
  ledger.PaperLedger.update()
  → 虚拟调仓 → 更新 NAV → 保存状态
  → 耗时 < 0.1s
```

### 模型推理细节

```
输入: 8 指数最近 2549 天日线 OHLCV
  │
  ├─ _build_lgb_features() → 20 维横截面特征
  │   ├─ 动量特征: mom_5/10/20/60/120
  │   ├─ 波动特征: vol_20, vol_ratio
  │   ├─ 均线特征: ma_cross_5_20, ma_cross_10_60
  │   ├─ 回撤特征: drawdown_20
  │   └─ 截面 rank: 以上 10 维的日间排名
  │
  ├─ LightGBM (Lambdarank) → 8 个原始得分
  │
  ├─ _build_lstm_sequences() → 32 维时序特征
  │   ├─ 16 维原始: log_return, RSI, ATR, 换手率...
  │   └─ 16 维截面 rank
  │
  ├─ LSTM + Multihead Attention → 8 个原始得分
  │
  └─ 融合: 60% LSTM + 40% LGB (softmax 归一化后)
      → 最终 8 指数得分
```

---

## 六、组合优化方法对比

| 方法 | 参数 `method=` | 特点 | 适用场景 |
|------|---------------|------|---------|
| 层次风险平价 | `'hrp'` | 基于聚类+风险平价，不依赖得分精度 | 默认推荐 |
| 风险平价 | `'risk_parity'` | 等风险贡献，忽略得分 | 无信号时使用 |
| Black-Litterman | `'bl'` | 融合得分作为主观观点 | 需要精确融合信号时 |
| 简易优化 | (fallback) | softmax + 波动率调整 | Riskfolio 未安装时兜底 |

---

## 七、模拟账本 (PaperLedger)

### 数据结构

```json
{
  "cash": 719676,
  "positions": {"hs300": 100, "sz50": 100},
  "nav_history": [1.0, 0.9997, ...],
  "dates": ["2026-07-28", ...],
  "last_updated": "2026-07-28T16:00:00"
}
```

### 关键指标

```python
ledger.calculate_metrics(window=60)
# → 累计收益率, 年化收益率, 年化波动率,
#   夏普比率, 最大回撤, 胜率, 当前净值
```

### 状态持久化

- `ledger/ledger_state.json` — 完整状态（JSON）
- `ledger/nav_history.csv` — 净值曲线（CSV，方便可视化）

---

## 八、报告格式

每日运行后生成 JSON 报告到 `v6/reports/`：

```json
{
  "date": "2026-07-28",
  "model": "v5.5.0_分批建仓",
  "scores": {"cybz": 0.256, "hs300": 0.032, ...},
  "weights": {"cybz": 0.052, "hs300": 0.177, ...},
  "ledger": {
    "cash": 1000000,
    "positions": {},
    "nav_history": [1.0, 1.0, ...],
    "metrics": {"夏普比率": 0.0, ...}
  },
  "risk_metrics": {"dd": 0.0, "cash_factor": 1.0},
  "risk_params": {"max_per_idx": 0.4, ...}
}
```

---

## 九、常见问题

### Q: 怎么切换使用的模型？

改 `config.py` 一行：

```python
ACTIVE_MODEL = 'v4.4.0_优化版'  # 可选 v5.5.0, v4.4.0, ...
```

然后 `python3 v6/main.py --train` 重训。

### Q: 怎么修改风险偏好？

改 `config.py` 中的 `RISK_PARAMS`：

```python
# 保守模式
RISK_PARAMS = {'max_per_idx': 0.25, 'vol_target': 0.15, 'max_dd': 0.20}

# 激进模式
RISK_PARAMS = {'max_per_idx': 0.50, 'vol_target': 0.35, 'max_dd': 0.40}
```

### Q: 怎么查看历史净值？

```bash
# 查看最新报告
cat v6/reports/daily_20260728.json | python3 -m json.tool

# 查看净值曲线 CSV
cat v6/ledger/nav_history.csv
```

### Q: 模型多久重训一次？

默认每 5 天自动重训。可改 `config.py` 中的 `RETRAIN_INTERVAL`。

### Q: 数据源在哪里？

8 指数 CSV 在 `Quant/数据/`，来源于 akshare 手动下载。后续可改为自动拉取。

### Q: 和原来的 Web 后端什么关系？

独立关系。
- `v6/` — 新系统，每日自动模拟，不依赖 Web
- `检验程序/` — 旧系统，手动触发回测，Web 展示
- 两者共用 `数据/` 和 `模型/`

---

## 十、依赖清单

| 包 | 用途 | 安装 |
|----|------|------|
| `akshare` | 数据获取（已装） | `pip install akshare` |
| `riskfolio-lib` | 组合优化（已装 7.3.0） | `pip install riskfolio-lib` |
| `lightgbm` | 梯度提升模型（已装） | `pip install lightgbm` |
| `torch` | 深度学习框架（已装） | `pip install torch` |
| `optuna` | 贝叶斯调参（已装） | `pip install optuna` |
| `cvxpy` | 凸优化求解器（已装） | `riskfolio-lib 依赖自动装` |

---

## 十一、版本记录

| 版本 | 日期 | 变更 |
|------|------|------|
| v6.0.0 | 2026-07-28 | 首版：模块化架构 + Riskfolio-Lib + 每日调度 |
| — | — | 新增：config.py 全局配置 |
| — | — | 新增：model/adapter.py 训练+推理 |
| — | — | 新增：portfolio/module_4.py 组合优化 |
| — | — | 新增：ledger/module_5.py 模拟账本 |
| — | — | 新增：main.py 6 步每日流水线 |
