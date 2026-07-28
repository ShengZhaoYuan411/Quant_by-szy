# Quant · A 股量化交易项目

## 项目结构

```
Quant/
├── 指引计划/                     ← 路线图、CHANGELOG、项目说明
│   ├── README.md
│   └── CHANGELOG.md
├── 数据/                         ← 原始数据 + 数据拉取工具
│   ├── hs300.csv
│   └── 01_获取沪深300数据.ipynb
└── 模型/                         ← 策略模型（按版本号组织）
    └── v1.0.0_双均线回测/
        ├── CHANGELOG.md
        └── 01_双均线策略.ipynb
```

## 路线图

```
双均线 → 单因子 → 多因子 ML → 深度学习
  v1       v2        v3          v4/v5
```

## 环境

```bash
pip install baostock akshare pandas numpy matplotlib jupyter
```

## 项目准则

- ✅ 时序验证（expanding/rolling window），绝不用随机交叉验证
- ✅ 先简后繁，不跳级
- ✅ 每个版本先手写核心逻辑，理解后再换框架
- ✅ 模型目录独立版本号 + CHANGELOG，每次迭代可追溯
