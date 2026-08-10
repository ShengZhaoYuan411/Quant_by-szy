# AGENTS.md — Quant 项目协作者指南

> 给 AI 协作者与人共用的项目入口。新会话先读本文件 + `指引计划/TASKS.md`,再动手。
> 项目位置:`~/Projects/Quant`(独立 git 仓库,唯一真相;全局工作区的 `quant/` 只是旧副本,勿改)。

---

## 一、项目是什么

A 股**量化研究系统**(纯研究,虚拟资金 100 万,不投真金)。当前主线为 **v7 方法论重构 — 路线 C(软件开发板块轮动)**,v6 黑箱系统已冻结为基线。

- 一句话:130 只软件开发板块成分股 → 量价+基本面因子 → IC/5 分位检验 → 状态条件择时 → 组合。每个因子"数据说话"才进组合,拒绝黑箱。
- 方法论:先简后繁 / 先手写后框架 / 时序验证(绝不随机交叉验证)/ 版本化+CHANGELOG。

## 二、当前主线状态(2026-08-04 起)

```
路线 C:软件开发板块轮动(主线)
├─ M1 数据层 ✅ 130只日线(2016-2026,qfq) + 沪深300基准 + 数据字典 + 涨跌幅规则
├─ M2 因子层 🔄 10因子(6量价Q1-Q6 + 4基本面F1-F4)
│   ├─ 量价 Q1-Q6 第一批检验完成(Q4低换手最强;Q1动量/Q6相对强弱为负因子)
│   ├─ Q6 设计缺陷待重定义(与Q1排名冗余) ← 下一个任务
│   └─ F1/F2 财务因子检验待启动(数据拉取完成后)
├─ M3 状态层 ⏳ 滞涨/抗跌/活跃/中性 四态条件IC
└─ M4 组合层 ⏳ 月度调仓、5分位、交易成本、板块等权基准
```

备选路线 A(三层可解释信号)/ B(因果链)已冻结为参考,思想已融入路线 C。

## 三、目录地图

```
Quant/
├── 指引计划/            ← 项目管理中枢(先读这里)
│   ├── AGENTS.md 入口见根目录   TASKS.md 任务追踪   CHANGELOG.md 版本记录
│   ├── GIT_WORKFLOW.md  git 工作流规范   v7方法论重构方案.md 主线设计文档
│   ├── 项目报告_20260804.md  v6 基线报告   README.md 老结构说明
│   ├── ETF回测_20260810.md   ETF 操盘规则回测结论(个人实盘参考)
│   └── 文档归档/          ← 全仓库 md 无损整合备份(勿手工编辑)
├── data/computer_software/  ← 路线C数据层与因子检验(当前工作区)
│   ├── daily_*.parquet / members_*.csv / ai_labels.json / data_dictionary.json
│   ├── config/  factor_config.yaml(10因子定义) + price_limit_rules.json
│   ├── factor_results/  IC检验与5分位回测结果
│   └── fetch_*.py / factor_test.py / quality_check.py / explore.py
├── 数据/*.csv            ← 8 宽基指数日线(v6 基线数据,每日增量)
├── 模型/vX.Y.Z_*/        ← 19 个历史策略版本(冻结,接口见 STRATEGY_INTERFACE.md)
├── v6/                   ← 冻结的模块化系统(仅每日 cron 运行,不迭代)
│   ├── main.py 流水线入口  config.py 配置中心  ledger/ 虚拟账本
│   ├── reports/ 每日报告JSON  scripts/ 回填/拉数/分析/推送
│   └── engine/backfill_rs/ Rust 回填引擎
└── archive/  benchmark.py  scripts/  xuexiziyong/   ← 历史/草稿区,不进 git
```

## 四、常用命令

```bash
# 路线C:拉取/更新板块数据(新浪源,0.5s 间隔)
cd ~/Projects/Quant && python3 data/computer_software/fetch_all_sina.py

# 路线C:因子 IC 检验 + 5分位回测
python3 data/computer_software/factor_test.py

# 路线C:质量检查 / 数据探索 / 财务探查
python3 data/computer_software/quality_check.py
python3 data/computer_software/explore.py
python3 data/computer_software/finance_probe.py

# ETF 操盘参考:回测结论见 指引计划/ETF回测_20260810.md(规则:588000 站上MA20买/跌破卖)
# ETF SQLite 数据层(注意:python3.14 必须用 env -u 前缀,见第七节陷阱)
env -u PYTHONPATH -u VIRTUAL_ENV python3.14 data/etf_strategy/init_db.py           # 建库(幂等)
env -u PYTHONPATH -u VIRTUAL_ENV python3.14 data/etf_strategy/migrate_csv_to_db.py # 数据/*.csv → daily_bar
env -u PYTHONPATH -u VIRTUAL_ENV python3.14 data/etf_strategy/daily_pull_etf.py    # 4只ETF增量拉取
env -u PYTHONPATH -u VIRTUAL_ENV python3.14 data/etf_strategy/signal_check.py      # MA20信号 → etf_signal

# v6 基线:每日流水线 / 回填 / 敏感性测试(冻结系统,勿改代码)
cd ~/Projects/Quant/v6 && python3 main.py            # 单次运行
python3 scripts/backfill_ledger.py --preset baseline # 回填
python3 scripts/sensitivity_test.py                  # 风控阈值敏感性
```

## 五、硬性约定(违反前先想清楚)

1. **时序验证**:一律 expanding/rolling window,禁随机交叉验证;参数阈值必须过敏感性测试。
2. **版本化**:任何改动必记 `指引计划/CHANGELOG.md` + 语义化版本号;代码改动按 v7 里程碑(M1/M2/M3/M4)推进。
3. **Commit 规范**:Conventional Commits,`type(scope): 描述`(如 `feat(M2)`, `docs(v7)`, `fix(v6)`, `chore`, `config`)。详见 `指引计划/GIT_WORKFLOW.md`。
4. **数据纪律**:因子无前视(T 日收盘后可算);F3/F4 短历史缺失不填充;新因子必须过 IC + 5分位单调性验收。
5. **不改冻结区**:`模型/`、`v6/`(运行产物除外)、`archive/` 冻结;`指引计划/文档归档/` 是自动生成物,勿手工编辑。
6. **敏感信息**:Server酱 SendKey 等密钥用环境变量,禁止硬编码入库(git 历史中已有,勿新增)。

## 六、协作流程(新任务的标准路径)

1. 读本文件 + `指引计划/TASKS.md` → 确认任务归属里程碑。
2. 改动代码/数据脚本 → 本地验证(跑通对应命令)。
3. 更新 CHANGELOG + 需要时更新 TASKS 勾选状态。
4. Conventional Commits 提交 → `git log --oneline` 复核。

## 七、陷阱与已知坑

- cron 与脚本路径必须是 `~/Projects/Quant`(曾有旧路径 `/home/shengzhaoyuan/Quant` 导致任务中断)。
- Python 3.14 语法严格(曾有 f-string 转义引号报错);依赖装用户级 `~/.local/site-packages`。
- **跑 python3.14 必须加 `env -u PYTHONPATH -u VIRTUAL_ENV` 前缀**,否则会误加载 Hermes 的 Python 3.11 numpy,报 `No module named 'numpy._core._multiarray_umath'`。
- Rust 回填引擎需 pyo3 ≥ 0.29 才支持 Python 3.14,编译环境 Rust 1.97.1。
- `.reasonix/`、`archive/`、`v6/cache/model_weights/`、`v6/logs/` 已 gitignore,勿强制 add。
