# TASKS.md — Quant 任务追踪清单

> 单一状态视图:主线路线 C 里程碑 / 待办队列 / 备选路线。与 `AGENTS.md`、`CHANGELOG.md` 联动。
> 规则:任务完成时勾选并同步更新 CHANGELOG;每个任务一行结论("数据说话")。

---

## 一、主线:路线 C — 软件开发板块轮动(执行中)

### M1 数据层 ✅ 已完成(2026-08-04)

- [x] 申万二级"软件开发"(801104)成分股列表 + 权重 + 计入日期 → `members_20260804.csv`
- [x] 130 只日线(2016-01~2026-08,qfq,新浪源)0 失败 → `daily_20260804.parquet`
- [x] 沪深300 基准(000300)2,570 交易日完全对齐 → `data/benchmark/hs300_000300.parquet`
- [x] 数据字典 `data_dictionary.json`(字段/单位/复权/来源/版本)
- [x] 涨跌幅规则永久配置化 `config/price_limit_rules.json` + `price_limit.py` 统一入口
- [x] 数据探索:板块vs沪深300 / 没动状态时序 / 收益率分布 / 财务字段探查

### M2 因子层 🔄 执行中

- [x] `factor_config.yaml` v1.0:10 因子定义 + 处理规范(winsorize→rank→市值中性化)+ 回测参数
- [x] AI 相关度标签三档(高10/中33/低87,LLM 初判)→ `ai_labels.json`
- [x] 量价 Q1-Q6 第一批 IC + 5 分位回测(长窗口 2016-2026)
- [x] **Q6 相对强弱重定义** — 改为 RS 比率(60日), 与 Q1 秩相关降至 0.49; IC -0.066/t -4.3 仍负, 留 M3 验证 (2026-08-15)
- [x] **F1/F2 财务因子检验** — 130 只财务数据拉取完成(新浪源+TTM+公告日无前视); F1 IC +0.023/t2.28 弱正保留, F2 不显著 (2026-08-15)
- [ ] 短窗口 F3/F4 检验(合同负债 2020-/研发费用 2017-,早期缺失不填充)
- [ ] AI 标签人工抽检(金山/360/讯飞/同花顺/万兴 5 只最可能变档)

> 第一批结论备忘:Q4 低换手最强(IC 0.110/t 7.3/多空 18.2%);Q1 动量负因子(t -4.7,追涨亏钱);Q3 低波显著;Q5 弱(已翻转);板块内 20 日动量反向,与"活跃用 Q1"预期相悖 → M3 验证。

### M3 状态层 ⏳ 待启动

- [ ] 滞涨/抗跌/活跃/中性 四态判定 + 条件 IC
- [ ] 状态-因子映射表验证(滞涨→Q2/F1/F3; 抗跌→Q1/F4; 活跃→Q6/Q4)
- [ ] Q1 负因子 vs 状态预期的矛盾解释

### M4 组合层 ⏳ 待启动

- [ ] 月度调仓、5 分位分组、交易成本建模
- [ ] 板块等权基准对比
- [ ] 复用 v6 账本/风控/推送逻辑(可选择性启用 Rust 回填引擎)

---

## 二、待办队列(按优先级)

| 优先级 | 任务 | 说明 |
|--------|------|------|
| ✅ ~~P0~~ | SendKey 移环境变量 | 已迁移至 env (2026-08-15) |
| 🔴 P0 | M3 启动前先收口 M2 | Q6 重定义 + F1/F2 检验完成后再进 M3,避免多线并行 |
| ✅ ~~P1~~ | 修正 `模型/v5.6.0_长线特征/CHANGELOG.md` | 已改为 v5.6.0 正确内容 (2026-08-15) |
| 🟡 P1 | v6 完整回填验证动态风控 | 验收线:2024 超额 < -5%、2021 ≥ +4.2%、2022 ≥ -22%、净值 > 1.05(v6 冻结,仅作为基线结论) |
| 🟢 P2 | web 监控面板 | `v6/web/DESIGN.md` 已就绪,纯静态 + Chart.js,未实现 |
| 🟢 P2 | 模型权重备份 | `v6/cache/model_weights/` 已 gitignore,无备份,建议纳入 Backups |

---
## 二.5 ETF 操盘研究(个人实盘 + 朋友竞赛,2026-08-10 起)

> 方向:2000 元实盘 + 10 万模拟盘统一基准竞赛。决策由本人手工执行,系统只做参考与验证。
> 回测结论详见 `指引计划/ETF回测_20260810.md`。

- [x] 四标的 MA 规则回测(510300/159915/588000/518880,近 3 年)
- [x] 结论固化:588000 主攻(MA20 单规则),黄金压舱石,510300 不择时
- [x] 长周期验证:全量历史重跑完成(创业板/科创50 超额为正,沪深300/黄金不适用)
- [x] **数据层升级 SQLite** — `data/etf_strategy/` 建库(4 表 + WAL/8MB 缓存/外键)、CSV 迁移(43,702 行校验一致)、ETF 每日增量拉取(4 只)、MA20 信号计算,详见 CHANGELOG v7.1.0
- [ ] (待定)回测脚本固化进 `data/etf_strategy/`(建库/迁移/拉数/信号已就位,回测逻辑待迁入)
- [ ] (待定)每日信号自动计算接入 cron(`daily_pull_etf.py` + `signal_check.py`,建议挂 16:00 后)
- [ ] (待定)实盘成交手工录入 `trade_record`(表已建,录入入口未做)
- [ ] (待定)开户:免 5 佣金券商(用户侧动作,非本项目)

---

## 二.8 ETF 交易辅助系统 v8(Rust + Web,2026-08-11 起)

> 方向:把《ETF实盘流程方案.md》全套(6 步骤 + 3 道防线)用 Rust+Web 落成本地软件。
> 决策:数据层=混合(akshare 拉数入 SQLite,Rust 直连只读)/ 前端=SSR / 范围=全套 / AI=NV NIM API。
> 详见 `指引计划/v8设计方案.md`。scope 用 `v8`,CHANGELOG 独立区块。

### M0:脚手架 ✅ 已完成(2026-08-11)
- [x] Cargo crate `v8/` 初始化 + Cargo.toml 依赖
- [x] config.rs 读 etf_v8.toml + db.rs rusqlite 连接池读 etf.db
- [x] axum 起服务 + 暗色主题 base.html
- [x] migrations/001 建 watchlist/deep_research/position/guard_log 4 表

### M1:信号 + 日报(核心闭环)✅ 已完成(2026-08-13)
- [x] `strategy/mod.rs` Rust 自算 MA20(无前视)+ 核对 etf_signal + WATCH_SYMBOLS 统一
- [x] `routes/signal.rs` 信号面板(4 ETF 当日信号 + 偏离度 + 近 5 日 + 核对状态)
- [x] `routes/dashboard.rs` 日报视图(信号改用 strategy 模块,与信号面板同源)
- [x] `main.rs --daily-report` CLI(cron 可调,含信号变化提示,核对不一致退出码非 0)

### M2:监控池 + 持仓 + 成交录入 ✅ 已完成(2026-08-13)
- [x] 监控池列表 + 增删 + 状态流转(`/watchlist` 页面 + `/watchlist/add` `/watchlist/remove`)
- [x] `routes/trade.rs` 成交录入 → trade_record + position(2026-08-13,见 ledger.rs)
- [x] 持仓跟踪(成本/浮盈/距止损/距目标/持有天数,日报首页同步挂持仓卡)

### M3b:每日自动推送(本地降级)✅ 已完成(2026-08-13)
- [x] `daily_reminder` 表(migrations/002)+ `reminder.rs`(compute/publish/todays/ack)
- [x] 提醒类型:信号翻转/偏离超阈/破止损线(ALERT)/达止盈/空仓+BUY 建仓;同日报 `kind:ts_code` 去重保留已读
- [x] `cli --daily-report` 现算并写提醒;`scripts/daily_push.sh` 拉数+重算+打印供 cron
- [x] 首页红标 banner + `GET /ack-reminder/{id}` 标记已读;止损施压复用此通道
- [ ] 推送升级 Server酱(需 SendKey 迁 env,见 P0)

### M3:深度调研(NVIDIA NIM AI)
- [x] `ai/client.rs` NV NIM 调用 + key 缺失降级
- [ ] `ai/prompts.rs` 三 agent(估值/资金/技术)prompt(当前 research.rs 内联本地规则+NV NIM)
- [x] `routes/research.rs` 调研页(本地规则模拟, 配置 key 后自动切 NV NIM)
- [ ] deep_research 表记录

### M4:三关防线 + 止损施压 ✅ 已完成(2026-08-13,本地版)
- [x] `strategy/guard_rules.rs` 冷却期(信号生效≥1 交易日)/ 规则检查(信号一致性·加仓浮亏禁令·周频率·单一标的预算·止损尊重,含硬拦截)
- [x] `routes/guard.rs` + `templates/guard.html` 三关流程页,过三关写 `guard_log`,放行跳转 `/trade?guard=ok`
- [x] 止损施压接入 M3 提醒通道(破止损线→首页 ALERT 标红)
- [ ] 推送/防线升级外部通道(待 Server酱 SendKey 就位)

### M5:周监控池扫描 cron 集成
- [ ] `main.rs --scan-watchlist` CLI(多 agent 跑板块)
- [ ] cron 挂周日 22:00

### 模型接入优化（v8模型接入优化策划书, 2026-08-15 启动）
- [x] **M1 Rust 量价因子** — `v8/src/strategy/factors.rs` 实现 Q4低换手/Q1动量/Q6 RS(60日), 信号页展示, 23 tests pass
- [x] **M2 Python 研究侧** — `模型/v8_etf_signal/` 读 etf.db, 复用 v5.6 长线特征, 写入 `etf_ai_signal` 25,048 行/12标的, 无前视验证
- [ ] **M3 外生因子注入** — 待勾选因子清单并做 IC 检验
- [x] **M4 Rust 第4关** — `guard_rules.rs` 状态过滤(软规则), 表缺失自动降级

### P1 决策闭环(2026-08-15 推进)
- [x] 端口改为 3081, WebUI 可访问
- [x] `decision.rs` 决策引擎 — 综合 MA20/量价因子/AI状态/持仓风控, 输出 评分/建议动作/参考价/建议份额
- [x] `/decision` 买卖决策面板
- [x] `/watchlist` 主动选股/监控池排序
- [x] `/backtest` MA20 规则轻量回测
- [x] `/research` 深度调研页(NV NIM key 缺失时本地规则降级)
- [x] `migrations/003_exogenous.sql` 外生因子表 + `/exogenous` 页面
- [ ] 外生因子真实数据导入 + IC 检验(脚本已就绪: `import_exogenous.py` / `ic_test_exogenous.py`)
- [x] 决策回测对比脚本 `data/etf_strategy/backtest_compare.py`(Buy&Hold / MA20 / MA20+评分)

### P2 自动化与指令单(2026-08-15 推进)
- [x] `order_ticket` 指令单表(migrations/004)+ `/tickets` 页面
- [x] 决策卡可一键“生成指令单”, 执行后跳转 `/trade` 回录
- [x] `--scan-watchlist` CLI: 计算决策并写入 `watchlist`, 供周扫描使用
- [x] `scripts/weekly_scan.sh` 周监控池扫描脚本
- [x] `scripts/daily_push.sh` 增加 Server酱推送(配置 `SERVERCHAN_SENDKEY` 时启用)
- [x] 日报增加“今日决策”摘要
- [x] cron 实际挂载(`install_cron.sh` 已写入 daily_push + weekly_scan)
- [x] `/review` 决策复盘页(系统指令单 vs 实际成交对照)

### 交互化简 & 选股面扩大(2026-08-15)
- [x] 决策卡一键“执行建议”直达预填成交页, 成交后自动标记指令单已执行
- [x] 选股面从 4 只 ETF 扩大到 19 只(宽基/行业/海外)
- [x] 已拉取最新数据至 2026-08-14(daily_bar 92,391 行 / etf_signal 91,878 行)
- [x] 补齐新 ETF 中文名映射

### 待对齐(多轮沟通)
- [ ] NV NIM 具体模型选型(llama-3.3-70b / qwen / 其他)
- [ ] 监控池"4 路板块"具体指哪些板块
- [x] 日报推送方式:先本地降级(cron→终端打印 + 首页标红);外部通道(Server酱)待 SendKey 迁 env(P0)
- [ ] 第一单标的:159928(方案建议) vs 588000(记忆主攻)
- [ ] 止盈策略目标价动态确定方法

---

## 三、备选路线(冻结为参考,不占主线资源)


- **路线 A:三层可解释信号**(估值锚+趋势+动量评分卡)— 冻结,验证框架与风控思想保留
- **路线 B:因果链方法论**(价值驱动树+手写生意模型)— 冻结,因子经济逻辑思想已融入 C 的 F 组因子
- 触发条件(如主线受阻再评估):C 的因子全部不显著 / 状态映射无区分度

---

## 四、质量门(任何任务进主线前必须过)

- [ ] IC 检验(因子 vs 未来 5/10/20 日收益)
- [ ] 5 分位分层回测单调性
- [ ] 信号衰减曲线
- [ ] 无前视检查(T 日收盘后可计算)
- [ ] 记入 CHANGELOG + TASKS
