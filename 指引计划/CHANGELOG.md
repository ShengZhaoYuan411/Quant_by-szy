# CHANGELOG · Quant 量化项目

> 版本规则：`vX.Y.Z` — 语义化版本号（Semantic Versioning）。
> 核心原则：先跑通「数据→策略→回测→评估」闭环，再谈实盘。

## v8.15.0 — 化简交互 + 扩大选股面 + 拉取最新数据(2026-08-15)

- **feat(v8/interaction)**: 决策卡“生成指令单”改为“执行建议”, 一键创建指令单并直接跳到预填好的成交录入页
  - 成交页支持 `?ticket=<id>` 预填标的/方向/价格/份额/理由
  - 提交成交后自动把对应指令单标记为 EXECUTED
- **feat(v8/universe)**: 选股面从 4 只 ETF 扩大到 19 只
  - 新增宽基: 上证50/中证500/中证1000/创业板50
  - 新增行业: 医药/酒/半导体/证券/新能源车/光伏/新能源/消费/创新药
  - 新增海外: 纳指/标普500
- **data(v8)**: 已用 `daily_pull_etf.py` 拉取最新数据至 2026-08-14, `daily_bar` 92,391 行, `etf_signal` 91,878 行
- **feat(v8/names)**: `symbol_name` 补齐新 ETF 中文名
- **test(v8)**: `cargo test --lib` 24 passed

## v8.14.0 — 首页资产总览(2026-08-15)

- **feat(v8/dashboard)**: 首页增加“资产总览(估算)”, 展示总资产/浮动盈亏/预算
- **test(v8)**: `cargo test --lib` 24 passed

## v8.13.0 — 修复脚本路径(2026-08-15)

- **fix(v8/scripts)**: `daily_push.sh` / `weekly_scan.sh` 的项目根路径从 `..` 修正为 `../..`, 避免 cron 下找不到 `data/etf_strategy`

## v8.12.0 — 决策回测对比脚本(2026-08-15)

- **feat(v8/data)**: 新增 `data/etf_strategy/backtest_compare.py`
  - 对比 Buy&Hold / MA20 / MA20+量价因子评分 三种规则
  - 输出总收益、最大回撤、交易次数、胜率
- **test**: 已用 sh588000 实测跑通

## v8.11.0 — 回测增加买入持有基准(2026-08-15)

- **feat(v8/backtest)**: `/backtest` 增加“买入持有”收益列, 与 MA20 策略收益对比
- **test(v8)**: `cargo test --lib` 24 passed

## v8.10.0 — 监控池管理 + cron 安装(2026-08-15)

- **feat(v8/watchlist)**: `/watchlist` 增加监控池管理, 支持手动加入/移除/状态流转
- **feat(v8/ops)**: 新增 `scripts/install_cron.sh`, 幂等安装每日日报+周扫描 crontab
- **test(v8)**: `cargo test --lib` 24 passed

## v8.9.0 — 外生因子导入/IC 脚本(2026-08-15)

- **feat(v8/data)**: 新增 `data/etf_strategy/import_exogenous.py` 外生因子 CSV 导入脚本
- **feat(v8/data)**: 新增 `data/etf_strategy/ic_test_exogenous.py` 外生因子 IC 检验脚本(Pearson/Spearman, 5/10/20 日)
- **todo**: 待用户提供/接入真实外生因子数据后运行 IC 检验

## v8.8.0 — 决策复盘(2026-08-15)

- **feat(v8/review)**: 新增 `/review` 决策复盘页, 对照系统指令单与实际成交, 显示是否执行/回录
- **test(v8)**: `cargo test --lib` 24 passed

## v8.7.0 — P2 指令单/周扫描/推送(2026-08-15)

- **feat(v8/ticket)**: 新增 `order_ticket` 指令单表(migrations/004)与 `/tickets` 页面
  - 决策卡可一键生成指令单; 到券商执行后标记已执行并跳转 `/trade` 回录; 支持取消
- **feat(v8/cli)**: 新增 `--scan-watchlist` 监控池扫描命令, 写入 `watchlist` 表并输出排名
- **feat(v8/scripts)**: 新增 `weekly_scan.sh`; `daily_push.sh` 支持 Server酱推送(`SERVERCHAN_SENDKEY`)
- **feat(v8/report)**: 日报增加“今日决策”摘要
- **test(v8)**: `cargo test --lib` 24 passed

## v8.6.0 — P1 决策闭环: 选股/决策/调研/回测/外生因子(2026-08-15)

> 愿景更新: 面向个人的理财系统, 系统深度参与选股/买卖决策, 人负责最终下单执行。WebUI 映射到 3081。

- **feat(v8/decision)**: 新增 `src/decision.rs` 决策引擎
  - 综合 MA20 信号、Q4/Q1/Q6 量价因子、AI 状态(`etf_ai_signal`)、持仓/止损/止盈, 输出综合评分、建议动作(BUY/SELL/REDUCE/HOLD/WAIT)、参考价、建议份额
  - 新增 `/decision` 买卖决策面板、`/watchlist` 主动选股排序、`/backtest` MA20 规则轻量回测
- **feat(v8/research)**: 新增 `/research` 深度调研页
  - 配置 `NVIDIA_API_KEY` 时调用 NV NIM 三 Agent(估值/资金/技术); 未配置时降级为本地规则模拟
  - 新增 `src/ai/client.rs` OpenAI 兼容客户端
- **feat(v8/exogenous)**: 新增 `migrations/003_exogenous.sql` 外生因子表 + `/exogenous` 页面, 为利率/汇率/资金面数据预留存储
- **feat(v8/web)**: 端口从 8088 改为 3081, 导航增加 决策/选股/回测/调研/外生
- **test(v8)**: `cargo test --lib` 24 passed(含 decision 回测单测)
- **todo**: 外生因子真实数据导入 + IC 检验; 决策回测扩展为 MA20+因子+AI 对比

## v8.5.0 / v7.2.0 — 并行量化模型流程(2026-08-15)

> 多 CodeBuddy(hy3) 并行执行: v6 每日流程 + v7 M2 收口 + v8 模型接入优化 M1/M2/M4 + 待办清理。

- **feat(v7/M2)**: Q6 重定义为 RS 比率(60日), 与 Q1 秩相关从 1.0 降至 0.49; IC -0.066/t -4.3 仍负, 留 M3 验证
- **feat(v7/M2)**: F1/F2 财务因子落地(新浪源+TTM+公告日无前视); F1 现金流质量 IC +0.023/t2.28 弱正保留, F2 销售费用率不显著剔除
- **data(v7)**: 新增 `data/computer_software/financials/quarterly_20260804.parquet` 与更新因子结果
- **feat(v8/M1)**: Rust 量价因子 `strategy::factors_for`(Q4低换手/Q1动量/Q6 RS 60日), 信号页展示, 无前视; `cargo test --lib` 23 passed
- **feat(v8/M2)**: Python 研究侧 `模型/v8_etf_signal/` 读 `etf.db`, 复用 v5.6 长线特征, 写 `etf_ai_signal` 25,048 行/12标的; 无前视截断验证 20/20
- **feat(v8/M4)**: `guard_rules.rs` 第4关状态过滤(软规则, 不硬拦截), `etf_ai_signal` 缺表自动降级
- **fix(v6)**: Server酱 SendKey 从硬编码迁移到环境变量, 保留降级
- **docs(v5.6)**: 修正 `模型/v5.6.0_长线特征/CHANGELOG.md` 为 v5.6.0 内容
- **data(v6)**: 每日流程已跑通(数据至 2026-08-14); AI 分析因本地 llama-server 未启动而跳过

## v8.4.3 — 选股动态化与启动自动拉数(2026-08-13)

- **feat(v8/strategy)**: 监控标的从硬编码 4 只改为运行时动态枚举
  - 新增 `watch_symbols(conn)`: 从 `daily_bar` 读 `DISTINCT ts_code`(按代码升序); 表空/查询失败回退 `WATCH_SYMBOLS` 常量, 任何环境都有可用标的
  - `latest_signals` / `verify_against_table` 泛型化为 `<S: AsRef<str>>`, 同时兼容 `&[&str]` 与 `&[String]` 两类调用点
  - `symbol_name` 改为返回 `String`, 未知代码兜底显示代码本身(不再显示"未知")
  - 实测: 日报/信号面板/防线/提醒/桌面下拉框全部自动列出 `daily_bar` 中全部标的(当前 12 只, 含宽基/商品/行业指数)
- **feat(v8)**: 启动即自动拉取当日数据(fail-soft)
  - 新增 `src/data_refresh.rs::try_refresh(project_root)`: 后台异步执行 `data/etf_strategy/daily_pull_etf.py`(可由环境变量 `V8_PULL_SCRIPT` 覆盖), 失败/缺失仅打印警告、不阻塞、不报错退出
  - 桌面端(`desktop/mod.rs` 在 `run()` 内 `std::thread::spawn`)与网页端(`bin/etf-v8.rs` 在 `main` 内 spawn)启动即异步拉取, 做到"打开即是最新"
- **test(v8)**: `cargo test --lib` 5 项全过; `cargo build --release --bin etf-v8-desktop` 链接通过
- **data(v8)**: 每日流程(2026-08-15)— 4 只 ETF 增量拉取至 2026-08-14(各 +2 行: 08-13/08-14), `etf_signal` 重算, `--daily-report` 12/12 核对一致; 主攻 588000 由 08-12 BUY(1.833)回落至 08-14 WAIT(1.814, 跌破 MA20 -0.03%), 159915/518880/510300 维持 BUY; 提醒通道输出 4 指数 WAIT→BUY 翻转(ALERT, 指数数据止于 08-05 为旧信号对比)+ 创业板ETF BUY(INFO)

---

## v8.4.2 — 桌面端中文与启动器修复(2026-08-13)

- **fix(v8/desktop)**: 解决 egui 默认字体无中文导致的"口口口"方块问题
  - 启动时动态加载系统字体候选(DroidSansFallbackFull / NotoSansCJK / NotoEmoji)作为 fallback
  - 同时激活之前未调用的 `theme::apply()`, 暗色金融终端主题生效
- **fix(v8/desktop)**: 移除所有 emoji 字符(🏠/🛡/💰/📈/⚠/✅/❌ 等),避免不同系统 emoji 字体缺失/排版异常
  - 导航改为 `[H] 总览` / `[G] 三关防线` / `[T] 成交录入`
  - 标题、按钮、提醒文案改为纯文字, 不再依赖系统 emoji 字体
- **fix(v8/desktop)**: 修复顶部品牌栏重复 "ETF ETF 交易辅助 v8"
- **chore(v8)**: 新增 `~/.local/share/applications/etf-v8.desktop` 与桌面图标安装,GNOME 应用菜单/桌面可双击启动
- **test(v8)**: 建立虚拟显示器(Xvfb+fluxbox)自动截图审查流程,验证桌面端实际渲染效果

---

## v8.4.1 — 健壮性与稳定性加固(2026-08-13)

- **fix(v8/strategy)**: 取数后守卫非有限值, 隔离脏数据
  - `latest_signal_for` / `recent_signals` 在 `rows.len() >= MA_WINDOW` 后加 `is_finite()` 校验, 含 NaN/Inf 则不出信号/返回空序列(不污染 MA 与偏离度)
  - `deviation`/`signal_of`/`strength_of` 对非有限值行为已确定(不 panic)
- **fix(v8/desktop)**: `draw_chart` 入口校验 `close`/`ma` 全部 `is_finite()`, 含非有限值显示"(数据异常)"而非产出 NaN 坐标致渲染崩溃
- **fix(v8/web)**: `bin/etf-v8.rs` 启动链路 `panic!` 改为 `eprintln + process::exit(1)`, 与桌面端一致; `cfg_path.to_str()` 失败不再静默回退字面量(改为报错退出)
- **refactor(v8/guard)**: `signal_since_date` 去 `rows.last().unwrap()`, 改 `last().map(...)` 防御性写法
- **test(v8)**: 新增 `robustness_non_finite_safe` 单测, 固化纯函数层对 NaN/Inf 不 panic

---

## v8.4.0 — 项目结构分层重构(2026-08-13)

- **refactor(v8)**: 多 bin 分层, cargo feature 隔离网页端/桌面端
  - `[features]` `web`(axum/tower/tower-http/askama) 与 `desktop`(eframe/notify-rust) 可选; 默认双开
  - `src/lib.rs` 分端模块 gate: `routes`/`templates` 仅 `web`, `desktop` 仅 `desktop`
  - bin 加 `required-features`(网页端=`web`, 桌面端=`desktop`)
  - 共享后端不变: `cli/config/db/ledger/reminder/strategy/ai`
  - 效果: 桌面端不再编译 axum/askama 栈, 网页端不再编译 eframe
- **feat(v8)**: 激活 `src/ai/` 为有效模块
  - `ai::Regime`(Bull/Bear/Neutral) + `ai::regime_for(conn, ts_code)` 读 `etf_ai_signal` 表
  - 为模型接入策划书(M4 第4关)固化 Rust 侧读表契约; 表缺失/无行降级为 None
- **验收**: `cargo build` / `--features desktop` / `--features web` 三组合均通过; `cargo test --lib` 5 项通过

---

## v8.3.0 — M3 每日推送 + M4 三关防线(本地版)(2026-08-13)

> 用户拍板:**两个一起做** + 通道**先本地降级**(终端打印 + 页面标红,不依赖外部凭证)。

- **feat(v8)**: M3 每日自动推送(本地降级)
  - `daily_reminder` 表(`migrations/002`)+ `reminder.rs`(compute/publish/todays/ack)
  - 提醒类型:信号翻转(flip)/ 偏离超阈(dev)/ 持仓破止损线(stop,ALERT)/ 达止盈(target)/ 空仓+BUY 建仓(build)
  - `cli --daily-report` 现算提醒并写库(同日报 `kind:ts_code` 去重,保留已读);`scripts/daily_push.sh` 拉数+重算+打印供 cron 调
  - 首页红标 banner + `GET /ack-reminder/{id}` 标记已读;**止损施压复用此通道**(破线即 ALERT)
- **feat(v8)**: M4 三关防线(本地版,无外部通道)
  - `strategy/guard_rules.rs`:第1关 冷却期(信号生效≥1 交易日)/ 第3关 规则检查(信号一致性·加仓浮亏禁令·周频率·单一标的预算·止损尊重,含硬拦截)/ 信号生效日回扫
  - `routes/guard.rs` + `templates/guard.html`:三关流程页,POST 过三关写 `guard_log`,放行跳转 `/trade?guard=ok`
  - 导航启用 🛡 防线
- **验收**: 待 cargo build + 手动验证

---

## v8.2.0 — UI 推倒重来 + M2 成交/持仓(2026-08-13)

> 定位确认(用户拍板):**辅助决策**——系统出信号/跟踪/防线, 下单由人在券商 App 执行后回来录入。UI 全新视觉 + 内联 SVG 日线曲线 + 成交录入/持仓跟踪落地。

- **feat(v8)**: UI 推倒重来
  - `base.html` 全新视觉:金融终端风深色主题、sticky header、响应式 grid、tabular-nums 数字对齐
  - `strategy::chart_svg_data` 服务端生成内联 SVG 坐标(close+MA20 双线、y 刻度、日期轴, 零前端依赖)
  - `/signal`: 4 标的卡片网格, 每卡近 60 日曲线 + 信号变化标记(WAIT→BUY)+ 近 5 日表
  - `/`: 今日信号总览 + 588000 主攻曲线卡 + 数据状态
  - `build.rs`: cargo 追踪 templates/ 变更(askama 编译期内联, 否则改模板不重编——踩坑修复)
- **feat(v8)**: M2 成交录入 + 持仓跟踪
  - `ledger.rs` apply_trade: 事务写 trade_record + 维护 position(BUY 加权成本/重算参考线, SELL 减仓, 清零 CLOSED); 超卖/非法输入拦截
  - `ledger.rs` open_position: 现价/浮盈/持有天数/距止损/距目标跟踪视图
  - `/trade` 表单录入 + 持仓卡 + 成交历史; 日报首页同步挂持仓卡
  - `[trade]` 配置: stop_loss_pct=-10% / take_profit_pct=+17% / initial_cash=1000(用户确认 1000 元实盘)
  - ⚠️ 止损/止盈是**参考线**, 不自动执行(回测已证机械止损无效, 只做心理防线)
- **验收**: cargo build 0 error 0 warning; /trade 全链路实测(BUY 500 → 持仓卡 成本1.833/止损1.65/目标2.14 → SELL 500 → 回空仓; 超卖 303 报错); 测试数据已清理

---

## v8.1.0 — M1 信号 + 日报闭环(2026-08-13)

> 核心闭环落地:数据每日增量 → MA20 信号 → Web 面板 + CLI 日报。决策仍由本人手工执行,系统只做参考与验证。

- **feat(v8)**: `strategy/mod.rs` Rust 自算 MA20
  - 无前视:窗口只取当前行及之前 19 行;不足 20 日不出信号
  - `verify_against_table` 与 Python 侧 `etf_signal` 表核对(close/ma20/signal 三方一致)
  - `WATCH_SYMBOLS` 4 标的常量 + `symbol_name` 中文名统一,消除 routes 内 3 处重复
- **feat(v8)**: `routes/signal.rs` `/signal` 信号面板 — 4 ETF 当日信号 + 偏离度 + 近 5 日走势 + Rust/DB 核对状态
- **feat(v8)**: `routes/dashboard.rs` 日报视图改用 strategy 模块,与信号面板同源(修复锁失败分支类型不匹配、补 Template 导入)
- **feat(v8)**: `cli.rs` + `main.rs --daily-report` — 纯文本日报,含信号变化提示(WAIT→BUY 等)、主攻 588000 建议、核对结果;核对不一致时退出码非 0 便于 cron 感知
- **data**: 4 只 ETF 增量拉取至 2026-08-12(各 +3 行),`etf_signal` 重算
- **验收**: cargo build 0 error;`/` 与 `/signal` HTTP 200 渲染正常;`--daily-report` 输出 4 标的信号 + 核对 4/4 一致,退出码 0
- **信号快照(2026-08-12)**: 588000 +0.67% BUY(WAIT→BUY 刚站上)/ 159915 +2.96% BUY / 518880 +6.27% BUY / 510300 +1.04% BUY

---

## v8.0.0 — ETF 交易辅助系统正式启动(2026-08-11)

> 把《ETF实盘流程方案.md》6 步骤 + 3 道防线,用 Rust + Web 落成本地单用户交易辅助软件。
> 独立于路线 C 量化研究线(v7.x),CHANGELOG 独立 v8 区块。

- **docs(v8)**: 新增 `指引计划/v8设计方案.md` — 完整架构设计
  - 技术栈:Rust 1.97.1 + axum 0.8 + askama 0.16(SSR) + rusqlite(bundled) + reqwest(NV NIM)
  - 数据层混合架构:akshare(Python/cron)拉数入 etf.db,Rust 直连 SQLite 只读
  - AI 改用 NVIDIA NIM API(OpenAI 兼容,替代原方案本地 llama-server),key 走环境变量
  - 6 步骤 + 3 道防线逐条映射到 routes/strategy/ai 模块
  - 新增 4 张表(watchlist/deep_research/position/guard_log),不污染既有 4 表
  - 分 5 个里程碑交付(M0 脚手架 → M5 周扫描 cron)
- **决策记录**:数据层=混合 / 前端=SSR / 范围=全套 / 编号=v8 / AI=NV NIM 做深度调研主力
- 待对齐颗粒度见设计文档第九节(NV 模型选型/监控池板块/推送方式/首单标的/止盈目标)

---

## v7.1.0 — ETF 数据层升级为 SQLite(2026-08-10)

> CSV 裸写 → SQLite 结构化存储,为实盘交易与信号提供可追溯的数据底座。

- **feat(etf-db)**: 新增 `data/etf_strategy/` 四件套脚本
  - `init_db.py` — 建库初始化,幂等;统一 `connect()` 入口,每次连接强制 4 条 PRAGMA(`journal_mode=WAL` / `synchronous=NORMAL` / `cache_size=-8000` 即 8MB / `foreign_keys=ON`)
  - `migrate_csv_to_db.py` — `数据/*.csv` 8 个宽基指数导入 `daily_bar`,UPSERT 防重,自动校验行数
  - `daily_pull_etf.py` — akshare 拉 4 只 ETF(588000/159915/518880/510300)日线 upsert,并写 `data_source` 批次留痕
  - `signal_check.py` — SQL 窗口函数算 MA20,`close > MA20 → BUY` 否则 `WAIT`,写入 `etf_signal`
- **feat(etf-db)**: 4 张表结构落地
  - `daily_bar` (PK `ts_code+trade_date`) — 指数与 ETF 共表,`amount`/`adj_factor` 无数据时留 NULL 不填充
  - `etf_signal` (PK `ts_code+trade_date`) — 另建 `idx_etf_signal_trade_date`,支撑「按日期查全部 ETF 信号」(EXPLAIN QUERY PLAN 已确认命中索引)
  - `trade_record` — 实盘成交流水,`side` 带 `CHECK(side IN ('BUY','SELL'))` 约束
  - `data_source` — 每次拉取的来源/参数/akshare 版本/时间/行数,可回溯「某天数据怎么来的」
- **验收**: `init_db.py` 连跑两次幂等;迁移后 CSV 来源 43,702 行与 CSV 行数之和完全一致;叠加 ETF 11,568 行后 `daily_bar` 共 55,270 行;`etf_signal` 55,042 行(差额 = 12 标的 × 19 行不足 MA20 窗口,不填充);`PRAGMA integrity_check` = ok
- **chore**: `.gitignore` 排除 `*.db` / `*.db-wal` / `*.db-shm` — 数据库为可完全重建的二进制产物,不进版本库
- **接口备忘**: akshare 1.18.84 的 `fund_etf_hist_sina(symbol)` **只有 symbol 一个参数**,无 `period`/`start_date`,传旧参数会 TypeError;该源不提供复权因子
- **ts_code 约定**: 指数沿用文件名别名(`hs300`/`cybz`/…),ETF 用新浪 symbol(`sh588000`/…);别名为过渡方案,后续可补真实代码映射后 UPDATE

---

## ETF 操盘研究(2026-08-10)

- **docs**: 新增 `指引计划/ETF回测_20260810.md` — 四标的(510300/159915/588000/518880)MA 规则回测(近3年,无前视,万1成本)
  - 结论:588000 主攻(R1 站上MA20买/跌破卖 +108.6% 跑赢买入持有);MA60/止损为负优化应删除;黄金=买入持有压舱石;510300 震荡市不择时
- **chore(理财模拟)**: 保留半成品模块(配置+行情接口)作参考,后续开发暂停(用户转向手动操盘)
- **docs(project-mgmt)**: TASKS.md 新增"二.5 ETF 操盘研究"区块;AGENTS.md 补 ETF 回测引用
- **docs(追加)**: 长周期验证完成 — 全量历史重跑确认 588000 优势稳健(超额 +77.1%),适用边界收敛为高波动成长资产;新增 `指引计划/ETF操盘流程图.md`(Mermaid 决策流程)

---

## 项目管理体系建设(2026-08-10)


- **docs(project-mgmt)**: 新增根目录 `AGENTS.md`(协作者入口:结构/命令/约定/流程/陷阱)+ `指引计划/TASKS.md`(主线M1-M4任务追踪+待办队列+质量门)+ `指引计划/GIT_WORKFLOW.md`(Conventional Commits 成文规范)
- **docs**: 方案评估文档更名(朋友方案评估→方案评估)+ 新增 `文档归档/项目文档全集.md`(全仓库 md 无损整合)
- **data/chore(v6)**: 8 指数日线更新至 8-05 + 8-04~8-06 每日运行产物入库,工作区恢复干净

---

## v6 — 模块化每日滚动研究系统(当前)


| 版本 | 日期 | 变更 |
|------|------|------|
| v7.0.0 | 2026-08-04 | **方法论重构**: 确立路线C(软件开发板块轮动)为主线, v6冻结为基线 |
| v6.2.1 | 2026-08-04 | **fix**: 运行问题修复(语法错误/模块名冲突/依赖升级/路径修复) |
| v6.2.0 | 2026-07-30 | 批量推理引擎 + 参数网格 + 特征重要性 + 动态风控优化 |
| v6.1.0 | 2026-07-30 | v5.6 长线特征上线 + 动态风控 + 回填加速 + 接口标准化 + 数据校验 |
| v6.0.1 | 2026-07-29 | **fix**: 修复 PaperLedger 持久化失败 |

### v6.2.1 变更
- **fix**: main.py f-string 转义引号语法错误(Python 3.14 无法解析)→ 改为预计算变量
- **fix**: live/signal.py 与标准库 signal 模块同名导致循环导入 → 重命名 signal_gen.py
- **chore**: PyO3 0.21→0.29 + numpy 0.21→0.29,支持 Python 3.14(原版本 cargo build 失败)
- **fix**: daily_run.sh 与 crontab 路径指向旧目录 /home/shengzhaoyuan/Quant → 更正为 ~/Projects/Quant(每日任务曾中断)
- **docs**: 新增《项目报告》(技术栈/架构/环境/进度/可行性评估)
### v6.2.0 变更
- **批量推理引擎**：LGB+LSTM 一次性预计算全量特征和序列→回填循环只做风控/优化，1590天 < 5分钟
- **多进程参数网格**：`--preset baseline aggressive` → `multiprocessing.Pool` 并行，4 核 4 组 < 1 分钟
- **交易成本建模**：回填 ledger 传入 commission=0.08%（万三佣金 + 万五滑点）
| v6.0.0 | 2026-07-28 | 模块化架构上线：Riskfolio-Lib 组合优化 + 每日自动调度 + 模拟账本 |

### v6.1.0 变更
- **v5.6.0 长线特征模型**：20→34 维特征（偏离度/均线排列/分位数/趋势持续性/市场广度）
  - WF OOS Sharpe 0.29→0.404（+39%），年化 4.33%→7.52%
- **动态风控**：`_classify_market_regime()` 三态判定 → 强势放宽（50%/35%）/ 弱势收紧（25%/15%）
- **回填加速**：预计算特征矩阵，2h→~30min
- **adapter 硬编码修复**：4 处 lgb_cols → `_get_feature_cols()` 动态提取，零硬编码
- **接口规范**：`模型/STRATEGY_INTERFACE.md`，新策略版本只需实现指定函数
- **敏感性测试框架**：`sensitivity_test.py`，阈值 ±5% 扰动验收
- **数据完整性校验**：`daily_pull.py` 拉取后自动比对所有指数日期对齐

### v6.0.1 变更
- **修复账本持久化**：`ledger_state.json` 被写入空初始状态后，`_save()` 未能正确覆盖，导致每日持仓丢失
  - 新增 `PaperLedger.restore_from_reports()` 类方法，从 reports 重建完整状态
  - 新增 `_looks_broken()` — 加载时自动检测损坏状态并触发恢复
  - `_save()` 添加写前校验，防止写入异常数据
- **优化 main.py**：ledger 实例从创建两次改为一次复用，减少 I/O
- 新增 `--repair` CLI 命令，一键从报告恢复账本

### 核心变化 (v6.0.0)
- 从单体 `strategy.py` 拆分为 5 个独立模块（data → feature → model → portfolio → ledger）
- 集成 Riskfolio-Lib（HRP / BL / Risk Parity 三种优化方法）
- 每日 cron 触发，全流程自动化（训练→推理→优化→风控→记账→报告）
- 模拟账本 PaperLedger：虚拟 100 万，持久化状态，滚动指标
- 配置中心 `config.py`：一行切换模型、调整风险参数
- 不投真金白银，滚动运行直到策略稳定

---

## v5 — 组合优化 + 风控（已完结）

| 版本 | 日期 | 变更 |
|------|------|------|
| v5.5.0 | 2026-07-28 | 分批建仓：强档满仓 40%，弱档观察仓 5% |
| v5.4.0 | 2026-07-28 | 快速模式：fast=True，近 3 年快速验证 |
| v5.3.0 | 2026-07-28 | 贝叶斯调参：集成 Optuna TPE + Hyperband |
| v5.2.0 | 2026-07-28 | 深度调参：max_dd=30%, vol_target=25% |
| v5.1.0 | 2026-07-28 | 参数调优：max_dd=25%, vol_target=20% |
| v5.0.0 | 2026-07-28 | 组合优化 + 风险预算 + DD 止损 |

### 最优版本：v5.2 — Sharpe 0.20 / 累计 27.75%

---

## v4 — Ensemble 双模型（已完结）

| 版本 | 日期 | 变更 |
|------|------|------|
| v4.4.0 | 2026-07-27 | 优化版：LSTM+Attention，速度 ×3 |
| v4.3.0 | 2026-07-27 | 加入 Attention 机制 |
| v4.2.0 | 2026-07-27 | LSTM 横截面特征 |
| v4.1.0 | 2026-07-27 | 横截面特征工程 |
| v4.0.0 | 2026-07-27 | LGB(Lambdarank) + LSTM(12-dim) Ensemble |

### 最优版本：v4.4 — Sharpe 0.33 / 累计 44.31%

---

## v3 — LSTM 时序（已完结）

| 版本 | 日期 | 变更 |
|------|------|------|
| v3.0.0 | 2026-07-27 | LSTM 时序预测 + walk-forward 回测 |

---

## v2 — LightGBM 多因子（已完结）

| 版本 | 日期 | 变更 |
|------|------|------|
| v2.2.0 | 2026-07-27 | LGBM + L1/L2 正则化 + 早停 |
| v2.1.0 | 2026-07-27 | LightGBM 多因子选股，首版正收益 ML |
| v2.0.0 | 2026-07-27 | 动量轮动（多指数，过于朴素不 work） |

---

## v1 — 双均线回测（完结）

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.1.0 | 2026-07-27 | 参数扫描 + expanding window 时序验证 |
| v1.0.1 | 2025-07-27 | 检验程序 Web 界面上线 |
| v1.0.0 | 2025-07-19 | 初始化项目；双均线策略 + 手写回测引擎 |

---

## 基础设施

| 组件 | 状态 | 说明 |
|------|------|------|
| 检验程序/app.py | ✅ | Flask Web 后端，支持回测触发/进度/报告浏览 |
| 模型/tuner.py | ✅ | 贝叶斯调参插件（Optuna TPE + Hyperband + warm start） |
| benchmark.py | ✅ | 跨模型基准测试对比 |
| v6/ | ✅ 当前 | 模块化每日流水线（v6 主线） |
