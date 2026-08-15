# ETF v8 — 个人理财决策辅助系统

> 愿景：面向个人的理财系统，深度参与选股/买入/卖出决策；**系统给建议，人负责执行**。
> 当前选股面：19 只 ETF（宽基/行业/海外）。

## 启动

```bash
cd ~/Projects/Quant/v8
cargo run --bin etf-v8
# 打开 http://127.0.0.1:3081
```

## CLI

```bash
# 日报（含今日决策摘要）
./target/debug/etf-v8 --daily-report

# 周监控池扫描
./target/debug/etf-v8 --scan-watchlist --top 12
```

## 脚本

```bash
# 每日推送（可配 SERVERCHAN_SENDKEY）
v8/scripts/daily_push.sh

# 每周扫描
v8/scripts/weekly_scan.sh

# 安装 crontab
v8/scripts/install_cron.sh

# 外生因子导入 / IC 检验
env -u PYTHONPATH -u VIRTUAL_ENV python3.14 data/etf_strategy/import_exogenous.py <csv>
env -u PYTHONPATH -u VIRTUAL_ENV python3.14 data/etf_strategy/ic_test_exogenous.py

# 决策回测对比
env -u PYTHONPATH -u VIRTUAL_ENV python3.14 data/etf_strategy/backtest_compare.py sh588000
```

## 页面

| 路由 | 说明 |
|---|---|
| `/` | 日报 + 资产总览 |
| `/decision` | 买卖决策面板 |
| `/watchlist` | 主动选股 + 监控池管理 |
| `/signal` | MA20 信号面板 |
| `/backtest` | 回测 |
| `/research` | 深度调研 |
| `/exogenous` | 外生因子 |
| `/tickets` | 指令单 |
| `/review` | 决策复盘 |
| `/trade` | 成交录入 + 持仓 |
| `/guard` | 三关防线 |

## 环境变量

- `NVIDIA_API_KEY`：启用 NV NIM 三 Agent 深度调研；不配置则本地规则降级。
- `SERVERCHAN_SENDKEY`：启用 Server酱微信推送；不配置则仅本地打印。
