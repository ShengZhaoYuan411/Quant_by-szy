#!/usr/bin/env bash
# M3 每日自动推送(本地降级):增量拉数 → 重算信号 → 打印日报
# 日报会把"今日提醒"写入 daily_reminder 表(供首页红标),并在终端打印。
# 通道先本地降级,不依赖外部凭证(Server酱等可后续接入)。
#
# 用法(cron 例,交易日 15:30 后):
#   30 15 * * 1-5 cd /path/Quant/v8 && ./scripts/daily_push.sh >> /var/log/etf_v8_push.log 2>&1
#
# 提示:生产可先 `cargo build --release`,脚本改为运行 ./target/release/etf-v8 以省去每次编译。

set -u
cd "$(dirname "$0")/.." || exit 1
ROOT="$(pwd)"
DB_DIR="$ROOT/data/etf_strategy"
V8_DIR="$ROOT/v8"

# 1) 增量拉数(可选,失败不阻断日报)
if [ -f "$DB_DIR/signal_check.py" ]; then
  echo ">> [$(date '+%F %T')] 增量拉数 ..."
  ( cd "$DB_DIR" && python3 signal_check.py ) || echo "!! 拉数失败,沿用已有数据"
fi

# 2) 重算信号 + 生成日报(写入 daily_reminder 供首页标红)
cd "$V8_DIR" || exit 1
echo ">> [$(date '+%F %T')] 生成日报 ..."
cargo run --quiet -- --daily-report
