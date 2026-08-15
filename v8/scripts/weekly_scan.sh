#!/usr/bin/env bash
# P2 周监控池扫描: 计算决策并写入 watchlist 表, 供 /watchlist 页面使用。
# 用法(cron 例, 周日 22:00):
#   0 22 * * 0 cd /path/Quant/v8 && ./scripts/weekly_scan.sh >> /var/log/etf_v8_scan.log 2>&1
set -u
cd "$(dirname "$0")/../.." || exit 1
ROOT="$(pwd)"
DB_DIR="$ROOT/data/etf_strategy"
V8_DIR="$ROOT/v8"

if [ -f "$DB_DIR/signal_check.py" ]; then
  echo ">> [$(date '+%F %T')] 增量拉数 ..."
  ( cd "$DB_DIR" && python3 signal_check.py ) || echo "!! 拉数失败,沿用已有数据"
fi

cd "$V8_DIR" || exit 1
echo ">> [$(date '+%F %T')] 扫描监控池 ..."
cargo run --quiet -- --scan-watchlist --top 12
