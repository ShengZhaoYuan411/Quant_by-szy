#!/usr/bin/env bash
# 安装 ETF v8 相关 crontab(幂等)
# 用法: ./scripts/install_cron.sh
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
V8_DIR="$ROOT/v8"
mkdir -p "$ROOT/logs"
TMP_CRON="$(mktemp)"

# 现有 crontab
crontab -l 2>/dev/null > "$TMP_CRON" || true

add_if_missing() {
  local pattern="$1"
  if grep -F "$pattern" "$TMP_CRON" >/dev/null 2>&1; then
    echo "已存在: $pattern"
  else
    echo "$2" >> "$TMP_CRON"
    echo "新增: $2"
  fi
}

# 交易日 15:35 跑日报+推送(周一至五)
add_if_missing "daily_push.sh" "35 15 * * 1-5 cd $V8_DIR && ./scripts/daily_push.sh >> $ROOT/logs/etf_v8_push.log 2>&1"
# 周日 22:00 跑周扫描
add_if_missing "weekly_scan.sh" "0 22 * * 0 cd $V8_DIR && ./scripts/weekly_scan.sh >> $ROOT/logs/etf_v8_scan.log 2>&1"

# 写回
crontab "$TMP_CRON"
rm -f "$TMP_CRON"
echo "crontab 已更新:"
crontab -l | grep -E 'etf_v8|daily_push|weekly_scan' || true
