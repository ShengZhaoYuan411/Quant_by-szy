#!/usr/bin/env bash
# M3/P2 每日自动推送(本地降级 + 可选 Server酱)
# 用法(cron 例,交易日 15:30 后):
#   30 15 * * 1-5 cd /path/Quant/v8 && ./scripts/daily_push.sh >> /var/log/etf_v8_push.log 2>&1

set -u
cd "$(dirname "$0")/../.." || exit 1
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
REPORT="$(cargo run --quiet -- --daily-report 2>&1)"
echo "$REPORT"

# 3) 可选: Server酱推送(仅当配置了 SERVERCHAN_SENDKEY)
if [ -n "${SERVERCHAN_SENDKEY:-}" ]; then
  echo ">> [$(date '+%F %T')] 推送 Server酱 ..."
  python3 - "$SERVERCHAN_SENDKEY" "$REPORT" <<'PY'
import sys, urllib.parse, urllib.request
key, report = sys.argv[1], sys.argv[2]
data = urllib.parse.urlencode({
    "title": "ETF v8 日报",
    "desp": report,
}).encode()
req = urllib.request.Request(f"https://sctapi.ftqq.com/{key}.send", data=data, method="POST")
try:
    with urllib.request.urlopen(req, timeout=15) as r:
        print(r.read().decode("utf-8", "ignore")[:200])
except Exception as e:
    print(f"!! Server酱推送失败: {e}")
PY
fi
