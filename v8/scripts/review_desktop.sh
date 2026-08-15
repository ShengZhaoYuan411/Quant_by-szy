#!/usr/bin/env bash
# v8 桌面端虚拟显示器截图审查循环
# 用法: bash scripts/review_desktop.sh [home|guard|trade|all]
set -u
BIN=/home/shengzhaoyuan/Projects/Quant/v8/target/release/etf-v8-desktop
OUT=/tmp/v8_shots
mkdir -p "$OUT"

PAGE_ARG="${1:-all}"
case "$PAGE_ARG" in
  all) PAGES=(home guard trade) ;;
  *)   PAGES=("$PAGE_ARG") ;;
esac

# 清理可能残留的显示与服务
pkill -f "Xvfb :99" 2>/dev/null
pkill -f etf-v8-desktop 2>/dev/null
rm -f /tmp/.X99-lock 2>/dev/null
sleep 1

# 启动虚拟显示器 + 窗口管理器
Xvfb :99 -screen 0 1280x900x24 >/tmp/xvfb.log 2>&1 &
XPID=$!
sleep 1
fluxbox >/tmp/fb.log 2>&1 &
sleep 1
echo "Xvfb pid=$XPID"

for PAGE in "${PAGES[@]}"; do
  pkill -f etf-v8-desktop 2>/dev/null
  sleep 0.5
  echo ">>> 截图页面: $PAGE"
  DISPLAY=:99 V8_INITIAL_PAGE="$PAGE" "$BIN" >/tmp/v8.log 2>&1 &
  VPID=$!
  sleep 14   # 等待自动拉数完成并渲染
  DISPLAY=:99 ffmpeg -y -f x11grab -r 1 -s 1280x900 -i :99 -frames:v 1 "$OUT/v8_$PAGE.png" 2>/tmp/ff.log
  echo "    ffmpeg rc=$?"
  kill "$VPID" 2>/dev/null
  pkill -f etf-v8-desktop 2>/dev/null
  sleep 0.5
done

kill "$XPID" 2>/dev/null
pkill -f "Xvfb :99" 2>/dev/null
echo "=== 完成 ==="
ls -la "$OUT"
