#!/usr/bin/env bash
# 首页滚动截图审查：截顶部/中部/底部三屏
set -u
BIN=/home/shengzhaoyuan/Projects/Quant/v8/target/release/etf-v8-desktop
OUT=/tmp/v8_shots
mkdir -p "$OUT"

pkill -f "Xvfb :99" 2>/dev/null
pkill -f etf-v8-desktop 2>/dev/null
rm -f /tmp/.X99-lock 2>/dev/null
sleep 1

Xvfb :99 -screen 0 1280x900x24 >/tmp/xvfb.log 2>&1 &
XPID=$!
sleep 1
fluxbox >/tmp/fb.log 2>&1 &
sleep 1

DISPLAY=:99 V8_INITIAL_PAGE=home "$BIN" >/tmp/v8.log 2>&1 &
VPID=$!
sleep 14

echo ">>> 首页第 1 屏（信号网格）"
DISPLAY=:99 ffmpeg -y -f x11grab -r 1 -s 1280x900 -i :99 -frames:v 1 "$OUT/v8_home_p1.png" 2>/tmp/ff.log

scroll_once() {
  PYTHONPATH=/home/shengzhaoyuan/.local/lib/python3.12/site-packages python3 - <<'PY'
from Xlib.display import Display
from Xlib.ext.xtest import fake_input
from Xlib import X
d = Display(':99')
root = d.screen().root
root.warp_pointer(700, 500)
d.sync()
for _ in range(6):
    fake_input(d, X.ButtonPress, 5)
    fake_input(d, X.ButtonRelease, 5)
    d.sync()
PY
}

echo ">>> 首页第 2 屏（走势图 / 持仓）"
scroll_once
sleep 1
DISPLAY=:99 ffmpeg -y -f x11grab -r 1 -s 1280x900 -i :99 -frames:v 1 "$OUT/v8_home_p2.png" 2>/tmp/ff.log

echo ">>> 首页第 3 屏（持仓 / 提醒）"
scroll_once
sleep 1
DISPLAY=:99 ffmpeg -y -f x11grab -r 1 -s 1280x900 -i :99 -frames:v 1 "$OUT/v8_home_p3.png" 2>/tmp/ff.log

kill "$VPID" 2>/dev/null
pkill -f etf-v8-desktop 2>/dev/null
kill "$XPID" 2>/dev/null
pkill -f "Xvfb :99" 2>/dev/null
echo "=== 完成 ==="
ls -la "$OUT"/v8_home_p*.png
