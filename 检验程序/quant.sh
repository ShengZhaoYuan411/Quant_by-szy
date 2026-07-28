#!/bin/bash
# quant — 一键启动 Quant 检验程序
# 用法: quant          → 启动 Web 检验程序
#       quant stop     → 停止后台服务
#       quant status   → 查看服务状态

set -e

PROJECT_DIR="$HOME/Quant/检验程序"
PORT=5000
PID_FILE="/tmp/quant-server.pid"
LOG_FILE="/tmp/quant-server.log"

is_running() {
    if [ -f "$PID_FILE" ]; then
        local pid=$(cat "$PID_FILE")
        if kill -0 "$pid" 2>/dev/null; then
            return 0
        fi
    fi
    if ss -tlnp 2>/dev/null | grep -q ":${PORT}.*python"; then
        return 0
    fi
    return 1
}

start_server() {
    if is_running; then
        echo "✅ 服务已在运行 → http://localhost:${PORT}"
    else
        echo "🚀 启动 Quant 检验程序…"
        cd "$PROJECT_DIR"
        setsid python app.py > "$LOG_FILE" 2>&1 < /dev/null &
        disown
        echo $! > "$PID_FILE"
        sleep 1.5
        if is_running; then
            echo "✅ 服务已启动 → http://localhost:${PORT}"
        else
            echo "❌ 启动失败，查看日志: tail -f $LOG_FILE"
            return 1
        fi
    fi
    if command -v microsoft-edge &>/dev/null; then
        microsoft-edge "http://localhost:${PORT}" &>/dev/null &
    elif command -v xdg-open &>/dev/null; then
        xdg-open "http://localhost:${PORT}" &>/dev/null &
    else
        echo "请手动打开 → http://localhost:${PORT}"
    fi
}

stop_server() {
    if [ -f "$PID_FILE" ]; then
        local pid=$(cat "$PID_FILE")
        if kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null
            echo "🛑 已停止服务 (PID $pid)"
        fi
        rm -f "$PID_FILE"
    fi
    pkill -f "python app.py" 2>/dev/null || true
}

status_server() {
    if is_running; then
        echo "✅ 运行中 → http://localhost:${PORT}"
    else
        echo "⭕ 未运行"
    fi
}

case "${1:-start}" in
    stop)  stop_server  ;;
    status) status_server ;;
    start|*) start_server ;;
esac
