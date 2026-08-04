#!/bin/bash
# daily_run.sh — crontab 入口脚本
# 每天被 crontab 调用: 拉数据 → 跑流水线 → AI 分析 → 推送

cd /home/shengzhaoyuan/Projects/Quant

# 日志
LOG_DIR="v6/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/daily_$(date +%Y%m%d_%H%M).log"

echo "========== v6 每日运行 $(date) ==========" | tee -a "$LOG_FILE"

# Step 1: 数据拉取
echo "[1/4] 拉取数据..." | tee -a "$LOG_FILE"
python3 v6/scripts/daily_pull.py >> "$LOG_FILE" 2>&1

# Step 2: 主流水线
echo "[2/4] 运行流水线..." | tee -a "$LOG_FILE"
python3 v6/main.py >> "$LOG_FILE" 2>&1

# Step 3: AI 分析（需要 llama-server 在 8089 运行）
echo "[3/4] AI 分析..." | tee -a "$LOG_FILE"
python3 v6/scripts/analyst.py --no-print >> "$LOG_FILE" 2>&1

# Step 4: 推送 + AI 分析结果
echo "[4/4] 推送..." | tee -a "$LOG_FILE"
python3 -c "
import sys; sys.path.insert(0, '.')
import json
from v6.scripts.notifier import send_report

# 读取最新报告
reports_dir = 'v6/reports'
files = sorted(__import__('pathlib').Path(reports_dir).glob('daily_*.json'), reverse=True)
if not files:
    print('无报告，跳过推送')
    exit()

with open(files[0]) as f:
    report = json.load(f)

# 尝试附带 AI 分析
analysis_path = 'v6/reports/analysis/analysis_' + report['date'].replace('-', '') + '.json'
try:
    with open(analysis_path) as af:
        analysis = json.load(af)
        report['__analysis'] = analysis.get('analysis', '')
except:
    pass

send_report(report)
print('推送完成')
" >> "$LOG_FILE" 2>&1

echo "========== 完成 ==========" | tee -a "$LOG_FILE"
