#!/bin/bash
cd /home/shengzhaoyuan/Quant

# 尝试读 checkpoint 目录
CKPT_DIR="v6/ledger/checkpoints"
if [ -d "$CKPT_DIR" ] && [ "$(ls -A $CKPT_DIR 2>/dev/null)" ]; then
    echo "--- Checkpoints ---"
    for f in $CKPT_DIR/ckpt_*.json; do
        label=$(basename "$f" .json | sed 's/ckpt_//')
        info=$(python3 -c "
j=__import__('json').load(open('$f'))
n=len(j['nav_history'])-1
d=j['dates'][-1] if j['dates'] else '?'
print(f'{n}天 | {d} | 净值{j[\"nav_history\"][-1]:.4f}')" 2>/dev/null)
        printf "  %-15s %s\n" "$label" "$info"
    done
fi

# 也显示主 ledger
if [ -f "v6/ledger/ledger_state.json" ]; then
    echo "--- 主账本 ---"
    python3 -c "
j=__import__('json').load(open('v6/ledger/ledger_state.json'))
n=len(j['nav_history'])-1
d=j['dates'][-1] if j['dates'] else '?'
print(f'{n}天 | {d} | 净值{j[\"nav_history\"][-1]:.4f} | ¥{j[\"cash\"]:,.0f} | {len(j[\"positions\"])}个持仓')
" 2>/dev/null
fi

# 检查回填进程
if pgrep -f "backfill_ledger" > /dev/null 2>&1; then
    echo "🔄 回填进程运行中"
else
    echo "⚪ 无活跃回填进程"
fi
