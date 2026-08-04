"""
daily_run.py — 每日实盘主入口
crontab: 35 15 * * 1-5  cd ~/Quant && python -m v6.live.daily_run
"""
import sys, json, logging
from pathlib import Path
from datetime import date

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

LOG_DIR = ROOT / 'v6' / 'logs'
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s',
                    handlers=[logging.StreamHandler(),
                              logging.FileHandler(LOG_DIR / 'daily.log', encoding='utf-8')])
logger = logging.getLogger('daily_run')


def main():
    today = date.today().strftime('%Y-%m-%d')
    logger.info(f'=== {today} 实盘开始 ===')

    # 1. 拉数据
    logger.info('[1/4] 拉取数据...')
    import subprocess
    r = subprocess.run([sys.executable, str(ROOT / 'v6' / 'scripts' / 'daily_pull.py')],
                       capture_output=True, text=True)
    if r.returncode != 0:
        logger.error(f'数据拉取失败: {r.stderr}')
        return

    # 2. 生成信号
    logger.info('[2/4] 生成信号...')
    from v6.live.signal_gen import generate_signal
    signal = generate_signal()

    # 3. 格式化并推送
    logger.info('[3/4] 推送...')
    regime_emoji = {'bull': '🟢强势', 'neutral': '🟡震荡', 'bear': '🔴弱势'}
    lines = [
        f"📊 {signal.date} 信号",
        f"市场: {regime_emoji.get(signal.regime, signal.regime)}",
        f"{'─'*20}",
    ]
    for a in signal.actions:
        icon = '🟩' if a.direction == 'buy' else ('🟥' if a.direction == 'sell' else '⬜')
        lines.append(f"{icon} {a.idx}: {a.weight:.0%} | {a.reason}")
    lines.append(f"{'─'*20}")
    lines.append(f"置信度: {signal.confidence:.2f} | 风控: vol={signal.risk_state['vol_target']} max_per={signal.risk_state['max_per']}")
    text = '\n'.join(lines)

    from v6.scripts.notifier import send_text
    ok = send_text(text)
    logger.info(f'推送: {"✅" if ok else "❌ (未配置)"}')

    # 4. 写日志
    logger.info('[4/4] 保存日志...')
    log_data = {
        'date': signal.date, 'regime': signal.regime,
        'confidence': signal.confidence, 'risk_state': signal.risk_state,
        'raw_scores': signal.raw_scores,
        'actions': [{'idx': a.idx, 'dir': a.direction, 'weight': a.weight, 'reason': a.reason}
                    for a in signal.actions],
    }
    log_path = LOG_DIR / f'signal_{today.replace("-", "")}.json'
    with open(log_path, 'w') as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)

    logger.info(f'=== 完成, 日志: {log_path} ===')


if __name__ == '__main__':
    main()
