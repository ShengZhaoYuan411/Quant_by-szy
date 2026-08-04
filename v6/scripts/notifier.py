"""notifier.py — 推送模块。微信(Server酱) + Telegram"""
import json
from pathlib import Path

import requests

try:
    from v6.config import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, WECHAT_SENDKEY
except ImportError:
    TELEGRAM_BOT_TOKEN = ''; TELEGRAM_CHAT_ID = ''; WECHAT_SENDKEY = ''


def send_wechat(text: str) -> bool:
    """Server酱 推送微信。"""
    if not WECHAT_SENDKEY:
        return False
    url = f'https://sctapi.ftqq.com/{WECHAT_SENDKEY}.send'
    try:
        r = requests.post(url, json={'title': text.split('\n')[0], 'desp': text}, timeout=10)
        return r.json().get('code') == 0
    except Exception as e:
        print(f'[notifier] 微信发送失败: {e}')
        return False


def send_text(text: str) -> bool:
    """推送文本，优选微信 → 回退 Telegram"""
    if send_wechat(text):
        return True
    return send_telegram(text)


def send_telegram(text: str) -> bool:
    """发送纯文本消息到 Telegram。返回是否成功。"""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return False
    url = f'https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage'
    try:
        r = requests.post(url, json={
            'chat_id': TELEGRAM_CHAT_ID,
            'text': text,
            'parse_mode': 'Markdown',
        }, timeout=10)
        return r.json().get('ok', False)
    except Exception as e:
        print(f'[notifier] Telegram 发送失败: {e}')
        return False


def send_report(report: dict) -> bool:
    """把每日报告+AI分析格式化为可读消息并推送。"""
    m = report.get('ledger', {}).get('metrics', {})
    risk = report.get('risk_metrics', {})
    scores = report.get('scores', {})
    weights = report.get('weights', {})
    analysis = report.get('__analysis', '')

    # 前 3 看好
    top3 = sorted(scores.items(), key=lambda x: -x[1])[:3]
    score_lines = '\n'.join(f'  {k}: {v:.3f}' for k, v in top3)

    # 权重不为 0 的
    active_w = {k: v for k, v in weights.items() if v > 0.01}
    w_lines = '\n'.join(f'  {k}: {v*100:.1f}%' for k, v in sorted(active_w.items(), key=lambda x: -x[1]))

    text = (
        f"📊 *v6 每日报告*  `{report.get('date', '?')}`\n"
        f"模型: `{report.get('model', '?')}`\n\n"
        f"*净值*: {m.get('当前净值', '?'):.4f}\n"
        f"累计: {m.get('累计收益率%', '?'):+.2f}%  |  "
        f"夏普: {m.get('夏普比率', '?'):.2f}\n"
        f"回撤: {m.get('最大回撤%', '?'):+.2f}%  |  "
        f"胜率: {m.get('胜率%', '?'):.1f}%\n\n"
        f"*模型看好 TOP3*:\n{score_lines}\n\n"
        f"*持仓权重*:\n{w_lines}\n\n"
        f"风控: 回撤 {risk.get('dd', 0)*100:.1f}%  "
        f"现金因子 {risk.get('cash_factor', 1.0):.2f}"
    )
    if analysis:
        text += f"\n\n*AI 分析*:\n{analysis}"
    return send_telegram(text)
