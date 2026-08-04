"""
analyst.py — AI 每日分析模块
=================================
每天收盘后，读取当日报告 → 调用本地 Qwen3.5 模型 → 输出诊断+建议。

用法:
    python scripts/analyst.py                    # 分析最新报告
    python scripts/analyst.py --date 2026-07-28  # 指定日期
"""
import sys, argparse, json, os
from pathlib import Path
from datetime import datetime

import requests

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / 'reports'
ANALYSIS_DIR = ROOT / 'reports' / 'analysis'
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

LLAMA_API = 'http://localhost:8089/v1/chat/completions'

# ── Prompt 模板 ──
SYSTEM_PROMPT = """你是一个 A 股量化策略研究助手。系统每日输出 8 个宽基指数的模型评分 + HRP 组合优化权重，虚拟资金 100 万用于纸面交易研究。

你的任务是为策略迭代提供有价值的诊断和建议。

背景知识：
- 模型：LightGBM + LSTM-Ensemble，Walk-Forward OOS Sharpe 0.29，年化 4.33%，OOS 最大回撤 -64%
- 策略：v5.5 分批建仓 — 高评分指数大仓位，低评分小仓位观察
- 组合优化：HRP（分层风险平价），波动率目标 25%，单指数上限 40%
- 这是研究阶段，不投真金白银

请按以下格式输出（每部分 2-3 句）：

📊 今日概况：评分最高的指数是什么、组合重仓了谁、净值变化方向
⚠️ 风险提示：回撤是否恶化、评分是否过度集中或分散、换手是否偏高
💡 改进建议：一条具体的、可执行的操作（如：调高风险厌恶/切换模型/调整特征周期/加止损规则）
🧪 研究方向：基于今日表现，建议下一步可以验证什么假设

要求：
- 不要输出原始数据表格
- 不要建议"停止使用模型"（这是研究系统，需要从失败中学习）
- 建议要具体，可以涉及：风控参数、模型选择、特征周期、组合方法
- 保持冷静分析的语气，像研究员而非客服"""


def read_report(date_str: str = None) -> dict:
    """读取最新或指定日期的报告"""
    if date_str:
        path = REPORTS_DIR / f'daily_{date_str.replace("-", "")}.json'
    else:
        files = sorted(REPORTS_DIR.glob('daily_*.json'), reverse=True)
        path = files[0] if files else None
    
    if not path or not path.exists():
        raise FileNotFoundError(f'报告不存在: {path}')
    
    with open(path) as f:
        return json.load(f)


def format_prompt(report: dict) -> str:
    """把报告格式化为给模型的输入"""
    m = report.get('ledger', {}).get('metrics', {})
    scores = report.get('scores', {})
    weights = report.get('weights', {})
    risk = report.get('risk_metrics', {})
    
    # 前3看好 + 后3看衰
    sorted_s = sorted(scores.items(), key=lambda x: -x[1])
    top3 = '\n'.join(f'  {k}: {v:.4f}' for k, v in sorted_s[:3])
    bot3 = '\n'.join(f'  {k}: {v:.4f}' for k, v in sorted_s[-3:])
    
    active_w = {k: f'{v*100:.1f}%' for k, v in weights.items() if v > 0.01}
    w_str = ', '.join(f'{k}={v}' for k, v in sorted(active_w.items(), key=lambda x: -float(x[1][:-1]))[:5])
    
    return (
        f"日期: {report.get('date', '?')}\n"
        f"模型: {report.get('model', '?')}\n\n"
        f"【净值指标】\n"
        f"当前净值: {m.get('当前净值', '?'):.4f}\n"
        f"累计收益率: {m.get('累计收益率%', '?'):+.2f}%\n"
        f"年化收益率: {m.get('年化收益率%', '?'):+.2f}%\n"
        f"夏普比率: {m.get('夏普比率', '?'):.2f}\n"
        f"最大回撤: {m.get('最大回撤%', '?'):+.2f}%\n"
        f"胜率: {m.get('胜率%', '?'):.1f}%\n\n"
        f"【模型得分 TOP3】\n{top3}\n\n"
        f"【模型得分 BOT3】\n{bot3}\n\n"
        f"【持仓 TOP5】\n{w_str if w_str else '空仓'}\n\n"
        f"【风控状态】\n"
        f"当前回撤: {risk.get('dd', 0)*100:.2f}%\n"
        f"现金因子: {risk.get('cash_factor', 1.0):.2f}\n"
    )


def call_llm(prompt: str, max_tokens: int = 500) -> str:
    """调用本地 llama.cpp API（非流式，兼容 OpenAI 格式）"""
    resp = requests.post(LLAMA_API, json={
        'model': 'qwen3.5',
        'messages': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': prompt},
        ],
        'max_tokens': max_tokens,
        'temperature': 0.3,
    }, timeout=120)
    
    if resp.status_code != 200:
        raise RuntimeError(f'API 返回 {resp.status_code}: {resp.text}')
    
    return resp.json()['choices'][0]['message']['content']


def call_llm_stream(prompt: str, max_tokens: int = 500):
    """调用本地 llama.cpp API（流式，边生成边 yield token）
    自行处理字节流避免 iter_lines 在 chunked 传输中切断 UTF-8 多字节字符。
    """
    resp = requests.post(LLAMA_API, json={
        'model': 'qwen3.5',
        'messages': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': prompt},
        ],
        'max_tokens': max_tokens,
        'temperature': 0.3,
        'stream': True,
    }, stream=True, timeout=120)

    if resp.status_code != 200:
        raise RuntimeError(f'API 返回 {resp.status_code}: {resp.text}')

    full_text = ''
    buffer = b''
    for chunk in resp.iter_content(chunk_size=1):
        if not chunk:
            continue
        buffer += chunk
        # 遇到换行就处理一行
        if chunk == b'\n':
            line = buffer.decode('utf-8', errors='replace').strip()
            buffer = b''
            if not line or not line.startswith('data: '):
                continue
            data_str = line[6:]
            if data_str == '[DONE]':
                break
            try:
                chunk_json = json.loads(data_str)
                delta = chunk_json['choices'][0].get('delta', {})
                content = delta.get('content', '')
                if content:
                    full_text += content
                    yield content
            except (json.JSONDecodeError, KeyError, IndexError):
                continue

    return full_text


def analyze(date_str: str = None, verbose: bool = True, stream: bool = True) -> dict:
    """主入口：读取报告 → 调用 AI → 保存分析"""
    report = read_report(date_str)
    date = report.get('date', datetime.now().strftime('%Y-%m-%d'))
    
    if verbose:
        print(f'[analyst] 分析 {date} 报告...')
    
    prompt = format_prompt(report)
    
    try:
        if stream and verbose:
            # 流式输出：边生成边打印
            analysis = ''
            for token in call_llm_stream(prompt):
                print(token, end='', flush=True)
                analysis += token
            print()  # 最后的换行
        else:
            analysis = call_llm(prompt)
    except Exception as e:
        result = {'date': date, 'error': str(e)}
        print(f'[analyst] ❌ AI 调用失败: {e}')
        return result
    
    result = {
        'date': date,
        'analysis': analysis,
        'model_used': 'Qwen3.5-2B-Q5_K_M (local)',
        'created_at': datetime.now().isoformat(),
    }
    
    # 保存
    out_path = ANALYSIS_DIR / f'analysis_{date.replace("-", "")}.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    if verbose:
        print(f'[analyst] ✅ 分析完成')
        print(analysis)
    
    return result


# ── 冒烟测试 ──
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--date', type=str, default=None)
    parser.add_argument('--no-print', action='store_true', help='不打印分析结果')
    parser.add_argument('--no-stream', action='store_true', help='禁用流式输出（等全部生成完再显示）')
    args = parser.parse_args()
    
    result = analyze(args.date, verbose=not args.no_print, stream=not args.no_stream)
    if result.get('error'):
        print(f'错误: {result["error"]}')
        sys.exit(1)
