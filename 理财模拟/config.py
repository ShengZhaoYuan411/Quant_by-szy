"""
理财模拟 — 全局配置
====================
无限期模拟盘:初始 10 万,仅可交易 A 股 / ETF / 国债逆回购。
交易决策由用户自己决定,系统负责记账/对账/报告,并输出量化信号作参考。
"""
from pathlib import Path

BASE = Path(__file__).resolve().parent

# ── 账户 ──
INIT_CASH = 100_000.0          # 初始资金 10 万
ACCOUNT = "sim"                # 账户名(未来可扩多账户)

# ── 费率(简化,与真实券商一致) ──
STOCK_COMMISSION = 0.0003      # 股票/ETF 佣金 万三,最低 5 元
MIN_COMMISSION = 5.0
STAMP_TAX = 0.0005             # 印花税,仅卖出收(2023-08 减半后 0.05%)
TRANSFER_FEE = 0.00001         # 过户费(沪市,双向,十万分之一)

# ── 逆回购 ──
# 沪市 204xxx(GC001/GC007...)10 万元起,深市 131xxx(R-001/R-007...)1000 元起
REPO_MIN_SSE = 100_000         # 沪市起点
REPO_MIN_SZSE = 1000           # 深市起点

# ── 状态文件 ──
STATE_DIR = BASE / "state"
STATE_FILE = STATE_DIR / "ledger.json"
REPORTS_DIR = BASE / "reports"
HISTORY_FILE = STATE_DIR / "nav_history.csv"
