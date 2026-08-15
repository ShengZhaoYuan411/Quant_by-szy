"""
v6 全局配置
==========
所有可调参数集中在这里，一行切换模型、数据路径、默认风险参数。
"""
import os
from pathlib import Path

# ── 目录 ──
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / '数据'
MODELS_DIR = ROOT / '模型'
REPORTS_DIR = ROOT / 'v6' / 'reports'
CACHE_DIR = ROOT / 'v6' / 'cache'

# ── 当前活跃模型（一行切换） ──
# 可选值: 'v5.5.0_分批建仓', 'v4.4.0_优化版', ...
ACTIVE_MODEL = 'v5.6.0_长线特征'

# ── 8 个指数 ──
INDICES = ['hs300', 'sz50', 'zz500', 'zz1000', 'cybz', 'sz_cz', 'sh_cz', 'zz_qz']

# ── 默认风险参数（v5.5 调优后的值） ──
RISK_PARAMS = {
    'max_per_idx': 0.40,        # 单指数最大仓位
    'vol_target': 0.25,         # 年化波动率目标
    'max_dd': 0.30,             # 最大回撤阈值
    'dd_floor': 0.50,           # 触发回撤止损后的仓位缩放
    'cost': 0.001,              # 单边交易成本
    'turnover_threshold': 0.05, # 换手率阈值
}

# ── 模拟账本 ──
LEDGER_INIT_CASH = 1_000_000   # 初始虚拟资金
LEDGER_COMMISSION = 0.0003     # 佣金费率

# ── 重训策略 ──
RETRAIN_INTERVAL = 5           # 每 N 天重训一次模型

# ── Telegram 推送（可选） ──
TELEGRAM_BOT_TOKEN = ''        # 留空则不推送
TELEGRAM_CHAT_ID = ''          # 你的 Telegram 用户 ID

# ── 微信推送（Server酱） ──
# SendKey 改为环境变量注入，禁止硬编码入库（git 历史中已有旧值，勿新增）。
# 读取 env 的降级：未配置时回退为空字符串，notifier 会跳过微信、自动降级到 Telegram。
WECHAT_SENDKEY = os.environ.get('WECHAT_SENDKEY', '')  # Server酱 SendKey（环境变量 WECHAT_SENDKEY）
