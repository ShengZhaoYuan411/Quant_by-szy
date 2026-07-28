"""
module_5_ledger.py  — 模拟账本
================================
虚拟 100 万资金，每日模拟买卖，记录净值曲线和滚动指标。

用法:
    from ledger.module_5_ledger import PaperLedger
    ledger = PaperLedger()
    ledger.update(weights, prices)   # 每日调用
    ledger.summary()                 # 输出当前指标
"""
import json, os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

V6_DIR = Path(__file__).resolve().parent.parent
DEFAULT_LEDGER_DIR = V6_DIR / 'ledger'
DEFAULT_LEDGER_FILE = DEFAULT_LEDGER_DIR / 'ledger_state.json'
DEFAULT_NAV_FILE = DEFAULT_LEDGER_DIR / 'nav_history.csv'


class PaperLedger:
    """
    模拟账本。
    状态保存在 ledger_state.json 中，重启不丢。
    """

    def __init__(self, init_cash=1_000_000, commission=0.0003,
                 state_file=None, nav_file=None):
        self.init_cash = init_cash
        self.commission = commission
        self.state_file = Path(state_file or DEFAULT_LEDGER_FILE)
        self.nav_file = Path(nav_file or DEFAULT_NAV_FILE)
        self.state_file.parent.mkdir(parents=True, exist_ok=True)

        # 初始化或恢复状态
        self._load_or_init()

    def _load_or_init(self):
        if self.state_file.exists():
            with open(self.state_file) as f:
                data = json.load(f)
            self.cash = data['cash']
            self.positions = data['positions']  # {idx: shares}
            self.nav_history = data.get('nav_history', [1.0])
            self.dates = data.get('dates', [])
        else:
            self.cash = self.init_cash
            self.positions = {}
            self.nav_history = [1.0]
            self.dates = []

    def _save(self):
        data = {
            'cash': self.cash,
            'positions': self.positions,
            'nav_history': self.nav_history,
            'dates': self.dates,
            'last_updated': datetime.now().isoformat(),
        }
        with open(self.state_file, 'w') as f:
            json.dump(data, f, indent=2)

    def _save_nav_csv(self):
        """另存一份 CSV 方便可视化"""
        if len(self.dates) != len(self.nav_history):
            return
        df = pd.DataFrame({'date': self.dates, 'nav': self.nav_history})
        df.to_csv(self.nav_file, index=False)

    def update(self, target_weights, prices, date=None, save=True):
        """
        模拟调仓。
        target_weights: dict {idx: target_weight%} 总和 ≤ 1
        prices: dict {idx: current_price}
        date: str, 默认为今天
        """
        if date is None:
            date = datetime.now().strftime('%Y-%m-%d')

        # 计算当前持仓市值
        total_value = self.cash
        for idx, shares in self.positions.items():
            price = prices.get(idx, 0)
            total_value += shares * price

        nav = total_value / self.init_cash
        self.nav_history.append(round(nav, 6))
        self.dates.append(date)

        # 计算目标持仓（股数）
        new_positions = {}
        for idx, target_w in target_weights.items():
            if target_w <= 0 or idx not in prices:
                continue
            target_value = total_value * target_w
            price = prices[idx]
            if price <= 0:
                continue
            shares = int(target_value / price / 100) * 100  # 按 100 股取整
            new_positions[idx] = shares

        # 计算调仓成本 + 更新现金
        old_shares = self.positions
        cost = 0.0
        proceeds = 0.0
        turnover = 0.0
        for idx in set(list(old_shares.keys()) + list(new_positions.keys())):
            old_s = old_shares.get(idx, 0)
            new_s = new_positions.get(idx, 0)
            price = prices.get(idx, 0)
            delta = abs(new_s - old_s)
            turnover += delta * price * self.commission
            if old_s > new_s:  # 卖出
                proceeds += (old_s - new_s) * price * (1 - self.commission)
            elif new_s > old_s:  # 买入
                cost += (new_s - old_s) * price * (1 + self.commission)

        # 更新持仓和现金
        self.cash = self.cash + proceeds - cost
        self.positions = {k: v for k, v in new_positions.items() if v > 0}

        if save:
            self._save()
            self._save_nav_csv()

        return {
            'nav': nav,
            'cash_ratio': round(self.cash / total_value, 4) if total_value > 0 else 1.0,
            'turnover_cost': round(turnover, 2),
            'position_count': len(self.positions),
        }

    def calculate_metrics(self, window=60):
        """计算滚动指标"""
        if len(self.nav_history) < 2:
            return {}

        navs = pd.Series(self.nav_history)
        returns = navs.pct_change().dropna()

        # 取最近 window 天
        if len(returns) > window:
            returns_window = returns.iloc[-window:]
        else:
            returns_window = returns

        ann_ret = (navs.iloc[-1] ** (252 / max(len(returns), 1)) - 1) * 100
        ann_vol = returns_window.std() * np.sqrt(252) * 100
        sharpe = (returns_window.mean() / (returns_window.std() + 1e-9)) * np.sqrt(252)

        peak = navs.cummax()
        dd = ((navs - peak) / peak).min() * 100

        win_rate = (returns_window > 0).mean() * 100

        cum_ret = (navs.iloc[-1] - 1) * 100

        return {
            '累计收益率%': round(cum_ret, 2),
            '年化收益率%': round(ann_ret, 2),
            '年化波动率%': round(ann_vol, 2),
            '夏普比率': round(sharpe, 2),
            '最大回撤%': round(dd, 2),
            '胜率%': round(win_rate, 2),
            '交易天数': len(returns_window),
            '当前净值': round(navs.iloc[-1], 4),
        }

    def summary(self, window=60):
        """输出可读摘要"""
        metrics = self.calculate_metrics(window)
        if not metrics:
            return '账本为空'

        lines = [
            f"模拟账本摘要 (最近 {min(window, metrics['交易天数'])} 天)",
            f"{'='*40}",
            f"当前净值: {metrics['当前净值']:.4f}",
            f"累计收益率: {metrics['累计收益率%']}%",
            f"年化收益率: {metrics['年化收益率%']}%",
            f"年化波动率: {metrics['年化波动率%']}%",
            f"夏普比率: {metrics['夏普比率']}",
            f"最大回撤: {metrics['最大回撤%']}%",
            f"胜率: {metrics['胜率%']}%",
            f"持仓数量: {len(self.positions)}",
            f"现金: ¥{self.cash:,.0f}",
        ]
        return '\n'.join(lines)

    def to_dict(self):
        """导出完整状态"""
        return {
            'cash': self.cash,
            'positions': self.positions,
            'nav_history': self.nav_history,
            'dates': self.dates,
            'metrics': self.calculate_metrics(),
        }


# ============ 冒烟测试 ============
if __name__ == '__main__':
    print('=== ledger 冒烟测试 ===')
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        ledger = PaperLedger(state_file=os.path.join(tmp, 'state.json'),
                             nav_file=os.path.join(tmp, 'nav.csv'))
        test_prices = {'hs300': 4000, 'sz50': 2800, 'zz500': 6200, 'zz1000': 7000,
                       'cybz': 2200, 'sz_cz': 15000, 'sh_cz': 3200, 'zz_qz': 5000}
        test_weights = {'hs300': 0.4, 'sz50': 0.2, 'zz500': 0.2}
        for i in range(5):
            r = ledger.update(test_weights, test_prices, date=f'2026-07-2{i}')
        print(ledger.summary())
        assert abs(ledger.nav_history[-1] - 1.0) < 0.01
        print('✅ 测试通过')
