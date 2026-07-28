"""
v1 双均线回测策略模块。
统一接口：run(data_path, **params) -> dict
后续版本（v2/v3...）在每个模型目录下提供同名 strategy.py，接口一致。
"""
import pandas as pd
import numpy as np
from pathlib import Path


def _backtest_dual_ma(df, initial_capital=100_000, commission_rate=0.0003):
    """手写逐日回测引擎"""
    df = df.copy()
    cash = initial_capital
    shares = 0
    position = 0

    daily_positions, daily_cash, daily_shares = [], [], []

    for _, row in df.iterrows():
        sig = row['signal']

        if sig == 2 and position == 0:          # 金叉买入
            buy_price = row['open']
            # 高价标的（指数>100点）允许小数份额；低价标的取整百（A股规则）
            raw_shares = cash / (buy_price * (1 + commission_rate))
            if buy_price > 100:
                shares = raw_shares                     # 指数/ETF 允许任意份额
            else:
                shares = int(raw_shares / 100) * 100    # A 股最小交易单位 100 股
            if shares > 0:
                cost = shares * buy_price * (1 + commission_rate)
                cash -= cost
                position = 1
        elif sig == -2 and position == 1:        # 死叉卖出
            sell_price = row['open']
            proceeds = shares * sell_price * (1 - commission_rate)
            cash += proceeds
            shares = 0
            position = 0

        daily_positions.append(position)
        daily_cash.append(cash)
        daily_shares.append(shares)

    df['position'] = daily_positions
    df['cash'] = daily_cash
    df['shares'] = daily_shares
    df['total_value'] = df['cash'] + df['shares'] * df['close']
    df['returns'] = df['total_value'].pct_change()
    df['strategy_return'] = df['total_value'] / initial_capital - 1
    df['buyhold_value'] = initial_capital * (df['close'] / df['close'].iloc[0])
    df['buyhold_return'] = df['buyhold_value'] / initial_capital - 1

    return df


def _calc_metrics(result, risk_free_rate=0.03):
    """手写绩效指标"""
    n_days = len(result)
    years = n_days / 252

    total_return = result['total_value'].iloc[-1] / result['total_value'].iloc[0] - 1
    cagr = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0

    daily_ret = result['returns'].dropna()
    annual_vol = daily_ret.std() * np.sqrt(252)

    if daily_ret.std() > 0:
        excess_daily = daily_ret - risk_free_rate / 252
        sharpe = excess_daily.mean() / daily_ret.std() * np.sqrt(252)
    else:
        sharpe = 0

    cumulative = (1 + daily_ret).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = cumulative / running_max - 1
    max_drawdown = drawdown.min()

    wins = daily_ret[daily_ret > 0]
    losses = daily_ret[daily_ret < 0]
    win_rate = len(wins) / len(daily_ret) if len(daily_ret) > 0 else 0
    avg_win = wins.mean() if len(wins) > 0 else 0
    avg_loss = losses.mean() if len(losses) > 0 else 0
    profit_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
    calmar = cagr / abs(max_drawdown) if max_drawdown != 0 else 0

    bh_return = result['close'].iloc[-1] / result['close'].iloc[0] - 1
    bh_cagr = (1 + bh_return) ** (1 / years) - 1 if years > 0 else 0

    return {
        '累计收益率': round(total_return * 100, 2),
        '年化收益率_CAGR': round(cagr * 100, 2),
        '买入持有累计收益': round(bh_return * 100, 2),
        '买入持有年化收益': round(bh_cagr * 100, 2),
        '年化波动率': round(annual_vol * 100, 2),
        '夏普比率': round(sharpe, 2),
        '最大回撤': round(max_drawdown * 100, 2),
        '卡尔玛比率': round(calmar, 2),
        '胜率': round(win_rate * 100, 2),
        '平均盈利': round(avg_win * 100, 4),
        '平均亏损': round(avg_loss * 100, 4),
        '盈亏比': round(profit_loss_ratio, 2),
        '交易年数': round(years, 1),
        '总交易天数': n_days,
        '金叉次数': int((result['signal'] == 2).sum()),
        '死叉次数': int((result['signal'] == -2).sum()),
    }


def run(data_path: str,
        ma_short: int = 5,
        ma_long: int = 20,
        initial_capital: float = 100_000,
        commission_rate: float = 0.0003,
        **kwargs) -> dict:
    """
    v1 双均线策略入口。

    参数:
        data_path:         CSV 数据文件路径
        ma_short:          短期均线窗口 (默认 5)
        ma_long:           长期均线窗口 (默认 20)
        initial_capital:   初始资金
        commission_rate:   手续费率

    返回:
        dict: {metrics: {...}, summary: "...", raw: DataFrame(序列化后的)}
    """
    df = pd.read_csv(data_path, parse_dates=['date'], index_col='date')
    df.sort_index(inplace=True)

    # 计算均线和信号
    df['ma5'] = df['close'].rolling(window=ma_short).mean()
    df['ma20'] = df['close'].rolling(window=ma_long).mean()
    df['diff'] = df['ma5'] - df['ma20']
    df['signal_raw'] = np.sign(df['diff'])
    df['signal'] = df['signal_raw'].diff()

    # 回测
    result = _backtest_dual_ma(df, initial_capital=initial_capital, commission_rate=commission_rate)

    # 指标
    metrics = _calc_metrics(result)

    # 摘要
    cagr = metrics['年化收益率_CAGR']
    sharpe = metrics['夏普比率']
    summary = (
        f"策略{'跑赢' if cagr > metrics['买入持有年化收益'] else '跑输'}买入持有 | "
        f"夏普 {sharpe} | "
        f"最大回撤 {metrics['最大回撤']}%"
    )

    # 序列化净值曲线（供前端绘图）
    result_reset = result.reset_index()
    result_reset['date'] = result_reset['date'].astype(str)
    nav_data = result_reset[['date', 'total_value', 'buyhold_value', 'position']].to_dict(orient='records')

    return {
        'model': 'v1.0.0_双均线回测',
        'params': {
            'ma_short': ma_short,
            'ma_long': ma_long,
            'initial_capital': initial_capital,
            'commission_rate': commission_rate,
        },
        'metrics': metrics,
        'summary': summary,
        'nav_data': nav_data,
    }
