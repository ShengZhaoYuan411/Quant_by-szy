"""
v1.1.0 · MA 参数扫描 + Expanding Window 回测引擎
================================================
核心改进：
  1. Expanding window 时序验证（避免 look-ahead bias）
  2. MA 参数网格自动扫描（短均线 × 长均线）
  3. 每窗口按夏普比率选最优参数

用法：
  from strategy import run
  result = run('数据/hs300.csv')
  或自定义网格：
  result = run('数据/hs300.csv', ma_short_list=[3,5,10], ma_long_list=[20,30,60])
"""

import pandas as pd
import numpy as np
import os

# ─── 默认参数网格 ─────────────────────────────────────────────
DEFAULT_MA_SHORT = [3, 5, 10, 15, 20]
DEFAULT_MA_LONG  = [20, 30, 60, 90, 120]
DEFAULT_MIN_TRAIN_YEARS = 3
DEFAULT_STEP_YEARS = 1

# ─── 回测基础函数 ─────────────────────────────────────────────

def _signal_dual_ma(df: pd.DataFrame, ma_short: int, ma_long: int) -> pd.DataFrame:
    """计算双均线信号"""
    df = df.copy()
    df['ma_s'] = df['close'].rolling(ma_short).mean()
    df['ma_l'] = df['close'].rolling(ma_long).mean()
    # 金叉: ma_s 上穿 ma_l; 死叉: ma_s 下穿 ma_l
    df['cross_up']   = (df['ma_s'] > df['ma_l']) & (df['ma_s'].shift(1) <= df['ma_l'].shift(1))
    df['cross_down'] = (df['ma_s'] < df['ma_l']) & (df['ma_s'].shift(1) >= df['ma_l'].shift(1))
    return df


def _backtest_core(df_signals: pd.DataFrame, initial_capital=100000, commission_rate=0.0003):
    """
    逐日回测核心（纯引擎，不含信号计算）。
    返回: (result_df, metrics_dict)
    """
    df = df_signals.reset_index(drop=True)
    capital = float(initial_capital)
    shares = 0.0
    in_position = False

    values = []
    daily_returns = []
    trade_dates = []
    trade_prices = []
    trade_types = []      # buy / sell
    trade_profits = []    # 每笔盈亏

    last_buy_price = 0.0

    for i in range(len(df)):
        close = float(df.at[i, 'close'])
        cross_up = bool(df.at[i, 'cross_up'])
        cross_down = bool(df.at[i, 'cross_down'])

        # 不允许当天同时出现金叉和死叉
        if cross_up and cross_down:
            cross_up = False
            cross_down = False

        if cross_up and not in_position:
            # 买入
            fee = capital * commission_rate
            shares = (capital - fee) / close
            capital = 0.0
            in_position = True
            last_buy_price = close
            trade_dates.append(df.at[i, 'date'] if isinstance(df.at[i, 'date'], str) else str(df.at[i, 'date']))
            trade_prices.append(close)
            trade_types.append('buy')

        elif cross_down and in_position:
            # 卖出
            fee = shares * close * commission_rate
            capital = shares * close - fee
            profit = (close - last_buy_price) / last_buy_price
            trade_profits.append(profit)
            shares = 0.0
            in_position = False
            trade_dates.append(df.at[i, 'date'] if isinstance(df.at[i, 'date'], str) else str(df.at[i, 'date']))
            trade_prices.append(close)
            trade_types.append('sell')

        total_value = capital + shares * close
        values.append(total_value)
        if i > 0:
            daily_returns.append((total_value - values[i - 1]) / values[i - 1])
        else:
            daily_returns.append(0.0)

    # 强制平仓
    if in_position:
        close_last = float(df.at[len(df) - 1, 'close'])
        fee = shares * close_last * commission_rate
        capital = shares * close_last - fee
        total_value_final = capital
    else:
        total_value_final = values[-1] if values else initial_capital

    df_result = df[['date', 'close']].copy()
    df_result['total_value'] = values
    df_result['position'] = 1.0
    # 对 position 做标记（实际上按日没有仓位精确标记，这里用 total_value 变化率近似）
    df_result['daily_return'] = daily_returns

    metrics = _calc_metrics(daily_returns, values, trade_profits, total_value_final, initial_capital, len(df))
    return df_result, metrics


def _calc_metrics(daily_returns, equity_curve, trade_profits, final_value, initial_capital, n_days):
    """计算绩效指标"""
    returns_s = pd.Series(daily_returns)
    equity_s = pd.Series(equity_curve)

    total_return = (final_value - initial_capital) / initial_capital

    # 年化收益
    years = n_days / 250
    annual_return = (final_value / initial_capital) ** (1 / years) - 1 if years > 0 else 0

    # 最大回撤
    peak = equity_s.cummax()
    drawdown = (equity_s - peak) / peak
    max_drawdown = drawdown.min()

    # 夏普比率
    risk_free = 0.02
    excess = returns_s.mean() - risk_free / 250
    sharpe = (excess / returns_s.std()) * np.sqrt(250) if returns_s.std() > 0 else 0

    # 卡尔玛比率
    calmar = annual_return / abs(max_drawdown) if max_drawdown < 0 else 0

    # 胜率 / 盈亏比
    win_count = sum(1 for p in trade_profits if p > 0)
    lose_count = sum(1 for p in trade_profits if p <= 0)
    total_trades = win_count + lose_count
    win_rate = win_count / total_trades if total_trades > 0 else 0
    avg_win = np.mean([p for p in trade_profits if p > 0]) if win_count > 0 else 0
    avg_loss = np.mean([p for p in trade_profits if p <= 0]) if lose_count > 0 else 0
    profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')

    # 夏普的年度化
    # 波动率
    volatility = returns_s.std() * np.sqrt(250)

    return {
        'total_return': round(total_return * 100, 2),
        'annual_return': round(annual_return * 100, 2),
        'max_drawdown': round(max_drawdown * 100, 2),
        'sharpe_ratio': round(sharpe, 2),
        'calmar_ratio': round(calmar, 2),
        'volatility': round(volatility * 100, 2),
        'win_rate': round(win_rate * 100, 2),
        'profit_factor': round(profit_factor, 2) if profit_factor != float('inf') else 999.99,
        'total_trades': total_trades,
        'total_return_raw': total_return,
        'final_value': final_value,
    }


# ─── Expanding Window 主逻辑 ──────────────────────────────────

def _train_test_split_dates(df, min_train_years, step_years):
    """按年份生成 expanding window 的 train/test 索引"""
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    years = df['date'].dt.year.unique()
    n_years = len(years)

    windows = []
    for start_test_year in range(years[0] + min_train_years, years[-1] + 1, step_years):
        train_mask = df['date'].dt.year < start_test_year
        test_mask = (df['date'].dt.year >= start_test_year) & (df['date'].dt.year < start_test_year + step_years)
        if test_mask.sum() < 50:  # 测试段至少 50 个交易日
            continue
        if train_mask.sum() < 250 * min_train_years * 0.8:  # 训练段至少约 80% 完整年
            continue
        windows.append({
            'train_start_year': years[0],
            'train_end_year': start_test_year - 1,
            'test_start_year': start_test_year,
            'test_end_year': min(start_test_year + step_years - 1, years[-1]),
            'train_idx': df.index[train_mask].tolist(),
            'test_idx': df.index[test_mask].tolist(),
        })
    return windows


def run(data_path, **params):
    """
    主入口：expanding window + MA 参数网格扫描

    参数：
        data_path       : CSV 数据路径
        ma_short_list   : 短均线候选值列表，默认 [3,5,10,15,20]
        ma_long_list    : 长均线候选值列表，默认 [20,30,60,90,120]
        min_train_years : 最小训练年数，默认 3
        step_years      : 步长（年），默认 1
        initial_capital : 初始资金，默认 100000
        on_progress     : 可选进度回调 on_progress(fraction: float)，0.0~1.0

    返回：
        dict: {model, params, metrics, summary, nav_data, window_details}
    """
    on_progress = params.pop('on_progress', None)
    initial_capital = params.get('initial_capital', 100000)
    commission_rate = params.get('commission_rate', 0.0003)
    ma_short_list = params.get('ma_short_list', DEFAULT_MA_SHORT)
    ma_long_list = params.get('ma_long_list', DEFAULT_MA_LONG)
    min_train_years = params.get('min_train_years', DEFAULT_MIN_TRAIN_YEARS)
    step_years = params.get('step_years', DEFAULT_STEP_YEARS)

    # 读取数据
    df = pd.read_csv(data_path)
    if 'date' not in df.columns:
        raise ValueError(f"数据缺少 'date' 列，现有列: {list(df.columns)}")
    if 'close' not in df.columns:
        raise ValueError(f"数据缺少 'close' 列，现有列: {list(df.columns)}")

    # 生成 expanding windows
    windows = _train_test_split_dates(df, min_train_years, step_years)

    if len(windows) == 0:
        raise ValueError(f"min_train_years={min_train_years} 太大，无法生成有效窗口。数据范围: {df['date'].min()} ~ {df['date'].max()}")

    # 每个窗口扫描并记录
    window_results = []
    all_test_daily_returns = []  # 汇总所有测试段的日收益
    all_test_nav = []            # 汇总净值数据

    for wi, w in enumerate(windows):
        df_train = df.iloc[w['train_idx']].copy()
        df_test = df.iloc[w['test_idx']].copy()

        best_sharpe = -999
        best_ma_s = ma_short_list[0]
        best_ma_l = ma_long_list[0]
        best_train_metrics = None

        # 网格扫描训练段
        for ma_s in ma_short_list:
            for ma_l in ma_long_list:
                if ma_s >= ma_l:
                    continue
                df_sig = _signal_dual_ma(df_train, ma_s, ma_l)
                df_sig = df_sig.dropna()
                if len(df_sig) < 100:
                    continue
                _, m = _backtest_core(df_sig, initial_capital, commission_rate)
                if m['sharpe_ratio'] > best_sharpe:
                    best_sharpe = m['sharpe_ratio']
                    best_ma_s = ma_s
                    best_ma_l = ma_l
                    best_train_metrics = m

        # 用最优参数跑测试段
        df_test_sig = _signal_dual_ma(df_test, best_ma_s, best_ma_l)
        df_test_sig = df_test_sig.dropna()
        df_test_result, test_metrics = _backtest_core(df_test_sig, initial_capital, commission_rate)

        # 报告进度
        if on_progress:
            on_progress((wi + 1) / len(windows))

        # 记录这个窗口的结果
        window_results.append({
            'window': wi + 1,
            'train_period': f"{w['train_start_year']}-{w['train_end_year']}",
            'test_period': f"{w['test_start_year']}-{w['test_end_year']}",
            'best_ma_short': best_ma_s,
            'best_ma_long': best_ma_l,
            'train_sharpe': round(best_sharpe, 2),
            'test_metrics': test_metrics,
        })

        # 累积日收益数据
        for _, row in df_test_result.iterrows():
            all_test_nav.append({
                'date': str(row['date'])[:10],
                'total_value': row['total_value'],
                'close': row['close'],
                'daily_return': row['daily_return'],
            })
            all_test_daily_returns.append(row['daily_return'])

    # ─── 汇总指标 ───────────────────────────────────────────────
    # 计算合并净值（按日拼接，每天重置为前一天的最终值）
    if all_test_nav:
        nav_df = pd.DataFrame(all_test_nav)
        # 重建连续净值：第一天的 total_value 不变，后续按日收益率累积
        nav_df['daily_return'] = nav_df['daily_return'].astype(float)
        cumulative = (1 + nav_df['daily_return']).cumprod()
        nav_df['total_value'] = initial_capital * cumulative
        # 买入持有基准
        nav_df['buyhold_value'] = initial_capital * (nav_df['close'] / nav_df['close'].iloc[0])
    else:
        nav_df = pd.DataFrame()

    # 汇总指标（所有窗口测试段的平均值）
    total_returns = [wr['test_metrics']['total_return_raw'] for wr in window_results]
    final_total_return = np.prod([1 + r for r in total_returns]) - 1

    # 使用汇总的日收益重算
    if len(all_test_daily_returns) > 0:
        ret_s = pd.Series(all_test_daily_returns)
        n_total_days = len(all_test_daily_returns)
        years_total = n_total_days / 250

        annual_ret = (1 + final_total_return) ** (1 / years_total) - 1 if years_total > 0 else 0
        # 最大回撤（从净值数据算）
        if len(nav_df) > 0:
            peak = nav_df['total_value'].cummax()
            dd = (nav_df['total_value'] - peak) / peak
            max_dd = dd.min()
        else:
            max_dd = -0.5
        sharpe = ((ret_s.mean() - 0.02 / 250) / ret_s.std()) * np.sqrt(250) if ret_s.std() > 0 else 0
        calmar = annual_ret / abs(max_dd) if max_dd < 0 else 0
        vol = ret_s.std() * np.sqrt(250)
    else:
        annual_ret = 0
        max_dd = 0
        sharpe = 0
        calmar = 0
        vol = 0
        final_total_return = 0

    # 胜率统计（所有窗口）
    all_trades = []
    for wr in window_results:
        all_trades.append(wr['test_metrics']['total_trades'])
    total_trades = sum(all_trades)

    # 从 window_results 汇总胜率
    win_rates = [wr['test_metrics']['win_rate'] for wr in window_results if wr['test_metrics']['total_trades'] > 0]
    avg_win_rate = np.mean(win_rates) if win_rates else 0

    # 最优参数统计（出现频率最高的）
    from collections import Counter
    param_pairs = [(wr['best_ma_short'], wr['best_ma_long']) for wr in window_results]
    param_counter = Counter(param_pairs)
    most_common_params = param_counter.most_common(3)

    metrics = {}
    # ── 与 v1.0.0 兼容的中文字段 ──
    metrics['累计收益率'] = round(final_total_return * 100, 2)
    metrics['年化收益率_CAGR'] = round(annual_ret * 100, 2)

    # 买入持有基准（用汇总净值首尾算）
    if len(nav_df) > 0:
        bh_total = nav_df['buyhold_value'].iloc[-1] / nav_df['buyhold_value'].iloc[0] - 1
        bh_cagr = (1 + bh_total) ** (1 / years_total) - 1 if years_total > 0 else 0
        metrics['买入持有累计收益'] = round(bh_total * 100, 2)
        metrics['买入持有年化收益'] = round(bh_cagr * 100, 2)
    else:
        metrics['买入持有累计收益'] = 0
        metrics['买入持有年化收益'] = 0

    metrics['年化波动率'] = round(vol * 100, 2)
    metrics['夏普比率'] = round(sharpe, 2)
    metrics['最大回撤'] = round(max_dd * 100, 2)
    metrics['卡尔玛比率'] = round(calmar, 2)
    metrics['胜率'] = round(avg_win_rate, 2)
    metrics['盈亏比'] = 0  # 跨窗口不计算
    metrics['交易年数'] = round(years_total, 1) if years_total > 0 else 0
    metrics['总交易天数'] = n_total_days
    metrics['金叉次数'] = 'N/A'  # 跨窗口不计算
    metrics['死叉次数'] = 'N/A'

    # ── v1.1.0 独有字段 ──
    metrics['验证窗口数'] = len(windows)
    metrics['最常见参数'] = f"MA({most_common_params[0][0][0]},{most_common_params[0][0][1]})" if most_common_params else 'N/A'
    metrics['参数出现次数'] = f"{most_common_params[0][1]}/{len(window_results)}" if most_common_params else 'N/A'

    # 文字摘要
    summary = (
        f"Expanding Window 验证（{len(windows)} 个窗口）\n"
        f"扫描 {len(ma_short_list)}×{len(ma_long_list)}={len(ma_short_list)*len(ma_long_list)} 组 MA 参数\n"
        f"汇总年化收益: {annual_ret*100:.2f}% / 总收益: {final_total_return*100:.2f}%\n"
        f"夏普: {sharpe:.2f} / 最大回撤: {max_dd*100:.2f}%\n"
        f"最常见参数: MA({most_common_params[0][0][0]},{most_common_params[0][0][1]}) 出现 {most_common_params[0][1]}/{len(window_results)} 个窗口"
    )

    # 净值数据（给前端画图）
    nav_data = []
    if len(nav_df) > 0:
        for _, row in nav_df.iterrows():
            nav_data.append({
                'date': str(row['date'])[:10],
                'total_value': round(float(row['total_value']), 2),
                'buyhold_value': round(float(row['buyhold_value']), 2),
                'position': 1.0 if float(row['total_value']) > float(row['buyhold_value']) else 0.5,
            })

    return {
        'model': 'v1.1.0_参数扫描',
        'params': {
            'ma_short_list': ma_short_list,
            'ma_long_list': ma_long_list,
            'min_train_years': min_train_years,
            'step_years': step_years,
            'initial_capital': initial_capital,
            'commission_rate': commission_rate,
        },
        'metrics': metrics,
        'summary': summary,
        'nav_data': nav_data,
        'window_details': window_results,
    }


# ─── 独立运行 ─────────────────────────────────────────────────
if __name__ == '__main__':
    import json
    # 找数据文件
    data_path = os.path.join(os.path.dirname(__file__), '..', '..', '数据', 'hs300.csv')
    data_path = os.path.abspath(data_path)
    print(f"数据文件: {data_path}")
    print(f"存在: {os.path.exists(data_path)}")

    if not os.path.exists(data_path):
        print("❌ 数据文件不存在")
        exit(1)

    print("\n开始 expanding window 参数扫描...")
    result = run(data_path)

    # 简化输出
    print(f"\n{'='*60}")
    print(result['summary'])
    print(f"\n--- 各窗口详情 ---")
    for w in result['window_details']:
        tm = w['test_metrics']
        print(f"  W{w['window']}: train={w['train_period']} test={w['test_period']} "
              f"→ MA({w['best_ma_short']},{w['best_ma_long']}) "
              f"训练夏普={w['train_sharpe']:.2f} "
              f"测试收益={tm['total_return']:.1f}%")

    # 保存报告
    report_dir = os.path.join(os.path.dirname(__file__), '..', '..', '检验程序', 'reports')
    os.makedirs(report_dir, exist_ok=True)
    from datetime import datetime
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_path = os.path.join(report_dir, f'v1.1.0_hs300_{ts}.json')

    class NpEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.integer,)): return int(obj)
            if isinstance(obj, (np.floating,)): return float(obj)
            if isinstance(obj, np.ndarray): return obj.tolist()
            return super().default(obj)

    with open(report_path, 'w') as f:
        json.dump(result, f, cls=NpEncoder, ensure_ascii=False, indent=2)
    print(f"\n✅ 报告已保存: {report_path}")
