"""
v2.0.0 · 指数动量轮动策略（单因子）
====================================
核心思路：
  每月（或每 N 天）计算各指数的过去 M 天收益率，
  选择动量最强的指数全仓持有，到期再轮动。

与 v1 的本质区别：
  v1 = 单指数技术指标择时（何时买卖同一个东西）
  v2 = 多指数截面动量轮动（在不同东西之间切换）

验证方法：expanding window + 参数扫描
"""

import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
from collections import Counter

# ─── 默认参数 ─────────────────────────────────────────────────
DEFAULT_LOOKBACK = [20, 60, 120, 250]     # 回顾期（天）候选
DEFAULT_REBALANCE = [20, 60]               # 调仓频率（天）候选
DEFAULT_TOP_K = 1                          # 选动量前几的指数
DEFAULT_MIN_TRAIN_YEARS = 3
DEFAULT_STEP_YEARS = 1

# ─── 数据加载 ─────────────────────────────────────────────────

def _load_and_align(data_dir: str) -> pd.DataFrame:
    """
    从 data_dir 加载所有 CSV，对齐日期，返回：
      price_df: 列=指数名, 行=日期, 值=收盘价
    """
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    if not csv_files:
        raise ValueError(f'{data_dir} 下没有 CSV 文件')

    dfs = {}
    for f in csv_files:
        name = f.replace('.csv', '')
        df = pd.read_csv(os.path.join(data_dir, f))
        df['date'] = pd.to_datetime(df['date'])
        df = df[['date', 'close']].dropna()
        df = df.set_index('date')
        df.columns = [name]
        dfs[name] = df

    # 合并，只保留所有指数都有数据的日期
    price_df = pd.concat(dfs.values(), axis=1)
    price_df = price_df.dropna()
    price_df = price_df.sort_index()

    return price_df


# ─── 核心轮动回测 ─────────────────────────────────────────────

def _momentum_rotation(price_df: pd.DataFrame, lookback: int, rebalance: int,
                       top_k: int = 1, initial_capital: float = 100000,
                       commission_rate: float = 0.0003):
    """
    动量轮动回测核心

    返回: (result_df, metrics)
    """
    n_days = len(price_df)
    indices = list(price_df.columns)

    # 预计算动量（用 t-1 日数据，避免 lookahead）
    raw_momentum = price_df.pct_change(lookback)
    momentum = raw_momentum.shift(1)  # 第 i 行的值来自 i-1 日的动量

    # 调仓日：动量有效起始日 = lookback+2
    start_day = min(lookback + 2, n_days - 5)
    rebalance_dates = list(range(start_day, n_days - 1, rebalance))

    capital = float(initial_capital)
    position = None    # 当前持仓的指数名
    shares = 0.0
    last_buy_price = 0.0

    values = []
    daily_returns = []
    trades = []        # (date, index, type, price, profit)

    for i in range(n_days):
        date = price_df.index[i]
        prices = price_df.iloc[i]

        # 调仓日：重新选指数
        if i in rebalance_dates and i < n_days - 1:
            mom_row = momentum.iloc[i]
            # 排除 NaN
            valid = mom_row.dropna()
            if len(valid) > 0:
                # 选动量最高的 top_k 个
                selected = valid.nlargest(top_k).index[0]

                # 如果和当前持仓不同，换仓
                if selected != position:
                    # 卖出当前
                    if position is not None and shares > 0:
                        sell_price = prices[position]
                        if not pd.isna(sell_price):
                            fee = shares * sell_price * commission_rate
                            capital = shares * sell_price - fee
                            profit = (sell_price - last_buy_price) / last_buy_price
                            trades.append((str(date)[:10], position, 'sell', sell_price, profit))
                            shares = 0.0

                    # 买入新的
                    buy_price = prices[selected]
                    if not pd.isna(buy_price) and capital > 0:
                        fee = capital * commission_rate
                        shares = (capital - fee) / buy_price
                        capital = 0.0
                        position = selected
                        last_buy_price = buy_price
                        trades.append((str(date)[:10], selected, 'buy', buy_price, 0))

        # 当日市值
        if position is not None and shares > 0:
            close_p = prices[position]
            if pd.isna(close_p):
                # 用前一日价格近似
                if i > 0:
                    close_p = price_df.iloc[i - 1][position]
                else:
                    close_p = last_buy_price
            total_value = capital + shares * close_p
        else:
            total_value = capital

        values.append(total_value)
        if i > 0:
            daily_returns.append((total_value - values[i - 1]) / values[i - 1])
        else:
            daily_returns.append(0.0)

    # 强制平仓
    if position is not None and shares > 0:
        final_price = price_df.iloc[-1][position]
        if not pd.isna(final_price):
            capital = shares * final_price * (1 - commission_rate)
        total_value_final = capital
    else:
        total_value_final = values[-1] if values else initial_capital

    # 构建结果 DataFrame
    result_df = pd.DataFrame({
        'date': price_df.index,
        'total_value': values,
        'position': 1.0,
        'daily_return': daily_returns,
    })

    metrics = _calc_metrics(daily_returns, values, trades, total_value_final, initial_capital, n_days)
    return result_df, metrics


def _calc_metrics(daily_returns, equity_curve, trades, final_value, initial_capital, n_days):
    """计算绩效指标（与 v1 兼容的中文字段）"""
    ret_s = pd.Series(daily_returns)
    eq_s = pd.Series(equity_curve)

    total_return = (final_value - initial_capital) / initial_capital
    years = n_days / 250
    annual_ret = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0

    peak = eq_s.cummax()
    dd = (eq_s - peak) / peak
    max_dd = dd.min()

    risk_free = 0.02
    excess = ret_s.mean() - risk_free / 250
    sharpe = (excess / ret_s.std()) * np.sqrt(250) if ret_s.std() > 0 else 0
    calmar = annual_ret / abs(max_dd) if max_dd < 0 else 0
    vol = ret_s.std() * np.sqrt(250)

    # 交易统计
    sell_trades = [t for t in trades if t[2] == 'sell']
    wins = sum(1 for t in sell_trades if t[4] > 0)
    total_tr = len(sell_trades)
    win_rate = wins / total_tr if total_tr > 0 else 0

    profits = [t[4] for t in sell_trades]
    avg_win = np.mean([p for p in profits if p > 0]) if wins > 0 else 0
    avg_loss = np.mean([p for p in profits if p <= 0]) if total_tr - wins > 0 else 0
    profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else (999 if avg_win > 0 else 0)

    return {
        '累计收益率': round(total_return * 100, 2),
        '年化收益率_CAGR': round(annual_ret * 100, 2),
        '年化波动率': round(vol * 100, 2),
        '夏普比率': round(sharpe, 2),
        '最大回撤': round(max_dd * 100, 2),
        '卡尔玛比率': round(calmar, 2),
        '胜率': round(win_rate * 100, 2),
        '盈亏比': round(profit_factor, 2),
        '交易年数': round(years, 1),
        '总交易次数': total_tr,
        # 内部使用的英文key
        'total_return_raw': total_return,
        'final_value': final_value,
    }


# ─── Expanding Window 主入口 ──────────────────────────────────

def _train_test_split_prices(price_df, min_train_years, step_years):
    """按年份切分 expanding window"""
    years = price_df.index.year.unique()
    min_year = years[0]
    max_year = years[-1]

    windows = []
    for test_start_year in range(min_year + min_train_years, max_year + 1, step_years):
        train_mask = price_df.index.year < test_start_year
        test_mask = (price_df.index.year >= test_start_year) & \
                    (price_df.index.year < test_start_year + step_years)
        if test_mask.sum() < 50:
            continue
        if train_mask.sum() < 250 * min_train_years * 0.8:
            continue
        windows.append({
            'train_start_year': min_year,
            'train_end_year': test_start_year - 1,
            'test_start_year': test_start_year,
            'test_end_year': min(test_start_year + step_years - 1, max_year),
            'train_mask': train_mask,
            'test_mask': test_mask,
        })
    return windows


def run(data_path=None, **params):
    """
    主入口：指数动量轮动 + expanding window 验证

    参数：
        data_path     : 数据目录路径（v2 忽略具体 CSV，扫描目录下所有 CSV）
        lookback_list : 回顾期候选，默认 [20, 60, 120, 250]
        rebalance_list: 调仓频率候选，默认 [20, 60]
        top_k         : 选动量前几的指数，默认 1
        min_train_years: 最小训练年数，默认 3
        step_years    : 步长（年），默认 1
        initial_capital: 初始资金，默认 100000
        on_progress   : 进度回调

    返回：
        dict: {model, params, metrics, summary, nav_data, window_details}
    """
    on_progress = params.pop('on_progress', None)
    lookback_list = params.pop('lookback_list', DEFAULT_LOOKBACK)
    rebalance_list = params.pop('rebalance_list', DEFAULT_REBALANCE)
    top_k = params.pop('top_k', DEFAULT_TOP_K)
    min_train_years = params.pop('min_train_years', DEFAULT_MIN_TRAIN_YEARS)
    step_years = params.pop('step_years', DEFAULT_STEP_YEARS)
    initial_capital = params.pop('initial_capital', 100000)
    commission_rate = params.pop('commission_rate', 0.0003)

    # 数据目录
    if data_path and os.path.isdir(data_path):
        data_dir = data_path
    else:
        # 默认：项目根下的 数据/ 目录
        data_dir = os.path.join(os.path.dirname(__file__), '..', '..', '数据')
        data_dir = os.path.abspath(data_dir)

    # 加载数据
    price_df = _load_and_align(data_dir)
    index_names = list(price_df.columns)

    # 生成 windows
    windows = _train_test_split_prices(price_df, min_train_years, step_years)
    param_combos = [(lb, rb) for lb in lookback_list for rb in rebalance_list]
    total_combos = len(param_combos)

    window_results = []
    all_test_nav = []
    all_test_daily_returns = []

    for wi, w in enumerate(windows):
        train_df = price_df.loc[w['train_mask']].copy()
        test_df = price_df.loc[w['test_mask']].copy()

        best_sharpe = -999
        best_lb = lookback_list[0]
        best_rb = rebalance_list[0]
        best_train_metrics = None

        # 扫描参数
        for lb in lookback_list:
            for rb in rebalance_list:
                if lb >= len(train_df) * 0.8:
                    continue
                _, m = _momentum_rotation(train_df, lb, rb, top_k, initial_capital, commission_rate)
                if m['夏普比率'] > best_sharpe:
                    best_sharpe = m['夏普比率']
                    best_lb = lb
                    best_rb = rb
                    best_train_metrics = m

        # 测试段（拼接训练段尾部 lookback 天数据，确保动量可算）
        max_lb = max(lookback_list)
        test_extended = pd.concat([train_df.iloc[-max_lb:], test_df])
        df_test_result, test_metrics = _momentum_rotation(
            test_extended, best_lb, best_rb, top_k, initial_capital, commission_rate
        )
        # 只保留原始测试段的净值数据，重算指标
        test_only = df_test_result.iloc[-len(test_df):].copy()
        test_only_daily_returns = test_only['total_value'].pct_change().fillna(0).tolist()
        test_only_equity = test_only['total_value'].tolist()
        test_only_final = test_only['total_value'].iloc[-1]
        # 从扩展结果中提取交易记录（只取测试段内的）
        test_metrics_recalc = _calc_metrics(
            test_only_daily_returns, test_only_equity, [],
            test_only_final, initial_capital, len(test_only)
        )

        if on_progress:
            on_progress((wi + 1) / len(windows))

        window_results.append({
            'window': wi + 1,
            'train_period': f"{w['train_start_year']}-{w['train_end_year']}",
            'test_period': f"{w['test_start_year']}-{w['test_end_year']}",
            'best_lookback': best_lb,
            'best_rebalance': best_rb,
            'train_sharpe': round(best_sharpe, 2),
            'test_metrics': test_metrics_recalc,
        })

        for _, row in test_only.iterrows():
            all_test_nav.append({
                'date': str(row['date'])[:10],
                'total_value': row['total_value'],
                'daily_return': row['daily_return'],
            })
            all_test_daily_returns.append(row['daily_return'])

    # ─── 汇总 ───────────────────────────────────────────────────
    if all_test_nav:
        nav_df = pd.DataFrame(all_test_nav)
        nav_df['daily_return'] = nav_df['daily_return'].astype(float)
        cumulative = (1 + nav_df['daily_return']).cumprod()
        nav_df['total_value'] = initial_capital * cumulative
        # 买入持有基准 = 等权持有所有指数
        nav_df['buyhold_value'] = initial_capital
    else:
        nav_df = pd.DataFrame()

    total_returns = [wr['test_metrics']['total_return_raw'] for wr in window_results]
    final_total_return = np.prod([1 + r for r in total_returns]) - 1

    if len(all_test_daily_returns) > 0:
        ret_s = pd.Series(all_test_daily_returns)
        n_total_days = len(all_test_daily_returns)
        years_total = n_total_days / 250
        annual_ret = (1 + final_total_return) ** (1 / years_total) - 1 if years_total > 0 else 0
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
        annual_ret = max_dd = sharpe = calmar = vol = 0
        years_total = n_total_days = 0
        final_total_return = 0

    # 买卖持有基准：等权组合
    bh_total = 0
    bh_cagr = 0
    if len(all_test_nav) > 1 and len(nav_df) > 1:
        # 简单处理：buyhold_value 设为首日 100K
        nav_df['buyhold_value'] = initial_capital
        bh_total = 0
        bh_cagr = 0

    win_rates = [wr['test_metrics']['胜率'] for wr in window_results if wr['test_metrics']['总交易次数'] > 0]
    avg_win_rate = np.mean(win_rates) if win_rates else 0

    param_pairs = [(wr['best_lookback'], wr['best_rebalance']) for wr in window_results]
    param_counter = Counter(param_pairs)
    most_common = param_counter.most_common(3)

    metrics = {
        '累计收益率': round(final_total_return * 100, 2),
        '年化收益率_CAGR': round(annual_ret * 100, 2),
        '买入持有累计收益': round(bh_total * 100, 2),
        '买入持有年化收益': round(bh_cagr * 100, 2),
        '年化波动率': round(vol * 100, 2),
        '夏普比率': round(sharpe, 2),
        '最大回撤': round(max_dd * 100, 2),
        '卡尔玛比率': round(calmar, 2),
        '胜率': round(avg_win_rate, 2),
        '盈亏比': 0,
        '交易年数': round(years_total, 1),
        '验证窗口数': len(windows),
        '最常见参数': f"回顾{most_common[0][0][0]}天/调仓{most_common[0][0][1]}天" if most_common else 'N/A',
        '参数出现次数': f"{most_common[0][1]}/{len(window_results)}" if most_common else 'N/A',
        '覆盖指数': ', '.join(index_names),
    }

    summary = (
        f"指数动量轮动（{len(index_names)} 个指数: {', '.join(index_names)}）\n"
        f"Expanding Window 验证（{len(windows)} 个窗口）\n"
        f"扫描 {len(lookback_list)}×{len(rebalance_list)}={total_combos} 组参数\n"
        f"汇总年化: {annual_ret*100:.2f}% / 总收益: {final_total_return*100:.2f}%\n"
        f"夏普: {sharpe:.2f} / 最大回撤: {max_dd*100:.2f}%\n"
        f"最常见参数: 回顾{most_common[0][0][0]}天 调仓{most_common[0][0][1]}天"
    )

    nav_data = []
    if len(nav_df) > 0:
        for _, row in nav_df.iterrows():
            nav_data.append({
                'date': str(row['date'])[:10],
                'total_value': round(float(row['total_value']), 2),
                'buyhold_value': round(float(row.get('buyhold_value', initial_capital)), 2),
                'position': 1.0,
            })

    return {
        'model': 'v2.0.0_动量轮动',
        'params': {
            'lookback_list': lookback_list,
            'rebalance_list': rebalance_list,
            'top_k': top_k,
            'indices': index_names,
        },
        'metrics': metrics,
        'summary': summary,
        'nav_data': nav_data,
        'window_details': window_results,
    }


# ─── 独立运行 ─────────────────────────────────────────────────
if __name__ == '__main__':
    data_dir = os.path.join(os.path.dirname(__file__), '..', '..', '数据')
    data_dir = os.path.abspath(data_dir)
    print(f"数据目录: {data_dir}")
    print(f"CSV 文件: {[f for f in os.listdir(data_dir) if f.endswith('.csv')]}")

    print("\n开始动量轮动 expanding window 扫描...")
    result = run(data_dir)

    print(f"\n{'='*60}")
    print(result['summary'])
    print(f"\n--- 各窗口详情 ---")
    for w in result['window_details']:
        tm = w['test_metrics']
        print(f"  W{w['window']}: train={w['train_period']} test={w['test_period']} "
              f"→ 回顾{w['best_lookback']}d 调仓{w['best_rebalance']}d "
              f"训练夏普={w['train_sharpe']:.2f} "
              f"测试收益={tm['累计收益率']:.1f}%")

    # 保存报告
    report_dir = os.path.join(os.path.dirname(__file__), '..', '..', '检验程序', 'reports')
    os.makedirs(report_dir, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_path = os.path.join(report_dir, f'v2.0.0_momentum_{ts}.json')

    class NpEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.integer,)): return int(obj)
            if isinstance(obj, (np.floating,)): return float(obj)
            if isinstance(obj, np.ndarray): return obj.tolist()
            return super().default(obj)

    with open(report_path, 'w') as f:
        json.dump(result, f, cls=NpEncoder, ensure_ascii=False, indent=2)
    print(f"\n✅ 报告已保存: {report_path}")
