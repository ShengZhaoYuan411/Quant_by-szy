"""
v2.2.0 — LightGBM + 正则化 + 早停
=====================================
相比 v2.1.0：
- L1/L2 正则化 (reg_alpha=0.1, reg_lambda=2.0)
- Early stopping（内部验证集，patience=30）
- min_child_samples=30（防小样本过拟合）
- class_weight='balanced'
- 最小训练样本提升至 200
- 输出每窗口 top-5 特征重要性
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ---------- 数据加载 ----------

def _load_and_align(data_dir):
    """加载数据目录下所有 CSV，对齐日期，返回 (price_df, volume_df, indices)"""
    data_path = Path(data_dir)
    if not data_path.is_dir():
        data_path = Path(data_dir).parent
    
    dfs = {}
    for f in sorted(data_path.glob('*.csv')):
        name = f.stem
        try:
            df = pd.read_csv(f, index_col=0, parse_dates=True)
            df = df.sort_index()
            if 'close' in df.columns:
                dfs[name] = df['close']
        except Exception:
            continue
    
    if len(dfs) < 2:
        raise ValueError(f"数据目录需要至少 2 个指数 CSV，当前只有 {len(dfs)} 个")
    
    price_df = pd.DataFrame(dfs).dropna()
    indices = list(price_df.columns)
    
    vol_data = {}
    for f in sorted(data_path.glob('*.csv')):
        name = f.stem
        if name not in indices:
            continue
        try:
            df = pd.read_csv(f, index_col=0, parse_dates=True)
            df = df.sort_index()
            if 'volume' in df.columns:
                vol_data[name] = df['volume']
        except Exception:
            continue
    volume_df = pd.DataFrame(vol_data).reindex(price_df.index)
    
    return price_df, volume_df, indices


# ---------- 特征工程 ----------

def _engineer_features(price_df, volume_df, indices):
    """为每个指数每个日期构造 12 个特征。"""
    all_rows = []
    
    for idx in indices:
        close = price_df[idx]
        vol = volume_df[idx] if idx in volume_df.columns else pd.Series(1.0, index=close.index)
        
        mom_5   = close.pct_change(5)
        mom_10  = close.pct_change(10)
        mom_20  = close.pct_change(20)
        mom_60  = close.pct_change(60)
        mom_120 = close.pct_change(120)
        
        ret_daily = close.pct_change()
        vol_20 = ret_daily.rolling(20).std() * np.sqrt(250)
        
        vol_ratio = vol.rolling(5).mean() / vol.rolling(20).mean().replace(0, np.nan)
        
        ma5  = close.rolling(5).mean()
        ma10 = close.rolling(10).mean()
        ma20 = close.rolling(20).mean()
        ma60 = close.rolling(60).mean()
        ma_cross_5_20 = (ma5 / ma20) - 1
        ma_cross_10_60 = (ma10 / ma60) - 1
        
        rolling_max = close.rolling(20).max()
        drawdown_20 = (close / rolling_max) - 1
        
        df_idx = pd.DataFrame({
            'date': close.index,
            'index_name': idx,
            'mom_5': mom_5,
            'mom_10': mom_10,
            'mom_20': mom_20,
            'mom_60': mom_60,
            'mom_120': mom_120,
            'vol_20': vol_20,
            'vol_ratio': vol_ratio,
            'ma_cross_5_20': ma_cross_5_20,
            'ma_cross_10_60': ma_cross_10_60,
            'drawdown_20': drawdown_20,
        })
        all_rows.append(df_idx)
    
    features_df = pd.concat(all_rows, ignore_index=True)
    
    for col in ['mom_20', 'mom_60']:
        rank_col = f'rank_{col}'
        features_df[rank_col] = features_df.groupby('date')[col].rank(pct=True)
    
    features_df = features_df.dropna()
    return features_df


# ---------- 标签构造 ----------

def _create_labels(price_df, indices, forward_days=20):
    """构造二分类标签：未来 N 日收益率 > 截面中位数 → 1"""
    all_rows = []
    for idx in indices:
        close = price_df[idx]
        fwd_ret = close.pct_change(forward_days).shift(-forward_days)
        df_idx = pd.DataFrame({
            'date': close.index,
            'index_name': idx,
            'fwd_ret': fwd_ret,
        })
        all_rows.append(df_idx)
    
    labels_df = pd.concat(all_rows, ignore_index=True)
    labels_df = labels_df.dropna()
    
    medians = labels_df.groupby('date')['fwd_ret'].transform('median')
    labels_df['label'] = (labels_df['fwd_ret'] > medians).astype(int)
    
    return labels_df


# ---------- LightGBM 训练与预测（v2.2.0 升级版）----------

def _lgbm_train_predict_v2(X_train, y_train, X_test, feature_names):
    """
    升级版训练：正则化 + early stopping + 类别平衡。
    返回 (预测概率, 特征重要性字典)
    """
    try:
        from lightgbm import LGBMClassifier, early_stopping, log_evaluation
    except ImportError:
        raise ImportError("请安装 LightGBM: pip install lightgbm")
    
    if len(X_train) < 200 or len(np.unique(y_train)) < 2:
        return np.full(len(X_test), 0.5), {}
    
    # 内部验证集：训练段最后 25%
    split_idx = int(len(X_train) * 0.75)
    if split_idx < 100:
        return np.full(len(X_test), 0.5), {}
    
    X_tr, X_val = X_train[:split_idx], X_train[split_idx:]
    y_tr, y_val = y_train[:split_idx], y_train[split_idx:]
    
    model = LGBMClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=30,       # ▲ 防小样本过拟合
        subsample=0.7,
        colsample_bytree=0.7,
        reg_alpha=0.1,              # ▲ L1 正则化
        reg_lambda=2.0,             # ▲ L2 正则化
        class_weight='balanced',    # ▲ 类别平衡
        random_state=42,
        verbose=-1,
    )
    
    try:
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            eval_metric='logloss',
            callbacks=[early_stopping(30, verbose=False)],
        )
        proba = model.predict_proba(X_test)[:, 1]
        
        # 特征重要性
        importances = model.feature_importances_
        importance_dict = {
            feature_names[i]: round(float(importances[i]), 4)
            for i in np.argsort(importances)[-5:][::-1]
        }
    except Exception:
        proba = np.full(len(X_test), 0.5)
        importance_dict = {}
    
    return proba, importance_dict


# ---------- Walk-Forward 回测 ----------

def _walkforward_backtest(features_df, labels_df, price_df, indices, 
                          rebalance=20, top_k=1, on_progress=None):
    """Walk-forward: 每个调仓日训练→预测→持有。"""
    feature_cols = [c for c in features_df.columns 
                    if c not in ('date', 'index_name')]
    
    merged = features_df.merge(
        labels_df[['date', 'index_name', 'label', 'fwd_ret']],
        on=['date', 'index_name'], how='inner'
    )
    merged = merged.dropna()
    
    all_dates = sorted(d for d in merged['date'].unique() if d in price_df.index)
    if len(all_dates) < rebalance * 4:
        return None, {'累计收益率': 0}, [], {}
    
    rebalance_dates = []
    for i in range(rebalance, len(all_dates) - rebalance, rebalance):
        rebalance_dates.append(all_dates[i])
    
    if len(rebalance_dates) < 2:
        return None, {'累计收益率': 0}, [], {}
    
    capital = 100000.0
    nav = []
    trades = []
    all_importances = {}  # 累积特征重要性（取平均）
    importance_count = 0
    total_steps = len(rebalance_dates)
    
    for step_idx, rd in enumerate(rebalance_dates):
        if on_progress:
            on_progress(step_idx / total_steps)
        
        train_data = merged[merged['date'] < rd]
        test_data = merged[merged['date'] == rd]
        
        if len(train_data) < 200 or len(test_data) == 0:
            continue
        
        X_train = train_data[feature_cols].values
        y_train = train_data['label'].values
        X_test = test_data[feature_cols].values
        test_indices = test_data['index_name'].tolist()
        
        try:
            proba, importance_dict = _lgbm_train_predict_v2(
                X_train, y_train, X_test, feature_cols
            )
            # 累积重要性
            for k, v in importance_dict.items():
                all_importances[k] = all_importances.get(k, 0) + v
            importance_count += 1
        except Exception:
            continue
        
        proba_series = pd.Series(proba, index=test_indices)
        selected = proba_series.nlargest(top_k).index.tolist()
        
        next_rd_idx = rebalance_dates.index(rd) + 1
        next_rd = rebalance_dates[next_rd_idx] if next_rd_idx < len(rebalance_dates) else all_dates[-1]
        
        rd_date_idx = price_df.index.get_loc(rd)
        try:
            next_rd_date_idx = price_df.index.get_loc(next_rd)
        except KeyError:
            continue
        
        segment_ret = 0
        for idx in selected:
            p0 = price_df[idx].iloc[rd_date_idx]
            p1 = price_df[idx].iloc[next_rd_date_idx]
            segment_ret += (p1 / p0 - 1) / top_k
        
        capital *= (1 + segment_ret)
        nav.append({'date': rd, 'total_value': capital})
        trades.append({
            'date': rd, 'selected': ','.join(selected), 
            'return': round(segment_ret * 100, 2)
        })
    
    if not nav:
        return None, {'累计收益率': 0}, [], {}
    
    result_df = pd.DataFrame(nav)
    returns = result_df['total_value'].pct_change().dropna()
    
    total_ret = (result_df['total_value'].iloc[-1] / 100000 - 1) * 100
    sharpe = (returns.mean() / returns.std() * np.sqrt(250 / rebalance)) if returns.std() > 0 else 0
    max_dd = ((result_df['total_value'].cummax() - result_df['total_value']) / result_df['total_value'].cummax()).max() * 100
    
    trade_returns = [t['return'] for t in trades]
    win_rate = sum(1 for r in trade_returns if r > 0) / max(len(trade_returns), 1) * 100
    
    # 平均特征重要性
    avg_importance = {}
    if importance_count > 0:
        avg_importance = {k: round(v / importance_count, 4) for k, v in sorted(
            all_importances.items(), key=lambda x: x[1], reverse=True
        )[:5]}
    
    metrics = {
        '累计收益率': round(total_ret, 2),
        '夏普比率': round(sharpe, 2),
        '最大回撤': round(max_dd, 2),
        '调仓次数': len(rebalance_dates),
        '交易胜率': round(win_rate, 1),
        'Top特征': ', '.join(avg_importance.keys()) if avg_importance else '—',
    }
    
    return result_df, metrics, trades, avg_importance


# ---------- 顶层入口 ----------

def run(data_path, lookback_list=None, rebalance_list=None, top_k=1,
        min_train_years=3, step_years=1, on_progress=None):
    """
    Expanding window + LightGBM v2.2（正则化 + 早停）
    """
    if rebalance_list is None:
        rebalance_list = [20, 60]
    
    price_df, volume_df, indices = _load_and_align(data_path)
    features_df = _engineer_features(price_df, volume_df, indices)
    labels_df = _create_labels(price_df, indices, forward_days=20)
    
    all_dates = sorted(price_df.index)
    if len(all_dates) < 750:
        raise ValueError(f"数据不足（{len(all_dates)} 天），至少需要 3 年")
    
    min_train_days = min_train_years * 250
    step_days = step_years * 250
    total_years = len(all_dates) / 250
    
    n_windows = max(1, int((total_years - min_train_years) / step_years))
    total_combos = len(rebalance_list) * n_windows
    combo_idx = 0
    
    window_results = []
    all_nav_parts = []
    all_feature_importances = {}
    best_window_metrics = []
    
    for rb in rebalance_list:
        for w in range(n_windows):
            train_end_idx = min_train_days + w * step_days
            test_start_idx = train_end_idx
            test_end_idx = min(test_start_idx + step_days, len(all_dates))
            
            if test_end_idx - test_start_idx < rb * 2:
                continue
            
            train_dates = all_dates[:train_end_idx]
            test_dates_raw = all_dates[test_start_idx:test_end_idx]
            
            lookback_needed = rb * 2
            extended_test_dates = pd.DatetimeIndex(
                list(train_dates[-lookback_needed:]) + list(test_dates_raw)
            )
            extended_price = price_df.reindex(extended_test_dates).ffill().dropna()
            
            if len(extended_price) < lookback_needed:
                continue
            
            result_df, wf_metrics, trades, importance = _walkforward_backtest(
                features_df, labels_df, extended_price, indices,
                rebalance=rb, top_k=top_k,
            )
            
            if result_df is None:
                continue
            
            result_df = result_df.set_index('date')
            result_df = result_df.reindex(test_dates_raw).dropna()
            
            if len(result_df) < 2:
                continue
            
            window_ret = (result_df['total_value'].iloc[-1] / 100000 - 1) * 100
            
            window_results.append({
                'window': w + 1,
                '训练段': f'{train_dates[0].strftime("%Y")}-{train_dates[-1].strftime("%Y")}',
                '测试段': f'{test_dates_raw[0].strftime("%Y")}-{test_dates_raw[-1].strftime("%Y")}',
                '调仓频率': f'{rb}天',
                '测试收益': f'{window_ret:.1f}%',
                '夏普': round(wf_metrics.get('夏普比率', 0), 2),
                '最大回撤': f'{wf_metrics.get("最大回撤", 0):.1f}%',
                '胜率': f'{wf_metrics.get("交易胜率", 0):.1f}%',
                '重要特征': wf_metrics.get('Top特征', '—'),
            })
            best_window_metrics.append(window_ret)
            
            # 累积特征重要性
            for feat, imp in importance.items():
                all_feature_importances[feat] = all_feature_importances.get(feat, 0) + imp
            
            base_val = 100000.0
            scaled_nav = result_df['total_value'] / result_df['total_value'].iloc[0] * base_val
            for d, v in scaled_nav.items():
                all_nav_parts.append({'date': str(d), 'total_value': v})
            
            combo_idx += 1
            if on_progress:
                on_progress(combo_idx / max(total_combos, 1))
    
    # 聚合净值
    if all_nav_parts:
        nav_df = pd.DataFrame(all_nav_parts).sort_values('date')
        nav_df = nav_df.groupby('date')['total_value'].mean().reset_index()
        nav_df = nav_df.sort_values('date')
        base = nav_df['total_value'].iloc[0]
        nav_df['total_value'] = nav_df['total_value'] / base * 100000
    else:
        nav_df = pd.DataFrame(columns=['date', 'total_value'])
    
    avg_ret = np.mean(best_window_metrics) if best_window_metrics else 0
    
    nav_returns = nav_df['total_value'].pct_change().dropna() if len(nav_df) > 1 else pd.Series()
    sharpe = (nav_returns.mean() / nav_returns.std() * np.sqrt(250 / 20)) if len(nav_returns) > 1 and nav_returns.std() > 0 else 0
    max_dd = ((nav_df['total_value'].cummax() - nav_df['total_value']) / nav_df['total_value'].cummax()).max() * 100 if len(nav_df) > 1 else 0
    
    # 全局 Top-5 特征
    sorted_features = sorted(all_feature_importances.items(), key=lambda x: x[1], reverse=True)
    global_top5 = ', '.join([f'{k}({v/len(window_results):.3f})' for k, v in sorted_features[:5]]) if sorted_features else '—'
    
    metrics = {
        '累计收益率': round(float(avg_ret), 2),
        '夏普比率': round(float(sharpe), 2),
        '最大回撤': round(float(max_dd), 2),
        '验证窗口数': len(window_results),
        '覆盖指数': ', '.join(indices),
        '特征因子数': 12,
        '模型类型': 'LightGBM + 正则化',
        '全局Top5特征': global_top5,
    }
    
    summary = (
        f"LightGBM + L1/L2 正则化 + 早停，{len(window_results)} 个 expanding window。"
    )
    
    return {
        'model': 'v2.2.0_LGBM正则化',
        'params': {
            'top_k': top_k,
            'rebalance_list': rebalance_list,
            'min_train_years': min_train_years,
            'reg_alpha': 0.1,
            'reg_lambda': 2.0,
            'early_stopping': 30,
        },
        'metrics': metrics,
        'summary': summary,
        'nav_data': nav_df.to_dict(orient='records'),
        'window_details': window_results,
    }


if __name__ == '__main__':
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else '../../数据'
    r = run(data_dir)
    print(f"\n{'='*50}")
    print(f"v2.2.0 LightGBM + 正则化 + 早停")
    print(f"{'='*50}")
    for k, v in r['metrics'].items():
        print(f"  {k}: {v}")
    print(f"\n窗口详情 ({len(r['window_details'])} 个):")
    for w in r['window_details'][:5]:
        print(f"  W{w['window']}: {w['训练段']}→{w['测试段']} 收益={w['测试收益']} 夏普={w['夏普']} 特征={w.get('重要特征','?')}")
    if len(r['window_details']) > 5:
        print(f"  ... 共 {len(r['window_details'])} 窗口")
