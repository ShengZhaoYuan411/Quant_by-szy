"""
daily_pull.py — 数据自动拉取模块
=================================
每天 15:30 定时拉取 8 指数最新行情，追加到本地 CSV。

用法:
    python scripts/daily_pull.py              # 拉取今日数据
    python scripts/daily_pull.py --date 2026-07-28  # 指定日期回填
"""
import sys, os, argparse
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd

# 加入项目根目录
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
DATA_DIR = ROOT / '数据'

# 指数代码映射 (akshare 格式: sh/sz + 数字)
INDEX_MAP = {
    'hs300': 'sh000300',
    'sz50': 'sh000016',
    'zz500': 'sh000905',
    'zz1000': 'sh000852',
    'cybz': 'sz399006',
    'sz_cz': 'sz399001',
    'sh_cz': 'sh000001',
    'zz_qz': 'sh000985',
}


def pull_one(slug: str, code: str) -> pd.DataFrame:
    """拉取单个指数全量数据，增量合并到本地 CSV"""
    import akshare as ak

    local_file = DATA_DIR / f'{slug}.csv'
    # 读本地已有数据（所有列）
    if local_file.exists():
        local_df = pd.read_csv(local_file, parse_dates=['date'])
        last_local_date = local_df['date'].max()
    else:
        local_df = pd.DataFrame()
        last_local_date = pd.Timestamp.min

    try:
        new_df = ak.stock_zh_index_daily(symbol=code)
        if new_df.empty:
            print(f'  [无数据] {slug}')
            return local_df
        new_df['date'] = pd.to_datetime(new_df['date'])
        new_df = new_df.sort_values('date').reset_index(drop=True)
    except Exception as e:
        print(f'  [错误] {slug}: {e}')
        return local_df

    # 只保留本地没有的新数据
    new_records = new_df[new_df['date'] > last_local_date].copy()
    if new_records.empty:
        print(f'  [最新] {slug}  无需更新 (已有到 {last_local_date.date()})')
        return local_df

    # 合并
    if not local_df.empty:
        # 统一列顺序
        cols = ['date', 'open', 'high', 'low', 'close', 'volume']
        combined = pd.concat([
            local_df[cols] if all(c in local_df.columns for c in cols) else local_df,
            new_records[cols]
        ]).drop_duplicates(subset='date').sort_values('date').reset_index(drop=True)
    else:
        combined = new_records

    combined.to_csv(local_file, index=False)
    print(f'  [更新] {slug}: +{len(new_records)} 天 → 共 {len(combined)} 天  (最新 {combined["date"].max().date()})')
    return combined


def pull_all():
    """拉取所有指数"""
    print(f'=== 数据拉取: {datetime.now().strftime("%Y-%m-%d %H:%M")} ===')
    for slug, code in INDEX_MAP.items():
        pull_one(slug, code)

    # v6.1.0: 完整性校验
    print(f'=== 校验 ===')
    dates_info = {}
    for slug in INDEX_MAP:
        fpath = DATA_DIR / f'{slug}.csv'
        try:
            df = pd.read_csv(fpath, index_col='date')
            dates_info[slug] = str(df.index[-1])[:10]
        except:
            dates_info[slug] = 'ERROR'
    latest = max(dates_info.values()) if dates_info else '?'
    lagging = [k for k, v in dates_info.items() if v != latest]
    if lagging:
        print(f'  ⚠️  {len(lagging)} 个指数滞后的数据: {lagging}')
        for slug in lagging:
            print(f'     {slug}: 最新 {dates_info[slug]} (全局最新 {latest})')
    else:
        print(f'  ✅ 所有指数对齐到 {latest}')
    print(f'=== 完成 ===')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='每日数据拉取')
    parser.add_argument('--date', type=str, default=None, help='回填日期 YYYY-MM-DD')
    args = parser.parse_args()
    pull_all()
