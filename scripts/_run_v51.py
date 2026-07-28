import importlib.util, json, sys
from datetime import datetime

spec = importlib.util.spec_from_file_location('s', '模型/v5.1.0_参数调优/strategy.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

r = m.run('数据', rebalance_list=[20],
    on_progress=lambda f: print(f'P:{f*100:.0f}%', flush=True))

mt = r.get('metrics', {})
print(f"\n=== v5.1.0 ===")
print(f"Sharpe: {mt.get('夏普比率')}")
print(f"累计: {mt.get('累计收益率')}%")
print(f"DD: {mt.get('最大回撤')}%")
print(f"现金: {mt.get('平均现金权重')}")
print(f"预警: {mt.get('回撤预警次数')}")
print(f"胜率: {mt.get('胜率')}%")
print(f"调仓: {mt.get('调仓次数')}")

ts = datetime.now().strftime('%Y%m%d_%H%M%S')
json.dump(r, open(f'检验程序/reports/v5.1.0_参数调优_hs300_{ts}.json', 'w'), ensure_ascii=False, indent=2, default=str)
print('SAVED')
