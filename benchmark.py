#!/usr/bin/env python3
"""从已有报告 + 快速运行 提取全部模型基准数据"""
import json, os, sys, time, importlib.util

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, '数据')
MODELS_DIR = os.path.join(BASE, '模型')
REPORTS_DIR = os.path.join(BASE, '检验程序', 'reports')

def get_latest_report(version):
    """返回最新报告中的 metrics"""
    best = None
    for f in sorted(os.listdir(REPORTS_DIR), reverse=True):
        if f.startswith(version) and f.endswith('.json'):
            path = os.path.join(REPORTS_DIR, f)
            try:
                with open(path) as fh:
                    data = json.load(fh)
                m = data.get('metrics', {})
                if m.get('夏普比率') is not None:
                    return m, path
            except:
                pass
    return None, None

def run_model(version, **kwargs):
    model_dir = os.path.join(MODELS_DIR, version)
    spec = importlib.util.spec_from_file_location(
        version.replace('.', '_') + '_tmp', os.path.join(model_dir, 'strategy.py')
    )
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, model_dir)
    spec.loader.exec_module(mod)
    sys.path.pop(0)
    t0 = time.time()
    result = mod.run(**kwargs)
    elapsed = time.time() - t0
    m = result.get('metrics', {})
    if result.get('error'):
        print(f"  ❌ {version}: {result['error']}")
        return None, elapsed
    return m, elapsed

print("=" * 80)
print("模型基准测试")
print("=" * 80)

results = {}

# v1.x — 从报告取（秒级完成）
for v in ['v1.0.0_双均线回测', 'v1.1.0_参数扫描']:
    m, p = get_latest_report(v)
    if m:
        results[v] = {'m': m, 'elapsed': '报告', 'source': os.path.basename(p) if p else '?'}
        print(f"  📋 {v:<30s}  来自 {os.path.basename(p)}")
    else:
        print(f"  ⚠ {v}: 无报告，跳过")

# v2.x — 已跑过，直接复用
for v in ['v2.0.0_动量轮动', 'v2.1.0_LightGBM', 'v2.2.0_LGBM正则化']:
    m, p = get_latest_report(v)
    if m:
        results[v] = {'m': m, 'elapsed': '报告', 'source': os.path.basename(p) if p else '?'}
        print(f"  📋 {v:<30s}  来自 {os.path.basename(p)}")

# v3.x — 需要跑（无报告）
print("\n--- 运行 v3.0.0 LSTM (rebalance=20 快速) ---")
m, t = run_model('v3.0.0_LSTM时序', data_path=DATA_DIR, rebalance=20)
if m: results['v3.0.0_LSTM时序'] = {'m': m, 'elapsed': f'{t:.0f}s', 'source': 'live'}
print(f"  ✅ v3.0.0_LSTM时序  {t:.0f}s  Sharpe={m.get('夏普比率','N/A')}")

# v4.x — 从 v4.0.0 报告
for v in ['v4.0.0_Ensemble']:
    m, p = get_latest_report(v)
    if m:
        results[v] = {'m': m, 'elapsed': '报告', 'source': os.path.basename(p) if p else '?'}
        print(f"  📋 {v:<30s}  来自 {os.path.basename(p)}")

# v4.1.0 — 需要跑（无报告）
print("\n--- 运行 v4.1.0 横截面特征 (rebalance=20) ---")
m, t = run_model('v4.1.0_横截面特征', data_dir=DATA_DIR, rebalance_list=[20])
if m: results['v4.1.0_横截面特征'] = {'m': m, 'elapsed': f'{t:.0f}s', 'source': 'live'}
print(f"  ✅ v4.1.0_横截面特征  {t:.0f}s  Sharpe={m.get('夏普比率','N/A')}")

# --- 输出对比表 ---
print("\n" + "=" * 80)
print("对比总表")
print("=" * 80)
header = f"{'模型':<32s} {'Sharpe':>8s} {'累计%':>8s} {'年化%':>8s} {'最大回撤%':>10s} {'Calmar':>7s} {'胜率%':>7s} {'来源':>25s}"
print(header)
print("-" * len(header))

for v, data in sorted(results.items(), key=lambda x: x[1]['m'].get('夏普比率', -999), reverse=True):
    m = data['m']
    s = m.get('夏普比率', 0)
    r = m.get('累计收益率', 0)
    c = m.get('年化收益率_CAGR', 0) or 0
    d = m.get('最大回撤', 0)
    cal = m.get('卡尔玛比率', 0) or 0
    wr = m.get('胜率', 0) or m.get('交易胜率', 0) or 0
    src = data.get('source', '?')
    
    line = f"{v:<32s} {s:7.2f} {r:7.2f}% {c:7.2f}% {d:9.2f}% {cal:6.2f} {wr:6.1f}% {src:<25s}"
    print(line)

print("-" * len(header))
print(f"\n按 Sharpe 降序排列，共 {len(results)} 个模型")
print(f"可用报告 + 实时运行")
