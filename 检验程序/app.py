"""
检验程序 · Flask 后端
启动: python app.py  →  http://localhost:5000
"""
import sys
import os
import json
import time
import threading
import uuid
from pathlib import Path
from datetime import datetime

# 将项目根目录加入 sys.path，方便导入模型下的 strategy
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, jsonify, request, render_template
import numpy as np
import pandas as pd

app = Flask(__name__)


def _to_json_safe(obj):
    """递归把 numpy/pandas 类型转为 JSON 可序列化的 Python 原生类型"""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj) if not np.isnan(obj) and not np.isinf(obj) else None
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(x) for x in obj.tolist()]
    if isinstance(obj, pd.Timestamp):
        return str(obj)
    if isinstance(obj, (pd.Period,)):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(x) for x in obj]
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        return _to_json_safe(obj.to_dict(orient='records') if isinstance(obj, pd.DataFrame) else obj.to_dict())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if obj is pd.NaT:
        return None
    return obj

# ---- 任务存储（内存，单用户场景） ----
tasks: dict[str, dict] = {}          # task_id -> {status, progress, result, error}
_task_lock = threading.Lock()
_task_queue: list = []                # 排队任务 [(task_id, model_id, dataset_path, params), ...]
_task_running = False                 # 是否有任务正在执行

# ---- 目录常量 ----
MODELS_DIR = PROJECT_ROOT / '模型'
DATA_DIR = PROJECT_ROOT / '数据'
REPORTS_DIR = Path(__file__).resolve().parent / 'reports'


# ==================== 工具函数 ====================

def _check_package(name: str) -> dict:
    """检查单个 Python 包是否可用"""
    try:
        __import__(name)
        return {'name': name, 'ok': True, 'info': '已安装'}
    except ImportError:
        return {'name': name, 'ok': False, 'info': '未安装 — pip install ' + name}


def _scan_models() -> list[dict]:
    """扫描 模型/ 下所有包含 strategy.py 的版本目录"""
    if not MODELS_DIR.exists():
        return []
    models = []
    for d in sorted(MODELS_DIR.iterdir(), reverse=True):
        if d.is_dir() and (d / 'strategy.py').exists():
            models.append({
                'id': d.name,
                'path': str(d),
                'strategy': str(d / 'strategy.py'),
            })
    return models


def _scan_datasets() -> list[dict]:
    """扫描 数据/ 下所有 CSV 文件"""
    if not DATA_DIR.exists():
        return []
    datasets = []
    for f in sorted(DATA_DIR.glob('*.csv'), reverse=True):
        datasets.append({
            'id': f.stem,
            'filename': f.name,
            'path': str(f),
            'size_kb': round(f.stat().st_size / 1024, 1),
        })
    return datasets


def _run_backtest_task(task_id: str, model_id: str, dataset_path: str, params: dict):
    """在后台线程执行回测，更新任务状态"""
    try:
        with _task_lock:
            tasks[task_id]['status'] = 'running'
            tasks[task_id]['progress'] = 10

        # 动态导入策略模块
        model_dir = MODELS_DIR / model_id
        sys.path.insert(0, str(model_dir))
        import importlib
        spec = importlib.util.spec_from_file_location(
            f"strategy_{task_id}", str(model_dir / 'strategy.py')
        )
        strategy_mod = importlib.util.module_from_spec(spec)

        with _task_lock:
            tasks[task_id]['progress'] = 30

        spec.loader.exec_module(strategy_mod)

        with _task_lock:
            tasks[task_id]['progress'] = 50

        # 执行回测（仅 v1.1.0+ 支持进度回调）
        if 'v1.1' in model_id or any(v in model_id for v in ['v2', 'v3', 'v4', 'v5']):
            def _on_progress(frac):
                with _task_lock:
                    if task_id in tasks:
                        tasks[task_id]['progress'] = 50 + int(frac * 40)  # 50→90
            params['on_progress'] = _on_progress
        # v2.0+ 使用数据目录（多指数），v1 使用单个数据集路径
        run_path = str(DATA_DIR) if any(v in model_id for v in ['v2', 'v3', 'v4', 'v5']) else dataset_path
        
        # 快速模式: v5 模型传 fast=True
        if params.pop('quick_mode', False) and 'v5' in model_id:
            params['fast'] = True
        
        result = strategy_mod.run(run_path, **params)

        with _task_lock:
            tasks[task_id]['progress'] = 90

        # 保存报告
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_name = f"{model_id}_{Path(dataset_path).stem}_{timestamp}.json"
        report_path = REPORTS_DIR / report_name
        report = {
            'task_id': task_id,
            'timestamp': timestamp,
            'model': model_id,
            'dataset': Path(dataset_path).name,
            'params': result.get('params', {}),
            'metrics': result.get('metrics', {}),
            'summary': result.get('summary', ''),
            'nav_data': result.get('nav_data', []),
            'window_details': result.get('window_details', []),
        }
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(_to_json_safe(report), f, ensure_ascii=False, indent=2)

        # 写入 latest cache（按模型名缓存，下次直接展示不重算）
        cache_path = REPORTS_DIR / f"{model_id}_latest.json"
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(_to_json_safe(report), f, ensure_ascii=False, indent=2)

        with _task_lock:
            if task_id in tasks:
                tasks[task_id]['status'] = 'done'
                tasks[task_id]['progress'] = 100
                tasks[task_id]['result'] = _to_json_safe(result)
                tasks[task_id]['report_path'] = str(report_path)

        _start_next_queued()

    except Exception as e:
        with _task_lock:
            if task_id in tasks:
                tasks[task_id]['status'] = 'error'
                tasks[task_id]['error'] = str(e)

        _start_next_queued()


def _start_next_queued():
    """启动队列中的下一个任务"""
    global _task_running
    with _task_lock:
        if _task_queue:
            next_task = _task_queue.pop(0)
            tid, mid, dpath, p = next_task
        else:
            _task_running = False
            return
    t = threading.Thread(target=_run_backtest_task, args=(tid, mid, dpath, p), daemon=True)
    t.start()


# ==================== API ====================

@app.route('/api/history')
def api_history():
    """列出所有历史报告"""
    reports = []
    for f in sorted(Path(REPORTS_DIR).glob('*.json'), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            d = json.loads(f.read_text(encoding='utf-8'))
            reports.append({
                'file': f.name,
                'model': d.get('model', '?'),
                'sharpe': d.get('metrics', {}).get('夏普比率', '?'),
                'cumret': d.get('metrics', {}).get('累计收益率', '?'),
                'maxdd': d.get('metrics', {}).get('最大回撤', '?'),
                'calmar': d.get('metrics', {}).get('卡尔玛比率', '?'),
                'winrate': d.get('metrics', {}).get('胜率', '?'),
                'summary': d.get('summary', ''),
            })
        except:
            pass
    return jsonify({'ok': True, 'reports': reports[:50]})


@app.route('/api/report/<path:filename>')
def api_report(filename):
    """查看单份报告详情"""
    p = Path(REPORTS_DIR) / os.path.basename(filename)  # 防目录穿越
    if not p.exists():
        return jsonify({'ok': False, 'error': 'Not found'}), 404
    d = json.loads(p.read_text(encoding='utf-8'))
    return jsonify({'ok': True, 'report': d})


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/check_env')
def api_check_env():
    """检查运行环境"""
    checks = []

    # Python 版本
    py_ver = sys.version_info
    py_ok = py_ver >= (3, 9)
    checks.append({
        'name': 'Python',
        'ok': py_ok,
        'info': f'{py_ver.major}.{py_ver.minor}.{py_ver.micro} {"✓" if py_ok else "— 需要 ≥ 3.9"}'
    })

    # 必需包
    for pkg in ['pandas', 'numpy', 'matplotlib', 'baostock']:
        checks.append(_check_package(pkg))

    # CSV 数据
    csv_exists = DATA_DIR.exists() and any(DATA_DIR.glob('*.csv'))
    checks.append({
        'name': '数据文件',
        'ok': csv_exists,
        'info': f'在 数据/ 目录找到 {len(list(DATA_DIR.glob("*.csv")))} 个 CSV' if csv_exists else '数据/ 目录下无 CSV 文件'
    })

    # 模型
    models = _scan_models()
    checks.append({
        'name': '策略模型',
        'ok': len(models) > 0,
        'info': f'在 模型/ 目录找到 {len(models)} 个可用模型' if models else '模型/ 目录下无有效策略'
    })

    all_ok = all(c['ok'] for c in checks)

    return jsonify({
        'all_ok': all_ok,
        'checks': checks,
        'models': models,
        'datasets': _scan_datasets(),
    })


@app.route('/api/run', methods=['POST'])
def api_run():
    """启动回测任务"""
    global _task_running
    data = request.get_json()
    model_id = data.get('model_id', '')
    dataset_path = data.get('dataset_path', '')
    params = data.get('params', {})
    quick_mode = data.get('quick_mode', False)

    if not model_id:
        return jsonify({'ok': False, 'error': '缺少 model_id'}), 400
    # v2.0+ 使用数据目录，不依赖单个数据集路径
    if not dataset_path and not model_id.startswith('v2') and not model_id.startswith('v3') and not model_id.startswith('v4'):
        return jsonify({'ok': False, 'error': '缺少 dataset_path'}), 400

    # 快速模式：跳过扫参
    if quick_mode and model_id.startswith('v4'):
        params['rebalance_list'] = [20]

    model_dir = MODELS_DIR / model_id
    if not (model_dir / 'strategy.py').exists():
        return jsonify({'ok': False, 'error': f'模型 {model_id} 无 strategy.py'}), 400

    if not Path(dataset_path).exists():
        return jsonify({'ok': False, 'error': f'数据集 {dataset_path} 不存在'}), 400

    task_id = str(uuid.uuid4())[:8]
    with _task_lock:
        tasks[task_id] = {
            'status': 'pending',
            'progress': 0,
            'result': None,
            'error': None,
        }
        if _task_running:
            # 排队
            _task_queue.append((task_id, model_id, dataset_path, params))
            return jsonify({'ok': True, 'task_id': task_id, 'queued': True})
        _task_running = True

    t = threading.Thread(target=_run_backtest_task, args=(task_id, model_id, dataset_path, params), daemon=True)
    t.start()

    return jsonify({'ok': True, 'task_id': task_id})


@app.route('/api/progress/<task_id>')
def api_progress(task_id):
    """轮询任务进度"""
    with _task_lock:
        task = tasks.get(task_id)
    if task is None:
        return jsonify({'ok': False, 'error': '任务不存在'}), 404

    resp = {
        'ok': True,
        'status': task['status'],
        'progress': task['progress'],
    }
    if task['status'] == 'done':
        resp['result'] = task['result']
        resp['report_path'] = task.get('report_path', '')
    elif task['status'] == 'error':
        resp['error'] = task['error']

    return jsonify(resp)


@app.route('/api/cache/<model_id>')
def api_cache(model_id):
    """读取模型的最新缓存结果"""
    cache_path = REPORTS_DIR / f"{model_id}_latest.json"
    if cache_path.exists():
        with open(cache_path, 'r', encoding='utf-8') as f:
            return jsonify({'ok': True, 'result': json.load(f)})
    return jsonify({'ok': False, 'error': '无缓存'})


@app.route('/api/reset', methods=['POST'])
def api_reset():
    """重置：清空任务、重新扫描"""
    with _task_lock:
        tasks.clear()
    return jsonify({
        'ok': True,
        'models': _scan_models(),
        'datasets': _scan_datasets(),
    })


@app.route('/api/reports')
def api_reports():
    """列出历史报告"""
    if not REPORTS_DIR.exists():
        return jsonify({'reports': []})
    reports = []
    for f in sorted(REPORTS_DIR.glob('*.json'), reverse=True):
        reports.append({
            'name': f.name,
            'time': f.stem.split('_')[-2] + '_' + f.stem.split('_')[-1] if '_' in f.stem else f.stem,
            'path': str(f),
        })
    return jsonify({'reports': reports[:20]})  # 最多 20 条


if __name__ == '__main__':
    print(f'项目根目录: {PROJECT_ROOT}')
    print(f'模型目录:   {MODELS_DIR}')
    print(f'数据目录:   {DATA_DIR}')
    print(f'报告目录:   {REPORTS_DIR}')
    print()
    print('启动检验程序 → http://localhost:5000')
    debug = os.environ.get('FLASK_DEBUG', '0') == '1'
    app.run(host='0.0.0.0', port=5000, debug=debug)
