"""
贝叶斯调参插件 · 独立可用
用法:
    # 命令行
    python 模型/tuner.py --model v5.2.0_深度调参 --trials 20

    # Python API
    from 模型.tuner import BayesianTuner
    tuner = BayesianTuner(run_fn, data_path='数据')
    result = tuner.optimize(param_space={...}, n_trials=20)
"""
import optuna
import json
import sys
import argparse
from pathlib import Path
from datetime import datetime

REPORTS_DIR = Path(__file__).parent.parent / '检验程序' / 'reports'


class BayesianTuner:
    """TPE 贝叶斯超参搜索器。可序列化、可恢复。"""

    def __init__(self, run_fn, data_path='数据', study_name=None):
        self.run_fn = run_fn
        self.data_path = data_path
        self.study_name = study_name or f'tune_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        self.study = None
        self._trials_done = 0

    def optimize(self, param_space, n_trials=20, objective='composite',
                 timeout=None, on_trial=None, fast=True, warm_start_params=None):
        """
        param_space: {name: (low, high)} 或 {name: (low, high, 'log')} 或 {name: [val1, ...]}
        objective: 'sharpe' | 'cumret' | 'composite'
        fast: 使用 rebalance=60 减少窗口加速
        warm_start_params: dict — 从已知最优附近开始搜
        """
        self.study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=42, multivariate=True),
            pruner=optuna.pruners.HyperbandPruner(min_resource=1, max_resource='auto', reduction_factor=3),
            study_name=self.study_name,
        )
        
        if warm_start_params:
            self.study.enqueue_trial(warm_start_params)

        def obj(trial):
            params = {}
            for name, space in param_space.items():
                if isinstance(space, tuple):
                    if len(space) == 3 and space[2] == 'log':
                        params[name] = trial.suggest_float(name, space[0], space[1], log=True)
                    else:
                        params[name] = trial.suggest_float(name, space[0], space[1])
                elif isinstance(space, list):
                    params[name] = trial.suggest_categorical(name, space)

            if fast:
                params['rebalance_list'] = [60]

            self._trials_done += 1
            print(f'  [{self._trials_done}/{n_trials}] {name}={params.get(list(param_space.keys())[0]):.3f} ...', end=' ', flush=True)

            r = self.run_fn(self.data_path, **params)

            if 'error' in r:
                print('❌')
                return -999

            mt = r['metrics']
            sharpe = float(mt.get('夏普比率', 0) or 0)
            cumret = float(mt.get('累计收益率', 0) or 0)
            maxdd = float(mt.get('最大回撤', 100) or 100)
            cash = float(mt.get('平均现金权重', 1) or 1)

            if objective == 'sharpe':
                score = sharpe
            elif objective == 'cumret':
                score = cumret / 100
            else:  # composite
                dd_p = max(0, maxdd - 40) * 0.01
                cash_p = max(0, cash - 0.3) * 0.01
                score = sharpe * 0.6 + (cumret / 100) * 0.4 - dd_p - cash_p

            print(f'S={sharpe:.2f}  cum={cumret:.1f}%  DD={maxdd:.1f}%  cash={cash:.0%}')
            trial.set_user_attr('cumret', cumret)
            trial.set_user_attr('maxdd', maxdd)
            trial.set_user_attr('cash', cash)
            trial.set_user_attr('sharpe', sharpe)

            if on_trial:
                on_trial(self._trials_done, params, score, cumret, maxdd, cash)

            return score

        self.study.optimize(obj, n_trials=n_trials, timeout=timeout)

        result = {
            'best_params': self.study.best_params,
            'best_score': self.study.best_value,
            'best_trial': self.study.best_trial.number,
            'trials': [{
                'number': t.number,
                'params': t.params,
                'score': t.value,
                'cumret': t.user_attrs.get('cumret'),
                'maxdd': t.user_attrs.get('maxdd'),
                'sharpe': t.user_attrs.get('sharpe'),
            } for t in self.study.trials if t.value is not None],
        }

        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        path = REPORTS_DIR / f'tune_{ts}.json'
        json.dump(result, open(path, 'w'), ensure_ascii=False, indent=2, default=str)
        print(f'\n✅ 最优参数: {result["best_params"]}')
        print(f'   Best score: {result["best_score"]:.3f}')
        print(f'   Saved: {path}')
        return result


def optimize(run_fn, data_path, param_space, n_trials=20,
             objective='composite', timeout=None, on_trial=None):
    """便捷函数 — 兼容旧 API"""
    t = BayesianTuner(run_fn, data_path)
    return t.optimize(param_space, n_trials, objective, timeout, on_trial)


# ==================== CLI ====================

def _cli():
    p = argparse.ArgumentParser(description='贝叶斯调参插件')
    p.add_argument('--model', required=True, help='模型 ID, e.g. v5.2.0_深度调参')
    p.add_argument('--trials', type=int, default=20)
    p.add_argument('--objective', default='composite')
    p.add_argument('--data', default='数据')
    args = p.parse_args()

    # 动态加载模型
    import importlib.util
    model_path = Path(__file__).parent / args.model / 'strategy.py'
    if not model_path.exists():
        print(f'❌ 模型不存在: {model_path}')
        sys.exit(1)
    spec = importlib.util.spec_from_file_location(args.model, model_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    tuner = BayesianTuner(mod.run, data_path=args.data)
    tuner.optimize(
        param_space={
            'max_dd': (0.15, 0.50),
            'vol_target': (0.10, 0.40),
            'turnover_threshold': (0.01, 0.08),
            'max_per_idx': (0.25, 0.50),
            'cost': (0.0005, 0.003, 'log'),
        },
        n_trials=args.trials,
        objective=args.objective,
        warm_start_params={  # v5.2 最优
            'max_dd': 0.30, 'vol_target': 0.25,
            'turnover_threshold': 0.02, 'max_per_idx': 0.40, 'cost': 0.001,
        },
    )


if __name__ == '__main__':
    _cli()
