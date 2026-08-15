"""
v8_etf_signal — v8 第 4 关信号增强层的 Python 研究侧(策划书 §3.3, 里程碑 M2)

契约:读 `data/etf_strategy/etf.db` 的 `daily_bar`,复用 v5.6 长线特征与
`_classify_market_regime`,把状态判定结果写进 `etf_ai_signal` 表;
Rust 侧 `v8/src/ai/mod.rs::regime_for` 只读这张表,缺表/缺行自动降级。

按 `模型/STRATEGY_INTERFACE.md` 暴露 `_load_and_align` /
`_build_longterm_features` / `_classify_market_regime`(后两者直接取自 v5.6,
本包不重写)。
"""
from .etf_signal_model import (  # noqa: F401
    UNIVERSES,
    _load_and_align,
    compute_regimes,
    load_v56,
    write_signals,
)

__all__ = [
    "UNIVERSES",
    "_load_and_align",
    "compute_regimes",
    "load_v56",
    "write_signals",
    "_build_longterm_features",
    "_classify_market_regime",
]


def __getattr__(name):
    """`_build_longterm_features` / `_classify_market_regime` 透传到 v5.6。

    用 module __getattr__ 惰性取:v5.6 顶层 import torch/lightgbm 很慢,
    只在真正访问这两个名字时才付加载成本。
    """
    if name in ("_build_longterm_features", "_classify_market_regime"):
        return getattr(load_v56(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
