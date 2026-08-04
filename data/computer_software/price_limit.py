#!/usr/bin/env python3
"""
涨跌幅限制规则 — 唯一配置入口
==============================
所有数据质量检查/回测的涨跌停判断统一从这里读取,
规则文件: config/price_limit_rules.json (禁止硬编码)
"""
import json
import os
from functools import lru_cache

_RULES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "price_limit_rules.json")

@lru_cache(maxsize=1)
def load_rules():
    with open(_RULES_PATH, encoding="utf-8") as f:
        return json.load(f)

def get_limit_pct(code: str) -> float:
    """按股票代码返回涨跌幅限制(百分比, 如 10.0 表示 ±10%)"""
    rules = load_rules()
    for r in rules["rules"]:
        for p in r["code_prefixes"]:
            if code.startswith(p):
                return r["limit_pct"]
    return 10.0  # 未知代码默认按主板

def get_board(code: str) -> str:
    rules = load_rules()
    for r in rules["rules"]:
        for p in r["code_prefixes"]:
            if code.startswith(p):
                return r["board"]
    return "未知"

def is_anomaly(code: str, ret: float, buffer_pct: float = 1.0) -> bool:
    """判断单日收益率是否超过该股票所在板块的涨跌幅限制(含缓冲)"""
    limit = get_limit_pct(code)
    return abs(ret) * 100 > limit + buffer_pct

if __name__ == "__main__":
    # 自检
    for code in ["600570", "002230", "300033", "688111", "830001"]:
        print(f"{code}: 板块={get_board(code)}, 限制=±{get_limit_pct(code)}%")
