#!/usr/bin/env python3
"""
P1/M3 外生因子导入脚本
======================
将 CSV 导入 v8 的 exogenous_factor 表。
CSV 格式:
    factor_name,trade_date,value,source
    10y_cn,2026-08-14,1.65,wind
    10y_cn,2026-08-15,1.66,wind

用法:
    env -u PYTHONPATH -u VIRTUAL_ENV python3.14 data/etf_strategy/import_exogenous.py <csv_path>
"""
import csv
import os
import sqlite3
import sys

from init_db import connect, DB_PATH


def upsert(conn: sqlite3.Connection, rows: list[tuple[str, str, float, str]]) -> int:
    with conn:
        conn.executemany(
            """
            INSERT INTO exogenous_factor(factor_name, trade_date, value, source)
            VALUES(?,?,?,?)
            ON CONFLICT(factor_name, trade_date) DO UPDATE SET
                value = excluded.value,
                source = excluded.source
            """,
            rows,
        )
    return len(rows)


def main() -> None:
    if len(sys.argv) < 2:
        print("用法: import_exogenous.py <csv_path>")
        sys.exit(1)
    csv_path = sys.argv[1]
    rows = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for line in reader:
            name = (line.get("factor_name") or "").strip()
            date = (line.get("trade_date") or "").strip()
            raw = (line.get("value") or "").strip()
            source = (line.get("source") or "").strip()
            if not name or not date or not raw:
                continue
            try:
                value = float(raw)
            except ValueError:
                print(f"!! 跳过非数值: {line}")
                continue
            rows.append((name, date, value, source))

    conn = connect()
    n = upsert(conn, rows)
    print(f"[import_exogenous] {csv_path} -> {DB_PATH}, 导入/更新 {n} 行")
    for row in conn.execute(
        "SELECT factor_name, COUNT(*), MAX(trade_date) FROM exogenous_factor GROUP BY factor_name"
    ):
        print("  ", row)


if __name__ == "__main__":
    main()
