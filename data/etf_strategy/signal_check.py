#!/usr/bin/env python3
"""
MA20 信号计算 — daily_bar → etf_signal
=======================================
规则(见 指引计划/ETF回测_20260810.md):
    收盘价 > MA20 → 'BUY'(持有), 否则 → 'WAIT'(空仓)

实现: 纯 SQL 窗口函数, 不落 pandas, 全表一次算完。
    AVG(close) OVER (PARTITION BY ts_code ORDER BY trade_date
                     ROWS BETWEEN 19 PRECEDING AND CURRENT ROW)

无前视保证:
    窗口只取「当前行及之前 19 行」, 不含未来数据; MA20 是 T 日收盘后才能算出的量,
    对应操作发生在 T+1。不足 20 个交易日的早期行不出信号(COUNT=20 过滤), 不做填充。

用法:
    env -u PYTHONPATH -u VIRTUAL_ENV python3.14 data/etf_strategy/signal_check.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from init_db import init_db, DB_PATH  # noqa: E402

MA_WINDOW = 20
FOCUS = "588000"   # 主攻标的: 科创50ETF

# INSERT ... SELECT ... ON CONFLICT: WHERE 子句必须保留,
# 否则 SQLite 解析器无法区分 upsert-clause 与查询的 ON 关键字。
COMPUTE_SQL = f"""
INSERT INTO etf_signal (ts_code, trade_date, close, ma20, signal)
SELECT ts_code, trade_date, close, ma20,
       CASE WHEN close > ma20 THEN 'BUY' ELSE 'WAIT' END
FROM (
    SELECT ts_code, trade_date, close,
           AVG(close) OVER w AS ma20,
           COUNT(*)   OVER w AS n
    FROM daily_bar
    WINDOW w AS (
        PARTITION BY ts_code ORDER BY trade_date
        ROWS BETWEEN {MA_WINDOW - 1} PRECEDING AND CURRENT ROW
    )
)
WHERE n = {MA_WINDOW}
ON CONFLICT(ts_code, trade_date) DO UPDATE SET
    close  = excluded.close,
    ma20   = excluded.ma20,
    signal = excluded.signal
"""


def main() -> int:
    conn = init_db()
    print(f"[signal] 数据库: {DB_PATH}")

    bars = conn.execute("SELECT COUNT(*) FROM daily_bar").fetchone()[0]
    if bars == 0:
        print("[signal] daily_bar 为空, 请先跑 migrate_csv_to_db.py / daily_pull_etf.py",
              file=sys.stderr)
        conn.close()
        return 1

    with conn:
        conn.execute(COMPUTE_SQL)

    n_sig = conn.execute("SELECT COUNT(*) FROM etf_signal").fetchone()[0]
    print(f"[signal] daily_bar {bars:,} 行 → etf_signal {n_sig:,} 行 "
          f"(MA{MA_WINDOW}, 不足窗口的早期行不出信号)\n")

    # 各标的最新一条信号
    print(f"{'ts_code':<10} {'最新日期':<12} {'收盘':>10} {'MA20':>10} {'信号':<6}")
    print("-" * 54)
    rows = conn.execute(
        """
        SELECT s.ts_code, s.trade_date, s.close, s.ma20, s.signal
        FROM etf_signal s
        JOIN (SELECT ts_code, MAX(trade_date) AS d FROM etf_signal GROUP BY ts_code) m
          ON s.ts_code = m.ts_code AND s.trade_date = m.d
        ORDER BY s.ts_code
        """
    ).fetchall()
    for code, date, close, ma20, sig in rows:
        print(f"{code:<10} {date:<12} {close:>10.3f} {ma20:>10.3f} {sig:<6}")

    # 主攻标的详情
    focus = conn.execute(
        "SELECT ts_code, trade_date, close, ma20, signal FROM etf_signal "
        "WHERE ts_code LIKE ? ORDER BY trade_date DESC LIMIT 1",
        (f"%{FOCUS}%",),
    ).fetchone()

    print(f"\n=== 主攻标的 {FOCUS} (科创50ETF) ===")
    if focus is None:
        print(f"[signal] 库中无 {FOCUS} 数据, 请先跑 daily_pull_etf.py", file=sys.stderr)
        conn.close()
        return 1

    code, date, close, ma20, sig = focus
    dev = (close / ma20 - 1) * 100
    action = "持有 / 站上 MA20" if sig == "BUY" else "空仓 / 跌破 MA20"
    print(f"  代码    : {code}")
    print(f"  最新日期: {date}")
    print(f"  收盘    : {close:.3f}")
    print(f"  MA20    : {ma20:.3f}")
    print(f"  偏离    : {dev:+.2f}%")
    print(f"  信号    : {sig}  ({action})")

    # 最近 5 日走势, 方便肉眼确认信号翻转
    recent = conn.execute(
        "SELECT trade_date, close, ma20, signal FROM etf_signal "
        "WHERE ts_code = ? ORDER BY trade_date DESC LIMIT 5",
        (code,),
    ).fetchall()
    print(f"\n  近 5 日:")
    for d, c, m, s in recent:
        print(f"    {d}  close={c:>7.3f}  ma20={m:>7.3f}  {s}")

    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
