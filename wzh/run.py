"""
================================================================
紫金矿业 (601899.SH) — 每日统一推理入口
================================================================
执行 L1 日线估值 + L2 60分钟择时 + 联动逻辑
输出到终端 + outputs/daily/signal_latest.json

用法:
  cd c:/量化交易
  source venv/Scripts/activate
  python run.py
================================================================
"""
import sys, os, warnings
warnings.filterwarnings("ignore")
os.environ["PYTHONIOENCODING"] = "utf-8"

from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from datetime import datetime
import json

import logging
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    print("=" * 60)
    print("  紫金矿业 (601899.SH) — 每日估值+择时信号")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # ================================================================
    # 1. 数据获取
    # ================================================================
    print("\n[1] 数据获取...")
    from src.data.fetcher import (
        fetch_daily_all, fetch_intraday_minute
    )

    df_daily = fetch_daily_all()
    minute_data = fetch_intraday_minute(period="60")

    # ================================================================
    # 2. 推理管道 (L1 → L2 联动)
    # ================================================================
    print("\n[2] 运行推理管道...")
    from src.inference.pipeline import InferencePipeline

    pipeline = InferencePipeline()
    output = pipeline.run(
        df_daily=df_daily,
        minute_data=minute_data,
        period="60",
    )

    # ================================================================
    # 3. 终端输出
    # ================================================================
    zc = {"overvalued": "🔴", "fair_value": "⚪", "undervalued": "🟢"}
    zone_emoji = zc.get(output["zone"], "⚪")
    sc = {"buy": "🟢 BUY", "sell": "🔴 SELL", "hold": "⚪ HOLD",
          "watch": "🟡 WATCH", "wait": "🔵 WAIT"}
    signal_str = sc.get(output.get("final_signal", "hold"), "⚪ HOLD")

    print()
    print("=" * 60)
    print(f"  📊 实时信号")
    print("=" * 60)
    print(f"  时间戳:          {output['timestamp']}")
    print(f"  紫金矿业收盘价:  {output['stock_price']:.2f} CNY")
    print()
    print(f"  --- 大宗商品 ---")
    com = output["commodity"]
    if com["copper"]: print(f"  沪铜 (CU0):      {com['copper']:.0f} 元/吨")
    if com["gold"]:   print(f"  沪金 (AU0):      {com['gold']:.2f} 元/克")
    if com["silver"]:  print(f"  沪银 (AG0):      {com['silver']:.0f} 元/千克")
    print()
    print(f"  --- L1 日线估值 ---")
    print(f"  动态公允估值:    {output['fair_value_dynamic']:.2f} CNY" if output["fair_value_dynamic"] else "  N/A")
    print(f"  偏离度:          {output['deviation_pct']:+.2f}%" if output["deviation_pct"] else "  N/A")
    print(f"  估值区间:        {zone_emoji} {output['zone']}")
    print()
    print(f"  --- L2 60分钟择时 ---")
    print(f"  预测目标:        L2预测{output.get('timing_target_horizon',8)}小时后方向")
    print(f"  买入概率:        {output['timing_buy_prob']:.2%}")
    print(f"  择时方向:        {'🟢 UP' if output['timing_direction']=='up' else '🔴 DOWN'}")
    print(f"  短线信号:        {output['timing_signal']}")
    print()
    print(f"  --- 联动结论 ---")
    print(f"  {output['signal_chain']}")
    print(f"  最终信号:        {signal_str}")
    print("=" * 60)

    # ================================================================
    # 4. 保存信号
    # ================================================================
    out_dir = PROJECT_ROOT / "outputs" / "daily"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "signal_latest.json"
    with open(str(out_path), "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n  信号已保存: {out_path}")

    # 同时保存一份人类可读的 TXT
    lines = [
        f"紫金矿业 估值+择时信号",
        f"时间: {output['timestamp']}",
        f"股价: {output['stock_price']:.2f} CNY",
        f"公允估值: {output['fair_value_dynamic']:.2f} CNY" if output["fair_value_dynamic"] else "",
        f"偏离: {output['deviation_pct']:+.2f}%" if output["deviation_pct"] else "",
        f"区间: {output['zone']}",
        f"买入概率: {output['timing_buy_prob']:.2%}",
        f"择时信号: {output['timing_signal']}",
        f"联动结论: {output['signal_chain']}",
        f"最终: {signal_str}",
    ]
    with open(str(out_dir / "signal_latest.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(line for line in lines if line))

    print()
    print("=" * 60)
    print("  完成。")
    print("=" * 60)


if __name__ == "__main__":
    main()
