#!/usr/bin/env python3
"""
任务1.3-④ 财务数据可得性探查
==============================
抽 8 只代表性软件股, 探查 5 个因子字段的可得性:
  合同负债 / 经营现金流 / 销售费用 / 研发费用 / 毛利率
输出: data/computer_software/exploration_20260804/财务字段可用性.md
"""
import os, time, json
import warnings
warnings.filterwarnings("ignore")
import akshare as ak
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "exploration_20260804")
os.makedirs(OUT, exist_ok=True)

# 8 只代表股(覆盖大/中/小市值, 主板/创业板/科创板)
SAMPLE = [
    ("SZ002230", "科大讯飞", "AI大模型龙头"),
    ("SH688111", "金山办公", "科创板办公软件"),
    ("SZ002410", "广联达", "建筑软件龙头"),
    ("SH600570", "恒生电子", "金融IT"),
    ("SZ300033", "同花顺", "金融信息"),
    ("SH600588", "用友网络", "ERP龙头"),
    ("SH688083", "中望软件", "科创板CAD"),
    ("SZ002153", "石基信息", "酒店IT"),
]

def probe_report(symbol, api_name, keywords):
    """拉一张报表(宽表: 行=报告期, 列=指标), 在列名里找目标字段"""
    try:
        df = getattr(ak, api_name)(symbol=symbol)
        if df is None or len(df) == 0:
            return None, "空表"
        hit_cols = [c for c in df.columns if any(k in c for k in keywords)]
        if not hit_cols:
            return None, f"无{keywords}字段(共{len(df.columns)}列)"
        col = hit_cols[0]
        vals = df[["REPORT_DATE", col]].dropna()
        if len(vals) == 0:
            return None, f"字段'{col}'全空"
        vals["REPORT_DATE"] = pd.to_datetime(vals["REPORT_DATE"])
        vals = vals.sort_values("REPORT_DATE")
        freq = "季度" if len(vals) >= 8 else f"仅{len(vals)}期(疑似年度)"
        first, last = vals["REPORT_DATE"].iloc[0].strftime("%Y-%m-%d"), vals["REPORT_DATE"].iloc[-1].strftime("%Y-%m-%d")
        return vals[col], f"{col}({len(vals)}期/{freq}/{first}~{last})"
    except Exception as e:
        return None, f"接口失败({type(e).__name__})"

def main():
    print("财务字段可得性探查 — 8 只代表股")
    print("=" * 70)
    rows = []
    for sym, name, desc in SAMPLE:
        print(f"\n### {name} ({sym}, {desc})")
        r = {"股票": name, "代码": sym}
        # 资产负债表: 合同负债
        v, info = probe_report(sym, "stock_balance_sheet_by_report_em", ["CONTRACT_LIAB"])
        r["合同负债"] = info; print(f"  合同负债: {info}")
        time.sleep(0.5)
        # 现金流量表: 经营现金流
        v, info = probe_report(sym, "stock_cash_flow_sheet_by_report_em", ["NETCASH_OPERATE"])
        r["经营现金流"] = info; print(f"  经营现金流: {info}")
        time.sleep(0.5)
        # 利润表: 销售费用 + 研发费用
        v, info = probe_report(sym, "stock_profit_sheet_by_report_em", ["SALE_EXPENSE"])
        r["销售费用"] = info; print(f"  销售费用: {info}")
        time.sleep(0.5)
        v, info = probe_report(sym, "stock_profit_sheet_by_report_em", ["RESEARCH_EXPENSE"])
        r["研发费用"] = info; print(f"  研发费用: {info}")
        time.sleep(0.5)
        # 财务摘要: 毛利率
        try:
            df = ak.stock_financial_abstract(symbol=sym[2:])
            row = df[df.iloc[:, 1].astype(str).str.contains("毛利率", na=False)]
            if len(row):
                vals = row.iloc[0].iloc[2:].dropna()
                r["毛利率"] = f"毛利率({len(vals)}期, {str(vals.index[0])}~{str(vals.index[-1])})"
                print(f"  毛利率: ({len(vals)}期, {str(vals.index[0])}~{str(vals.index[-1])})")
            else:
                r["毛利率"] = "无'毛利率'字段"
                print("  毛利率: 无'毛利率'字段")
        except Exception as e:
            r["毛利率"] = f"接口失败({type(e).__name__})"
            print(f"  毛利率: 接口失败({type(e).__name__})")
        time.sleep(0.5)
        rows.append(r)

    # 汇总 md
    md = ["# 财务字段可得性探查 — 软件开发板块", "",
          f"> 探查日期: 2026-08-04 ｜ 样本: 8 只代表股 ｜ 目的: 确定 M2 因子候选池边界", "",
          "## 汇总表", "",
          "| 股票 | 合同负债 | 经营现金流 | 销售费用 | 研发费用 | 毛利率 |",
          "|------|---------|-----------|---------|---------|--------|"]
    for r in rows:
        md.append(f"| {r['股票']} | {r['合同负债']} | {r['经营现金流']} | {r['销售费用']} | {r['研发费用']} | {r['毛利率']} |")
    md += ["", "## 结论", "", "<!-- 由数据填写结论 -->"]
    path = os.path.join(OUT, "财务字段可用性.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\n已保存: {path}")

if __name__ == "__main__":
    main()
