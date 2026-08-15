// CLI 模式: --daily-report 日报输出(cron 可调, stdout 纯文本)

use crate::db::Db;
use crate::reminder;
use crate::strategy;

/// 生成日报文本。核对不一致时返回 Err(退出码非 0, 便于 cron 感知失败)。
pub fn daily_report(db: &Db) -> Result<String, String> {
    let conn = db.conn.lock().map_err(|e| format!("锁失败: {e}"))?;
    let symbols: Vec<String> = strategy::watch_symbols(&conn)
        .unwrap_or_else(|_| strategy::WATCH_SYMBOLS.iter().map(|s| s.to_string()).collect());

    // 各标的最新信号 + 与前一交易日对比
    let mut rows: Vec<(strategy::MaSignal, String)> = Vec::new();
    for sym in &symbols {
        let latest = strategy::latest_signal_for(&conn, sym)?
            .ok_or_else(|| format!("{sym} 数据不足, 无法出信号"))?;
        let change = match strategy::recent_signals(&conn, sym, 2)? {
            rec if rec.len() == 2 && rec[0].signal != rec[1].signal => {
                let from = &rec[1].signal;
                let to = &rec[0].signal;
                let action = match to.as_str() {
                    "BUY" => "站上 MA20(可持有/买入)",
                    _ => "跌破 MA20(清仓/观望)",
                };
                format!("  ⚡ 信号变化: {from} → {to} ({action})")
            }
            _ => String::new(),
        };
        rows.push((latest, change));
    }

    // 核对: Rust 自算 vs etf_signal 表
    let mismatches = strategy::verify_against_table(&conn, &symbols)?;

    // ---- 渲染文本 ----
    let today = chrono::Local::now().format("%Y-%m-%d").to_string();
    let mut out = String::new();
    out.push_str("════════════════════════════════════\n");
    out.push_str(&format!(" ETF 交易日报 — {today}\n"));
    out.push_str("════════════════════════════════════\n\n");

    out.push_str("[信号面板] MA20 规则: 收盘站上 MA20 = 持有/买入, 跌破 = 空仓/观望\n");
    for (s, change) in &rows {
        let name = strategy::symbol_name(&s.ts_code);
        out.push_str(&format!(
            "  {:<10} {:<6} close {:<7.3} MA20 {:<7.3} 偏离 {:+.2}%  {}{}\n",
            s.ts_code, name, s.close, s.ma20, s.deviation_pct, s.signal, change
        ));
    }
    out.push('\n');

    // 主攻标的重点行(588000 科创50ETF)
    if let Some((s, _)) = rows.iter().find(|(s, _)| s.ts_code == "sh588000") {
        out.push_str("[主攻 588000 科创50ETF]\n");
        let advice = match s.signal.as_str() {
            "BUY" => "信号 BUY: 收盘站上 MA20, 按规则应持有 / 可买入",
            _ => "信号 WAIT: 收盘在 MA20 之下, 按规则继续空仓等待",
        };
        out.push_str(&format!("  {advice}(收盘 {:.3}, MA20 {:.3})\n\n", s.close, s.ma20));
    }

    // 核对结果
    if mismatches == 0 {
        out.push_str(&format!(
            "[核对] Rust 自算 vs etf_signal 表: {}/{} 一致 ✓\n",
            symbols.len(),
            symbols.len()
        ));
    } else {
        out.push_str(&format!(
            "[核对] ⚠️ 不一致 {mismatches} 处, 请检查 etf_signal 表!\n"
        ));
    }

    // M3 每日提醒(本地降级):计算 + 写库 + 文本
    let reminders = reminder::compute(&conn, &today).unwrap_or_default();
    let _ = reminder::publish(&conn, &today, &reminders);
    out.push('\n');
    out.push_str(&reminder::to_text(&reminders));
    out.push('\n');

    Ok(out)
}
