// 深度调研路由(P1): 优先调用 NV NIM 三 Agent, 未配置 key 时降级为本地规则模拟。

use askama::Template;
use axum::response::Html;
use axum::extract::State;

use crate::ai;
use crate::decision::{self, Decision};
use crate::AppState;

#[derive(Template)]
#[template(path = "research.html")]
pub struct ResearchTemplate {
    pub today: String,
    pub rows: Vec<ResearchRow>,
    pub mode: String,
}

pub struct ResearchRow {
    pub ts_code: String,
    pub name: String,
    pub valuation: String,
    pub fund_flow: String,
    pub technical: String,
    pub consensus: String,
}

pub async fn research_page(State(state): State<AppState>) -> Html<String> {
    let decisions = match state.db.conn.lock() {
        Ok(conn) => decision::compute_decisions(&conn, &state.config).unwrap_or_default(),
        Err(_) => Vec::new(),
    };

    let api_key = state.config.ai_api_key();
    let mode = if api_key.is_some() { "NV NIM 三 Agent" } else { "本地规则模拟(未配置 NVIDIA_API_KEY)" };
    let ai_cfg = state.config.ai.clone();

    let mut rows = Vec::new();
    for d in decisions.iter().take(12) {
        if let Some(key) = &api_key {
            let symbol = d.ts_code.clone();
            let name = d.name.clone();
            let context = format!(
                "标的 {} {}，MA20 信号 {}，评分 {}，建议 {}。请用中文给出简洁结论。",
                name, symbol, d.signal, d.score, d.action
            );
            let valuation = ai::client::chat(
                key, &ai_cfg.endpoint, &ai_cfg.model,
                "你是估值面分析师，只关注估值/趋势/相对强弱。",
                &format!("{context}\n请给出估值面结论。"), ai_cfg.temperature, ai_cfg.max_tokens, ai_cfg.timeout_secs,
            ).await.unwrap_or_else(|e| format!("AI 估值面失败: {e}"));
            let fund_flow = ai::client::chat(
                key, &ai_cfg.endpoint, &ai_cfg.model,
                "你是资金面分析师，只关注量能/换手/资金情绪。",
                &format!("{context}\n请给出资金面结论。"), ai_cfg.temperature, ai_cfg.max_tokens, ai_cfg.timeout_secs,
            ).await.unwrap_or_else(|e| format!("AI 资金面失败: {e}"));
            let technical = ai::client::chat(
                key, &ai_cfg.endpoint, &ai_cfg.model,
                "你是技术面分析师，只关注 MA20 趋势/强度/信号。",
                &format!("{context}\n请给出技术面结论。"), ai_cfg.temperature, ai_cfg.max_tokens, ai_cfg.timeout_secs,
            ).await.unwrap_or_else(|e| format!("AI 技术面失败: {e}"));
            rows.push(ResearchRow {
                ts_code: d.ts_code.clone(),
                name: d.name.clone(),
                valuation,
                fund_flow,
                technical,
                consensus: d.action.clone(),
            });
        } else {
            rows.push(to_local_row(d));
        }
    }

    let tmpl = ResearchTemplate {
        today: chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        rows,
        mode: mode.to_string(),
    };
    Html(tmpl.render().unwrap_or_else(|e| format!("模板渲染失败: {e}")))
}

fn to_local_row(d: &Decision) -> ResearchRow {
    let valuation = match d.rel_label.as_deref() {
        Some("强") => "估值/趋势偏强: 价格在中期均线上方".to_string(),
        Some("弱") => "估值/趋势偏弱: 价格低于中期均线".to_string(),
        _ => "估值/趋势中性".to_string(),
    };
    let fund_flow = match d.turnover_label.as_deref() {
        Some(x) if x.contains("低换手") => "资金面偏冷但缩量企稳, 抛压有限".to_string(),
        Some(x) if x.contains("放量") => "资金面活跃但需防追高".to_string(),
        _ => "资金面无明显信号".to_string(),
    };
    let technical = format!(
        "MA20 {} / 强度 {} / 综合评分 {}",
        d.signal, d.strength, d.score
    );
    ResearchRow {
        ts_code: d.ts_code.clone(),
        name: d.name.clone(),
        valuation,
        fund_flow,
        technical,
        consensus: d.action.clone(),
    }
}
