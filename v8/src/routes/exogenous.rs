// 外生因子路由(P1): 展示已导入的外生因子数据; 为空时提示待接入。

use askama::Template;
use axum::response::Html;
use axum::extract::State;

use crate::AppState;

#[derive(Template)]
#[template(path = "exogenous.html")]
pub struct ExogenousTemplate {
    pub today: String,
    pub factors: Vec<FactorSummary>,
    pub sample: Vec<FactorRow>,
}

pub struct FactorSummary {
    pub name: String,
    pub count: i64,
    pub latest_date: String,
    pub latest_value: f64,
}

pub struct FactorRow {
    pub name: String,
    pub date: String,
    pub value: f64,
    pub source: String,
}

pub async fn exogenous_page(State(state): State<AppState>) -> Html<String> {
    let (factors, sample) = match state.db.conn.lock() {
        Ok(conn) => {
            let factors = query_factors(&conn).unwrap_or_default();
            let sample = query_sample(&conn, 20).unwrap_or_default();
            (factors, sample)
        }
        Err(_) => (Vec::new(), Vec::new()),
    };
    let tmpl = ExogenousTemplate {
        today: chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        factors,
        sample,
    };
    Html(tmpl.render().unwrap_or_else(|e| format!("模板渲染失败: {e}")))
}

fn query_factors(conn: &rusqlite::Connection) -> Result<Vec<FactorSummary>, String> {
    let mut stmt = conn.prepare(
        "SELECT factor_name, COUNT(*), MAX(trade_date),
                (SELECT value FROM exogenous_factor e2 WHERE e2.factor_name = e.factor_name ORDER BY trade_date DESC LIMIT 1)
         FROM exogenous_factor e GROUP BY factor_name ORDER BY factor_name"
    ).map_err(|e| e.to_string())?;
    let rows = stmt.query_map([], |r| {
        Ok(FactorSummary {
            name: r.get(0)?,
            count: r.get(1)?,
            latest_date: r.get(2)?,
            latest_value: r.get(3)?,
        })
    }).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for r in rows { out.push(r.map_err(|e| e.to_string())?); }
    Ok(out)
}

fn query_sample(conn: &rusqlite::Connection, limit: usize) -> Result<Vec<FactorRow>, String> {
    let mut stmt = conn.prepare(
        "SELECT factor_name, trade_date, value, COALESCE(source,'') FROM exogenous_factor ORDER BY trade_date DESC, factor_name LIMIT ?"
    ).map_err(|e| e.to_string())?;
    let rows = stmt.query_map([limit.to_string().as_str()], |r| {
        Ok(FactorRow {
            name: r.get(0)?,
            date: r.get(1)?,
            value: r.get(2)?,
            source: r.get(3)?,
        })
    }).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for r in rows { out.push(r.map_err(|e| e.to_string())?); }
    Ok(out)
}
