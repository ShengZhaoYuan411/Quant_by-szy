// 指令单路由: 系统建议 → 人执行 → 回录成交

use askama::Template;
use axum::response::{Html, Redirect};
use axum::extract::{State, Path};
use axum::Form as AxumForm;
use serde::Deserialize;

use crate::ticket::{self, Ticket};
use crate::AppState;

#[derive(Template)]
#[template(path = "tickets.html")]
pub struct TicketsTemplate {
    pub today: String,
    pub tickets: Vec<Ticket>,
    pub pending_count: i64,
    pub ok_msg: Option<String>,
    pub err_msg: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct CreateTicketForm {
    pub ts_code: String,
    pub side: String,
    pub price: f64,
    pub qty: i64,
    pub reason: String,
    pub next: Option<String>,
}

pub async fn tickets_page(
    State(state): State<AppState>,
    axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Html<String> {
    let ok_msg = q.get("ok").cloned();
    let err_msg = q.get("err").cloned();
    let (tickets, pending_count) = match state.db.conn.lock() {
        Ok(conn) => (
            ticket::list(&conn, None).unwrap_or_default(),
            ticket::pending_count(&conn).unwrap_or(0),
        ),
        Err(_) => (Vec::new(), 0),
    };
    let tmpl = TicketsTemplate {
        today: chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        tickets,
        pending_count,
        ok_msg,
        err_msg,
    };
    Html(tmpl.render().unwrap_or_else(|e| format!("模板渲染失败: {e}")))
}

pub async fn create_ticket(
    State(state): State<AppState>,
    AxumForm(form): AxumForm<CreateTicketForm>,
) -> Redirect {
    let result = {
        let conn = match state.db.conn.lock() {
            Ok(c) => c,
            Err(e) => return Redirect::to(&format!("/tickets?err={}", e)),
        };
        ticket::create(&conn, &form.ts_code, &form.side, form.price, form.qty, &form.reason)
    };
    match result {
        Ok(id) => {
            if form.next.as_deref() == Some("trade") {
                Redirect::to(&format!("/trade?ticket={}", id))
            } else {
                Redirect::to(&format!("/tickets?ok=指令单 {} 已创建", id))
            }
        }
        Err(e) => Redirect::to(&format!("/tickets?err={}", e)),
    }
}

pub async fn execute_ticket(
    State(state): State<AppState>,
    Path(id): Path<i64>,
) -> Redirect {
    {
        let conn = match state.db.conn.lock() {
            Ok(c) => c,
            Err(e) => return Redirect::to(&format!("/tickets?err={}", e)),
        };
        if let Err(e) = ticket::mark_executed(&conn, id) {
            return Redirect::to(&format!("/tickets?err={}", e));
        }
    }
    // 跳转到成交录入, 由用户回填实际成交
    Redirect::to(&format!("/trade?ticket={}", id))
}

pub async fn cancel_ticket(
    State(state): State<AppState>,
    Path(id): Path<i64>,
) -> Redirect {
    {
        let conn = match state.db.conn.lock() {
            Ok(c) => c,
            Err(e) => return Redirect::to(&format!("/tickets?err={}", e)),
        };
        if let Err(e) = ticket::cancel(&conn, id) {
            return Redirect::to(&format!("/tickets?err={}", e));
        }
    }
    Redirect::to("/tickets")
}
