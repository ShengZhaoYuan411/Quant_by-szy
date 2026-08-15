// ETF 交易辅助系统 v8 — 网页版入口(axum 服务)
// 用法:
//   cargo run --bin etf-v8                      # 起服务
//   cargo run --bin etf-v8 -- --daily-report     # CLI 模式(cron 可调)

use etf_v8::{detect_project_root, AppState, routes};
use std::sync::Arc;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "etf_v8=info,tower_http=info".into()),
        )
        .init();

    let project_root = detect_project_root();

    // 配置文件:优先 v8/etf_v8.toml
    let cfg_path = project_root.join("v8").join("etf_v8.toml");
    let cfg_path_str = match cfg_path.to_str() {
        Some(s) => s.to_string(),
        None => {
            eprintln!("❌ 配置路径非 UTF-8: {:?}", cfg_path);
            std::process::exit(1);
        }
    };
    let cfg = match etf_v8::config::Config::load(&cfg_path_str, &project_root) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("❌ 配置加载失败: {e}");
            std::process::exit(1);
        }
    };

    tracing::info!("项目根: {}", project_root.display());
    tracing::info!("数据库: {}", cfg.database.path);
    tracing::info!(
        "AI key: {}",
        if cfg.ai_api_key().is_some() {
            "已配置"
        } else {
            "未配置(AI 降级)"
        }
    );

    // CLI 模式
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--daily-report") {
        let db = match etf_v8::db::Db::open(&cfg.database.path) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("❌ 数据库打开失败: {e}");
                std::process::exit(1);
            }
        };
        match etf_v8::cli::daily_report(&db, &cfg) {
            Ok(text) => println!("{text}"),
            Err(e) => {
                eprintln!("❌ 日报生成失败: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    if args.iter().any(|a| a == "--scan-watchlist") {
        let db = match etf_v8::db::Db::open(&cfg.database.path) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("❌ 数据库打开失败: {e}");
                std::process::exit(1);
            }
        };
        let top_n = args.iter().position(|a| a == "--top").and_then(|i| args.get(i + 1)).and_then(|s| s.parse::<usize>().ok()).unwrap_or(12);
        match etf_v8::cli::scan_watchlist(&db, &cfg, top_n) {
            Ok(text) => println!("{text}"),
            Err(e) => {
                eprintln!("❌ 监控池扫描失败: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    // 打开数据库
    let db = match etf_v8::db::Db::open(&cfg.database.path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("❌ 数据库打开失败: {e}");
            std::process::exit(1);
        }
    };

    // 跑迁移后统计表(日志确认)
    if let Ok(counts) = db.table_counts() {
        for (table, n) in &counts {
            tracing::info!("  表 {} {} 行", table, n);
        }
    }

    // 启动即异步拉取当日数据(fail-soft,后台执行,失败静默)
    let refresh_root = project_root.clone();
    std::thread::spawn(move || {
        etf_v8::data_refresh::try_refresh(&refresh_root);
    });

    let state = AppState {
        db: Arc::new(db),
        config: cfg.clone(),
        project_root,
    };

    // 路由
    let app = axum::Router::new()
        .route("/", axum::routing::get(routes::dashboard::dashboard))
        .route("/signal", axum::routing::get(routes::signal::signal_page))
        .route("/decision", axum::routing::get(routes::decision::decision_page))
        .route("/watchlist", axum::routing::get(routes::decision::watchlist_page))
        .route("/watchlist/add", axum::routing::post(routes::decision::add_watch))
        .route("/watchlist/remove", axum::routing::post(routes::decision::remove_watch))
        .route("/backtest", axum::routing::get(routes::decision::backtest_page))
        .route("/research", axum::routing::get(routes::research::research_page))
        .route("/exogenous", axum::routing::get(routes::exogenous::exogenous_page))
        .route("/tickets", axum::routing::get(routes::tickets::tickets_page))
        .route("/tickets/create", axum::routing::post(routes::tickets::create_ticket))
        .route("/tickets/{id}/execute", axum::routing::get(routes::tickets::execute_ticket))
        .route("/tickets/{id}/cancel", axum::routing::get(routes::tickets::cancel_ticket))
        .route("/review", axum::routing::get(routes::review::review_page))
        .route(
            "/trade",
            axum::routing::get(routes::trade::trade_page)
                .post(routes::trade::trade_post),
        )
        .route(
            "/guard",
            axum::routing::get(routes::guard::guard_page)
                .post(routes::guard::guard_post),
        )
        .route(
            "/ack-reminder/{id}",
            axum::routing::get(routes::dashboard::ack_reminder),
        )
        .with_state(state);

    let addr = format!("{}:{}", cfg.server.host, cfg.server.port);
    tracing::info!("🚀 ETF v8 服务启动 http://{}", addr);

    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .unwrap_or_else(|e| panic!("❌ 绑定 {} 失败: {}", addr, e));
    axum::serve(listener, app).await.unwrap();
}
