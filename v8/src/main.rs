// ETF 交易辅助系统 v8 — 入口
// 用法:
//   cargo run                      # 起服务
//   cargo run -- --daily-report    # CLI 模式(cron 可调,后续里程碑实现)

mod cli;
mod config;
mod db;
mod ledger;
mod routes;
mod strategy;
mod templates;

use axum::routing::get;
use std::path::PathBuf;
use std::sync::Arc;

/// 应用全局状态(axum State)
#[derive(Clone)]
pub struct AppState {
    pub db: Arc<db::Db>,
    pub config: config::Config,
    pub project_root: PathBuf,
}

fn detect_project_root() -> PathBuf {
    // CARGO_MANIFEST_DIR 在编译时指向 v8/(crate 根),项目根是其父目录
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_default())
}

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
    let cfg = config::Config::load(
        cfg_path.to_str().unwrap_or("etf_v8.toml"),
        &project_root,
    ).unwrap_or_else(|e| panic!("❌ {e}"));

    tracing::info!("项目根: {}", project_root.display());
    tracing::info!("数据库: {}", cfg.database.path);
    tracing::info!("AI key: {}",
        if cfg.ai_api_key().is_some() { "已配置" } else { "未配置(AI 降级)" });

    // CLI 模式
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--daily-report") {
        let db = db::Db::open(&cfg.database.path)
            .unwrap_or_else(|e| panic!("❌ 数据库: {e}"));
        match cli::daily_report(&db) {
            Ok(text) => println!("{text}"),
            Err(e) => {
                eprintln!("❌ 日报生成失败: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    // 打开数据库
    let db = db::Db::open(&cfg.database.path)
        .unwrap_or_else(|e| panic!("❌ 数据库: {e}"));

    // 跑迁移后统计表(日志确认)
    if let Ok(counts) = db.table_counts() {
        for (table, n) in &counts {
            tracing::info!("  表 {} {} 行", table, n);
        }
    }

    let state = AppState {
        db: Arc::new(db),
        config: cfg.clone(),
        project_root,
    };

    // 路由
    let app = axum::Router::new()
        .route("/", get(routes::dashboard::dashboard))
        .route("/signal", get(routes::signal::signal_page))
        .route("/trade", get(routes::trade::trade_page).post(routes::trade::trade_post))
        .with_state(state);

    let addr = format!("{}:{}", cfg.server.host, cfg.server.port);
    tracing::info!("🚀 ETF v8 服务启动 http://{}", addr);

    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .unwrap_or_else(|e| panic!("❌ 绑定 {} 失败: {}", addr, e));
    axum::serve(listener, app).await.unwrap();
}
