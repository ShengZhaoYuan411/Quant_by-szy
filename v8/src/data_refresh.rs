// 启动自动拉取当日数据(fail-soft)
//
// 每次启动(桌面端开窗口 / 网页端起服务)时尝试增量拉取当日行情,
// 让软件“打开即是最新”。失败(无网络 / 无 akshare / 脚本缺失)仅打印警告,
// 绝不阻塞或中断主程序,沿用本地已有数据。

use std::path::Path;

/// 尝试增量拉取当日行情数据。
/// 候选脚本:环境变量 V8_PULL_SCRIPT 优先,其次默认 data/etf_strategy/daily_pull_etf.py。
/// 全部缺失或执行失败时只打印警告并返回。
pub fn try_refresh(project_root: &Path) {
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(env_script) = std::env::var("V8_PULL_SCRIPT") {
        candidates.push(std::path::PathBuf::from(env_script));
    }
    candidates.push(
        project_root
            .join("data")
            .join("etf_strategy")
            .join("daily_pull_etf.py"),
    );

    for script in candidates {
        if script.exists() {
            eprintln!("[自动拉数] 执行 {}", script.display());
            match std::process::Command::new("python3")
                .arg(&script)
                .current_dir(script.parent().unwrap_or(project_root))
                .output()
            {
                Ok(out) => {
                    let code = out.status.code().unwrap_or(-1);
                    eprintln!("[自动拉数] 完成 退出码 {code}");
                }
                Err(e) => eprintln!("[自动拉数] 执行失败: {e}"),
            }
            return;
        }
    }
    eprintln!("[自动拉数] 未找到拉数脚本(data/etf_strategy/daily_pull_etf.py), 跳过(沿用已有数据)");
}
