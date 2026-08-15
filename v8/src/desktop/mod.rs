// ETF 交易辅助系统 v8 — 桌面端(egui 原生 GUI)
//
// 复用全部后端逻辑(strategy / ledger / reminder / guard_rules / db / config),
// 仅把界面从 HTML 换成 egui 原生控件。开窗口即运行,关窗口即退出(游戏启动器式)。
// 运行: cargo run --bin etf-v8-desktop
//
// 适配 egui / eframe 0.36 API:
//   - App trait 方法为 `ui(&mut self, ui, frame)`(非 update)
//   - 布局仅用 CentralPanel,顶部栏与左侧导航在 CentralPanel 内手动绘制
//   - allocate_space 返回 (Id, Rect)

use chrono::Local;
use eframe::egui;
use std::sync::MutexGuard;

use crate::config::Config;
use crate::db::Db;
use crate::ledger::{self, PositionView};
use crate::reminder::ReminderRow;
use crate::strategy::guard_rules::{self, RuleCheck};
use crate::strategy::{self, symbol_name, MaSignal};

// ── 暗色金融终端主题 + 卡片辅助 ────────────────────────────────
mod theme {
    use eframe::egui;

    // 品牌色板(贴合 v8 既定暗色基调)
    pub const BG: egui::Color32 = egui::Color32::from_rgb(15, 18, 26);
    pub const PANEL: egui::Color32 = egui::Color32::from_rgb(22, 27, 38);
    pub const CARD: egui::Color32 = egui::Color32::from_rgb(28, 34, 48);
    pub const BORDER: egui::Color32 = egui::Color32::from_rgb(44, 52, 70);
    pub const ACCENT: egui::Color32 = egui::Color32::from_rgb(31, 111, 235);
    pub const ACCENT_TXT: egui::Color32 = egui::Color32::from_rgb(120, 169, 255);
    pub const TXT: egui::Color32 = egui::Color32::from_rgb(220, 226, 238);
    pub const TXT_DIM: egui::Color32 = egui::Color32::from_rgb(140, 150, 170);
    pub const UP: egui::Color32 = egui::Color32::from_rgb(63, 185, 80);
    pub const DOWN: egui::Color32 = egui::Color32::from_rgb(248, 81, 73);
    pub const WARN: egui::Color32 = egui::Color32::from_rgb(210, 153, 34);

    pub fn apply(ctx: &egui::Context) {
        let mut v = egui::Visuals::dark();
        v.window_fill = BG;
        v.panel_fill = PANEL;
        v.faint_bg_color = CARD;
        v.extreme_bg_color = PANEL;
        v.code_bg_color = CARD;
        v.override_text_color = Some(TXT);
        v.widgets.noninteractive.bg_fill = PANEL;
        v.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0, BORDER);
        v.widgets.inactive.bg_fill = CARD;
        v.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, BORDER);
        v.widgets.hovered.bg_fill = egui::Color32::from_rgb(35, 42, 58);
        v.widgets.hovered.bg_stroke = egui::Stroke::new(1.0, ACCENT);
        v.widgets.active.bg_fill = egui::Color32::from_rgb(40, 48, 66);
        v.widgets.active.bg_stroke = egui::Stroke::new(1.0, ACCENT);
        v.selection.bg_fill = ACCENT;
        ctx.set_visuals(v);
    }
    /// 圆角卡片:统一边框/内边距,替代裸 group
    pub fn card<R>(
        ui: &mut egui::Ui,
        f: impl FnOnce(&mut egui::Ui) -> R,
    ) -> R {
        egui::Frame::default()
            .fill(CARD)
            .stroke(egui::Stroke::new(1.0, BORDER))
            .corner_radius(egui::CornerRadius::same(8))
            .inner_margin(egui::Margin::same(12))
            .show(ui, f)
            .inner
    }
}

/// 运行时加载系统字体作为 fallback,解决 egui 默认字体中文/emoji 显示为方块的问题。
/// 中文与 emoji 分别尝试候选路径,任一失败仅打印警告,不阻断启动。
fn load_system_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let mut loaded = false;

    const CHINESE_FONTS: &[&str] = &[
        "/usr/share/fonts/google-droid-sans-fonts/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/google-noto-sans-cjk-vf-fonts/NotoSansCJK-VF.ttc",
        "/usr/share/fonts/google-noto-sans-mono-cjk-vf-fonts/NotoSansMonoCJK-VF.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    ];
    for path in CHINESE_FONTS {
        if let Ok(bytes) = std::fs::read(path) {
            fonts.font_data.insert(
                "chinese_fallback".to_owned(),
                egui::FontData::from_owned(bytes).into(),
            );
            if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
                family.insert(0, "chinese_fallback".to_owned());
            }
            if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
                family.insert(0, "chinese_fallback".to_owned());
            }
            loaded = true;
            break;
        }
    }

    const EMOJI_FONTS: &[&str] = &[
        "/usr/share/fonts/google-noto-emoji-fonts/NotoEmoji-Regular.ttf",
        "/usr/share/fonts/gdouros-symbola/Symbola.ttf",
        "/usr/share/fonts/google-noto/NotoSansSymbols2-Regular.ttf",
    ];
    for path in EMOJI_FONTS {
        if let Ok(bytes) = std::fs::read(path) {
            fonts.font_data.insert(
                "emoji_fallback".to_owned(),
                egui::FontData::from_owned(bytes).into(),
            );
            if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
                family.push("emoji_fallback".to_owned());
            }
            if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
                family.push("emoji_fallback".to_owned());
            }
            loaded = true;
            break;
        }
    }

    ctx.set_fonts(fonts);
    if !loaded {
        eprintln!("警告: 未找到中文字体/emoji 字体,界面可能显示为方块");
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Home,
    Guard,
    Trade,
}

struct GuardOutcome {
    stage: String,
    msg: String,
    passed: bool,
}

pub struct DesktopApp {
    db: Db,
    config: Config,
    today: String,
    page: Page,
    updated_at: Option<String>,

    // 缓存
    signals: Vec<MaSignal>,
    positions: Vec<PositionView>,
    reminders: Vec<ReminderRow>,
    /// 动态监控标的(从 daily_bar 枚举,缺数据时回退 WATCH_SYMBOLS)
    symbols: Vec<String>,

    // 首页图表选中标的
    chart_sym: String,

    // 三关防线表单
    guard_sym: String,
    guard_intent: String,
    guard_price: String,
    guard_qty: String,
    guard_c1: String,
    guard_c2: String,
    guard_c3: String,
    guard_result: Option<GuardOutcome>,

    // 成交录入表单
    trade_sym: String,
    trade_side: String,
    trade_price: String,
    trade_qty: String,
    trade_fee: String,
    trade_date: String,
    trade_note: String,
    trade_msg: Option<String>,

    // 点击"知道了"后待消红的提醒 id(循环外统一处理以避免借用冲突)
    pending_ack: Option<i64>,
}

fn conn_lock(db: &Db) -> Option<MutexGuard<rusqlite::Connection>> {
    db.conn.lock().ok()
}

/// 桌面端入口
pub fn run() {
    let project_root = crate::detect_project_root();
    let cfg_path = project_root.join("v8").join("etf_v8.toml");
    let cfg = match Config::load(cfg_path.to_str().unwrap_or("etf_v8.toml"), &project_root) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[错误] 配置加载失败: {e}");
            std::process::exit(1);
        }
    };
    let db = match Db::open(&cfg.database.path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[错误] 数据库打开失败: {e}");
            std::process::exit(1);
        }
    };

    let today = Local::now().format("%Y-%m-%d").to_string();

    // 启动即异步拉取当日数据(不阻塞 UI,失败静默降级)
    let refresh_root = project_root.clone();
    std::thread::spawn(move || {
        crate::data_refresh::try_refresh(&refresh_root);
    });

    let app = DesktopApp::new(db, cfg, today);

    let native_opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("ETF 交易辅助 v8")
            .with_inner_size([1120.0, 740.0])
            .with_min_inner_size([920.0, 600.0])
            .with_resizable(true),
        ..Default::default()
    };

    if let Err(e) = eframe::run_native(
        "ETF 交易辅助 v8",
        native_opts,
        Box::new(|cc| {
            theme::apply(&cc.egui_ctx);
            load_system_fonts(&cc.egui_ctx);
            Ok(Box::new(app) as Box<dyn eframe::App>)
        }),
    ) {
        eprintln!("[错误] GUI 启动失败: {e}");
        std::process::exit(1);
    }
}

impl DesktopApp {
    fn new(db: Db, config: Config, today: String) -> Self {
        let initial_page = match std::env::var("V8_INITIAL_PAGE")
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Ok("guard") | Ok("g") => Page::Guard,
            Ok("trade") | Ok("t") => Page::Trade,
            _ => Page::Home,
        };
        let mut app = DesktopApp {
            db,
            config,
            today: today.clone(),
            page: initial_page,
            signals: Vec::new(),
            positions: Vec::new(),
            reminders: Vec::new(),
            symbols: Vec::new(),
            chart_sym: "sh588000".to_string(),
            guard_sym: "sh588000".to_string(),
            guard_intent: "BUY".to_string(),
            guard_price: String::new(),
            guard_qty: String::new(),
            guard_c1: String::new(),
            guard_c2: String::new(),
            guard_c3: String::new(),
            guard_result: None,
            trade_sym: "sh588000".to_string(),
            trade_side: "BUY".to_string(),
            trade_price: String::new(),
            trade_qty: String::new(),
            trade_fee: String::new(),
            trade_date: today,
            trade_note: String::new(),
            trade_msg: None,
            pending_ack: None,
            updated_at: None,
        };
        app.refresh();
        // 启动即算提醒并写库(与 --daily-report 同一通道)
        if let Some(conn) = conn_lock(&app.db) {
            let rem = crate::reminder::compute(&conn, &app.today).unwrap_or_default();
            let _ = crate::reminder::publish(&conn, &app.today, &rem);
            app.reminders = crate::reminder::unacked_today(&conn, &app.today).unwrap_or_default();
            notify_reminders(&app.reminders);
        }
        app
    }

    /// 重新拉取信号 / 持仓 / 未读提醒
    fn refresh(&mut self) {
        if let Some(conn) = conn_lock(&self.db) {
            self.symbols = strategy::watch_symbols(&conn)
                .unwrap_or_else(|_| strategy::WATCH_SYMBOLS.iter().map(|s| s.to_string()).collect());
            self.signals = strategy::latest_signals(&conn, &self.symbols).unwrap_or_default();
            self.positions = ledger::open_positions(&conn).unwrap_or_default();
            self.reminders = crate::reminder::unacked_today(&conn, &self.today).unwrap_or_default();
            self.updated_at = Some(Local::now().format("%H:%M:%S").to_string());
        }
    }

    fn run_guard(&mut self) {
        let Some(conn) = conn_lock(&self.db) else {
            self.guard_result = Some(GuardOutcome {
                stage: "ERR".into(),
                msg: "数据库锁失败".into(),
                passed: false,
            });
            return;
        };
        let today = self.today.clone();
        let price: f64 = self.guard_price.trim().parse().unwrap_or(0.0);
        let qty: f64 = self.guard_qty.trim().parse().unwrap_or(0.0);
        let intent = self.guard_intent.clone();
        let sym = self.guard_sym.clone();
        let counters: Vec<String> = [self.guard_c1.trim(), self.guard_c2.trim(), self.guard_c3.trim()]
            .iter()
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect();

        // 第1关 冷却期
        let cd = guard_rules::cooldown_status(&conn, &sym, &today)
            .unwrap_or((false, "冷却期判定失败".into()));
        if !cd.0 {
            let msg = format!("第1关拦截:{}", cd.1);
            let _ = guard_rules::log_guard(&conn, &sym, &intent, "COOLDOWN", &counters, "[]", "WAIT_24H");
            self.guard_result = Some(GuardOutcome {
                stage: "COOLDOWN".into(),
                msg,
                passed: false,
            });
            return;
        }

        // 第2关 反向举证
        if counters.len() < 2 {
            let msg = format!(
                "第2关拦截:反向举证仅 {} 条,需 ≥2 条(填不出 = 情绪单,先别动)",
                counters.len()
            );
            let _ = guard_rules::log_guard(&conn, &sym, &intent, "COUNTER", &counters, "[]", "BLOCKED");
            self.guard_result = Some(GuardOutcome {
                stage: "COUNTER".into(),
                msg,
                passed: false,
            });
            return;
        }

        // 第3关 规则检查
        let rules: Vec<RuleCheck> = guard_rules::run_rules(
            &conn,
            &sym,
            &intent,
            price,
            qty,
            &today,
            &self.config,
        )
        .unwrap_or_default();
        if let Some(r) = rules.iter().find(|r| r.block && !r.pass) {
            let rules_json = serde_json::to_string(
                &rules
                    .iter()
                    .map(|x| {
                        serde_json::json!({"name": x.name, "pass": x.pass, "block": x.block, "detail": x.detail})
                    })
                    .collect::<Vec<_>>(),
            )
            .unwrap_or_else(|_| "[]".into());
            let _ = guard_rules::log_guard(&conn, &sym, &intent, "RULE", &counters, &rules_json, "BLOCKED");
            self.guard_result = Some(GuardOutcome {
                stage: "RULE".into(),
                msg: format!("第3关拦截:【{}】 {}", r.name, r.detail),
                passed: false,
            });
            return;
        }

        // 三关全过 → 放行
        let rules_json = serde_json::to_string(
            &rules
                .iter()
                .map(|x| {
                    serde_json::json!({"name": x.name, "pass": x.pass, "block": x.block, "detail": x.detail})
                })
                .collect::<Vec<_>>(),
        )
        .unwrap_or_else(|_| "[]".into());
        let _ = guard_rules::log_guard(&conn, &sym, &intent, "PASSED", &counters, &rules_json, "EXECUTE");
        let detail = rules
            .iter()
            .map(|r| format!("{}:{}", r.name, if r.pass { "过" } else { "观察" }))
            .collect::<Vec<_>>()
            .join("; ");
        self.guard_result = Some(GuardOutcome {
            stage: "PASS".into(),
            msg: format!("[通过] 三关全过,放行。{}", detail),
            passed: true,
        });
        // 预填成交录入
        self.trade_sym = sym.clone();
        self.trade_side = if intent == "BUY" { "BUY".into() } else { "SELL".into() };
    }

    fn submit_trade(&mut self) {
        let price: f64 = self.trade_price.trim().parse().unwrap_or(0.0);
        let qty: i64 = self.trade_qty.trim().parse().unwrap_or(0);
        let fee: f64 = self.trade_fee.trim().parse().unwrap_or(0.0);
        let trade_date = if self.trade_date.trim().is_empty() {
            self.today.clone()
        } else {
            self.trade_date.trim().to_string()
        };
        let sym = self.trade_sym.trim().to_string();
        let side = self.trade_side.trim().to_string();
        let note = self.trade_note.trim().to_string();
        let sl = self.config.trade.stop_loss_pct;
        let tp = self.config.trade.take_profit_pct;
        let res = {
            let Some(conn) = conn_lock(&self.db) else {
                self.trade_msg = Some("数据库锁失败".into());
                return;
            };
            ledger::apply_trade(&conn, &sym, &side, price, qty, fee, &trade_date, &note, sl, tp)
        };
        match res {
            Ok(()) => {
                self.trade_msg = Some(format!(
                    "已记录 {} {} {} 份 @ {:.3} ({})",
                    sym, side, qty, price, trade_date
                ));
                self.trade_price.clear();
                self.trade_qty.clear();
                self.trade_fee.clear();
                self.trade_note.clear();
                self.refresh();
            }
            Err(e) => self.trade_msg = Some(format!("[失败] {e}")),
        }
    }
}

/// 左侧导航项:选中态用强调色背景块高亮
fn nav_item(ui: &mut egui::Ui, page: &mut Page, target: Page, icon: &str, label: &str) {
    let active = *page == target;
    let mut s = page.clone();
    let resp = ui.selectable_value(
        &mut s,
        target,
        egui::RichText::new(format!("{}  {}", icon, label))
            .color(if active { theme::ACCENT_TXT } else { theme::TXT })
            .size(14.0),
    );
    if resp.clicked() {
        *page = target;
    }
    // 选中态加左侧强调条 + 背景
    if active {
        let r = resp.rect;
        ui.painter().rect_filled(
            r.expand(4.0),
            egui::CornerRadius::same(4),
            theme::ACCENT.gamma_multiply(0.22),
        );
        ui.painter().rect_filled(
            egui::Rect::from_min_size(r.min, egui::vec2(3.0, r.height())),
            egui::CornerRadius::same(2),
            theme::ACCENT,
        );
    }
}

/// 分区标题(带左强调色条)
fn section_title(ui: &mut egui::Ui, text: &str) {
    ui.horizontal(|ui| {
        let min = ui.cursor().min;
        ui.painter().rect_filled(
            egui::Rect::from_min_size(min, egui::vec2(4.0, 20.0)),
            egui::CornerRadius::same(2),
            theme::ACCENT,
        );
        ui.add_space(8.0);
        ui.heading(egui::RichText::new(text).color(theme::TXT).size(18.0));
    });
    ui.add_space(6.0);
}

impl eframe::App for DesktopApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        // 键盘快捷键:模拟真实使用习惯
        //   H/G/T 切换页面 · F5 刷新数据 · Esc 回总览
        ui.input(|i| {
            for e in &i.events {
                if let egui::Event::Key { key, modifiers, .. } = e {
                    if *key == egui::Key::F5 {
                        self.refresh();
                    } else if *key == egui::Key::Escape {
                        self.page = Page::Home;
                    } else if !modifiers.any() {
                        match key {
                            egui::Key::H => self.page = Page::Home,
                            egui::Key::G => self.page = Page::Guard,
                            egui::Key::T => self.page = Page::Trade,
                            egui::Key::Enter => match self.page {
                                Page::Guard => self.run_guard(),
                                Page::Trade => self.submit_trade(),
                                _ => {}
                            },
                            _ => {}
                        }
                    }
                }
            }
        });

        // 首帧注入暗色主题(eframe 每次重绘会重置 visuals,需重复设置)
        theme::apply(ui.ctx());
        let style = ui.style_mut();
        style.spacing.item_spacing = egui::vec2(10.0, 10.0);
        style.spacing.window_margin = egui::Margin::same(14);
        style.spacing.button_padding = egui::vec2(10.0, 6.0);
        style.text_styles.insert(
            egui::TextStyle::Heading,
            egui::FontId::new(20.0, egui::FontFamily::Proportional),
        );
        style.text_styles.insert(
            egui::TextStyle::Body,
            egui::FontId::new(14.0, egui::FontFamily::Proportional),
        );
        style.text_styles.insert(
            egui::TextStyle::Button,
            egui::FontId::new(14.0, egui::FontFamily::Proportional),
        );

        // 顶部品牌栏
        ui.horizontal(|ui| {
            ui.heading(egui::RichText::new("ETF 交易辅助 v8").color(theme::TXT).size(20.0));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let refresh = egui::Button::new(
                    egui::RichText::new("刷新").color(theme::ACCENT_TXT),
                );
                if ui.add(refresh).clicked() {
                    self.refresh();
                }
                ui.add_space(10.0);
                ui.label(
                    egui::RichText::new(format!("今日 {}", self.today))
                        .color(theme::TXT_DIM)
                        .size(13.0),
                );
                ui.add_space(10.0);
                let stamp = self.updated_at.as_deref().unwrap_or("—");
                ui.label(
                    egui::RichText::new(format!("数据更新于 {}", stamp))
                        .color(theme::TXT_DIM)
                        .size(12.0),
                );
            });
        });
        ui.add_space(4.0);
        ui.separator();

        // 左导航 + 主区
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.horizontal_top(|ui| {
                // 左导航(卡片化 + 激活态高亮)
                theme::card(ui, |ui| {
                    ui.set_min_width(146.0);
                    ui.set_max_width(180.0);
                    ui.vertical(|ui| {
                        ui.style_mut().spacing.item_spacing = egui::vec2(0.0, 8.0);
                        nav_item(ui, &mut self.page, Page::Home, "[H]", "总览");
                        nav_item(ui, &mut self.page, Page::Guard, "[G]", "三关防线");
                        nav_item(ui, &mut self.page, Page::Trade, "[T]", "成交录入");
                        ui.separator();
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new("主攻 588000\n科创50ETF")
                                    .color(theme::TXT_DIM)
                                    .size(12.0),
                            )
                            .wrap(),
                        );
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new("MA20 单规则 · 辅助决策")
                                    .color(theme::TXT_DIM)
                                    .size(12.0),
                            )
                            .wrap(),
                        );
                        if !self.reminders.is_empty() {
                            ui.separator();
                            let n = self.reminders.len();
                            ui.colored_label(
                                egui::Color32::from_rgb(248, 81, 73),
                                format!("[!] {} 条待办提醒", n),
                            );
                        }
                    });
                });
                ui.separator();
                // 主区
                ui.vertical(|ui| {
                    match self.page {
                        Page::Home => self.home_panel(ui),
                        Page::Guard => self.guard_panel(ui),
                        Page::Trade => self.trade_panel(ui),
                    }
                });
            });
        });
    }
}

impl DesktopApp {
    fn home_panel(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            // 今日信号总览
            section_title(ui, "今日信号总览");
            // 用 2 列等宽布局(非 Grid):columns 会强制按主区宽度均分,
            // 每列固定约 440,避免 Grid "列宽由内容决定" 导致的溢出或被压窄。
            let mut col_idx = 0;
            ui.columns(2, |columns| {
                for sig in &self.signals {
                    let buy = sig.signal == "BUY";
                    theme::card(&mut columns[col_idx], |ui| {
                        ui.set_min_width(186.0);
                        ui.label(
                            egui::RichText::new(format!(
                                "{} {}",
                                sig.ts_code,
                                symbol_name(&sig.ts_code)
                            ))
                            .color(theme::TXT)
                            .size(14.0)
                            .strong(),
                        );
                        ui.add_space(4.0);
                        ui.label(
                            egui::RichText::new(format!(
                                "收盘 {:.3}  /  MA20 {:.3}",
                                sig.close, sig.ma20
                            ))
                            .color(theme::TXT_DIM)
                            .size(12.0),
                        );
                        ui.add_space(4.0);
                        ui.colored_label(
                            if buy { theme::UP } else { theme::DOWN },
                            egui::RichText::new(format!(
                                "{}  偏离 {:+.2}%",
                                sig.signal, sig.deviation_pct
                            ))
                            .size(14.0)
                            .strong(),
                        );
                        ui.add_space(3.0);
                        let trend = if sig.consec_above > 0 {
                            format!("连续 {} 日站上 MA20", sig.consec_above)
                        } else if sig.consec_above < 0 {
                            format!("连续 {} 日跌破 MA20", -sig.consec_above)
                        } else {
                            "收在均线附近,方向未明".to_string()
                        };
                        ui.label(
                            egui::RichText::new(format!(
                                "强度:{}  |  {}",
                                sig.strength.as_str(),
                                trend
                            ))
                            .color(theme::TXT_DIM)
                            .size(12.0),
                        );
                    });
                    col_idx = (col_idx + 1) % 2;
                }
            });
            if self.signals.is_empty() {
                ui.label(
                    egui::RichText::new("(暂无信号数据,请先运行拉数脚本)")
                        .color(theme::TXT_DIM),
                );
            }

            ui.add_space(14.0);
            // 走势图
            section_title(ui, "走势(近 60 日)");
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("标的").color(theme::TXT_DIM).size(12.0));
                egui::ComboBox::from_id_salt("chart_sym")
                    .selected_text(format!("{} {}", self.chart_sym, symbol_name(&self.chart_sym)))
                    .show_ui(ui, |ui| {
                        for s in &self.symbols {
                            ui.selectable_value(
                                &mut self.chart_sym,
                                s.to_string(),
                                format!("{} {}", s, symbol_name(s)),
                            );
                        }
                    });
            });
            if let Some(conn) = conn_lock(&self.db) {
                if let Ok(sigs) = strategy::recent_signals(&conn, &self.chart_sym, 60) {
                    let close: Vec<f64> = sigs.iter().map(|s| s.close).collect();
                    let ma: Vec<f64> = sigs.iter().map(|s| s.ma20).collect();
                    draw_chart(ui, &close, &ma);
                }
            }

            ui.add_space(14.0);
            // 持仓跟踪
            section_title(ui, "持仓跟踪");
            if self.positions.is_empty() {
                ui.label(egui::RichText::new("(当前空仓)").color(theme::TXT_DIM));
            } else {
                for p in &self.positions {
                    theme::card(ui, |ui| {
                        let broke = p.stop_loss > 0.0 && p.latest_close < p.stop_loss;
                        ui.label(
                            egui::RichText::new(format!(
                                "{} {}  持有 {} 份 @ {:.3}",
                                p.ts_code, p.name, p.buy_qty, p.buy_price
                            ))
                            .color(theme::TXT)
                            .size(14.0)
                            .strong(),
                        );
                        ui.add_space(4.0);
                        ui.label(
                            egui::RichText::new(format!(
                                "现价 {:.3}  盈亏 {:+.2}元 ({:+.2}%)  持有 {} 天",
                                p.latest_close, p.pnl, p.pnl_pct, p.hold_days
                            ))
                            .color(theme::TXT_DIM)
                            .size(12.0),
                        );
                        ui.add_space(4.0);
                        ui.colored_label(
                            if broke { theme::DOWN } else { theme::WARN },
                            egui::RichText::new(format!(
                                "止损线 {:.3} (距 {:.2}%)  止盈 {:.3} (距 {:.2}%)",
                                p.stop_loss, p.dist_stop_pct, p.target, p.dist_target_pct
                            ))
                            .size(13.0),
                        );
                    });
                }
            }

            ui.add_space(14.0);
            // 今日提醒红标
            section_title(ui, "今日待办提醒");
            if self.reminders.is_empty() {
                ui.label(egui::RichText::new("(无未读提醒)").color(theme::TXT_DIM));
            } else {
                let mut to_render: Vec<(i64, String, String, egui::Color32)> = Vec::new();
                for r in &self.reminders {
                    let color = match r.severity.as_str() {
                        "ALERT" => theme::DOWN,
                        "WARN" => theme::WARN,
                        _ => theme::ACCENT_TXT,
                    };
                    to_render.push((r.id, r.title.clone(), r.body.clone(), color));
                }
                for (id, title, body, color) in &to_render {
                    theme::card(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.colored_label(
                                *color,
                                egui::RichText::new(title).size(14.0).strong(),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let btn = egui::Button::new(
                                        egui::RichText::new("知道了").color(theme::ACCENT_TXT),
                                    );
                                    if ui.add(btn).clicked() {
                                        self.pending_ack = Some(*id);
                                    }
                                },
                            );
                        });
                        ui.add_space(4.0);
                        ui.label(
                            egui::RichText::new(body).color(theme::TXT_DIM).size(12.0),
                        );
                    });
                }
                if let Some(id) = self.pending_ack.take() {
                    if let Some(conn) = conn_lock(&self.db) {
                        let _ = crate::reminder::ack(&conn, id);
                    }
                    self.refresh();
                }
            }
        });
    }

    fn guard_panel(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            section_title(ui, "三关防线(下单前必过)");
            ui.label(
                egui::RichText::new("系统只卡关,不替你决策。最终由人在券商 App 执行。")
                    .color(theme::TXT_DIM)
                    .size(12.0),
            );

            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("标的").color(theme::TXT_DIM).size(12.0));
                egui::ComboBox::from_id_salt("guard_sym")
                    .selected_text(format!("{} {}", self.guard_sym, symbol_name(&self.guard_sym)))
                    .show_ui(ui, |ui| {
                        for s in &self.symbols {
                            ui.selectable_value(
                                &mut self.guard_sym,
                                s.to_string(),
                                format!("{} {}", s, symbol_name(s)),
                            );
                        }
                    });
                ui.label(egui::RichText::new("意图").color(theme::TXT_DIM).size(12.0));
                egui::ComboBox::from_id_salt("guard_intent")
                    .selected_text(self.guard_intent.clone())
                    .show_ui(ui, |ui| {
                        for it in ["BUY", "SELL", "ADD"] {
                            ui.selectable_value(&mut self.guard_intent, it.to_string(), it);
                        }
                    });
            });
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("价格").color(theme::TXT_DIM).size(12.0));
                ui.add(egui::TextEdit::singleline(&mut self.guard_price).desired_width(110.0));
                ui.add_space(8.0);
                ui.label(egui::RichText::new("份额").color(theme::TXT_DIM).size(12.0));
                ui.add(egui::TextEdit::singleline(&mut self.guard_qty).desired_width(110.0));
            });

            ui.add_space(8.0);
            let filled = [self.guard_c1.trim(), self.guard_c2.trim(), self.guard_c3.trim()]
                .iter()
                .filter(|s| !s.is_empty())
                .count();
            ui.label(
                egui::RichText::new(format!(
                    "第2关 反向举证(至少 2 条“现在不该操作”的理由,已填 {} 条)",
                    filled
                ))
                .color(theme::TXT_DIM)
                .size(12.0),
            );
            ui.text_edit_singleline(&mut self.guard_c1);
            ui.text_edit_singleline(&mut self.guard_c2);
            ui.text_edit_singleline(&mut self.guard_c3);

            ui.add_space(8.0);
            if ui.button("过三关  (Enter)").clicked() {
                self.run_guard();
            }

            if let Some(res) = &self.guard_result {
                ui.add_space(8.0);
                let color = if res.passed { theme::UP } else { theme::DOWN };
                theme::card(ui, |ui| {
                    ui.colored_label(
                        color,
                        egui::RichText::new(&res.msg).size(14.0).strong(),
                    );
                    if res.passed {
                        ui.add_space(6.0);
                        let btn = egui::Button::new(
                            egui::RichText::new("去录入成交").color(theme::ACCENT_TXT),
                        );
                        if ui.add(btn).clicked() {
                            self.page = Page::Trade;
                        }
                    }
                });
            }

            ui.add_space(14.0);
            section_title(ui, "近期防线记录");
            if let Some(conn) = conn_lock(&self.db) {
                if let Ok(views) = guard_rules_recent(&conn, &self.guard_sym) {
                    if views.is_empty() {
                        ui.label(egui::RichText::new("(暂无)").color(theme::TXT_DIM));
                    }
                    for v in views {
                        theme::card(ui, |ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "[{}] {} {} → {}",
                                    v.requested, v.intent, v.stage, v.action
                                ))
                                .color(theme::TXT)
                                .size(12.0),
                            );
                        });
                    }
                }
            }
        });
    }

    fn trade_panel(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            section_title(ui, "成交录入(人执行后回来记一笔)");
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("标的").color(theme::TXT_DIM).size(12.0));
                egui::ComboBox::from_id_salt("trade_sym")
                    .selected_text(format!("{} {}", self.trade_sym, symbol_name(&self.trade_sym)))
                    .show_ui(ui, |ui| {
                        for s in &self.symbols {
                            ui.selectable_value(
                                &mut self.trade_sym,
                                s.to_string(),
                                format!("{} {}", s, symbol_name(s)),
                            );
                        }
                    });
                ui.label(egui::RichText::new("方向").color(theme::TXT_DIM).size(12.0));
                egui::ComboBox::from_id_salt("trade_side")
                    .selected_text(self.trade_side.clone())
                    .show_ui(ui, |ui| {
                        for it in ["BUY", "SELL", "ADD"] {
                            ui.selectable_value(&mut self.trade_side, it.to_string(), it);
                        }
                    });
            });
            let txt = |ui: &mut egui::Ui, buf: &mut String, w: f32| {
                ui.add(egui::TextEdit::singleline(buf).desired_width(w))
            };
            let lbl = |ui: &mut egui::Ui, t: &str| {
                ui.label(egui::RichText::new(t).color(theme::TXT_DIM).size(12.0));
            };
            ui.horizontal(|ui| {
                lbl(ui, "价格");
                txt(ui, &mut self.trade_price, 110.0);
                ui.add_space(8.0);
                lbl(ui, "份额");
                txt(ui, &mut self.trade_qty, 110.0);
            });
            ui.horizontal(|ui| {
                lbl(ui, "手续费");
                txt(ui, &mut self.trade_fee, 110.0);
                ui.add_space(8.0);
                lbl(ui, "日期");
                txt(ui, &mut self.trade_date, 110.0);
                lbl(ui, "(空=今日)");
            });
            lbl(ui, "备注");
            ui.add(egui::TextEdit::singleline(&mut self.trade_note).desired_width(ui.available_width().min(520.0)));

            ui.add_space(8.0);
            let rec = egui::Button::new(
                egui::RichText::new("记录成交").color(theme::ACCENT_TXT).strong(),
            );
            if ui.add(rec).clicked() {
                self.submit_trade();
            }
            if let Some(msg) = &self.trade_msg {
                ui.add_space(6.0);
                let ok = !msg.starts_with('�');
                ui.colored_label(
                    if ok { theme::UP } else { theme::DOWN },
                    egui::RichText::new(msg).size(13.0),
                );
            }

            ui.add_space(12.0);
            section_title(ui, "最近成交");
            if let Some(conn) = conn_lock(&self.db) {
                if let Ok(rows) = ledger::recent_trades(&conn, 15) {
                    for t in rows {
                        theme::card(ui, |ui| {
                            let up = t.side == "BUY" || t.side == "ADD";
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} {} {} {} 份 @ {:.3} 费 {:.2}",
                                    t.trade_date, t.ts_code, t.side, t.qty, t.price, t.fee
                                ))
                                .color(if up { theme::UP } else { theme::DOWN })
                                .size(12.0),
                            );
                        });
                    }
                }
            }
        });
    }
}

/// 近 6 条防线记录(供桌面端展示)
fn guard_rules_recent(
    conn: &rusqlite::Connection,
    ts_code: &str,
) -> Result<Vec<GuardViewLite>, String> {
    let mut stmt = conn
        .prepare(
            "SELECT intent,stage,final_action,requested_at FROM guard_log \
             WHERE ts_code=? ORDER BY id DESC LIMIT 6",
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map([ts_code], |r| {
            Ok(GuardViewLite {
                intent: r.get(0)?,
                stage: r.get(1)?,
                action: r.get(2)?,
                requested: r.get(3)?,
            })
        })
        .map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for x in rows {
        out.push(x.map_err(|e| e.to_string())?);
    }
    Ok(out)
}

struct GuardViewLite {
    intent: String,
    stage: String,
    action: String,
    requested: String,
}

/// 破止损线(ALERT)时弹桌面通知
fn notify_reminders(reminders: &[ReminderRow]) {
    let alerts = reminders.iter().filter(|r| r.severity == "ALERT").count();
    if alerts > 0 {
        let _ = notify_rust::Notification::new()
            .appname("ETF 交易辅助 v8")
            .summary("防线提醒")
            .body(&format!(
                "有 {} 条紧急提醒(含止损施压),请打开应用查看",
                alerts
            ))
            .timeout(8000)
            .show();
    }
}

/// 双线走势图:close(蓝实线) + MA20(橙虚线),手写 painter 零额外依赖
fn draw_chart(ui: &mut egui::Ui, close: &[f64], ma: &[f64]) {
    if close.len() < 2 {
        ui.label(egui::RichText::new("(数据不足)").color(theme::TXT_DIM));
        return;
    }
    // 数值健壮性: 任一序列含非有限值(NaN/Inf, 可能源自脏数据)则直接提示, 避免坐标 NaN 致渲染异常
    if !close.iter().chain(ma.iter()).all(|v| v.is_finite()) {
        ui.label(egui::RichText::new("(数据异常:含非有限值)").color(theme::DOWN));
        return;
    }
    let w = ui.available_width().max(280.0);
    let h = (ui.available_width() * 0.22).clamp(150.0, 320.0);
    let (_id, rect): (egui::Id, egui::Rect) = ui.allocate_space(egui::vec2(w, h));

    let n = close.len();
    let mut all: Vec<f64> = close.to_vec();
    all.extend_from_slice(ma);
    let min = all.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = all.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let span = (max - min).max(1e-9);

    let x_at = |i: usize| rect.left() + rect.width() * (i as f32 / (n - 1) as f32);
    let y_at = |v: f64| rect.bottom() - rect.height() * ((v - min) / span) as f32;

    let painter = ui.painter();
    // 网格基线
    painter.line_segment(
        [egui::pos2(rect.left(), rect.bottom()), egui::pos2(rect.right(), rect.bottom())],
        egui::Stroke::new(0.5, theme::BORDER),
    );

    // MA20 橙线(与 close 蓝线区分)
    let ma_pts: Vec<egui::Pos2> = ma
        .iter()
        .enumerate()
        .map(|(i, &v)| egui::pos2(x_at(i), y_at(v)))
        .collect();
    painter.line(ma_pts, egui::Stroke::new(1.5, theme::WARN));
    // close 蓝实线
    let cl_pts: Vec<egui::Pos2> = close
        .iter()
        .enumerate()
        .map(|(i, &v)| egui::pos2(x_at(i), y_at(v)))
        .collect();
    painter.line(cl_pts.clone(), egui::Stroke::new(2.0, theme::ACCENT));

    // 当前价标注(末点)
    if let (Some(&last), Some(&last_ma)) = (close.last(), ma.last()) {
        let p = egui::pos2(x_at(n - 1), y_at(last));
        painter.circle_filled(p, 3.0, theme::ACCENT);
        painter.text(
            p + egui::vec2(-4.0, -16.0),
            egui::Align2::RIGHT_BOTTOM,
            format!("{:.3}", last),
            egui::FontId::new(12.0, egui::FontFamily::Proportional),
            theme::TXT,
        );
        let _ = last_ma;
    }

    // 图例
    ui.horizontal(|ui| {
        ui.colored_label(theme::ACCENT, "━ 收盘");
        ui.add_space(10.0);
        ui.colored_label(theme::WARN, "╌ MA20");
    });
}
