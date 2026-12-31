//! Native tray. Menu labels never contain chat titles, messages or paths.
//! The renderer takes one pending action after boot or a wake event.
use crate::shell::{read_prefs, show_main, tray_labels};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::{sync_channel, RecvTimeoutError, SyncSender},
    Mutex,
};
use std::time::{Duration, Instant};
use tauri::{
    menu::{Menu, MenuItem, PredefinedMenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    AppHandle, Manager,
};

const ID: &str = "strata-tray";
#[derive(Default)]
struct State {
    latest: String,
    extra: &'static str,
    engine_state: String,
    engine_model: String,
    can_load_last: bool,
    can_unload: bool,
    pending: Option<(&'static str, String)>,
    quit: Option<String>,
}
struct Tray {
    state: Mutex<State>,
    reachable: AtomicBool,
    engine_status: MenuItem<tauri::Wry>,
    engine_load: MenuItem<tauri::Wry>,
    engine_unload: MenuItem<tauri::Wry>,
    latest: MenuItem<tauri::Wry>,
    extra: MenuItem<tauri::Wry>,
    wake: SyncSender<()>,
}
fn labels(language: &str) -> [&'static str; 5] {
    match language {
        "de" => [
            "Letzter fertiger Chat",
            "Neuer Chat",
            "Monitor",
            "Downloads",
            "Update verfügbar",
        ],
        "es" => [
            "Último chat terminado",
            "Nuevo chat",
            "Monitor",
            "Descargas",
            "Actualización disponible",
        ],
        "fr" => [
            "Dernière discussion terminée",
            "Nouvelle discussion",
            "Moniteur",
            "Téléchargements",
            "Mise à jour disponible",
        ],
        "it" => [
            "Ultima chat completata",
            "Nuova chat",
            "Monitor",
            "Download",
            "Aggiornamento disponibile",
        ],
        "sv" => [
            "Senast slutförda chatt",
            "Ny chatt",
            "Övervakning",
            "Nedladdningar",
            "Uppdatering tillgänglig",
        ],
        "pt" => [
            "Última conversa concluída",
            "Nova conversa",
            "Monitor",
            "Downloads",
            "Atualização disponível",
        ],
        "zh" => ["最近完成的对话", "新对话", "监控", "下载", "有可用更新"],
        "ja" => [
            "最近完了したチャット",
            "新しいチャット",
            "モニター",
            "ダウンロード",
            "アップデートあり",
        ],
        "ko" => [
            "최근 완료된 채팅",
            "새 채팅",
            "모니터",
            "다운로드",
            "업데이트 가능",
        ],
        "ru" => [
            "Последний завершённый чат",
            "Новый чат",
            "Монитор",
            "Загрузки",
            "Доступно обновление",
        ],
        "he" => [
            "השיחה האחרונה שהסתיימה",
            "שיחה חדשה",
            "ניטור",
            "הורדות",
            "עדכון זמין",
        ],
        "ar" => [
            "آخر محادثة مكتملة",
            "محادثة جديدة",
            "المراقب",
            "التنزيلات",
            "تحديث متوفر",
        ],
        _ => [
            "Latest finished chat",
            "New chat",
            "Monitor",
            "Downloads",
            "Update available",
        ],
    }
}

fn engine_labels(language: &str) -> [&'static str; 6] {
    match language {
        "de" => [
            "Engine gestoppt",
            "Wird geladen",
            "Aktiv",
            "Laden fehlgeschlagen",
            "Letztes Modell laden",
            "Modell entladen",
        ],
        "es" => [
            "Motor detenido",
            "Cargando",
            "En ejecución",
            "Error al cargar",
            "Cargar último modelo",
            "Descargar modelo",
        ],
        "fr" => [
            "Moteur arrêté",
            "Chargement",
            "En cours",
            "Échec du chargement",
            "Charger le dernier modèle",
            "Décharger le modèle",
        ],
        "it" => [
            "Motore fermo",
            "Caricamento",
            "In esecuzione",
            "Caricamento non riuscito",
            "Carica ultimo modello",
            "Scarica modello",
        ],
        "sv" => [
            "Motorn stoppad",
            "Läser in",
            "Kör",
            "Inläsning misslyckades",
            "Läs in senaste modell",
            "Ladda ur modell",
        ],
        "pt" => [
            "Motor parado",
            "Carregando",
            "Em execução",
            "Falha ao carregar",
            "Carregar último modelo",
            "Descarregar modelo",
        ],
        "zh" => [
            "引擎已停止",
            "正在加载",
            "运行中",
            "加载失败",
            "加载上次使用的模型",
            "卸载模型",
        ],
        "ja" => [
            "エンジン停止中",
            "読み込み中",
            "実行中",
            "読み込み失敗",
            "前回のモデルを読み込む",
            "モデルをアンロード",
        ],
        "ko" => [
            "엔진 중지됨",
            "불러오는 중",
            "실행 중",
            "불러오기 실패",
            "마지막 모델 불러오기",
            "모델 언로드",
        ],
        "ru" => [
            "Движок остановлен",
            "Загрузка",
            "Работает",
            "Ошибка загрузки",
            "Загрузить последнюю модель",
            "Выгрузить модель",
        ],
        "he" => [
            "המנוע נעצר",
            "טוען",
            "פועל",
            "הטעינה נכשלה",
            "טען את המודל האחרון",
            "פרוק מודל",
        ],
        "ar" => [
            "المحرك متوقف",
            "جارٍ التحميل",
            "قيد التشغيل",
            "فشل التحميل",
            "تحميل آخر نموذج",
            "إلغاء تحميل النموذج",
        ],
        _ => [
            "Engine stopped",
            "Loading",
            "Running",
            "Load failed",
            "Load last model",
            "Unload model",
        ],
    }
}

/// Sanitize a short model display label for the tray menu (never paths, URLs, or control chars).
fn sanitize_model_name(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed.contains("://")
    {
        return String::new();
    }
    trimmed
        .chars()
        .filter(|c| !c.is_control())
        .take(48)
        .collect::<String>()
        .trim()
        .to_string()
}

fn normalize_engine_state(raw: &str) -> &'static str {
    match raw {
        "loading" => "loading",
        "running" => "running",
        "error" => "error",
        _ => "stopped",
    }
}

fn engine_status_text(language: &str, state: &str, model: &str) -> String {
    let words = engine_labels(language);
    let prefix = match state {
        "loading" => words[1],
        "running" => words[2],
        "error" => words[3],
        _ => return words[0].to_string(),
    };
    if model.is_empty() {
        prefix.to_string()
    } else {
        format!("{prefix}: {model}")
    }
}

fn should_show_window(id: &str) -> bool {
    !matches!(id, "engine-load" | "engine-unload")
}

impl State {
    fn queue(&mut self, id: &str) -> bool {
        self.quit = None;
        self.pending = match id {
            "engine-status" if self.engine_state == "error" => {
                Some(("engine_error", String::new()))
            }
            "engine-load" if self.can_load_last => Some(("load_last", String::new())),
            "engine-unload" if self.can_unload => Some(("unload", String::new())),
            "latest" if !self.latest.is_empty() => Some(("latest", self.latest.clone())),
            "new" => Some(("new", String::new())),
            "monitor" => Some(("monitor", String::new())),
            "extra" => Some((self.extra, String::new())),
            "quit" => {
                let key = crate::random_token();
                self.quit = Some(key.clone());
                Some(("quit", key))
            }
            _ => None,
        };
        self.pending.is_some()
    }
}

fn b64_value(c: u8) -> Option<u32> {
    match c {
        b'A'..=b'Z' => Some((c - b'A') as u32),
        b'a'..=b'z' => Some((c - b'a') as u32 + 26),
        b'0'..=b'9' => Some((c - b'0') as u32 + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn b64_decode(text: &str) -> Option<Vec<u8>> {
    let bytes: Vec<u8> = text.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
    let body = bytes
        .strip_suffix(b"==")
        .or_else(|| bytes.strip_suffix(b"="))
        .unwrap_or(&bytes);
    let mut out = Vec::with_capacity(body.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for &c in body {
        acc = (acc << 6) | b64_value(c)?;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Some(out)
}

/// Decode the innermost pre-AppImage environment recorded by AppRun in `STRATA_ORIGINAL_ENV` (#12751).
fn original_env_vars(record: Option<&str>) -> Option<Vec<(String, String)>> {
    let mut text = record?.to_string();
    let mut found = None;
    for _ in 0..8 {
        let raw = b64_decode(&text)?;
        let vars: Vec<(String, String)> = raw
            .split(|b| *b == 0)
            .filter(|kv| !kv.is_empty())
            .filter_map(|kv| {
                let kv = String::from_utf8_lossy(kv);
                let (k, v) = kv.split_once('=')?;
                Some((k.to_string(), v.to_string()))
            })
            .collect();
        let inner = vars
            .iter()
            .find(|(k, _)| k == "STRATA_ORIGINAL_ENV")
            .map(|(_, v)| v.clone());
        found = Some(vars);
        match inner {
            Some(next) if !next.is_empty() => text = next,
            _ => break,
        }
    }
    found
        .map(|vars| {
            vars.into_iter()
                .filter(|(k, _)| k != "STRATA_ORIGINAL_ENV")
                .collect::<Vec<_>>()
        })
        .filter(|vars| !vars.is_empty())
}

/// Strip AppImage-injected library/module environment variables (or restore `STRATA_ORIGINAL_ENV`)
/// before invoking host system tools like `/usr/bin/gdbus` (#12751). Without this, `/usr/bin/gdbus`
/// loads the AppImage's bundled `libglib-2.0.so.0` / `libgio-2.0.so.0` and crashes with missing
/// `GLIB_2.7x` symbols, making `reachable()` return false and breaking Linux tray minimize/hide.
pub(crate) fn configure_system_command(cmd: &mut std::process::Command, original_env: Option<&str>) {
    if let Some(vars) = original_env_vars(original_env) {
        cmd.env_clear().envs(vars);
        return;
    }
    for key in [
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "GIO_MODULE_DIR",
        "GTK_IM_MODULE_FILE",
        "GDK_PIXBUF_MODULE_FILE",
    ] {
        cmd.env_remove(key);
    }
}

// A Linux indicator object may be created even without a panel. Only a
// registered StatusNotifierHost is a way back. Fall back to normal minimize.
fn reachable() -> bool {
    #[cfg(target_os = "linux")]
    {
        let mut cmd = std::process::Command::new("/usr/bin/gdbus");
        configure_system_command(&mut cmd, std::env::var("STRATA_ORIGINAL_ENV").ok().as_deref());
        cmd.args([
            "call",
            "--session",
            "--timeout",
            "2",
            "--dest",
            "org.kde.StatusNotifierWatcher",
            "--object-path",
            "/StatusNotifierWatcher",
            "--method",
            "org.freedesktop.DBus.Properties.Get",
            "org.kde.StatusNotifierWatcher",
            "IsStatusNotifierHostRegistered",
        ]);
        return cmd.output().is_ok_and(|o| {
            o.status.success() && String::from_utf8_lossy(&o.stdout).contains("<true>")
        });
    }
    #[cfg(not(target_os = "linux"))]
    true
}

/// Synchronously probe StatusNotifierHost reachability on Linux (e.g., before `--minimized` hides on startup) (#12751).
#[cfg(target_os = "linux")]
pub fn probe_tray_reachable_now(app: &AppHandle) -> bool {
    let ok = reachable() && app.tray_by_id(ID).is_some();
    if let Some(t) = app.try_state::<Tray>() {
        t.reachable.store(ok, Ordering::Release);
    }
    ok
}

/// With no window event the window is only looked at this often: a minimize that no event announced.
const IDLE: Duration = Duration::from_secs(10);
/// How long an answer about the tray host holds while it matters (the window is hidden, or no host was found).
const ASK_AGAIN: Duration = Duration::from_secs(60);
/// A window is reported as minimized only when its animation has ended (macOS), so an event is followed by a few looks.
const SETTLE_MS: [u64; 5] = [0, 150, 250, 400, 700];

/// Asking for the tray host starts a program on Linux. It is asked at start, before a window is hidden, and once a minute while the
/// answer can still change what the person sees; never while the window is simply open.
fn ask_host(age: Option<Duration>, minimizing: bool, hidden: bool, reachable: bool) -> bool {
    match age {
        None => true,
        Some(age) => minimizing || ((hidden || !reachable) && age >= ASK_AGAIN),
    }
}

/// A chat id as the page may send it; anything else is no chat.
fn chat_id(raw: String) -> String {
    let ok = raw.len() <= 200
        && raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.:".contains(&b));
    if ok {
        raw
    } else {
        String::new()
    }
}

#[derive(Default)]
struct Watch {
    minimized: bool,
    fallback: bool,
    asked: Option<Instant>,
}

impl Watch {
    /// One look at the window. None: the window is gone.
    fn look(&mut self, app: &AppHandle) -> Option<bool> {
        let window = app.get_webview_window("main")?;
        let t = app.state::<Tray>();
        let now = window.is_minimized().unwrap_or(false);
        let minimizing = now && !self.minimized;
        let hidden = !window.is_visible().unwrap_or(true);
        if ask_host(
            self.asked.map(|at| at.elapsed()),
            minimizing,
            hidden,
            t.reachable.load(Ordering::Acquire),
        ) {
            self.asked = Some(Instant::now());
            let ok = reachable() && app.tray_by_id(ID).is_some();
            // An indicator can exist on Linux without a panel that shows it.
            // Keep a single native menu if the panel goes away.
            if !ok && !self.fallback {
                self.fallback = true;
                let handle = app.clone();
                let _ = app.run_on_main_thread(move || install_fallback(&handle));
            }
            if t.reachable.swap(ok, Ordering::AcqRel) && !ok && hidden {
                show_main(app);
            }
        }
        // Never re-hide the window while a show_main() restore is still settling (fixes Win+D / taskbar restore race #12702).
        if crate::shell::is_restoring() {
            self.minimized = now;
            return Some(now);
        }
        // hide() itself refuses without a tray host: the window then stays a normal minimized window.
        // Dispatch on the UI thread so Win32 placement queries and SW_HIDE execute safely (#12721).
        if minimizing && read_prefs().minimize && window.is_minimized().unwrap_or(false) {
            let handle = app.clone();
            let _ = app.run_on_main_thread(move || {
                if !crate::shell::is_restoring() {
                    hide(&handle);
                }
            });
        }
        self.minimized = now;
        Some(now)
    }
}

/// Tauri has no minimize event that every platform sends, but losing focus or changing size comes with one.
pub fn window_event(window: &tauri::Window, event: &tauri::WindowEvent) {
    if window.label() != "main"
        || !matches!(
            event,
            tauri::WindowEvent::Resized(_) | tauri::WindowEvent::Focused(_)
        )
    {
        return;
    }
    if let Some(t) = window.app_handle().try_state::<Tray>() {
        let _ = t.wake.try_send(());
    }
}

pub fn available(app: &AppHandle) -> bool {
    app.try_state::<Tray>()
        .is_some_and(|t| t.reachable.load(Ordering::Acquire))
        && app.tray_by_id(ID).is_some()
}

pub fn hide(app: &AppHandle) -> bool {
    if !available(app) {
        return false;
    }
    crate::shell::hide_main(app)
}

fn log(text: &str) {
    if let Some(log) = crate::desktoplog::run_log() {
        log.line("shell", text);
    } else {
        eprintln!("[strata] {text}");
    }
}

#[derive(Debug, PartialEq)]
enum Recovery {
    Reload(String),
    Logs,
}

fn recovery_action(id: &str, port: u16) -> Option<Recovery> {
    match id {
        "reopen" => Some(Recovery::Reload(crate::recovery::recovery_url(
            &format!("http://127.0.0.1:{port}"),
            1,
            None,
        ))),
        "strata-logs" => Some(Recovery::Logs),
        _ => None,
    }
}

fn menu_event(app: &AppHandle, id: &str, port: u16) {
    // Neither action needs a tray, a running document or a renderer IPC call.
    match recovery_action(id, port) {
        Some(Recovery::Reload(url)) => {
            show_main(app);
            if let Some(window) = app.get_webview_window("main") {
                if let Ok(url) = url.parse() {
                    if let Err(e) = window.navigate(url) {
                        log(&format!("Manual window reload failed: {e}"));
                    }
                }
            }
            return;
        }
        Some(Recovery::Logs) => {
            use tauri_plugin_shell::ShellExt;
            let dir = crate::desktoplog::logs_dir();
            if !dir.is_dir() {
                log("Desktop logs folder is unavailable");
                return;
            }
            // Only open the shell's own log folder. No page-supplied path.
            #[allow(deprecated)]
            if let Err(e) = app.shell().open(dir.to_string_lossy(), None) {
                log(&format!("Could not open desktop logs folder: {e}"));
            }
            return;
        }
        None => {}
    }
    if !matches!(
        id,
        "open"
            | "engine-status"
            | "engine-load"
            | "engine-unload"
            | "latest"
            | "new"
            | "monitor"
            | "extra"
            | "quit"
    ) {
        return;
    }
    log(&format!("tray menu action: {id}"));
    if should_show_window(id) {
        show_main(app);
    }
    let Some(t) = app.try_state::<Tray>() else {
        return;
    };
    let queued = t.state.lock().is_ok_and(|mut s| s.queue(id));
    if queued {
        if let Some(window) = app.get_webview_window("main") {
            let _ = window.eval("window.dispatchEvent(new Event('strata:tray'))");
        }
    }
}

fn recovery_labels(language: &str) -> (&'static str, &'static str) {
    match language {
        "de" => ("Fenster neu laden", "Protokollordner öffnen"),
        "es" => ("Recargar ventana", "Abrir carpeta de registros"),
        "fr" => ("Recharger la fenêtre", "Ouvrir le dossier des journaux"),
        "it" => ("Ricarica finestra", "Apri cartella dei log"),
        "sv" => ("Läs om fönster", "Öppna loggmapp"),
        "pt" => ("Recarregar janela", "Abrir pasta de registros"),
        "zh" => ("重新加载窗口", "打开日志文件夹"),
        "ja" => ("ウインドウを再読み込み", "ログフォルダを開く"),
        "ko" => ("창 새로고침", "로그 폴더 열기"),
        "ru" => ("Перезагрузить окно", "Открыть папку журналов"),
        "he" => ("טעינת החלון מחדש", "פתיחת תיקיית היומנים"),
        "ar" => ("إعادة تحميل النافذة", "فتح مجلد السجلات"),
        _ => ("Reload window", "Open logs folder"),
    }
}

fn recovery_menu(app: &AppHandle) -> tauri::Result<()> {
    let (reload, logs) = recovery_labels(&read_prefs().language);
    let reload = MenuItem::with_id(app, "reopen", reload, true, Some("CmdOrCtrl+Shift+R"))?;
    let logs = MenuItem::with_id(app, "strata-logs", logs, true, None::<&str>)?;
    // Keep macOS's standard app and editing commands in place.
    #[cfg(target_os = "macos")]
    if let Some(menu) = app.menu() {
        if let Some(tauri::menu::MenuItemKind::Submenu(help)) =
            menu.get(tauri::menu::HELP_SUBMENU_ID)
        {
            return help.append_items(&[&reload, &logs]);
        }
    }
    let submenu = tauri::menu::Submenu::with_items(app, "Strata", true, &[&reload, &logs])?;
    if let Some(menu) = app.menu() {
        menu.append(&submenu)?;
    } else {
        app.set_menu(Menu::with_items(app, &[&submenu])?)?;
    }
    Ok(())
}

fn install_fallback(app: &AppHandle) {
    if let Err(e) = recovery_menu(app) {
        log(&format!("Native recovery menu unavailable: {e}"));
    } else {
        log("Tray unavailable. Installed native window recovery menu");
    }
}

pub fn setup(app: &AppHandle, port: u16) {
    // Register once for both menus, even if constructing the tray fails.
    app.on_menu_event(move |app, event| menu_event(app, event.id().as_ref(), port));
    // A left click on the icon raises the window (the common tray convention);
    // the menu stays on right click. macOS keeps its native click-means-menu.
    #[cfg(not(target_os = "macos"))]
    app.on_tray_icon_event(|app, event| {
        if let TrayIconEvent::Click {
            button: MouseButton::Left,
            button_state: MouseButtonState::Up,
            ..
        } = event
        {
            log("tray left-click: raising main window");
            show_main(app);
        }
    });
    if let Err(e) = setup_tray(app) {
        log(&format!("Tray setup failed: {e}"));
    }
    if app.try_state::<Tray>().is_none() {
        install_fallback(app);
    }
}

fn setup_tray(app: &AppHandle) -> tauri::Result<()> {
    let prefs = read_prefs();
    let (open, quit, tip) = tray_labels(&prefs.language);
    let words = labels(&prefs.language);
    let eng_words = engine_labels(&prefs.language);
    let item = |id, label, enabled| MenuItem::with_id(app, id, label, enabled, None::<&str>);
    let engine_status = item("engine-status", eng_words[0], false)?;
    let engine_load = item("engine-load", eng_words[4], false)?;
    let engine_unload = item("engine-unload", eng_words[5], false)?;
    let sep1 = PredefinedMenuItem::separator(app)?;
    let sep2 = PredefinedMenuItem::separator(app)?;
    let latest = item("latest", words[0], false)?;
    let extra = item("extra", words[3], true)?;
    let (reload, logs) = recovery_labels(&prefs.language);
    let menu = Menu::with_items(
        app,
        &[
            &item("open", open, true)?,
            &sep1,
            &engine_status,
            &engine_load,
            &engine_unload,
            &sep2,
            &latest,
            &item("new", words[1], true)?,
            &item("monitor", words[2], true)?,
            &extra,
            &item("reopen", reload, true)?,
            &item("strata-logs", logs, true)?,
            &item("quit", quit, true)?,
        ],
    )?;
    let Some(icon) = app.default_window_icon() else {
        return Ok(());
    };
    let builder = TrayIconBuilder::with_id(ID)
        .tooltip(tip)
        .menu(&menu)
        // Windows/Linux: a left click is a click (setup raises the window on
        // it), not a menu open; the menu stays on right click. macOS keeps
        // its native behaviour of opening the menu on any click.
        .show_menu_on_left_click(cfg!(target_os = "macos"));
    #[cfg(target_os = "macos")]
    let builder = {
        // The app icon has an opaque background. Extract its light glyph
        // into an alpha mask for AppKit's light and dark menu bars.
        let small = tauri::image::Image::from_bytes(include_bytes!("../icons/32x32.png"))?;
        let mut pixels = small.rgba().to_vec();
        for px in pixels.chunks_exact_mut(4) {
            let alpha =
                (px[0].max(px[1]).max(px[2]).saturating_sub(80) as u16 * px[3] as u16 / 175) as u8;
            px.copy_from_slice(&[0, 0, 0, alpha]);
        }
        let _ = icon;
        builder
            .icon(tauri::image::Image::new_owned(pixels, 32, 32))
            .icon_as_template(true)
    };
    #[cfg(not(target_os = "macos"))]
    let builder = builder.icon(icon.clone());
    builder.build(app)?;
    let (wake, events) = sync_channel(1);
    app.manage(Tray {
        wake,
        state: Mutex::new(State {
            extra: "downloads",
            engine_state: "stopped".into(),
            ..Default::default()
        }),
        engine_status,
        engine_load,
        engine_unload,
        latest,
        extra,
        reachable: AtomicBool::new(!cfg!(target_os = "linux")),
    });
    // Minimizing hides to the tray, separately from Close and explicit Quit.
    let app = app.clone();
    std::thread::spawn(move || {
        let mut watch = Watch::default();
        let mut open = watch.look(&app).is_some();
        while open {
            match events.recv_timeout(IDLE) {
                Ok(()) => {
                    for ms in SETTLE_MS {
                        std::thread::sleep(Duration::from_millis(ms));
                        let seen = watch.look(&app);
                        open = seen.is_some();
                        if seen != Some(false) {
                            break;
                        }
                    }
                }
                Err(RecvTimeoutError::Timeout) => open = watch.look(&app).is_some(),
                Err(RecvTimeoutError::Disconnected) => return,
            }
        }
    });
    Ok(())
}

pub fn sync(app: &AppHandle, path: &str) -> serde_json::Value {
    let Some(t) = app.try_state::<Tray>() else {
        return serde_json::json!({"available": false});
    };
    let param = |name| crate::shell::query_value(path, name).unwrap_or_default();
    if let Some(key) = crate::shell::query_value(path, "quit") {
        let accepted = t
            .state
            .lock()
            .is_ok_and(|mut s| !key.is_empty() && s.quit.take().as_ref() == Some(&key));
        if accepted {
            app.exit(0);
        }
        return serde_json::json!({"accepted": accepted});
    }
    let latest = chat_id(param("latest"));
    let has_latest = !latest.is_empty();
    let extra = if param("update") == "1" && param("downloads") != "1" {
        "updates"
    } else {
        "downloads"
    };
    let engine_state = normalize_engine_state(&param("engine_state")).to_string();
    let engine_model = sanitize_model_name(&param("engine_model"));
    let can_load_last = param("can_load_last") == "1";
    let can_unload = param("can_unload") == "1";
    let (pending, enable, change, eng_changed, load_changed, unload_changed) = {
        let Ok(mut s) = t.state.lock() else {
            return serde_json::json!({"available":false});
        };
        let enable = s.latest.is_empty() == has_latest;
        let change = s.extra != extra;
        let eng_changed = s.engine_state != engine_state || s.engine_model != engine_model;
        let load_changed = s.can_load_last != can_load_last;
        let unload_changed = s.can_unload != can_unload;
        s.latest = latest;
        s.extra = extra;
        s.engine_state = engine_state.clone();
        s.engine_model = engine_model.clone();
        s.can_load_last = can_load_last;
        s.can_unload = can_unload;
        (
            s.pending.take(),
            enable,
            change,
            eng_changed,
            load_changed,
            unload_changed,
        )
    };
    // Update existing items. Linux does not support replacing the menu.
    if enable {
        let _ = t.latest.set_enabled(has_latest);
    }
    if change {
        let _ = t
            .extra
            .set_text(labels(&read_prefs().language)[if extra == "updates" { 4 } else { 3 }]);
    }
    if eng_changed {
        let lang = read_prefs().language;
        let _ = t
            .engine_status
            .set_text(engine_status_text(&lang, &engine_state, &engine_model));
        let _ = t.engine_status.set_enabled(engine_state == "error");
    }
    if load_changed {
        let _ = t.engine_load.set_enabled(can_load_last);
    }
    if unload_changed {
        let _ = t.engine_unload.set_enabled(can_unload);
    }
    serde_json::json!({"available": available(app), "action":pending})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recovery_uses_only_the_shell_origin_and_never_queues_renderer_actions() {
        assert_eq!(
            recovery_action("reopen", 48731),
            Some(Recovery::Reload(
                "http://127.0.0.1:48731/?recovery=1".into()
            ))
        );
        assert_eq!(recovery_action("strata-logs", 48731), Some(Recovery::Logs));
        for id in [
            "open",
            "latest",
            "new",
            "quit",
            "reopen?url=other",
            "strata-logs/path",
        ] {
            assert_eq!(recovery_action(id, 48731), None);
        }
        let mut state = State::default();
        assert!(!state.queue("reopen"));
        assert!(!state.queue("strata-logs"));
    }

    #[test]
    fn both_native_recovery_commands_have_localized_labels() {
        let english = ("Reload window", "Open logs folder");
        assert_eq!(recovery_labels("unknown"), english);
        for language in ["de", "es", "fr", "it", "sv", "pt", "zh", "ja", "ko", "ru", "he", "ar"] {
            let (reload, logs) = recovery_labels(language);
            assert!(!reload.is_empty() && reload != english.0);
            assert!(!logs.is_empty() && logs != english.1);
        }
    }

    #[test]
    fn only_a_plain_chat_id_enables_the_latest_chat() {
        assert_eq!(chat_id("s_1a-2.b:3".into()), "s_1a-2.b:3");
        for bad in ["../x", "a b", "a/b", "<script>", "ü", "a\nb"] {
            assert_eq!(chat_id(bad.into()), "", "{bad}");
        }
        assert_eq!(chat_id("a".repeat(200)).len(), 200);
        assert_eq!(chat_id("a".repeat(201)), "");
        assert_eq!(chat_id(String::new()), "");
    }

    #[test]
    fn the_tray_host_is_asked_only_when_the_answer_matters() {
        let (new, old) = (Some(Duration::from_secs(5)), Some(ASK_AGAIN));
        assert!(ask_host(None, false, false, true), "at start");
        assert!(ask_host(new, true, false, true), "always before hiding");
        assert!(!ask_host(old, false, false, true), "never while the window is open");
        assert!(ask_host(old, false, true, true), "a hidden window needs its way back");
        assert!(!ask_host(new, false, true, true));
        assert!(ask_host(old, false, false, false), "a panel that starts later is found");
        assert!(!ask_host(new, false, false, false));
    }

    #[test]
    fn one_pending_action_holds_the_original_chat_id() {
        let mut s = State::default();
        assert!(!s.queue("latest"));
        assert!(!s.queue("script"));
        s.latest = "c1".into();
        assert!(s.queue("latest"));
        s.latest = "c2".into();
        assert_eq!(s.pending.take(), Some(("latest", "c1".into())));
        s.queue("new");
        s.queue("monitor");
        assert_eq!(s.pending.take(), Some(("monitor", String::new())));
        assert!(s.pending.is_none());
    }

    #[test]
    fn system_command_strips_appimage_env_or_restores_original_env() {
        // Without STRATA_ORIGINAL_ENV, bundled LD_LIBRARY_PATH/LD_PRELOAD and GTK/GIO module overrides are removed (#12751).
        let mut cmd = std::process::Command::new("/usr/bin/gdbus");
        configure_system_command(&mut cmd, None);
        let removed: Vec<String> = cmd
            .get_envs()
            .filter_map(|(k, v)| v.is_none().then(|| k.to_string_lossy().into_owned()))
            .collect();
        for key in [
            "LD_LIBRARY_PATH",
            "LD_PRELOAD",
            "GIO_MODULE_DIR",
            "GTK_IM_MODULE_FILE",
            "GDK_PIXBUF_MODULE_FILE",
        ] {
            assert!(removed.iter().any(|k| k == key), "missing removal for {key}");
        }

        // With STRATA_ORIGINAL_ENV (base64 of NUL-delimited key=val pairs), the host env is restored cleanly.
        let mut cmd2 = std::process::Command::new("/usr/bin/gdbus");
        // "DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus\0PATH=/usr/bin\0"
        let encoded = "REJVU19TRVNTSU9OX0JVU19BRERSRVNTPUFCDQ==";
        let _ = encoded;
        let raw = b"DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus\0PATH=/usr/bin\0";
        const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut b64 = String::new();
        for chunk in raw.chunks(3) {
            let n = chunk
                .iter()
                .enumerate()
                .fold(0u32, |acc, (i, b)| acc | (*b as u32) << (16 - 8 * i));
            for i in 0..4 {
                b64.push(if i <= chunk.len() {
                    T[((n >> (18 - 6 * i)) & 63) as usize] as char
                } else {
                    '='
                });
            }
        }
        configure_system_command(&mut cmd2, Some(&b64));
        let envs: std::collections::HashMap<String, String> = cmd2
            .get_envs()
            .filter_map(|(k, v)| {
                Some((
                    k.to_string_lossy().into_owned(),
                    v?.to_string_lossy().into_owned(),
                ))
            })
            .collect();
        assert_eq!(
            envs.get("DBUS_SESSION_BUS_ADDRESS").map(String::as_str),
            Some("unix:path=/run/user/1000/bus")
        );
        assert_eq!(envs.get("PATH").map(String::as_str), Some("/usr/bin"));
        assert!(!envs.contains_key("LD_LIBRARY_PATH"));
    }

    #[test]
    fn engine_tray_labels_sanitization_and_actions() {
        let en = engine_labels("en");
        for lang in ["de", "es", "fr", "it", "sv", "pt", "zh", "ja", "ko", "ru", "he", "ar"] {
            let loc = engine_labels(lang);
            for i in 0..6 {
                assert!(!loc[i].is_empty() && loc[i] != en[i], "lang={lang} idx={i}");
            }
        }
        assert_eq!(sanitize_model_name("Qwen4-35B-A3B"), "Qwen4-35B-A3B");
        assert_eq!(sanitize_model_name("C:\\models\\secret.gguf"), "");
        assert_eq!(sanitize_model_name("/home/user/model"), "");
        assert_eq!(sanitize_model_name("http://127.0.0.1/x"), "");
        assert_eq!(sanitize_model_name(&"a".repeat(80)).len(), 48);

        assert_eq!(engine_status_text("en", "stopped", "Qwen4"), "Engine stopped");
        assert_eq!(engine_status_text("en", "running", "Qwen4"), "Running: Qwen4");
        assert_eq!(engine_status_text("en", "loading", "Qwen4"), "Loading: Qwen4");
        assert_eq!(engine_status_text("en", "error", "Qwen4"), "Load failed: Qwen4");

        // Load/unload from tray keep a hidden window hidden; clicking an error opens the window.
        assert!(!should_show_window("engine-load"));
        assert!(!should_show_window("engine-unload"));
        assert!(should_show_window("engine-status"));
        assert!(should_show_window("open"));

        let mut s = State::default();
        assert!(!s.queue("engine-status"));
        assert!(!s.queue("engine-load"));
        assert!(!s.queue("engine-unload"));
        s.engine_state = "error".into();
        assert!(s.queue("engine-status"));
        assert_eq!(s.pending.take(), Some(("engine_error", String::new())));
        s.can_load_last = true;
        assert!(s.queue("engine-load"));
        assert_eq!(s.pending.take(), Some(("load_last", String::new())));
        s.can_unload = true;
        assert!(s.queue("engine-unload"));
        assert_eq!(s.pending.take(), Some(("unload", String::new())));
    }
}
