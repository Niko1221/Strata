//! The shell's own choices and the two things the host asks of it besides updates (#3402, #3477).
//!
//! `<Strata data folder>/shell-prefs.json` is written by the App Host when the person changes a setting
//! (`app/host/server/shell-prefs.mjs`) and read here when Strata starts, before any page exists:
//!
//!   { "port": 0 | 1024..65535, "tray": false, "language": "en" }
//!
//! * `port`: the port the window's origin uses. 0 is the default, 47831. When the port is busy the shell takes a free one and tells the
//!   host (`STRATA_PORT_NOTICE=busy:<wanted>:<used>`, or `reserved:<wanted>:<used>` when nothing listens on it: the system keeps the port
//!   back, #7244), which shows the person a warning: the chats and settings of the page are kept per port, so a different port starts
//!   empty. The port taken is remembered in `shell-fallback-port.json` (written by the shell only) and used again at the next start while
//!   it is free, so the page keeps one origin.
//! * `tray`: closing the window hides it and keeps Strata running in the tray (Windows, macOS). The tray menu follows `language`.
//! * `/shell/notify` on the loopback bridge shows a desktop notification (an approval is waiting) whether the window is open or hidden.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::renderer_choice::WindowDrawing;

/// Physical pixel rectangle for window bounds validation and monitor work-area clamping (#12702, #12721, #12759, #12527).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// Persisted last-known-good normal window bounds and maximized state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavedGeometry {
    pub normal: WindowRect,
    pub maximized: bool,
}

/// Windows moves minimized (iconic) windows to (-32000, -32000) with tiny dimensions (~160x28 or 237x39),
/// and focus-loss races can produce 0x0 bounds (#12721, #12527). Reject anything at/below these thresholds.
pub const ICONIC_SENTINEL: i32 = -30_000;
pub const MIN_VALID_WIDTH: u32 = 300;
pub const MIN_VALID_HEIGHT: u32 = 200;
pub const MAX_VALID_EXTENT: u32 = 16_384;
pub const DEFAULT_WIDTH: u32 = 1440;
pub const DEFAULT_HEIGHT: u32 = 920;

/// True only when a window rectangle is a sane, on-screen-sized normal window (never iconic -32000, never 0x0, never 237x39).
pub fn is_valid_bounds(rect: WindowRect) -> bool {
    rect.x > ICONIC_SENTINEL
        && rect.y > ICONIC_SENTINEL
        && rect.width >= MIN_VALID_WIDTH
        && rect.height >= MIN_VALID_HEIGHT
        && rect.width <= MAX_VALID_EXTENT
        && rect.height <= MAX_VALID_EXTENT
}

fn intersection_area(a: WindowRect, b: WindowRect) -> i64 {
    let ax2 = a.x as i64 + a.width as i64;
    let ay2 = a.y as i64 + a.height as i64;
    let bx2 = b.x as i64 + b.width as i64;
    let by2 = b.y as i64 + b.height as i64;
    let w = (ax2.min(bx2) - (a.x as i64).max(b.x as i64)).max(0);
    let h = (ay2.min(by2) - (a.y as i64).max(b.y as i64)).max(0);
    w * h
}

fn center_distance_sq(a: WindowRect, b: WindowRect) -> i128 {
    let acx = a.x as i128 * 2 + a.width as i128;
    let acy = a.y as i128 * 2 + a.height as i128;
    let bcx = b.x as i128 * 2 + b.width as i128;
    let bcy = b.y as i128 * 2 + b.height as i128;
    let dx = acx - bcx;
    let dy = acy - bcy;
    dx * dx + dy * dy
}

/// Clamp a candidate window rectangle onto an active monitor's work area (#12702, #12721, #12759, #12527).
/// If `candidate` is missing or invalid (iconic -32000, 0x0, tiny), centers a default-sized window on the primary work area.
pub fn clamp_to_work_areas(candidate: Option<WindowRect>, work_areas: &[WindowRect]) -> WindowRect {
    let valid_areas: Vec<WindowRect> = work_areas
        .iter()
        .copied()
        .filter(|wa| wa.width > 0 && wa.height > 0)
        .collect();
    let valid_candidate = candidate.filter(|r| is_valid_bounds(*r));

    if valid_areas.is_empty() {
        return valid_candidate.unwrap_or(WindowRect {
            x: 80,
            y: 60,
            width: DEFAULT_WIDTH,
            height: DEFAULT_HEIGHT,
        });
    }

    let Some(rect) = valid_candidate else {
        let wa = valid_areas[0];
        let w = DEFAULT_WIDTH.min(wa.width).max(MIN_VALID_WIDTH.min(wa.width));
        let h = DEFAULT_HEIGHT.min(wa.height).max(MIN_VALID_HEIGHT.min(wa.height));
        let x = wa.x + ((wa.width as i32 - w as i32) / 2).max(0);
        let y = wa.y + ((wa.height as i32 - h as i32) / 2).max(0);
        return WindowRect { x, y, width: w, height: h };
    };

    // Pick the active monitor with the largest overlap; if off-screen (e.g. disconnected monitor), pick the nearest one.
    let wa = valid_areas
        .iter()
        .copied()
        .max_by(|a, b| {
            let oa = intersection_area(rect, *a);
            let ob = intersection_area(rect, *b);
            oa.cmp(&ob).then_with(|| center_distance_sq(rect, *b).cmp(&center_distance_sq(rect, *a)))
        })
        .unwrap_or(valid_areas[0]);

    let min_w = MIN_VALID_WIDTH.min(wa.width);
    let min_h = MIN_VALID_HEIGHT.min(wa.height);
    let w = rect.width.clamp(min_w, wa.width);
    let h = rect.height.clamp(min_h, wa.height);
    let max_x = wa.x + (wa.width as i32 - w as i32).max(0);
    let max_y = wa.y + (wa.height as i32 - h as i32).max(0);
    let x = rect.x.clamp(wa.x, max_x);
    let y = rect.y.clamp(wa.y, max_y);
    WindowRect { x, y, width: w, height: h }
}

pub fn geometry_path() -> PathBuf {
    crate::desktoplog::data_dir().join("window-geometry.json")
}

/// Parse persisted window geometry; returns `None` if corrupt or invalid (never loads iconic/0x0/tiny bounds).
pub fn parse_geometry(text: &str) -> Option<SavedGeometry> {
    let parsed: SavedGeometry = serde_json::from_str(text.trim_start_matches('\u{feff}')).ok()?;
    is_valid_bounds(parsed.normal).then_some(parsed)
}

/// Serialize window geometry only when its normal rectangle is strictly valid.
pub fn serialize_geometry(geom: &SavedGeometry) -> Option<String> {
    if !is_valid_bounds(geom.normal) {
        return None;
    }
    serde_json::to_string_pretty(geom).ok().map(|s| format!("{s}\n"))
}

pub fn read_geometry() -> Option<SavedGeometry> {
    std::fs::read_to_string(geometry_path()).ok().and_then(|t| parse_geometry(&t))
}

pub fn write_geometry(geom: &SavedGeometry) {
    let Some(text) = serialize_geometry(geom) else { return };
    let path = geometry_path();
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let tmp = path.with_extension(format!("json.tmp-{}", std::process::id()));
    if std::fs::write(&tmp, &text).is_ok() {
        if std::fs::rename(&tmp, &path).is_err() {
            let _ = std::fs::write(&path, &text);
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

static LAST_GOOD_GEOMETRY: Mutex<Option<SavedGeometry>> = Mutex::new(None);
static RESTORING_UNTIL: Mutex<Option<Instant>> = Mutex::new(None);
const RESTORE_GRACE: Duration = Duration::from_millis(1200);

/// Mark that the shell is actively restoring the main window so the tray watcher will not immediately re-hide it (#12702).
pub fn mark_restoring() {
    if let Ok(mut guard) = RESTORING_UNTIL.lock() {
        *guard = Some(Instant::now() + RESTORE_GRACE);
    }
}

/// True while a recent `show_main()` restore is still settling.
pub fn is_restoring() -> bool {
    RESTORING_UNTIL
        .lock()
        .ok()
        .and_then(|g| *g)
        .is_some_and(|until| Instant::now() < until)
}

pub fn remember_good_geometry(normal: WindowRect, maximized: bool, persist: bool) -> bool {
    if !is_valid_bounds(normal) {
        return false;
    }
    let next = SavedGeometry { normal, maximized };
    let changed = if let Ok(mut guard) = LAST_GOOD_GEOMETRY.lock() {
        if *guard == Some(next) {
            false
        } else {
            *guard = Some(next);
            true
        }
    } else {
        false
    };
    if changed && persist {
        write_geometry(&next);
    }
    changed
}

pub fn last_good_geometry() -> Option<SavedGeometry> {
    LAST_GOOD_GEOMETRY
        .lock()
        .ok()
        .and_then(|g| *g)
        .filter(|g| is_valid_bounds(g.normal))
        .or_else(read_geometry)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prefs {
    pub port: u16,
    pub tray: bool,
    pub minimize: bool,
    pub start_minimized: bool,
    pub language: String,
    pub window_drawing: WindowDrawing,
    pub window_drawing_fallback: bool,
}

impl Default for Prefs {
    fn default() -> Self {
        Prefs {
            port: 0,
            tray: false,
            minimize: true,
            start_minimized: false,
            language: "en".into(),
            window_drawing: WindowDrawing::Auto,
            window_drawing_fallback: false,
        }
    }
}

pub const LANGUAGES: [&str; 13] = ["en", "zh", "ja", "de", "fr", "es", "it", "sv", "ru", "pt", "ko", "he", "ar"];

pub fn prefs_path() -> PathBuf {
    let components = std::env::var_os("STRATA_COMPONENTS_DIR").map(PathBuf::from);
    prefs_path_for(components.as_deref(), &crate::desktoplog::data_dir())
}

// Keep the host's existing file beside relocated components, even with a separate desktop folder.
fn prefs_path_for(components: Option<&Path>, desktop: &Path) -> PathBuf {
    let dir = components
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.parent().unwrap_or(p))
        .unwrap_or(desktop);
    dir.join("shell-prefs.json")
}

/// The file's text as choices; anything missing or out of range is the default.
pub fn parse_prefs(text: &str) -> Prefs {
    let value: Value = serde_json::from_str(text.trim_start_matches('\u{feff}')).unwrap_or(Value::Null);
    let port = value.get("port").and_then(Value::as_u64).filter(|p| (1024..=65535).contains(p)).unwrap_or(0) as u16;
    let tray = value.get("tray").and_then(Value::as_bool).unwrap_or(false);
    let language = value
        .get("language")
        .and_then(Value::as_str)
        .filter(|l| LANGUAGES.contains(l))
        .unwrap_or("en")
        .to_string();
    let window_drawing = value
        .get("windowDrawing")
        .and_then(Value::as_str)
        .and_then(WindowDrawing::from_str_opt)
        .unwrap_or(WindowDrawing::Auto);
    let window_drawing_fallback = value
        .get("windowDrawingFallback")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let minimize = value.get("minimize").and_then(Value::as_bool).unwrap_or(true);
    let start_minimized = value.get("startMinimized").and_then(Value::as_bool).unwrap_or(false);
    Prefs { port, tray, minimize, start_minimized, language, window_drawing, window_drawing_fallback }
}

/// True when the person saved `startMinimized` or launched with `--minimized` / `--start-minimized` (#12318).
pub fn start_minimized_requested(args: &[String], prefs: &Prefs) -> bool {
    prefs.start_minimized || args.iter().skip(1).any(|a| a == "--minimized" || a == "--start-minimized")
}

pub fn read_prefs() -> Prefs {
    std::fs::read_to_string(prefs_path()).map(|t| parse_prefs(&t)).unwrap_or_default()
}

/// Update an existing `shell-prefs.json` document to switch `windowDrawing` to `"cpu"` and mark
/// `windowDrawingFallback: true` after an early GPU crash, preserving every other saved setting.
pub fn with_window_drawing_fallback(existing_json: &str) -> String {
    let mut obj = serde_json::from_str::<serde_json::Map<String, Value>>(existing_json.trim_start_matches('\u{feff}'))
        .unwrap_or_default();
    obj.insert("windowDrawing".into(), Value::String(WindowDrawing::Cpu.as_str().into()));
    obj.insert("windowDrawingFallback".into(), Value::Bool(true));
    format!(
        "{}\n",
        serde_json::to_string_pretty(&Value::Object(obj))
            .unwrap_or_else(|_| "{\"windowDrawing\":\"cpu\",\"windowDrawingFallback\":true}".into())
    )
}

/// Persist CPU window drawing after an early GPU crash (best effort, atomic temp+rename).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn persist_window_drawing_fallback() {
    let path = prefs_path();
    let existing = std::fs::read_to_string(&path).unwrap_or_default();
    let updated = with_window_drawing_fallback(&existing);
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let tmp = path.with_extension(format!("json.tmp-{}", std::process::id()));
    if std::fs::write(&tmp, &updated).is_ok() {
        if std::fs::rename(&tmp, &path).is_err() {
            let _ = std::fs::write(&path, &updated);
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

/// The port to ask for: the person's choice, else the app's usual one.
pub fn wanted_port(prefs: &Prefs, usual: u16) -> u16 {
    if prefs.port != 0 { prefs.port } else { usual }
}

/// The notice the host shows when the wanted port was taken.
pub fn busy_notice(wanted: u16, used: u16) -> String {
    format!("busy:{wanted}:{used}")
}

/// The notice when the wanted port could not be bound and NOTHING listens on it (#7244): Windows keeps blocks of ports for itself (WSL
/// mirrored networking, Hyper-V, Docker) and answers a bind there like a port that is in use, without listing the block anywhere.
pub fn reserved_notice(wanted: u16, used: u16) -> String {
    format!("reserved:{wanted}:{used}")
}

/// What stands on a port the app could not bind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Holder {
    /// A program answered a connection: it is in use.
    Program,
    /// The connection was refused: nobody listens, so the port is reserved by the system.
    Nobody,
    /// Neither (a timeout, a firewall): not told apart, the old wording is kept.
    Unknown,
}

/// The holder from what a connection attempt to the port gave: `None` = it connected, else the error kind.
pub fn holder_from(attempt: Option<std::io::ErrorKind>) -> Holder {
    match attempt {
        None => Holder::Program,
        Some(std::io::ErrorKind::ConnectionRefused) => Holder::Nobody,
        Some(_) => Holder::Unknown,
    }
}

/// One connection attempt to 127.0.0.1:port. A closed loopback port answers "refused" at once on Linux and macOS but only after the SYN retries on
/// Windows (about 2 s, measured on the owner PC: an 800 ms limit gave TimedOut), so the limit is 4 s; it is paid only when the wanted port could not be bound.
pub fn holder_of(port: u16) -> Holder {
    let address = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    holder_from(match std::net::TcpStream::connect_timeout(&address, std::time::Duration::from_millis(4000)) {
        Ok(_) => None,
        Err(e) => Some(e.kind()),
    })
}

/// `<data folder>/shell-fallback-port.json`: the port the app used the last time its wanted port could not be bound, so a computer where the usual
/// port is reserved keeps ONE port (the page's chats and settings belong to the port, #3402) instead of a new random one on every start (#7244).
/// The shell alone writes it, so it never meets the host's write of shell-prefs.json.
pub fn fallback_path() -> PathBuf {
    crate::desktoplog::data_dir().join("shell-fallback-port.json")
}

/// The remembered port for this wanted port: only one saved for the same wanted port, in range, and not the wanted port itself.
pub fn parse_fallback(text: &str, wanted: u16) -> Option<u16> {
    let value: Value = serde_json::from_str(text.trim_start_matches('\u{feff}')).ok()?;
    let saved_wanted = value.get("wanted").and_then(Value::as_u64)?;
    let port = value.get("port").and_then(Value::as_u64).filter(|p| (1024..=65535).contains(p))? as u16;
    (saved_wanted == wanted as u64 && port != wanted).then_some(port)
}

pub fn fallback_text(wanted: u16, port: u16) -> String {
    format!("{{\"wanted\":{wanted},\"port\":{port}}}\n")
}

pub fn read_fallback(wanted: u16) -> Option<u16> {
    std::fs::read_to_string(fallback_path()).ok().and_then(|t| parse_fallback(&t, wanted))
}

/// Best effort: a folder that cannot be written only means the next start picks again, as before.
pub fn write_fallback(wanted: u16, port: u16) {
    let path = fallback_path();
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let _ = std::fs::write(path, fallback_text(wanted, port));
}

/// `%41%20b` -> "A b" (a query value from the host). Bad escapes are kept as typed.
pub fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Some(v) = std::str::from_utf8(&bytes[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok()) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(if bytes[i] == b'+' { b' ' } else { bytes[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The value of `key` in the query of a request path (`/shell/notify?title=..&body=..`).
pub fn query_value(path: &str, key: &str) -> Option<String> {
    let query = path.split_once('?')?.1;
    query.split('&').find_map(|pair| {
        let (k, v) = pair.split_once('=')?;
        (k == key).then(|| percent_decode(v))
    })
}

/// A short single-line text for a notification: no control characters, bounded.
pub fn clean_text(text: &str, max: usize) -> String {
    text.chars().filter(|c| !c.is_control()).take(max).collect::<String>().trim().to_string()
}

/// The tray menu: (open, quit, tooltip), in the app's language.
pub fn tray_labels(language: &str) -> (&'static str, &'static str, &'static str) {
    match language {
        "zh" => ("打开 Strata", "退出 Strata", "Strata"),
        "ja" => ("Strata を開く", "Strata を終了", "Strata"),
        "de" => ("Strata öffnen", "Strata beenden", "Strata"),
        "fr" => ("Ouvrir Strata", "Quitter Strata", "Strata"),
        "es" => ("Abrir Strata", "Salir de Strata", "Strata"),
        "it" => ("Apri Strata", "Esci da Strata", "Strata"),
        "sv" => ("Öppna Strata", "Avsluta Strata", "Strata"),
        "ru" => ("Открыть Strata", "Выйти из Strata", "Strata"),
        "pt" => ("Abrir o Strata", "Sair do Strata", "Strata"),
        "ko" => ("Strata 열기", "Strata 종료", "Strata"),
        "he" => ("פתיחת Strata", "יציאה מ-Strata", "Strata"),
        "ar" => ("فتح Strata", "إنهاء Strata", "Strata"),
        _ => ("Open Strata", "Quit Strata", "Strata"),
    }
}

mod native {
    use super::{
        clamp_to_work_areas, is_valid_bounds, last_good_geometry, mark_restoring,
        remember_good_geometry, WindowRect,
    };
    use tauri::{AppHandle, Manager, PhysicalPosition, PhysicalSize, Position, Size};
    #[cfg(not(target_os = "linux"))]
    use tauri_plugin_notification::NotificationExt;

    fn log(text: &str) {
        if let Some(log) = crate::desktoplog::run_log() {
            log.line("shell", text);
        }
    }

    fn monitor_work_areas(window: &tauri::WebviewWindow) -> Vec<WindowRect> {
        let Ok(monitors) = window.available_monitors() else {
            return Vec::new();
        };
        let primary = window.primary_monitor().ok().flatten();
        let primary_pos = primary.as_ref().map(|m| *m.position());
        let mut areas: Vec<WindowRect> = Vec::with_capacity(monitors.len());
        for m in monitors {
            let wa = m.work_area();
            let rect = WindowRect {
                x: wa.position.x,
                y: wa.position.y,
                width: wa.size.width,
                height: wa.size.height,
            };
            if primary_pos == Some(*m.position()) {
                areas.insert(0, rect);
            } else {
                areas.push(rect);
            }
        }
        areas
    }

    fn current_outer_rect(window: &tauri::WebviewWindow) -> Option<WindowRect> {
        #[cfg(windows)]
        {
            if let Some(r) = win32_window_rect(window) {
                return Some(r);
            }
        }
        let pos = window.outer_position().ok()?;
        let size = window.outer_size().ok()?;
        Some(WindowRect {
            x: pos.x,
            y: pos.y,
            width: size.width,
            height: size.height,
        })
    }

    #[cfg(windows)]
    fn win32_hwnd(window: &tauri::WebviewWindow) -> Option<windows::Win32::Foundation::HWND> {
        let raw = window.hwnd().ok()?;
        Some(windows::Win32::Foundation::HWND(raw.0))
    }

    #[cfg(windows)]
    fn win32_window_rect(window: &tauri::WebviewWindow) -> Option<WindowRect> {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::UI::WindowsAndMessaging::GetWindowRect;
        let hwnd = win32_hwnd(window)?;
        let mut rect = RECT::default();
        unsafe {
            GetWindowRect(hwnd, &mut rect).ok()?;
        }
        Some(WindowRect {
            x: rect.left,
            y: rect.top,
            width: (rect.right - rect.left).max(0) as u32,
            height: (rect.bottom - rect.top).max(0) as u32,
        })
    }

    #[cfg(windows)]
    fn win32_is_iconic(window: &tauri::WebviewWindow) -> bool {
        use windows::Win32::UI::WindowsAndMessaging::IsIconic;
        win32_hwnd(window).is_some_and(|hwnd| unsafe { IsIconic(hwnd).as_bool() })
    }

    #[cfg(windows)]
    fn win32_normal_placement(window: &tauri::WebviewWindow) -> Option<(WindowRect, bool)> {
        use windows::Win32::UI::WindowsAndMessaging::{
            GetWindowPlacement, IsZoomed, SW_SHOWMAXIMIZED, WINDOWPLACEMENT, WPF_RESTORETOMAXIMIZED,
        };
        let hwnd = win32_hwnd(window)?;
        let mut wp = WINDOWPLACEMENT {
            length: std::mem::size_of::<WINDOWPLACEMENT>() as u32,
            ..Default::default()
        };
        unsafe {
            GetWindowPlacement(hwnd, &mut wp).ok()?;
            let rc = wp.rcNormalPosition;
            let rect = WindowRect {
                x: rc.left,
                y: rc.top,
                width: (rc.right - rc.left).max(0) as u32,
                height: (rc.bottom - rc.top).max(0) as u32,
            };
            let maximized = IsZoomed(hwnd).as_bool()
                || wp.showCmd == SW_SHOWMAXIMIZED.0 as u32
                || (wp.flags.0 & WPF_RESTORETOMAXIMIZED.0) != 0;
            Some((rect, maximized))
        }
    }

    #[cfg(windows)]
    fn set_webview_memory_low(window: &tauri::WebviewWindow, low: bool) {
        use webview2_com::Microsoft::Web::WebView2::Win32::{
            ICoreWebView2_19, COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL_LOW,
            COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL_NORMAL,
        };
        use windows_core::Interface;
        let level = if low {
            COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL_LOW
        } else {
            COREWEBVIEW2_MEMORY_USAGE_TARGET_LEVEL_NORMAL
        };
        let _ = window.with_webview(move |platform| unsafe {
            if let Ok(core) = platform.controller().CoreWebView2() {
                if let Ok(core19) = core.cast::<ICoreWebView2_19>() {
                    let _ = core19.SetMemoryUsageTargetLevel(level);
                }
            }
        });
    }

    fn capture_valid_geometry(window: &tauri::WebviewWindow, persist: bool) {
        let minimized = window.is_minimized().unwrap_or(false);
        #[cfg(windows)]
        let minimized = minimized || win32_is_iconic(window);
        if minimized {
            // Even when already iconic (e.g. Win+D triggered minimize before hide), Win32's rcNormalPosition
            // still holds the pre-minimize rect before SW_HIDE/SW_SHOW can corrupt it (#12721).
            #[cfg(windows)]
            if let Some((normal, maximized)) = win32_normal_placement(window) {
                if is_valid_bounds(normal) {
                    remember_good_geometry(normal, maximized, persist);
                }
            }
            return;
        }
        let maximized = window.is_maximized().unwrap_or(false);
        if maximized {
            #[cfg(windows)]
            if let Some((normal, _)) = win32_normal_placement(window) {
                if is_valid_bounds(normal) {
                    remember_good_geometry(normal, true, persist);
                    return;
                }
            }
            if let Some(prev) = last_good_geometry() {
                remember_good_geometry(prev.normal, true, persist);
            }
            return;
        }
        if let Some(cur) = current_outer_rect(window) {
            if is_valid_bounds(cur) {
                remember_good_geometry(cur, false, persist);
            }
        }
    }

    /// Repair a visible non-minimized window whose bounds were corrupted to (-32000,-32000,237x39) or 0x0.
    fn apply_clamped_bounds(window: &tauri::WebviewWindow, target: WindowRect, maximized: bool) {
        #[cfg(windows)]
        if let Some(hwnd) = win32_hwnd(window) {
            use windows::Win32::Foundation::RECT;
            use windows::Win32::UI::WindowsAndMessaging::{
                GetWindowPlacement, SetWindowPlacement, SetWindowPos, ShowWindow, HWND_TOP,
                SWP_NOOWNERZORDER, SWP_SHOWWINDOW, SW_RESTORE, SW_SHOWMAXIMIZED, SW_SHOWNORMAL,
                WINDOWPLACEMENT, WINDOWPLACEMENT_FLAGS, WPF_RESTORETOMAXIMIZED,
            };
            unsafe {
                let mut wp = WINDOWPLACEMENT {
                    length: std::mem::size_of::<WINDOWPLACEMENT>() as u32,
                    ..Default::default()
                };
                let _ = GetWindowPlacement(hwnd, &mut wp);
                wp.length = std::mem::size_of::<WINDOWPLACEMENT>() as u32;
                wp.rcNormalPosition = RECT {
                    left: target.x,
                    top: target.y,
                    right: target.x + target.width as i32,
                    bottom: target.y + target.height as i32,
                };
                wp.flags = if maximized {
                    WPF_RESTORETOMAXIMIZED
                } else {
                    WINDOWPLACEMENT_FLAGS(0)
                };
                wp.showCmd = if maximized {
                    SW_SHOWMAXIMIZED.0 as u32
                } else {
                    SW_SHOWNORMAL.0 as u32
                };
                let _ = SetWindowPlacement(hwnd, &wp);
                let _ = ShowWindow(hwnd, if maximized { SW_SHOWMAXIMIZED } else { SW_RESTORE });
                if !maximized {
                    let _ = SetWindowPos(
                        hwnd,
                        Some(HWND_TOP),
                        target.x,
                        target.y,
                        target.width as i32,
                        target.height as i32,
                        SWP_SHOWWINDOW | SWP_NOOWNERZORDER,
                    );
                }
            }
            return;
        }

        let _ = window.set_position(Position::Physical(PhysicalPosition::new(target.x, target.y)));
        let _ = window.set_size(Size::Physical(PhysicalSize::new(target.width, target.height)));
        if maximized {
            let _ = window.maximize();
        }
    }

    /// Capture valid bounds immediately before an explicit minimize click (custom titlebar) (#12721).
    pub fn capture_before_minimize(window: &tauri::WebviewWindow) {
        capture_valid_geometry(window, true);
    }

    /// Initialize geometry tracking on startup and restore valid saved bounds clamped onto active monitors.
    pub fn init_window_geometry(window: &tauri::WebviewWindow, start_minimized: bool) {
        let areas = monitor_work_areas(window);
        if let Some(saved) = last_good_geometry() {
            let target = clamp_to_work_areas(Some(saved.normal), &areas);
            remember_good_geometry(target, saved.maximized, false);
            if !start_minimized {
                let _ = window.set_position(Position::Physical(PhysicalPosition::new(target.x, target.y)));
                let _ = window.set_size(Size::Physical(PhysicalSize::new(target.width, target.height)));
                if saved.maximized {
                    let _ = window.maximize();
                }
            }
            return;
        }
        capture_valid_geometry(window, false);
    }

    /// Called on main window Moved / Resized / Focused(true): records valid normal bounds and immediately
    /// repairs corrupted off-screen (-32000,-32000) or 0x0/tiny bounds after Win+D, focus loss, or taskbar restore.
    pub fn on_window_geometry_event(window: &tauri::Window) {
        if window.label() != "main" {
            return;
        }
        let Some(webview) = window.app_handle().get_webview_window("main") else {
            return;
        };
        let visible = webview.is_visible().unwrap_or(false);
        let minimized = webview.is_minimized().unwrap_or(false);
        #[cfg(windows)]
        let minimized = minimized || win32_is_iconic(&webview);
        if !visible || minimized {
            return;
        }
        if let Some(cur) = current_outer_rect(&webview) {
            if !is_valid_bounds(cur) {
                let saved = last_good_geometry();
                let areas = monitor_work_areas(&webview);
                let target = clamp_to_work_areas(saved.map(|s| s.normal), &areas);
                let was_max = saved.is_some_and(|s| s.maximized);
                log(&format!(
                    "window geometry repair: corrupted ({}, {}, {}x{}) -> ({}, {}, {}x{}) maximized={}",
                    cur.x, cur.y, cur.width, cur.height, target.x, target.y, target.width, target.height, was_max
                ));
                mark_restoring();
                apply_clamped_bounds(&webview, target, was_max);
                remember_good_geometry(target, was_max, true);
                return;
            }
        }
        capture_valid_geometry(&webview, true);
    }

    fn restore_main_window(window: &tauri::WebviewWindow) {
        mark_restoring();
        #[cfg(windows)]
        set_webview_memory_low(window, false);

        let areas = monitor_work_areas(window);
        let saved = last_good_geometry();
        let current = current_outer_rect(window).filter(|r| is_valid_bounds(*r));
        let candidate = saved.map(|s| s.normal).or(current);
        let target = clamp_to_work_areas(candidate, &areas);
        let was_max = saved.is_some_and(|s| s.maximized) || window.is_maximized().unwrap_or(false);

        // Repair placement/bounds BEFORE unminimize+show so Windows never commits (-32000,-32000,237x39)
        // or 0x0 to rcNormalPosition (#12721, #12702, #12527, #12759).
        #[cfg(windows)]
        apply_clamped_bounds(window, target, was_max);

        // On Windows, calling unminimize() (SW_RESTORE) on an already-maximized window un-maximizes it;
        // only call unminimize() when the window is still iconic (or on non-Windows).
        #[cfg(windows)]
        let unmin_res = if win32_is_iconic(window) {
            window.unminimize()
        } else {
            Ok(())
        };
        #[cfg(not(windows))]
        let unmin_res = window.unminimize();
        let show_res = window.show();

        #[cfg(not(windows))]
        {
            if current_outer_rect(window).is_none_or(|r| !is_valid_bounds(r)) {
                apply_clamped_bounds(window, target, was_max);
            }
        }

        #[cfg(windows)]
        {
            use windows::Win32::UI::WindowsAndMessaging::{
                BringWindowToTop, SetForegroundWindow, SetWindowPos, HWND_TOP, SWP_NOOWNERZORDER,
                SWP_SHOWWINDOW,
            };
            if let Some(hwnd) = win32_hwnd(window) {
                if was_max {
                    if !window.is_maximized().unwrap_or(false) {
                        let _ = window.maximize();
                    }
                } else if let Some(after) = win32_window_rect(window) {
                    if !is_valid_bounds(after) {
                        unsafe {
                            let _ = SetWindowPos(
                                hwnd,
                                Some(HWND_TOP),
                                target.x,
                                target.y,
                                target.width as i32,
                                target.height as i32,
                                SWP_SHOWWINDOW | SWP_NOOWNERZORDER,
                            );
                        }
                    }
                }
                unsafe {
                    let _ = BringWindowToTop(hwnd);
                    let _ = SetForegroundWindow(hwnd);
                }
            }
        }

        let focus_res = window.set_focus();
        remember_good_geometry(target, was_max, true);
        let after = current_outer_rect(window);
        log(&format!(
            "show_main: target=({},{},{}x{}) max={} after={:?} unminimize={:?} show={:?} focus={:?}",
            target.x,
            target.y,
            target.width,
            target.height,
            was_max,
            after.map(|r| (r.x, r.y, r.width, r.height)),
            unmin_res.is_ok(),
            show_res.is_ok(),
            focus_res.is_ok(),
        ));
    }

    pub fn show_main(app: &AppHandle) {
        mark_restoring();
        let handle = app.clone();
        if let Err(e) = app.run_on_main_thread(move || {
            if let Some(window) = handle.get_webview_window("main") {
                restore_main_window(&window);
            } else {
                log("show_main: main window not found");
            }
        }) {
            log(&format!("show_main: failed to schedule on UI thread: {e}"));
        }
    }

    pub fn hide_main(app: &AppHandle) -> bool {
        let Some(window) = app.get_webview_window("main") else { return false; };
        // Capture valid normal bounds BEFORE hiding (including rcNormalPosition if already iconic) (#12721).
        capture_valid_geometry(&window, true);
        if window.hide().is_err() { return false; }
        #[cfg(windows)]
        set_webview_memory_low(&window, true);
        true
    }

    /// Apply start-minimized on launch (#12318, #12751): on Linux wait for the initial tray probe so
    /// tray-host detection succeeds before deciding whether to hide to tray or minimize to taskbar.
    pub fn apply_start_minimized(app: &AppHandle, minimize_to_tray: bool) {
        #[cfg(target_os = "linux")]
        if minimize_to_tray {
            crate::tray::probe_tray_reachable_now(app);
        }
        if minimize_to_tray && crate::tray::hide(app) {
            return;
        }
        if let Some(window) = app.get_webview_window("main") {
            let _ = window.show();
            let _ = window.minimize();
        }
    }

    #[cfg(not(target_os = "linux"))]
    /// Show a desktop notification; a hidden or minimised window also asks for attention (the taskbar button flashes).
    pub fn notify(app: &AppHandle, title: &str, body: &str) -> bool {
        if title.is_empty() {
            return false;
        }
        if let Some(window) = app.get_webview_window("main") {
            let hidden = !window.is_visible().unwrap_or(true) || window.is_minimized().unwrap_or(false);
            if hidden {
                let _ = window.request_user_attention(Some(tauri::UserAttentionType::Informational));
            }
        }
        app.notification().builder().title(title).body(body).show().is_ok()
    }
}

#[cfg(not(target_os = "linux"))]
pub use native::notify;
pub use native::{apply_start_minimized, capture_before_minimize, hide_main, init_window_geometry, on_window_geometry_event, show_main};

/// Pure formatting helpers for OS login autostart entries (tested without touching the host machine).
pub fn windows_autostart_args(exe: &str, enabled: bool) -> Vec<String> {
    if enabled {
        vec![
            "add".into(),
            r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run".into(),
            "/v".into(),
            "Strata".into(),
            "/t".into(),
            "REG_SZ".into(),
            "/d".into(),
            format!("\"{exe}\""),
            "/f".into(),
        ]
    } else {
        vec![
            "delete".into(),
            r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run".into(),
            "/v".into(),
            "Strata".into(),
            "/f".into(),
        ]
    }
}

pub fn macos_launchagent_plist(exe: &str) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n<plist version=\"1.0\">\n<dict>\n  <key>Label</key><string>io.strata.desktop</string>\n  <key>ProgramArguments</key><array><string>{exe}</string></array>\n  <key>RunAtLoad</key><true/>\n</dict>\n</plist>\n"
    )
}

pub fn linux_desktop_entry(exe: &str) -> String {
    format!("[Desktop Entry]\nType=Application\nName=Strata\nExec=\"{exe}\"\nX-GNOME-Autostart-enabled=true\n")
}

/// Resolve the persistent executable path for login autostart (#12754).
/// On a mounted Linux AppImage, `current_exe()` points inside `/tmp/.mount_...` which vanishes on exit;
/// prefer the persistent `$APPIMAGE` path whenever it is set.
pub fn autostart_executable_path(appimage_env: Option<&str>, current_exe: &Path) -> String {
    if let Some(image) = appimage_env.map(str::trim).filter(|s| !s.is_empty()) {
        return image.to_string();
    }
    current_exe.to_string_lossy().into_owned()
}

/// Register or unregister Strata to start when the user logs in.
pub fn apply_autostart(enabled: bool) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    #[cfg(target_os = "linux")]
    let exe_str = autostart_executable_path(std::env::var("APPIMAGE").ok().as_deref(), &exe);
    #[cfg(not(target_os = "linux"))]
    let exe_str = exe.to_string_lossy().into_owned();
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let args = windows_autostart_args(&exe_str, enabled);
        let status = std::process::Command::new("reg.exe")
            .args(&args)
            .creation_flags(CREATE_NO_WINDOW)
            .status()
            .map_err(|e| e.to_string())?;
        // Deleting an absent Run entry returns exit code 1 on Windows; treat unregister as idempotent.
        if !status.success() && enabled {
            return Err(format!("reg.exe exited with {}", status));
        }
        Ok(())
    }
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var_os("HOME").ok_or_else(|| "HOME is not set".to_string())?;
        let path = PathBuf::from(home).join("Library/LaunchAgents/io.strata.desktop.plist");
        if enabled {
            if let Some(dir) = path.parent() { std::fs::create_dir_all(dir).map_err(|e| e.to_string())?; }
            std::fs::write(&path, macos_launchagent_plist(&exe_str)).map_err(|e| e.to_string())
        } else {
            let _ = std::fs::remove_file(&path);
            Ok(())
        }
    }
    #[cfg(target_os = "linux")]
    {
        let base = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
            .ok_or_else(|| "HOME is not set".to_string())?;
        let path = base.join("autostart/strata.desktop");
        if enabled {
            if let Some(dir) = path.parent() { std::fs::create_dir_all(dir).map_err(|e| e.to_string())?; }
            std::fs::write(&path, linux_desktop_entry(&exe_str)).map_err(|e| e.to_string())
        } else {
            let _ = std::fs::remove_file(&path);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shell_prefs_follow_the_host_components_parent() {
        let desktop = Path::new("desktop");
        let relocated = Path::new("custom/components/");
        assert_eq!(prefs_path_for(Some(relocated), desktop), Path::new("custom/shell-prefs.json"));
        for components in [None, Some(Path::new(""))] {
            assert_eq!(prefs_path_for(components, desktop), desktop.join("shell-prefs.json"));
        }
    }

    #[test]
    fn the_file_gives_choices_and_anything_wrong_is_the_default() {
        assert_eq!(parse_prefs(""), Prefs::default());
        assert_eq!(parse_prefs("{ not json"), Prefs::default());
        let p = parse_prefs(r#"{"port":47900,"tray":true,"language":"de"}"#);
        assert_eq!((p.port, p.tray, p.language.as_str()), (47900, true, "de"));
        assert_eq!(parse_prefs("\u{feff}{\"port\":47900}").port, 47900);
        assert_eq!(parse_prefs(r#"{"port":80}"#).port, 0, "a port below 1024 is not used");
        assert_eq!(parse_prefs(r#"{"port":70000}"#).port, 0);
        assert_eq!(parse_prefs(r#"{"port":"47831"}"#).port, 0, "a text is not a number");
        assert_eq!(parse_prefs(r#"{"tray":"yes","language":"xx"}"#), Prefs::default());
        let g = parse_prefs(r#"{"windowDrawing":"gpu","windowDrawingFallback":false}"#);
        assert_eq!(g.window_drawing, WindowDrawing::Gpu);
        assert!(!g.window_drawing_fallback);
        let c = parse_prefs(r#"{"windowDrawing":"cpu","windowDrawingFallback":true}"#);
        assert_eq!(c.window_drawing, WindowDrawing::Cpu);
        assert!(c.window_drawing_fallback);
        assert_eq!(parse_prefs(r#"{"windowDrawing":"invalid"}"#).window_drawing, WindowDrawing::Auto);
        assert!(!parse_prefs("{}").start_minimized);
        assert!(parse_prefs(r#"{"startMinimized":true}"#).start_minimized);
        assert!(start_minimized_requested(&["strata".into(), "--minimized".into()], &Prefs::default()));
        assert!(start_minimized_requested(&["strata".into(), "--start-minimized".into()], &Prefs::default()));
        assert!(start_minimized_requested(&["strata".into()], &Prefs { start_minimized: true, ..Prefs::default() }));
        assert!(!start_minimized_requested(&["strata".into()], &Prefs::default()));
    }

    #[test]
    fn window_drawing_fallback_preserves_other_shell_prefs() {
        let updated = with_window_drawing_fallback(r#"{"port":47900,"tray":true,"language":"de","autoStart":true}"#);
        let parsed = parse_prefs(&updated);
        assert_eq!(parsed.port, 47900);
        assert!(parsed.tray);
        assert_eq!(parsed.language, "de");
        assert_eq!(parsed.window_drawing, WindowDrawing::Cpu);
        assert!(parsed.window_drawing_fallback);
        let raw: Value = serde_json::from_str(&updated).unwrap();
        assert_eq!(raw.get("autoStart").and_then(Value::as_bool), Some(true));
        let from_empty = parse_prefs(&with_window_drawing_fallback(""));
        assert_eq!(from_empty.window_drawing, WindowDrawing::Cpu);
        assert!(from_empty.window_drawing_fallback);
    }

    #[test]
    fn the_wanted_port_is_the_choice_or_the_usual_one() {
        assert_eq!(wanted_port(&Prefs::default(), 47831), 47831);
        assert_eq!(wanted_port(&Prefs { port: 47900, ..Prefs::default() }, 47831), 47900);
        assert_eq!(busy_notice(47831, 51234), "busy:47831:51234");
    }

    #[test]
    fn a_reserved_port_is_told_from_a_busy_one_by_what_a_connection_gives() {
        use std::io::ErrorKind;
        assert_eq!(reserved_notice(47831, 30159), "reserved:47831:30159");
        assert_eq!(holder_from(None), Holder::Program, "somebody answered: in use");
        assert_eq!(holder_from(Some(ErrorKind::ConnectionRefused)), Holder::Nobody, "nobody listens: the system keeps the port back");
        assert_eq!(holder_from(Some(ErrorKind::TimedOut)), Holder::Unknown, "a firewall that drops is not told apart");
        assert_eq!(holder_from(Some(ErrorKind::PermissionDenied)), Holder::Unknown);
    }

    #[test]
    fn a_listening_port_is_a_program_and_a_closed_one_is_nobody() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let open = listener.local_addr().unwrap().port();
        assert_eq!(holder_of(open), Holder::Program);
        drop(listener);
        assert_eq!(holder_of(open), Holder::Nobody);
    }

    #[test]
    fn the_fallback_port_is_kept_for_the_port_it_replaced() {
        let text = fallback_text(47831, 30159);
        assert_eq!(parse_fallback(&text, 47831), Some(30159));
        assert_eq!(parse_fallback(&text, 47900), None, "a different wanted port (the person changed it) forgets it");
        assert_eq!(parse_fallback(&fallback_text(47831, 47831), 47831), None, "never the wanted port itself");
        assert_eq!(parse_fallback(&fallback_text(47831, 80), 47831), None, "below 1024 is not used");
        assert_eq!(parse_fallback("{ not json", 47831), None);
        assert_eq!(parse_fallback("{\"wanted\":47831}", 47831), None);
        assert_eq!(parse_fallback("\u{feff}{\"wanted\":47831,\"port\":51000}", 47831), Some(51000));
        assert_eq!(parse_fallback(r#"{"wanted":"47831","port":"51000"}"#, 47831), None, "a text is not a number");
    }

    #[test]
    fn query_values_are_decoded_and_bounded() {
        let path = "/shell/notify?title=Strata%20needs%20your%20answer&body=a%20%26%20b%3F+ok";
        assert_eq!(query_value(path, "title").as_deref(), Some("Strata needs your answer"));
        assert_eq!(query_value(path, "body").as_deref(), Some("a & b? ok"));
        assert_eq!(query_value(path, "missing"), None);
        assert_eq!(query_value("/shell/notify", "title"), None);
        assert_eq!(percent_decode("100%"), "100%");
        assert_eq!(percent_decode("%zz%41"), "%zzA");
        assert_eq!(percent_decode("%C3%A4"), "ä");
        assert_eq!(clean_text("a\nb\u{7}c", 10), "abc");
        assert_eq!(clean_text("abcdef", 3), "abc");
    }

    #[test]
    fn every_language_has_tray_labels() {
        for language in LANGUAGES {
            let (open, quit, tip) = tray_labels(language);
            assert!(!open.is_empty() && !quit.is_empty() && !tip.is_empty(), "{language}");
            if language != "en" {
                assert_ne!(open, tray_labels("en").0, "{language}");
            }
        }
        assert_eq!(tray_labels("xx"), tray_labels("en"));
    }

    #[test]
    fn autostart_helpers_format_clean_os_entries() {
        let add = windows_autostart_args(r"C:\Program Files\Strata\Strata.exe", true);
        assert_eq!(add[0], "add");
        assert!(add.iter().any(|a| a.contains("Strata.exe")));
        let del = windows_autostart_args(r"C:\Program Files\Strata\Strata.exe", false);
        assert_eq!(del[0], "delete");
        let plist = macos_launchagent_plist("/Applications/Strata.app/Contents/MacOS/Strata");
        assert!(plist.contains("io.strata.desktop") && plist.contains("<true/>"));
        let desktop = linux_desktop_entry("/usr/bin/strata");
        assert!(desktop.contains("Exec=\"/usr/bin/strata\"") && desktop.contains("X-GNOME-Autostart-enabled=true"));
        // #12754: Linux AppImage prefers persistent $APPIMAGE over ephemeral /tmp/.mount_* current_exe.
        assert_eq!(
            autostart_executable_path(Some("/home/user/Applications/Strata.AppImage"), Path::new("/tmp/.mount_Strata123/usr/bin/strata-desktop")),
            "/home/user/Applications/Strata.AppImage"
        );
        assert_eq!(
            autostart_executable_path(None, Path::new("/usr/bin/strata-desktop")),
            "/usr/bin/strata-desktop"
        );
        assert_eq!(
            autostart_executable_path(Some("   "), Path::new("/usr/bin/strata-desktop")),
            "/usr/bin/strata-desktop"
        );
    }

    #[test]
    fn window_bounds_reject_iconic_tiny_and_zero_rects_and_clamp_to_active_monitors() {
        // #12721, #12396, #12527, #12702, #12759: iconic (-32000,-32000,237x39), 160x28, and 0x0 are rejected.
        assert!(!is_valid_bounds(WindowRect { x: -32000, y: -32000, width: 237, height: 39 }));
        assert!(!is_valid_bounds(WindowRect { x: -32000, y: -32000, width: 160, height: 28 }));
        assert!(!is_valid_bounds(WindowRect { x: -32000, y: 100, width: 1440, height: 920 }));
        assert!(!is_valid_bounds(WindowRect { x: 100, y: 100, width: 0, height: 0 }));
        assert!(!is_valid_bounds(WindowRect { x: 100, y: 100, width: 299, height: 200 }));
        assert!(!is_valid_bounds(WindowRect { x: 100, y: 100, width: 300, height: 199 }));
        assert!(is_valid_bounds(WindowRect { x: 737, y: 170, width: 2182, height: 1391 }));
        assert!(is_valid_bounds(WindowRect { x: -1920, y: 0, width: 1440, height: 920 }), "left secondary monitor is valid");

        // Never serialize or load corrupted geometry.
        let bad = SavedGeometry { normal: WindowRect { x: -32000, y: -32000, width: 237, height: 39 }, maximized: false };
        assert!(serialize_geometry(&bad).is_none());
        assert!(parse_geometry(r#"{"normal":{"x":-32000,"y":-32000,"width":237,"height":39},"maximized":false}"#).is_none());
        assert!(parse_geometry(r#"{"normal":{"x":0,"y":0,"width":0,"height":0},"maximized":false}"#).is_none());
        let good = SavedGeometry { normal: WindowRect { x: 200, y: 100, width: 1440, height: 920 }, maximized: false };
        let json = serialize_geometry(&good).unwrap();
        assert_eq!(parse_geometry(&json), Some(good));

        // Clamping onto single and multi-monitor work areas.
        let primary = WindowRect { x: 0, y: 0, width: 1920, height: 1040 };
        let left_monitor = WindowRect { x: -1920, y: 0, width: 1920, height: 1040 };

        // Corrupted candidate falls back to centered default on primary monitor.
        let recovered = clamp_to_work_areas(Some(WindowRect { x: -32000, y: -32000, width: 237, height: 39 }), &[primary]);
        assert_eq!(recovered, WindowRect { x: 240, y: 60, width: 1440, height: 920 });

        // Valid window on left secondary monitor stays on left monitor.
        let on_left = clamp_to_work_areas(Some(WindowRect { x: -1700, y: 50, width: 1200, height: 800 }), &[primary, left_monitor]);
        assert_eq!(on_left, WindowRect { x: -1700, y: 50, width: 1200, height: 800 });

        // Window on an unplugged monitor to the right clamps back onto primary work area.
        let unplugged = clamp_to_work_areas(Some(WindowRect { x: 2500, y: 100, width: 1400, height: 900 }), &[primary]);
        assert_eq!(unplugged, WindowRect { x: 520, y: 100, width: 1400, height: 900 });

        // Oversized window clamps to monitor work area dimensions.
        let small_wa = WindowRect { x: 0, y: 0, width: 1280, height: 720 };
        let oversized = clamp_to_work_areas(Some(WindowRect { x: 50, y: 50, width: 2182, height: 1391 }), &[small_wa]);
        assert_eq!(oversized, WindowRect { x: 0, y: 0, width: 1280, height: 720 });
    }
}
