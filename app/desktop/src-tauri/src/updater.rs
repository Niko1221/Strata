//! The shell's half of the app update: Tauri's signed updater behind a loopback bridge for the App Host.
//!
//! The UI is served by the App Host, so it cannot call Tauri's updater plugin; and the host is Node, which has no updater.
//! The shell therefore opens one loopback listener, protected by a random token it hands only to the host it started
//! (`STRATA_SHELL_BRIDGE`, `STRATA_SHELL_TOKEN`), and the host's `app-updater.mjs` talks to it:
//!
//!   GET  /app-update/check    -> { available, version, current, notes }   (only strata_review has its own signature)
//!   POST /app-update/install  -> starts download + install in the background
//!   GET  /app-update/status   -> { state: idle|downloading|installing|done|error, downloaded, total, version, error }
//!
//! The update itself is Tauri's: it downloads the installer, checks its minisign signature against the public key in
//! `tauri.conf.json` (`plugins.updater.pubkey`, the owner's separate updater key) and installs. A check or an install happens
//! only when the user presses "Check for updates" / "Update Strata"; nothing here runs on start, and nothing here touches
//! engines or models (those are Control's component updater: `strata update`).

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use tauri::AppHandle;
use crate::update_recovery;
use tauri_plugin_updater::UpdaterExt;

/// Where an endpoint other than the one in `tauri.conf.json` may come from: a local test feed. Only loopback or https.
const ENDPOINT_ENV: &str = "STRATA_UPDATE_APP_ENDPOINT";

/// Environment variables that point Strata Desktop at a custom profile/storage layout (e.g. a user launcher script).
const CUSTOM_PROFILE_ENVS: [&str; 6] = [
    "STRATA_DESKTOP_DATA_DIR",
    "STRATA_HOME",
    "STRATA_MODELS_DIR",
    "STRATA_WORKSPACE",
    "STRATA_INSTALL_DIR",
    "STRATA_DATA_DIR",
];

/// Strip Windows verbatim prefix (`\\?\`) and surrounding quotes from a path string.
fn strip_win_prefix(raw: &str) -> String {
    let trimmed = raw.trim().trim_matches('"');
    if let Some(rest) = trimmed.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = trimmed.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Normalize a Windows directory path for case-insensitive equality comparison (Issue #6573).
pub(crate) fn normalize_install_dir(raw: &str) -> String {
    let clean = strip_win_prefix(raw).replace('/', "\\");
    let trimmed = clean.trim_end_matches('\\');
    if trimmed.len() == 2 && trimmed.ends_with(':') {
        format!("{}\\", trimmed.to_ascii_lowercase())
    } else {
        trimmed.to_ascii_lowercase()
    }
}

/// True when `running` and `registered` are both known and point to different folders.
pub(crate) fn install_path_mismatch(running: Option<&Path>, registered: Option<&Path>) -> bool {
    match (running, registered) {
        (Some(a), Some(b)) => {
            let na = normalize_install_dir(&a.to_string_lossy());
            let nb = normalize_install_dir(&b.to_string_lossy());
            !na.is_empty() && !nb.is_empty() && na != nb
        }
        _ => false,
    }
}

/// Return active custom profile override environment variable names (non-empty) on this process.
pub(crate) fn custom_profile_env_vars() -> Vec<String> {
    CUSTOM_PROFILE_ENVS
        .iter()
        .filter(|k| std::env::var_os(k).map(|v| !v.is_empty()).unwrap_or(false))
        .map(|k| (*k).to_string())
        .collect()
}

/// Validate that a directory is a safe, real target for NSIS `/D=<dir>` (absolute, no quotes/newlines, not inside temp or `%LOCALAPPDATA%\Strata`).
pub(crate) fn safe_installer_target_dir(dir: &Path, temp_dir: Option<&Path>, local_app_data: Option<&Path>) -> Option<String> {
    let clean = strip_win_prefix(&dir.to_string_lossy());
    let clean = clean.trim_end_matches(['\\', '/']).to_string();
    if clean.is_empty() || clean.contains('"') || clean.chars().any(|c| c.is_control()) {
        return None;
    }
    // (no indexing: this runs on the update path, where a panic would abort the app)
    let looks_abs = clean.starts_with(r"\\") || matches!(clean.as_bytes(), [drive, b':', b'\\' | b'/', ..] if drive.is_ascii_alphabetic()) || dir.is_absolute();
    if !looks_abs {
        return None;
    }
    let norm = normalize_install_dir(&clean);
    if let Some(tmp) = temp_dir {
        let tn = normalize_install_dir(&tmp.to_string_lossy());
        if !tn.is_empty() && (norm == tn || norm.starts_with(&format!("{tn}\\"))) {
            return None;
        }
    }
    if let Some(lad) = local_app_data {
        let data_dir = normalize_install_dir(&lad.join("Strata").to_string_lossy());
        if !data_dir.is_empty() && norm == data_dir {
            return None;
        }
    }
    Some(clean)
}

/// Build the NSIS updater arguments: `/P /R /UPDATE`, plus an optional unquoted `/D=<dir>` (must be the final NSIS argument).
pub(crate) fn installer_cli_args(target_dir: Option<&Path>, temp_dir: Option<&Path>, local_app_data: Option<&Path>) -> (Vec<&'static str>, Option<String>) {
    let base = vec!["/P", "/R", "/UPDATE"];
    let d_arg = target_dir
        .and_then(|d| safe_installer_target_dir(d, temp_dir, local_app_data))
        .map(|clean| format!("/D={clean}"));
    (base, d_arg)
}

/// Directory containing the currently running desktop executable.
fn running_install_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let parent = exe.parent()?;
    Some(PathBuf::from(strip_win_prefix(&parent.to_string_lossy())))
}

/// Windows: read the registered install folder from HKCU (`Software\Strata\Strata` or `Uninstall\Strata\InstallLocation`).
#[cfg(windows)]
fn registered_install_dir() -> Option<PathBuf> {
    use std::ffi::OsString;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};

    const HKEY_CURRENT_USER: isize = 0x8000_0001_u32 as isize;
    const RRF_RT_REG_SZ: u32 = 0x0000_0002;
    const RRF_RT_REG_EXPAND_SZ: u32 = 0x0000_0004;

    #[link(name = "advapi32")]
    extern "system" {
        fn RegGetValueW(
            hkey: isize,
            subkey: *const u16,
            value: *const u16,
            flags: u32,
            pdw_type: *mut u32,
            pv_data: *mut std::ffi::c_void,
            pcb_data: *mut u32,
        ) -> i32;
    }

    fn read_hkcu_str(subkey: &str, value_name: Option<&str>) -> Option<String> {
        let wide = |s: &str| std::ffi::OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect::<Vec<u16>>();
        let sk = wide(subkey);
        let vn = value_name.map(wide);
        let vn_ptr = vn.as_ref().map_or(std::ptr::null(), |v| v.as_ptr());
        let mut bytes: u32 = 0;
        let flags = RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ;
        let rc = unsafe { RegGetValueW(HKEY_CURRENT_USER, sk.as_ptr(), vn_ptr, flags, std::ptr::null_mut(), std::ptr::null_mut(), &mut bytes) };
        if rc != 0 || bytes < 2 {
            return None;
        }
        let mut buf = vec![0u16; (bytes as usize + 1) / 2];
        let rc2 = unsafe { RegGetValueW(HKEY_CURRENT_USER, sk.as_ptr(), vn_ptr, flags, std::ptr::null_mut(), buf.as_mut_ptr() as *mut std::ffi::c_void, &mut bytes) };
        if rc2 != 0 {
            return None;
        }
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        let s = OsString::from_wide(&buf[..len]).to_string_lossy().trim().trim_matches('"').to_string();
        if s.is_empty() { None } else { Some(s) }
    }

    read_hkcu_str(r"Software\Strata\Strata", None)
        .or_else(|| read_hkcu_str(r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Strata", Some("InstallLocation")))
        .map(|s| PathBuf::from(strip_win_prefix(&s)))
}

#[cfg(not(windows))]
fn registered_install_dir() -> Option<PathBuf> {
    None
}

fn install_location_fields() -> serde_json::Map<String, serde_json::Value> {
    let mut map = serde_json::Map::new();
    let running = running_install_dir();
    let registered = registered_install_dir();
    let mismatch = install_path_mismatch(running.as_deref(), registered.as_deref());
    if let Some(ref r) = running {
        map.insert("installDir".into(), serde_json::json!(r.to_string_lossy()));
    }
    if let Some(ref reg) = registered {
        map.insert("registeredInstallDir".into(), serde_json::json!(reg.to_string_lossy()));
    }
    map.insert("installPathMismatch".into(), serde_json::json!(mismatch));
    let custom_env = custom_profile_env_vars();
    if !custom_env.is_empty() {
        map.insert("customProfileEnv".into(), serde_json::json!(custom_env));
    }
    map
}

#[derive(Clone, Default)]
struct Progress {
    state: &'static str,
    downloaded: u64,
    total: u64,
    version: Option<String>,
    package: Option<String>,
    error: Option<String>,
}

struct StagedUpdate {
    update: tauri_plugin_updater::Update,
    bytes: Vec<u8>,
}

impl Progress {
    fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "state": if self.state.is_empty() { "idle" } else { self.state },
            "downloaded": self.downloaded, "total": self.total, "version": self.version, "package":self.package, "error": self.error,
        })
    }
}

/// What the host needs to find the bridge.
pub struct Bridge {
    pub url: String,
    pub token: String,
}

fn endpoint_override() -> Option<String> {
    let url = std::env::var(ENDPOINT_ENV).ok()?;
    if url.starts_with("https://") || url.starts_with("http://127.0.0.1:") || url.starts_with("http://localhost:") {
        Some(url)
    } else {
        None
    }
}

/// True when the authority component of an `http://` or `https://` URL specifies an explicit numeric port.
fn authority_has_explicit_port(candidate: &str) -> bool {
    let Some((_, after_scheme)) = candidate.split_once("://") else {
        return false;
    };
    let authority = after_scheme.split(['/', '\\', '?', '#']).next().unwrap_or("");
    let hostport = authority.rsplit_once('@').map(|(_, hp)| hp).unwrap_or(authority);
    let port = if let Some(rest) = hostport.strip_prefix('[') {
        rest.split_once(']')
            .and_then(|(_, after_bracket)| after_bracket.strip_prefix(':'))
    } else {
        hostport.rsplit_once(':').map(|(_, p)| p)
    };
    matches!(port, Some(p) if !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
}

/// Normalize a raw proxy authority/URL (`127.0.0.1:7890` or `http://127.0.0.1:7890`) to an HTTP(S) proxy URL.
/// Preserves an explicit default port (`:80` for `http`, `:443` for `https`) so Python `urllib` does not substitute
/// the target URL's port when connecting to the proxy (#12974).
/// Rejects `socks://` / `socks5://` / malformed values because `reqwest` is built without the `socks` feature.
fn normalize_http_proxy_value(raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.is_empty() || s.chars().any(char::is_whitespace) {
        return None;
    }
    let lower = s.to_ascii_lowercase();
    if lower.starts_with("socks") || lower.starts_with("ftp://") {
        return None;
    }
    let candidate = if lower.starts_with("http://") || lower.starts_with("https://") {
        s.to_string()
    } else if s.contains("://") {
        return None;
    } else {
        format!("http://{s}")
    };
    let parsed: tauri::Url = candidate.parse().ok()?;
    if matches!(parsed.scheme(), "http" | "https") && parsed.host_str().is_some() {
        let mut out = parsed.to_string();
        if parsed.port().is_none() && authority_has_explicit_port(&candidate) {
            if let Some(default_port) = parsed.port_or_known_default() {
                let scheme_end = parsed.scheme().len() + 3;
                let auth_end = out[scheme_end..]
                    .find(['/', '?', '#'])
                    .map(|i| scheme_end + i)
                    .unwrap_or(out.len());
                out.insert_str(auth_end, &format!(":{default_port}"));
            }
        }
        Some(out.trim_end_matches('/').to_string())
    } else {
        None
    }
}

/// Parse Windows `HKCU\Software\Microsoft\Windows\CurrentVersion\Internet Settings\ProxyServer` (#11589).
/// Supports both plain (`127.0.0.1:7890`) and Windows per-protocol (`http=127.0.0.1:7890;https=127.0.0.1:7890;socks=...`) syntax,
/// which `hyper-util` drops silently when passed straight to `http::Uri::parse()`.
pub(crate) fn parse_windows_proxy_server(raw: &str, scheme: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if !trimmed.contains('=') && !trimmed.contains(';') {
        return normalize_http_proxy_value(trimmed);
    }
    let want = scheme.to_ascii_lowercase();
    let mut https_val: Option<String> = None;
    let mut http_val: Option<String> = None;
    for entry in trimmed.split(';').map(str::trim).filter(|e| !e.is_empty()) {
        if let Some((proto, addr)) = entry.split_once('=') {
            let p = proto.trim().to_ascii_lowercase();
            let val = normalize_http_proxy_value(addr);
            if p == "https" && https_val.is_none() {
                https_val = val;
            } else if p == "http" && http_val.is_none() {
                http_val = val;
            }
        } else if http_val.is_none() {
            http_val = normalize_http_proxy_value(entry);
        }
    }
    if want == "https" {
        https_val.or(http_val)
    } else {
        http_val.or(https_val)
    }
}

/// True when `host` is a loopback address or matches an entry in a Windows `ProxyOverride` or `NO_PROXY` list.
pub(crate) fn proxy_bypassed(host: &str, bypass_list: &str) -> bool {
    let h = host.trim().trim_matches(['[', ']']).to_ascii_lowercase();
    if h.is_empty() || h == "localhost" || h == "127.0.0.1" || h == "::1" || h.starts_with("127.") {
        return true;
    }
    for raw in bypass_list.split([',', ';']) {
        let pat = raw.trim().to_ascii_lowercase();
        if pat.is_empty() {
            continue;
        }
        if pat == "*" {
            return true;
        }
        if pat == "<local>" {
            if !h.contains('.') {
                return true;
            }
            continue;
        }
        let pat_host = pat.split_once(':').map(|(a, _)| a).unwrap_or(&pat);
        if h == pat_host {
            return true;
        }
        if let Some(suffix) = pat_host.strip_prefix("*.") {
            if !suffix.is_empty() && (h == suffix || h.ends_with(&format!(".{suffix}"))) {
                return true;
            }
        } else if let Some(suffix) = pat_host.strip_prefix('.') {
            if !suffix.is_empty() && (h == suffix || h.ends_with(&format!(".{suffix}"))) {
                return true;
            }
        }
    }
    false
}

/// Convert Windows `ProxyOverride` entries into `NO_PROXY`-compatible tokens (skipping `<local>`).
pub(crate) fn windows_override_to_no_proxy(override_list: &str) -> Vec<String> {
    override_list
        .split(';')
        .map(str::trim)
        .filter(|e| !e.is_empty() && !e.eq_ignore_ascii_case("<local>"))
        .map(|e| e.strip_prefix("*.").map(|s| format!(".{s}")).unwrap_or_else(|| e.to_string()))
        .collect()
}

#[cfg(windows)]
fn windows_system_proxy_raw() -> Option<(String, String)> {
    use std::ffi::OsString;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};

    const HKEY_CURRENT_USER: isize = 0x8000_0001_u32 as isize;
    const RRF_RT_REG_SZ: u32 = 0x0000_0002;
    const RRF_RT_REG_EXPAND_SZ: u32 = 0x0000_0004;
    const RRF_RT_REG_DWORD: u32 = 0x0000_0010;
    const SUBKEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Internet Settings";

    #[link(name = "advapi32")]
    extern "system" {
        fn RegGetValueW(
            hkey: isize,
            subkey: *const u16,
            value: *const u16,
            flags: u32,
            pdw_type: *mut u32,
            pv_data: *mut std::ffi::c_void,
            pcb_data: *mut u32,
        ) -> i32;
    }

    let wide = |s: &str| std::ffi::OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect::<Vec<u16>>();
    let sk = wide(SUBKEY);

    let vn_en = wide("ProxyEnable");
    let mut enabled: u32 = 0;
    let mut en_len: u32 = std::mem::size_of::<u32>() as u32;
    let rc_en = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            sk.as_ptr(),
            vn_en.as_ptr(),
            RRF_RT_REG_DWORD,
            std::ptr::null_mut(),
            &mut enabled as *mut u32 as *mut std::ffi::c_void,
            &mut en_len,
        )
    };
    if rc_en != 0 || enabled == 0 {
        return None;
    }

    let read_str = |name: &str| -> Option<String> {
        let vn = wide(name);
        let mut bytes: u32 = 0;
        let flags = RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ;
        let rc = unsafe { RegGetValueW(HKEY_CURRENT_USER, sk.as_ptr(), vn.as_ptr(), flags, std::ptr::null_mut(), std::ptr::null_mut(), &mut bytes) };
        if rc != 0 || bytes < 2 {
            return None;
        }
        let mut buf = vec![0u16; (bytes as usize + 1) / 2];
        let rc2 = unsafe { RegGetValueW(HKEY_CURRENT_USER, sk.as_ptr(), vn.as_ptr(), flags, std::ptr::null_mut(), buf.as_mut_ptr() as *mut std::ffi::c_void, &mut bytes) };
        if rc2 != 0 {
            return None;
        }
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        let s = OsString::from_wide(&buf[..len]).to_string_lossy().trim().to_string();
        if s.is_empty() { None } else { Some(s) }
    };

    let server = read_str("ProxyServer")?;
    let bypass = read_str("ProxyOverride").unwrap_or_default();
    Some((server, bypass))
}

#[cfg(not(windows))]
fn windows_system_proxy_raw() -> Option<(String, String)> {
    None
}

/// Windows system proxy translated for child process environment (`(https_proxy, http_proxy, no_proxy_entries)`).
/// Returns `None` when disabled, non-Windows, or no HTTP/HTTPS proxy is configured.
pub(crate) fn windows_system_proxy_for_env() -> Option<(Option<String>, Option<String>, Vec<String>)> {
    let (server, bypass) = windows_system_proxy_raw()?;
    let https_p = parse_windows_proxy_server(&server, "https");
    let http_p = parse_windows_proxy_server(&server, "http");
    if https_p.is_none() && http_p.is_none() {
        return None;
    }
    Some((https_p, http_p, windows_override_to_no_proxy(&bypass)))
}

fn has_env_proxy(scheme: &str) -> bool {
    let names: &[&str] = if scheme.eq_ignore_ascii_case("https") {
        &["HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"]
    } else {
        &["HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"]
    };
    names.iter().any(|k| std::env::var(k).map(|v| !v.trim().is_empty()).unwrap_or(false))
}

fn resolved_windows_updater_proxy(target_url: &str) -> Option<tauri::Url> {
    let parsed: tauri::Url = target_url.parse().ok()?;
    let host = parsed.host_str()?;
    let scheme = parsed.scheme();
    if has_env_proxy(scheme) {
        return None;
    }
    let env_no_proxy = std::env::var("NO_PROXY")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| std::env::var("no_proxy").ok())
        .unwrap_or_default();
    if proxy_bypassed(host, &env_no_proxy) {
        return None;
    }
    let (server, bypass) = windows_system_proxy_raw()?;
    if proxy_bypassed(host, &bypass) {
        return None;
    }
    parse_windows_proxy_server(&server, scheme)?.parse().ok()
}

fn updater_for(app: &AppHandle) -> Result<tauri_plugin_updater::Updater, String> {
    let override_url = endpoint_override();
    let target = override_url.as_deref().unwrap_or("https://github.com");
    let target_is_loopback = target
        .parse::<tauri::Url>()
        .ok()
        .and_then(|u| u.host_str().map(|h| proxy_bypassed(h, "")))
        .unwrap_or(false);
    let mut builder = app.updater_builder();
    if let Some(ref url) = override_url {
        let url: tauri::Url = url.parse().map_err(|e| format!("bad update endpoint: {e}"))?;
        builder = builder.endpoints(vec![url]).map_err(|e| e.to_string())?;
    }
    if target_is_loopback {
        builder = builder.no_proxy();
    } else if let Some(proxy_url) = resolved_windows_updater_proxy(target) {
        builder = builder.proxy(proxy_url);
    }
    builder.build().map_err(|e| e.to_string())
}

async fn check(app: &AppHandle) -> Result<serde_json::Value, String> {
    let updater = updater_for(app)?;
    let mut out = match updater.check().await.map_err(|e| e.to_string())? {
        Some(update) => serde_json::json!({
            "available": true, "version": update.version, "current": update.current_version, "package":update_recovery::identity(&update),
            "review":update_recovery::summary(&update.raw_json,&update.version,&update.signature)?,
            "notes":update.body.as_deref().map(|n| n.chars().take(16384).collect::<String>()),
        }),
        None => serde_json::json!({ "available": false, "current": app.package_info().version.to_string() }),
    };
    if let Some(obj) = out.as_object_mut() {
        obj.extend(install_location_fields());
    }
    Ok(out)
}

async fn stage_download(app: &AppHandle, progress: &Arc<Mutex<Progress>>) -> Result<StagedUpdate, String> {
    let updater = updater_for(app)?;
    let update = match updater.check().await.map_err(|e| e.to_string())? {
        Some(update) => update,
        None => return Err("There is no newer version of the Strata app.".into()),
    };
    let signed = update_recovery::summary(&update.raw_json,&update.version,&update.signature)?;
    let package = update_recovery::identity(&update);
    {
        let mut p = progress.lock().unwrap();
        if p.package.as_ref().is_some_and(|expected| *expected != package) {
            return Err("The release changed. Review the new version before downloading.".into());
        }
        *p = Progress { state: "downloading", package:Some(package), version: Some(update.version.clone()), ..Default::default() };
    }
    let on_chunk = {
        let progress = progress.clone();
        move |chunk: usize, total: Option<u64>| {
            let mut p = progress.lock().unwrap();
            p.downloaded += chunk as u64;
            p.total = total.unwrap_or(p.total);
        }
    };
    let bytes = update.download(on_chunk, || {}).await.map_err(|e| e.to_string())?;
    if signed.as_ref().and_then(|s| s["bytes"].as_u64()).is_some_and(|n| n != bytes.len() as u64) {
        return Err("The update size differs from the signed review.".into());
    }
    Ok(StagedUpdate { update, bytes })
}

/// The progress state, also when another thread panicked while holding it (a poisoned lock must not take the update path down with it).
fn lock_progress(progress: &Arc<Mutex<Progress>>) -> std::sync::MutexGuard<'_, Progress> {
    progress.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

async fn apply_bytes(app: AppHandle, staged_update: StagedUpdate, progress: Arc<Mutex<Progress>>) {
    let fail = |message: String| {
        let mut p = lock_progress(&progress);
        p.state = "error";
        p.error = Some(message);
    };
    if let Err(e) = update_recovery::retain(&staged_update.update, &staged_update.bytes) {
        return fail(format!("Could not save the verified installer for recovery. Check free disk space. {e}"));
    }
    lock_progress(&progress).state = "installing";
    update_log(&format!("the verified installer for {} is in memory ({} bytes); stopping the App Host first", staged_update.update.version, staged_update.bytes.len()));
    #[cfg(windows)]
    {
        // Stop the App Host and Control Python tree before starting NSIS so DLLs/_bz2.pyd are unlocked (#7396).
        let app_stop = app.clone();
        let _ = tauri::async_runtime::spawn_blocking(move || crate::stop_host(&app_stop)).await;
        update_log("the App Host is stopped; starting the installer");
    }
    // Tauri checked the installer's minisign signature during `update.download`. On Windows this app lives in a kill-on-close
    // Job Object, so `launch_installer` starts NSIS outside the job before exiting; elsewhere `update.install` replaces in place.
    // The release profile is panic = "abort": a panic here would end the whole app with the host already stopped, and catch_unwind cannot stop that. So nothing on this
    // path may panic: launch_installer and what it calls (path and argument handling, the log, the progress lock) return a reason as a Result instead.
    match launch_installer(&staged_update.update.version, &staged_update.bytes) {
        Ok(()) => {
            update_log("the installer started; closing Strata for it");
            lock_progress(&progress).state = "done";
            app.exit(0);
        }
        Err(first) => install_fallback(&app, &staged_update, &progress, first, &fail),
    }
}

/// One line in the run log for a step of the app update, so a failure always leaves the step it reached (#10194: the log had only the line of a refused start).
fn update_log(text: &str) {
    if let Some(log) = crate::desktoplog::run_log() {
        log.line("shell", &format!("app update: {text}"));
    }
}

/// Windows: the installer could not be started, and the App Host was stopped above, so the window in front of the person has nothing behind it any more.
/// The plugin's own install is not tried here: it starts the installer inside this app's job and exits, which ends the installer half way through its files.
/// The reason goes into the run log and the state, and the app starts again (a new host), so the person has a working Strata and the host can say that the update
/// did not finish (its saved job names the version it started from).
#[cfg(windows)]
fn install_fallback(app: &AppHandle, staged: &StagedUpdate, _progress: &Arc<Mutex<Progress>>, first: String, fail: &dyn Fn(String)) {
    if let Some(log) = crate::desktoplog::run_log() {
        log.line("shell", &format!("app update: {first}; starting Strata again"));
    }
    // The app starts again and its host is a new process: the reason would be gone. It is left in a small file the new host reads (#10194), so the update
    // job says why the installer did not start instead of only that the old version came back.
    let from = app.package_info().version.to_string();
    let _ = write_failure_record(&crate::desktoplog::data_dir(), &from, &staged.update.version, &first);
    fail(first);
    app.restart();
}

/// Elsewhere the host is still running: the plugin's own install replaces the app in place and restarts it; a failure is the job's error.
#[cfg(not(windows))]
fn install_fallback(app: &AppHandle, staged: &StagedUpdate, progress: &Arc<Mutex<Progress>>, first: String, fail: &dyn Fn(String)) {
    match staged.update.install(&staged.bytes) {
        Ok(()) => {
            progress.lock().unwrap().state = "done";
            app.restart();
        }
        Err(e) => fail(format!("{first}; {e}")),
    }
}

/// How long the download may go without receiving a single byte before it is ended. `update.download` has no timeout of its own: a connection that
/// stalls (a proxy that holds it open, a link that dropped) kept the state at "downloading" for good, and every later press of Update got
/// "An app update is already running." until the app was restarted.
const DOWNLOAD_STALL: Duration = Duration::from_secs(120);
const STALL_POLL: Duration = Duration::from_secs(5);

/// Record `downloaded` and say whether it has stood still for `limit`. `seen` holds the last count and when it last changed.
pub(crate) fn download_stalled(seen: &mut (u64, std::time::Instant), downloaded: u64, now: std::time::Instant, limit: Duration) -> bool {
    if downloaded != seen.0 {
        *seen = (downloaded, now);
        return false;
    }
    now.saturating_duration_since(seen.1) >= limit
}

/// Run the download task and end it when it stalls: the state becomes "error" with a sentence the person can act on.
fn spawn_watched<F>(progress: &Arc<Mutex<Progress>>, task: F)
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    let handle = tauri::async_runtime::spawn(task);
    let progress = progress.clone();
    std::thread::spawn(move || {
        let mut seen = (0u64, std::time::Instant::now());
        loop {
            std::thread::sleep(STALL_POLL);
            let mut p = progress.lock().unwrap();
            if p.state != "downloading" {
                return;
            }
            if download_stalled(&mut seen, p.downloaded, std::time::Instant::now(), DOWNLOAD_STALL) {
                handle.abort();
                p.state = "error";
                p.error = Some("The app update stopped downloading (no data for two minutes). Check the connection and press Update again.".into());
                return;
            }
        }
    });
}

async fn download_only(app: AppHandle, progress: Arc<Mutex<Progress>>, staged: Arc<Mutex<Option<StagedUpdate>>>) {
    match stage_download(&app, &progress).await {
        Ok(ready) => {
            *staged.lock().unwrap() = Some(ready);
            progress.lock().unwrap().state = "staged";
        }
        Err(message) => {
            let mut p = progress.lock().unwrap();
            p.state = "error";
            p.error = Some(message);
        }
    }
}

async fn install(app: AppHandle, progress: Arc<Mutex<Progress>>, staged: Arc<Mutex<Option<StagedUpdate>>>) {
    let existing = staged.lock().unwrap().take();
    let ready = match existing {
        Some(s) => s,
        None => match stage_download(&app, &progress).await {
            Ok(s) => s,
            Err(message) => {
                let mut p = progress.lock().unwrap();
                p.state = "error";
                p.error = Some(message);
                return;
            }
        },
    };
    apply_bytes(app, ready, progress).await;
}

/// The thread's error mode while a process is created: SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX, so Windows returns an error for a file it cannot start
/// instead of putting up a message box and waiting for it to be closed. The previous mode comes back when the guard is dropped.
#[cfg(windows)]
mod errormode {
    #[link(name = "kernel32")]
    extern "system" {
        fn SetThreadErrorMode(new_mode: u32, old_mode: *mut u32) -> i32;
    }
    pub struct Guard(Option<u32>);
    pub fn quiet() -> Guard {
        let mut old = 0u32;
        let ok = unsafe { SetThreadErrorMode(0x0001 | 0x8000, &mut old) };
        Guard(if ok != 0 { Some(old) } else { None })
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            if let Some(old) = self.0 {
                let mut ignored = 0u32;
                unsafe { SetThreadErrorMode(old, &mut ignored) };
            }
        }
    }
}

/// Windows: write the verified installer to a temp folder and start it detached and outside the app's Job Object.
/// Passes `/D=<running_install_dir>` as the final unquoted NSIS argument (#6573) so a manually relocated installation
/// updates in place and refreshes Windows's registered install path instead of updating a stale old folder.
#[cfg(windows)]
pub(crate) fn launch_installer(version: &str, bytes: &[u8]) -> Result<(), String> {
    use std::os::windows::process::CommandExt;
    const CREATE_BREAKAWAY_FROM_JOB: u32 = 0x0100_0000;
    const DETACHED_PROCESS: u32 = 0x0000_0008;
    let temp = std::env::temp_dir();
    let dir = temp.join(format!("strata-app-update-{version}"));
    std::fs::create_dir_all(&dir).map_err(|e| format!("could not make the folder for the installer ({}): {}", dir.display(), plain_os_reason(&e)))?;
    // A new file name for every try: an installer.exe that an earlier try left running (or that a scanner still holds) cannot be written again,
    // and the second press of Update then failed at once with "being used by another process" while the host was already stopped.
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
    let installer = dir.join(format!("installer-{stamp}.exe"));
    std::fs::write(&installer, bytes).map_err(|e| format!("could not save the installer ({}): {}", installer.display(), plain_os_reason(&e)))?;
    let running = running_install_dir();
    let local_app_data = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    let (base_args, d_arg) = installer_cli_args(running.as_deref(), Some(&temp), local_app_data.as_deref());
    let start = |flags: u32| {
        let mut cmd = std::process::Command::new(&installer);
        cmd.args(&base_args);
        if let Some(d) = &d_arg {
            // NSIS requires `/D=...` to be the final unquoted argument even when the path contains spaces.
            cmd.raw_arg(d);
        }
        update_log(&format!("creating the installer process (flags {flags:#x}, arguments {:?}{})", base_args, d_arg.as_deref().map(|d| format!(" {d}")).unwrap_or_default()));
        // Without this, Windows shows its own "not compatible" / "bad image" box for a file it cannot start and CreateProcess waits for a click (a person on a desktop
        // saw that box before any word of ours; a session with no desktop waited for ever, found on the clean-PC test, #10194). With it the error comes back at once.
        let started = {
            let _quiet = errormode::quiet();
            cmd.creation_flags(flags).spawn()
        };
        update_log(&format!("the process call returned: {}", match &started { Ok(child) => format!("started, pid {}", child.id()), Err(e) => format!("error {e}") }));
        started.map(|_| ())
    };
    update_log(&format!("saved the installer to {} ({} bytes); starting it outside the app", installer.display(), bytes.len()));
    match start(CREATE_BREAKAWAY_FROM_JOB | DETACHED_PROCESS) {
        Ok(()) => Ok(()),
        Err(first) => {
            update_log(&format!("the first start was refused: {}", plain_os_reason(&first)));
            // A job around this app that does not allow breakaway (a launcher, a scheduled task) refuses the flag. The installer then starts inside
            // this app's own job, and the job is told not to end it when the app exits (the installer must outlive the app, or it is cut off half way).
            if !crate::disarm_app_job() {
                return Err(format!("could not start the installer: {}", plain_os_reason(&first)));
            }
            start(DETACHED_PROCESS).map_err(|second| {
                if first.raw_os_error().is_some() && first.raw_os_error() == second.raw_os_error() {
                    format!("could not start the installer: {}", plain_os_reason(&second))     // the same refusal twice (a policy, not the job): said once
                } else {
                    format!("could not start the installer outside the app: {}; and without leaving the job: {}", plain_os_reason(&first), plain_os_reason(&second))
                }
            })
        }
    }
}

/// Elsewhere the plugin's own install is used (the installer replaces the app in place).
#[cfg(not(windows))]
fn launch_installer(_version: &str, _bytes: &[u8]) -> Result<(), String> {
    Err("not Windows".into())
}

fn respond(stream: &mut TcpStream, status: &str, body: &serde_json::Value) {
    let text = body.to_string();
    let _ = stream.write_all(
        format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
            text.len()
        )
        .as_bytes(),
    );
}

fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// The loopback bridge is served on its own thread. Window construction is an
/// OS UI operation, so wait for Tauri's main thread to finish it before
/// answering the host. In particular, WebView2 and macOS reject window work
/// from this listener thread.
fn open_helper_window_on_main_thread(app: &AppHandle, host_port: u16, session: &str, helper: &str, name: &str) -> Result<(), String> {
    let (sent, received) = mpsc::sync_channel(1);
    let app_for_main = app.clone();
    let session = session.to_owned();
    let helper = helper.to_owned();
    let name = name.to_owned();
    app.run_on_main_thread(move || {
        let result = crate::open_helper_window(&app_for_main, host_port, &session, &helper, &name);
        let _ = sent.send(result);
    }).map_err(|e| format!("could not schedule the helper window: {e}"))?;
    received.recv_timeout(Duration::from_secs(5))
        .map_err(|_| "the helper window did not open on the UI thread in time".to_string())?
}

fn open_monitor_window_on_main_thread(app: &AppHandle, host_port: u16) -> Result<(), String> {
    let (sent, received) = mpsc::sync_channel(1);
    let app_for_main = app.clone();
    app.run_on_main_thread(move || {
        let result = crate::open_monitor_window(&app_for_main, host_port);
        let _ = sent.send(result);
    }).map_err(|e| format!("could not schedule the monitor window: {e}"))?;
    received.recv_timeout(Duration::from_secs(5))
        .map_err(|_| "the monitor window did not open on the UI thread in time".to_string())?
}

/// Parse an allowed window-chrome command from `/shell/window?action=...`.
pub(crate) fn parse_window_action(raw: &str) -> Option<&'static str> {
    match raw.trim() {
        "drag" => Some("drag"),
        "minimize" => Some("minimize"),
        "toggle-maximize" => Some("toggle-maximize"),
        "close" => Some("close"),
        _ => None,
    }
}

/// Read or control the main desktop window on Tauri's UI thread (required by WebView2 and AppKit).
fn window_control_on_main_thread(app: &AppHandle, action: Option<&'static str>) -> Result<serde_json::Value, String> {
    let (sent, received) = mpsc::sync_channel(1);
    let app_for_main = app.clone();
    app.run_on_main_thread(move || {
        use tauri::Manager;
        let result = match app_for_main.get_webview_window("main") {
            None => Err("main window is unavailable".to_string()),
            Some(window) => {
                match action {
                    None => {}
                    Some("drag") => { let _ = window.start_dragging(); }
                    Some("minimize") => { let _ = window.minimize(); }
                    Some("toggle-maximize") => {
                        if window.is_maximized().unwrap_or(false) {
                            let _ = window.unmaximize();
                        } else {
                            let _ = window.maximize();
                        }
                    }
                    Some("close") => {
                        if !(crate::shell::read_prefs().tray && crate::tray::hide(&app_for_main)) {
                            let _ = window.close();
                        }
                    }
                    Some(_) => {}
                }
                let maximized = window.is_maximized().unwrap_or(false);
                Ok(serde_json::json!({
                    "ok": true,
                    "available": true,
                    "maximized": maximized,
                    "customChrome": cfg!(any(target_os = "windows", target_os = "macos")),
                    "platform": std::env::consts::OS,
                }))
            }
        };
        let _ = sent.send(result);
    }).map_err(|e| format!("could not schedule window action: {e}"))?;
    received.recv_timeout(Duration::from_secs(5))
        .map_err(|_| "the window action did not finish on the UI thread in time".to_string())?
}

/// Resolve the main window's native HWND on Windows so Win32 dialogs open cleanly in front of Strata.
#[cfg(windows)]
fn main_window_hwnd(app: &AppHandle) -> isize {
    use tauri::Manager;
    app.get_webview_window("main")
        .and_then(|w| w.hwnd().ok())
        .map(|h| h.0 as isize)
        .unwrap_or(0)
}

#[cfg(not(windows))]
fn main_window_hwnd(_app: &AppHandle) -> isize {
    0
}

fn read_http_request(stream: &mut TcpStream) -> (String, String, Vec<u8>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut buf = Vec::new();
    let mut chunk = [0u8; 2048];
    let mut header_end: Option<usize> = None;
    while buf.len() < 16_384 {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = Some(pos + 4);
            break;
        }
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
        }
    }
    let Some(end) = header_end else {
        return (String::new(), String::new(), Vec::new());
    };
    let head = String::from_utf8_lossy(&buf[..end]).to_string();
    let mut lines = head.lines();
    let request = lines.next().unwrap_or_default().to_string();
    let mut supplied = String::new();
    let mut content_length: usize = 0;
    for l in lines {
        if let Some(v) = l.strip_prefix("authorization: ").or_else(|| l.strip_prefix("Authorization: ")) {
            supplied = v.trim().trim_start_matches("Bearer ").to_string();
        } else if let Some(v) = l.strip_prefix("content-length: ").or_else(|| l.strip_prefix("Content-Length: ")) {
            content_length = v.trim().parse::<usize>().unwrap_or(0).min(2 * 1024 * 1024);
        }
    }
    let mut body = buf[end..].to_vec();
    while body.len() < content_length {
        let want = (content_length - body.len()).min(chunk.len());
        match stream.read(&mut chunk[..want]) {
            Ok(0) | Err(_) => break,
            Ok(n) => body.extend_from_slice(&chunk[..n]),
        }
    }
    body.truncate(content_length);
    (request, supplied, body)
}

fn handle(
    mut stream: TcpStream,
    app: &AppHandle,
    token: &str,
    host_port: u16,
    progress: &Arc<Mutex<Progress>>,
    staged: &Arc<Mutex<Option<StagedUpdate>>>,
) {
    let (request, supplied, body) = read_http_request(&mut stream);
    if !same(&supplied, token) {
        return respond(&mut stream, "401 Unauthorized", &serde_json::json!({ "error": "not allowed" }));
    }
    let body_json = || -> serde_json::Value {
        serde_json::from_slice(&body).unwrap_or(serde_json::Value::Null)
    };
    let mut parts = request.split_whitespace();
    let (method, path) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    match (method, path) {
        ("GET", "/app-update/check") => match tauri::async_runtime::block_on(check(app)) {
            Ok(value) => respond(&mut stream, "200 OK", &value),
            Err(e) => respond(&mut stream, "502 Bad Gateway", &serde_json::json!({ "error": e })),
        },
        ("POST", route) if route == "/app-update/download" || route.starts_with("/app-update/download?") => {
            let package = crate::shell::query_value(path,"package");
            {
                let mut p = progress.lock().unwrap();
                if p.state == "downloading" || p.state == "installing" {
                    return respond(&mut stream, "409 Conflict", &serde_json::json!({ "error": "An app update is already running." }));
                }
                if p.state == "staged" && p.package == package && staged.lock().unwrap().is_some() {
                    return respond(&mut stream, "200 OK", &p.json());
                }
                *staged.lock().unwrap() = None;
                *p = Progress { state: "downloading", package, ..Default::default() };
            }
            spawn_watched(progress, download_only(app.clone(), progress.clone(), staged.clone()));
            respond(&mut stream, "202 Accepted", &progress.lock().unwrap().json());
        }
        ("POST", route) if route == "/app-update/apply" || route.starts_with("/app-update/apply?") => {
            let ready = {
                let mut p = progress.lock().unwrap();
                if p.state == "downloading" || p.state == "installing" {
                    return respond(&mut stream, "409 Conflict", &serde_json::json!({ "error": "An app update is already running." }));
                }
                if crate::shell::query_value(path,"package").is_some_and(|id| p.package.as_ref() != Some(&id)) {
                    return respond(&mut stream, "409 Conflict", &serde_json::json!({ "error": "The staged package changed. Review the update again." }));
                }
                let taken = staged.lock().unwrap().take();
                if taken.is_none() {
                    return respond(&mut stream, "409 Conflict", &serde_json::json!({ "error": "No downloaded app update is staged." }));
                }
                p.state = "installing";
                taken.unwrap()
            };
            let snap = progress.lock().unwrap().json();
            respond(&mut stream, "202 Accepted", &snap);
            tauri::async_runtime::spawn(apply_bytes(app.clone(), ready, progress.clone()));
        }
        ("POST", "/app-update/install") => {
            {
                let mut p = progress.lock().unwrap();
                if p.state == "downloading" || p.state == "installing" {
                    return respond(&mut stream, "409 Conflict", &serde_json::json!({ "error": "An app update is already running." }));
                }
                *p = Progress { state: "downloading", ..Default::default() };
            }
            spawn_watched(progress, install(app.clone(), progress.clone(), staged.clone()));
            respond(&mut stream, "202 Accepted", &progress.lock().unwrap().json());
        }
        ("GET", "/app-update/status") => respond(&mut stream, "200 OK", &progress.lock().unwrap().json()),
        ("GET", "/shell/tray") => respond(&mut stream, "200 OK", &serde_json::json!({"available": crate::tray::available(app)})),
        ("POST", p) if p.starts_with("/shell/tray?") => respond(&mut stream, "200 OK", &crate::tray::sync(app,p)),
        ("GET", "/shell/window") => match window_control_on_main_thread(app, None) {
            Ok(value) => respond(&mut stream, "200 OK", &value),
            Err(e) => respond(&mut stream, "503 Service Unavailable", &serde_json::json!({ "available": false, "error": e })),
        },
        ("POST", p) if p.starts_with("/shell/window") => {
            let raw = crate::shell::query_value(p, "action").unwrap_or_default();
            match parse_window_action(&raw) {
                None => respond(&mut stream, "400 Bad Request", &serde_json::json!({ "error": "unsupported window action" })),
                Some(action) => match window_control_on_main_thread(app, Some(action)) {
                    Ok(value) => respond(&mut stream, "200 OK", &value),
                    Err(e) => respond(&mut stream, "503 Service Unavailable", &serde_json::json!({ "ok": false, "error": e })),
                },
            }
        }
        ("POST", p) if p.starts_with("/shell/helper?") => {
            let session = crate::shell::query_value(p, "sessionId").unwrap_or_default();
            let helper = crate::shell::query_value(p, "helperId").unwrap_or_default();
            let name = crate::shell::clean_text(&crate::shell::query_value(p, "name").unwrap_or_default(), 80);
            match open_helper_window_on_main_thread(app, host_port, &session, &helper, &name) {
                Ok(()) => respond(&mut stream, "200 OK", &serde_json::json!({ "opened": true })),
                Err(e) => respond(&mut stream, "400 Bad Request", &serde_json::json!({ "error": e })),
            }
        }
        ("POST", p) if p == "/shell/monitor-window" || p.starts_with("/shell/monitor-window?") => {
            match open_monitor_window_on_main_thread(app, host_port) {
                Ok(()) => respond(&mut stream, "200 OK", &serde_json::json!({ "opened": true })),
                Err(e) => respond(&mut stream, "500 Internal Server Error", &serde_json::json!({ "opened": false, "error": e })),
            }
        }
        ("POST", p) if p.starts_with("/shell/title") => {
            let title = crate::shell::clean_text(&crate::shell::query_value(p, "title").unwrap_or_default(), 120);
            let updated = if !title.is_empty() {
                tauri::Manager::get_webview_window(app, "main").map(|w| w.set_title(&title).is_ok()).unwrap_or(false)
            } else {
                false
            };
            respond(&mut stream, "200 OK", &serde_json::json!({ "updated": updated }))
        }
        ("POST", p) if p.starts_with("/shell/autostart") => {
            let enabled = matches!(crate::shell::query_value(p, "enabled").as_deref(), Some("1") | Some("true"));
            let updated = crate::shell::apply_autostart(enabled).is_ok();
            respond(&mut stream, "200 OK", &serde_json::json!({ "updated": updated, "enabled": enabled }))
        }
        // The host asks for a desktop notification (an approval is waiting): title and body are in the query, bounded and cleaned here.
        ("POST", p) if p.starts_with("/shell/notify") => {
            let title = crate::shell::clean_text(&crate::shell::query_value(p, "title").unwrap_or_default(), 120);
            let body = crate::shell::clean_text(&crate::shell::query_value(p, "body").unwrap_or_default(), 300);
            #[cfg(not(target_os = "linux"))]
            let shown = crate::shell::notify(app, &title, &body);
            #[cfg(target_os = "linux")]
            let shown = false;
            respond(&mut stream, "200 OK", &serde_json::json!({ "shown": shown }))
        }
        // Native Win32 bridge routes (#12270): replace host PowerShell spawns with direct Win32/COM APIs.
        ("POST", "/shell/dialog/folder") => {
            let v = body_json();
            let prompt = v["prompt"].as_str().unwrap_or("");
            let hwnd = main_window_hwnd(app);
            match crate::win32_bridge::pick_folder(prompt, hwnd) {
                Ok(Some(path)) => respond(&mut stream, "200 OK", &serde_json::json!({ "ok": true, "path": path })),
                Ok(None) => respond(&mut stream, "200 OK", &serde_json::json!({ "ok": true, "cancelled": true })),
                Err(e) => respond(&mut stream, "200 OK", &serde_json::json!({ "ok": false, "error": e })),
            }
        }
        ("POST", "/shell/dialog/save") => {
            let v = body_json();
            let title = v["title"].as_str().unwrap_or("");
            let filename = v["filename"].as_str().unwrap_or("");
            let hwnd = main_window_hwnd(app);
            match crate::win32_bridge::save_file(title, filename, hwnd) {
                Ok(Some(path)) => respond(&mut stream, "200 OK", &serde_json::json!({ "ok": true, "path": path })),
                Ok(None) => respond(&mut stream, "200 OK", &serde_json::json!({ "ok": true, "cancelled": true })),
                Err(e) => respond(&mut stream, "200 OK", &serde_json::json!({ "ok": false, "error": e })),
            }
        }
        ("GET", "/shell/win32/gpu-telemetry") => respond(&mut stream, "200 OK", &crate::win32_bridge::gpu_telemetry()),
        ("GET", "/shell/win32/drive-temp") => respond(&mut stream, "200 OK", &crate::win32_bridge::drive_temp()),
        ("GET", "/shell/win32/disk-counters") => respond(&mut stream, "200 OK", &crate::win32_bridge::disk_counters()),
        ("GET", "/shell/win32/hardware") => respond(&mut stream, "200 OK", &crate::win32_bridge::hardware_info()),
        ("GET", "/shell/win32/fonts") => respond(&mut stream, "200 OK", &crate::win32_bridge::system_fonts()),
        ("GET", "/shell/win32/known-folders") => respond(&mut stream, "200 OK", &crate::win32_bridge::known_folders_json()),
        ("GET", p) if p == "/shell/win32/process-info" || p.starts_with("/shell/win32/process-info?") => {
            let pid = crate::shell::query_value(p, "pid").and_then(|s| s.parse::<u32>().ok());
            let name = crate::shell::query_value(p, "name");
            respond(&mut stream, "200 OK", &crate::win32_bridge::process_info(pid, name.as_deref()));
        }
        ("POST", "/shell/win32/decode-cp") => {
            use base64::Engine;
            let v = body_json();
            let raw = v["base64"]
                .as_str()
                .and_then(|b| base64::engine::general_purpose::STANDARD.decode(b).ok())
                .unwrap_or_default();
            respond(&mut stream, "200 OK", &crate::win32_bridge::decode_codepage(&raw));
        }
        ("POST", "/shell/run-elevated") => {
            let v = body_json();
            let script = v["script"].as_str().unwrap_or("");
            let timeout_ms = v["timeoutMs"].as_u64().unwrap_or(120_000);
            respond(&mut stream, "200 OK", &crate::win32_bridge::run_elevated(script, timeout_ms));
        }
        _ => respond(&mut stream, "404 Not Found", &serde_json::json!({ "error": "unknown route" })),
    }
}

const STALE_TEMP_UPDATE_AGE: Duration = Duration::from_secs(24 * 3600);

/// Sweep stale `strata-app-update-*` temporary installer folders older than `max_age`.
pub(crate) fn sweep_stale_temp_updates(temp_dir: &Path, now: std::time::SystemTime, max_age: Duration) -> usize {
    let Ok(entries) = std::fs::read_dir(temp_dir) else { return 0 };
    let mut removed = 0usize;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else { continue };
        if !name_str.starts_with("strata-app-update-") {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
            continue;
        }
        let is_stale = meta
            .modified()
            .ok()
            .and_then(|m| now.duration_since(m).ok())
            .map(|age| age > max_age)
            .unwrap_or(false);
        if is_stale && std::fs::remove_dir_all(entry.path()).is_ok() {
            removed += 1;
        }
    }
    removed
}

/// Open the bridge on a free loopback port. Returns None if the listener cannot be bound (the app then simply has no
/// in-app update; the Terminal's `strata update --app` still works).
pub fn start(app: &AppHandle, token: String, host_port: u16) -> Option<Bridge> {
    let listener = TcpListener::bind(("127.0.0.1", 0)).ok()?;
    let port = listener.local_addr().ok()?.port();
    let progress = Arc::new(Mutex::new(Progress::default()));
    let staged = Arc::new(Mutex::new(None));
    let app = app.clone();
    let secret = token.clone();
    std::thread::spawn(move || {
        let _ = sweep_stale_temp_updates(&std::env::temp_dir(), std::time::SystemTime::now(), STALE_TEMP_UPDATE_AGE);
        for stream in listener.incoming().flatten() {
            let app = app.clone();
            let secret = secret.clone();
            let progress = progress.clone();
            let staged = staged.clone();
            std::thread::spawn(move || {
                handle(stream, &app, &secret, host_port, &progress, &staged);
            });
        }
    });
    Some(Bridge { url: format!("http://127.0.0.1:{port}"), token })
}

/// The file that tells the next App Host why the installer could not be started (#10194).
pub(crate) const FAILURE_FILE: &str = "app-update-failure.json";

/// Windows' own words for the errors a refused installer start gives, in plain English with the number kept: "(Windows error 4551)". Anything else keeps the
/// system's text. A person (and a bug report) gets the real reason, not only "the old version started again".
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn plain_os_reason(err: &std::io::Error) -> String {
    let words = match err.raw_os_error() {
        Some(4551) | Some(4552) | Some(1260) => Some("Windows blocked the installer under an application control policy (Smart App Control, App Control for Business or AppLocker)".to_string()),
        Some(225) | Some(226) => Some("the installer was blocked by security software (Windows reported a virus or unwanted software)".to_string()),
        Some(5) => Some("Windows denied access to the installer file".to_string()),
        Some(740) => Some("the installer needs administrator rights".to_string()),
        Some(193) | Some(216) => Some("the installer file is not a valid Windows program (it may be incomplete or damaged)".to_string()),
        Some(2) | Some(3) => Some("the installer file could not be found (security software may have removed it)".to_string()),
        Some(32) | Some(33) => Some("the installer file is in use by another program (a virus scanner may still be reading it)".to_string()),
        _ => None,
    };
    match (words, err.raw_os_error()) {
        (Some(w), Some(code)) => format!("{w} (Windows error {code})"),
        (None, Some(code)) => format!("{err} (Windows error {code})"),
        (_, None) => err.to_string(),
    }
}

/// Write the reason an app update could not start its installer, for the next host (which reads it at start, says it in the update job and deletes it).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn write_failure_record(dir: &Path, from: &str, to: &str, reason: &str) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let path = dir.join(FAILURE_FILE);
    let body = serde_json::json!({ "from": from, "to": to, "reason": reason, "at": at });
    std::fs::write(&path, body.to_string())?;
    Ok(path)
}

/// Environment for the App Host: where the bridge is, which app version this is.
#[allow(dead_code)]
pub fn apply_env(cmd: &mut std::process::Command, app: &AppHandle, bridge: Option<&Bridge>) {
    cmd.env("STRATA_APP_VERSION", app.package_info().version.to_string());
    let failure = crate::desktoplog::data_dir().join(FAILURE_FILE);
    if failure.is_file() {
        cmd.env("STRATA_APP_UPDATE_FAILURE_FILE", &failure);
    }
    if let Some(bridge) = bridge {
        cmd.env("STRATA_SHELL_BRIDGE", &bridge.url).env("STRATA_SHELL_TOKEN", &bridge.token);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_comparison_needs_every_byte() {
        assert!(same("abc123", "abc123"));
        assert!(!same("abc123", "abc124"));
        assert!(!same("abc123", "abc12"));
        assert!(!same("", "x"));
    }

    #[test]
    fn window_action_accepts_only_known_chrome_commands() {
        for ok in ["drag", "minimize", "toggle-maximize", "close", " drag "] {
            assert!(parse_window_action(ok).is_some(), "{ok}");
        }
        for bad in ["", "maximize", "eval", "quit", "destroy", "drag;close"] {
            assert!(parse_window_action(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn progress_reports_idle_until_something_starts() {
        let idle = Progress::default().json();
        assert_eq!(idle["state"], "idle");
        let p = Progress { state: "downloading", downloaded: 10, total: 100, version: Some("0.2.0".into()), package:None, error: None };
        assert_eq!(p.json()["downloaded"], 10);
        assert_eq!(p.json()["version"], "0.2.0");
    }

    #[test]
    fn only_https_or_loopback_endpoints_may_override_the_configured_one() {
        for (value, ok) in [
            ("https://updates.example.com/latest.json", true),
            ("http://127.0.0.1:19080/app/latest.json", true),
            ("http://localhost:19080/latest.json", true),
            ("http://example.com/latest.json", false),
            ("file:///etc/passwd", false),
        ] {
            std::env::set_var(ENDPOINT_ENV, value);
            assert_eq!(endpoint_override().is_some(), ok, "{value}");
        }
        std::env::remove_var(ENDPOINT_ENV);
        assert!(endpoint_override().is_none());
    }

    #[test]
    fn install_path_mismatch_normalizes_case_slashes_and_verbatim_prefix() {
        assert!(!install_path_mismatch(
            Some(Path::new(r"\\?\C:\Strata\App\")),
            Some(Path::new(r#""c:/strata/app""#))
        ));
        assert!(install_path_mismatch(
            Some(Path::new(r"C:\Strata\App")),
            Some(Path::new(r"D:\Strata"))
        ));
        assert!(!install_path_mismatch(Some(Path::new(r"C:\Strata\App")), None));
        assert!(!install_path_mismatch(None, Some(Path::new(r"D:\Strata"))));
    }

    #[test]
    fn installer_cli_args_appends_unquoted_d_flag_for_safe_relocated_paths() {
        let temp = Path::new(r"C:\Users\alice\AppData\Local\Temp");
        let lad = Path::new(r"C:\Users\alice\AppData\Local");
        let (base, d_arg) = installer_cli_args(Some(Path::new(r"C:\Strata\My App\")), Some(temp), Some(lad));
        assert_eq!(base, vec!["/P", "/R", "/UPDATE"]);
        assert_eq!(d_arg.as_deref(), Some(r"/D=C:\Strata\My App"));

        // Temp folder, %LOCALAPPDATA%\Strata (user data), and paths with quotes are rejected.
        assert_eq!(installer_cli_args(Some(Path::new(r"C:\Users\alice\AppData\Local\Temp\test")), Some(temp), Some(lad)).1, None);
        assert_eq!(installer_cli_args(Some(Path::new(r"C:\Users\alice\AppData\Local\Strata")), Some(temp), Some(lad)).1, None);
        assert_eq!(installer_cli_args(Some(Path::new(r#"C:\Bad"Dir"#)), Some(temp), Some(lad)).1, None);
    }

    #[test]
    fn custom_profile_env_vars_detects_active_launcher_overrides() {
        std::env::set_var("STRATA_MODELS_DIR", r"C:\Strata\Models");
        let vars = custom_profile_env_vars();
        assert!(vars.iter().any(|v| v == "STRATA_MODELS_DIR"), "{vars:?}");
        std::env::remove_var("STRATA_MODELS_DIR");
    }

    #[test]
    fn nsis_install_section_stops_own_processes_before_extract() {
        let nsi = include_str!("../nsis/installer.nsi");
        let install_start = nsi.find("Section Install").expect("Section Install missing");
        let section = &nsi[install_start..];
        let stop_at = section.find("!insertmacro StrataStopOwnProcesses \"$INSTDIR\"").expect("StrataStopOwnProcesses missing in Section Install");
        let copy_at = section.find("File \"${MAINBINARYSRCPATH}\"").expect("MAINBINARYSRCPATH missing in Section Install");
        assert!(stop_at < copy_at, "StrataStopOwnProcesses must run before extracting files");
    }

    #[test]
    fn a_download_that_receives_nothing_for_the_limit_is_stalled_one_that_moves_is_not() {
        let t0 = std::time::Instant::now();
        let limit = Duration::from_secs(120);
        let mut seen = (0u64, t0);
        assert!(!download_stalled(&mut seen, 0, t0 + Duration::from_secs(119), limit), "just under the limit");
        assert!(download_stalled(&mut seen, 0, t0 + Duration::from_secs(120), limit), "no byte at all for the limit");
        // bytes arriving restart the clock, however long the whole download takes
        let mut seen = (0u64, t0);
        for step in 1..=10u64 {
            assert!(!download_stalled(&mut seen, step * 1000, t0 + Duration::from_secs(step * 100), limit));
        }
        assert!(!download_stalled(&mut seen, 10_000, t0 + Duration::from_secs(1100), limit));
        assert!(download_stalled(&mut seen, 10_000, t0 + Duration::from_secs(1120), limit), "stopped after moving");
    }

    #[test]
    fn stale_temp_update_folders_are_swept_while_fresh_ones_stay() {
        let root = std::env::temp_dir().join(format!("strata-updater-sweep-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let stale = root.join("strata-app-update-0.2.20");
        let fresh = root.join("strata-app-update-0.2.23");
        let unrelated = root.join("other-folder");
        std::fs::create_dir_all(&stale).unwrap();
        std::fs::create_dir_all(&fresh).unwrap();
        std::fs::create_dir_all(&unrelated).unwrap();
        //Simulate `now` 25 hours in the future for `stale`, then test both thresholds.
        let future = std::time::SystemTime::now() + Duration::from_secs(25 * 3600);
        assert_eq!(sweep_stale_temp_updates(&root, std::time::SystemTime::now(), STALE_TEMP_UPDATE_AGE), 0);
        assert!(stale.exists() && fresh.exists());
        assert_eq!(sweep_stale_temp_updates(&root, future, STALE_TEMP_UPDATE_AGE), 2);
        assert!(!stale.exists() && !fresh.exists() && unrelated.exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    // #10194: the installer could not be started (a user saw WinError 4551) and only "the old version started again" reached the person.
    #[test]
    fn a_refused_installer_start_says_why_with_the_windows_error_number() {
        let blocked = plain_os_reason(&std::io::Error::from_raw_os_error(4551));
        assert!(blocked.contains("application control policy") && blocked.contains("Smart App Control") && blocked.ends_with("(Windows error 4551)"), "{blocked}");
        let bad = plain_os_reason(&std::io::Error::from_raw_os_error(193));
        assert!(bad.contains("not a valid Windows program") && bad.ends_with("(Windows error 193)"), "{bad}");
        let wrong_machine = plain_os_reason(&std::io::Error::from_raw_os_error(216));      // what a damaged "installer" gave on Windows 11 (strix, 12-18)
        assert!(wrong_machine.contains("not a valid Windows program") && wrong_machine.ends_with("(Windows error 216)"), "{wrong_machine}");
        assert!(plain_os_reason(&std::io::Error::from_raw_os_error(225)).contains("security software"));
        assert!(plain_os_reason(&std::io::Error::from_raw_os_error(5)).contains("denied access"));
        assert!(plain_os_reason(&std::io::Error::from_raw_os_error(740)).contains("administrator"));
        assert!(plain_os_reason(&std::io::Error::from_raw_os_error(32)).contains("in use"));
        // an error with no OS number keeps its own text; one we have no words for keeps the system's text and the number
        assert_eq!(plain_os_reason(&std::io::Error::new(std::io::ErrorKind::Other, "boom")), "boom");
        assert!(plain_os_reason(&std::io::Error::from_raw_os_error(1234)).ends_with("(Windows error 1234)"));
    }

    // The release build aborts on a panic (catch_unwind cannot help): the path and argument handling of the installer start must give an answer for any text.
    #[test]
    fn the_installer_target_and_arguments_never_panic_on_odd_paths() {
        for odd in ["", "C", "C:", "C:\\", "c:/", "é:\\x", "日本語", "\\\\", "\\\\?\\", "\\\\?\\UNC\\", "\"", "C:\\a\"b", "C:\\line\nbreak", "ü", "\u{1F600}:\\x"] {
            let _ = safe_installer_target_dir(Path::new(odd), Some(Path::new("C:\\Temp")), Some(Path::new("C:\\Users\\x\\AppData\\Local")));
            let _ = installer_cli_args(Some(Path::new(odd)), None, None);
            let _ = normalize_install_dir(odd);
        }
        assert_eq!(safe_installer_target_dir(Path::new("D:\\Apps\\Strata"), None, None).as_deref(), Some("D:\\Apps\\Strata"));
        assert_eq!(safe_installer_target_dir(Path::new("D:/Apps/Strata/"), None, None).as_deref(), Some("D:/Apps/Strata"));
        assert!(safe_installer_target_dir(Path::new("C"), None, None).is_none() || Path::new("C").is_absolute());
    }

    #[test]
    fn the_progress_lock_is_taken_even_after_a_thread_panicked_while_holding_it() {
        let progress = Arc::new(Mutex::new(Progress::default()));
        let other = progress.clone();
        let _ = std::thread::spawn(move || {
            let _held = other.lock().unwrap();
            panic!("a thread dies holding the lock");
        })
        .join();
        assert!(progress.is_poisoned());
        lock_progress(&progress).state = "installing";
        assert_eq!(lock_progress(&progress).state, "installing");
    }

    #[test]
    fn the_failure_record_names_both_versions_and_the_reason_for_the_next_host() {
        let root = std::env::temp_dir().join(format!("strata-updater-failure-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let path = write_failure_record(&root, "0.2.33", "0.2.34", "could not start the installer: blocked (Windows error 4551)").unwrap();
        assert_eq!(path.file_name().unwrap(), FAILURE_FILE);
        let value: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!((value["from"].as_str(), value["to"].as_str()), (Some("0.2.33"), Some("0.2.34")));
        assert!(value["reason"].as_str().unwrap().contains("4551") && value["at"].as_u64().unwrap() > 0);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn windows_proxy_server_parser_handles_plain_and_per_protocol_entries() {
        assert_eq!(parse_windows_proxy_server("127.0.0.1:7890", "https").as_deref(), Some("http://127.0.0.1:7890"));
        assert_eq!(
            parse_windows_proxy_server("http=127.0.0.1:8080;https=127.0.0.1:8443;socks=127.0.0.1:1080", "https").as_deref(),
            Some("http://127.0.0.1:8443")
        );
        assert_eq!(
            parse_windows_proxy_server("http=127.0.0.1:8080;https=127.0.0.1:8443", "http").as_deref(),
            Some("http://127.0.0.1:8080")
        );
        assert_eq!(
            parse_windows_proxy_server("http=127.0.0.1:7890", "https").as_deref(),
            Some("http://127.0.0.1:7890")
        );
        assert_eq!(parse_windows_proxy_server("socks=127.0.0.1:1080", "https"), None);
        assert_eq!(parse_windows_proxy_server("socks5://127.0.0.1:1080", "https"), None);
        assert_eq!(parse_windows_proxy_server("", "https"), None);
    }

    // #12974: url::Url drops default ports (:80 for http, :443 for https), causing Python urllib to dial the target port.
    #[test]
    fn windows_proxy_server_parser_preserves_explicit_default_ports() {
        assert_eq!(parse_windows_proxy_server("127.0.0.1:80", "https").as_deref(), Some("http://127.0.0.1:80"));
        assert_eq!(parse_windows_proxy_server("http://127.0.0.1:80", "http").as_deref(), Some("http://127.0.0.1:80"));
        assert_eq!(parse_windows_proxy_server("https://127.0.0.1:443", "https").as_deref(), Some("https://127.0.0.1:443"));
        assert_eq!(parse_windows_proxy_server("http=127.0.0.1:80;https=127.0.0.1:80", "http").as_deref(), Some("http://127.0.0.1:80"));
        assert_eq!(parse_windows_proxy_server("http=127.0.0.1:80;https=127.0.0.1:80", "https").as_deref(), Some("http://127.0.0.1:80"));
        assert_eq!(parse_windows_proxy_server("[::1]:80", "http").as_deref(), Some("http://[::1]:80"));
        assert_eq!(parse_windows_proxy_server("https://[::1]:443", "https").as_deref(), Some("https://[::1]:443"));
        assert_eq!(parse_windows_proxy_server("http://[::1]", "http").as_deref(), Some("http://[::1]"));
        assert_eq!(parse_windows_proxy_server("http://127.0.0.1", "http").as_deref(), Some("http://127.0.0.1"));
        assert_eq!(parse_windows_proxy_server("http://127.0.0.1/path:80", "http").as_deref(), Some("http://127.0.0.1/path:80"));
        assert_eq!(parse_windows_proxy_server("http://user:80@127.0.0.1", "http").as_deref(), Some("http://user:80@127.0.0.1"));
        assert_eq!(parse_windows_proxy_server("http://user:pass@127.0.0.1:80", "http").as_deref(), Some("http://user:pass@127.0.0.1:80"));
        assert_eq!(parse_windows_proxy_server("127.0.0.1:7890", "https").as_deref(), Some("http://127.0.0.1:7890"));
    }

    #[test]
    fn proxy_bypass_honors_loopback_local_and_wildcards() {
        assert!(proxy_bypassed("127.0.0.1", ""));
        assert!(proxy_bypassed("localhost", ""));
        assert!(proxy_bypassed("::1", ""));
        assert!(proxy_bypassed("intranet", "<local>"));
        assert!(!proxy_bypassed("github.com", "<local>"));
        assert!(proxy_bypassed("api.github.com", "*.github.com;*.internal"));
        assert!(proxy_bypassed("github.com", ".github.com"));
        assert!(!proxy_bypassed("huggingface.co", "*.github.com;<local>"));
        assert_eq!(
            windows_override_to_no_proxy("localhost;127.0.0.1;*.corp.local;<local>"),
            vec!["localhost", "127.0.0.1", ".corp.local"]
        );
    }
}
