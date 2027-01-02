//! Linux: whether the window turns WebKitGTK's DMA-BUF renderer off (#5417, #11893, #12768).
//!
//! WebKitGTK's DMA-BUF renderer shows a blank or crashing window on several NVIDIA + Wayland desktops (tauri-apps/tauri#9394)
//! and on some virtual GPUs. `WEBKIT_DISABLE_DMABUF_RENDERER=1` avoids that, but it turns hardware acceleration off for the
//! whole window: every repaint is a full frame in shared memory, and on a 4K desktop typing and scrolling ran in slow motion.
//!
//! Rules:
//! - Cards whose connectors are all disconnected (a connectorless virtual KMS device, a writeback-only card) cannot be the one
//!   the window renders to, so their drivers do not veto hardware acceleration (#11893).
//! - On NVIDIA + Wayland with bundled WebKitGTK 2.50.4 (#12768), setting `WEBKIT_DISABLE_DMABUF_RENDERER=0`,
//!   `WEBKIT_FORCE_DMABUF_RENDERER=1`, and `WEBKIT_DMABUF_RENDERER_FORCE_SHM=1` keeps the GPU threaded compositor active
//!   while presenting via shared memory (avoiding NVIDIA explicit-sync DMA-BUF stalls), backed by the supervisor's one-shot
//!   early-crash fallback to CPU drawing (`WEBKIT_DISABLE_DMABUF_RENDERER=1`).
//! - On NVIDIA + X11 (in Automatic mode), virtual GPUs, unknown drivers, or unreadable sysfs, software rendering stays safe.
//! - Anyone who sets `WEBKIT_DISABLE_DMABUF_RENDERER` themselves keeps their choice.
#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use std::fs;
use std::path::Path;
use std::time::Duration;

/// Kernel drivers whose DMA-BUF renderer works directly in WebKitGTK.
const DMABUF_OK: &[&str] = &["amdgpu", "radeon", "i915", "xe"];

/// Kernel drivers accepted for the NVIDIA + Wayland SHM-presentation GPU path (#12768).
const DMABUF_OR_NVIDIA_OK: &[&str] = &["amdgpu", "radeon", "i915", "xe", "nvidia", "nvidia-drm"];

/// How long after startup a non-zero exit of a GPU-drawn window triggers a one-time CPU retry (#11733).
pub const GPU_CRASH_FALLBACK_WINDOW: Duration = Duration::from_secs(30);

/// Saved user preference (`shell-prefs.json` -> `"windowDrawing"`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WindowDrawing {
    #[default]
    Auto,
    Gpu,
    Cpu,
}

impl WindowDrawing {
    pub fn from_str_opt(value: &str) -> Option<Self> {
        match value {
            "auto" => Some(Self::Auto),
            "gpu" => Some(Self::Gpu),
            "cpu" => Some(Self::Cpu),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gpu => "gpu",
            Self::Cpu => "cpu",
        }
    }
}

/// True when the current Linux desktop session is Wayland.
pub fn is_wayland_session(wayland_display: Option<&str>, session_type: Option<&str>) -> bool {
    wayland_display.map(str::trim).is_some_and(|v| !v.is_empty())
        || session_type
            .map(|v| v.trim().eq_ignore_ascii_case("wayland"))
            .unwrap_or(false)
}

pub fn is_wayland_here() -> bool {
    is_wayland_session(
        std::env::var("WAYLAND_DISPLAY").ok().as_deref(),
        std::env::var("XDG_SESSION_TYPE").ok().as_deref(),
    )
}

/// The decision from what the system shows: `nvidia` = the NVIDIA kernel module is loaded; `drivers` = the kernel driver of
/// each DRM card that drives a display. Turn the raw DMA-BUF renderer off unless every display card is driven by an AMD/Intel
/// driver and NVIDIA is absent.
pub fn disable_dmabuf(nvidia: bool, drivers: &[String]) -> bool {
    nvidia || drivers.is_empty() || drivers.iter().any(|d| !DMABUF_OK.contains(&d.as_str()))
}

/// True when an NVIDIA + Wayland desktop can use WebKitGTK's GPU threaded compositor with SHM presentation (#12768)
/// (every active display card is NVIDIA/AMD/Intel; virtual/unknown display cards still stay on CPU).
pub fn use_nvidia_wayland_shm(nvidia: bool, wayland: bool, drivers: &[String]) -> bool {
    nvidia
        && wayland
        && !drivers.is_empty()
        && drivers.iter().all(|d| DMABUF_OR_NVIDIA_OK.contains(&d.as_str()))
}

/// Linux: decide whether to set `WEBKIT_DISABLE_DMABUF_RENDERER` on the window process.
/// Returns `None` when the user already set the environment variable (explicit env var always wins),
/// `Some(true)` to force CPU rendering (`WEBKIT_DISABLE_DMABUF_RENDERER=1`),
/// or `Some(false)` to keep GPU rendering enabled.
pub fn dmabuf_env_override(env_already_set: bool, choice: WindowDrawing, nvidia: bool, drivers: &[String]) -> Option<bool> {
    if env_already_set {
        return None;
    }
    let disable = match choice {
        WindowDrawing::Cpu => true,
        WindowDrawing::Gpu => false,
        WindowDrawing::Auto => disable_dmabuf(nvidia, drivers),
    };
    Some(disable)
}

/// Linux: WebKitGTK environment variables to set for the window process (#12768, #11733, #5417).
/// Returns an empty list when the user explicitly set `WEBKIT_DISABLE_DMABUF_RENDERER`.
pub fn webkit_env_vars(
    env_already_set: bool,
    choice: WindowDrawing,
    nvidia: bool,
    wayland: bool,
    drivers: &[String],
) -> Vec<(&'static str, &'static str)> {
    if env_already_set {
        return Vec::new();
    }
    match choice {
        WindowDrawing::Cpu => vec![("WEBKIT_DISABLE_DMABUF_RENDERER", "1")],
        WindowDrawing::Gpu => {
            if nvidia && wayland {
                vec![
                    ("WEBKIT_DISABLE_DMABUF_RENDERER", "0"),
                    ("WEBKIT_FORCE_DMABUF_RENDERER", "1"),
                    ("WEBKIT_DMABUF_RENDERER_FORCE_SHM", "1"),
                ]
            } else {
                vec![("WEBKIT_DISABLE_DMABUF_RENDERER", "0")]
            }
        }
        WindowDrawing::Auto => {
            if !disable_dmabuf(nvidia, drivers) {
                Vec::new()
            } else if use_nvidia_wayland_shm(nvidia, wayland, drivers) {
                vec![
                    ("WEBKIT_DISABLE_DMABUF_RENDERER", "0"),
                    ("WEBKIT_FORCE_DMABUF_RENDERER", "1"),
                    ("WEBKIT_DMABUF_RENDERER_FORCE_SHM", "1"),
                ]
            } else {
                vec![("WEBKIT_DISABLE_DMABUF_RENDERER", "1")]
            }
        }
    }
}

/// Linux: whether the window process will use GPU drawing given any user `WEBKIT_DISABLE_DMABUF_RENDERER` value,
/// the saved `WindowDrawing` preference, Wayland session status, and detected kernel drivers.
pub fn effective_uses_gpu_wayland(
    env_value: Option<&str>,
    choice: WindowDrawing,
    nvidia: bool,
    wayland: bool,
    drivers: &[String],
) -> bool {
    if let Some(raw) = env_value {
        let v = raw.trim().to_ascii_lowercase();
        return matches!(v.as_str(), "" | "0" | "false" | "no" | "off");
    }
    match choice {
        WindowDrawing::Cpu => false,
        WindowDrawing::Gpu => true,
        WindowDrawing::Auto => !disable_dmabuf(nvidia, drivers) || use_nvidia_wayland_shm(nvidia, wayland, drivers),
    }
}

/// Linux: whether the window process will use GPU drawing (X11 / non-Wayland helper kept for compatibility).
pub fn effective_uses_gpu(env_value: Option<&str>, choice: WindowDrawing, nvidia: bool, drivers: &[String]) -> bool {
    effective_uses_gpu_wayland(env_value, choice, nvidia, false, drivers)
}

/// Whether a crashed window process should be retried once with CPU rendering before falling back to browser mode.
pub fn should_retry_with_cpu(using_gpu: bool, retried_with_cpu: bool, uptime: Duration) -> bool {
    using_gpu && !retried_with_cpu && uptime <= GPU_CRASH_FALLBACK_WINDOW
}

/// Base WebView2 browser arguments on Windows (#10105 / #9312):
/// - Preserves wry's default `--disable-features` entries (`msWebOOUI`, `msPdfOOUI`, `msSmartScreenProtection`)
/// - Disables `msSpeechRecognitionServiceUseCetoService` so SpeechRecognition uses the working legacy endpoint
///   instead of hitting HTTP 403 on `wss://api.msedgeservices.com` (fixes desktop dictation)
/// - Preserves wry's `--autoplay-policy=no-user-gesture-required` so the finish sound still plays
pub const WEBVIEW2_BASE_ARGS: &str =
    "--disable-features=msWebOOUI,msPdfOOUI,msSmartScreenProtection,msSpeechRecognitionServiceUseCetoService --autoplay-policy=no-user-gesture-required";

/// Windows WebView2: append `--disable-gpu` to `WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS` when `WindowDrawing::Cpu` is chosen.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub fn webview2_browser_args(existing: Option<&str>, choice: WindowDrawing) -> Option<String> {
    if choice != WindowDrawing::Cpu {
        return None;
    }
    let base = existing.unwrap_or("").trim();
    if base.split_whitespace().any(|tok| tok.eq_ignore_ascii_case("--disable-gpu")) {
        return None;
    }
    if base.is_empty() {
        Some("--disable-gpu".to_string())
    } else {
        Some(format!("{base} --disable-gpu"))
    }
}

/// Windows WebView2: full consistent browser arguments shared by main, helper, and monitor webviews (#10105).
/// Combines `WEBVIEW2_BASE_ARGS`, optional user `WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS`, and `--disable-gpu` in CPU mode
/// without duplicating flags, so every webview sharing the data directory gets identical arguments.
pub fn webview2_all_browser_args(existing: Option<&str>, choice: WindowDrawing) -> String {
    let mut parts: Vec<String> = vec![WEBVIEW2_BASE_ARGS.to_string()];
    if let Some(raw) = existing {
        for tok in raw.split_whitespace() {
            if tok.eq_ignore_ascii_case("--autoplay-policy=no-user-gesture-required") {
                continue;
            }
            if let Some(feats) = tok.strip_prefix("--disable-features=") {
                // Merge any extra caller-requested features into the single --disable-features flag.
                let mut current: Vec<String> = parts[0]
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .strip_prefix("--disable-features=")
                    .unwrap_or("")
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect();
                for f in feats.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    if !current.iter().any(|x| x.eq_ignore_ascii_case(f)) {
                        current.push(f.to_string());
                    }
                }
                parts[0] = format!(
                    "--disable-features={} --autoplay-policy=no-user-gesture-required",
                    current.join(",")
                );
                continue;
            }
            if !parts.iter().any(|p| p.eq_ignore_ascii_case(tok)) {
                parts.push(tok.to_string());
            }
        }
    }
    if choice == WindowDrawing::Cpu && !parts.iter().any(|p| p.eq_ignore_ascii_case("--disable-gpu")) {
        parts.push("--disable-gpu".to_string());
    }
    parts.join(" ")
}

/// The kernel drivers of the DRM cards under `sys` (`/sys` on a real system) that drive a display: the name the link
/// `class/drm/cardN/device/driver` points to. Connector entries (`card0-DP-1`) and render nodes are not cards, and neither
/// is a card whose connectors are all disconnected: it cannot be the one the window renders to, so its driver must not
/// veto the DMA-BUF path (#11893). A card with no connector entries at all is kept: its status cannot be read, and the safe
/// answer keeps it.
pub fn drm_drivers(sys: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(sys.join("class/drm")) else { return out };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix("card") else { continue };
        if rest.is_empty() || !rest.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        if !card_drives_display(sys, &name) {
            continue;
        }
        let driver = entry.path().join("device/driver");
        let target = fs::read_link(&driver).ok().and_then(|t| t.file_name().map(|n| n.to_string_lossy().into_owned()));
        // A card whose driver cannot be read counts as unknown, so the safe renderer stays.
        out.push(target.unwrap_or_default());
    }
    out.sort();
    out
}

/// Whether a card drives a display: one of its connectors reports `connected`. Connector entries are siblings of the card
/// directories under `class/drm` (`card2-HDMI-A-2`); a card with no connector entries at all counts as driving one, since
/// its status cannot be read and the safe answer keeps it (#11893).
fn card_drives_display(sys: &Path, card: &str) -> bool {
    let Ok(entries) = fs::read_dir(sys.join("class/drm")) else { return true };
    let prefix = format!("{card}-");
    let mut seen_connector = false;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with(&prefix) {
            continue;
        }
        seen_connector = true;
        let status = entry.path().join("status");
        if let Ok(text) = fs::read_to_string(status) {
            if text.trim() == "connected" {
                return true;
            }
        }
    }
    !seen_connector
}

/// The NVIDIA kernel module is loaded (`/sys/module/nvidia`).
pub fn nvidia_loaded(sys: &Path) -> bool {
    sys.join("module/nvidia").is_dir()
}

/// The whole decision for the system under `sys`.
#[allow(dead_code)]
pub fn disable_dmabuf_here(sys: &Path) -> bool {
    disable_dmabuf(nvidia_loaded(sys), &drm_drivers(sys))
}

/// The Linux override decision for the system under `sys`.
pub fn dmabuf_env_override_here(env_already_set: bool, choice: WindowDrawing, sys: &Path) -> Option<bool> {
    dmabuf_env_override(env_already_set, choice, nvidia_loaded(sys), &drm_drivers(sys))
}

/// The full Linux WebKitGTK env vars for the system under `sys`.
pub fn webkit_env_vars_here(env_already_set: bool, choice: WindowDrawing, sys: &Path) -> Vec<(&'static str, &'static str)> {
    webkit_env_vars(env_already_set, choice, nvidia_loaded(sys), is_wayland_here(), &drm_drivers(sys))
}

/// Whether the Linux system under `sys` will draw with the GPU.
pub fn effective_uses_gpu_here(env_value: Option<&str>, choice: WindowDrawing, sys: &Path) -> bool {
    effective_uses_gpu_wayland(env_value, choice, nvidia_loaded(sys), is_wayland_here(), &drm_drivers(sys))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(names: &[&str]) -> Vec<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn radeon_and_intel_keep_hardware_acceleration() {
        assert!(!disable_dmabuf(false, &v(&["amdgpu"])));
        assert!(!disable_dmabuf(false, &v(&["i915"])));
        assert!(!disable_dmabuf(false, &v(&["amdgpu", "i915"])));
        assert!(!disable_dmabuf(false, &v(&["xe"])));
    }

    #[test]
    fn nvidia_virtual_unknown_or_unreadable_keep_the_safe_renderer() {
        assert!(disable_dmabuf(true, &v(&["amdgpu"])), "a hybrid laptop with the NVIDIA driver loaded");
        assert!(disable_dmabuf(false, &v(&["nouveau"])));
        assert!(disable_dmabuf(false, &v(&["virtio-pci"])));
        assert!(disable_dmabuf(false, &v(&["vmwgfx"])));
        assert!(disable_dmabuf(false, &v(&["amdgpu", ""])), "one card without a readable driver");
        assert!(disable_dmabuf(false, &[]), "no card readable at all");
    }

    #[test]
    fn nvidia_wayland_uses_shm_accelerated_path_while_x11_and_virtual_stay_safe() {
        assert!(is_wayland_session(Some("wayland-0"), None));
        assert!(is_wayland_session(None, Some("wayland")));
        assert!(!is_wayland_session(None, Some("x11")));
        assert!(!is_wayland_session(Some(""), Some("x11")));

        // #12768: NVIDIA + Wayland uses SHM-presented GPU compositing in Auto and Gpu modes.
        let auto_nv_wl = webkit_env_vars(false, WindowDrawing::Auto, true, true, &v(&["nvidia"]));
        assert_eq!(
            auto_nv_wl,
            vec![
                ("WEBKIT_DISABLE_DMABUF_RENDERER", "0"),
                ("WEBKIT_FORCE_DMABUF_RENDERER", "1"),
                ("WEBKIT_DMABUF_RENDERER_FORCE_SHM", "1"),
            ]
        );
        assert!(effective_uses_gpu_wayland(None, WindowDrawing::Auto, true, true, &v(&["nvidia"])));

        // NVIDIA + X11 stays on software rendering in Auto mode.
        assert_eq!(
            webkit_env_vars(false, WindowDrawing::Auto, true, false, &v(&["nvidia"])),
            vec![("WEBKIT_DISABLE_DMABUF_RENDERER", "1")]
        );
        assert!(!effective_uses_gpu_wayland(None, WindowDrawing::Auto, true, false, &v(&["nvidia"])));

        // Virtual GPU on Wayland stays on software rendering in Auto mode.
        assert_eq!(
            webkit_env_vars(false, WindowDrawing::Auto, false, true, &v(&["virtio-pci"])),
            vec![("WEBKIT_DISABLE_DMABUF_RENDERER", "1")]
        );
        // Explicit Cpu choice always forces software rendering even on NVIDIA Wayland.
        assert_eq!(
            webkit_env_vars(false, WindowDrawing::Cpu, true, true, &v(&["nvidia"])),
            vec![("WEBKIT_DISABLE_DMABUF_RENDERER", "1")]
        );
        assert!(!effective_uses_gpu_wayland(None, WindowDrawing::Cpu, true, true, &v(&["nvidia"])));
        // Explicit user env always wins.
        assert!(webkit_env_vars(true, WindowDrawing::Auto, true, true, &v(&["nvidia"])).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn reads_the_cards_drivers_from_sysfs() {
        use std::os::unix::fs::symlink;
        let root = std::env::temp_dir().join(format!("strata-drm-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        for (card, driver) in [("card0", "hermes-kms"), ("card1", "amdgpu"), ("card2", "i915")] {
            let dev = root.join("class/drm").join(card).join("device");
            fs::create_dir_all(&dev).unwrap();
            fs::create_dir_all(root.join("bus/pci/drivers").join(driver)).unwrap();
            symlink(root.join("bus/pci/drivers").join(driver), dev.join("driver")).unwrap();
        }
        for (connector, status) in [("card0-Virtual-1", "disconnected"), ("card1-HDMI-A-1", "connected")] {
            let dir = root.join("class/drm").join(connector);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("status"), status).unwrap();
        }
        fs::create_dir_all(root.join("class/drm/renderD128")).unwrap();
        assert_eq!(drm_drivers(&root), v(&["amdgpu", "i915"]), "the disconnected virtual card is not counted");
        assert!(!disable_dmabuf_here(&root), "a display on amdgpu keeps hardware acceleration");
        fs::create_dir_all(root.join("module/nvidia")).unwrap();
        assert!(disable_dmabuf_here(&root));
        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn a_card_whose_only_connector_is_disconnected_does_not_count() {
        let root = std::env::temp_dir().join(format!("strata-drm-idle-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        use std::os::unix::fs::symlink;
        let dev = root.join("class/drm/card0/device");
        fs::create_dir_all(&dev).unwrap();
        fs::create_dir_all(root.join("bus/pci/drivers/nouveau")).unwrap();
        symlink(root.join("bus/pci/drivers/nouveau"), dev.join("driver")).unwrap();
        let conn = root.join("class/drm/card0-DP-1");
        fs::create_dir_all(&conn).unwrap();
        fs::write(conn.join("status"), "disconnected").unwrap();
        assert!(drm_drivers(&root).is_empty());
        assert!(disable_dmabuf_here(&root));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn an_unreadable_sysfs_keeps_the_safe_renderer() {
        let root = std::env::temp_dir().join(format!("strata-drm-none-{}", std::process::id()));
        assert!(drm_drivers(&root).is_empty());
        assert!(disable_dmabuf_here(&root));
    }

    #[test]
    fn window_drawing_preference_respects_explicit_env_var_first() {
        assert_eq!(WindowDrawing::from_str_opt("auto"), Some(WindowDrawing::Auto));
        assert_eq!(WindowDrawing::from_str_opt("gpu"), Some(WindowDrawing::Gpu));
        assert_eq!(WindowDrawing::from_str_opt("cpu"), Some(WindowDrawing::Cpu));
        assert_eq!(WindowDrawing::from_str_opt("opengl"), None);

        // Explicit env var ALWAYS wins regardless of saved preference.
        assert_eq!(dmabuf_env_override(true, WindowDrawing::Gpu, true, &v(&["nvidia"])), None);
        assert_eq!(dmabuf_env_override(true, WindowDrawing::Cpu, false, &v(&["amdgpu"])), None);
        assert_eq!(dmabuf_env_override(true, WindowDrawing::Auto, true, &v(&["amdgpu"])), None);

        // Without env var: GPU enables DMA-BUF even on NVIDIA; CPU disables even on Radeon; Auto uses detection.
        assert_eq!(dmabuf_env_override(false, WindowDrawing::Gpu, true, &v(&["nvidia"])), Some(false));
        assert_eq!(dmabuf_env_override(false, WindowDrawing::Cpu, false, &v(&["amdgpu"])), Some(true));
        assert_eq!(dmabuf_env_override(false, WindowDrawing::Auto, true, &v(&["amdgpu"])), Some(true));
        assert_eq!(dmabuf_env_override(false, WindowDrawing::Auto, false, &v(&["amdgpu"])), Some(false));

        assert!(effective_uses_gpu(Some("0"), WindowDrawing::Cpu, true, &v(&["nvidia"])));
        assert!(!effective_uses_gpu(Some("1"), WindowDrawing::Gpu, false, &v(&["amdgpu"])));
        assert!(effective_uses_gpu(None, WindowDrawing::Gpu, true, &v(&["nvidia"])));
        assert!(!effective_uses_gpu(None, WindowDrawing::Cpu, false, &v(&["amdgpu"])));
    }

    #[test]
    fn early_gpu_crash_retries_once_with_cpu_and_late_or_cpu_crashes_do_not() {
        assert!(should_retry_with_cpu(true, false, Duration::from_secs(2)));
        assert!(should_retry_with_cpu(true, false, GPU_CRASH_FALLBACK_WINDOW));
        assert!(!should_retry_with_cpu(true, true, Duration::from_secs(2)));
        assert!(!should_retry_with_cpu(false, false, Duration::from_secs(2)));
        assert!(!should_retry_with_cpu(true, false, GPU_CRASH_FALLBACK_WINDOW + Duration::from_secs(1)));
    }

    #[test]
    fn webview2_browser_args_adds_disable_gpu_only_for_cpu_mode() {
        assert_eq!(webview2_browser_args(None, WindowDrawing::Auto), None);
        assert_eq!(webview2_browser_args(None, WindowDrawing::Gpu), None);
        assert_eq!(webview2_browser_args(None, WindowDrawing::Cpu).as_deref(), Some("--disable-gpu"));
        assert_eq!(webview2_browser_args(Some("--lang=en-US"), WindowDrawing::Cpu).as_deref(), Some("--lang=en-US --disable-gpu"));
        assert_eq!(webview2_browser_args(Some("--disable-gpu --lang=en-US"), WindowDrawing::Cpu), None);
    }

    #[test]
    fn webview2_all_browser_args_disables_ceto_preserves_autoplay_and_merges_cpu_mode() {
        let auto = webview2_all_browser_args(None, WindowDrawing::Auto);
        assert!(auto.contains("msSpeechRecognitionServiceUseCetoService"), "{auto}");
        assert!(auto.contains("msWebOOUI,msPdfOOUI,msSmartScreenProtection"), "{auto}");
        assert!(auto.contains("--autoplay-policy=no-user-gesture-required"), "{auto}");
        assert!(!auto.contains("--disable-gpu"), "{auto}");

        let cpu = webview2_all_browser_args(Some("--lang=en-US --disable-features=FooBar"), WindowDrawing::Cpu);
        assert!(cpu.contains("msSpeechRecognitionServiceUseCetoService,FooBar"), "{cpu}");
        assert!(cpu.contains("--autoplay-policy=no-user-gesture-required"), "{cpu}");
        assert!(cpu.contains("--lang=en-US"), "{cpu}");
        assert!(cpu.contains("--disable-gpu"), "{cpu}");
    }
}
