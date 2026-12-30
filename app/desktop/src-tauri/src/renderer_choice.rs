//! Linux: whether the window turns WebKitGTK's DMA-BUF renderer off (#5417).
//!
//! WebKitGTK's DMA-BUF renderer shows a blank or crashing window on several NVIDIA + Wayland desktops (tauri-apps/tauri#9394)
//! and on some virtual GPUs. `WEBKIT_DISABLE_DMABUF_RENDERER=1` avoids that, but it turns hardware acceleration off for the
//! whole window: every repaint is a full frame in shared memory, and on a 4K Radeon desktop typing and scrolling ran in slow
//! motion. So it is set only where it is needed: when the NVIDIA driver is loaded, or when a graphics device is driven by
//! anything other than the AMD and Intel drivers whose DMA-BUF path works (a virtual GPU, an unknown driver, nothing
//! readable). Anyone who set the variable themselves keeps their choice; that check stays at the caller.
#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use std::fs;
use std::path::Path;
use std::time::Duration;

/// Kernel drivers whose DMA-BUF renderer works in WebKitGTK.
const DMABUF_OK: &[&str] = &["amdgpu", "radeon", "i915", "xe"];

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

/// The decision from what the system shows: `nvidia` = the NVIDIA kernel module is loaded; `drivers` = the kernel driver of
/// each DRM card. Turn the DMA-BUF renderer off unless every card is driven by a driver it works with and NVIDIA is absent.
pub fn disable_dmabuf(nvidia: bool, drivers: &[String]) -> bool {
    nvidia || drivers.is_empty() || drivers.iter().any(|d| !DMABUF_OK.contains(&d.as_str()))
}

/// Linux: decide whether to set `WEBKIT_DISABLE_DMABUF_RENDERER` on the window process.
/// Returns `None` when the user already set the environment variable (explicit env var always wins),
/// `Some(true)` to force CPU rendering (`WEBKIT_DISABLE_DMABUF_RENDERER=1`),
/// or `Some(false)` to keep GPU / DMA-BUF rendering enabled.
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

/// Linux: whether the window process will use GPU drawing given any user `WEBKIT_DISABLE_DMABUF_RENDERER` value,
/// the saved `WindowDrawing` preference, and detected kernel drivers.
pub fn effective_uses_gpu(env_value: Option<&str>, choice: WindowDrawing, nvidia: bool, drivers: &[String]) -> bool {
    if let Some(raw) = env_value {
        let v = raw.trim().to_ascii_lowercase();
        return matches!(v.as_str(), "" | "0" | "false" | "no" | "off");
    }
    !match choice {
        WindowDrawing::Cpu => true,
        WindowDrawing::Gpu => false,
        WindowDrawing::Auto => disable_dmabuf(nvidia, drivers),
    }
}

/// Whether a crashed window process should be retried once with CPU rendering before falling back to browser mode.
pub fn should_retry_with_cpu(using_gpu: bool, retried_with_cpu: bool, uptime: Duration) -> bool {
    using_gpu && !retried_with_cpu && uptime <= GPU_CRASH_FALLBACK_WINDOW
}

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

/// The DRM cards' kernel drivers under `sys` (`/sys` on a real system): the name the link `class/drm/cardN/device/driver`
/// points to. Connector entries (`card0-DP-1`) and render nodes are not cards.
pub fn drm_drivers(sys: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(sys.join("class/drm")) else { return out };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix("card") else { continue };
        if rest.is_empty() || !rest.chars().all(|c| c.is_ascii_digit()) {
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

/// Whether the Linux system under `sys` will draw with the GPU.
pub fn effective_uses_gpu_here(env_value: Option<&str>, choice: WindowDrawing, sys: &Path) -> bool {
    effective_uses_gpu(env_value, choice, nvidia_loaded(sys), &drm_drivers(sys))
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

    #[cfg(unix)]
    #[test]
    fn reads_the_cards_drivers_from_sysfs() {
        use std::os::unix::fs::symlink;
        let root = std::env::temp_dir().join(format!("strata-drm-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        for (card, driver) in [("card0", "amdgpu"), ("card1", "i915")] {
            let dev = root.join("class/drm").join(card).join("device");
            fs::create_dir_all(&dev).unwrap();
            fs::create_dir_all(root.join("bus/pci/drivers").join(driver)).unwrap();
            symlink(root.join("bus/pci/drivers").join(driver), dev.join("driver")).unwrap();
        }
        fs::create_dir_all(root.join("class/drm/card0-DP-1")).unwrap();
        fs::create_dir_all(root.join("class/drm/renderD128")).unwrap();
        assert_eq!(drm_drivers(&root), v(&["amdgpu", "i915"]));
        assert!(!disable_dmabuf_here(&root));
        fs::create_dir_all(root.join("module/nvidia")).unwrap();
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
}
