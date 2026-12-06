//! machine-guard core (Rust port).
//!
//! Behavioural parity with `core/guard.mjs` — the JS test vectors are the
//! contract. Pure decision logic plus platform swap readers; no I/O in the
//! decision path, no dependencies.
//!
//! Modes: `normal` (back-down ON), `performance` (OFF), `sport` (OFF, and
//! the host app's thermal guard is disregarded). In Normal mode only: swap
//! used >= 1024 MB OR power >= 28 W steps the effective cap down 0.5 GB at
//! most once per cooldown, never below the floor; recovery (swap < 512 MB
//! and power < 25 W, or power unreported) steps back up. Hysteresis between
//! the recover and trigger bands.

/// Default thresholds (mirrors GUARD_DEFAULTS in JS).
pub const SWAP_TRIGGER_MB: f64 = 1024.0;
pub const SWAP_RECOVER_MB: f64 = 512.0;
pub const POWER_TRIGGER_W: f64 = 28.0;
pub const POWER_RECOVER_W: f64 = 25.0;
pub const STEP_GB: f64 = 0.5;
pub const FLOOR_CAP_GB: f64 = 5.0;
pub const COOLDOWN_MS: u64 = 30_000;
pub const SPORT_ACK_WAIT_MS: u64 = 5_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Normal,
    Performance,
    Sport,
}

impl Mode {
    pub fn id(self) -> &'static str {
        match self {
            Mode::Normal => "normal",
            Mode::Performance => "performance",
            Mode::Sport => "sport",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Mode::Normal => "Normal mode",
            Mode::Performance => "Performance mode",
            Mode::Sport => "Sport+",
        }
    }
    pub fn preset_cap_gb(self) -> f64 {
        match self {
            Mode::Normal => 7.9,
            Mode::Performance | Mode::Sport => 12.0,
        }
    }
    pub fn backdown(self) -> bool {
        matches!(self, Mode::Normal)
    }
    pub fn thermal_guard(self) -> bool {
        !matches!(self, Mode::Sport)
    }
}

/// Normalise a mode string (tolerates the old "Leave space for my work"
/// name and "Sport+"). Unknown values fall back to Normal — the safe mode.
pub fn normalize_mode(value: &str) -> Mode {
    match value.trim().to_ascii_lowercase().as_str() {
        "performance" | "perf" => Mode::Performance,
        "sport" | "sport+" | "sport-plus" => Mode::Sport,
        _ => Mode::Normal,
    }
}

/// Milliseconds left before Sport+ may be enabled after its warning opened.
pub fn sport_ack_remaining_ms(opened_at_ms: u64, now_ms: u64) -> u64 {
    SPORT_ACK_WAIT_MS.saturating_sub(now_ms.saturating_sub(opened_at_ms))
}

pub fn sport_ack_ready(opened_at_ms: u64, now_ms: u64) -> bool {
    sport_ack_remaining_ms(opened_at_ms, now_ms) == 0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    StepDown,
    StepUp,
    Hold,
    Off,
}

impl Action {
    pub fn id(self) -> &'static str {
        match self {
            Action::StepDown => "step-down",
            Action::StepUp => "step-up",
            Action::Hold => "hold",
            Action::Off => "off",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Decision {
    pub mode: Mode,
    pub reduced_gb: f64,
    pub effective_cap_gb: f64,
    pub action: Action,
    pub reason: String,
    pub triggered_by: Vec<&'static str>,
}

/// One guard step. `power_w: None` = unreported (never triggers, counts as
/// recovered). `last_step_at_ms: 0` = never stepped (no cooldown).
pub fn decide_backdown(
    mode: Mode,
    swap_used_mb: Option<f64>,
    power_w: Option<f64>,
    reduced_gb: f64,
    preset_cap_gb: f64,
    now_ms: u64,
    last_step_at_ms: u64,
) -> Decision {
    let max_reduction = (preset_cap_gb - FLOOR_CAP_GB).max(0.0);
    let clamp = |v: f64| v.clamp(0.0, max_reduction);
    let mut reduced = clamp(clean(Some(reduced_gb)).unwrap_or(0.0));

    if !mode.backdown() {
        return Decision {
            mode,
            reduced_gb: 0.0,
            effective_cap_gb: preset_cap_gb,
            action: Action::Off,
            reason: "mode-no-backdown".into(),
            triggered_by: vec![],
        };
    }

    let swap = clean(swap_used_mb);
    let power = clean(power_w);

    let mut triggered: Vec<&'static str> = Vec::new();
    if let Some(s) = swap {
        if s >= SWAP_TRIGGER_MB {
            triggered.push("swap");
        }
    }
    if let Some(p) = power {
        if p >= POWER_TRIGGER_W {
            triggered.push("power");
        }
    }

    let in_cooldown = last_step_at_ms > 0 && now_ms.saturating_sub(last_step_at_ms) < COOLDOWN_MS;
    let held = |reason: &str, reduced_gb: f64, triggered_by: Vec<&'static str>| Decision {
        mode,
        reduced_gb,
        effective_cap_gb: preset_cap_gb - reduced_gb,
        action: Action::Hold,
        reason: reason.into(),
        triggered_by,
    };

    if !triggered.is_empty() {
        if in_cooldown {
            return held("cooldown", reduced, triggered);
        }
        if reduced >= max_reduction {
            return held("floor", reduced, triggered);
        }
        reduced = clamp(reduced + STEP_GB);
        return Decision {
            mode,
            reduced_gb: reduced,
            effective_cap_gb: preset_cap_gb - reduced,
            action: Action::StepDown,
            reason: triggered.join("+"),
            triggered_by: triggered,
        };
    }

    let swap_recovered = swap.map_or(true, |s| s < SWAP_RECOVER_MB);
    let power_recovered = power.map_or(true, |p| p < POWER_RECOVER_W);
    if reduced > 0.0 && swap_recovered && power_recovered {
        if in_cooldown {
            return held("cooldown", reduced, vec![]);
        }
        reduced = clamp(reduced - STEP_GB);
        return Decision {
            mode,
            reduced_gb: reduced,
            effective_cap_gb: preset_cap_gb - reduced,
            action: Action::StepUp,
            reason: "recovered".into(),
            triggered_by: vec![],
        };
    }

    held(
        if reduced > 0.0 { "recovery-band" } else { "within-thresholds" },
        reduced,
        vec![],
    )
}

fn clean(v: Option<f64>) -> Option<f64> {
    v.filter(|n| n.is_finite() && *n >= 0.0)
}

/// Parse macOS `sysctl vm.swapusage` output → swap used MB.
/// e.g. "total = 2048.00M  used = 1024.50M  encrypted = ..."
pub fn parse_swap_usage_mb(text: &str) -> Option<f64> {
    let idx = text.find("used")?;
    let rest = &text[idx + 4..];
    let rest = rest.trim_start_matches(|c| c == ' ' || c == '=');
    let num_end = rest
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(rest.len());
    let value: f64 = rest[..num_end].parse().ok()?;
    if !value.is_finite() || value < 0.0 {
        return None;
    }
    let unit = rest[num_end..].chars().next().unwrap_or('M');
    let factor = match unit.to_ascii_uppercase() {
        'K' => 1.0 / 1024.0,
        'G' => 1024.0,
        'T' => 1024.0 * 1024.0,
        _ => 1.0,
    };
    Some(value * factor)
}

/// Parse Linux /proc/meminfo → swap used MB ((SwapTotal−SwapFree) kB→MB).
pub fn parse_linux_swap_used_mb(text: &str) -> Option<f64> {
    let total = meminfo_field_kb(text, "SwapTotal:")?;
    let free = meminfo_field_kb(text, "SwapFree:")?;
    Some(((total - free) / 1024.0).max(0.0))
}

fn meminfo_field_kb(text: &str, field: &str) -> Option<f64> {
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(field) {
            let num: String = rest
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '.')
                .collect();
            return num.parse().ok();
        }
    }
    None
}

/// Read swap used (MB) on this platform. Null (None) on failure — unreported
/// is a first-class state, never an invented number.
pub fn read_swap_used_mb() -> Option<f64> {
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("/usr/sbin/sysctl")
            .arg("vm.swapusage")
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        return parse_swap_usage_mb(&String::from_utf8_lossy(&out.stdout));
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        return parse_linux_swap_used_mb(&text);
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(mode: Mode, swap: Option<f64>, power: Option<f64>, reduced: f64, now: u64, last: u64) -> Decision {
        decide_backdown(mode, swap, power, reduced, 7.9, now, last)
    }

    #[test]
    fn swap_boundary() {
        let over = d(Mode::Normal, Some(1024.0), None, 0.0, 100_000, 0);
        assert_eq!(over.action, Action::StepDown);
        assert_eq!(over.reason, "swap");
        assert_eq!(over.reduced_gb, 0.5);
        let under = d(Mode::Normal, Some(1023.0), None, 0.0, 100_000, 0);
        assert_eq!(under.action, Action::Hold);
    }

    #[test]
    fn power_boundary_and_null() {
        assert_eq!(d(Mode::Normal, Some(0.0), Some(28.0), 0.0, 1, 0).action, Action::StepDown);
        assert_eq!(d(Mode::Normal, Some(0.0), Some(27.9), 0.0, 1, 0).action, Action::Hold);
        let null_power = d(Mode::Normal, Some(2048.0), None, 0.0, 5, 0);
        assert_eq!(null_power.triggered_by, vec!["swap"]);
    }

    #[test]
    fn cooldown_and_floor() {
        let cd = d(Mode::Normal, Some(4096.0), None, 0.5, 110_000, 100_000);
        assert_eq!(cd.action, Action::Hold);
        assert_eq!(cd.reason, "cooldown");
        let floor = decide_backdown(Mode::Normal, Some(9999.0), Some(60.0), 0.5, 5.5, 9_999_999, 0);
        assert_eq!(floor.reason, "floor");
        assert_eq!(floor.effective_cap_gb, 5.0);
    }

    #[test]
    fn hysteresis_and_recovery() {
        let band = d(Mode::Normal, Some(700.0), Some(26.0), 0.5, 9_999_999, 0);
        assert_eq!(band.reason, "recovery-band");
        let up = d(Mode::Normal, Some(100.0), None, 1.0, 9_999_999, 0);
        assert_eq!(up.action, Action::StepUp);
        assert_eq!(up.reduced_gb, 0.5);
    }

    #[test]
    fn mode_gating() {
        for mode in [Mode::Performance, Mode::Sport] {
            let dec = decide_backdown(mode, Some(99999.0), Some(999.0), 2.0, 12.0, 1, 0);
            assert_eq!(dec.action, Action::Off);
            assert_eq!(dec.reduced_gb, 0.0);
            assert_eq!(dec.effective_cap_gb, 12.0);
        }
        assert!(!Mode::Sport.thermal_guard());
        assert!(Mode::Performance.thermal_guard());
    }

    #[test]
    fn aliases_and_ack() {
        assert_eq!(normalize_mode("Leave space for my work"), Mode::Normal);
        assert_eq!(normalize_mode("Sport+"), Mode::Sport);
        assert_eq!(normalize_mode(" PERFORMANCE "), Mode::Performance);
        assert_eq!(normalize_mode("nonsense"), Mode::Normal);
        assert!(!sport_ack_ready(1_000, 5_999));
        assert_eq!(sport_ack_remaining_ms(1_000, 5_999), 1);
        assert!(sport_ack_ready(1_000, 6_000));
    }

    #[test]
    fn parsers() {
        assert_eq!(
            parse_swap_usage_mb("total = 2048.00M  used = 1024.50M  encrypted = 1024.50M  flags = 0x0"),
            Some(1024.5)
        );
        assert_eq!(parse_swap_usage_mb("used = 1.50G"), Some(1536.0));
        assert_eq!(parse_swap_usage_mb("garbage"), None);
        assert_eq!(
            parse_linux_swap_used_mb("SwapTotal:        2048 kB\nSwapFree:          512 kB\n"),
            Some(1.5)
        );
        assert_eq!(parse_linux_swap_used_mb("SwapTotal: 2048 kB\n"), None);
    }
}
