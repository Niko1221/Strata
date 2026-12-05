//! machine-guardd — the guard engine as a tiny standalone binary.
//!
//! Modes:
//!   machine-guardd            one-shot: print one JSON decision line using
//!                             real swap (sysctl), flags --mode/--cap/
//!                             --swap-mb/--power-w override the readings.
//!   machine-guardd --serve    stdin/stdout line protocol for a host
//!                             process: each stdin line is a JSON object
//!                             {"mode":"normal","presetCapGb":7.9,
//!                             "powerW":21.5} (fields optional; powerW may
//!                             be null); each line gets exactly one JSON
//!                             state line back. State (reduction, cooldown)
//!                             persists across lines. This is the mode the
//!                             Strats host drives when STRATA_MACHINE_GUARD_BIN
//!                             points at this binary; without that env var
//!                             the host uses the JS package directly.

use std::io::{BufRead, Write};
use std::time::{SystemTime, UNIX_EPOCH};

use machine_guard::{
    decide_backdown, normalize_mode, read_swap_used_mb, Action, Decision, Mode,
};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn fmt_num(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        let s = format!("{v:.4}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn fmt_opt(v: Option<f64>) -> String {
    match v {
        Some(n) if n.is_finite() && n >= 0.0 => fmt_num(n),
        _ => "null".into(),
    }
}

fn state_line(decision: &Decision, swap_used_mb: Option<f64>, power_w: Option<f64>, at_ms: u64) -> String {
    format!(
        "{{\"mode\":\"{}\",\"swapUsedMb\":{},\"powerW\":{},\"presetCapGb\":{},\"reducedGb\":{},\"effectiveCapGb\":{},\"lastAction\":\"{}\",\"reason\":\"{}\",\"atMs\":{}}}",
        decision.mode.id(),
        fmt_opt(swap_used_mb),
        fmt_opt(power_w),
        fmt_num(decision.effective_cap_gb + decision.reduced_gb),
        fmt_num(decision.reduced_gb),
        fmt_num(decision.effective_cap_gb),
        decision.action.id(),
        decision.reason,
        at_ms,
    )
}

struct Engine {
    mode: Mode,
    preset_cap_gb: f64,
    reduced_gb: f64,
    last_step_at_ms: u64,
}

impl Engine {
    fn new() -> Self {
        Engine {
            mode: Mode::Normal,
            preset_cap_gb: Mode::Normal.preset_cap_gb(),
            reduced_gb: 0.0,
            last_step_at_ms: 0,
        }
    }

    fn tick(&mut self, swap_used_mb: Option<f64>, power_w: Option<f64>) -> Decision {
        let now = now_ms();
        let decision = decide_backdown(
            self.mode,
            swap_used_mb,
            power_w,
            self.reduced_gb,
            self.preset_cap_gb,
            now,
            self.last_step_at_ms,
        );
        self.reduced_gb = decision.reduced_gb;
        if matches!(decision.action, Action::StepDown | Action::StepUp) {
            self.last_step_at_ms = now;
        }
        decision
    }
}

/// Minimal targeted extraction from our own host's JSON lines (no serde):
/// find "key" then parse the following string/number/null.
fn json_string(line: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let start = line.find(&needle)? + needle.len();
    let rest = line[start..].trim_start_matches(|c| c == ':' || c == ' ');
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn json_number(line: &str, key: &str) -> Option<Option<f64>> {
    let needle = format!("\"{key}\"");
    let start = line.find(&needle)? + needle.len();
    let rest = line[start..].trim_start_matches(|c| c == ':' || c == ' ');
    if rest.starts_with("null") {
        return Some(None);
    }
    let num: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '-' || *c == '.')
        .collect();
    Some(num.parse().ok())
}

fn arg_value(args: &[String], name: &str) -> Option<String> {
    let prefix = format!("{name}=");
    args.iter().find_map(|a| a.strip_prefix(&prefix).map(|v| v.to_string()))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();

    if args.iter().any(|a| a == "--serve") {
        serve();
        return;
    }

    // One-shot.
    let mut engine = Engine::new();
    if let Some(m) = arg_value(&args, "--mode") {
        engine.mode = normalize_mode(&m);
        engine.preset_cap_gb = engine.mode.preset_cap_gb();
    }
    if let Some(c) = arg_value(&args, "--cap") {
        if let Ok(v) = c.parse::<f64>() {
            engine.preset_cap_gb = v;
        }
    }
    let swap = arg_value(&args, "--swap-mb")
        .and_then(|v| v.parse().ok())
        .or_else(read_swap_used_mb);
    let power = arg_value(&args, "--power-w").and_then(|v| v.parse().ok());
    if let Some(r) = arg_value(&args, "--reduced-gb") {
        if let Ok(v) = r.parse::<f64>() {
            engine.reduced_gb = v;
        }
    }
    let decision = engine.tick(swap, power);
    println!("{}", state_line(&decision, swap, power, now_ms()));
}

fn serve() {
    let stdin = std::io::stdin();
    let mut engine = Engine::new();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(m) = json_string(line, "mode") {
            engine.mode = normalize_mode(&m);
            if !line.contains("presetCapGb") {
                engine.preset_cap_gb = engine.mode.preset_cap_gb();
            }
        }
        if let Some(Some(cap)) = json_number(line, "presetCapGb") {
            engine.preset_cap_gb = cap;
        }
        let power = json_number(line, "powerW").unwrap_or(None);
        let swap = read_swap_used_mb();
        let decision = engine.tick(swap, power);
        let mut out = std::io::stdout().lock();
        let _ = writeln!(out, "{}", state_line(&decision, swap, power, now_ms()));
        let _ = out.flush();
    }
}
