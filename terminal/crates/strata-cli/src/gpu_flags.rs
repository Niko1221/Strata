//! Shared GPU safety flags parsed by the native Rust front end:
//!   --vram-mib <MiB>         hard cap for engine VRAM allocation
//!   --vram-reserve-mib <MiB> headroom kept free for the desktop compositor
//!   --gpu-usage-limit <1..100> duty-cycle limit so the desktop keeps receiving frames
//!
//! When present on the command line, these flags are validated, exported as environment
//! variables (`STRATA_VRAM_MIB`, `STRATA_VRAM_RESERVE_MIB`, `STRATA_GPU_USAGE_LIMIT`),
//! and stripped before handing off to Python fallbacks that do not parse them directly.

use std::ffi::OsString;

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct GpuLimits {
    pub vram_mib: Option<u64>,
    pub vram_reserve_mib: Option<u64>,
    pub gpu_usage_limit: Option<u8>,
}

/// Extract and validate GPU limit flags from `args`, returning `(limits, remaining_args)`.
pub fn extract(args: &[OsString]) -> Result<(GpuLimits, Vec<OsString>), String> {
    let mut limits = GpuLimits::default();
    let mut rest = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        let s = args[i].to_str();
        match s {
            Some("--vram-mib") => {
                let val = args
                    .get(i + 1)
                    .and_then(|v| v.to_str())
                    .ok_or_else(|| "--vram-mib requires a positive integer (MiB)".to_string())?;
                let parsed: u64 = val
                    .parse()
                    .map_err(|_| format!("invalid --vram-mib value '{val}'"))?;
                if parsed == 0 {
                    return Err("--vram-mib must be > 0".to_string());
                }
                limits.vram_mib = Some(parsed);
                i += 2;
            }
            Some("--vram-reserve-mib") => {
                let val = args
                    .get(i + 1)
                    .and_then(|v| v.to_str())
                    .ok_or_else(|| "--vram-reserve-mib requires an integer (MiB)".to_string())?;
                let parsed: u64 = val
                    .parse()
                    .map_err(|_| format!("invalid --vram-reserve-mib value '{val}'"))?;
                limits.vram_reserve_mib = Some(parsed);
                i += 2;
            }
            Some("--gpu-usage-limit") => {
                let val = args
                    .get(i + 1)
                    .and_then(|v| v.to_str())
                    .ok_or_else(|| "--gpu-usage-limit requires an integer in 1..=100".to_string())?;
                let parsed: u8 = val
                    .parse()
                    .map_err(|_| format!("invalid --gpu-usage-limit value '{val}'"))?;
                if !(1..=100).contains(&parsed) {
                    return Err("--gpu-usage-limit must be between 1 and 100".to_string());
                }
                limits.gpu_usage_limit = Some(parsed);
                i += 2;
            }
            _ => {
                rest.push(args[i].clone());
                i += 1;
            }
        }
    }
    Ok((limits, rest))
}

/// Export parsed GPU limits into the process environment for child engines / fallback CLI.
pub fn apply_env(limits: &GpuLimits) {
    if let Some(v) = limits.vram_mib {
        std::env::set_var("STRATA_VRAM_MIB", v.to_string());
    }
    if let Some(r) = limits.vram_reserve_mib {
        std::env::set_var("STRATA_VRAM_RESERVE_MIB", r.to_string());
    }
    if let Some(u) = limits.gpu_usage_limit {
        std::env::set_var("STRATA_GPU_USAGE_LIMIT", u.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn os(items: &[&str]) -> Vec<OsString> {
        items.iter().map(OsString::from).collect()
    }

    #[test]
    fn extracts_and_strips_gpu_flags() {
        let (limits, rest) = extract(&os(&[
            "launch",
            "--vram-mib",
            "12288",
            "--vram-reserve-mib",
            "1536",
            "--gpu-usage-limit",
            "85",
            "--help",
        ]))
        .unwrap();
        assert_eq!(limits.vram_mib, Some(12288));
        assert_eq!(limits.vram_reserve_mib, Some(1536));
        assert_eq!(limits.gpu_usage_limit, Some(85));
        assert_eq!(rest, os(&["launch", "--help"]));
    }

    #[test]
    fn rejects_out_of_range_gpu_usage_limit() {
        assert!(extract(&os(&["--gpu-usage-limit", "0"])).is_err());
        assert!(extract(&os(&["--gpu-usage-limit", "101"])).is_err());
        assert!(extract(&os(&["--vram-mib", "0"])).is_err());
    }
}
