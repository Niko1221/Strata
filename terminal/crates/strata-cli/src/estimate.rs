//! `strata estimate`: estimate single- and multi-user decode throughput.
//!
//! Uses either a measured single-request rate (`--base-tok-s`) or a hardware memory-bandwidth
//! heuristic (default tuned for AMD Radeon RX 9060 XT 16GB GFX1200 + DDR5-6400).

use std::ffi::OsString;
use std::process::ExitCode;

use serde_json::json;

#[derive(Debug, Clone)]
pub struct EstimateInput {
    pub base_tok_s: Option<f64>,
    pub gpu_bw_gbs: f64,
    pub ram_bw_gbs: f64,
    pub active_gb: f64,
    pub offload_gb: f64,
    pub efficiency: f64,
    pub gpu_usage_limit: u8,
    pub vram_mib: Option<u64>,
    pub users: Vec<u32>,
}

impl Default for EstimateInput {
    fn default() -> Self {
        Self {
            base_tok_s: None,
            // RX 9060 XT 16GB (GFX1200): ~320 GB/s GDDR6 peak, ~70-75% practical decode BW
            gpu_bw_gbs: 320.0,
            // Dual-channel DDR5-6400 effective sequential bandwidth
            ram_bw_gbs: 72.0,
            // Example active footprint (e.g., MiniCPM5 15B-A2.5B @ Q4 ~ 2.0 GB active)
            active_gb: 2.0,
            offload_gb: 0.0,
            efficiency: 0.65,
            gpu_usage_limit: 100,
            vram_mib: None,
            users: vec![1, 2, 4, 8, 16],
        }
    }
}

#[derive(Debug, Clone)]
pub struct EstimateRow {
    pub users: u32,
    pub per_user_tok_s: f64,
    pub total_tok_s: f64,
    pub batch_gain: f64,
}

/// Estimate the 1-user decode speed in tok/s.
pub fn estimate_base_tok_s(input: &EstimateInput) -> f64 {
    let raw = if let Some(b) = input.base_tok_s {
        b.max(0.1)
    } else {
        let on_gpu_gb = (input.active_gb - input.offload_gb).max(0.05);
        let on_ram_gb = input.offload_gb.max(0.0);
        let gpu_time_s = on_gpu_gb / (input.gpu_bw_gbs * input.efficiency).max(1.0);
        let ram_time_s = on_ram_gb / (input.ram_bw_gbs * 0.75).max(1.0);
        1.0 / (gpu_time_s + ram_time_s).max(1e-6)
    };
    let duty = (input.gpu_usage_limit.clamp(1, 100) as f64) / 100.0;
    raw * duty
}

/// Estimate throughput across concurrent users.
///
/// Memory-bandwidth-bound LLM decode benefits from batching because weights are read once
/// per step across concurrent requests, while KV-cache reads and scheduling overhead grow
/// with concurrency. We model the effective batching speedup sub-linearly:
///   gain(u) = min(u, 1 + 0.55 * (u - 1) * (1 / (1 + 0.06 * u)))
pub fn estimate_concurrency(input: &EstimateInput) -> (f64, Vec<EstimateRow>) {
    let base = estimate_base_tok_s(input);
    let rows = input
        .users
        .iter()
        .copied()
        .filter(|&u| u >= 1)
        .map(|u| {
            let uf = u as f64;
            let raw_gain = if u == 1 {
                1.0
            } else {
                // Sub-linear batching factor: accounts for shared weight reads vs KV BW growth
                (1.0 + 0.55 * (uf - 1.0) / (1.0 + 0.06 * uf)).min(uf)
            };
            // CPU-offloaded experts batch less efficiently than GPU-resident experts
            let offload_penalty = if input.offload_gb > 0.0 {
                let frac = (input.offload_gb / input.active_gb.max(0.05)).clamp(0.0, 1.0);
                1.0 - 0.35 * frac
            } else {
                1.0
            };
            let gain = if u == 1 {
                1.0
            } else {
                (raw_gain * offload_penalty).max(1.0)
            };
            let total = base * gain;
            let per_user = total / uf;
            EstimateRow {
                users: u,
                per_user_tok_s: per_user,
                total_tok_s: total,
                batch_gain: gain,
            }
        })
        .collect();
    (base, rows)
}

pub fn run(args: &[OsString]) -> Option<ExitCode> {
    let words: Vec<&str> = args
        .iter()
        .map(|arg| arg.to_str())
        .collect::<Option<Vec<_>>>()?;

    let mut input = EstimateInput::default();
    let mut output = "human";
    let mut i = 0;
    while i < words.len() {
        match words[i] {
            "--base-tok-s" => {
                input.base_tok_s = Some(words.get(i + 1)?.parse().ok()?);
                i += 2;
            }
            "--gpu-bw-gbs" => {
                input.gpu_bw_gbs = words.get(i + 1)?.parse().ok()?;
                i += 2;
            }
            "--ram-bw-gbs" => {
                input.ram_bw_gbs = words.get(i + 1)?.parse().ok()?;
                i += 2;
            }
            "--active-gb" => {
                input.active_gb = words.get(i + 1)?.parse().ok()?;
                i += 2;
            }
            "--offload-gb" => {
                input.offload_gb = words.get(i + 1)?.parse().ok()?;
                i += 2;
            }
            "--vram-mib" => {
                input.vram_mib = Some(words.get(i + 1)?.parse().ok()?);
                i += 2;
            }
            "--gpu-usage-limit" => {
                let v: u8 = words.get(i + 1)?.parse().ok()?;
                if !(1..=100).contains(&v) {
                    eprintln!("strata estimate: --gpu-usage-limit must be between 1 and 100");
                    return Some(ExitCode::from(2));
                }
                input.gpu_usage_limit = v;
                i += 2;
            }
            "--users" => {
                let list = words.get(i + 1)?;
                input.users = list
                    .split(',')
                    .filter_map(|s| s.trim().parse::<u32>().ok())
                    .filter(|&u| u >= 1)
                    .collect();
                if input.users.is_empty() {
                    eprintln!("strata estimate: --users must list positive integers");
                    return Some(ExitCode::from(2));
                }
                i += 2;
            }
            "--preset" => {
                let p = words.get(i + 1)?;
                match *p {
                    "rx9060xt" | "gfx1200" => {
                        input.gpu_bw_gbs = 320.0;
                        input.ram_bw_gbs = 72.0;
                        input.efficiency = 0.65;
                    }
                    "rtx3090" => {
                        input.gpu_bw_gbs = 936.0;
                        input.efficiency = 0.68;
                    }
                    "rtx4090" => {
                        input.gpu_bw_gbs = 1008.0;
                        input.efficiency = 0.70;
                    }
                    _ => {
                        eprintln!("strata estimate: unknown preset '{p}' (try rx9060xt, rtx3090, rtx4090)");
                        return Some(ExitCode::from(2));
                    }
                }
                i += 2;
            }
            "--output" => {
                output = words.get(i + 1)?;
                i += 2;
            }
            "-h" | "--help" => {
                println!(
                    "usage: strata estimate [--base-tok-s N | --preset rx9060xt] [--active-gb GB] [--offload-gb GB] [--vram-mib MIB] [--gpu-usage-limit 1..100] [--users 1,2,4,8,16] [--output human|json]"
                );
                return Some(ExitCode::SUCCESS);
            }
            _ => {
                eprintln!("strata estimate: unknown argument '{}'", words[i]);
                return Some(ExitCode::from(2));
            }
        }
    }

    let (base, rows) = estimate_concurrency(&input);

    if output == "json" {
        let j = json!({
            "source": if input.base_tok_s.is_some() { "measured" } else { "hardware-bandwidth" },
            "base_tok_s": (base * 10.0).round() / 10.0,
            "gpu_bw_gbs": input.gpu_bw_gbs,
            "ram_bw_gbs": input.ram_bw_gbs,
            "active_gb": input.active_gb,
            "offload_gb": input.offload_gb,
            "vram_mib": input.vram_mib,
            "gpu_usage_limit": input.gpu_usage_limit,
            "estimates": rows.iter().map(|r| json!({
                "users": r.users,
                "per_user_tok_s": (r.per_user_tok_s * 10.0).round() / 10.0,
                "total_tok_s": (r.total_tok_s * 10.0).round() / 10.0,
                "batch_gain": (r.batch_gain * 100.0).round() / 100.0,
            })).collect::<Vec<_>>(),
        });
        println!("{}", serde_json::to_string_pretty(&j).unwrap_or_default());
        return Some(ExitCode::SUCCESS);
    }

    let src = if input.base_tok_s.is_some() {
        "measured 1-request speed"
    } else {
        "hardware bandwidth heuristic"
    };
    println!("Multi-user decode speed estimate ({src})");
    println!(
        "1-user baseline: {:.1} tok/s  |  GPU usage limit: {}%{}",
        base,
        input.gpu_usage_limit,
        input
            .vram_mib
            .map(|m| format!("  |  VRAM cap: {m} MiB"))
            .unwrap_or_default()
    );
    println!();
    println!("{:<8} {:>14} {:>14} {:>10}", "USERS", "PER USER", "TOTAL", "GAIN");
    println!("{}", "-".repeat(50));
    for r in &rows {
        println!(
            "{:<8} {:>10.1} t/s {:>10.1} t/s {:>9.2}x",
            r.users, r.per_user_tok_s, r.total_tok_s, r.batch_gain
        );
    }
    Some(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrency_scales_sublinearly_and_honors_gpu_limit() {
        let mut inp = EstimateInput::default();
        inp.base_tok_s = Some(100.0);
        let (base100, rows100) = estimate_concurrency(&inp);
        assert!((base100 - 100.0).abs() < 1e-6);
        assert!((rows100[0].per_user_tok_s - 100.0).abs() < 1e-6);
        assert!(rows100[2].total_tok_s > 100.0); // 4 users total > 1 user
        assert!(rows100[2].per_user_tok_s < 100.0); // 4 users per-user < 1 user

        inp.gpu_usage_limit = 80;
        let (base80, _) = estimate_concurrency(&inp);
        assert!((base80 - 80.0).abs() < 1e-6);
    }
}
