//! The Strata command line, native Rust front end.
//!
//! The Python CLI (`terminal/strata.py`) is the reference implementation and keeps every command working while it is migrated
//! command by command. This program parses the arguments that are native already and otherwise runs the same Python entry
//! point with the same arguments, exactly as `bin/strata` does: no behaviour is lost and no feature changes silently. Set
//! `STRATA_CLI_PYTHON=off` to refuse the fallback (useful to prove a command is native); `STRATA_CLI_TRACE=1` prints which
//! path a command took to stderr.
//!
//! Native today: `--version`, `--native-status`, `complete`, `install`, `hub` (the Hugging Face model and harness-adapter
//! browser and downloader), the connect harness list, the connection/config family on POSIX, the one-shot machine snapshot commands `status --json`,
//! `monitor --once --json`, `logs --json` and `models list --served --json` for a version 1 telemetry server, `topo` (with
//! an explicit, environment or source-checkout `strata-topo`), and
//! `presets list|show|apply|rename|delete|undo|export`. Every other argument is
//! handed to the Python CLI until its command is ported; the migration list is in `docs/RUST_CLI.md`.

use std::env;

use std::ffi::OsString;
use std::process::ExitCode;
use strata_cli::{
    app, completion, connect, connection, estimate, gpu_flags, hub, install, logs, models, monitor,
    presets, qr, status, topo,
};

const PRODUCT_VERSION: &str = env!("STRATA_PRODUCT_VERSION");
const BUILD_VERSION: &str = env!("STRATA_BUILD_VERSION");

fn version_line() -> String {
    format!("strata {PRODUCT_VERSION} (build {BUILD_VERSION}; native rust)")
}

fn main() -> ExitCode {
    let raw_args: Vec<OsString> = env::args_os().skip(1).collect();
    let first_raw = raw_args.first().and_then(|a| a.to_str());
    // `estimate` consumes --vram-mib / --gpu-usage-limit itself; for all other commands we
    // validate, export STRATA_* env vars, and strip them before fallback.
    let args = if first_raw == Some("estimate") {
        raw_args
    } else {
        match gpu_flags::extract(&raw_args) {
            Ok((limits, rest)) => {
                gpu_flags::apply_env(&limits);
                rest
            }
            Err(msg) => {
                eprintln!("strata: {msg}");
                return ExitCode::from(2);
            }
        }
    };
    let first = args.first().and_then(|a| a.to_str());
    match first {
        Some("--version") if args.len() == 1 => {
            println!("{}", version_line());
            ExitCode::SUCCESS
        }
        Some("--native-status") => {
            println!("strata {PRODUCT_VERSION} (build {BUILD_VERSION})");
            print!("{}", app::native_status());
            ExitCode::SUCCESS
        }
        Some("qr") => qr::run(&args[1..]).unwrap_or_else(|| app::fallback(&args)),
        Some("estimate") => estimate::run(&args[1..]).unwrap_or_else(|| app::fallback(&args)),
        Some("hub") => hub::run(&args[1..]),
        Some("complete") => completion::run(&args[1..]).unwrap_or_else(|| app::fallback(&args)),
        Some("install") => install::run(&args[1..]).unwrap_or_else(|| app::fallback(&args)),
        Some("connection") => connection::run(&args[1..]).unwrap_or_else(|| app::fallback(&args)),
        Some("config") => connection::run(&args[..]).unwrap_or_else(|| app::fallback(&args)),
        Some("connect") => {
            if args.get(1).and_then(|a| a.to_str()) == Some("qr") {
                qr::run(&args[2..]).unwrap_or_else(|| app::fallback(&args))
            } else {
                connect::run(&args[1..]).unwrap_or_else(|| app::fallback(&args))
            }
        }
        Some("presets") => presets::run(&args[1..]).unwrap_or_else(|| app::fallback(&args)),
        Some("topo") => topo::run(&args[1..]).unwrap_or_else(|| app::fallback(&args)),
        Some("status") => status::run(&args[1..]).unwrap_or_else(|| app::fallback(&args)),
        Some("monitor") => monitor::run(&args[1..]).unwrap_or_else(|| app::fallback(&args)),
        Some("logs") => logs::run(&args[1..]).unwrap_or_else(|| app::fallback(&args)),
        Some("models") => models::run(&args[1..]).unwrap_or_else(|| app::fallback(&args)),
        _ => app::fallback(&args),
    }
}
