//! `strata topo`: what the GPUs in this machine look like, as the engine's `strata-topo` program measures it.
//!
//! The engine program is run with the same arguments and environment as `strata_cli/topo_cmd.py`, its JSON is checked and
//! returned with `ok: true`, and a probe that fails, times out or prints something else becomes one sentence with exit 5.
//! Where the engine package's own `strata-topo` would have to be selected by hardware, the native path falls back to
//! Python (the Python side resolves that component); an explicit `--exe`, `$STRATA_TOPO_EXE` and a source checkout's
//! `engine/` are resolved natively.

use std::ffi::OsString;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

const DEFAULT_TIMEOUT: f64 = 180.0;
#[cfg(windows)]
const EXE_NAME: &str = "strata-topo.exe";
#[cfg(not(windows))]
const EXE_NAME: &str = "strata-topo";

enum Found {
    Program(PathBuf),
    Missing,
    Fallback,
}

enum ProbeFailure {
    Timeout,
    Start(std::io::Error),
    Wait(std::io::Error),
}

struct Options {
    machine: bool,
    exe: Option<String>,
    no_measure: bool,
    no_p2p: bool,
    devices: Option<String>,
    timeout: f64,
}

fn home() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

fn components_dir() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("STRATA_COMPONENTS_DIR") {
        if !explicit.is_empty() {
            return Some(PathBuf::from(explicit));
        }
    }
    let base = if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .or_else(|| home().map(|home| home.join("AppData").join("Local")))
    } else {
        std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| home().map(|home| home.join(".local").join("share")))
    }?;
    Some(if cfg!(windows) {
        base.join("Strata").join("components")
    } else {
        base.join("strata").join("components")
    })
}

/// A component's own `strata-topo` would need the hardware-aware engine resolver. If any package has one, keep that
/// resolution in Python rather than choose a backend by guessing.
fn component_has_topo() -> bool {
    let Some(components) = components_dir() else {
        return false;
    };
    let Ok(entries) = std::fs::read_dir(components.join("engine")) else {
        return false;
    };
    entries
        .filter_map(Result::ok)
        .any(|entry| entry.path().join(EXE_NAME).is_file())
}

fn source_candidates() -> Vec<PathBuf> {
    let mut found = Vec::new();
    if let Some(root) = crate::app::app_root() {
        if let Some(repo) = root.parent() {
            found.push(repo.join("engine").join(EXE_NAME));
            found.push(repo.join("engine").join("build").join(EXE_NAME));
        }
    }
    found
}

fn developer_wants_backtrace() -> bool {
    let value = std::env::var("STRATA_BACKTRACE").unwrap_or_default();
    let value = value.trim().to_ascii_lowercase();
    !value.is_empty() && !matches!(value.as_str(), "0" | "no" | "off" | "false")
}

fn quiet_crash_env(command: &mut Command) {
    if std::env::var_os("GGML_NO_BACKTRACE").is_none() && !developer_wants_backtrace() {
        command.env("GGML_NO_BACKTRACE", "1");
    }
}

fn find_exe(explicit: Option<&str>) -> Found {
    let explicit = explicit.filter(|path| !path.is_empty());
    if let Some(path) = explicit {
        let path = PathBuf::from(path);
        return if path.is_file() {
            Found::Program(path)
        } else {
            Found::Missing
        };
    }
    if let Some(path) = std::env::var_os("STRATA_TOPO_EXE") {
        if !path.is_empty() {
            let path = PathBuf::from(path);
            if path.is_file() {
                return Found::Program(path);
            }
        }
    }
    if component_has_topo() {
        return Found::Fallback;
    }
    for candidate in source_candidates() {
        if candidate.is_file() {
            return Found::Program(candidate);
        }
    }
    Found::Missing
}

fn run_probe(
    exe: &Path,
    args: &[String],
    timeout: f64,
) -> Result<(i32, String, String), ProbeFailure> {
    let mut command = Command::new(exe);
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(parent) = exe.parent() {
        if !parent.as_os_str().is_empty() {
            command.current_dir(parent);
        }
    }
    quiet_crash_env(&mut command);
    let mut child = command.spawn().map_err(ProbeFailure::Start)?;
    let mut stdout = child.stdout.take().expect("piped stdout");
    let mut stderr = child.stderr.take().expect("piped stderr");
    let out_thread = thread::spawn(move || {
        let mut buffer = Vec::new();
        let _ = stdout.read_to_end(&mut buffer);
        buffer
    });
    let err_thread = thread::spawn(move || {
        let mut buffer = Vec::new();
        let _ = stderr.read_to_end(&mut buffer);
        buffer
    });
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if started.elapsed().as_secs_f64() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = out_thread.join();
                    let _ = err_thread.join();
                    return Err(ProbeFailure::Timeout);
                }
                thread::sleep(Duration::from_millis(20));
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = out_thread.join();
                let _ = err_thread.join();
                return Err(ProbeFailure::Wait(error));
            }
        }
    };
    let out = out_thread.join().unwrap_or_default();
    let err = err_thread.join().unwrap_or_default();
    Ok((
        status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out).into_owned(),
        String::from_utf8_lossy(&err).into_owned(),
    ))
}

fn parse(args: &[&str]) -> Option<Options> {
    let mut json = false;
    let mut output: Option<&str> = None;
    let mut exe = None::<String>;
    let mut no_measure = false;
    let mut no_p2p = false;
    let mut devices = None::<String>;
    let mut timeout = DEFAULT_TIMEOUT;
    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--json" => {
                json = true;
                i += 1;
            }
            "--output" => {
                output = Some(args.get(i + 1)?);
                i += 2;
            }
            "--exe" => {
                exe = Some(args.get(i + 1)?.to_string());
                i += 2;
            }
            "--no-measure" => {
                no_measure = true;
                i += 1;
            }
            "--no-p2p" => {
                no_p2p = true;
                i += 1;
            }
            "--devices" => {
                devices = Some(args.get(i + 1)?.to_string());
                i += 2;
            }
            "--timeout" => {
                timeout = args.get(i + 1)?.parse::<f64>().ok()?;
                if !timeout.is_finite() || timeout <= 0.0 {
                    return None;
                }
                i += 2;
            }
            "-h" | "--help" => return None,
            _ => return None,
        }
    }
    if let Some(value) = output {
        if !matches!(value, "human" | "json") {
            return None;
        }
    }
    Some(Options {
        machine: json || output == Some("json"),
        exe,
        no_measure,
        no_p2p,
        devices,
        timeout,
    })
}

fn fail(machine: bool, code: &str, message: String) -> ExitCode {
    if machine {
        println!(
            "{}",
            json!({"schema_version": 1, "ok": false, "error": {"code": code, "message": message}})
        );
    } else {
        eprintln!("strata: {message}");
    }
    ExitCode::from(5)
}

fn missing_message(explicit: Option<&str>) -> String {
    let where_text = explicit
        .filter(|path| !path.is_empty())
        .unwrap_or("the engine package, $STRATA_TOPO_EXE or a source checkout's engine/");
    format!(
        "There is no strata-topo program in {where_text}. An engine package made before this command existed does not have one; update the engine, or build it from a source checkout (cmake target strata-topo)."
    )
}

pub fn run(args: &[OsString]) -> Option<ExitCode> {
    let words: Vec<&str> = args
        .iter()
        .map(|arg| arg.to_str())
        .collect::<Option<Vec<_>>>()?;
    let options = parse(&words)?;
    let machine = options.machine;
    let exe = match find_exe(options.exe.as_deref()) {
        Found::Program(path) => path,
        Found::Missing => {
            return Some(fail(
                machine,
                "topo_unavailable",
                missing_message(options.exe.as_deref()),
            ))
        }
        Found::Fallback => return None,
    };
    let mut probe_args = Vec::new();
    if machine {
        probe_args.push("--json".to_string());
    }
    if options.no_measure {
        probe_args.push("--no-measure".to_string());
    }
    if options.no_p2p {
        probe_args.push("--no-p2p".to_string());
    }
    if let Some(devices) = options.devices.as_deref().filter(|value| !value.is_empty()) {
        probe_args.push("--devices".to_string());
        probe_args.push(devices.to_string());
    }
    let (code, out, err) = match run_probe(&exe, &probe_args, options.timeout) {
        Ok(result) => result,
        Err(ProbeFailure::Timeout) => {
            return Some(fail(
                machine,
                "topo_timeout",
                format!(
                    "The topology probe did not finish in {:.0} seconds and was stopped.",
                    options.timeout
                ),
            ))
        }
        Err(ProbeFailure::Start(error)) => {
            return Some(fail(
                machine,
                "topo_failed",
                format!("The topology probe could not be started ({error})."),
            ))
        }
        Err(ProbeFailure::Wait(error)) => {
            return Some(fail(
                machine,
                "topo_failed",
                format!("The topology probe failed: {error}"),
            ))
        }
    };
    if !matches!(code, 0 | 3) {
        let lines: Vec<&str> = err.trim().lines().collect();
        let tail = if lines.is_empty() {
            format!("exit code {code}")
        } else {
            lines[lines.len().saturating_sub(2)..].join(" ")
        };
        return Some(fail(
            machine,
            "topo_failed",
            format!("The topology probe failed: {tail}"),
        ));
    }
    if !err.trim().is_empty() {
        eprintln!("{}", err.trim_end());
    }
    if !machine {
        print!("{out}");
        return Some(ExitCode::SUCCESS);
    }
    let parsed: Value = match serde_json::from_str(&out) {
        Ok(value) => value,
        Err(error) => {
            return Some(fail(
                machine,
                "topo_bad_output",
                format!("The topology probe printed something that is not a topology ({error})."),
            ))
        }
    };
    let Value::Object(mut data) = parsed else {
        return Some(fail(
            machine,
            "topo_bad_output",
            "The topology probe printed something that is not a topology (not a version 1 topology)."
                .to_string(),
        ));
    };
    if data.get("schema_version").and_then(Value::as_f64) != Some(1.0)
        || !data.get("devices").is_some_and(Value::is_array)
    {
        return Some(fail(
            machine,
            "topo_bad_output",
            "The topology probe printed something that is not a topology (not a version 1 topology)."
                .to_string(),
        ));
    }
    data.insert("ok".to_string(), Value::Bool(true));
    println!(
        "{}",
        serde_json::to_string_pretty(&Value::Object(data)).unwrap_or_else(|_| "{}".to_string())
    );
    Some(ExitCode::SUCCESS)
}
