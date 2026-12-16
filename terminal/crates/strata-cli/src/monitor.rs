//! `strata monitor --once --output json`: the one-shot machine snapshot of the seven-view monitor.
//!
//! The machine path uses the same resolved connection, `/v1/telemetry` request and sanitizer as `status --json`; the
//! human one-shot renderer, the interactive monitor and the running-launch lookup stay on the Python path.

use std::ffi::OsString;
use std::process::ExitCode;

use serde_json::{json, Value};

use crate::client::{snapshot, SnapshotError};
use crate::connection::{resolve_config, ConnError};

struct Options {
    url: Option<String>,
    connection: Option<String>,
    credential_env: Option<String>,
    timeout: Option<f64>,
    output: String,
    json: bool,
    once: bool,
    interval: f64,
    requests: i64,
}

fn value_is(args: &[&str], index: usize, allowed: &[&str]) -> bool {
    args.get(index + 1)
        .is_some_and(|value| allowed.contains(value))
}

fn parse(args: &[&str]) -> Option<Options> {
    let mut url = None::<String>;
    let mut connection = None::<String>;
    let mut credential_env = None::<String>;
    let mut timeout = None::<f64>;
    let mut output = "human".to_string();
    let mut json_flag = false;
    let mut once = false;
    let mut interval = 1.0;
    let mut requests = 12i64;
    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--url" => {
                url = Some(args.get(i + 1)?.to_string());
                i += 2;
            }
            "--connection" => {
                connection = Some(args.get(i + 1)?.to_string());
                i += 2;
            }
            "--credential-env" => {
                credential_env = Some(args.get(i + 1)?.to_string());
                i += 2;
            }
            "--timeout" => {
                timeout = Some(args.get(i + 1)?.parse::<f64>().ok()?);
                i += 2;
            }
            "--output" => {
                output = args.get(i + 1)?.to_string();
                i += 2;
            }
            "--json" => {
                json_flag = true;
                i += 1;
            }
            "--once" => {
                once = true;
                i += 1;
            }
            "--quiet" => {
                i += 1;
            }
            "--theme" => {
                if !value_is(args, i, &["auto", "dark", "light", "terminal"]) {
                    return None;
                }
                i += 2;
            }
            "--color" => {
                if !value_is(args, i, &["auto", "always", "never"]) {
                    return None;
                }
                i += 2;
            }
            "--glyphs" => {
                if !value_is(args, i, &["auto", "unicode", "braille", "ascii"]) {
                    return None;
                }
                i += 2;
            }
            "--interval" => {
                interval = args.get(i + 1)?.parse::<f64>().ok()?;
                i += 2;
            }
            "--requests" => {
                requests = args.get(i + 1)?.parse::<i64>().ok()?;
                i += 2;
            }
            "-h" | "--help" => return None,
            _ => return None,
        }
    }
    if !matches!(output.as_str(), "human" | "json") {
        return None;
    }
    Some(Options {
        url,
        connection,
        credential_env,
        timeout,
        output,
        json: json_flag,
        once,
        interval,
        requests,
    })
}

fn has_env(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|value| !value.is_empty())
}

fn print_failure(machine: bool, message: String, code: u8) -> ExitCode {
    if machine {
        println!(
            "{}",
            json!({"schema_version": 1, "ok": false, "error": {"code": code, "message": message}})
        );
    } else {
        eprintln!("strata: {message}");
    }
    ExitCode::from(code)
}

pub fn run(args: &[OsString]) -> Option<ExitCode> {
    let words: Vec<&str> = args
        .iter()
        .map(|arg| arg.to_str())
        .collect::<Option<Vec<_>>>()?;
    let options = parse(&words)?;
    let machine = options.json || options.output == "json";
    if !machine {
        return None;
    }
    if !(0.5..=30.0).contains(&options.interval) || !(1..=50).contains(&options.requests) {
        return Some(print_failure(
            machine,
            "--interval must be 0.5–30 seconds and --requests must be 1–50".to_string(),
            2,
        ));
    }
    if !options.once {
        return Some(print_failure(
            machine,
            "JSON monitor output requires --once; interactive monitor uses a terminal".to_string(),
            2,
        ));
    }
    if options.url.is_none()
        && options.connection.is_none()
        && !has_env("STRATA_URL")
        && !has_env("STRATA_CONNECTION")
    {
        // Python first looks for the server a `strata launch` is running; that profile is not ported here.
        return None;
    }
    let resolved = match resolve_config(
        options.url.as_deref(),
        options.connection.as_deref(),
        options.credential_env.as_deref(),
        options.timeout,
    ) {
        Ok(value) => value,
        Err(ConnError::Fallback) => return None,
        Err(ConnError::Message(message, code)) => {
            return Some(print_failure(machine, message, code))
        }
    };
    let Some(root) = resolved.get("url").and_then(Value::as_str) else {
        return None;
    };
    let Some(prefix) = resolved.get("prefix").and_then(Value::as_str) else {
        return None;
    };
    let Some(credential_env) = resolved.get("credential_env").and_then(Value::as_str) else {
        return None;
    };
    let Some(timeout) = resolved.get("timeout_s").and_then(Value::as_f64) else {
        return None;
    };
    let credential = std::env::var(credential_env)
        .ok()
        .filter(|value| !value.is_empty());
    let snapshot = match snapshot(root, prefix, credential.as_deref(), timeout) {
        Ok(value) => value,
        Err(SnapshotError::Fallback) => return None,
        Err(SnapshotError::Failure { message, code }) => {
            return Some(print_failure(machine, message, code))
        }
    };
    println!(
        "{}",
        json!({"schema_version": 1, "ok": true, "snapshot": snapshot})
    );
    Some(ExitCode::SUCCESS)
}
