//! `strata logs --output json` (without --follow): the one-shot bounded activity feed.
//!
//! The machine one-shot reads the same sanitized snapshot as `status --json` and prints the same record as
//! `strata_cli/logs.py`.  Following, the human formatter, the running-launch lookup and older servers without
//! `/v1/telemetry` keep the Python path.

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
    source: String,
    follow: bool,
    interval: f64,
    output: String,
    json: bool,
}

fn parse(args: &[&str]) -> Option<Options> {
    let mut url = None::<String>;
    let mut connection = None::<String>;
    let mut credential_env = None::<String>;
    let mut timeout = None::<f64>;
    let mut source = "runtime".to_string();
    let mut follow = false;
    let mut interval = 2.0;
    let mut output = "human".to_string();
    let mut json_flag = false;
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
            "--source" => {
                source = args.get(i + 1)?.to_string();
                if !matches!(source.as_str(), "runtime" | "harness") {
                    return None;
                }
                i += 2;
            }
            "--follow" => {
                follow = true;
                i += 1;
            }
            "--interval" => {
                interval = args.get(i + 1)?.parse::<f64>().ok()?;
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
            "--quiet" => {
                i += 1;
            }
            "-h" | "--help" => return None,
            _ => return None,
        }
    }
    if !matches!(output.as_str(), "human" | "json" | "jsonl") {
        return None;
    }
    Some(Options {
        url,
        connection,
        credential_env,
        timeout,
        source,
        follow,
        interval,
        output,
        json: json_flag,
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
    let machine = options.json || options.output == "json" || options.output == "jsonl";
    if !machine {
        return None;
    }
    if !(0.5..=30.0).contains(&options.interval) {
        return Some(print_failure(
            machine,
            "--interval must be 0.5–30 seconds".to_string(),
            2,
        ));
    }
    let mut output = options.output.as_str();
    if options.json {
        if options.follow || output == "jsonl" {
            return Some(print_failure(
                machine,
                "--json is one-shot only; use --follow --output jsonl".to_string(),
                2,
            ));
        }
        output = "json";
    }
    if options.follow && output == "json" {
        return Some(print_failure(
            machine,
            "--follow requires human or jsonl output".to_string(),
            2,
        ));
    }
    if !options.follow && output == "jsonl" {
        return Some(print_failure(
            machine,
            "jsonl output requires --follow".to_string(),
            2,
        ));
    }
    if options.source == "harness" {
        return Some(print_failure(
            machine,
            "shared local harness activity is unavailable; use --source runtime".to_string(),
            5,
        ));
    }
    if options.follow {
        return None;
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
    let activity = snapshot.get("activity").and_then(Value::as_object);
    if !activity
        .and_then(|activity| activity.get("available"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return Some(print_failure(
            machine,
            "request activity is unavailable on this server".to_string(),
            5,
        ));
    }
    let events = activity
        .and_then(|activity| activity.get("events"))
        .cloned()
        .unwrap_or_else(|| json!([]));
    let retained = events.as_array().map(Vec::len).unwrap_or(0);
    let last_seq = activity
        .and_then(|activity| activity.get("last_seq"))
        .cloned()
        .unwrap_or(Value::Null);
    let instance_id = snapshot
        .get("instance")
        .and_then(Value::as_object)
        .and_then(|instance| instance.get("id"))
        .cloned()
        .unwrap_or(Value::Null);
    let record = json!({
        "schema_version": 1,
        "ok": true,
        "source": "runtime_activity",
        "instance_id": instance_id,
        "last_seq": last_seq,
        "retained": retained,
        "events": events,
    });
    println!("{record}");
    Some(ExitCode::SUCCESS)
}
