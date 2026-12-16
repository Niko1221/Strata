//! `strata models list --served --output json`: the model the current server instance reports.
//!
//! The machine one-shot uses the same resolved connection, `/v1/telemetry` request and sanitizer as `status --json`.
//! Local installed-model listing, human output and older servers without `/v1/telemetry` keep the Python path.

use std::ffi::OsString;
use std::process::ExitCode;

use serde_json::{json, Value};

use crate::client::{snapshot, SnapshotError};
use crate::connection::{resolve_config, ConnError};

struct Options {
    served: bool,
    install_dir: Option<String>,
    url: Option<String>,
    connection: Option<String>,
    credential_env: Option<String>,
    timeout: Option<f64>,
    output: String,
    json: bool,
}

fn parse(args: &[&str]) -> Option<Options> {
    let mut served = false;
    let mut installed = false;
    let mut install_dir = None::<String>;
    let mut url = None::<String>;
    let mut connection = None::<String>;
    let mut credential_env = None::<String>;
    let mut timeout = None::<f64>;
    let mut output = "human".to_string();
    let mut json_flag = false;
    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--served" => {
                served = true;
                i += 1;
            }
            "--installed" => {
                installed = true;
                i += 1;
            }
            "--install-dir" => {
                install_dir = Some(args.get(i + 1)?.to_string());
                i += 2;
            }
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
            "--quiet" => {
                i += 1;
            }
            "-h" | "--help" => return None,
            _ => return None,
        }
    }
    if !matches!(output.as_str(), "human" | "json") || (served && installed) {
        return None;
    }
    Some(Options {
        served,
        install_dir,
        url,
        connection,
        credential_env,
        timeout,
        output,
        json: json_flag,
    })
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
    if words.first().copied() != Some("list") {
        return None;
    }
    let options = parse(&words[1..])?;
    let machine = options.json || options.output == "json";
    if !options.served || !machine {
        return None;
    }
    if options.install_dir.is_some() {
        return Some(print_failure(
            machine,
            "--install-dir applies only to local installed models".to_string(),
            2,
        ));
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
    let model = snapshot.get("model").and_then(Value::as_object);
    let model_id = model
        .and_then(|model| model.get("id"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let instance_id = snapshot
        .get("instance")
        .and_then(Value::as_object)
        .and_then(|instance| instance.get("id"))
        .cloned()
        .unwrap_or(Value::Null);
    let rows: Vec<Value> = if model_id.is_empty() {
        Vec::new()
    } else {
        vec![json!({
            "id": model_id,
            "loaded": model.and_then(|model| model.get("loaded")).cloned().unwrap_or(Value::Null),
            "instance_id": instance_id,
            "execution_compatibility": "unverified",
        })]
    };
    let model_count = rows.len();
    println!(
        "{}",
        json!({
            "schema_version": 1,
            "ok": true,
            "scope": "served_current_instance",
            "server": format!("{root}{prefix}"),
            "models": rows,
            "model_count": model_count,
            "note": "current instance only; not an installed-model inventory",
        })
    );
    Some(ExitCode::SUCCESS)
}
