use std::collections::HashMap;
use std::env;

use serde_json::{Value, json};
use strata_client::connections::{self, Store};
use strata_client::{ClientError, Endpoint, Json, server_url};
use strata_helper::{Refusal, Reply};

const USAGE: &str = "usage: strata-client --strata-protocol 1 url <root>\n\
                     | snapshot [url=ROOT] [connection=NAME] [credential_env=NAME] [timeout=SECONDS]\n\
                     | get url=ROOT path=PATH [timeout=SECONDS]\n\
                     (a credential the caller holds is in STRATA_CLIENT_CREDENTIAL, never on the command line)";

/// The environment as text.
fn environment() -> HashMap<String, String> {
    env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
        .collect()
}

fn refusal(error: ClientError) -> Refusal {
    Refusal::new(error.exit_code, error.message)
}

/// `key=value` arguments; None for anything else or a key given twice.
fn options<'a>(args: &[&'a str], allowed: &[&str]) -> Option<HashMap<&'a str, &'a str>> {
    let mut out = HashMap::new();
    for arg in args {
        let (key, value) = arg.split_once('=')?;
        if !allowed.contains(&key) || out.insert(key, value).is_some() {
            return None;
        }
    }
    Some(out)
}

fn seconds(value: Option<&&str>) -> Result<Option<f64>, Refusal> {
    value
        .map(|v| {
            v.parse::<f64>()
                .map_err(|_| Refusal::new(2, "timeout must be a number of seconds"))
        })
        .transpose()
}

/// The server as the CLI resolves it (flag, saved connection, environment, default), and the credential: the caller's own
/// when it passed one in STRATA_CLIENT_CREDENTIAL (empty: none), else the environment variable the resolution names.
fn endpoint(opts: &HashMap<&str, &str>) -> Result<Endpoint, Refusal> {
    let environment = environment();
    let store = Store::from_environment().map_err(refusal)?;
    let resolved = connections::resolve(
        &store,
        opts.get("url").copied(),
        opts.get("connection").copied(),
        opts.get("credential_env").copied(),
        seconds(opts.get("timeout"))?,
        &environment,
    )
    .map_err(refusal)?;
    let credential = match environment.get("STRATA_CLIENT_CREDENTIAL") {
        Some(own) => Some(own.clone()),
        None => resolved
            .text("credential_env")
            .and_then(|name| environment.get(name))
            .cloned(),
    };
    Endpoint::new(
        resolved.text("url").unwrap_or(""),
        credential,
        resolved.num("timeout_s").unwrap_or(3.0),
        resolved.text("prefix").unwrap_or(""),
    )
    .map_err(|message| Refusal::new(2, message))
}

fn answer(command: &str, args: &[&str]) -> Option<Reply> {
    Some(match (command, args) {
        ("url", [root]) => server_url(root)
            .map(|url| json!({ "url": url }))
            .map_err(|message| Refusal::new(2, message)),
        ("snapshot", _) => {
            let opts = options(args, &["url", "connection", "credential_env", "timeout"])?;
            endpoint(&opts).and_then(|endpoint| {
                let snapshot = endpoint.snapshot().map_err(refusal)?;
                Ok(json!({ "base_url": endpoint.base_url(), "snapshot": snapshot }))
            })
        }
        ("get", _) => {
            let opts = options(args, &["url", "path", "timeout"])?;
            let path = *opts.get("path")?;
            endpoint(&opts)
                .and_then(|endpoint| endpoint.get(path).map(Value::Object).map_err(refusal))
        }
        _ => return None,
    })
}

fn main() {
    strata_helper::run(USAGE, |command, args| {
        let words: Option<Vec<&str>> = args.iter().map(|arg| arg.to_str()).collect();
        answer(command, &words?)
    });
}
