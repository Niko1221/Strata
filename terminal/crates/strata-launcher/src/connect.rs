use std::collections::HashMap;
use std::io::{self, Write};
use std::path::PathBuf;

use clap::Args;
use serde_json::{Map, Value, json};
use strata_client::{Endpoint, Json, json_line};
use strata_connect::{
    HARNESSES, Harness, Rendered, RenderedFile, WriteOptions, closest_name, env_object, find, mask,
    reason, render, run_checks, server_root, target, write_file,
};

use crate::native::Output;

/// The address a launch serves on when nothing else is known.
const DEFAULT_URL: &str = "http://127.0.0.1:8080";

/// Seconds each check may take.
const CHECK_SECONDS: f64 = 240.0;

/// The question `--write` asks without `--yes`.
const QUESTION: &str =
    "\nWrite these files now? A file that exists is copied to a backup first. [y/N] ";

#[derive(Args)]
pub struct Connect {
    /// opencode, codex, claude-code, cline, omp, pi, hermes, openclaw, deepseek-harness
    harness: Option<String>,
    /// the server address (default: the running launch, else http://127.0.0.1:8080)
    #[arg(long, value_name = "URL")]
    url: Option<String>,
    /// the API key (default: the running launch's)
    #[arg(long, value_name = "KEY")]
    key: Option<String>,
    /// read the key from this environment variable
    #[arg(long, value_name = "NAME")]
    key_env: Option<String>,
    /// the model name the server reports (default: the running launch's)
    #[arg(long, value_name = "NAME")]
    model: Option<String>,
    /// the context the server was started with (default: the running launch's, else 32k)
    #[arg(long, value_name = "SIZE", value_parser = context_size)]
    context: Option<u64>,
    /// take the address, key and model from this saved preset
    #[arg(long, value_name = "NAME")]
    preset: Option<String>,
    /// send one prompt and one tool call to the running server the way this app would, and say if each worked
    #[arg(long)]
    check: bool,
    /// write the file(s), after asking; a replaced file is backed up first
    #[arg(long)]
    write: bool,
    /// with --write: preview what would be written or backed up without changing any file on disk
    #[arg(long)]
    dry_run: bool,
    /// with --write: a file that already holds exactly the rendered content is left alone - no write, no backup (reported as unchanged)
    #[arg(long)]
    if_unchanged: bool,
    /// do not ask before --write
    #[arg(long)]
    yes: bool,
    /// print the real key instead of a masked one
    #[arg(long)]
    show_key: bool,
    #[arg(long, value_enum, default_value = "human")]
    output: Output,
}

/// `128k`, `128K`, `131072` or `64 K` in tokens; 1K is 1024 tokens.
fn context_size(text: &str) -> Result<u64, String> {
    let raw: String = text
        .trim()
        .to_lowercase()
        .chars()
        .filter(|c| !matches!(c, ' ' | '_' | ','))
        .collect();
    let (number, unit) = match raw.strip_suffix('k') {
        Some(number) => (number, 1024.0),
        None => raw
            .strip_suffix('m')
            .map_or((raw.as_str(), 1.0), |number| (number, 1_048_576.0)),
    };
    let digits = |part: &str| !part.is_empty() && part.chars().all(|c| c.is_ascii_digit());
    let well_formed = match number.split_once('.') {
        Some((whole, fraction)) => digits(whole) && digits(fraction),
        None => digits(number),
    };
    let tokens = number
        .parse::<f64>()
        .ok()
        .filter(|_| well_formed)
        .map(|n| (n * unit).round_ties_even());
    match tokens {
        Some(n) if n < 1024.0 => Err(format!(
            "A context of {n} tokens is too small to be useful; the smallest size offered is 8k."
        )),
        Some(n) => Ok(n as u64),
        None => Err(format!(
            "'{text}' is not a context size. Use a number of tokens or a size such as 32k, 64k, 128k, 256k."
        )),
    }
}

/// Finds the running launch, or the named preset (`launch_info`).
pub type Discover<'a> = Box<dyn FnMut(Option<&str>) -> Option<Value> + 'a>;

/// Asks the write question: the answer, or None without a terminal to ask on; true when stdout must stay one JSON object.
pub type Ask<'a> = Box<dyn FnMut(&str, bool) -> Option<String> + 'a>;

/// What `connect` reads and writes outside its arguments.
pub struct World<'a> {
    /// Where `~` is.
    pub home: PathBuf,
    pub environment: HashMap<String, String>,
    pub discover: Discover<'a>,
    pub ask: Ask<'a>,
    pub out: &'a mut dyn Write,
    pub err: &'a mut dyn Write,
}

/// Runs `strata connect` and returns its exit code.
pub fn run(args: &Connect, world: &mut World<'_>) -> i32 {
    match connect(args, world) {
        Ok(code) => code,
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => 0,
        Err(error) => {
            let _ = writeln!(world.err, "strata: local file operation failed ({error})");
            6
        }
    }
}

fn list(machine: bool, out: &mut dyn Write) -> io::Result<i32> {
    if machine {
        let rows: Vec<Value> = HARNESSES
            .iter()
            .map(|h| json!({"id": h.id, "title": h.title, "speaks": h.speaks, "status": h.status(), "vendor_tested": tested(h)}))
            .collect();
        writeln!(
            out,
            "{}",
            json_line(
                &json!({"schema_version": 1, "ok": true, "harnesses": rows}),
                true
            )
        )?;
        return Ok(0);
    }
    writeln!(out, "{:<20}{:<22}Vendor tested", "App", "Works with")?;
    for h in &HARNESSES {
        writeln!(out, "{:<20}{:<22}{}", h.id, h.speaks, h.status())?;
    }
    writeln!(out)?;
    writeln!(
        out,
        "Vendor tested is the app version its maker tested the setup with, not a check of your server."
    )?;
    writeln!(
        out,
        "Check your server: strata connect opencode --check        Show one: strata connect opencode        Write it: strata connect opencode --write"
    )?;
    Ok(0)
}

/// The app version the config was tested with, or null.
fn tested(h: &Harness) -> Value {
    if h.tested.is_empty() {
        Value::Null
    } else {
        json!(h.tested)
    }
}

/// The first letter in capitals, as Python's `str.capitalize` writes an action.
fn capitalize(text: &str) -> String {
    let mut chars = text.chars();
    chars
        .next()
        .map(|first| {
            first
                .to_uppercase()
                .chain(chars.flat_map(char::to_lowercase))
                .collect()
        })
        .unwrap_or_default()
}

/// Whether the server at `url` serves `model` and reads pictures with it (its `/health`), so OpenCode may send images.
fn reads_pictures(url: &str, model: &str) -> bool {
    Endpoint::new(&server_root(url), None, 1.0, "")
        .ok()
        .and_then(|endpoint| endpoint.get("/health").ok())
        .map(Value::Object)
        .is_some_and(|health| {
            health.text("service") == Some("strata")
                && health.text("model") == Some(model)
                && health.is_true("images")
        })
}

/// The result of one file write, as the JSON output names it.
fn row(path: &str, backup: Option<&str>, action: &str) -> Value {
    json!({"path": path, "backup": backup, "action": action})
}

/// The `--write` block of both outputs: asks first (unless `--yes` or `--dry-run`), then writes the files in order. A file that
/// cannot be written ends the write there. The results, the exit code, and a message when nothing was written or the write stopped.
fn write_all(
    files: &[RenderedFile],
    args: &Connect,
    machine: bool,
    world: &mut World<'_>,
) -> (Vec<Value>, i32, Option<String>) {
    if files.is_empty() {
        return (
            Vec::new(),
            0,
            Some("Nothing to write for this app.".to_owned()),
        );
    }
    if !args.yes && !args.dry_run {
        match (world.ask)(QUESTION, machine) {
            None => {
                return (
                    Vec::new(),
                    2,
                    Some("--write asks first; run it in a terminal or add --yes.".to_owned()),
                );
            }
            Some(answer) if !matches!(answer.trim().to_lowercase().as_str(), "y" | "yes") => {
                return (Vec::new(), 0, Some("Nothing was written.".to_owned()));
            }
            Some(_) => {}
        }
    }
    let options = WriteOptions {
        backup: true,
        if_unchanged: args.if_unchanged,
        dry_run: args.dry_run,
    };
    let mut results = Vec::new();
    for (n, file) in files.iter().enumerate() {
        match write_file(file, &world.home, options) {
            Ok(written) => results.push(row(
                &written.path.to_string_lossy(),
                written
                    .backup
                    .as_ref()
                    .map(|b| b.to_string_lossy())
                    .as_deref(),
                written.action,
            )),
            Err(error) => {
                let path = strata_connect::expand(&file.path, &world.home)
                    .to_string_lossy()
                    .into_owned();
                let why = reason(&error);
                let mut failed = row(&path, None, "failed");
                failed["error"] = json!(why);
                results.push(failed);
                for later in &files[n + 1..] {
                    results.push(row(
                        &strata_connect::expand(&later.path, &world.home).to_string_lossy(),
                        None,
                        "not_written",
                    ));
                }
                return (results, 1, Some(format!("Could not write {path}: {why}.")));
            }
        }
    }
    let note = args
        .dry_run
        .then(|| "Dry run: nothing was written.".to_owned());
    (results, 0, note)
}

/// The JSON object of one app's setup: its files with the key masked (the environment as it is).
fn payload(h: &Harness, rendered: &Rendered, key: &str) -> Map<String, Value> {
    let mut out = Map::new();
    out.insert("schema_version".to_owned(), json!(1));
    out.insert("ok".to_owned(), json!(true));
    out.insert("harness".to_owned(), json!(mask(h.id, key)));
    out.insert("title".to_owned(), json!(mask(h.title, key)));
    out.insert("speaks".to_owned(), json!(mask(h.speaks, key)));
    out.insert("status".to_owned(), json!(mask(&h.status(), key)));
    out.insert("env".to_owned(), env_object(&rendered.env));
    out.insert("limits".to_owned(), json!(rendered.limits));
    out.insert("run".to_owned(), json!(mask(h.run, key)));
    out.insert("install".to_owned(), json!(mask(h.install, key)));
    out.insert("tested".to_owned(), json!(mask(h.tested, key)));
    let files: Vec<Value> = rendered
        .files
        .iter()
        .map(|f| json!({"path": f.path, "kind": f.kind, "merge": f.merge, "text": mask(&f.text, key)}))
        .collect();
    out.insert("files".to_owned(), json!(files));
    out.insert("vendor_tested".to_owned(), tested(h));
    out
}

fn connect(args: &Connect, world: &mut World<'_>) -> io::Result<i32> {
    let machine = args.output == Output::Json;
    let Some(name) = &args.harness else {
        return list(machine, world.out);
    };
    let Some(h) = find(name) else {
        let near = closest_name(name)
            .map(|n| format!(" Did you mean '{n}'?"))
            .unwrap_or_default();
        let ids: Vec<&str> = HARNESSES.iter().map(|h| h.id).collect();
        writeln!(
            world.err,
            "strata: There is no app called '{name}'.{near} Apps: {}.",
            ids.join(", ")
        )?;
        return Ok(2);
    };
    let given = |value: &Option<String>| value.clone().filter(|v| !v.is_empty());
    let key_from_env = args
        .key_env
        .as_ref()
        .and_then(|n| world.environment.get(n))
        .filter(|v| !v.is_empty())
        .cloned();
    let complete = args.preset.is_none()
        && given(&args.url).is_some()
        && given(&args.model).is_some()
        && args.context.is_some()
        && (given(&args.key).is_some() || key_from_env.is_some());
    let info = if complete {
        Value::Null
    } else {
        (world.discover)(args.preset.as_deref()).unwrap_or(Value::Null)
    };
    let url = given(&args.url)
        .or_else(|| {
            info.text("url")
                .filter(|u| !u.is_empty())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| DEFAULT_URL.to_owned());
    let key = given(&args.key)
        .or(key_from_env)
        .or_else(|| {
            info.text("key")
                .filter(|k| !k.is_empty())
                .map(str::to_owned)
        })
        .unwrap_or_default();
    let model = given(&args.model)
        .or_else(|| {
            info.text("model")
                .filter(|m| !m.is_empty())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| "strata".to_owned());
    let context = args
        .context
        .or_else(|| info.key("context").as_u64().filter(|c| *c != 0))
        .unwrap_or(32768);
    let vision = h.id == "opencode" && reads_pictures(&url, &model);
    let tgt = target(&url, &key, &model, Some(context), vision);
    let rendered = render(h, &tgt);
    let check_id = if h.built_in { "opencode" } else { h.id };
    let writing = args.write || args.dry_run;
    if machine {
        let mut out = payload(h, &rendered, &key);
        if args.check {
            let results = run_checks(check_id, &tgt.url, &key, &tgt.model, CHECK_SECONDS);
            let passed = results.iter().all(|r| r.ok);
            let rows: Vec<Value> = results
                .iter()
                .map(|r| json!({"name": r.name, "ok": r.ok, "detail": r.detail, "seconds": (r.seconds * 10.0).round_ties_even() / 10.0}))
                .collect();
            out.insert("checks".to_owned(), json!(rows));
            out.insert("checked_server".to_owned(), json!(tgt.url));
            out.insert("ok".to_owned(), json!(passed));
            if !passed {
                let failed: Vec<String> = results
                    .iter()
                    .filter(|r| !r.ok)
                    .map(|r| format!("{}: {}", r.name, r.detail))
                    .collect();
                let message = if results.iter().any(|r| r.ok) {
                    format!(
                        "The server answered, but the app's prompt or tool call did not work: {}",
                        failed.join("; ")
                    )
                } else {
                    format!(
                        "The server could not be reached or did not answer the check: {}",
                        failed.join("; ")
                    )
                };
                out.insert("error".to_owned(), json!({"code": 1, "message": message}));
                if args.write {
                    out.insert("write".to_owned(), json!({"written": []}));
                }
                writeln!(world.out, "{}", json_line(&Value::Object(out), true))?;
                return Ok(1);
            }
        }
        if writing {
            let (written, code, message) = write_all(&rendered.files, args, true, world);
            let mut write = json!({"written": written});
            if args.dry_run {
                write["dry_run"] = json!(true);
            }
            if code != 0 {
                out.insert("write".to_owned(), write);
                out.insert("ok".to_owned(), json!(false));
                out.insert(
                    "error".to_owned(),
                    json!({"code": code, "message": message}),
                );
                writeln!(world.out, "{}", json_line(&Value::Object(out), true))?;
                return Ok(code);
            }
            if let Some(note) = message {
                write["note"] = json!(note);
            }
            out.insert("write".to_owned(), write);
        }
        writeln!(world.out, "{}", json_line(&Value::Object(out), true))?;
        return Ok(0);
    }
    let out = &mut *world.out;
    writeln!(out, "{}  ({}; {})", h.title, h.speaks, h.status())?;
    if !info.is_true("running") && given(&args.url).is_none() {
        writeln!(
            out,
            "[!] No running Strata server was found, so this uses the default address. Start one with: strata launch"
        )?;
    }
    let shown = |text: &str| {
        if args.show_key {
            text.to_owned()
        } else {
            mask(text, &key)
        }
    };
    for file in &rendered.files {
        writeln!(out)?;
        writeln!(
            out,
            "File: {}{}",
            file.path,
            if file.merge {
                "   (merged with the file if it exists)"
            } else {
                ""
            }
        )?;
        for line in shown(&file.text).lines() {
            writeln!(out, "  {line}")?;
        }
    }
    if !rendered.env.is_empty() {
        writeln!(out)?;
        writeln!(out, "Environment:")?;
        for (name, value) in &rendered.env {
            writeln!(
                out,
                "  {}{name}={}",
                if cfg!(windows) { "set " } else { "" },
                shown(value)
            )?;
        }
    }
    let hidden = !key.is_empty()
        && !args.show_key
        && (rendered.files.iter().any(|f| f.text.contains(&key))
            || rendered.env.iter().any(|(_, v)| v.contains(&key)));
    if hidden {
        writeln!(out)?;
        writeln!(out, "The key is hidden here; add --show-key to print it.")?;
    }
    if !rendered.limits.is_empty() {
        writeln!(out)?;
        writeln!(out, "Good to know:")?;
        for limit in &rendered.limits {
            writeln!(out, "  - {limit}")?;
        }
    }
    if !h.install.is_empty() {
        writeln!(out)?;
        writeln!(out, "Install the app (if you have not): {}", h.install)?;
    }
    if !h.run.is_empty() {
        writeln!(out, "Then try: {}", h.run)?;
    }
    if args.check {
        writeln!(out)?;
        writeln!(
            out,
            "Checking: one prompt and one tool call, sent the way this app sends them (this can take a minute)."
        )?;
        out.flush()?;
        let results = run_checks(check_id, &tgt.url, &key, &tgt.model, CHECK_SECONDS);
        for r in &results {
            writeln!(
                out,
                "{} {}: {} ({:.0} s)",
                if r.ok { "PASS" } else { "FAIL" },
                r.name,
                r.detail,
                r.seconds
            )?;
        }
        if !results.iter().all(|r| r.ok) {
            return Ok(1);
        }
    }
    if writing {
        let (written, code, message) = write_all(&rendered.files, args, false, world);
        for r in &written {
            let action = r.text("action").unwrap_or("");
            if action == "failed" || action == "not_written" {
                continue;
            }
            let label = capitalize(&action.replace('_', " "));
            let backup = r
                .text("backup")
                .map(|b| format!(" (backup: {b})"))
                .unwrap_or_default();
            writeln!(
                world.out,
                "{label} {}{backup}",
                r.text("path").unwrap_or("")
            )?;
        }
        if let Some(message) = message {
            if code != 0 {
                writeln!(world.err, "strata: {message}")?;
            } else {
                writeln!(world.out, "{message}")?;
            }
        }
        return Ok(code);
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::{BufRead, BufReader, Read};
    use std::net::TcpListener;
    use std::path::Path;
    use std::thread;

    use clap::Parser;

    use super::*;

    const KEY: &str = "sk-strata-abcdefghij1234";

    #[derive(Parser)]
    struct Line {
        #[command(flatten)]
        connect: Connect,
    }

    /// What one run printed and returned, and what it asked.
    struct Run {
        code: i32,
        out: String,
        err: String,
        asked: Vec<bool>,
    }

    fn run_in(home: &Path, argv: &[&str], answer: Option<&str>, info: Option<Value>) -> Run {
        let args = Line::try_parse_from(std::iter::once("connect").chain(argv.iter().copied()))
            .unwrap()
            .connect;
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let mut asked = Vec::new();
        let code = {
            let mut world = World {
                home: home.to_path_buf(),
                environment: HashMap::from([("MY_KEY".to_owned(), "sk-env-0123456789".to_owned())]),
                discover: Box::new(move |_| info.clone()),
                ask: Box::new(|_, machine| {
                    asked.push(machine);
                    answer.map(str::to_owned)
                }),
                out: &mut out,
                err: &mut err,
            };
            run(&args, &mut world)
        };
        Run {
            code,
            out: String::from_utf8(out).unwrap(),
            err: String::from_utf8(err).unwrap(),
            asked,
        }
    }

    fn run_args(argv: &[&str]) -> Run {
        let home = tempfile::tempdir().unwrap();
        run_in(home.path(), argv, None, None)
    }

    fn json_of(run: &Run) -> Value {
        serde_json::from_str(&run.out).unwrap()
    }

    /// A loopback server that answers every request with `reply(path, body)`.
    fn serve(reply: impl Fn(&str, &Value) -> Value + Send + 'static) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut first = String::new();
                reader.read_line(&mut first).unwrap();
                let mut length = 0;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                    if let Some(value) = line.to_lowercase().strip_prefix("content-length:") {
                        length = value.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                let request = serde_json::from_slice(&body).unwrap_or(Value::Null);
                let answer =
                    reply(first.split_whitespace().nth(1).unwrap_or(""), &request).to_string();
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{answer}",
                    answer.len()
                );
            }
        });
        url
    }

    /// A chat server: `pong` and a weather tool call, or without its text (`no-text`) or its tool call (`no-tool`).
    fn chat_server(mode: &'static str) -> String {
        serve(move |_, body| {
            let tools = body.get("tools").is_some();
            let message = match (tools, mode) {
                (false, "no-text") => json!({"role": "assistant", "content": null}),
                (false, _) => json!({"role": "assistant", "content": "pong"}),
                (true, "no-tool") => json!({"role": "assistant", "content": "I cannot."}),
                (true, _) => json!({"role": "assistant", "content": null, "tool_calls": [
                    {"id": "1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]}),
            };
            json!({"choices": [{"message": message}]})
        })
    }

    fn closed_port() -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        drop(listener);
        url
    }

    #[test]
    fn the_list_and_unknown_names() {
        let list = run_args(&[]);
        assert_eq!(list.code, 0);
        for id in [
            "opencode",
            "codex",
            "claude-code",
            "cline",
            "omp",
            "pi",
            "hermes",
            "openclaw",
            "deepseek-harness",
        ] {
            assert!(list.out.contains(id), "{id}");
        }
        assert!(
            list.out.contains("Vendor tested") && list.out.contains("not a check of your server")
        );
        let rows = json_of(&run_args(&["--output", "json"]))["harnesses"].clone();
        assert_eq!(rows.as_array().unwrap().len(), HARNESSES.len());
        assert_eq!(rows[5]["vendor_tested"], "pi 0.74.2");
        let wrong = run_args(&["opncode"]);
        assert_eq!(wrong.code, 2);
        assert!(
            wrong.err.contains("Did you mean 'opencode'")
                && wrong.err.contains("Apps: opencode, codex,")
        );
        assert!(
            context_size("64k") == Ok(65536)
                && context_size("1.5M") == Ok(1_572_864)
                && context_size("128_000") == Ok(128_000)
        );
        assert!(
            context_size("100").unwrap_err().contains("too small")
                && context_size("big")
                    .unwrap_err()
                    .contains("not a context size")
        );
    }

    #[test]
    fn the_config_is_printed_with_a_masked_key() {
        let shown = run_args(&[
            "opencode",
            "--url",
            "http://127.0.0.1:1",
            "--key",
            KEY,
            "--model",
            "m1",
        ]);
        assert_eq!(shown.code, 0);
        assert!(
            shown
                .out
                .starts_with("OpenCode  (chat + tools; tested (opencode 2.2.3))")
        );
        assert!(
            shown.out.contains("http://127.0.0.1:1/v1")
                && shown.out.contains("opencode.json")
                && shown.out.contains("limit")
        );
        assert!(!shown.out.contains("abcdefghij1234"));
        assert!(
            shown
                .out
                .contains("The key is hidden here; add --show-key to print it.")
        );
        let real = run_args(&[
            "opencode",
            "--url",
            "http://127.0.0.1:1",
            "--key",
            KEY,
            "--show-key",
        ]);
        assert!(real.out.contains(KEY) && !real.out.contains("The key is hidden"));
        assert!(
            !run_args(&["opencode", "--url", "http://127.0.0.1:1"])
                .out
                .contains("The key is hidden")
        );
        let from_env = run_args(&[
            "codex",
            "--url",
            "http://127.0.0.1:1",
            "--key-env",
            "MY_KEY",
            "--show-key",
        ]);
        assert!(from_env.out.contains("STRATA_API_KEY=sk-env-0123456789"));
        let pi = run_args(&[
            "pi",
            "--url",
            "http://127.0.0.1:8080",
            "--context",
            "64k",
            "--show-key",
        ]);
        assert!(
            pi.out.contains("\"contextWindow\": 65536")
                && pi.out.contains("\"reserveTokens\": 33394")
        );
    }

    #[test]
    fn claude_code_gets_the_root_and_opencode_one_v1() {
        let pasted = json_of(&run_args(&[
            "claude-code",
            "--url",
            "http://127.0.0.1:8080/v1/",
            "--key",
            "sk-x1234567890abc",
            "--show-key",
            "--output",
            "json",
        ]));
        assert_eq!(pasted["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8080");
        assert!(
            pasted["files"][0]["text"]
                .as_str()
                .unwrap()
                .contains("\"ANTHROPIC_BASE_URL\": \"http://127.0.0.1:8080\"")
        );
        let opencode = json_of(&run_args(&[
            "opencode",
            "--url",
            "http://127.0.0.1:8080/v1",
            "--output",
            "json",
        ]));
        let text = opencode["files"][0]["text"].as_str().unwrap();
        assert!(text.contains("http://127.0.0.1:8080/v1") && !text.contains("/v1/v1"));
        let words = run_args(&["claude-code", "--url", "http://127.0.0.1:8080"]);
        assert!(words.out.contains("without /v1"));
        let line = words
            .out
            .lines()
            .find(|l| l.contains("ANTHROPIC_BASE_URL="))
            .unwrap();
        assert!(!line.contains("/v1"), "{line}");
    }

    #[test]
    fn opencode_asks_health_whether_to_send_pictures() {
        for (health, expected) in [
            (
                json!({"service": "strata", "model": "m1", "images": true}),
                json!(["text", "image"]),
            ),
            (
                json!({"service": "strata", "model": "m1", "images": false}),
                json!(["text"]),
            ),
            (
                json!({"service": "strata", "model": "other", "images": true}),
                json!(["text"]),
            ),
            (
                json!({"service": "other", "model": "m1", "images": true}),
                json!(["text"]),
            ),
        ] {
            let url = serve(move |path, _| {
                if path == "/health" {
                    health.clone()
                } else {
                    json!({})
                }
            });
            let out = json_of(&run_args(&[
                "opencode",
                "--output",
                "json",
                "--model",
                "m1",
                "--url",
                &format!("{url}/v1"),
                "--key",
                "sk-local",
            ]));
            let config: Value =
                serde_json::from_str(out["files"][0]["text"].as_str().unwrap()).unwrap();
            assert_eq!(
                config["providers"]["strata"]["models"]["m1"]["capabilities"]["input"],
                expected
            );
        }
    }

    #[test]
    fn the_running_launch_or_the_preset_fills_in_what_was_not_given() {
        let home = tempfile::tempdir().unwrap();
        let info = json!({"running": true, "url": "http://127.0.0.1:9001", "key": KEY, "model": "launched", "context": 65536});
        let out = run_in(home.path(), &["pi", "--show-key"], None, Some(info.clone()));
        assert!(
            out.out
                .contains("\"baseUrl\": \"http://127.0.0.1:9001/v1\"")
                && out.out.contains(KEY)
        );
        assert!(
            out.out.contains("\"defaultModel\": \"launched\"")
                && out.out.contains("\"contextWindow\": 65536")
        );
        assert!(!out.out.contains("[!] No running Strata server"));
        let args = Line::try_parse_from(["connect", "pi", "--preset", "Office"])
            .unwrap()
            .connect;
        let mut asked_for = Vec::new();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        run(
            &args,
            &mut World {
                home: home.path().to_path_buf(),
                environment: HashMap::new(),
                discover: Box::new(|preset| {
                    asked_for.push(preset.map(str::to_owned));
                    None
                }),
                ask: Box::new(|_, _| None),
                out: &mut out,
                err: &mut err,
            },
        );
        assert_eq!(asked_for, [Some("Office".to_owned())]);
        let alone = run_in(home.path(), &["pi"], None, None);
        assert!(
            alone.out.contains("[!] No running Strata server was found")
                && alone.out.contains("http://127.0.0.1:8080/v1")
        );
    }

    #[test]
    fn a_write_keeps_a_backup_and_merges_and_asks_first() {
        let home = tempfile::tempdir().unwrap();
        let config = home.path().join(".config/opencode/opencode.json");
        fs::create_dir_all(config.parent().unwrap()).unwrap();
        fs::write(
            &config,
            r#"{"theme": "dark", "providers": {"other": {"a": 1}}}"#,
        )
        .unwrap();
        let written = run_in(
            home.path(),
            &[
                "opencode",
                "--url",
                "http://127.0.0.1:8080",
                "--key",
                "sk-x1234567890abc",
                "--write",
                "--yes",
            ],
            None,
            None,
        );
        assert_eq!(written.code, 0, "{}", written.err);
        let data: Value = serde_json::from_str(&fs::read_to_string(&config).unwrap()).unwrap();
        assert!(
            data["theme"] == "dark"
                && data["providers"]["other"].is_object()
                && data["providers"]["strata"].is_object()
        );
        assert!(written.out.contains("Merged ") && written.out.contains("(backup: "));
        let backups = fs::read_dir(config.parent().unwrap()).unwrap().filter(|e| {
            e.as_ref()
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with("opencode.json.strata-bak-")
        });
        assert_eq!(backups.count(), 1);
        let no_terminal = run_in(home.path(), &["opencode", "--write"], None, None);
        assert_eq!(no_terminal.code, 2);
        assert!(no_terminal.err.contains("--write asks first"));
        let ended = run_in(home.path(), &["codex", "--write"], Some(""), None);
        assert_eq!((ended.code, ended.asked.as_slice()), (0, &[false][..]));
        assert!(ended.out.contains("Nothing was written") && !home.path().join(".codex").exists());
        let refused = run_in(
            home.path(),
            &["codex", "--write", "--output", "json"],
            None,
            None,
        );
        assert_eq!(
            (refused.code, json_of(&refused)["error"]["code"].clone()),
            (2, json!(2))
        );
        let asked = run_in(
            home.path(),
            &["codex", "--write", "--output", "json"],
            Some("\n"),
            None,
        );
        assert_eq!(
            (
                asked.code,
                asked.asked.as_slice(),
                json_of(&asked)["write"]["written"].clone()
            ),
            (0, &[true][..], json!([]))
        );
        let yes = run_in(home.path(), &["codex", "--write"], Some("y\n"), None);
        assert!(yes.out.contains("Created ") && home.path().join(".codex/config.toml").is_file());
        let built_in = run_in(
            home.path(),
            &["deepseek-harness", "--write", "--yes"],
            None,
            None,
        );
        assert_eq!(built_in.code, 0);
        assert!(built_in.out.contains("Nothing to write"));
        let again = run_in(
            home.path(),
            &["codex", "--write", "--yes", "--if-unchanged"],
            None,
            None,
        );
        assert!(again.out.contains("Unchanged "), "{}", again.out);
    }

    #[test]
    fn a_dry_run_writes_nothing_and_names_the_plan() {
        let home = tempfile::tempdir().unwrap();
        let argv = [
            "cline",
            "--url",
            "http://127.0.0.1:18900",
            "--context",
            "131072",
            "--write",
            "--dry-run",
            "--output",
            "json",
        ];
        let plan = json_of(&run_in(home.path(), &argv, None, None));
        assert!(plan["ok"] == true && plan["write"]["dry_run"] == true);
        let rows = plan["write"]["written"].as_array().unwrap();
        assert_eq!(
            (rows.len(), rows[0]["action"].clone()),
            (1, json!("would_create"))
        );
        let path = PathBuf::from(rows[0]["path"].as_str().unwrap());
        assert!(!path.exists());
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, "{\"custom\": true}\n").unwrap();
        let plan = json_of(&run_in(home.path(), &argv, None, None));
        let row = &plan["write"]["written"][0];
        assert_eq!(row["action"], "would_merge");
        assert!(!Path::new(row["backup"].as_str().unwrap()).exists());
        assert_eq!(plan["write"]["note"], "Dry run: nothing was written.");
        assert_eq!(fs::read_to_string(&path).unwrap(), "{\"custom\": true}\n");
    }

    #[test]
    fn a_file_that_cannot_be_written_ends_the_write_there() {
        let home = tempfile::tempdir().unwrap();
        fs::create_dir_all(home.path().join(".omp/agent/config.yml")).unwrap();
        let json = run_in(
            home.path(),
            &[
                "omp",
                "--url",
                "http://127.0.0.1:1",
                "--write",
                "--yes",
                "--output",
                "json",
            ],
            None,
            None,
        );
        let payload = json_of(&json);
        assert_eq!(
            (
                json.code,
                payload["ok"].clone(),
                payload["error"]["code"].clone()
            ),
            (1, json!(false), json!(1))
        );
        let rows = payload["write"]["written"].as_array().unwrap();
        assert_eq!(
            rows.iter()
                .map(|r| r["action"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["created", "failed"]
        );
        assert!(!rows[1]["error"].as_str().unwrap().is_empty());
        assert!(
            payload["error"]["message"]
                .as_str()
                .unwrap()
                .contains("config.yml")
        );
        let words = run_in(
            home.path(),
            &["omp", "--url", "http://127.0.0.1:1", "--write", "--yes"],
            None,
            None,
        );
        assert_eq!(words.code, 1);
        assert!(
            words.out.contains("Replaced ")
                && words.err.contains("strata: Could not write ")
                && words.err.contains("config.yml")
        );
        let files: Vec<RenderedFile> = ["a.toml", "blocker/nested/b.toml", "c.toml"]
            .iter()
            .map(|name| RenderedFile {
                path: home.path().join(name).to_string_lossy().into_owned(),
                kind: "toml".to_owned(),
                merge: false,
                text: "x = 1\n".to_owned(),
            })
            .collect();
        fs::write(
            home.path().join("blocker"),
            "a file where a folder should be",
        )
        .unwrap();
        let args = Line::try_parse_from(["connect", "omp", "--yes"])
            .unwrap()
            .connect;
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let mut world = World {
            home: home.path().to_path_buf(),
            environment: HashMap::new(),
            discover: Box::new(|_| None),
            ask: Box::new(|_, _| None),
            out: &mut out,
            err: &mut err,
        };
        let (rows, code, message) = write_all(&files, &args, true, &mut world);
        assert_eq!(code, 1);
        assert_eq!(
            rows.iter()
                .map(|r| r["action"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["created", "failed", "not_written"]
        );
        assert!(message.unwrap().contains("blocker"));
        assert!(!home.path().join("c.toml").exists());
    }

    #[test]
    fn the_check_runs_first_and_a_failure_writes_nothing() {
        let good = chat_server("good");
        let home = tempfile::tempdir().unwrap();
        let checked = run_in(
            home.path(),
            &[
                "pi",
                "--url",
                &good,
                "--context",
                "128k",
                "--check",
                "--output",
                "json",
            ],
            None,
            None,
        );
        let payload = json_of(&checked);
        assert_eq!((checked.code, payload["ok"].clone()), (0, json!(true)));
        let names: Vec<&str> = payload["checks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["prompt", "tool call"]);
        assert!(
            payload["checks"][1]["detail"]
                .as_str()
                .unwrap()
                .contains("get_weather")
        );
        assert!(
            payload["checked_server"] == json!(good)
                && payload["vendor_tested"] == "pi 0.74.2"
                && payload["files"].is_array()
        );
        for (mode, failing) in [("no-text", "prompt"), ("no-tool", "tool call")] {
            let url = chat_server(mode);
            let run = run_in(
                home.path(),
                &[
                    "pi", "--url", &url, "--check", "--write", "--yes", "--output", "json",
                ],
                None,
                None,
            );
            let payload = json_of(&run);
            assert_eq!(
                (run.code, payload["ok"].clone()),
                (1, json!(false)),
                "{mode}"
            );
            let bad: Vec<&str> = payload["checks"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|c| c["ok"] == false)
                .map(|c| c["name"].as_str().unwrap())
                .collect();
            assert_eq!(bad, [failing]);
            let message = payload["error"]["message"].as_str().unwrap();
            assert!(
                message.contains(failing) && message.contains("answered"),
                "{message}"
            );
            assert_eq!(payload["write"], json!({"written": []}));
            assert!(!home.path().join(".pi").exists());
            let words = run_in(
                home.path(),
                &["pi", "--url", &url, "--check", "--write", "--yes"],
                None,
                None,
            );
            assert_eq!(words.code, 1);
            assert!(
                words.out.contains(&format!("FAIL {failing}")) && !home.path().join(".pi").exists()
            );
        }
        let closed = closed_port();
        let nobody = run_in(
            home.path(),
            &["pi", "--url", &closed, "--check", "--output", "json"],
            None,
            None,
        );
        let payload = json_of(&nobody);
        assert_eq!(
            (
                nobody.code,
                payload["checks"][0]["ok"].clone(),
                payload["checks"][1]["ok"].clone()
            ),
            (1, json!(false), json!(false))
        );
        assert!(
            payload["error"]["message"]
                .as_str()
                .unwrap()
                .contains("could not be reached")
        );
        assert_eq!(
            run_in(
                home.path(),
                &["pi", "--url", &closed, "--check"],
                None,
                None
            )
            .code,
            1
        );
        let passed = run_in(
            home.path(),
            &["pi", "--url", &good, "--check", "--write", "--yes"],
            None,
            None,
        );
        assert_eq!(passed.code, 0);
        assert!(
            passed.out.contains("PASS prompt")
                && passed.out.contains("PASS tool call")
                && home.path().join(".pi/agent/models.json").is_file()
        );
        assert!(
            json_of(&run_in(
                home.path(),
                &["pi", "--url", &closed, "--output", "json"],
                None,
                None
            ))
            .get("checks")
            .is_none()
        );
    }
}
