use std::collections::HashMap;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::thread;
use std::time::Duration;

use clap::{Args, Parser, Subcommand, ValueEnum};
use serde_json::{Map, Value, json};
use strata_client::connections::{self, Store};
use strata_client::{ClientError, Endpoint, Json, activity_delta, json_line};

use crate::connect::{self, Connect, World};

/// The commands this program runs itself; every other command goes to the Python Terminal.
const COMMANDS: [&str; 6] = [
    "status",
    "monitor",
    "logs",
    "connection",
    "config",
    "connect",
];

/// Whether the command line names one of the commands run here.
pub fn wants(args: &[OsString]) -> bool {
    args.first()
        .and_then(|a| a.to_str())
        .is_some_and(|a| COMMANDS.contains(&a))
}

#[derive(Parser)]
#[command(
    name = "strata",
    about = "Strata serving and terminal clients",
    infer_long_args = true
)]
struct Cli {
    #[command(subcommand)]
    command: Native,
}

#[derive(Subcommand)]
enum Native {
    /// one read-only telemetry snapshot
    Status(Status),
    /// read-only terminal monitor: six views (Overview ... Logs), the same as the one strata launch opens
    Monitor(Box<Monitor>),
    /// bounded redacted request activity (read only)
    Logs(Logs),
    /// save monitor endpoints without storing credential values
    Connection {
        #[command(subcommand)]
        action: ConnectionAction,
    },
    /// inspect effective client connection settings
    Config {
        #[command(subcommand)]
        action: ConfigAction,
    },
    /// print (or write) the setup for an app that uses the running server
    Connect(Box<Connect>),
}

/// Where the server is.
#[derive(Args, Clone, Default)]
struct Server {
    /// Strata server root; remote connections require HTTPS
    #[arg(long)]
    url: Option<String>,
    /// saved read-only connection
    #[arg(long, value_name = "NAME")]
    connection: Option<String>,
    /// environment variable containing the server credential
    #[arg(long, value_name = "NAME")]
    credential_env: Option<String>,
    /// bounded request timeout in seconds (default 3)
    #[arg(long)]
    timeout: Option<f64>,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Output {
    Human,
    Json,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Stream {
    Human,
    Json,
    Jsonl,
}

/// One-shot output switches.
#[derive(Args, Clone)]
struct Shot {
    #[arg(long, value_enum, default_value = "human")]
    output: Output,
    /// alias for --output json
    #[arg(long)]
    json: bool,
    /// suppress human informational output
    #[arg(long)]
    quiet: bool,
}

#[derive(Args)]
struct Status {
    #[command(flatten)]
    server: Server,
    #[command(flatten)]
    shot: Shot,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Theme {
    Auto,
    Dark,
    Light,
    Terminal,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Color {
    Auto,
    Always,
    Never,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Glyphs {
    Auto,
    Unicode,
    Braille,
    Ascii,
}

#[derive(Args)]
struct Monitor {
    #[command(flatten)]
    server: Server,
    /// print one snapshot without starting the TUI
    #[arg(long)]
    once: bool,
    #[arg(long, value_enum, default_value = "human")]
    output: Output,
    /// alias for --output json with --once
    #[arg(long)]
    json: bool,
    /// suppress one-shot human output
    #[arg(long)]
    quiet: bool,
    #[arg(long, value_enum, default_value = "auto")]
    theme: Theme,
    #[arg(long, value_enum, default_value = "auto")]
    color: Color,
    #[arg(long, value_enum, default_value = "auto")]
    glyphs: Glyphs,
    #[arg(long, default_value_t = 1.0)]
    interval: f64,
    #[arg(long, default_value_t = 12)]
    requests: i64,
    /// `strata launch` opened the monitor: u updates the engine, q asks, and how the person left is written here
    #[arg(long, hide = true, value_name = "FILE")]
    launch_result: Option<PathBuf>,
    /// the launch the Connect view sets apps up for: its url, urls, model and context (its key is the credential)
    #[arg(long, hide = true, value_name = "FILE")]
    connect_info: Option<PathBuf>,
    /// the view to open, 1 to 7
    #[arg(long, hide = true, default_value_t = 1)]
    view: usize,
    /// a file whose one line the message row shows (a newer engine)
    #[arg(long, hide = true, value_name = "FILE")]
    note_file: Option<PathBuf>,
    /// a paragraph about the last run, shown for a while
    #[arg(long, hide = true)]
    last_run: Option<String>,
    /// one line for the message row when the monitor opens
    #[arg(long, hide = true)]
    notice: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Source {
    Runtime,
    Harness,
}

#[derive(Args)]
struct Logs {
    #[command(flatten)]
    server: Server,
    #[arg(long, value_enum, default_value = "runtime")]
    source: Source,
    /// poll for new transitions until Ctrl+C
    #[arg(long)]
    follow: bool,
    /// follow poll interval in seconds (0.5–30; default 2)
    #[arg(long, default_value_t = 2.0)]
    interval: f64,
    #[arg(long, value_enum, default_value = "human")]
    output: Stream,
    /// alias for --output json without --follow
    #[arg(long)]
    json: bool,
    /// suppress human progress text
    #[arg(long)]
    quiet: bool,
}

#[derive(Subcommand)]
enum ConnectionAction {
    /// save a named server endpoint
    Create {
        name: String,
        #[arg(long)]
        url: String,
        /// reverse-proxy path prefix, e.g. /strata
        #[arg(long, default_value = "")]
        prefix: String,
        #[arg(long, default_value = "STRATA_TELEMETRY_KEY")]
        credential_env: String,
        #[command(flatten)]
        shot: Shot,
    },
    /// show a saved connection without its credential
    Show {
        name: String,
        #[command(flatten)]
        shot: Shot,
    },
    /// list saved connections
    List {
        #[command(flatten)]
        shot: Shot,
    },
    /// edit one URL, prefix or credential reference
    Set {
        name: String,
        #[arg(value_name = "KEY=VALUE")]
        assignment: String,
        #[arg(long)]
        plan: bool,
        #[arg(long, value_name = "REVISION")]
        if_revision: Option<String>,
        #[command(flatten)]
        shot: Shot,
    },
}

#[derive(Subcommand)]
enum ConfigAction {
    /// show connection and credential origins
    Show {
        /// show resolved settings (default)
        #[arg(long)]
        effective: bool,
        #[command(flatten)]
        server: Server,
        #[command(flatten)]
        shot: Shot,
    },
}

/// Why a command stopped: its exit code, and a message unless the output just could not be written.
#[derive(Debug)]
struct Failure {
    message: Option<String>,
    code: i32,
}

impl From<ClientError> for Failure {
    fn from(error: ClientError) -> Self {
        Self {
            message: Some(error.message),
            code: i32::from(error.exit_code),
        }
    }
}

fn fail(message: &str, code: i32) -> Failure {
    Failure {
        message: Some(message.to_owned()),
        code,
    }
}

/// Writes one line to stdout; a closed pipe ends the command quietly.
fn say(text: &str) -> Result<(), Failure> {
    let mut out = io::stdout().lock();
    match writeln!(out, "{text}").and_then(|()| out.flush()) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => Err(Failure {
            message: None,
            code: 0,
        }),
        Err(error) => Err(fail(&format!("local file operation failed ({error})"), 6)),
    }
}

/// The environment as text (variables that are not text are left out).
fn environment() -> HashMap<String, String> {
    env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
        .collect()
}

/// The server a command reads, and the running `strata launch` it found when no address was given.
fn endpoint(
    server: &Server,
    environment: &HashMap<String, String>,
    discover: impl FnOnce(Option<&str>) -> Option<Value>,
) -> Result<(Endpoint, Value), Failure> {
    let named = server.url.is_some()
        || server.connection.is_some()
        || ["STRATA_URL", "STRATA_CONNECTION"]
            .iter()
            .any(|k| environment.get(*k).is_some_and(|v| !v.is_empty()));
    let found = if named {
        Value::Null
    } else {
        discover(None)
            .filter(|f| f.is_true("running") && f.text("url").is_some_and(|u| !u.is_empty()))
            .unwrap_or(Value::Null)
    };
    let url = found
        .text("url")
        .map(str::to_owned)
        .or_else(|| server.url.clone());
    let store = Store::from_environment()?;
    let resolved = connections::resolve(
        &store,
        url.as_deref(),
        server.connection.as_deref(),
        server.credential_env.as_deref(),
        server.timeout,
        environment,
    )?;
    let credential = resolved
        .text("credential_env")
        .and_then(|name| environment.get(name))
        .filter(|v| !v.is_empty())
        .cloned()
        .or_else(|| found.text("key").map(str::to_owned));
    let endpoint = Endpoint::new(
        resolved.text("url").unwrap_or(""),
        credential,
        resolved.num("timeout_s").unwrap_or(3.0),
        resolved.text("prefix").unwrap_or(""),
    )
    .map_err(|message| fail(&message, 2))?;
    Ok((endpoint, found))
}

fn envelope(fields: Value) -> Value {
    let mut out = Map::new();
    out.insert("schema_version".to_owned(), json!(1));
    out.insert("ok".to_owned(), json!(true));
    if let Value::Object(fields) = fields {
        out.extend(fields);
    }
    Value::Object(out)
}

fn status(
    args: &Status,
    discover: impl FnOnce(Option<&str>) -> Option<Value>,
) -> Result<(), Failure> {
    let machine = args.shot.json || args.shot.output == Output::Json;
    let (endpoint, _) = endpoint(&args.server, &environment(), discover)?;
    let snapshot = endpoint.snapshot()?;
    if machine {
        return say(&json_line(&envelope(json!({"snapshot": snapshot})), false));
    }
    if !args.shot.quiet {
        say(&strata_monitor::status_text(&snapshot))?;
    }
    Ok(())
}

fn monitor(
    args: &Monitor,
    discover: impl FnOnce(Option<&str>) -> Option<Value>,
) -> Result<(), Failure> {
    let machine = args.json || args.output == Output::Json;
    if !(0.5..=30.0).contains(&args.interval) || !(1..=50).contains(&args.requests) {
        return Err(fail(
            "--interval must be 0.5–30 seconds and --requests must be 1–50",
            2,
        ));
    }
    if machine && !args.once {
        return Err(fail(
            "JSON monitor output requires --once; interactive monitor uses a terminal",
            2,
        ));
    }
    if !args.once && !io::stdout().is_terminal() {
        return Err(fail(
            "interactive monitor needs a terminal; use --once or strata status --json",
            2,
        ));
    }
    let (endpoint, found) = endpoint(&args.server, &environment(), discover)?;
    if args.once {
        let snapshot = endpoint.snapshot()?;
        if machine {
            return say(&json_line(&envelope(json!({"snapshot": snapshot})), false));
        }
        if !args.quiet {
            say(&strata_monitor::status_text(&snapshot))?;
        }
        return Ok(());
    }
    let launch = args.launch_result.is_some();
    let connect = match &args.connect_info {
        Some(path) => {
            let text = fs::read_to_string(path)
                .map_err(|error| fail(&format!("local file operation failed ({error})"), 6))?;
            let info: Value = serde_json::from_str(&text)
                .map_err(|_| fail("the Connect view's launch file is not JSON", 2))?;
            Some(strata_monitor::ConnectInfo {
                url: info
                    .text("url")
                    .unwrap_or(endpoint.root.as_str())
                    .to_owned(),
                urls: info
                    .list("urls")
                    .iter()
                    .filter_map(|u| u.as_str().map(str::to_owned))
                    .collect(),
                key: endpoint.credential.clone().unwrap_or_default(),
                model: info.text("model").map(str::to_owned),
                context: info.key("context").as_u64(),
            })
        }
        None => None,
    };
    let name = |value: &dyn ValueEnumName| value.name();
    let options = strata_monitor::Options {
        endpoint,
        interval: args.interval,
        requests: args.requests as usize,
        theme: name(&args.theme),
        color: name(&args.color),
        glyphs: name(&args.glyphs),
        launch,
        connect,
        ask_quit: launch,
        view: args.view.clamp(1, 7) - 1,
        lan_url: found.text("lan_url").map(str::to_owned),
        note_file: args.note_file.clone(),
        last_run: args.last_run.clone(),
        notice: args.notice.clone(),
    };
    let outcome = strata_monitor::run(options).map_err(|error| {
        fail(
            &format!("the monitor could not use this terminal ({error})"),
            6,
        )
    })?;
    if let Some(path) = &args.launch_result {
        let action = match outcome {
            strata_monitor::Outcome::Detached | strata_monitor::Outcome::Keep => {
                json!({"action": "keep"})
            }
            strata_monitor::Outcome::Stop => json!({"action": "stop"}),
            strata_monitor::Outcome::Update(view) => json!({"action": "update", "view": view + 1}),
        };
        fs::write(path, format!("{action}\n"))
            .map_err(|error| fail(&format!("local file operation failed ({error})"), 6))?;
    }
    Ok(())
}

/// The lowercase name of a choice, as the monitor takes it.
trait ValueEnumName {
    fn name(&self) -> String;
}

impl<T: ValueEnum> ValueEnumName for T {
    fn name(&self) -> String {
        self.to_possible_value()
            .map(|v| v.get_name().to_owned())
            .unwrap_or_default()
    }
}

/// One activity record: a JSON line, or the line a person reads.
fn emit(record: &Value, machine: bool) -> Result<(), Failure> {
    if machine {
        let mut out = Map::new();
        out.insert("schema_version".to_owned(), json!(1));
        if let Some(fields) = record.as_object() {
            out.extend(fields.clone());
        }
        return say(&json_line(&Value::Object(out), false));
    }
    match record.text("type") {
        Some("activity") => say(&strata_monitor::activity_line(record, 120)),
        Some("gap") => say(&format!(
            "Activity #{}–#{} is absent from this bounded feed",
            record.key("from_seq"),
            record.key("to_seq")
        )),
        Some("instance_change") => say("Serving instance changed; activity sequence restarted"),
        _ => Ok(()),
    }
}

fn logs(args: &Logs, discover: impl FnOnce(Option<&str>) -> Option<Value>) -> Result<(), Failure> {
    if !(0.5..=30.0).contains(&args.interval) {
        return Err(fail("--interval must be 0.5–30 seconds", 2));
    }
    let mut output = args.output;
    if args.json {
        if args.follow || output == Stream::Jsonl {
            return Err(fail(
                "--json is one-shot only; use --follow --output jsonl",
                2,
            ));
        }
        output = Stream::Json;
    }
    if args.follow && output == Stream::Json {
        return Err(fail("--follow requires human or jsonl output", 2));
    }
    if !args.follow && output == Stream::Jsonl {
        return Err(fail("jsonl output requires --follow", 2));
    }
    if args.source == Source::Harness {
        return Err(fail(
            "shared local harness activity is unavailable; use --source runtime",
            5,
        ));
    }
    let machine = output != Stream::Human;
    let quiet = args.quiet && !machine;
    let (endpoint, _) = endpoint(&args.server, &environment(), discover)?;
    let snapshot = endpoint.snapshot()?;
    let activity = snapshot.key("activity");
    if !activity.is_true("available") {
        return Err(fail("request activity is unavailable on this server", 5));
    }
    let instance_id = snapshot.key("instance").key("id").clone();
    if !args.follow {
        let events = activity.list("events");
        if machine {
            return say(&json_line(
                &envelope(
                    json!({"source": "runtime_activity", "instance_id": instance_id,
                                 "last_seq": activity.key("last_seq"), "retained": events.len(), "events": events}),
                ),
                false,
            ));
        }
        if !quiet {
            say("Recent request activity (redacted; newest 32 only)")?;
        }
        for row in events {
            say(&strata_monitor::activity_line(row, 120))?;
        }
        if events.is_empty() && !quiet {
            say("No request transitions retained")?;
        }
        return Ok(());
    }
    if instance_id.as_str().is_none_or(str::is_empty) {
        return Err(fail(
            "request activity follow needs a serving instance ID",
            5,
        ));
    }
    let _ = ctrlc::set_handler(|| std::process::exit(0));
    if !machine && !quiet {
        say("Following redacted request activity (polling; Ctrl+C to detach)")?;
    }
    let (events, mut current, mut cursor) = activity_delta(&snapshot, None, None)?;
    for event in &events {
        emit(event, machine)?;
    }
    let mut failures = 0;
    loop {
        thread::sleep(Duration::from_secs_f64(args.interval));
        let step = endpoint
            .snapshot()
            .and_then(|snapshot| activity_delta(&snapshot, Some(&current), Some(cursor)));
        match step {
            Ok((events, id, seq)) => {
                if failures > 0 && !quiet {
                    eprintln!("strata: activity connection restored");
                }
                failures = 0;
                current = id;
                cursor = seq;
                for event in &events {
                    emit(event, machine)?;
                }
            }
            Err(error) if error.exit_code == 3 => {
                failures += 1;
                if failures >= 3 {
                    return Err(fail(
                        "request activity connection failed after 3 attempts",
                        3,
                    ));
                }
                if failures == 1 && !quiet {
                    eprintln!("strata: activity connection lost; retrying");
                }
            }
            Err(error) => return Err(error.into()),
        }
    }
}

/// Prints a payload: whole as JSON, or without its envelope, indented, for a person.
fn show(payload: Value, machine: bool, quiet: bool) -> Result<(), Failure> {
    if machine {
        return say(&json_line(&payload, false));
    }
    if quiet {
        return Ok(());
    }
    let mut payload = payload;
    if let Some(object) = payload.as_object_mut() {
        object.remove("schema_version");
        object.remove("ok");
    }
    say(&serde_json::to_string_pretty(&payload).unwrap_or_default())
}

fn machine_of(shot: &Shot) -> bool {
    shot.json || shot.output == Output::Json
}

fn connection(action: &ConnectionAction) -> Result<(), Failure> {
    let store = Store::from_environment()?;
    match action {
        ConnectionAction::List { shot } => {
            let rows = connections::list(&store)?;
            show(
                envelope(json!({"connections": rows})),
                machine_of(shot),
                shot.quiet,
            )
        }
        ConnectionAction::Show { name, shot } => {
            let (value, revision) = connections::load(&store, name)?;
            show(
                envelope(json!({"connection": value, "revision": revision})),
                machine_of(shot),
                shot.quiet,
            )
        }
        ConnectionAction::Create {
            name,
            url,
            prefix,
            credential_env,
            shot,
        } => {
            let (value, revision) = connections::create(&store, name, url, prefix, credential_env)?;
            show(
                envelope(json!({"connection": value, "revision": revision})),
                machine_of(shot),
                shot.quiet,
            )
        }
        ConnectionAction::Set {
            name,
            assignment,
            plan,
            if_revision,
            shot,
        } => {
            let (value, revision) = connections::propose(&store, name, assignment)?;
            if if_revision.as_ref().is_some_and(|r| *r != revision) {
                return Err(fail(
                    "connection changed since preview; inspect it again",
                    6,
                ));
            }
            let payload = if *plan {
                let would_save = value != connections::load(&store, name)?.0;
                envelope(
                    json!({"connection": value, "revision": revision, "would_save": would_save}),
                )
            } else {
                let (saved, new_revision) = connections::save(&store, name, &value, &revision)?;
                envelope(
                    json!({"connection": saved, "previous_revision": revision, "revision": new_revision}),
                )
            };
            show(payload, machine_of(shot), shot.quiet)
        }
    }
}

fn config(action: &ConfigAction) -> Result<(), Failure> {
    let ConfigAction::Show { server, shot, .. } = action;
    let store = Store::from_environment()?;
    let resolved = connections::resolve(
        &store,
        server.url.as_deref(),
        server.connection.as_deref(),
        server.credential_env.as_deref(),
        server.timeout,
        &environment(),
    )?;
    if machine_of(shot) {
        return say(&json_line(&envelope(json!({"effective": resolved})), false));
    }
    if shot.quiet {
        return Ok(());
    }
    say(&serde_json::to_string_pretty(&resolved).unwrap_or_default())
}

/// `strata connect` on this terminal: the home folder, the environment, stdout and stderr, and a question on the keyboard when
/// there is one.
fn connect_here(args: &Connect, discover: impl FnOnce(Option<&str>) -> Option<Value>) -> i32 {
    let mut discover = Some(discover);
    let mut out = io::stdout();
    let mut err = io::stderr();
    let mut world = World {
        home: connections::home(),
        environment: environment(),
        discover: Box::new(move |preset| discover.take().and_then(|find| find(preset))),
        ask: Box::new(|question, machine| {
            if !io::stdin().is_terminal() {
                return None;
            }
            if machine {
                eprintln!("{question}");
            } else {
                print!("{question}");
                let _ = io::stdout().flush();
            }
            let mut line = String::new();
            Some(
                io::stdin()
                    .read_line(&mut line)
                    .map_or_else(|_| String::new(), |_| line),
            )
        }),
        out: &mut out,
        err: &mut err,
    };
    connect::run(args, &mut world)
}

/// Runs a native command and returns its exit code. `discover` finds a running `strata launch` when no address was given.
pub fn run(args: &[OsString], discover: impl FnOnce(Option<&str>) -> Option<Value>) -> i32 {
    let words = std::iter::once(OsString::from("strata")).chain(args.iter().cloned());
    let cli = match Cli::try_parse_from(words) {
        Ok(cli) => cli,
        Err(error) => {
            let _ = error.print();
            return error.exit_code();
        }
    };
    if let Native::Connect(args) = &cli.command {
        return connect_here(args, discover);
    }
    let machine = match &cli.command {
        Native::Connect(_) => false,
        Native::Status(a) => machine_of(&a.shot),
        Native::Monitor(a) => a.json || a.output == Output::Json,
        Native::Logs(a) => a.json || a.output != Stream::Human,
        Native::Connection { action } => match action {
            ConnectionAction::Create { shot, .. }
            | ConnectionAction::Show { shot, .. }
            | ConnectionAction::List { shot }
            | ConnectionAction::Set { shot, .. } => machine_of(shot),
        },
        Native::Config {
            action: ConfigAction::Show { shot, .. },
        } => machine_of(shot),
    };
    let result = match &cli.command {
        Native::Status(a) => status(a, discover),
        Native::Monitor(a) => monitor(a, discover),
        Native::Logs(a) => logs(a, discover),
        Native::Connection { action } => connection(action),
        Native::Config { action } => config(action),
        Native::Connect(_) => Ok(()),
    };
    match result {
        Ok(()) => 0,
        Err(Failure {
            message: None,
            code,
        }) => code,
        Err(Failure {
            message: Some(message),
            code,
        }) => {
            if machine {
                let error = json!({"schema_version": 1, "ok": false, "error": {"code": code, "message": message}});
                let _ = writeln!(io::stdout(), "{}", json_line(&error, true));
            } else {
                eprintln!("strata: {message}");
            }
            code
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(line: &str) -> Vec<OsString> {
        line.split_whitespace().map(OsString::from).collect()
    }

    #[test]
    fn only_the_client_commands_are_run_here() {
        assert!(wants(&words("status --json")));
        assert!(wants(&words("monitor")));
        assert!(wants(&words("connection list")));
        assert!(wants(&words("connect opencode --check")));
        assert!(!wants(&words("serve")));
        assert!(!wants(&words("--version")));
        assert!(!wants(&[]));
    }

    #[test]
    fn bad_arguments_are_usage_errors() {
        assert_eq!(run(&words("status --output xml"), |_| None), 2);
        assert_eq!(run(&words("monitor --interval 0.1 --once"), |_| None), 2);
        assert_eq!(run(&words("logs --json --follow"), |_| None), 2);
        assert_eq!(run(&words("logs --output jsonl"), |_| None), 2);
        assert_eq!(
            run(
                &words("logs --source harness --url http://127.0.0.1:1"),
                |_| None
            ),
            5
        );
        assert_eq!(run(&words("status --url http://example.org"), |_| None), 2);
        assert_eq!(run(&words("status --help"), |_| None), 0);
    }

    #[test]
    fn without_an_address_the_running_launch_is_read_with_its_key() {
        let launch = |_: Option<&str>| {
            Some(json!({"running": true, "url": "http://127.0.0.1:8080", "key": "launch-key"}))
        };
        let quiet = HashMap::new();
        let (found, _) = endpoint(&Server::default(), &quiet, launch).unwrap();
        assert_eq!(found.root, "http://127.0.0.1:8080");
        assert_eq!(found.credential.as_deref(), Some("launch-key"));
        let given = Server {
            url: Some("http://127.0.0.1:9999".to_owned()),
            ..Server::default()
        };
        let (found, _) = endpoint(&given, &quiet, |_| panic!("not asked")).unwrap();
        assert_eq!(
            (found.root.as_str(), found.credential),
            ("http://127.0.0.1:9999", None)
        );
        let named = HashMap::from([("STRATA_URL".to_owned(), "http://127.0.0.1:7777".to_owned())]);
        let (found, _) = endpoint(&Server::default(), &named, |_| panic!("not asked")).unwrap();
        assert_eq!(found.root, "http://127.0.0.1:7777");
        let (found, _) = endpoint(&Server::default(), &quiet, |_| None).unwrap();
        assert_eq!(found.root, "http://127.0.0.1:8095");
        let stopped = |_: Option<&str>| {
            Some(json!({"running": false, "url": "http://127.0.0.1:8080", "key": "k"}))
        };
        let (found, _) = endpoint(&Server::default(), &quiet, stopped).unwrap();
        assert_eq!(
            (found.root.as_str(), found.credential),
            ("http://127.0.0.1:8095", None)
        );
    }

    #[test]
    fn an_unreachable_server_is_exit_3() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        drop(listener);
        assert_eq!(
            run(&words(&format!("status --json --url {url}")), |_| None),
            3
        );
        assert_eq!(
            run(&words(&format!("logs --url {url} --timeout 1")), |_| None),
            3
        );
    }
}
