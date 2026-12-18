use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{LazyLock, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::Value;
use ureq::config::Config;
use ureq::http::{Response, Uri};
use ureq::unversioned::resolver::{DefaultResolver, ResolvedSocketAddrs, Resolver};
use ureq::unversioned::transport::{DefaultConnector, NextTimeout};
use ureq::{Agent, Body, Error};

const RETRY_HTTP: [u16; 6] = [408, 429, 500, 502, 503, 504];

/// The times of the network rule, in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct Times {
    /// The longest each try may wait for its connection and the answer's headers (name lookup, connection, TLS, the answer): the
    /// first try, then the one retry.
    pub tries: Vec<f64>,
    /// The pause before the retry.
    pub gap: f64,
    /// No byte of an answer for this long ends its connection.
    pub stall: f64,
    /// The first line naming a host that has not answered yet comes after this long.
    pub wait_after: f64,
    /// ... and the next ones this far apart.
    pub wait_every: f64,
    /// A host given up after every try is not asked again in this run for this long.
    pub host_memory: f64,
    /// A host that refused the connection stays in the note of refused hosts for this long.
    pub refused_note: f64,
}

impl Default for Times {
    fn default() -> Self {
        Self {
            tries: vec![12.0, 30.0],
            gap: 2.0,
            stall: 60.0,
            wait_after: 5.0,
            wait_every: 10.0,
            host_memory: 600.0,
            refused_note: 6.0 * 3600.0,
        }
    }
}

#[derive(Deserialize)]
struct Words {
    waiting: String,
    no_answer: String,
    offline: String,
    again: String,
    next: String,
}

static WORDS: LazyLock<Words> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../data/net_words.json"))
        .expect("data/net_words.json holds the rule's words")
});

fn fill(template: &str, values: &[(&str, &str)]) -> String {
    values
        .iter()
        .fold(template.to_owned(), |text, (name, value)| {
            text.replace(&format!("{{{name}}}"), value)
        })
}

fn seconds(value: f64) -> Duration {
    Duration::try_from_secs_f64(value).unwrap_or_default()
}

/// Why a host could not be used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gone {
    /// It did not answer in time, or broke every connection before its answer.
    NoAnswer,
    /// This computer could not connect at all: no name, no route, or refused.
    Offline,
    /// It was given up earlier in this run.
    Again,
}

/// A host the rule gave up.
#[derive(Debug, Clone, PartialEq)]
pub struct Failure {
    /// The host's name.
    pub host: String,
    /// Why.
    pub kind: Gone,
    /// How long this request waited.
    pub seconds: f64,
}

impl Failure {
    /// The plain sentence, with `what` naming what could not be downloaded ("the draft layer").
    pub fn headline(&self, what: &str) -> String {
        let words = match self.kind {
            Gone::NoAnswer => &WORDS.no_answer,
            Gone::Offline => &WORDS.offline,
            Gone::Again => &WORDS.again,
        };
        let waited = self.seconds.round_ties_even().max(1.0).to_string();
        fill(
            words,
            &[("host", &self.host), ("what", what), ("seconds", &waited)],
        )
    }

    /// The one next step.
    pub fn next_step(&self) -> String {
        fill(&WORDS.next, &[("host", &self.host)])
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(&self.headline("the download"))
    }
}

/// What a request under the rule brought instead of an answer.
#[derive(Debug)]
pub enum Missed {
    /// The host was given up.
    Unreachable(Failure),
    /// The server answered with an error status (after the one retry of a passing one).
    Status(Response<Body>),
    /// Anything the rule does not judge (a refused certificate, a broken address), as it happened.
    Other(Error),
}

/// One request: the address, HEAD or GET, and its headers.
pub struct Ask<'a> {
    /// The address.
    pub url: &'a str,
    /// A HEAD, not a GET.
    pub head: bool,
    /// The headers sent with it.
    pub headers: &'a [(&'a str, &'a str)],
}

enum Judged {
    Offline { refused: bool },
    NoAnswer,
    Retry,
    Other,
}

fn judge(error: &Error) -> Judged {
    match error {
        Error::HostNotFound => Judged::Offline { refused: false },
        Error::Timeout(_) => Judged::NoAnswer,
        Error::Protocol(_) | Error::LargeResponseHeader(..) => Judged::Retry,
        Error::Io(error) => match error.kind() {
            io::ErrorKind::ConnectionRefused => Judged::Offline { refused: true },
            io::ErrorKind::HostUnreachable
            | io::ErrorKind::NetworkUnreachable
            | io::ErrorKind::NetworkDown => Judged::Offline { refused: false },
            io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => Judged::NoAnswer,
            io::ErrorKind::ConnectionReset
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::BrokenPipe
            | io::ErrorKind::UnexpectedEof => Judged::Retry,
            _ => Judged::Other,
        },
        _ => Judged::Other,
    }
}

fn netloc(url: &str) -> &str {
    let rest = match url.split_once(':') {
        Some((scheme, rest))
            if scheme.starts_with(|first: char| first.is_ascii_alphabetic())
                && scheme
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c)) =>
        {
            rest
        }
        _ => url,
    };
    rest.strip_prefix("//")
        .and_then(|after| after.split(['/', '?', '#']).next())
        .unwrap_or("")
}

/// The address's host as Python's `urlsplit` names it (lowercase); the address itself when it has none.
fn host_of(url: &str) -> String {
    let info = netloc(url)
        .rsplit_once('@')
        .map_or(netloc(url), |(_, info)| info);
    let host = match info.split_once('[') {
        Some((_, bracketed)) => bracketed.split(']').next().unwrap_or(""),
        None => info.split(':').next().unwrap_or(""),
    };
    if host.is_empty() {
        url.to_owned()
    } else {
        host.to_lowercase()
    }
}

fn key_of(url: &str) -> String {
    let place = netloc(url);
    if place.is_empty() {
        host_of(url)
    } else {
        place.to_lowercase()
    }
}

#[derive(Debug, Default)]
struct Lookup(DefaultResolver);

impl Resolver for Lookup {
    fn resolve(
        &self,
        uri: &Uri,
        config: &Config,
        timeout: NextTimeout,
    ) -> Result<ResolvedSocketAddrs, Error> {
        self.0
            .resolve(uri, config, timeout)
            .map_err(|error| match error {
                Error::Io(_) => Error::HostNotFound,
                other => other,
            })
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Where the note of refused hosts lives: `net/refused-hosts.json` in Strata's state folder (`strata_control/paths.state_base`).
fn note_path() -> Option<PathBuf> {
    let given = |name: &str| env::var_os(name).filter(|value| !value.is_empty());
    let home = env::home_dir();
    let base = if cfg!(windows) {
        given("LOCALAPPDATA")
            .map(PathBuf::from)
            .or_else(|| home.map(|home| home.join("AppData").join("Local")))?
            .join("Strata")
    } else {
        given("XDG_STATE_HOME")
            .map(PathBuf::from)
            .or_else(|| home.map(|home| home.join(".local").join("state")))?
            .join("strata")
    };
    Some(base.join("net").join("refused-hosts.json"))
}

fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |since| since.as_secs_f64())
}

fn load(path: &Path) -> BTreeMap<String, f64> {
    let Some(Value::Object(found)) = fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
    else {
        return BTreeMap::new();
    };
    found
        .into_iter()
        .filter_map(|(key, value)| Some((key, value.as_f64()?)))
        .collect()
}

fn save(path: &Path, hosts: &BTreeMap<String, f64>) {
    if hosts.is_empty() {
        let _ = fs::remove_file(path);
        return;
    }
    let mut spare = path.as_os_str().to_owned();
    spare.push(".tmp");
    let spare = PathBuf::from(spare);
    let text = strata_helper::json::dumps(hosts, None, true);
    let written = path
        .parent()
        .map_or(Ok(()), fs::create_dir_all)
        .and_then(|()| fs::write(&spare, text))
        .and_then(|()| fs::rename(&spare, path));
    if written.is_err() {
        let _ = fs::remove_file(&spare);
    }
}

/// The rule every request to the network follows (the install, update and launch path):
///
/// 1. Each try waits a bounded time for its connection and the answer's headers: 12 s, then 30 s on the one retry.
/// 2. A clear answer is final at once: no such host, a refused connection, no route, a refused certificate, an HTTP error other
///    than 408, 429 and 5xx.
/// 3. One retry, 2 s later, for a timeout, a connection broken before the answer, or HTTP 408, 429 and 5xx. A host given up after
///    both is not asked again in this run for 10 minutes: the next request to it fails at once.
/// 4. A host that refused the connection is written to a small note in Strata's state folder (removed by its first answer), which the
///    automatic update check reads.
/// 5. Once the answer has come, a read that gets no byte for 60 s ends the connection.
/// 6. While a host has not answered, a line names it after 5 s, then every 10 s.
///
/// Proxies come from the environment (and the system's settings on Windows), certificates from the system's store.
pub struct Rule {
    times: Times,
    agent: Agent,
    memory: Mutex<HashMap<String, Instant>>,
    note: Option<PathBuf>,
    writing: Mutex<()>,
}

impl Default for Rule {
    fn default() -> Self {
        Self::with(Times::default(), note_path())
    }
}

impl Rule {
    /// The rule with these times, writing refused hosts to `note` (none: they are not written).
    pub fn with(times: Times, note: Option<PathBuf>) -> Self {
        let config = Agent::config_builder()
            .http_status_as_error(false)
            .timeout_per_read(Some(seconds(times.stall)))
            .tls_config(crate::tls())
            .build();
        Self {
            agent: Agent::with_parts(config, DefaultConnector::new(), Lookup::default()),
            times,
            memory: Mutex::new(HashMap::new()),
            note,
            writing: Mutex::new(()),
        }
    }

    /// The answer of `ask` under the rule: `say` gets the lines naming a host that has not answered yet. `check_memory`: a host given
    /// up earlier in this run fails at once.
    pub fn open(
        &self,
        ask: &Ask<'_>,
        say: Option<&(dyn Fn(&str) + Sync)>,
        check_memory: bool,
    ) -> Result<Response<Body>, Missed> {
        let host = host_of(ask.url);
        let key = key_of(ask.url);
        if check_memory && self.failed_recently(&key) {
            return Err(Missed::Unreachable(Failure {
                host,
                kind: Gone::Again,
                seconds: 0.0,
            }));
        }
        let start = Instant::now();
        thread::scope(|scope| {
            let (answered, waiting) = mpsc::channel::<()>();
            if let Some(say) = say {
                let host = host.as_str();
                scope.spawn(move || self.wait_line(host, say, &waiting));
            }
            let answer = self.tries(ask, &host, &key, start);
            drop(answered);
            answer
        })
    }

    fn wait_line(&self, host: &str, say: &(dyn Fn(&str) + Sync), answered: &Receiver<()>) {
        let start = Instant::now();
        let mut pause = seconds(self.times.wait_after);
        while answered.recv_timeout(pause) == Err(RecvTimeoutError::Timeout) {
            let waited = start.elapsed().as_secs().to_string();
            say(&fill(
                &WORDS.waiting,
                &[("host", host), ("seconds", &waited)],
            ));
            pause = seconds(self.times.wait_every);
        }
    }

    fn call(&self, ask: &Ask<'_>, limit: f64) -> Result<Response<Body>, Error> {
        let mut request = if ask.head {
            self.agent.head(ask.url)
        } else {
            self.agent.get(ask.url)
        };
        for (name, value) in ask.headers {
            request = request.header(*name, *value);
        }
        let phase = Some(seconds(limit));
        request
            .config()
            .timeout_resolve(phase)
            .timeout_connect(phase)
            .timeout_send_request(phase)
            .timeout_recv_response(phase)
            .build()
            .call()
    }

    fn tries(
        &self,
        ask: &Ask<'_>,
        host: &str,
        key: &str,
        start: Instant,
    ) -> Result<Response<Body>, Missed> {
        let failure = |kind| Failure {
            host: host.to_owned(),
            kind,
            seconds: start.elapsed().as_secs_f64(),
        };
        for (index, limit) in self.times.tries.iter().enumerate() {
            let last = index + 1 == self.times.tries.len();
            match self.call(ask, *limit) {
                Ok(answer) if answer.status().is_success() => {
                    self.forget_refusal(key);
                    return Ok(answer);
                }
                Ok(answer) => {
                    if RETRY_HTTP.contains(&answer.status().as_u16()) && !last {
                        drop(answer);
                        thread::sleep(seconds(self.times.gap));
                        continue;
                    }
                    self.forget_refusal(key);
                    return Err(Missed::Status(answer));
                }
                Err(error) => match judge(&error) {
                    Judged::NoAnswer | Judged::Retry if !last => {
                        thread::sleep(seconds(self.times.gap));
                    }
                    Judged::NoAnswer | Judged::Retry => {
                        lock(&self.memory).insert(key.to_owned(), Instant::now());
                        return Err(Missed::Unreachable(failure(Gone::NoAnswer)));
                    }
                    Judged::Offline { refused } => {
                        if refused {
                            self.remember_refusal(key);
                        }
                        return Err(Missed::Unreachable(failure(Gone::Offline)));
                    }
                    Judged::Other => return Err(Missed::Other(error)),
                },
            }
        }
        Err(Missed::Unreachable(failure(Gone::NoAnswer)))
    }

    fn failed_recently(&self, key: &str) -> bool {
        let mut memory = lock(&self.memory);
        match memory.get(key) {
            Some(at) if at.elapsed() < seconds(self.times.host_memory) => true,
            Some(_) => {
                memory.remove(key);
                false
            }
            None => false,
        }
    }

    fn remember_refusal(&self, key: &str) {
        let Some(path) = &self.note else {
            return;
        };
        let _writing = lock(&self.writing);
        let now = now();
        let mut hosts: BTreeMap<String, f64> = load(path)
            .into_iter()
            .filter(|(_, at)| (0.0..self.times.refused_note).contains(&(now - at)))
            .collect();
        hosts.insert(key.to_owned(), now);
        save(path, &hosts);
    }

    fn forget_refusal(&self, key: &str) {
        let Some(path) = &self.note else {
            return;
        };
        let _writing = lock(&self.writing);
        if !path.is_file() {
            return;
        }
        let mut hosts = load(path);
        if hosts.remove(key).is_some() {
            save(path, &hosts);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    fn quick() -> Times {
        Times {
            tries: vec![0.4, 0.8],
            gap: 0.05,
            stall: 2.0,
            wait_after: 0.2,
            wait_every: 0.3,
            host_memory: 600.0,
            refused_note: 3600.0,
        }
    }

    fn get(url: &str) -> Ask<'_> {
        Ask {
            url,
            head: false,
            headers: &[],
        }
    }

    fn unreachable(result: Result<Response<Body>, Missed>) -> Failure {
        match result {
            Err(Missed::Unreachable(failure)) => failure,
            other => panic!("not a failure: {other:?}"),
        }
    }

    fn black_hole() -> (TcpListener, String) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/file", listener.local_addr().unwrap());
        (listener, url)
    }

    fn refused_port() -> u16 {
        TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port()
    }

    fn read_request(stream: &mut TcpStream) {
        let mut seen = Vec::new();
        let mut byte = [0];
        while !seen.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
            seen.push(byte[0]);
        }
    }

    fn serve(listener: TcpListener, answers: Vec<&'static str>) -> Arc<AtomicUsize> {
        let asked = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&asked);
        thread::spawn(move || {
            for (stream, answer) in listener.incoming().zip(answers) {
                let mut stream = stream.unwrap();
                read_request(&mut stream);
                count.fetch_add(1, Ordering::SeqCst);
                let _ = stream.write_all(answer.as_bytes());
            }
        });
        asked
    }

    const OK: &str = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
    const BUSY: &str = "HTTP/1.1 503 Busy\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    const MISSING: &str =
        "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";

    #[test]
    fn the_words_come_from_the_shared_file() {
        let failure = Failure {
            host: "huggingface.co".into(),
            kind: Gone::Offline,
            seconds: 0.2,
        };
        assert_eq!(
            failure.headline("the draft layer"),
            "This computer could not connect to huggingface.co (it looks offline), so the draft layer could not be downloaded."
        );
        assert!(failure.next_step().starts_with(
            "Check that this computer can open https://huggingface.co, then run the same command again"
        ));
        let waited = |seconds| {
            Failure {
                host: "h".into(),
                kind: Gone::NoAnswer,
                seconds,
            }
            .to_string()
        };
        assert_eq!(
            waited(44.4),
            "h did not answer within 44 seconds, so the download could not be downloaded."
        );
        assert_eq!(waited(2.5), waited(2.0));
        assert_eq!(waited(0.1), waited(1.0));
        assert!(
            Failure {
                host: "h".into(),
                kind: Gone::Again,
                seconds: 0.0,
            }
            .to_string()
            .starts_with("h did not answer a moment ago either")
        );
    }

    #[test]
    fn hosts_and_keys_are_python_s() {
        assert_eq!(host_of("https://HuggingFace.co/a/b?c#d"), "huggingface.co");
        assert_eq!(key_of("https://HuggingFace.co/a"), "huggingface.co");
        assert_eq!(host_of("http://user:pw@127.0.0.1:8080/x"), "127.0.0.1");
        assert_eq!(key_of("http://127.0.0.1:8080/x"), "127.0.0.1:8080");
        assert_eq!(host_of("http://[::1]:9/x"), "::1");
        assert_eq!(key_of("http://[::1]:9/x"), "[::1]:9");
        assert_eq!(host_of("no address"), "no address");
        assert_eq!(key_of("relative/path"), "relative/path");
    }

    #[test]
    fn a_black_hole_is_given_up_after_both_tries_and_then_at_once() {
        let (listener, url) = black_hole();
        let rule = Rule::with(quick(), None);
        let said = Mutex::new(Vec::new());
        let say = |line: &str| lock(&said).push(line.to_owned());
        let began = Instant::now();
        let failure = unreachable(rule.open(&get(&url), Some(&say), true));
        let waited = began.elapsed().as_secs_f64();
        assert_eq!(failure.kind, Gone::NoAnswer);
        assert!((1.2..2.5).contains(&waited), "{waited}");
        assert!(!lock(&said).is_empty());
        assert!(lock(&said)[0].starts_with("Waiting for 127.0.0.1 to answer ("));
        let again = unreachable(rule.open(&get(&url), None, true));
        assert_eq!(again.kind, Gone::Again);
        assert_eq!(again.seconds, 0.0);
        let unchecked = unreachable(rule.open(&get(&url), None, false));
        assert_eq!(unchecked.kind, Gone::NoAnswer);
        drop(listener);
    }

    #[test]
    fn a_refused_port_fails_at_once_and_is_noted_until_it_answers() {
        let folder = tempfile::tempdir().unwrap();
        let note = folder.path().join("net").join("refused-hosts.json");
        let rule = Rule::with(quick(), Some(note.clone()));
        let port = refused_port();
        let url = format!("http://127.0.0.1:{port}/feed.json");
        let began = Instant::now();
        let failure = unreachable(rule.open(&get(&url), None, true));
        assert_eq!(failure.kind, Gone::Offline);
        assert!(began.elapsed() < Duration::from_millis(400));
        let written = fs::read_to_string(&note).unwrap();
        assert!(
            written.starts_with(&format!("{{\"127.0.0.1:{port}\": ")),
            "{written}"
        );
        let listener = TcpListener::bind(("127.0.0.1", port)).unwrap();
        serve(listener, vec![OK]);
        let answer = rule.open(&get(&url), None, true).unwrap();
        assert_eq!(answer.status().as_u16(), 200);
        assert!(!note.exists(), "the first answer removes the host");
    }

    #[test]
    fn the_note_keeps_other_hosts_and_drops_expired_and_damaged_entries() {
        let folder = tempfile::tempdir().unwrap();
        let note = folder.path().join("refused-hosts.json");
        let rule = Rule::with(quick(), Some(note.clone()));
        let kept = now() - 10.0;
        fs::write(
            &note,
            format!(r#"{{"old:1": 5.0, "kept:2": {kept}, "bad:3": "x", "flag:4": true}}"#),
        )
        .unwrap();
        rule.remember_refusal("new:5");
        let hosts = load(&note);
        assert_eq!(
            hosts.keys().collect::<Vec<_>>(),
            ["kept:2", "new:5"],
            "{hosts:?}"
        );
        rule.forget_refusal("kept:2");
        assert_eq!(load(&note).keys().collect::<Vec<_>>(), ["new:5"]);
        fs::write(&note, "not json").unwrap();
        rule.forget_refusal("new:5");
        assert_eq!(fs::read_to_string(&note).unwrap(), "not json");
        rule.remember_refusal("other:6");
        assert_eq!(load(&note).keys().collect::<Vec<_>>(), ["other:6"]);
        rule.forget_refusal("other:6");
        assert!(!note.exists());
    }

    #[test]
    fn a_passing_error_is_tried_once_more() {
        let (listener, url) = black_hole();
        let asked = serve(listener, vec![BUSY, OK]);
        let answer = Rule::with(quick(), None)
            .open(&get(&url), None, true)
            .unwrap();
        assert_eq!(answer.status().as_u16(), 200);
        assert_eq!(asked.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn a_lasting_or_clear_error_is_the_answer() {
        let (listener, url) = black_hole();
        let asked = serve(listener, vec![BUSY, BUSY]);
        match Rule::with(quick(), None).open(&get(&url), None, true) {
            Err(Missed::Status(answer)) => assert_eq!(answer.status().as_u16(), 503),
            other => panic!("{other:?}"),
        }
        assert_eq!(asked.load(Ordering::SeqCst), 2);
        let (listener, url) = black_hole();
        let asked = serve(listener, vec![MISSING, OK]);
        match Rule::with(quick(), None).open(&get(&url), None, true) {
            Err(Missed::Status(answer)) => assert_eq!(answer.status().as_u16(), 404),
            other => panic!("{other:?}"),
        }
        assert_eq!(asked.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn connections_broken_before_the_answer_are_given_up_and_remembered() {
        let (listener, url) = black_hole();
        let asked = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&asked);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                read_request(&mut stream);
                count.fetch_add(1, Ordering::SeqCst);
                drop(stream);
            }
        });
        let rule = Rule::with(quick(), None);
        let failure = unreachable(rule.open(&get(&url), None, true));
        assert_eq!(failure.kind, Gone::NoAnswer);
        assert_eq!(asked.load(Ordering::SeqCst), 2);
        assert_eq!(
            unreachable(rule.open(&get(&url), None, true)).kind,
            Gone::Again
        );
    }

    #[test]
    fn a_name_that_does_not_exist_is_offline() {
        let uri: Uri = "http://no-such-host.invalid/x".parse().unwrap();
        let found = Lookup::default().resolve(&uri, &Config::default(), NextTimeout::default());
        assert!(matches!(found, Err(Error::HostNotFound)), "{found:?}");
        assert!(matches!(
            judge(&Error::HostNotFound),
            Judged::Offline { refused: false }
        ));
    }

    #[test]
    fn a_stalled_answer_ends_its_read() {
        let (listener, url) = black_hole();
        thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            read_request(&mut stream);
            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nab");
            thread::sleep(Duration::from_secs(5));
        });
        let times = Times {
            stall: 0.3,
            ..quick()
        };
        let answer = Rule::with(times, None)
            .open(&get(&url), None, true)
            .unwrap();
        let mut body = Vec::new();
        let began = Instant::now();
        let read = answer.into_body().into_reader().read_to_end(&mut body);
        assert!(read.is_err());
        assert_eq!(body, b"ab");
        assert!(began.elapsed() < Duration::from_secs(2));
    }
}
