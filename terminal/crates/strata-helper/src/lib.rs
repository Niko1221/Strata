use std::env;
use std::ffi::OsString;
use std::io::{self, BufRead, Read, Write};
use std::process;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use serde_json::{Value, json};

pub mod json;
pub mod python;

/// The protocol version in the command line and in every answer.
pub const PROTOCOL: u32 = 1;

/// The code of the refusal a long command gives when it was asked to stop.
pub const STOPPED: u8 = 130;

/// A refusal: the exit code the caller maps it to, and its message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    /// 1 to 255; 5 when nothing more precise applies.
    pub code: u8,
    /// One sentence for the person.
    pub message: String,
}

impl Refusal {
    /// A refusal with its own code.
    pub fn new(code: u8, message: impl Into<String>) -> Self {
        Self {
            code: code.max(1),
            message: message.into(),
        }
    }
}

impl From<String> for Refusal {
    fn from(message: String) -> Self {
        Self::new(5, message)
    }
}

/// What a command gives back: its `result`, or a refusal.
pub type Reply = Result<Value, Refusal>;

/// The system's words for a failed file operation, without Rust's `(os error N)`.
pub fn reason(error: &io::Error) -> String {
    let text = error.to_string();
    text.rsplit_once(" (os error ")
        .map_or(text.clone(), |(words, _)| words.to_owned())
}

/// Sends one event of a long command, before its answer: the line `{"protocol": 1, "event": ...}`.
pub fn event(event: Value) {
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "{}", json!({ "protocol": PROTOCOL, "event": event }));
    let _ = out.flush();
}

/// Whether the caller asked a long command to stop: it does so by closing the command's input.
#[derive(Clone)]
pub struct Stop(Arc<AtomicBool>);

impl Stop {
    /// Watches the standard input: the stop is asked when it ends.
    pub fn watch() -> Self {
        let stop = Self(Arc::new(AtomicBool::new(false)));
        let asked = stop.0.clone();
        thread::spawn(move || {
            let mut input = io::stdin();
            let mut sink = [0; 64];
            while matches!(input.read(&mut sink), Ok(1..)) {}
            asked.store(true, Ordering::SeqCst);
        });
        stop
    }

    /// The stop has been asked.
    pub fn asked(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }

    /// The refusal of a command that stopped.
    pub fn refusal() -> Refusal {
        Refusal::new(STOPPED, "stopped")
    }
}

/// Runs the command line `--strata-protocol 1 <command> <args...>` through `answer` and prints exactly one JSON object.
/// `answer` returns None for a command or arguments it does not know; that, and any other command line, is a usage error:
/// `usage` on stderr, exit 2 and nothing on stdout, so a caller of another protocol never misreads an answer.
pub fn run(usage: &str, answer: impl FnOnce(&str, &[OsString]) -> Option<Reply>) {
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    match envelope(&args, answer) {
        Some(envelope) => println!("{envelope}"),
        None => {
            eprintln!("{usage}");
            process::exit(2);
        }
    }
}

/// Runs a program whose commands each take one JSON value. `--strata-protocol 1 <command> <json>` answers once, as `run` does;
/// `--strata-protocol 1 session` answers the lines `{"command": "...", "args": <json>}` of its input in turn, each with one line, until
/// its input ends: one process for a caller that asks many small questions.
pub fn serve(usage: &str, mut answer: impl FnMut(&str, &Value) -> Option<Reply>) {
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    if let [flag, protocol, session] = args.as_slice()
        && flag == "--strata-protocol"
        && *protocol == *PROTOCOL.to_string()
        && session == "session"
    {
        let mut out = io::stdout().lock();
        for line in io::stdin().lock().lines() {
            let Ok(line) = line else {
                break;
            };
            let reply = request(&line, &mut answer);
            if writeln!(out, "{}", wrapped(reply))
                .and_then(|()| out.flush())
                .is_err()
            {
                break;
            }
        }
        return;
    }
    run(usage, |command, rest| match rest {
        [json] => serde_json::from_str(json.to_str()?)
            .ok()
            .and_then(|args: Value| answer(command, &args)),
        _ => None,
    });
}

/// The answer to one line of a session.
fn request(line: &str, answer: &mut impl FnMut(&str, &Value) -> Option<Reply>) -> Reply {
    let asked: Value = serde_json::from_str(line)
        .map_err(|_| Refusal::new(2, "a question of the session is not JSON"))?;
    let (Some(command), Some(args)) = (
        asked.get("command").and_then(Value::as_str),
        asked.get("args"),
    ) else {
        return Err(Refusal::new(
            2,
            "a question of the session has no command or no args",
        ));
    };
    answer(command, args).unwrap_or_else(|| {
        Err(Refusal::new(
            2,
            format!("{command} is not a question this program answers"),
        ))
    })
}

/// The JSON object of an answer.
fn wrapped(reply: Reply) -> Value {
    match reply {
        Ok(result) => json!({ "protocol": PROTOCOL, "ok": true, "result": result }),
        Err(refusal) => json!({
            "protocol": PROTOCOL,
            "ok": false,
            "error": { "code": refusal.code, "message": refusal.message },
        }),
    }
}

/// The JSON object for the arguments `args` (without the program's name), or None for a usage error.
fn envelope(
    args: &[OsString],
    answer: impl FnOnce(&str, &[OsString]) -> Option<Reply>,
) -> Option<Value> {
    let [flag, protocol, command, rest @ ..] = args else {
        return None;
    };
    if flag != "--strata-protocol" || *protocol != *PROTOCOL.to_string() {
        return None;
    }
    Some(wrapped(answer(command.to_str()?, rest)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(args: &[&str]) -> Option<Value> {
        let args: Vec<OsString> = args.iter().map(OsString::from).collect();
        envelope(&args, |command, rest| match (command, rest) {
            ("echo", [word]) => Some(Ok(json!({ "word": word.to_str() }))),
            ("refuse", []) => Some(Err("not a GGUF file".to_owned().into())),
            ("deny", []) => Some(Err(Refusal::new(4, "credential rejected"))),
            _ => None,
        })
    }

    #[test]
    fn a_session_answers_each_line() {
        let mut answer = |command: &str, args: &Value| match command {
            "double" => Some(
                args.as_f64()
                    .map(|x| json!(x * 2.0))
                    .ok_or_else(|| Refusal::new(3, "not a number")),
            ),
            _ => None,
        };
        assert_eq!(
            request(r#"{"command": "double", "args": 1.5}"#, &mut answer),
            Ok(json!(3.0))
        );
        assert_eq!(
            request(r#"{"command": "double", "args": "x"}"#, &mut answer),
            Err(Refusal::new(3, "not a number"))
        );
        assert_eq!(
            request(r#"{"command": "halve", "args": 1}"#, &mut answer),
            Err(Refusal::new(
                2,
                "halve is not a question this program answers"
            ))
        );
        assert_eq!(
            request("[", &mut answer).map_err(|refusal| refusal.code),
            Err(2)
        );
        assert_eq!(
            request(r#"{"command": "double"}"#, &mut answer).map_err(|refusal| refusal.code),
            Err(2)
        );
        assert_eq!(
            wrapped(Ok(json!([1]))),
            json!({"protocol": 1, "ok": true, "result": [1]})
        );
    }

    #[test]
    fn an_answer_and_a_refusal() {
        assert_eq!(
            line(&["--strata-protocol", "1", "echo", "hi"]),
            Some(json!({ "protocol": 1, "ok": true, "result": { "word": "hi" } }))
        );
        assert_eq!(
            line(&["--strata-protocol", "1", "refuse"]),
            Some(json!({
                "protocol": 1,
                "ok": false,
                "error": { "code": 5, "message": "not a GGUF file" },
            }))
        );
        assert_eq!(
            line(&["--strata-protocol", "1", "deny"]),
            Some(json!({
                "protocol": 1,
                "ok": false,
                "error": { "code": 4, "message": "credential rejected" },
            }))
        );
    }

    #[test]
    fn reasons_have_no_os_error_number() {
        let error = io::Error::from_raw_os_error(2);
        let text = error.to_string();
        assert_eq!(reason(&error), text.split(" (os error").next().unwrap());
        assert_eq!(reason(&io::Error::other("plain")), "plain");
    }

    #[test]
    fn anything_else_is_a_usage_error() {
        for args in [
            &[][..],
            &["--strata-protocol", "1"],
            &["--strata-protocol", "2", "refuse"],
            &["--protocol", "1", "refuse"],
            &["--strata-protocol", "1", "other"],
            &["--strata-protocol", "1", "echo"],
            &["--strata-protocol", "1", "refuse", "extra"],
        ] {
            assert_eq!(line(args), None, "{args:?}");
        }
    }
}
