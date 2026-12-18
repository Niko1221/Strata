use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};
use strata_fetch::{Ended, Event, Fetched, Job, Outcome, Probe, Repair, Small, Stream, Unread};
use strata_helper::{Refusal, Reply, Stop, event};
use strata_net::rule::{Failure, Rule};

const USAGE: &str = "usage: strata-fetch --strata-protocol 1 (hash <file> | get <job> | single <job> | repair <job> | read <request> | \
                     measure <test> | range-total <url> <times>)";

fn text(arg: &OsString) -> Result<&str, Refusal> {
    arg.to_str()
        .ok_or_else(|| Refusal::new(2, "an argument is not UTF-8"))
}

fn parsed<T>(arg: &OsString, parse: impl Fn(&str) -> Result<T, String>) -> Result<T, Refusal> {
    parse(text(arg)?).map_err(|message| Refusal::new(2, message))
}

fn tell(happened: Event) {
    event(match happened {
        Event::Have(have) => json!({ "have": have }),
        Event::Retrying(why) => json!({ "retrying": why }),
        Event::Waiting(line) => json!({ "waiting": line }),
    });
}

fn failure(failure: &Failure) -> Value {
    json!({
        "kind": failure.kind.name(),
        "host": failure.host,
        "seconds": failure.seconds,
        "detail": failure.detail,
    })
}

fn ended((outcome, have): Ended) -> Value {
    let mut answer = json!({ "have": have });
    let name = match outcome {
        Outcome::Done => "done",
        Outcome::NoRanges => "no-ranges",
        Outcome::Changed => "changed",
        Outcome::Disk(reason, room) => {
            answer["reason"] = json!(reason);
            answer["room"] = json!(room);
            "disk"
        }
        Outcome::Stalled(give_up) => {
            answer["give_up"] = json!(give_up);
            "stalled"
        }
        Outcome::Incomplete => "incomplete",
        Outcome::TooSlow(pace) => {
            answer["pace"] = json!(pace);
            "too-slow"
        }
        Outcome::Unreachable(gone) => {
            answer["failure"] = failure(&gone);
            "unreachable"
        }
        Outcome::Status(status) => {
            answer["status"] = json!(status);
            "status"
        }
        Outcome::Certificate => "certificate",
        Outcome::Oversized => "oversized",
        Outcome::Unopenable(reason) => {
            answer["reason"] = json!(reason);
            "unopenable"
        }
    };
    answer["outcome"] = json!(name);
    answer
}

fn repaired(repair: Repair) -> Value {
    match repair {
        Repair::Compared(damaged, pieces) => {
            json!({ "outcome": "compared", "damaged": damaged, "pieces": pieces })
        }
        Repair::Unavailable => json!({ "outcome": "unavailable" }),
        Repair::Failed(reason) => json!({ "outcome": "failed", "reason": reason }),
    }
}

fn fetched(answer: Result<Fetched, Unread>, given_up: BTreeMap<String, f64>) -> Value {
    match answer {
        Ok(fetched) => json!({
            "status": fetched.status,
            "url": fetched.url,
            "headers": fetched.headers,
            "body": STANDARD.encode(fetched.body),
            "given_up": given_up,
        }),
        Err(unread) => json!({
            "failure": unread.kind,
            "host": unread.host,
            "seconds": unread.seconds,
            "detail": unread.detail,
            "given_up": given_up,
        }),
    }
}

fn long(work: impl FnOnce(&dyn Fn() -> bool) -> Result<Value, Refusal>) -> Reply {
    let stop = Stop::watch();
    work(&|| stop.asked())
}

/// A rule with the times a job gives and the hosts its caller gave up earlier in its run.
fn rule(times: &strata_net::rule::Times, given_up: &BTreeMap<String, f64>) -> Arc<Rule> {
    let rule = Rule::timed(times.clone());
    rule.recall(given_up);
    Arc::new(rule)
}

fn main() {
    strata_helper::run(USAGE, |command, args| match (command, args) {
        ("hash", [path]) => Some(long(|stopped| {
            strata_fetch::hash(Path::new(path), stopped, |read| {
                event(json!({ "read": read }))
            })
            .map(|(sha256, size)| json!({ "sha256": sha256, "size": size }))
        })),
        ("get", [arg]) => Some(parsed(arg, Job::parse).and_then(|job| {
            long(|stopped| strata_fetch::parallel(&job, stopped, tell).map(ended))
        })),
        ("single", [arg]) => Some(parsed(arg, Stream::parse).and_then(|job| {
            long(|stopped| {
                let rule = rule(&job.times, &job.given_up);
                strata_fetch::single(&job, &rule, stopped, tell).map(|done| {
                    let mut answer = ended(done);
                    answer["given_up"] = json!(rule.given_up());
                    answer
                })
            })
        })),
        ("repair", [arg]) => Some(parsed(arg, Job::parse).and_then(|job| {
            long(|stopped| strata_fetch::repair(&job, stopped, tell).map(repaired))
        })),
        ("read", [arg]) => Some(parsed(arg, Small::parse).and_then(|job| {
            long(|stopped| {
                let rule = rule(&job.times, &job.given_up);
                let reading = {
                    let rule = Arc::clone(&rule);
                    thread::spawn(move || {
                        strata_fetch::read(&job, &rule, &|line| {
                            tell(Event::Waiting(line.to_owned()))
                        })
                    })
                };
                while !reading.is_finished() {
                    if stopped() {
                        return Err(Stop::refusal());
                    }
                    thread::sleep(Duration::from_millis(50));
                }
                let answer = reading
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
                Ok(fetched(answer, rule.given_up()))
            })
        })),
        ("measure", [arg]) => Some(
            parsed(arg, Probe::parse).map(|job| json!({ "rate": strata_fetch::measure(&job) })),
        ),
        ("range-total", [url, times]) => Some(text(url).and_then(|url| {
            let times = parsed(times, strata_fetch::times)?;
            Ok(json!({ "total": strata_fetch::range_total(url, &times) }))
        })),
        _ => None,
    });
}
