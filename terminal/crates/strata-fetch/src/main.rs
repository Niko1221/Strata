use std::ffi::OsString;
use std::path::Path;

use serde_json::{Value, json};
use strata_fetch::{Ended, Event, Job, Outcome, Repair, Tuning};
use strata_helper::{Refusal, Reply, Stop, event};

const USAGE: &str = "usage: strata-fetch --strata-protocol 1 (hash <file> | get <job> | single <job> | repair <job> | range-total <url> <tuning>)";

fn text(arg: &OsString) -> Result<&str, Refusal> {
    arg.to_str()
        .ok_or_else(|| Refusal::new(2, "an argument is not UTF-8"))
}

fn job(arg: &OsString) -> Result<Job, Refusal> {
    Job::parse(text(arg)?).map_err(|message| Refusal::new(2, message))
}

fn tell(happened: Event) {
    event(match happened {
        Event::Have(have) => json!({ "have": have }),
        Event::Retrying(why) => json!({ "retrying": why }),
    });
}

fn ended((outcome, have): Ended) -> Value {
    let (name, reason, pace) = match outcome {
        Outcome::Done => ("done", None, None),
        Outcome::NoRanges => ("no-ranges", None, None),
        Outcome::Changed => ("changed", None, None),
        Outcome::Disk(words) => ("disk", Some(words), None),
        Outcome::Stalled => ("stalled", None, None),
        Outcome::Incomplete => ("incomplete", None, None),
        Outcome::TooSlow(pace) => ("too-slow", None, Some(pace)),
    };
    let mut answer = json!({ "outcome": name, "have": have });
    if let Some(reason) = reason {
        answer["reason"] = json!(reason);
    }
    if let Some(pace) = pace {
        answer["pace"] = json!(pace);
    }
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

fn long(work: impl FnOnce(&dyn Fn() -> bool) -> Result<Value, Refusal>) -> Reply {
    let stop = Stop::watch();
    work(&|| stop.asked())
}

fn main() {
    strata_helper::run(USAGE, |command, args| match (command, args) {
        ("hash", [path]) => Some(long(|stopped| {
            strata_fetch::hash(Path::new(path), stopped, |read| {
                event(json!({ "read": read }))
            })
            .map(|(sha256, size)| json!({ "sha256": sha256, "size": size }))
        })),
        ("get", [arg]) => Some(job(arg).and_then(|job| {
            long(|stopped| strata_fetch::parallel(&job, stopped, tell).map(ended))
        })),
        ("single", [arg]) => {
            Some(job(arg).and_then(|job| {
                long(|stopped| strata_fetch::single(&job, stopped, tell).map(ended))
            }))
        }
        ("repair", [arg]) => Some(job(arg).and_then(|job| {
            long(|stopped| strata_fetch::repair(&job, stopped, tell).map(repaired))
        })),
        ("range-total", [url, tuning]) => Some(text(url).and_then(|url| {
            let tuning =
                Tuning::parse(text(tuning)?).map_err(|message| Refusal::new(2, message))?;
            Ok(json!({ "total": strata_fetch::range_total(url, &tuning) }))
        })),
        _ => None,
    });
}
