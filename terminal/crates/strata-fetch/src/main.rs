use std::path::Path;

use serde_json::json;
use strata_helper::{Stop, event};

const USAGE: &str = "usage: strata-fetch --strata-protocol 1 hash <file>";

fn main() {
    strata_helper::run(USAGE, |command, args| match (command, args) {
        ("hash", [path]) => {
            let stop = Stop::watch();
            Some(
                strata_fetch::hash(
                    Path::new(path),
                    || stop.asked(),
                    |read| event(json!({ "read": read })),
                )
                .map(|(sha256, size)| json!({ "sha256": sha256, "size": size })),
            )
        }
        _ => None,
    });
}
