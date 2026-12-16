//! `strata connect` without a harness: the list of apps Strata can prepare for.
//!
//! The app metadata is the same table as `strata_cli/launch/harness.py`.  A named harness, `--check`, `--write` and the
//! connection flags keep the Python path; the list-only path (human or `--output json`) runs natively.

use std::ffi::OsString;
use std::process::ExitCode;

use serde_json::{json, Value};

struct Harness {
    id: &'static str,
    title: &'static str,
    speaks: &'static str,
    tested: &'static str,
    built_in: bool,
}

const HARNESSES: &[Harness] = &[
    Harness {
        id: "opencode",
        title: "OpenCode",
        speaks: "chat + tools",
        tested: "opencode 2.2.3",
        built_in: false,
    },
    Harness {
        id: "codex",
        title: "Codex CLI",
        speaks: "responses + tools",
        tested: "codex-cli 0.163.0",
        built_in: false,
    },
    Harness {
        id: "claude-code",
        title: "Claude Code",
        speaks: "messages + tools",
        tested: "Claude Code 2.1.302",
        built_in: false,
    },
    Harness {
        id: "cline",
        title: "Cline",
        speaks: "chat + tools",
        tested: "Cline 3.17",
        built_in: false,
    },
    Harness {
        id: "omp",
        title: "oh-my-pi (omp)",
        speaks: "chat + tools",
        tested: "omp 18.11.2",
        built_in: false,
    },
    Harness {
        id: "pi",
        title: "pi (pi.dev)",
        speaks: "chat + tools",
        tested: "pi 0.74.2",
        built_in: false,
    },
    Harness {
        id: "hermes",
        title: "Hermes Agent",
        speaks: "chat + tools",
        tested: "Hermes Agent 2026.9.24",
        built_in: false,
    },
    Harness {
        id: "openclaw",
        title: "OpenClaw",
        speaks: "chat + tools",
        tested: "OpenClaw 2026.10.4",
        built_in: false,
    },
    Harness {
        id: "deepseek-harness",
        title: "DeepSeek Harness",
        speaks: "the Strata app",
        tested: "DSH 0.2.1-alpha.3",
        built_in: true,
    },
];

fn status(harness: &Harness) -> String {
    if harness.built_in {
        "built into the Strata app (tested)".to_string()
    } else if harness.tested.is_empty() {
        "not tested yet".to_string()
    } else {
        format!("tested ({})", harness.tested)
    }
}

pub fn run(args: &[OsString]) -> Option<ExitCode> {
    let words: Vec<&str> = args
        .iter()
        .map(|arg| arg.to_str())
        .collect::<Option<Vec<_>>>()?;
    let mut output = "human";
    let mut i = 0;
    while i < words.len() {
        match words[i] {
            "--output" => {
                output = words.get(i + 1)?;
                i += 2;
            }
            "-h" | "--help" => return None,
            _ => return None,
        }
    }
    if !matches!(output, "human" | "json") {
        return None;
    }
    if output == "json" {
        let rows: Vec<Value> = HARNESSES
            .iter()
            .map(|harness| {
                json!({
                    "id": harness.id,
                    "title": harness.title,
                    "speaks": harness.speaks,
                    "status": status(harness),
                    "vendor_tested": if harness.tested.is_empty() { Value::Null } else { Value::String(harness.tested.to_string()) },
                })
            })
            .collect();
        println!(
            "{}",
            json!({"schema_version": 1, "ok": true, "harnesses": rows})
        );
        return Some(ExitCode::SUCCESS);
    }
    println!("{:<20}{:<22}{}", "App", "Works with", "Vendor tested");
    for harness in HARNESSES {
        println!(
            "{:<20}{:<22}{}",
            harness.id,
            harness.speaks,
            status(harness)
        );
    }
    println!();
    println!("Vendor tested is the app version its maker tested the setup with, not a check of your server.");
    println!("Check your server: strata connect opencode --check        Show one: strata connect opencode        Write it: strata connect opencode --write");
    Some(ExitCode::SUCCESS)
}
