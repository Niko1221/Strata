use serde_json::json;

const USAGE: &str = "usage: strata-machine --strata-protocol 1 memory|cpu";

fn main() {
    strata_helper::run(USAGE, |command, args| match (command, args) {
        ("memory", []) => Some(Ok(json!(strata_machine::memory()))),
        ("cpu", []) => Some(Ok(json!(strata_machine::cpu()))),
        _ => None,
    });
}
