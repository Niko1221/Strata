use std::ffi::OsString;
use std::path::Path;

use serde_json::json;
use strata_machine::{amd, display, nvidia};

const USAGE: &str = "usage: strata-machine --strata-protocol 1 memory|cpu|nvidia|video-controllers|display-drivers\n       \
                     strata-machine --strata-protocol 1 nvidia-display|nvidia-mode|nvidia-link <index>\n       \
                     strata-machine --strata-protocol 1 amd|amd-pci <sysfs root>";

/// The card number of a command that takes one.
fn card(args: &[OsString]) -> Option<u32> {
    let [index] = args else {
        return None;
    };
    index.to_str()?.parse().ok()
}

fn main() {
    strata_helper::run(USAGE, |command, args| match (command, args) {
        ("memory", []) => Some(Ok(json!(strata_machine::memory()))),
        ("cpu", []) => Some(Ok(json!(strata_machine::cpu()))),
        ("nvidia", []) => Some(Ok(json!(nvidia::cards()))),
        ("nvidia-display", _) => card(args).map(|index| Ok(json!(nvidia::drives_display(index)))),
        ("nvidia-mode", _) => card(args).map(|index| Ok(json!(nvidia::compute_mode(index)))),
        ("nvidia-link", _) => card(args).map(|index| Ok(json!(nvidia::link(index)))),
        ("amd", [root]) => Some(Ok(json!(amd::gpus(Path::new(root))))),
        ("amd-pci", [root]) => Some(Ok(json!(amd::devices(Path::new(root))))),
        ("video-controllers", []) => Some(Ok(json!(display::controllers()))),
        ("display-drivers", []) => Some(Ok(json!(display::drivers()))),
        _ => None,
    });
}
