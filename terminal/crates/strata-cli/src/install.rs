//! `strata install`: hand the setup arguments to setup.py of a full Strata folder, as the Python CLI does.
//!
//! The installer itself is Python (setup.py); this command's job is the argument grammar and the environment around it. A
//! terminal archive has no installer of its own and says so; a bundle-shaped folder (`python/` + `VERSION` beside
//! `strata.py`) keeps the Python path because the install folder resolution and the Windows file ownership work are there.

use std::env;
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::{Command, ExitCode};

use crate::app;

fn developer_wants_backtrace() -> bool {
    env::var("STRATA_BACKTRACE")
        .map(|v| {
            let v = v.trim().to_lowercase();
            !v.is_empty() && !matches!(v.as_str(), "0" | "no" | "off" | "false")
        })
        .unwrap_or(false)
}

/// The setup.py arguments of `strata install ...` (the rule of `cli._install_argv`).
fn setup_args(args: &[OsString]) -> (bool, Vec<OsString>) {
    let mut rest: Vec<OsString> = args.to_vec();
    let mut update = false;
    if let Some(position) = rest.iter().position(|a| a == "--update") {
        rest.remove(position);
        update = true;
    }
    let extra = rest.into_iter().filter(|a| a != "--").collect();
    (update, extra)
}

fn bundle(root: &std::path::Path) -> bool {
    root.join("python").is_dir() && root.join("VERSION").is_file()
}

/// `None` means the Python CLI should run this invocation (help, the bundle layout, or a platform where the Python path
/// also adopts the user's file ownership before it starts setup.py).
pub fn run(args: &[OsString]) -> Option<ExitCode> {
    if cfg!(windows) {
        return None;
    }
    if matches!(
        args.first().and_then(|a| a.to_str()),
        Some("-h") | Some("--help")
    ) {
        return None;
    }
    let root = app::app_root()?;
    if bundle(&root) {
        return None;
    }
    let installer = PathBuf::from(
        env::var_os("STRATA_INSTALL_DIR").unwrap_or_else(|| root.clone().into_os_string()),
    )
    .join("setup.py");
    if !installer.is_file() {
        eprintln!(
            "strata: this folder has no installer (setup.py). Engines, models and updates are installed from a \
             full Strata folder with START-HERE.bat / ./setup.sh (with --update to update); \
             set STRATA_INSTALL_DIR to that folder to run it from here. To update the engine and Control \
             from the signed update feed, run `strata update`"
        );
        return Some(ExitCode::from(5));
    }
    let (python, _bundled) = app::python_for(&root)?;
    let (update, extra) = setup_args(args);
    let mut command = Command::new(python);
    command
        .arg(&installer)
        .arg(if update { "--update" } else { "--setup" })
        .args(extra)
        .current_dir(installer.parent().unwrap_or(&root));
    if env::var_os("GGML_NO_BACKTRACE").is_none() && !developer_wants_backtrace() {
        command.env("GGML_NO_BACKTRACE", "1");
    }
    match command.status() {
        Ok(status) => Some(ExitCode::from(status.code().unwrap_or(5) as u8)),
        Err(error) => {
            eprintln!("strata: the installer could not be started ({error})");
            Some(ExitCode::from(5))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(words: &[&str]) -> Vec<OsString> {
        words.iter().map(OsString::from).collect()
    }

    #[test]
    fn update_is_removed_anywhere_and_double_dash_separators_go() {
        let (update, rest) = setup_args(&args(&[
            "--family", "qwen", "--update", "--", "--model", "Q2_0",
        ]));
        assert!(update);
        assert_eq!(rest, args(&["--family", "qwen", "--model", "Q2_0"]));
        let (update, rest) = setup_args(&args(&["--", "--yes"]));
        assert!(!update);
        assert_eq!(rest, args(&["--yes"]));
    }
}
