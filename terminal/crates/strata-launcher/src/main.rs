mod connect;
mod error;
mod interpreter;
mod layout;
mod native;

use std::env;
use std::ffi::OsString;
use std::process::{self, Command, Stdio};

use error::LaunchError;
use serde_json::Value;

/// Exit code of every failure of the launcher itself.
const LAUNCHER_FAILURE: i32 = 5;

fn main() {
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    if native::wants(&args) {
        process::exit(native::run(&args, running_launch));
    }
    let code = launch(args).unwrap_or_else(|err| {
        eprintln!("strata: {err}");
        LAUNCHER_FAILURE
    });
    process::exit(code);
}

/// The running `strata launch`, or the named preset, as the Python Terminal knows it (address, key, model, context, whether it
/// runs); None without a Terminal or a launch.
fn running_launch(preset: Option<&str>) -> Option<Value> {
    let root = layout::app_root(&layout::launcher_dir().ok()?).ok()?;
    let python = interpreter::find(&root, env::var_os("STRATA_PYTHON")).ok()?;
    let output = python
        .command()
        .args(["-m", "strata_cli.launch.running"])
        .args(preset.map(|name| ["--preset", name]).into_iter().flatten())
        .current_dir(&root)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    let found: Value = serde_json::from_slice(&output.stdout).ok()?;
    found.is_object().then_some(found)
}

fn launch(args: Vec<OsString>) -> Result<i32, LaunchError> {
    let root = layout::app_root(&layout::launcher_dir()?)?;
    let python = interpreter::find(&root, env::var_os("STRATA_PYTHON"))?;
    let mut command = python.command();
    command.arg(root.join(layout::ENTRY_POINT)).args(args);
    hand_over(command)
}

/// Replaces this process with Python, which then owns the terminal, the signals and the exit status.
#[cfg(unix)]
fn hand_over(mut command: Command) -> Result<i32, LaunchError> {
    use std::os::unix::process::CommandExt;
    let source = command.exec();
    Err(LaunchError::Start {
        program: command.get_program().to_owned(),
        source,
    })
}

/// Waits for Python and returns its exit code. Ctrl+C is ignored here: Python, in the same console, handles it.
#[cfg(windows)]
fn hand_over(mut command: Command) -> Result<i32, LaunchError> {
    let _ = ctrlc::set_handler(|| {});
    let status = command.status().map_err(|source| LaunchError::Start {
        program: command.get_program().to_owned(),
        source,
    })?;
    Ok(status.code().unwrap_or(LAUNCHER_FAILURE))
}
