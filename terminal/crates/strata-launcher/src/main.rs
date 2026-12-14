mod error;
mod interpreter;
mod layout;

use std::env;
use std::process::{self, Command};

use error::LaunchError;

/// Exit code of every failure of the launcher itself.
const LAUNCHER_FAILURE: i32 = 5;

fn main() {
    let code = launch().unwrap_or_else(|err| {
        eprintln!("strata: {err}");
        LAUNCHER_FAILURE
    });
    process::exit(code);
}

fn launch() -> Result<i32, LaunchError> {
    let root = layout::app_root(&layout::launcher_dir()?)?;
    let python = interpreter::find(&root, env::var_os("STRATA_PYTHON"))?;
    let mut command = python.command();
    command
        .arg(root.join(layout::ENTRY_POINT))
        .args(env::args_os().skip(1));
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
