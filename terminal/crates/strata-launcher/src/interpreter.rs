use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::error::LaunchError;

/// Path components, joined with the system's separator, or a command and its arguments.
type Words = &'static [&'static str];

/// The private runtime of an installation.
#[cfg(unix)]
const PRIVATE_RUNTIME: &[Words] = &[&["python", "bin", "python3"], &["python", "bin", "python"]];
#[cfg(windows)]
const PRIVATE_RUNTIME: &[Words] = &[&["python", "python.exe"]];

/// The virtual environment of a source checkout.
#[cfg(unix)]
const CHECKOUT_VENV: &[Words] = &[&[".venv", "bin", "python3"], &[".venv", "bin", "python"]];
#[cfg(windows)]
const CHECKOUT_VENV: &[Words] = &[&[".venv", "Scripts", "python.exe"]];

/// Interpreters outside the installation, as commands: a bare name is looked up on PATH. The macOS paths are outside a
/// non-interactive PATH.
#[cfg(unix)]
const SYSTEM: &[Words] = &[
    &["python3"],
    &["python"],
    &["/opt/homebrew/bin/python3"],
    &["/usr/local/bin/python3"],
    &["/Library/Frameworks/Python.framework/Versions/3.13/bin/python3"],
    &["/Library/Frameworks/Python.framework/Versions/3.12/bin/python3"],
    &["/Library/Frameworks/Python.framework/Versions/3.11/bin/python3"],
    &[
        "/Applications/DeepSeek Harness.app/Contents/Resources/runtime/primary-runtime/dependencies/python/bin/python3",
    ],
    &["/usr/bin/python3"],
];
#[cfg(windows)]
const SYSTEM: &[Words] = &[&["py", "-3"], &["python"]];

/// Exits 0 on Python 3.10 or newer.
const VERSION_CHECK: &str = "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)";

#[derive(Debug)]
pub struct Interpreter {
    program: OsString,
    /// Arguments before the script (`py -3` on Windows).
    args: &'static [&'static str],
    /// The private runtime: nothing from the user's site-packages, `PYTHONHOME` or `PYTHONPATH` may reach it.
    private: bool,
}

impl Interpreter {
    fn at(path: PathBuf, private: bool) -> Self {
        Self {
            program: path.into_os_string(),
            args: &[],
            private,
        }
    }

    /// The command that runs this interpreter; the caller adds the script and its arguments. On Windows, Python runs in UTF-8 mode.
    pub fn command(&self) -> Command {
        let mut command = Command::new(&self.program);
        command.args(self.args);
        if self.private {
            command
                .env("PYTHONNOUSERSITE", "1")
                .env_remove("PYTHONHOME")
                .env_remove("PYTHONPATH");
        }
        #[cfg(windows)]
        command.env("PYTHONUTF8", "1");
        command
    }

    /// Whether it starts and is Python 3.10 or newer.
    fn is_recent(&self) -> bool {
        self.command()
            .args(["-c", VERSION_CHECK])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    }
}

/// The interpreter for the installation at `root`, the first usable one of:
/// 1. `override_path`, the value of `STRATA_PYTHON` (empty means unset), which must be able to run;
/// 2. the private runtime of the installation;
/// 3. the virtual environment of a source checkout;
/// 4. a Python 3.10 or newer from `SYSTEM`.
pub fn find(root: &Path, override_path: Option<OsString>) -> Result<Interpreter, LaunchError> {
    if let Some(path) = override_path
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
    {
        return if is_runnable(&path) {
            Ok(Interpreter::at(path, false))
        } else {
            Err(LaunchError::Override(path))
        };
    }
    let first_runnable = |layouts: &[Words]| {
        layouts
            .iter()
            .map(|layout| under(root, layout))
            .find(|path| is_runnable(path))
    };
    if let Some(path) = first_runnable(PRIVATE_RUNTIME) {
        return Ok(Interpreter::at(path, true));
    }
    if let Some(path) = first_runnable(CHECKOUT_VENV) {
        return Ok(Interpreter::at(path, false));
    }
    SYSTEM
        .iter()
        .filter_map(|command| command.split_first())
        .map(|(program, args)| Interpreter {
            program: program.into(),
            args,
            private: false,
        })
        .find(Interpreter::is_recent)
        .ok_or(LaunchError::NoPython)
}

fn under(root: &Path, layout: Words) -> PathBuf {
    layout
        .iter()
        .fold(root.to_path_buf(), |path, part| path.join(part))
}

/// A regular file with an execute permission, read with stat: some container seccomp profiles refuse access(X_OK).
#[cfg(unix)]
fn is_runnable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(path)
        .is_ok_and(|details| details.is_file() && details.permissions().mode() & 0o111 != 0)
}

/// A regular file.
#[cfg(windows)]
fn is_runnable(path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|details| details.is_file())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::ffi::OsStr;

    use super::*;

    /// An empty file that `is_runnable` accepts; nothing here starts it.
    fn place(root: &Path, layout: Words) -> PathBuf {
        let path = under(root, layout);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, "").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        }
        path
    }

    fn environment(command: &Command) -> HashMap<&OsStr, Option<&OsStr>> {
        command.get_envs().collect()
    }

    #[test]
    fn the_override_wins_over_the_private_runtime() {
        let root = tempfile::tempdir().unwrap();
        place(root.path(), PRIVATE_RUNTIME[0]);
        let chosen = place(root.path(), &["elsewhere", "python"]);
        let found = find(root.path(), Some(chosen.clone().into_os_string())).unwrap();
        assert_eq!(found.program, chosen.into_os_string());
        assert!(!found.private);
    }

    #[test]
    fn an_override_that_is_missing_is_refused() {
        let root = tempfile::tempdir().unwrap();
        place(root.path(), PRIVATE_RUNTIME[0]);
        let missing = root.path().join("missing");
        match find(root.path(), Some(missing.clone().into_os_string())) {
            Err(LaunchError::Override(path)) => assert_eq!(path, missing),
            other => panic!("expected a refused override, got {other:?}"),
        }
    }

    #[test]
    fn an_empty_override_is_unset() {
        let root = tempfile::tempdir().unwrap();
        let runtime = place(root.path(), PRIVATE_RUNTIME[0]);
        assert_eq!(
            find(root.path(), Some(OsString::new())).unwrap().program,
            runtime.into_os_string()
        );
    }

    #[test]
    fn the_private_runtime_comes_before_the_checkout_venv() {
        let root = tempfile::tempdir().unwrap();
        place(root.path(), CHECKOUT_VENV[0]);
        let runtime = place(root.path(), PRIVATE_RUNTIME[0]);
        let found = find(root.path(), None).unwrap();
        assert_eq!(found.program, runtime.into_os_string());
        assert!(found.private);
    }

    #[test]
    fn the_checkout_venv_is_used_without_a_private_runtime() {
        let root = tempfile::tempdir().unwrap();
        let venv = place(root.path(), CHECKOUT_VENV[0]);
        let found = find(root.path(), None).unwrap();
        assert_eq!(found.program, venv.into_os_string());
        assert!(!found.private);
    }

    #[test]
    fn a_folder_is_never_an_interpreter() {
        let root = tempfile::tempdir().unwrap();
        fs::create_dir_all(under(root.path(), PRIVATE_RUNTIME[0])).unwrap();
        assert!(!is_runnable(&under(root.path(), PRIVATE_RUNTIME[0])));
    }

    #[cfg(unix)]
    #[test]
    fn a_file_without_execute_permission_cannot_run() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("python3");
        fs::write(&path, "not a program\n").unwrap();
        assert!(!is_runnable(&path));
    }

    #[test]
    fn the_private_runtime_gets_a_clean_environment() {
        let runtime = Interpreter::at(PathBuf::from("python"), true);
        let command = runtime.command();
        let env = environment(&command);
        assert_eq!(
            env.get(OsStr::new("PYTHONNOUSERSITE")),
            Some(&Some(OsStr::new("1")))
        );
        assert_eq!(env.get(OsStr::new("PYTHONHOME")), Some(&None));
        assert_eq!(env.get(OsStr::new("PYTHONPATH")), Some(&None));
    }

    #[test]
    fn another_interpreter_keeps_the_environment() {
        let command = Interpreter::at(PathBuf::from("python"), false).command();
        let env = environment(&command);
        for name in ["PYTHONNOUSERSITE", "PYTHONHOME", "PYTHONPATH"] {
            assert!(!env.contains_key(OsStr::new(name)), "{name} was changed");
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_python_reads_and_writes_utf8() {
        let command = Interpreter::at(PathBuf::from("python"), false).command();
        assert_eq!(
            environment(&command).get(OsStr::new("PYTHONUTF8")),
            Some(&Some(OsStr::new("1")))
        );
    }
}
