//! Finding the Strata application folder and the interpreter the Python CLI runs on.

use std::env;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

pub fn app_root() -> Option<PathBuf> {
    if let Some(dir) = env::var_os("STRATA_APP_DIR") {
        let p = PathBuf::from(dir);
        if p.join("strata.py").is_file() {
            return Some(p);
        }
    }
    // 1. the installed layout: <root>/bin/strata beside <root>/strata.py (or the source checkout's terminal/bin/strata)
    if let Ok(exe) = env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(12) {
            if ancestor.join("strata.py").is_file() {
                return Some(ancestor.to_path_buf());
            }
        }
    }
    // 2. the build tree: the crate's own checkout (the path is only a development convenience; a distributed binary uses 1.)
    for ancestor in Path::new(env!("CARGO_MANIFEST_DIR")).ancestors() {
        if ancestor.join("strata.py").is_file() {
            return Some(ancestor.to_path_buf());
        }
    }
    None
}

fn is_runnable(p: &Path) -> bool {
    p.is_file()
}

/// (interpreter, bundled) - bundled means it is the private runtime under <root>/python and must not see site-packages.
pub fn python_for(root: &Path) -> Option<(PathBuf, bool)> {
    if let Some(p) = env::var_os("STRATA_PYTHON") {
        let p = PathBuf::from(p);
        if is_runnable(&p) {
            return Some((p, false));
        }
    }
    let bundled = [
        root.join("python").join("bin").join("python3"),
        root.join("python").join("bin").join("python"),
        root.join("python").join("python.exe"),
    ];
    for candidate in bundled {
        if is_runnable(&candidate) {
            return Some((candidate, true));
        }
    }
    // a source checkout set up by SETUP.bat/start: its own .venv (the Windows launcher's third choice)
    for candidate in [
        root.join(".venv").join("bin").join("python3"),
        root.join(".venv").join("bin").join("python"),
        root.join(".venv").join("Scripts").join("python.exe"),
    ] {
        if is_runnable(&candidate) {
            return Some((candidate, false));
        }
    }
    // A developer convenience only.
    for name in ["python3", "python", "python.exe"] {
        if let Ok(path) = which(name) {
            return Some((path, false));
        }
    }
    None
}

fn which(name: &str) -> Result<PathBuf, ()> {
    let path = env::var_os("PATH").ok_or(())?;
    for dir in env::split_paths(&path) {
        let candidate = dir.join(name);
        if is_runnable(&candidate) {
            return Ok(candidate);
        }
    }
    Err(())
}

/// Run the Python CLI (`terminal/strata.py`) with exactly these arguments. On Unix this replaces the process, so signals,
/// the terminal and the exit code are the Python CLI's own.
pub fn fallback(args: &[OsString]) -> ExitCode {
    if matches!(env::var("STRATA_CLI_PYTHON").as_deref(), Ok("off")) {
        eprintln!("strata: this command is not ported to the native front end yet and STRATA_CLI_PYTHON=off forbids the Python fallback");
        return ExitCode::from(5);
    }
    let Some(root) = app_root() else {
        eprintln!("strata: cannot find strata.py beside the executable or in its parents; set STRATA_APP_DIR to the Strata folder");
        return ExitCode::from(5);
    };
    let Some((python, bundled)) = python_for(&root) else {
        eprintln!("strata: no usable Python found; set STRATA_PYTHON or reinstall the Terminal");
        return ExitCode::from(5);
    };
    let script = root.join("strata.py");
    if matches!(env::var("STRATA_CLI_TRACE").as_deref(), Ok("1")) {
        eprintln!(
            "strata-cli: python fallback: {} {} {:?}",
            python.display(),
            script.display(),
            args
        );
    }
    let mut cmd = Command::new(python);
    cmd.arg(&script).args(args).env("STRATA_RUST_CLI", "1");
    if bundled {
        cmd.env("PYTHONNOUSERSITE", "1");
        cmd.env_remove("PYTHONHOME");
        cmd.env_remove("PYTHONPATH");
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let err = cmd.exec();
        eprintln!("strata: could not start the Python CLI ({err}); set STRATA_PYTHON or reinstall the Terminal");
        ExitCode::from(5)
    }
    #[cfg(not(unix))]
    {
        match cmd.status() {
            Ok(status) => ExitCode::from(status.code().unwrap_or(5) as u8),
            Err(err) => {
                eprintln!("strata: could not start the Python CLI ({err}); set STRATA_PYTHON or reinstall the Terminal");
                ExitCode::from(5)
            }
        }
    }
}

/// The Rust front end's native status line (commands ported, where the app and interpreter are).
pub fn native_status() -> String {
    let root = app_root();
    let python = root.as_deref().and_then(python_for);
    let root_text = root
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "not found".to_string());
    let py_text = match &python {
        Some((p, true)) => format!("{} (bundled)", p.display()),
        Some((p, false)) => p.display().to_string(),
        None => "not found".to_string(),
    };
    format!(
        "front end   rust\n\
         native      --version, --native-status, complete, install, connection list|show|create|set, config show, hub list|files|download|use, connect (list|qr), qr, estimate, --vram-mib/--vram-reserve-mib/--gpu-usage-limit, status --json (v1 telemetry), monitor --once --json, logs --json (one-shot), models list --served --json, topo (explicit --exe, $STRATA_TOPO_EXE or a source checkout), presets list|show|apply|rename|delete|undo|export\n\
         fallback    python (terminal/strata.py)\n\
         app root    {root_text}\n\
         interpreter {py_text}"
    )
}
