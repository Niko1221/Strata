#![cfg(unix)]

use std::fs;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tempfile::TempDir;

/// Exit status of a fake interpreter that ran the script.
const SCRIPT_EXIT: i32 = 7;

/// An installation in Cargo's scratch folder: `<root>/bin/strata`, a hard link to the built program, and `<root>/strata.py`.
struct Installation {
    folder: TempDir,
}

impl Installation {
    fn new() -> Self {
        let folder = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
        let installation = Self { folder };
        fs::create_dir(installation.root().join("bin")).unwrap();
        fs::hard_link(env!("CARGO_BIN_EXE_strata"), installation.launcher()).unwrap();
        fs::write(installation.entry_point(), "").unwrap();
        installation
    }

    fn root(&self) -> PathBuf {
        fs::canonicalize(self.folder.path()).unwrap()
    }

    fn launcher(&self) -> PathBuf {
        self.root().join("bin").join("strata")
    }

    fn entry_point(&self) -> PathBuf {
        self.root().join("strata.py")
    }

    /// A fake interpreter at `relative`: the version check exits `version_check_exit`; a script run prints what it was given
    /// and exits `SCRIPT_EXIT`.
    fn interpreter(&self, relative: &str, version_check_exit: i32) -> PathBuf {
        let path = self.root().join(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(
            &path,
            format!(
                "#!/bin/sh\n\
                 [ \"$1\" = -c ] && exit {version_check_exit}\n\
                 printf '%s\\n' \"interpreter=$0\" \"nousersite=${{PYTHONNOUSERSITE-unset}}\" \
                 \"home=${{PYTHONHOME-unset}}\" \"path=${{PYTHONPATH-unset}}\"\n\
                 for a in \"$@\"; do printf 'arg=%s\\n' \"$a\"; done\n\
                 exit {SCRIPT_EXIT}\n"
            ),
        )
        .unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    /// Runs `program` with only the given environment.
    fn run(&self, program: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
        Command::new(program)
            .args(args)
            .env_clear()
            .envs(env.iter().copied())
            .output()
            .unwrap()
    }
}

/// The lines a fake interpreter printed.
fn report(output: &Output) -> Vec<String> {
    String::from_utf8(output.stdout.clone())
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect()
}

fn line(key: &str, value: impl AsRef<Path>) -> String {
    format!("{key}={}", value.as_ref().display())
}

#[test]
fn the_private_runtime_gets_the_command_line_unchanged_and_a_clean_environment() {
    let install = Installation::new();
    let python = install.interpreter("python/bin/python3", 0);
    let args = ["serve", "--name", "two words", "é & | < > ^ $HOME *", ""];
    let output = install.run(
        &install.launcher(),
        &args,
        &[
            ("PATH", "/nowhere"),
            ("PYTHONHOME", "/x"),
            ("PYTHONPATH", "/y"),
        ],
    );
    assert_eq!(output.status.code(), Some(SCRIPT_EXIT));
    let mut expected = vec![
        line("interpreter", &python),
        line("nousersite", "1"),
        line("home", "unset"),
        line("path", "unset"),
        line("arg", install.entry_point()),
    ];
    expected.extend(args.iter().map(|arg| line("arg", arg)));
    assert_eq!(report(&output), expected);
}

#[test]
fn a_link_on_path_finds_its_installation() {
    let install = Installation::new();
    let python = install.interpreter("python/bin/python3", 0);
    let elsewhere = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let link = elsewhere.path().join("strata");
    symlink(install.launcher(), &link).unwrap();
    let output = install.run(&link, &["doctor"], &[("PATH", "/nowhere")]);
    let lines = report(&output);
    assert_eq!(lines[0], line("interpreter", &python));
    assert_eq!(
        lines[4..],
        [line("arg", install.entry_point()), line("arg", "doctor")]
    );
}

#[test]
fn strata_python_wins_and_keeps_the_environment() {
    let install = Installation::new();
    install.interpreter("python/bin/python3", 0);
    let chosen = install.interpreter("other/python", 0);
    let output = install.run(
        &install.launcher(),
        &[],
        &[
            ("STRATA_PYTHON", chosen.to_str().unwrap()),
            ("PYTHONHOME", "/x"),
            ("PATH", "/nowhere"),
        ],
    );
    assert_eq!(
        report(&output)[..4],
        [
            line("interpreter", &chosen),
            line("nousersite", "unset"),
            line("home", "/x"),
            line("path", "unset")
        ]
    );
}

#[test]
fn a_strata_python_that_cannot_run_is_refused() {
    let install = Installation::new();
    install.interpreter("python/bin/python3", 0);
    let missing = install.root().join("missing");
    let output = install.run(
        &install.launcher(),
        &[],
        &[("STRATA_PYTHON", missing.to_str().unwrap())],
    );
    assert_eq!(output.status.code(), Some(5));
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.starts_with(&format!("strata: STRATA_PYTHON={} ", missing.display())),
        "{stderr}"
    );
}

#[test]
fn a_checkout_uses_its_venv() {
    let install = Installation::new();
    let venv = install.interpreter(".venv/bin/python3", 0);
    let output = install.run(
        &install.launcher(),
        &[],
        &[("PATH", "/nowhere"), ("PYTHONHOME", "/x")],
    );
    assert_eq!(
        report(&output)[..3],
        [
            line("interpreter", &venv),
            line("nousersite", "unset"),
            line("home", "/x")
        ]
    );
}

#[test]
fn a_python_on_path_must_be_3_10_or_newer() {
    let install = Installation::new();
    install.interpreter("path/python3", 1);
    let recent = install.interpreter("path/python", 0);
    let path = install.root().join("path");
    let output = install.run(
        &install.launcher(),
        &["--help"],
        &[("PATH", path.to_str().unwrap())],
    );
    assert_eq!(output.status.code(), Some(SCRIPT_EXIT));
    assert_eq!(report(&output)[0], line("interpreter", &recent));
}

#[test]
fn without_strata_py_the_installation_is_incomplete() {
    let install = Installation::new();
    install.interpreter("python/bin/python3", 0);
    fs::remove_file(install.entry_point()).unwrap();
    let output = install.run(&install.launcher(), &[], &[]);
    assert_eq!(output.status.code(), Some(5));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("the installation looks incomplete"),
        "{stderr}"
    );
}
