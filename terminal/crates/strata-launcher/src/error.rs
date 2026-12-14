use std::ffi::OsString;
use std::fmt;
use std::io;
use std::path::PathBuf;

#[derive(Debug)]
pub enum LaunchError {
    /// The launcher could not tell where its own program file is.
    Location(io::Error),
    /// Neither the launcher's folder nor its parent holds strata.py.
    Incomplete(PathBuf),
    /// `STRATA_PYTHON` names a file that is missing or cannot run.
    Override(PathBuf),
    /// No interpreter in the installation, and no Python 3.10 or newer elsewhere.
    NoPython,
    /// The interpreter was found but could not be started.
    Start {
        program: OsString,
        source: io::Error,
    },
}

impl fmt::Display for LaunchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Location(err) => write!(f, "cannot find the folder of this program: {err}"),
            Self::Incomplete(here) => write!(
                f,
                "cannot find strata.py next to {} or its parent; the installation looks incomplete",
                here.display()
            ),
            Self::Override(path) => write!(
                f,
                "STRATA_PYTHON={} is missing or is not a program that can run",
                path.display()
            ),
            Self::NoPython => write!(
                f,
                "no usable Python found.\n        \
                 The installation carries its own runtime in its python folder, and it is missing.\n        \
                 Reinstall Strata, or set STRATA_PYTHON to a Python 3.10 or newer."
            ),
            Self::Start { program, source } => {
                write!(f, "could not start {}: {source}", program.to_string_lossy())
            }
        }
    }
}
