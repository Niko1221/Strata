use std::env;
use std::io;
use std::path::{Path, PathBuf};

use crate::error::LaunchError;

/// The Terminal's entry point, relative to the root.
pub const ENTRY_POINT: &str = "strata.py";

/// The folder of this program. On Unix, symlinks are followed: a link on PATH points into the installation. On Windows, the
/// path is kept as is: a canonical path starts with `\\?\`.
pub fn launcher_dir() -> Result<PathBuf, LaunchError> {
    let program = env::current_exe().map_err(LaunchError::Location)?;
    #[cfg(unix)]
    let program = std::fs::canonicalize(program).map_err(LaunchError::Location)?;
    program.parent().map(Path::to_path_buf).ok_or_else(|| {
        LaunchError::Location(io::Error::new(
            io::ErrorKind::NotFound,
            "the program path has no folder",
        ))
    })
}

/// The root: the launcher's folder when strata.py is in it, else its parent when strata.py is there.
pub fn app_root(launcher_dir: &Path) -> Result<PathBuf, LaunchError> {
    [Some(launcher_dir), launcher_dir.parent()]
        .into_iter()
        .flatten()
        .find(|dir| dir.join(ENTRY_POINT).is_file())
        .map(Path::to_path_buf)
        .ok_or_else(|| LaunchError::Incomplete(launcher_dir.to_path_buf()))
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn an_installation_has_its_launcher_in_bin() {
        let root = tempfile::tempdir().unwrap();
        fs::write(root.path().join(ENTRY_POINT), "").unwrap();
        let bin = root.path().join("bin");
        fs::create_dir(&bin).unwrap();
        assert_eq!(app_root(&bin).unwrap(), root.path());
    }

    #[test]
    fn a_launcher_beside_strata_py_uses_its_own_folder() {
        let root = tempfile::tempdir().unwrap();
        fs::write(root.path().join(ENTRY_POINT), "").unwrap();
        fs::create_dir(root.path().join("bin")).unwrap();
        fs::write(root.path().join("bin").join(ENTRY_POINT), "").unwrap();
        assert_eq!(
            app_root(&root.path().join("bin")).unwrap(),
            root.path().join("bin")
        );
    }

    #[test]
    fn a_folder_named_strata_py_is_not_the_entry_point() {
        let root = tempfile::tempdir().unwrap();
        fs::create_dir(root.path().join(ENTRY_POINT)).unwrap();
        assert!(matches!(
            app_root(root.path()),
            Err(LaunchError::Incomplete(_))
        ));
    }

    #[test]
    fn without_strata_py_the_installation_is_incomplete() {
        let root = tempfile::tempdir().unwrap();
        let bin = root.path().join("bin");
        fs::create_dir(&bin).unwrap();
        match app_root(&bin) {
            Err(LaunchError::Incomplete(here)) => assert_eq!(here, bin),
            other => panic!("expected an incomplete installation, got {other:?}"),
        }
    }
}
