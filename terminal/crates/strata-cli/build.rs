use std::fs;
use std::path::{Path, PathBuf};

fn manifest_root() -> PathBuf {
    // <repo>/terminal/crates/strata-cli/Cargo.toml -> <repo>
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("the crate lives under terminal/crates/")
        .to_path_buf()
}

fn product_version(terminal: &Path) -> String {
    let init = terminal.join("strata_cli").join("__init__.py");
    let text = fs::read_to_string(&init).unwrap_or_default();
    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("PRODUCT_VERSION") {
            if let Some(start) = rest.find('"') {
                if let Some(end) = rest[start + 1..].find('"') {
                    return rest[start + 1..start + 1 + end].to_string();
                }
            }
        }
    }
    "unknown".to_string()
}

fn build_version(terminal: &Path, repo: &Path) -> String {
    if let Ok(text) = fs::read_to_string(terminal.join("VERSION")) {
        let text = text.trim();
        if !text.is_empty() {
            return text.to_string();
        }
    }
    for path in [
        terminal.join("CMakeLists.txt"),
        repo.join("engine").join("CMakeLists.txt"),
    ] {
        if let Ok(text) = fs::read_to_string(&path) {
            for line in text.lines() {
                let lower = line.to_lowercase();
                if lower.trim_start().starts_with("project(") {
                    if let Some(pos) = lower.find("version") {
                        let rest = &line[pos + 7..];
                        let digits: String = rest
                            .chars()
                            .skip_while(|c| !c.is_ascii_digit())
                            .take_while(|c| c.is_ascii_digit() || *c == '.')
                            .collect();
                        if !digits.is_empty() {
                            return digits;
                        }
                    }
                }
            }
        }
    }
    "unknown".to_string()
}

fn main() {
    let repo = manifest_root();
    let terminal = repo.join("terminal");
    let product = product_version(&terminal);
    let build = build_version(&terminal, &repo);
    println!("cargo:rustc-env=STRATA_PRODUCT_VERSION={product}");
    println!("cargo:rustc-env=STRATA_BUILD_VERSION={build}");
    for path in [
        terminal.join("strata_cli").join("__init__.py"),
        terminal.join("VERSION"),
        terminal.join("CMakeLists.txt"),
        repo.join("engine").join("CMakeLists.txt"),
    ] {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    println!("cargo:rerun-if-changed=build.rs");
}
