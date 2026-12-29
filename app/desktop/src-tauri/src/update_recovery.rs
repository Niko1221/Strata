//! A recovery package is never an update feed. Reverify retained bytes and
//! the signed version offline. No operation here opens or restores chat data.
use base64::{engine::general_purpose::STANDARD, Engine};
use minisign_verify::{PublicKey, Signature};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, Write},
    path::Path,
};

fn text(value: &str) -> Option<String> {
    String::from_utf8(STANDARD.decode(value).ok()?).ok()
}
fn authority() -> Option<PublicKey> {
    let conf: Value = serde_json::from_str(include_str!("../tauri.conf.json")).ok()?;
    PublicKey::decode(&text(conf["plugins"]["updater"]["pubkey"].as_str()?)?).ok()
}

fn verify(key: &PublicKey, bytes: &[u8], signature: &str) -> Option<Signature> {
    let signature = Signature::decode(&text(signature)?).ok()?;
    key.verify(bytes, &signature, true).ok()?;
    Some(signature)
}

// The usual latest.json notes are unsigned. The optional detached signature
// covers the exact UTF-8 payload, including the selected package signature.
pub fn summary(raw: &Value, version: &str, installer: &str) -> Result<Option<Value>, String> {
    signed_summary(
        &authority().ok_or("Missing release verification key.")?,
        raw,
        version,
        installer,
    )
}

fn signed_summary(
    key: &PublicKey,
    raw: &Value,
    version: &str,
    installer: &str,
) -> Result<Option<Value>, String> {
    let Some(review) = raw.get("strata_review") else {
        return Ok(None);
    };
    let invalid = || "The release summary signature or package identity is invalid.".to_string();
    let payload = review["payload"]
        .as_str()
        .filter(|p| p.len() <= 65536)
        .ok_or_else(invalid)?;
    verify(
        key,
        payload.as_bytes(),
        review["signature"].as_str().ok_or_else(invalid)?,
    )
    .ok_or_else(invalid)?;
    let data: Value = serde_json::from_str(payload).map_err(|_| invalid())?;
    if data["version"] != version || data["schema"] != "strata-release-v1" {
        return Err(invalid());
    }
    let package = data["packages"]
        .as_array()
        .and_then(|p| p.iter().find(|p| p["signature"] == installer))
        .ok_or_else(invalid)?;
    Ok(Some(
        json!({"changes":data["changes"],"issues":data["issues"],"notes":data["notes"],
        "requires":package["requires"],"bytes":package["bytes"], "recovery":package["recovery"]}),
    ))
}

pub fn identity(update: &tauri_plugin_updater::Update) -> String {
    let mut sha = Sha256::new();
    for field in [&update.version, &update.signature, &update.target] {
        sha.update(field.as_bytes());
        sha.update([0]);
    }
    sha.update(update.raw_json["strata_review"].to_string().as_bytes());
    format!("{:x}", sha.finalize())
}

fn write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

fn package_name(version: &str) -> String {
    format!("package-{:x}", Sha256::digest(version.as_bytes()))
}

/// Commit only complete packages. Leave the last booted pair available through
/// the next handoff, even if the new installer fails.
/// No renderer-controlled paths or filenames are used.
pub fn retain(update: &tauri_plugin_updater::Update, bytes: &[u8]) -> io::Result<()> {
    let root = crate::desktoplog::data_dir().join("app-recovery");
    fs::create_dir_all(&root)?;
    let next = package_name(&update.version);
    let current = package_name(&update.current_version);
    let temp = root.join(format!("pending-{}", crate::random_token()));
    fs::create_dir(&temp)?;
    let save = || {
        write(&temp.join("installer"), bytes)?;
        write(
            &temp.join("receipt.json"),
            json!({"version":update.version, "from":update.current_version,
            "review":update.raw_json["strata_review"], "signature":update.signature, "target":update.target, "bytes":bytes.len()})
            .to_string()
            .as_bytes(),
        )?;
        if root.join(&next).exists() {
            fs::remove_dir_all(root.join(&next))?;
        }
        fs::rename(&temp, root.join(&next))
    };
    if let Err(e) = save() {
        let _ = fs::remove_dir_all(&temp);
        return Err(e);
    }
    let previous =
        read_receipt(&root.join(&current)).and_then(|r| r["from"].as_str().map(package_name));
    prune(&root, &current, previous.as_deref(), &next)
}

fn prune(root: &Path, current: &str, previous: Option<&str>, next: &str) -> io::Result<()> {
    for entry in fs::read_dir(root)?.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name != current
            && name != next
            && Some(name.as_ref()) != previous
            && name
                .strip_prefix("package-")
                .is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            && read_receipt(&entry.path()).is_some_and(|v| {
                v["version"]
                    .as_str()
                    .is_some_and(|s| package_name(s) == name)
            })
        {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
    Ok(())
}

fn read_receipt(path: &Path) -> Option<Value> {
    let file = path.join("receipt.json");
    if fs::metadata(&file).ok()?.len() > 128 * 1024 {
        return None;
    }
    serde_json::from_slice(&fs::read(file).ok()?).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn keep_previous_through_install_handoff() {
        let dir = tempfile::tempdir().unwrap();
        let names = ["obsolete", "previous", "current", "new"].map(|v| {
            let name = package_name(v);
            let path = dir.path().join(&name);
            fs::create_dir(&path).unwrap();
            write(
                &path.join("receipt.json"),
                json!({"version":v}).to_string().as_bytes(),
            )
            .unwrap();
            name
        });
        prune(dir.path(), &names[2], Some(&names[1]), &names[3]).unwrap();
        assert!(!dir.path().join(&names[0]).exists());
        assert!(names[1..].iter().all(|n| dir.path().join(n).exists()));
    }

    #[test]
    fn rejects_unsigned_review_and_does_not_trust_plain_notes() {
        assert!(summary(&json!({"notes":"<html>"}), "1", "x")
            .unwrap()
            .is_none());
        assert!(summary(
            &json!({"strata_review":{"payload":"{}","signature":"bad"}}),
            "1",
            "x"
        )
        .is_err());
    }
    #[test]
    fn offline_pair_requires_the_signed_platform_contract_and_exact_bytes() {
        let f: Value = serde_json::from_str(include_str!("../tests/recovery.json")).unwrap();
        let key = PublicKey::decode(f["key"].as_str().unwrap()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let old = dir.path().join(package_name("1.0.0"));
        let current = dir.path().join(package_name("2.0.0"));
        fs::create_dir(&old).unwrap();
        fs::create_dir(&current).unwrap();
        let bytes = f["previous"].as_str().unwrap().as_bytes();
        let installer = format!(
            "{}{}-{}",
            f["installer"].as_str().unwrap(),
            std::env::consts::OS,
            std::env::consts::ARCH
        );
        write(&old.join("installer"), bytes).unwrap();
        write(
            &old.join("receipt.json"),
            json!({"version":"1.0.0","bytes":bytes.len(),"signature":f["signature"]})
                .to_string()
                .as_bytes(),
        )
        .unwrap();
        write(
            &current.join("receipt.json"),
            json!({"version":"2.0.0","from":"1.0.0","review":f["review"],"signature":installer})
                .to_string()
                .as_bytes(),
        )
        .unwrap();
        let (version, checked, mut policy) = certified_pair(&key, dir.path(), "2.0.0").unwrap();
        assert_eq!(version, "1.0.0");
        assert_eq!(checked, bytes);
        assert!(
            candidate(dir.path(), "2.0.0").is_none(),
            "test key is never a release authority"
        );
        assert!(!eligible(&policy, "0.9.9", &version, bytes));
        policy["chatSchema"] = json!(2);
        assert!(!eligible(&policy, "2.0.0", &version, bytes));
        fs::write(old.join("installer"), vec![0; bytes.len()]).unwrap();
        assert!(certified_pair(&key, dir.path(), "2.0.0").is_none());
    }
    #[test]
    fn corrupt_installer_never_enables_recovery() {
        let root = std::env::temp_dir().join(crate::random_token());
        for v in ["1", "2"] {
            let p = root.join(package_name(v));
            fs::create_dir_all(&p).unwrap();
            write(
                &p.join("receipt.json"),
                json!({"from":"1","version":v,"bytes":3,"signature":"bad"})
                    .to_string()
                    .as_bytes(),
            )
            .unwrap();
            write(&p.join("installer"), b"bad").unwrap();
        }
        let state = report(&root, "2");
        assert_eq!(state["previous"], "1");
        assert_eq!(state["verified"], false);
        assert_eq!(state["canRestore"], false);
        fs::remove_dir_all(root).unwrap();
    }
}

/// Verification must cover both the installer and the version that goes with
/// it. A legacy signature without a version isn't sufficient for a downgrade.
fn verified_package(key: &PublicKey, path: &Path, version: &str) -> Option<Vec<u8>> {
    let r = read_receipt(path)?;
    if r["version"] != version {
        return None;
    }
    let file = path.join("installer");
    let meta = file.symlink_metadata().ok()?;
    if !meta.is_file() || meta.len() > 1024 * 1024 * 1024 || r["bytes"] != meta.len() {
        return None;
    }
    let bytes = fs::read(file).ok()?;
    let sig = verify(key, &bytes, r["signature"].as_str()?)?;
    let signed = sig
        .trusted_comment()
        .split('\t')
        .find_map(|s| s.strip_prefix("version:"))?;
    if signed.trim_start_matches('v') != version {
        return None;
    }
    Some(bytes)
}

fn eligible(contract: &Value, current: &str, previous: &str, bytes: &[u8]) -> bool {
    let (Ok(from), Ok(to)) = (
        semver::Version::parse(current),
        semver::Version::parse(previous),
    ) else {
        return false;
    };
    let platform = format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH);
    from > to
        && to.pre.is_empty()
        && contract["previous"] == previous
        && contract["scope"] == "app-only"
        && contract["platform"] == platform
        && contract["chatSchema"] == 1
        && contract["preservesNewChats"] == true
        && contract["platformTested"] == true
        && contract["previousSha256"] == format!("{:x}", Sha256::digest(bytes))
        && contract["evidenceSha256"]
            .as_str()
            .is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// No network, feed override, renderer-supplied key or downgrade comparator.
/// A signed release must explicitly certify this exact rollback pair.
fn candidate(root: &Path, current: &str) -> Option<(String, Vec<u8>, Value)> {
    certified_pair(&authority()?, root, current)
}
fn certified_pair(key: &PublicKey, root: &Path, current: &str) -> Option<(String, Vec<u8>, Value)> {
    let r = read_receipt(&root.join(package_name(current)))?;
    let previous = r["from"].as_str()?;
    let review = signed_summary(
        key,
        &json!({"strata_review":r["review"]}),
        current,
        r["signature"].as_str()?,
    )
    .ok()??;
    let bytes = verified_package(key, &root.join(package_name(previous)), previous)?;
    let policy = &review["recovery"];
    if !eligible(policy, current, previous, &bytes) {
        return None;
    }
    Some((previous.to_string(), bytes, policy.clone()))
}

pub fn report(root: &Path, current: &str) -> Value {
    let r = read_receipt(&root.join(package_name(current))).unwrap_or(Value::Null);
    let previous = r["from"].as_str();
    let verified = previous.is_some_and(|v| {
        authority()
            .and_then(|key| verified_package(&key, &root.join(package_name(v)), v))
            .is_some()
    });
    let can = candidate(root, current).is_some_and(|(version, bytes, policy)| {
        let Ok(mut owner) = guard(current, &version) else {
            return false;
        };
        let ok = restore(&version, &bytes, &policy, false).is_ok();
        drop(owner.stdin.take());
        let _ = owner.wait();
        ok
    });
    let message = if can {
        format!("Quit Strata, then run --restore-previous={} to restore only the app. Existing chats and engine pins stay in place.",previous.unwrap_or_default())
    } else {
        "Restore is unavailable. Quit Strata and check again. Keep the current chat library. Reinstall the same signed release to repair the app.".into()
    };
    json!({"running":current,"previous":previous,"verified":verified,"canRestore":can,"message":message})
}

/// Hold the same profile lock as the host from inspection through commit.
fn guard(current: &str, previous: &str) -> Result<std::process::Child, String> {
    use std::{
        io::{BufRead, BufReader},
        process::{Command, Stdio},
    };
    let resources = std::env::current_exe()
        .ok()
        .and_then(|exe| crate::packaged_resource_dir(&exe))
        .ok_or("Recovery requires the installed app.")?;
    let mut command = Command::new(resources.join("node").join(crate::NODE_EXE));
    crate::apply_runtime_policy(&mut command, &resources);
    let mut child = command
        .arg(resources.join("host/server/recovery-check.mjs"))
        .arg(current)
        .arg(previous)
        .env_remove("NODE_OPTIONS")
        .env_remove("NODE_PATH")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    let mut reply = String::new();
    if let Some(out) = child.stdout.take() {
        let _ = BufReader::new(out).read_line(&mut reply);
    }
    if reply.trim() != "ready" {
        let _ = child.kill();
        let _ = child.wait();
        return Err("Quit Strata. The current chat schema, engine pins or Control version could not be confirmed.".into());
    }
    Ok(child)
}

pub fn run(root: &Path, current: &str, wanted: &str) -> Result<(), String> {
    let (version, bytes, policy) = candidate(root, current)
        .ok_or("The previous package or tested recovery contract is missing or invalid.")?;
    if wanted != version {
        return Err("The previous version changed. Check recovery status again.".into());
    }
    let mut owner = guard(current, &version)?;
    let result = restore(&version, &bytes, &policy, true);
    drop(owner.stdin.take());
    let _ = owner.wait();
    result
}

#[cfg(windows)]
fn restore(version: &str, bytes: &[u8], policy: &Value, commit: bool) -> Result<(), String> {
    if !bytes.starts_with(b"MZ") || policy["installer"] != "nsis" {
        return Err("Expected a tested Windows installer.".into());
    }
    if commit {
        crate::updater::launch_installer(version, bytes)?;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn restore(_: &str, bytes: &[u8], policy: &Value, commit: bool) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let path = std::env::var_os("APPIMAGE")
        .map(std::path::PathBuf::from)
        .ok_or("Only an installed AppImage supports recovery.")?;
    if !path.is_absolute()
        || !path.symlink_metadata().is_ok_and(|m| m.is_file())
        || policy["installer"] != "appimage"
        || !bytes.starts_with(b"\x7fELF")
        || bytes.get(8..11) != Some(&b"AI\x02"[..])
    {
        return Err("Expected a tested AppImage.".into());
    }
    let running = fs::read(&path).map_err(|e| e.to_string())?;
    if !running.starts_with(b"\x7fELF") || running.get(8..11) != Some(&b"AI\x02"[..]) {
        return Err("Invalid AppImage destination.".into());
    }
    if !commit {
        return Ok(());
    }
    let mut file = tempfile::NamedTempFile::new_in(path.parent().ok_or("Invalid location.")?)
        .map_err(|e| e.to_string())?;
    file.write_all(bytes)
        .and_then(|_| {
            file.as_file()
                .set_permissions(fs::Permissions::from_mode(0o755))
        })
        .and_then(|_| file.as_file().sync_all())
        .map_err(|e| e.to_string())?;
    file.persist(path).map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(target_os = "macos")]
fn restore(_: &str, bytes: &[u8], policy: &Value, commit: bool) -> Result<(), String> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt, process::Command};
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let bundle = exe
        .ancestors()
        .nth(3)
        .filter(|p| p.extension().is_some_and(|ext| ext == "app"))
        .ok_or("Run recovery from Strata.app.")?;
    let team = policy["teamId"]
        .as_str()
        .filter(|s| s.len() == 10 && s.bytes().all(|b| b.is_ascii_alphanumeric()))
        .ok_or("Missing macOS team identity.")?;
    if policy["installer"] != "app.tar.gz" || !bytes.starts_with(&[31, 139]) {
        return Err("Expected a signed macOS application archive.".into());
    }
    let dir = tempfile::tempdir_in(bundle.parent().ok_or("Missing application folder.")?)
        .map_err(|e| e.to_string())?;
    tar::Archive::new(flate2::read::GzDecoder::new(bytes))
        .unpack(dir.path())
        .map_err(|e| e.to_string())?;
    let staged = dir.path().join("Strata.app");
    let requirement=format!("=anchor apple generic and identifier \"ai.strata.desktop\" and certificate leaf[subject.OU] = \"{team}\"");
    for app in [bundle, staged.as_path()] {
        if !app.symlink_metadata().is_ok_and(|m| m.is_dir())
            || !Command::new("/usr/bin/codesign")
                .args(["--verify", "--strict", "--deep", "-R", &requirement])
                .arg(app)
                .status()
                .is_ok_and(|s| s.success())
        {
            return Err("The Strata application signature did not match.".into());
        }
    }
    if commit {
        let path = |p: &Path| CString::new(p.as_os_str().as_bytes()).map_err(|e| e.to_string());
        let a = path(bundle)?;
        let b = path(&staged)?;
        extern "C" {
            fn renamex_np(
                from: *const std::ffi::c_char,
                to: *const std::ffi::c_char,
                flags: u32,
            ) -> i32;
        }
        // RENAME_SWAP is atomic on the same volume. A failure leaves the
        // installed .app untouched. The old bundle moves into the tempdir.
        if unsafe { renamex_np(a.as_ptr(), b.as_ptr(), 2) } != 0 {
            return Err(io::Error::last_os_error().to_string());
        }
    }
    Ok(())
}
