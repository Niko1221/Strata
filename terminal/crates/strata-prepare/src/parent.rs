use std::env;
use std::io::{self, Write};
use std::process;
use std::thread;
use std::time::Duration;

const POLL: Duration = Duration::from_millis(1500);

/// Ends this program when the process that started it ends, as `STRATA_EXIT_WITH_PARENT` asks: `1` for the parent, or a process id
/// (setup names its own: on Windows a virtual environment's python.exe is a launcher whose child runs setup). A stopped write leaves
/// only the resumable temporary files.
pub fn exit_with_parent() {
    let raw = env::var("STRATA_EXIT_WITH_PARENT").unwrap_or_default();
    let raw = raw.trim();
    let parent = if raw == "1" {
        parent_of_this()
    } else if !raw.is_empty() && raw.bytes().all(|byte| byte.is_ascii_digit()) {
        raw.parse().ok()
    } else {
        None
    };
    let Some(parent) = parent.filter(|id| *id > 1 && *id != process::id()) else {
        return;
    };
    let Some(mut alive) = watcher(parent) else {
        return;
    };
    thread::spawn(move || {
        while alive() {
            thread::sleep(POLL);
        }
        let _ = io::stderr().write_all(b"the process that started this step has ended: stopping\n");
        process::exit(1);
    });
}

#[cfg(unix)]
fn parent_of_this() -> Option<u32> {
    Some(std::os::unix::process::parent_id())
}

#[cfg(unix)]
fn watcher(parent: u32) -> Option<impl FnMut() -> bool + Send + 'static> {
    use nix::errno::Errno;
    use nix::sys::signal::kill;
    use nix::unistd::Pid;

    let direct = std::os::unix::process::parent_id();
    let pid = Pid::from_raw(i32::try_from(parent).ok()?);
    Some(move || {
        std::os::unix::process::parent_id() == direct && kill(pid, None) != Err(Errno::ESRCH)
    })
}

#[cfg(windows)]
fn started(system: &mut sysinfo::System, pid: sysinfo::Pid) -> Option<(u64, Option<sysinfo::Pid>)> {
    use sysinfo::{ProcessRefreshKind, ProcessesToUpdate};

    system.refresh_processes_specifics(
        ProcessesToUpdate::Some(&[pid]),
        true,
        ProcessRefreshKind::nothing(),
    );
    system
        .process(pid)
        .map(|found| (found.start_time(), found.parent()))
}

#[cfg(windows)]
fn parent_of_this() -> Option<u32> {
    let mut system = sysinfo::System::new();
    started(&mut system, sysinfo::Pid::from_u32(process::id()))
        .and_then(|(_, parent)| parent)
        .map(sysinfo::Pid::as_u32)
}

#[cfg(windows)]
fn watcher(parent: u32) -> Option<impl FnMut() -> bool + Send + 'static> {
    let pid = sysinfo::Pid::from_u32(parent);
    let mut system = sysinfo::System::new();
    let (since, _) = started(&mut system, pid)?;
    Some(move || started(&mut system, pid).is_some_and(|(start, _)| start == since))
}
