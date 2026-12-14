use serde::Serialize;

#[cfg(any(target_os = "linux", test))]
mod linux;
#[cfg(any(target_os = "macos", test))]
mod macos;

/// RAM in bytes; None for a figure the system does not give.
#[derive(Debug, Default, PartialEq, Eq, Serialize)]
pub struct Memory {
    /// The RAM this process can have: inside a Linux container, its memory limit when that is below the machine's RAM.
    pub total: Option<u64>,
    /// What a new process could use now without swapping. Inside a Linux container: the limit less the group's usage, with
    /// clean file cache counted as free, as the engine's memory guard counts it.
    pub available: Option<u64>,
    /// The smallest memory limit of a Linux cgroup on this process and its ancestors.
    pub limit: Option<u64>,
}

/// This computer's RAM: /proc/meminfo and the cgroup files.
#[cfg(target_os = "linux")]
pub fn memory() -> Memory {
    use std::path::Path;
    linux::memory(
        Path::new("/proc/meminfo"),
        Path::new("/proc/self/cgroup"),
        Path::new("/sys/fs/cgroup"),
    )
}

/// This computer's RAM: `sysctl hw.memsize` and `vm_stat`.
#[cfg(target_os = "macos")]
pub fn memory() -> Memory {
    macos::memory()
}

/// This computer's RAM: GlobalMemoryStatusEx (total and available physical memory).
#[cfg(windows)]
pub fn memory() -> Memory {
    use sysinfo::{MemoryRefreshKind, RefreshKind, System};
    let system = System::new_with_specifics(
        RefreshKind::nothing().with_memory(MemoryRefreshKind::nothing().with_ram()),
    );
    let known = system.total_memory() > 0;
    Memory {
        total: known.then_some(system.total_memory()),
        available: known.then_some(system.available_memory()),
        limit: None,
    }
}

/// No figure on a system Strata does not run on.
#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
pub fn memory() -> Memory {
    Memory::default()
}
