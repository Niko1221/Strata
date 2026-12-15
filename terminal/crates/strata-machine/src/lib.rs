use serde::Serialize;

pub mod amd;
mod cpu;
pub mod display;
#[cfg(any(target_os = "linux", test))]
mod linux;
#[cfg(any(target_os = "macos", test))]
mod macos;
pub mod nvidia;
mod run;
#[cfg(any(target_os = "linux", test))]
mod topology;

pub use cpu::cpu;

/// This computer's processor.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct Cpu {
    /// Its name, as the calibrations of this PC are keyed by it.
    pub name: String,
    /// Everything Strata's fast AVX-512 kernels use: F, BW, VL, VNNI and VBMI.
    pub avx512: bool,
    /// AVX2, which the ready-made engine needs.
    pub avx2: bool,
    /// AVX, the older-CPU engine's first floor.
    pub avx: bool,
    /// SSE4.2 and POPCNT, its last floor.
    pub sse42: bool,
    /// (performance cores, efficiency cores) of a hybrid CPU; None when its cores are all alike or the system does not say
    /// (Linux's sysfs, Windows' EfficiencyClass).
    pub hybrid: Option<(u32, u32)>,
    /// (sockets, physical cores per socket: the smallest one's on Linux, the average on Windows); None when the system does not
    /// say.
    pub sockets: Option<(u32, u32)>,
}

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
