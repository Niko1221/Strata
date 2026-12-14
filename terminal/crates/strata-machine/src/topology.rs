use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// The CPU directories under `sys` (devices/system/cpu/cpuN), by number.
fn cpus(sys: &Path) -> Vec<(u32, PathBuf)> {
    let mut found: Vec<(u32, PathBuf)> = fs::read_dir(sys.join("devices/system/cpu"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name();
            let number = name.to_str()?.strip_prefix("cpu")?;
            if number.is_empty() || !number.bytes().all(|byte| byte.is_ascii_digit()) {
                return None;
            }
            Some((number.parse().ok()?, entry.path()))
        })
        .collect();
    found.sort();
    found
}

fn read(path: &Path) -> Option<String> {
    Some(fs::read_to_string(path).ok()?.trim().to_owned())
}

/// A kernel cpulist ("0-7,16") as a set of CPU numbers.
fn cpulist(text: &str) -> BTreeSet<u32> {
    let mut found = BTreeSet::new();
    for part in text.trim().split(',') {
        let (low, high) = part.trim().split_once('-').unwrap_or((part.trim(), ""));
        let Ok(low) = low.parse::<u32>() else {
            continue;
        };
        let high = if high.is_empty() {
            Ok(low)
        } else {
            high.trim().parse()
        };
        if let Ok(high) = high {
            found.extend(low..=high);
        }
    }
    found
}

/// The P-core and E-core CPUs of Intel's hybrid PMU lists (cpu_core, cpu_atom and, on Meteor Lake and Arrow Lake-H, the LP-E
/// cores of cpu_lowpower) under `devices`; None on a CPU that has no such lists.
fn hybrid_lists(devices: &Path) -> Option<(BTreeSet<u32>, BTreeSet<u32>)> {
    let performance = cpulist(&fs::read_to_string(devices.join("cpu_core/cpus")).ok()?);
    let mut efficiency = cpulist(&fs::read_to_string(devices.join("cpu_atom/cpus")).ok()?);
    if let Ok(text) = fs::read_to_string(devices.join("cpu_lowpower/cpus")) {
        efficiency.extend(cpulist(&text));
    }
    (!performance.is_empty() && !efficiency.is_empty()).then_some((performance, efficiency))
}

/// Where a physical core's kind comes from: a PMU list, else its cpu_capacity.
enum Kind {
    Performance,
    Efficiency,
    Capacity(u64),
}

/// A physical core: its package and core numbers, or the CPU's own name when the kernel does not give them.
#[derive(PartialEq, Eq)]
enum Core {
    Numbered(String, String),
    Alone(String),
}

/// One flag per physical core, true for a P-core; None when the kernel does not say. The PMU lists decide where they say;
/// elsewhere an E-core is one under 90% of the largest cpu_capacity (Turbo Boost Max 3.0 gives the favored P-cores a
/// slightly higher capacity than the others).
fn core_classes(sys: &Path) -> Option<Vec<bool>> {
    let lists = hybrid_lists(&sys.join("devices"));
    let mut cores: Vec<(Core, Kind)> = Vec::new();
    let mut top = 0;
    for (number, dir) in cpus(sys) {
        let capacity_file = dir.join("cpu_capacity");
        if !capacity_file.exists() && lists.is_none() {
            return None;
        }
        let package = dir.join("topology/physical_package_id");
        let core_id = dir.join("topology/core_id");
        let core = if package.exists() && core_id.exists() {
            Core::Numbered(read(&package)?, read(&core_id)?)
        } else {
            Core::Alone(dir.file_name()?.to_str()?.to_owned())
        };
        let capacity = if capacity_file.exists() {
            read(&capacity_file)?.parse().ok()?
        } else {
            0
        };
        top = top.max(capacity);
        let kind = match &lists {
            Some((_, efficiency)) if efficiency.contains(&number) => Kind::Efficiency,
            Some((performance, _)) if performance.contains(&number) => Kind::Performance,
            _ => Kind::Capacity(capacity),
        };
        if !cores.iter().any(|(seen, _)| *seen == core) {
            cores.push((core, kind));
        }
    }
    Some(
        cores
            .into_iter()
            .map(|(_, kind)| match kind {
                Kind::Performance => true,
                Kind::Efficiency => false,
                Kind::Capacity(capacity) => capacity * 10 >= top * 9,
            })
            .collect(),
    )
}

/// (performance cores, efficiency cores) of a hybrid CPU under the sysfs root `sys`, counted as the engine's pool counts them;
/// None on a CPU whose cores are all alike, or when the kernel does not say.
pub fn hybrid(sys: &Path) -> Option<(u32, u32)> {
    let classes = core_classes(sys)?;
    let performance = classes.iter().filter(|&&fast| fast).count();
    let efficiency = classes.len() - performance;
    if performance == 0 || efficiency == 0 {
        return None;
    }
    Some((
        u32::try_from(performance).ok()?,
        u32::try_from(efficiency).ok()?,
    ))
}

/// (sockets, physical cores of the smallest socket) under the sysfs root `sys`; None when the kernel does not say.
pub fn sockets(sys: &Path) -> Option<(u32, u32)> {
    let mut packages: Vec<(String, BTreeSet<String>)> = Vec::new();
    for (_, dir) in cpus(sys) {
        let package = read(&dir.join("topology/physical_package_id"))?;
        let core = read(&dir.join("topology/core_id"))?;
        match packages.iter_mut().find(|(seen, _)| *seen == package) {
            Some((_, cores)) => {
                cores.insert(core);
            }
            None => packages.push((package, BTreeSet::from([core]))),
        }
    }
    let smallest = packages.iter().map(|(_, cores)| cores.len()).min()?;
    Some((
        u32::try_from(packages.len()).ok()?,
        u32::try_from(smallest).ok()?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sysfs tree: one CPU per capacity (two with `smt` for a capacity of 1000 or more), and the PMU lists when given.
    fn fake(root: &Path, capacities: &[u64], lists: &[&str], smt: bool) {
        let mut number = 0;
        for (core, capacity) in capacities.iter().enumerate() {
            let siblings = if smt && *capacity >= 1000 { 2 } else { 1 };
            for _ in 0..siblings {
                let dir = root.join(format!("devices/system/cpu/cpu{number}"));
                fs::create_dir_all(dir.join("topology")).unwrap();
                fs::write(dir.join("topology/physical_package_id"), "0").unwrap();
                fs::write(dir.join("topology/core_id"), core.to_string()).unwrap();
                fs::write(dir.join("cpu_capacity"), capacity.to_string()).unwrap();
                number += 1;
            }
        }
        for (name, list) in ["cpu_core", "cpu_atom", "cpu_lowpower"].iter().zip(lists) {
            let dir = root.join("devices").join(name);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("cpus"), format!("{list}\n")).unwrap();
        }
    }

    fn hybrid_of(capacities: &[u64], lists: &[&str], smt: bool) -> Option<(u32, u32)> {
        let root = tempfile::tempdir().unwrap();
        fake(root.path(), capacities, lists, smt);
        hybrid(root.path())
    }

    #[test]
    fn favored_cores_do_not_hide_the_p_cores() {
        let mut capacities = vec![1024, 1012, 1024, 1012, 1012, 1012, 1012, 1012];
        capacities.extend([768; 16]);
        assert_eq!(hybrid_of(&capacities, &[], false), Some((8, 16)));
        assert_eq!(
            hybrid_of(&capacities, &["0-7", "8-23"], false),
            Some((8, 16))
        );
    }

    #[test]
    fn lp_e_cores_are_efficiency_cores() {
        let mut capacities = vec![1024; 6];
        capacities.extend([774; 8]);
        capacities.extend([312; 2]);
        assert_eq!(
            hybrid_of(&capacities, &["0-5", "6-13", "14-15"], false),
            Some((6, 10))
        );
        assert_eq!(hybrid_of(&capacities, &[], false), Some((6, 10)));
        assert_eq!(
            hybrid_of(&capacities, &["0-5", "6-13"], false),
            Some((6, 10))
        );
    }

    #[test]
    fn plain_capacities_and_plain_cpus() {
        let mut capacities = vec![1024; 8];
        capacities.extend([512; 8]);
        assert_eq!(hybrid_of(&capacities, &[], false), Some((8, 8)));
        assert_eq!(hybrid_of(&[1024; 8], &[], false), None);
        assert_eq!(hybrid_of(&[1024, 1012, 1012, 1012], &[], false), None);
    }

    #[test]
    fn smt_siblings_count_once() {
        let mut capacities = [1024, 1012].repeat(4);
        capacities.extend([768; 8]);
        assert_eq!(
            hybrid_of(&capacities, &["0-15", "16-23"], true),
            Some((8, 8))
        );
    }

    #[test]
    fn no_capacity_and_no_lists_say_nothing() {
        let root = tempfile::tempdir().unwrap();
        fake(root.path(), &[1024, 768], &[], false);
        fs::remove_file(root.path().join("devices/system/cpu/cpu1/cpu_capacity")).unwrap();
        assert_eq!(core_classes(root.path()), None);
        assert_eq!(hybrid(root.path()), None);
    }

    #[test]
    fn the_lists_alone_are_enough() {
        let root = tempfile::tempdir().unwrap();
        fake(root.path(), &[1024; 4], &["0-1", "2-3"], false);
        for number in 0..4 {
            let dir = root.path().join(format!("devices/system/cpu/cpu{number}"));
            fs::remove_file(dir.join("cpu_capacity")).unwrap();
        }
        assert_eq!(hybrid(root.path()), Some((2, 2)));
    }

    #[test]
    fn cpulists() {
        assert_eq!(cpulist("0-3,8\n"), BTreeSet::from([0, 1, 2, 3, 8]));
        assert_eq!(cpulist(" 5 , 7-6 ,x-2,9- 10"), BTreeSet::from([5, 9, 10]));
        assert_eq!(cpulist(""), BTreeSet::new());
    }

    #[test]
    fn sockets_and_their_cores() {
        let root = tempfile::tempdir().unwrap();
        let mut number = 0;
        for socket in 0..2 {
            for core in 0..18 {
                let dir = root
                    .path()
                    .join(format!("devices/system/cpu/cpu{number}/topology"));
                fs::create_dir_all(&dir).unwrap();
                fs::write(dir.join("physical_package_id"), socket.to_string()).unwrap();
                fs::write(dir.join("core_id"), core.to_string()).unwrap();
                number += 1;
            }
        }
        assert_eq!(sockets(root.path()), Some((2, 18)));
        let one = tempfile::tempdir().unwrap();
        fake(one.path(), &[1024; 8], &[], true);
        assert_eq!(sockets(one.path()), Some((1, 8)));
        assert_eq!(sockets(tempfile::tempdir().unwrap().path()), None);
        fs::remove_file(one.path().join("devices/system/cpu/cpu3/topology/core_id")).unwrap();
        assert_eq!(sockets(one.path()), None);
    }
}
