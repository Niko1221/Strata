use std::fs;
use std::path::{Path, PathBuf};

use crate::Memory;

/// cgroup v1 writes "no limit" as a number this large or larger.
const V1_UNLIMITED: u64 = 1 << 62;

/// A level of this process's cgroup that sets a memory limit.
struct Limited {
    limit: u64,
    level: PathBuf,
    v1: bool,
}

/// The RAM of this process from `meminfo`, the cgroup of `self_cgroup` and the cgroup mount `root`.
pub fn memory(meminfo: &Path, self_cgroup: &Path, root: &Path) -> Memory {
    let levels = limited_levels(self_cgroup, root);
    let (total, available) = ram(meminfo, &levels);
    Memory {
        total,
        available,
        limit: levels.iter().map(|limited| limited.limit).min(),
    }
}

/// The cgroup directories from the mount `root` down to `group` ("/a/b"), cut at the first one that is not there.
fn levels(root: &Path, group: &str) -> Vec<PathBuf> {
    if !root.is_dir() {
        return Vec::new();
    }
    let mut levels = vec![root.to_path_buf()];
    let mut at = root.to_path_buf();
    for part in group.split('/').filter(|part| !part.is_empty()) {
        if part == "." || part == ".." {
            return Vec::new();
        }
        at.push(part);
        if !at.is_dir() {
            break;
        }
        levels.push(at.clone());
    }
    levels
}

fn digits(text: &str) -> Option<u64> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// A cgroup number file: its value, or None for "max", an absent or unreadable file, or v1's "unlimited".
fn number(path: &Path, v1: bool) -> Option<u64> {
    let value = digits(fs::read_to_string(path).ok()?.trim())?;
    (!v1 || value < V1_UNLIMITED).then_some(value)
}

/// Every level of this process's cgroup that sets a memory limit: v2's memory.max and memory.high, or v1's
/// memory.limit_in_bytes when no level has v2 memory files.
fn limited_levels(self_cgroup: &Path, root: &Path) -> Vec<Limited> {
    let text = fs::read_to_string(self_cgroup).unwrap_or_else(|_| "0::/".to_owned());
    let mut v2_group = None;
    let mut v1_group = None;
    for line in text.lines() {
        let parts: Vec<&str> = line.splitn(3, ':').collect();
        let [hierarchy, controllers, group] = parts[..] else {
            continue;
        };
        if hierarchy == "0" && controllers.is_empty() {
            v2_group = Some(group);
        } else if controllers
            .split(',')
            .any(|controller| controller == "memory")
        {
            v1_group = Some(group);
        }
    }
    let mut found = Vec::new();
    let mut v2_files = false;
    for level in v2_group
        .map(|group| levels(root, group))
        .unwrap_or_default()
    {
        if !level.join("memory.current").exists() {
            continue;
        }
        v2_files = true;
        let limit = ["memory.max", "memory.high"]
            .iter()
            .filter_map(|name| number(&level.join(name), false))
            .min();
        if let Some(limit) = limit {
            found.push(Limited {
                limit,
                level,
                v1: false,
            });
        }
    }
    if v2_files {
        return found;
    }
    for level in v1_group
        .map(|group| levels(&root.join("memory"), group))
        .unwrap_or_default()
    {
        if let Some(limit) = number(&level.join("memory.limit_in_bytes"), true) {
            found.push(Limited {
                limit,
                level,
                v1: true,
            });
        }
    }
    found
}

/// Clean file cache on the active and inactive lists, bounded by `usage`, less dirty and writeback pages, from a memory.stat
/// text: 0 when inactive_file is missing or unreadable; an active_file that cannot be read adds nothing.
fn clean_file_cache(stat: &str, usage: u64, v1: bool) -> u64 {
    let prefix = if v1 { "total_" } else { "" };
    let inactive_key = format!("{prefix}inactive_file");
    let active_key = format!("{prefix}active_file");
    let (dirty_key, writeback_key) = if v1 {
        ("total_dirty", "total_writeback")
    } else {
        ("file_dirty", "file_writeback")
    };
    let mut inactive = None;
    let mut active = None;
    let mut active_bad = false;
    let mut dirty = 0;
    let mut writeback = 0;
    for line in stat.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let [key, value] = fields[..] else {
            continue;
        };
        let value = digits(value);
        if key == inactive_key {
            match value {
                Some(bytes) if inactive.is_none() => inactive = Some(bytes),
                _ => return 0,
            }
        } else if key == active_key {
            match value {
                Some(bytes) if active.is_none() => active = Some(bytes),
                _ => active_bad = true,
            }
        } else if key == dirty_key || key == writeback_key {
            let Some(bytes) = value else {
                return 0;
            };
            if key == dirty_key {
                dirty = bytes;
            } else {
                writeback = bytes;
            }
        }
    }
    let Some(inactive) = inactive else {
        return 0;
    };
    let active = if active_bad { 0 } else { active.unwrap_or(0) };
    inactive
        .saturating_add(active)
        .min(usage)
        .saturating_sub(dirty)
        .saturating_sub(writeback)
}

/// The room under one level's limit: the limit less the level's usage, with its clean file cache counted as free.
fn level_room(limited: &Limited) -> u64 {
    let usage_file = if limited.v1 {
        "memory.usage_in_bytes"
    } else {
        "memory.current"
    };
    let Some(usage) = number(&limited.level.join(usage_file), false) else {
        return limited.limit;
    };
    let stat = fs::read_to_string(limited.level.join("memory.stat")).unwrap_or_default();
    let used = usage - clean_file_cache(&stat, usage, limited.v1);
    limited.limit.saturating_sub(used)
}

/// MemTotal and MemAvailable in bytes, or None when the file cannot be read as /proc/meminfo.
fn meminfo_figures(path: &Path) -> Option<(Option<u64>, Option<u64>)> {
    let text = fs::read_to_string(path)
        .ok()
        .filter(|text| text.is_ascii())?;
    let mut total = None;
    let mut available = None;
    for line in text.lines() {
        let (key, rest) = line.split_once(':').unwrap_or((line, ""));
        let figure = match key {
            "MemTotal" => &mut total,
            "MemAvailable" => &mut available,
            _ => continue,
        };
        let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
        *figure = Some(kib.checked_mul(1024)?);
    }
    Some((total, available))
}

/// (total, available): /proc/meminfo's, unless a cgroup level sets a limit below MemTotal.
fn ram(meminfo: &Path, levels: &[Limited]) -> (Option<u64>, Option<u64>) {
    let Some((total, mut available)) = meminfo_figures(meminfo) else {
        return (None, None);
    };
    let Some(mem_total) = total else {
        return (None, available);
    };
    let mut total = mem_total;
    for limited in levels.iter().filter(|limited| limited.limit < mem_total) {
        total = total.min(limited.limit);
        available = available.map(|bytes| bytes.min(level_room(limited)));
    }
    (Some(total), available)
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    const HOST_KB: u64 = 527_799_316;
    const HOST_AVAIL_KB: u64 = 500_000_000;
    const POD_LIMIT: u64 = 61_998_571_520;
    const V1_NO_LIMIT: u64 = 9_223_372_036_854_771_712;

    fn stat(inactive: u64, active: u64, dirty: u64, shmem: u64, v1: bool) -> String {
        let p = if v1 { "total_" } else { "" };
        let (d, w) = if v1 {
            ("total_dirty", "total_writeback")
        } else {
            ("file_dirty", "file_writeback")
        };
        format!(
            "{p}anon 1000\n{p}file {}\n{p}shmem {shmem}\n{p}inactive_anon {shmem}\n{p}active_file {active}\n\
             {p}inactive_file {inactive}\n{d} {dirty}\n{w} 0\n",
            inactive + active + shmem
        )
    }

    /// A fake /proc/meminfo, /proc/self/cgroup and cgroup mount in a temporary folder.
    struct Tree(TempDir);

    impl Tree {
        fn new(total_kb: u64, available_kb: u64) -> Self {
            let tree = Self(tempfile::tempdir().unwrap());
            fs::create_dir(tree.0.path().join("cg")).unwrap();
            tree.put(
                "meminfo",
                &format!(
                    "MemTotal:       {total_kb} kB\nMemFree:        1000 kB\nMemAvailable:   {available_kb} kB"
                ),
            );
            tree
        }

        fn host() -> Self {
            Self::new(HOST_KB, HOST_AVAIL_KB)
        }

        fn put(&self, relative: &str, text: &str) {
            let path = self.0.path().join(relative);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, format!("{text}\n")).unwrap();
        }

        fn group(
            &self,
            relative: &str,
            limit: Option<u64>,
            high: Option<u64>,
            current: u64,
            stat: &str,
        ) {
            let base = format!("cg/{relative}");
            let or_max = |value: Option<u64>| value.map_or("max".to_owned(), |v| v.to_string());
            self.put(&format!("{base}/memory.max"), &or_max(limit));
            self.put(&format!("{base}/memory.high"), &or_max(high));
            self.put(&format!("{base}/memory.current"), &current.to_string());
            self.put(&format!("{base}/memory.stat"), stat);
        }

        fn v1_group(&self, relative: &str, limit: u64, usage: u64, stat: &str) {
            let base = format!("cg/memory/{relative}");
            self.put(&format!("{base}/memory.limit_in_bytes"), &limit.to_string());
            self.put(&format!("{base}/memory.usage_in_bytes"), &usage.to_string());
            self.put(&format!("{base}/memory.stat"), stat);
        }

        fn memory(&self) -> Memory {
            let root = self.0.path();
            memory(
                &root.join("meminfo"),
                &root.join("self_cgroup"),
                &root.join("cg"),
            )
        }

        fn ram(&self) -> (Option<u64>, Option<u64>) {
            let found = self.memory();
            (found.total, found.available)
        }
    }

    const HOST: (Option<u64>, Option<u64>) = (Some(HOST_KB * 1024), Some(HOST_AVAIL_KB * 1024));

    #[test]
    fn a_v2_container_limit() {
        let tree = Tree::host();
        tree.put("self_cgroup", "0::/");
        tree.group(
            ".",
            Some(POD_LIMIT),
            None,
            20 * GIB,
            &stat(3 * GIB, 5 * GIB, GIB, 0, false),
        );
        assert_eq!(
            tree.ram(),
            (Some(POD_LIMIT), Some(POD_LIMIT - (20 * GIB - 7 * GIB)))
        );
    }

    #[test]
    fn shared_memory_is_not_free() {
        let tree = Tree::host();
        tree.put("self_cgroup", "0::/");
        tree.group(
            ".",
            Some(24 * GIB),
            None,
            10 * GIB,
            &stat(2 * GIB, 0, 0, 3 * GIB, false),
        );
        assert_eq!(tree.ram(), (Some(24 * GIB), Some(24 * GIB - 8 * GIB)));
    }

    #[test]
    fn memory_high_counts_as_the_limit() {
        let tree = Tree::host();
        tree.put("self_cgroup", "0::/");
        tree.group(
            ".",
            Some(40 * GIB),
            Some(30 * GIB),
            10 * GIB,
            &stat(0, 0, 0, 0, false),
        );
        assert_eq!(tree.ram(), (Some(30 * GIB), Some(20 * GIB)));
    }

    #[test]
    fn a_v1_container_limit() {
        let tree = Tree::host();
        tree.put(
            "self_cgroup",
            "4:memory:/docker/abc\n1:cpu,cpuacct:/docker/abc",
        );
        tree.v1_group(
            "docker/abc",
            32 * GIB,
            12 * GIB,
            &stat(GIB, GIB, 0, 0, true),
        );
        tree.v1_group("docker", V1_NO_LIMIT, 0, "");
        tree.v1_group(".", V1_NO_LIMIT, 0, "");
        assert_eq!(tree.ram(), (Some(32 * GIB), Some(32 * GIB - 10 * GIB)));
        assert_eq!(tree.memory().limit, Some(32 * GIB));
    }

    #[test]
    fn a_limit_on_a_parent_level_holds() {
        let tree = Tree::host();
        tree.put("self_cgroup", "0::/box/job");
        tree.group(".", None, None, 0, "");
        tree.group(
            "box",
            Some(24 * GIB),
            None,
            18 * GIB,
            &stat(0, 2 * GIB, 0, 0, false),
        );
        tree.group("box/job", None, None, 6 * GIB, &stat(0, GIB, 0, 0, false));
        assert_eq!(tree.ram(), (Some(24 * GIB), Some(24 * GIB - 16 * GIB)));
    }

    #[test]
    fn the_tighter_of_two_levels() {
        let tree = Tree::host();
        tree.put("self_cgroup", "0::/box/job");
        tree.group(".", None, None, 0, "");
        tree.group(
            "box",
            Some(40 * GIB),
            None,
            36 * GIB,
            &stat(0, 0, 0, 0, false),
        );
        tree.group(
            "box/job",
            Some(30 * GIB),
            None,
            10 * GIB,
            &stat(0, 0, 0, 0, false),
        );
        assert_eq!(tree.ram(), (Some(30 * GIB), Some(4 * GIB)));
    }

    #[test]
    fn without_a_limit_it_is_meminfo_exactly() {
        let tree = Tree::host();
        tree.put("self_cgroup", "0::/user.slice/u.scope");
        tree.group(".", None, None, 0, "");
        tree.group("user.slice", None, None, 50 * GIB, &stat(0, 0, 0, 0, false));
        tree.group(
            "user.slice/u.scope",
            None,
            None,
            GIB,
            &stat(0, 0, 0, 0, false),
        );
        assert_eq!(tree.ram(), HOST);
        assert_eq!(tree.memory().limit, None);
    }

    #[test]
    fn a_limit_at_or_above_memtotal_is_meminfo_exactly() {
        for limit in [HOST_KB * 1024, HOST_KB * 1024 + GIB] {
            let tree = Tree::host();
            tree.put("self_cgroup", "0::/");
            tree.group(".", Some(limit), None, 400 * GIB, &stat(0, 0, 0, 0, false));
            assert_eq!(tree.ram(), HOST, "{limit}");
        }
    }

    #[test]
    fn without_cgroup_files_it_is_meminfo_exactly() {
        let tree = Tree::host();
        tree.put("self_cgroup", "0::/");
        assert_eq!(tree.ram(), HOST);
    }

    #[test]
    fn the_container_never_has_more_free_than_the_host() {
        let tree = Tree::new(HOST_KB, 4 * MIB);
        tree.put("self_cgroup", "0::/");
        tree.group(".", Some(24 * GIB), None, GIB, &stat(0, 0, 0, 0, false));
        assert_eq!(tree.ram(), (Some(24 * GIB), Some(4 * GIB)));
    }

    #[test]
    fn without_meminfo_there_is_no_figure() {
        let tree = Tree::host();
        fs::remove_file(tree.0.path().join("meminfo")).unwrap();
        assert_eq!(tree.ram(), (None, None));
    }

    #[test]
    fn the_limit_is_the_smallest_level() {
        let tree = Tree::host();
        tree.put("self_cgroup", "0::/box");
        tree.group(".", None, None, 0, "");
        tree.group("box", Some(24 * GIB), None, GIB, &stat(0, 0, 0, 0, false));
        assert_eq!(tree.memory().limit, Some(24 * GIB));
    }

    fn limit_of(files: &[(&str, &str)], self_cgroup: Option<&str>) -> Option<u64> {
        let tree = Tree::host();
        if let Some(text) = self_cgroup {
            tree.put("self_cgroup", text);
        }
        for (path, text) in files {
            tree.put(path, text);
        }
        tree.memory().limit
    }

    #[test]
    fn the_limit_as_the_engine_reads_it() {
        let g = |n: u64| (n * GIB).to_string();
        assert_eq!(
            limit_of(
                &[
                    ("cg/g/memory.max", &g(64)),
                    ("cg/g/memory.high", &g(48)),
                    ("cg/g/memory.current", &g(1))
                ],
                Some("0::/g")
            ),
            Some(48 * GIB)
        );
        assert_eq!(
            limit_of(
                &[("cg/memory.max", &g(32)), ("cg/memory.current", &g(1))],
                Some("0::/system.slice/docker-abc.scope")
            ),
            Some(32 * GIB),
            "a host path without a namespace"
        );
        assert_eq!(
            limit_of(
                &[
                    ("cg/cgroup.controllers", "cpu memory"),
                    ("cg/a/memory.max", &g(20)),
                    ("cg/a/memory.current", &g(1))
                ],
                Some("0::/a")
            ),
            Some(20 * GIB),
            "a level without memory files is skipped"
        );
        assert_eq!(
            limit_of(
                &[
                    ("cg/memory/memory.limit_in_bytes", &V1_NO_LIMIT.to_string()),
                    (
                        "cg/memory/docker/memory.limit_in_bytes",
                        &V1_NO_LIMIT.to_string()
                    ),
                    ("cg/memory/docker/abc/memory.limit_in_bytes", &g(16)),
                ],
                Some("12:memory:/docker/abc\n11:cpu,cpuacct:/docker/abc")
            ),
            Some(16 * GIB),
            "cgroup v1"
        );
        assert_eq!(
            limit_of(
                &[("cg/memory/memory.limit_in_bytes", &V1_NO_LIMIT.to_string())],
                Some("12:memory:/")
            ),
            None,
            "cgroup v1 without a limit"
        );
        assert_eq!(
            limit_of(
                &[
                    ("cg/g/memory.max", "max"),
                    ("cg/g/memory.current", &g(1)),
                    ("cg/memory/g/memory.limit_in_bytes", &g(8))
                ],
                Some("0::/g\n12:memory:/g")
            ),
            None,
            "v1 is not read when v2 memory files are there"
        );
        assert_eq!(
            limit_of(
                &[
                    ("cg/g/memory.max", "garbage"),
                    ("cg/g/memory.current", &g(1))
                ],
                Some("0::/g")
            ),
            None,
            "an unreadable value is no limit"
        );
        assert_eq!(
            limit_of(
                &[("cg/memory.max", &g(12)), ("cg/memory.current", &g(1))],
                None
            ),
            Some(12 * GIB),
            "without /proc/self/cgroup the mount root is read"
        );
        assert_eq!(
            limit_of(
                &[("cg/memory.max", &g(12)), ("cg/memory.current", &g(1))],
                Some("0::/../x")
            ),
            None,
            ".. is refused"
        );
    }

    #[test]
    fn clean_file_cache_follows_the_engine() {
        assert_eq!(
            clean_file_cache(
                "inactive_file 5\nactive_file 3\nfile_dirty 1\nfile_writeback 1\n",
                100,
                false
            ),
            6
        );
        assert_eq!(
            clean_file_cache("inactive_file 50\nactive_file 30\n", 40, false),
            40
        );
        assert_eq!(clean_file_cache("active_file 3\n", 100, false), 0);
        assert_eq!(
            clean_file_cache("inactive_file x\nactive_file 3\n", 100, false),
            0
        );
        assert_eq!(
            clean_file_cache("inactive_file 5\ninactive_file 5\n", 100, false),
            0
        );
        assert_eq!(
            clean_file_cache(
                "inactive_file 5\nactive_file x\nactive_file 3\n",
                100,
                false
            ),
            5
        );
        assert_eq!(
            clean_file_cache("inactive_file 5\nfile_dirty -1\n", 100, false),
            0
        );
        assert_eq!(
            clean_file_cache(
                "total_inactive_file 5\ntotal_active_file 2\ntotal_dirty 1\n",
                100,
                true
            ),
            6
        );
    }
}
