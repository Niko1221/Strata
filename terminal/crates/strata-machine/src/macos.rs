/// The RAM of this Mac: `sysctl -n hw.memsize`, and the free, inactive and speculative pages of `vm_stat`, each given three
/// seconds.
#[cfg(target_os = "macos")]
pub fn memory() -> crate::Memory {
    use crate::run::success;
    let limit = std::time::Duration::from_secs(3);
    crate::Memory {
        total: success("sysctl", &["-n", "hw.memsize"], limit)
            .and_then(|text| text.trim().parse().ok()),
        available: success("vm_stat", &[], limit).map(|text| available(&text)),
        limit: None,
    }
}

/// Free, inactive and speculative pages of a `vm_stat` output, in bytes (4096-byte pages unless it names its page size).
pub fn available(vm_stat: &str) -> u64 {
    let page = vm_stat
        .split_once("page size of ")
        .and_then(|(_, rest)| rest.split_once(" bytes"))
        .and_then(|(size, _)| size.parse().ok())
        .unwrap_or(4096);
    let pages: u64 = vm_stat
        .lines()
        .filter(|line| {
            ["Pages free", "Pages inactive", "Pages speculative"]
                .iter()
                .any(|name| line.starts_with(name))
        })
        .map(|line| {
            let count: String = line
                .split(':')
                .nth(1)
                .unwrap_or_default()
                .chars()
                .filter(char::is_ascii_digit)
                .collect();
            count.parse::<u64>().unwrap_or(0)
        })
        .sum();
    pages.saturating_mul(page)
}

#[cfg(test)]
mod tests {
    use super::*;

    const VM_STAT: &str = "Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               12345.
Pages active:                            900000.
Pages inactive:                           20000.
Pages speculative:                         1000.
Pages throttled:                              0.
Pages wired down:                        300000.
";

    #[test]
    fn free_inactive_and_speculative_pages_count() {
        assert_eq!(available(VM_STAT), (12_345 + 20_000 + 1_000) * 16_384);
    }

    #[test]
    fn pages_are_4096_bytes_unless_named() {
        assert_eq!(available("Pages free: 10.\n"), 10 * 4096);
        assert_eq!(available(""), 0);
    }
}
