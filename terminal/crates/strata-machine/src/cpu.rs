use crate::Cpu;
#[cfg(not(windows))]
use crate::run::success;
use crate::run::{LIMIT, output};
#[cfg(not(windows))]
use std::fs;

/// The instruction sets the engine builds are chosen by, each with the OS saving its registers.
#[derive(Default)]
struct Isa {
    avx512: bool,
    avx2: bool,
    avx: bool,
    sse42: bool,
}

/// What this processor runs: CPUID, with the OS support the engine also asks for.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn isa() -> Isa {
    use std::is_x86_feature_detected as has;
    Isa {
        avx512: has!("avx512f")
            && has!("avx512bw")
            && has!("avx512vl")
            && has!("avx512vnni")
            && has!("avx512vbmi"),
        avx2: has!("avx2"),
        avx: has!("avx"),
        sse42: has!("sse4.2") && has!("popcnt"),
    }
}

/// None of the x86 instruction sets on another processor.
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
fn isa() -> Isa {
    Isa::default()
}

/// This computer's processor.
pub fn cpu() -> Cpu {
    let Isa {
        avx512,
        avx2,
        avx,
        sse42,
    } = isa();
    #[cfg(target_os = "linux")]
    let (hybrid, sockets) = {
        let sys = std::path::Path::new("/sys");
        (crate::topology::hybrid(sys), crate::topology::sockets(sys))
    };
    #[cfg(windows)]
    let (hybrid, sockets) = windows_topology();
    #[cfg(not(any(target_os = "linux", windows)))]
    let (hybrid, sockets) = (None, None);
    Cpu {
        name: name(),
        avx512,
        avx2,
        avx,
        sse42,
        hybrid,
        sockets,
    }
}

/// Two counts of the processor's topology, None when the system does not say.
#[cfg(windows)]
type Counts = Option<(u32, u32)>;

/// Windows' physical cores (GetLogicalProcessorInformationEx, through gdt-cpus): (performance cores, efficiency cores), the
/// highest EfficiencyClass being the performance one, and (sockets, physical cores per socket).
#[cfg(windows)]
fn windows_topology() -> (Counts, Counts) {
    let Ok(info) = gdt_cpus::CpuInfo::detect() else {
        return (None, None);
    };
    let cores = u32::from(info.core_count);
    let sockets = u32::from(info.socket_count);
    let performance = u32::try_from(info.num_performance_cores()).unwrap_or(cores);
    let hybrid =
        (info.is_hybrid() && performance < cores).then_some((performance, cores - performance));
    (hybrid, (sockets > 0).then(|| (sockets, cores / sockets)))
}

/// The processor's name from the registry (no process started), PowerShell's Win32_Processor and PROCESSOR_IDENTIFIER.
#[cfg(windows)]
fn name() -> String {
    let registry = windows_registry::LOCAL_MACHINE
        .open(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        .and_then(|key| key.get_string("ProcessorNameString"))
        .unwrap_or_default();
    let asked = || {
        output(
            "powershell",
            &[
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor).Name",
            ],
            LIMIT,
        )
        .unwrap_or_default()
    };
    let identifier = || std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_default();
    chosen(&registry, asked, identifier)
}

/// The first name given: the registry's (its runs of spaces made one), then what PowerShell answers, then
/// PROCESSOR_IDENTIFIER.
#[cfg(any(windows, test))]
fn chosen(
    registry: &str,
    asked: impl FnOnce() -> String,
    identifier: impl FnOnce() -> String,
) -> String {
    let registry = registry.split_whitespace().collect::<Vec<_>>().join(" ");
    if !registry.is_empty() {
        return registry;
    }
    let asked = asked().trim().to_owned();
    if !asked.is_empty() {
        return asked;
    }
    or(identifier().trim().to_owned(), "unknown CPU")
}

/// The processor's name from /proc/cpuinfo, `lscpu` and `uname -p`.
#[cfg(not(windows))]
fn name() -> String {
    let lscpu = || output("lscpu", &[], LIMIT).unwrap_or_default();
    let uname = || {
        success("uname", &["-p"], LIMIT)
            .map(|text| text.trim().to_owned())
            .filter(|text| text != "unknown")
            .unwrap_or_default()
    };
    named(
        fs::read_to_string("/proc/cpuinfo").ok().as_deref(),
        lscpu,
        uname,
    )
}

fn or(text: String, otherwise: &str) -> String {
    if text.is_empty() {
        otherwise.to_owned()
    } else {
        text
    }
}

/// The name in /proc/cpuinfo's text `cpuinfo` (None when it cannot be read): its "model name" on x86; on Arm, which has no
/// "flags" line, the core names `lscpu` gives ("Cortex-X925 + Cortex-A725"). `uname -p` names it when they do not.
#[cfg(any(not(windows), test))]
fn named(
    cpuinfo: Option<&str>,
    lscpu: impl FnOnce() -> String,
    uname: impl FnOnce() -> String,
) -> String {
    let Some(text) = cpuinfo else {
        return or(uname(), "unknown CPU");
    };
    if field(text, "flags").is_some() {
        return match field(text, "model name") {
            Some(name) => name.to_owned(),
            None => or(uname(), "unknown CPU"),
        };
    }
    let listed = lscpu();
    let mut cores: Vec<&str> = Vec::new();
    for line in listed.lines() {
        if let Some(core) = line.trim_start().strip_prefix("Model name:").map(str::trim)
            && !core.is_empty()
            && !cores.contains(&core)
        {
            cores.push(core);
        }
    }
    if cores.is_empty() {
        or(uname(), "arm64 CPU")
    } else {
        cores.join(" + ")
    }
}

/// The value of the first /proc/cpuinfo line for `key` ("model name\t: ..."): what follows the colon and its spaces.
#[cfg(any(not(windows), test))]
fn field<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    text.lines().find_map(|line| {
        line.strip_prefix(key)?
            .trim_start()
            .strip_prefix(':')
            .map(str::trim_start)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ARM: &str = "processor\t: 0\nBogoMIPS\t: 2000.00\nFeatures\t: fp asimd evtstrm\nCPU implementer\t: 0x41\n";

    fn never() -> String {
        panic!("not asked")
    }

    #[test]
    fn an_x86_cpu_is_named_by_its_model_name() {
        let text = "processor\t: 0\nmodel name\t: Test CPU \nflags\t\t: fpu avx avx2\n";
        assert_eq!(named(Some(text), never, never), "Test CPU ");
        assert_eq!(
            named(Some("flags\t: fpu\n"), never, || "x86_64".to_owned()),
            "x86_64"
        );
        assert_eq!(
            named(Some("flags\t: fpu\n"), never, String::new),
            "unknown CPU"
        );
    }

    #[test]
    fn an_arm_cpu_is_named_by_lscpu() {
        let lscpu = || {
            "Architecture: aarch64\nModel name:          Cortex-X925\nModel name:          Cortex-A725\n  Model name:   Cortex-X925\n"
                .to_owned()
        };
        assert_eq!(named(Some(ARM), lscpu, never), "Cortex-X925 + Cortex-A725");
        assert_eq!(named(Some(ARM), String::new, String::new), "arm64 CPU");
        assert_eq!(
            named(Some(ARM), String::new, || "aarch64".to_owned()),
            "aarch64"
        );
    }

    #[test]
    fn an_unreadable_cpuinfo_is_named_by_uname() {
        assert_eq!(named(None, never, || "arm".to_owned()), "arm");
        assert_eq!(named(None, never, String::new), "unknown CPU");
    }

    #[test]
    fn a_windows_cpu_is_named_by_the_registry_first() {
        assert_eq!(
            chosen(
                "  AMD Ryzen 7 5700X   8-Core Processor           ",
                never,
                never
            ),
            "AMD Ryzen 7 5700X 8-Core Processor"
        );
        assert_eq!(
            chosen("", || " Xeon W-2295 \r\n".to_owned(), never),
            "Xeon W-2295"
        );
        assert_eq!(
            chosen("  ", String::new, || "Intel64 Family 6".to_owned()),
            "Intel64 Family 6"
        );
        assert_eq!(chosen("", String::new, String::new), "unknown CPU");
    }

    #[test]
    fn fields_are_whole_keys() {
        let text = "model\t\t: 85\nmodel name\t: Xeon\nflagsx\t: no\n";
        assert_eq!(field(text, "model name"), Some("Xeon"));
        assert_eq!(field(text, "model"), Some("85"));
        assert_eq!(field(text, "flags"), None);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn every_x86_64_cpu_has_sse42() {
        let isa = isa();
        assert!(isa.sse42);
        assert!(!isa.avx512 || isa.avx2);
        assert!(!isa.avx2 || isa.avx);
    }
}
