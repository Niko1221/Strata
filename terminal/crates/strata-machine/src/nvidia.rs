use serde::Serialize;

use crate::run::{LIMIT, output};

/// An NVIDIA card as nvidia-smi lists it.
#[derive(Debug, PartialEq, Serialize)]
pub struct Card {
    /// nvidia-smi's number: by PCI bus, the order the engine is told to use.
    pub index: u32,
    /// Its name.
    pub name: String,
    /// Its memory in MiB; None when nvidia-smi gives no figure (a DGX Spark's GB10 says "[N/A]").
    pub memory: Option<f64>,
    /// The part of it free now, in MiB; None when nvidia-smi does not say.
    pub free: Option<f64>,
    /// The part of it in use now, in MiB (what the driver keeps for itself is in neither); None when nvidia-smi does not say.
    pub used: Option<f64>,
    /// Its compute capability ("8.9").
    pub compute_cap: String,
    /// The driver's version.
    pub driver: String,
}

/// The PCIe link of a card.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct Link {
    /// The generation the card and the board both run (an idle card drops to a lower one, so the current one is not asked).
    pub r#gen: u32,
    /// The card's highest generation.
    pub gpu_gen: u32,
    /// The board's highest generation.
    pub host_gen: u32,
    /// The lanes used now.
    pub width: u32,
    /// The card's lanes.
    pub max_width: u32,
}

fn smi(args: &[&str]) -> String {
    output("nvidia-smi", args, LIMIT).unwrap_or_default()
}

/// Every NVIDIA card nvidia-smi lists; none without nvidia-smi.
pub fn cards() -> Vec<Card> {
    listed(&smi(&[
        "--query-gpu=index,name,memory.total,compute_cap,driver_version,memory.free,memory.used",
        "--format=csv,noheader,nounits",
    ]))
}

/// The cards of a `--query-gpu=index,name,memory.total,compute_cap,driver_version,memory.free,memory.used` answer: a line without
/// the first five columns or with no number is left out, and an answer without the last ones is read too.
fn listed(text: &str) -> Vec<Card> {
    text.trim()
        .lines()
        .filter_map(|line| {
            let parts: Vec<&str> = line.split(',').map(str::trim).collect();
            let [index, name, memory, compute_cap, driver, rest @ ..] = parts.as_slice() else {
                return None;
            };
            Some(Card {
                index: index.parse().ok()?,
                name: (*name).to_owned(),
                memory: memory.parse().ok(),
                free: rest.first().and_then(|free| free.parse().ok()),
                used: rest.get(1).and_then(|used| used.parse().ok()),
                compute_cap: (*compute_cap).to_owned(),
                driver: (*driver).to_owned(),
            })
        })
        .collect()
}

/// Whether card `index` draws a desktop: nvidia-smi's display_active, and on Windows, whose display_active stays Disabled,
/// more than 400 MiB in use.
pub fn drives_display(index: u32) -> bool {
    shows(
        &smi(&[
            "-i",
            &index.to_string(),
            "--query-gpu=display_active,memory.used",
            "--format=csv,noheader,nounits",
        ]),
        cfg!(windows),
    )
}

fn shows(text: &str, windows: bool) -> bool {
    let parts: Vec<&str> = text.trim().split(',').map(str::trim).collect();
    if parts[0].eq_ignore_ascii_case("enabled") {
        return true;
    }
    windows
        && parts.get(1).is_some_and(|used| {
            !used.is_empty()
                && used.bytes().all(|byte| byte.is_ascii_digit())
                && used.parse::<u64>().map_or(true, |mib| mib > 400)
        })
}

/// Card `index`'s compute mode ("Default", "Exclusive_Process", "Prohibited"...); empty when nvidia-smi does not say.
pub fn compute_mode(index: u32) -> String {
    smi(&[
        "-i",
        &index.to_string(),
        "--query-gpu=compute_mode",
        "--format=csv,noheader",
    ])
    .trim()
    .to_owned()
}

/// Card `index`'s PCIe link; None when nvidia-smi does not give it.
pub fn link(index: u32) -> Option<Link> {
    linked(&smi(&[
        "-i",
        &index.to_string(),
        "--query-gpu=pcie.link.gen.max,pcie.link.gen.gpumax,pcie.link.gen.hostmax,pcie.link.width.current,pcie.link.width.max",
        "--format=csv,noheader,nounits",
    ]))
}

fn linked(text: &str) -> Option<Link> {
    let numbers = text
        .trim()
        .lines()
        .next()?
        .split(',')
        .map(|number| number.trim().parse().ok())
        .collect::<Option<Vec<u32>>>()?;
    let [r#gen, gpu_gen, host_gen, width, max_width] = numbers[..] else {
        return None;
    };
    Some(Link {
        r#gen,
        gpu_gen,
        host_gen,
        width,
        max_width,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(index: u32, memory: Option<f64>, free: Option<f64>, used: Option<f64>) -> Card {
        Card {
            index,
            name: "NVIDIA GeForce RTX 4090".to_owned(),
            memory,
            free,
            used,
            compute_cap: "8.9".to_owned(),
            driver: "565.57".to_owned(),
        }
    }

    #[test]
    fn seven_six_and_five_columns() {
        assert_eq!(
            listed("0, NVIDIA GeForce RTX 4090, 24576, 8.9, 565.57, 8192, 15893\n"),
            [card(0, Some(24576.0), Some(8192.0), Some(15893.0))]
        );
        assert_eq!(
            listed("0, NVIDIA GeForce RTX 4090, 24576, 8.9, 565.57, 8192\n"),
            [card(0, Some(24576.0), Some(8192.0), None)]
        );
        assert_eq!(
            listed("1, NVIDIA GeForce RTX 4090, 24576, 8.9, 565.57\r\n"),
            [card(1, Some(24576.0), None, None)]
        );
        assert_eq!(
            listed("0, NVIDIA GeForce RTX 4090, 24576, 8.9, 565.57, [N/A], [N/A]\n"),
            [card(0, Some(24576.0), None, None)]
        );
    }

    #[test]
    fn a_card_without_a_memory_figure_is_listed_without_it() {
        let gb10 = listed("0, NVIDIA GB10, [N/A], 12.1, 580.95.05\n");
        assert_eq!(gb10.len(), 1);
        assert_eq!(gb10[0].memory, None);
        assert_eq!(gb10[0].compute_cap, "12.1");
    }

    #[test]
    fn broken_lines_are_left_out() {
        let text = "\nNo devices were found\n0, A, 1, 8.6\nx, NVIDIA GeForce RTX 4090, 24576, 8.9, 565.57\n2, NVIDIA GeForce RTX 4090, 24576, 8.9, 565.57\n";
        assert_eq!(listed(text), [card(2, Some(24576.0), None, None)]);
        assert_eq!(listed(""), []);
    }

    #[test]
    fn the_display_rule() {
        assert!(shows("Enabled\n", false));
        assert!(shows("enabled, 12\n", false));
        assert!(!shows("Disabled\n", false));
        assert!(!shows("", true));
        assert!(shows("Disabled, 850\n", true));
        assert!(!shows("Disabled, 850\n", false));
        assert!(!shows("Disabled, 120\n", true));
        assert!(!shows("Disabled, +500\n", true));
        assert!(shows("Disabled, 99999999999999999999999\n", true));
    }

    #[test]
    fn links() {
        assert_eq!(
            linked("3, 4, 3, 8, 8\n"),
            Some(Link {
                r#gen: 3,
                gpu_gen: 4,
                host_gen: 3,
                width: 8,
                max_width: 8
            })
        );
        for bad in ["", "[N/A], 4, 3, 8, 8\n", "garbage", "3, 4, 3, 8\n"] {
            assert_eq!(linked(bad), None, "{bad}");
        }
    }
}
