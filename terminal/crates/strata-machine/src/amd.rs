use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;

/// An AMD GPU of the kernel's KFD topology.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct Gpu {
    /// Its architecture, from gfx_target_version ("gfx1151").
    pub arch: String,
    /// Its SIMD count (two per compute unit).
    pub simds: u64,
    /// The name its driver gives (product_name); None when it gives none.
    pub product: Option<String>,
    /// Its own memory in bytes (an APU's BIOS carve-out); None when unreadable.
    pub vram: Option<u64>,
    /// The system memory it may reach (GTT) in bytes; None when unreadable.
    pub gtt: Option<u64>,
    /// Its PCI device id; None when unreadable.
    pub pci_id: Option<u32>,
}

/// An AMD display device of /sys/class/drm.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct Device {
    /// Its PCI device id.
    pub pci_id: u32,
    /// Its own memory in bytes; None when unreadable.
    pub vram: Option<u64>,
    /// The system memory it may reach (GTT) in bytes; None when unreadable.
    pub gtt: Option<u64>,
}

const AMD: u32 = 0x1002;

fn number(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

fn hex(path: &Path) -> Option<u32> {
    let text = fs::read_to_string(path).ok()?;
    let text = text.trim();
    let digits = text
        .strip_prefix("0x")
        .or_else(|| text.strip_prefix("0X"))
        .unwrap_or(text);
    u32::from_str_radix(digits, 16).ok()
}

fn digits(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit())
}

/// The architecture name of a KFD gfx_target_version (110501 is gfx1151, 90010 gfx90a).
fn arch(version: u64) -> String {
    format!(
        "gfx{}{:x}{:x}",
        version / 10000,
        (version / 100) % 100,
        version % 100
    )
}

/// The AMD GPUs of the KFD topology under the sysfs root `sys`, numbered as HIP numbers them: the GPU nodes in order, the CPU
/// nodes left out. It needs the amdgpu driver only, not ROCm; integrated GPUs are listed too.
pub fn gpus(sys: &Path) -> Vec<Gpu> {
    let mut nodes: Vec<(u64, PathBuf)> = fs::read_dir(sys.join("class/kfd/kfd/topology/nodes"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            if !digits(&name) {
                return None;
            }
            Some((name.parse().ok()?, entry.path()))
        })
        .collect();
    nodes.sort();
    nodes
        .into_iter()
        .filter_map(|(_, node)| {
            let text = fs::read_to_string(node.join("properties")).ok()?;
            let mut version = "";
            let mut simds = "";
            let mut minor = "";
            for line in text.lines() {
                let (key, value) = line.split_once(' ').unwrap_or((line, ""));
                match key {
                    "gfx_target_version" => version = value.trim(),
                    "simd_count" => simds = value.trim(),
                    "drm_render_minor" => minor = value.trim(),
                    _ => {}
                }
            }
            let parse = |text: &str| {
                if text.is_empty() {
                    Some(0)
                } else {
                    text.parse().ok()
                }
            };
            let version: u64 = parse(version)?;
            let simds: u64 = parse(simds)?;
            if version == 0 || simds == 0 {
                return None;
            }
            let device = sys.join(format!("class/drm/renderD{minor}/device"));
            Some(Gpu {
                arch: arch(version),
                simds,
                product: fs::read_to_string(device.join("product_name"))
                    .ok()
                    .map(|name| name.trim().to_owned())
                    .filter(|name| !name.is_empty()),
                vram: number(&device.join("mem_info_vram_total")),
                gtt: number(&device.join("mem_info_gtt_total")),
                pci_id: hex(&device.join("device")),
            })
        })
        .collect()
}

/// The AMD display devices of /sys/class/drm/card*/device under the sysfs root `sys`, in the cards' name order. They name a
/// card the KFD topology does not list (a kernel without /dev/kfd).
pub fn devices(sys: &Path) -> Vec<Device> {
    let mut cards: Vec<(String, PathBuf)> = fs::read_dir(sys.join("class/drm"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            digits(name.strip_prefix("card")?).then(|| (name, entry.path().join("device")))
        })
        .collect();
    cards.sort();
    cards
        .into_iter()
        .filter_map(|(_, device)| {
            if hex(&device.join("vendor"))? != AMD {
                return None;
            }
            Some(Device {
                pci_id: hex(&device.join("device"))?,
                vram: number(&device.join("mem_info_vram_total")),
                gtt: number(&device.join("mem_info_gtt_total")),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(path: &Path, text: &str) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    fn node(root: &Path, number: u32, properties: &str) {
        write(
            &root.join(format!("class/kfd/kfd/topology/nodes/{number}/properties")),
            properties,
        );
    }

    #[test]
    fn architectures() {
        assert_eq!(arch(110501), "gfx1151");
        assert_eq!(arch(120001), "gfx1201");
        assert_eq!(arch(100302), "gfx1032");
        assert_eq!(arch(90010), "gfx90a");
        assert_eq!(arch(90006), "gfx906");
    }

    #[test]
    fn gpu_nodes_in_order_and_the_cpu_left_out() {
        let root = tempfile::tempdir().unwrap();
        let root = root.path();
        node(
            root,
            0,
            "cpu_cores_count 16\nsimd_count 0\ngfx_target_version 0\n",
        );
        node(
            root,
            10,
            "simd_count 64\ngfx_target_version 120001\ndrm_render_minor 129\n",
        );
        node(
            root,
            2,
            "cpu_cores_count 0\nsimd_count 80\ngfx_target_version 110501\ndrm_render_minor 128\n",
        );
        let device = root.join("class/drm/renderD128/device");
        write(&device.join("mem_info_vram_total"), "2147483648\n");
        write(&device.join("mem_info_gtt_total"), "68719476736\n");
        write(&device.join("product_name"), "  \n");
        write(&device.join("device"), "0x1586\n");
        write(
            &root.join("class/drm/renderD129/device/product_name"),
            "AMD Radeon AI PRO R9700\n",
        );
        assert_eq!(
            gpus(root),
            [
                Gpu {
                    arch: "gfx1151".to_owned(),
                    simds: 80,
                    product: None,
                    vram: Some(2 << 30),
                    gtt: Some(64 << 30),
                    pci_id: Some(0x1586),
                },
                Gpu {
                    arch: "gfx1201".to_owned(),
                    simds: 64,
                    product: Some("AMD Radeon AI PRO R9700".to_owned()),
                    vram: None,
                    gtt: None,
                    pci_id: None,
                },
            ]
        );
    }

    #[test]
    fn broken_nodes_are_left_out() {
        let root = tempfile::tempdir().unwrap();
        let root = root.path();
        node(root, 0, "simd_count x\ngfx_target_version 110501\n");
        node(root, 1, "gfx_target_version 110501\n");
        fs::create_dir_all(root.join("class/kfd/kfd/topology/nodes/2")).unwrap();
        node(root, 3, "simd_count 8\ngfx_target_version 90010\n");
        let found = gpus(root);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].arch, "gfx90a");
        assert_eq!(gpus(&root.join("none")), []);
    }

    #[test]
    fn drm_devices_of_amd_only() {
        let root = tempfile::tempdir().unwrap();
        let root = root.path();
        for (card, vendor, id) in [
            ("card1", "0x1002", "0x744c"),
            ("card0", "0x10de", "0x2684"),
            ("card10", "0x1002", "0x1586"),
            ("card0-DP-1", "0x1002", "0x1"),
        ] {
            let device = root.join("class/drm").join(card).join("device");
            write(&device.join("vendor"), &format!("{vendor}\n"));
            write(&device.join("device"), &format!("{id}\n"));
        }
        write(
            &root.join("class/drm/card1/device/mem_info_vram_total"),
            "25753026560\n",
        );
        write(
            &root.join("class/drm/card10/device/mem_info_gtt_total"),
            "bad",
        );
        assert_eq!(
            devices(root),
            [
                Device {
                    pci_id: 0x744c,
                    vram: Some(25_753_026_560),
                    gtt: None
                },
                Device {
                    pci_id: 0x1586,
                    vram: None,
                    gtt: None
                },
            ]
        );
        assert_eq!(devices(&root.join("none")), []);
    }
}
