use serde::Serialize;

use crate::run::{LIMIT, output};

/// A display adapter as Windows' Win32_VideoController lists it.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct Controller {
    /// Its name.
    pub name: String,
    /// Its PNPDeviceID ("PCI\VEN_1002&DEV_7551&..."); empty for an adapter that is not a PCI device.
    pub pnp: String,
    /// AdapterRAM in bytes (it stops at 4 GiB); 0 when unknown.
    pub ram: u64,
    /// Its DriverVersion.
    pub driver: String,
    /// CurrentHorizontalResolution; 0 when no monitor is on it.
    pub res: u64,
}

/// A display driver instance of the display-class registry key.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct Driver {
    /// DriverDesc.
    pub description: Option<String>,
    /// MatchingDeviceId ("PCI\VEN_1002&DEV_744C").
    pub device: Option<String>,
    /// HardwareInformation.qwMemorySize: the card's memory in bytes, past 4 GiB.
    pub memory: Option<u64>,
    /// DriverVersion.
    pub version: Option<String>,
}

const QUERY: &str = "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; Get-CimInstance Win32_VideoController | \
                     ForEach-Object { $_.Name + '|' + $_.PNPDeviceID + '|' + $_.AdapterRAM + '|' + $_.DriverVersion + '|' + \
                     $_.CurrentHorizontalResolution }";

/// Every display adapter Win32_VideoController lists, from one PowerShell start; none without PowerShell.
pub fn controllers() -> Vec<Controller> {
    listed(
        &output(
            "powershell",
            &["-NoProfile", "-NonInteractive", "-Command", QUERY],
            LIMIT,
        )
        .unwrap_or_default(),
    )
}

/// The adapters of the query's lines ("name|pnp|ram|driver|res"); a line with neither a name nor a PNPDeviceID is left out, and
/// an older answer of three columns is read too.
fn listed(text: &str) -> Vec<Controller> {
    text.lines()
        .filter_map(|line| {
            let parts: Vec<&str> = line.trim().split('|').map(str::trim).collect();
            if parts.len() < 2 || (parts[0].is_empty() && parts[1].is_empty()) {
                return None;
            }
            let number = |at: usize| {
                parts
                    .get(at)
                    .filter(|part| {
                        !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit())
                    })
                    .and_then(|part| part.parse().ok())
                    .unwrap_or(0)
            };
            Some(Controller {
                name: parts[0].to_owned(),
                pnp: parts[1].to_owned(),
                ram: number(2),
                driver: parts.get(3).copied().unwrap_or_default().to_owned(),
                res: number(4),
            })
        })
        .collect()
}

/// The number of a registry value kept as little-endian bytes (a DWORD, a QWORD or binary data): its first eight bytes.
#[cfg(any(windows, test))]
fn little_endian(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .take(8)
        .rev()
        .fold(0, |number, &byte| (number << 8) | u64::from(byte))
}

/// Every display driver instance of the display-class registry key, readable without admin: a driver upgrade leaves the older
/// ones there.
#[cfg(windows)]
pub fn drivers() -> Vec<Driver> {
    use windows_registry::{LOCAL_MACHINE, Type};
    const CLASS: &str =
        r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";
    let Ok(class) = LOCAL_MACHINE.open(CLASS) else {
        return Vec::new();
    };
    let Ok(names) = class.keys() else {
        return Vec::new();
    };
    names
        .filter(|name| !name.is_empty() && name.bytes().all(|byte| byte.is_ascii_digit()))
        .filter_map(|name| class.open(name).ok())
        .map(|key| Driver {
            description: key.get_string("DriverDesc").ok(),
            device: key.get_string("MatchingDeviceId").ok(),
            memory: key
                .get_value("HardwareInformation.qwMemorySize")
                .ok()
                .filter(|value| matches!(value.ty(), Type::U32 | Type::U64 | Type::Bytes))
                .map(|value| little_endian(&value)),
            version: key.get_string("DriverVersion").ok(),
        })
        .collect()
}

/// No display-class registry elsewhere.
#[cfg(not(windows))]
pub fn drivers() -> Vec<Driver> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROWS: &str = "AMD Radeon AI PRO R9700|PCI\\VEN_1002&DEV_7551&SUBSYS_0000&REV_00\\4&1|4293918720|32.0.13031.3015|3840\r\n\
                        Microsoft Basic Display Adapter|PCI\\VEN_1002&DEV_164E&SUBSYS_0000&REV_00\\4&2|536870912|10.0.19041.1|0\r\n\
                        Remote Display||0||0\r\n\
                        ||||\r\n\
                        alone\r\n";

    #[test]
    fn the_rows_carry_what_each_consumer_wants() {
        let rows = listed(ROWS);
        assert_eq!(rows.len(), 3);
        assert_eq!(
            rows[0],
            Controller {
                name: "AMD Radeon AI PRO R9700".to_owned(),
                pnp: "PCI\\VEN_1002&DEV_7551&SUBSYS_0000&REV_00\\4&1".to_owned(),
                ram: 4_293_918_720,
                driver: "32.0.13031.3015".to_owned(),
                res: 3840,
            }
        );
        assert_eq!(rows[1].res, 0);
        assert_eq!(rows[2].pnp, "");
    }

    #[test]
    fn the_old_three_column_answer_still_parses() {
        let rows = listed("Some GPU|PCI\\VEN_10DE&DEV_0A60&SUBSYS|x\r\n");
        assert_eq!(rows.len(), 1);
        assert_eq!(
            (rows[0].ram, rows[0].driver.as_str(), rows[0].res),
            (0, "", 0)
        );
    }

    #[test]
    fn a_gbk_name_does_not_lose_its_pci_id() {
        let bytes = b"Microsoft \xbb\xf9\xb1\xbe\xcf\xd4\xca\xbe\xca\xca\xc5\xe4\xc6\xf7|PCI/VEN_10DE&DEV_0A60&SUBSYS|0\r\n";
        let rows = listed(&String::from_utf8_lossy(bytes));
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].pnp, "PCI/VEN_10DE&DEV_0A60&SUBSYS");
    }

    #[test]
    fn registry_numbers_are_little_endian() {
        assert_eq!(little_endian(&(16u64 << 30).to_le_bytes()), 16 << 30);
        assert_eq!(little_endian(&512u32.to_le_bytes()), 512);
        assert_eq!(little_endian(&[1, 0, 0, 0, 0, 0, 0, 0, 9]), 1);
        assert_eq!(little_endian(&[]), 0);
    }
}
