//! Native Windows API bridge for the Strata App Host (`#12270`).
//!
//! Replaces every host-side `powershell.exe` spawn (file/folder dialogs, DXGI/D3DKMT/PDH GPU & disk telemetry,
//! DirectWrite fonts, Known Folders, CPU/GPU hardware discovery, process command-line inspection, OEM/ANSI
//! codepage decoding, UAC elevation, and NSIS install-dir cleanup) with direct Win32/COM calls.
//! Non-Windows targets compile clean no-op stubs with zero extra dependencies.

#[derive(Clone, Debug, Default)]
pub struct KnownFolders {
    pub documents: Option<String>,
    pub app_data: Option<String>,
    pub local_app_data: Option<String>,
}

pub fn known_folders() -> KnownFolders {
    imp::known_folders()
}

pub fn known_folders_json() -> serde_json::Value {
    let kf = known_folders();
    serde_json::json!({
        "ok": true,
        "documents": kf.documents,
        "appData": kf.app_data,
        "localAppData": kf.local_app_data,
    })
}

pub fn codepages() -> (u32, u32) {
    imp::codepages()
}

pub fn present_display_vendors() -> Vec<String> {
    imp::present_display_vendors()
}

pub fn pick_folder(prompt: &str, owner_hwnd: isize) -> Result<Option<String>, String> {
    imp::pick_folder(prompt, owner_hwnd)
}

pub fn save_file(title: &str, filename: &str, owner_hwnd: isize) -> Result<Option<String>, String> {
    imp::save_file(title, filename, owner_hwnd)
}

pub fn gpu_telemetry() -> serde_json::Value {
    imp::gpu_telemetry()
}

pub fn drive_temp() -> serde_json::Value {
    imp::drive_temp()
}

pub fn disk_counters() -> serde_json::Value {
    imp::disk_counters()
}

pub fn hardware_info() -> serde_json::Value {
    imp::hardware_info()
}

pub fn system_fonts() -> serde_json::Value {
    imp::system_fonts()
}

pub fn process_info(pid: Option<u32>, name: Option<&str>) -> serde_json::Value {
    imp::process_info(pid, name)
}

pub fn decode_codepage(bytes: &[u8]) -> serde_json::Value {
    imp::decode_codepage(bytes)
}

pub fn run_elevated(script_path: &str, timeout_ms: u64) -> serde_json::Value {
    imp::run_elevated(script_path, timeout_ms)
}

#[allow(dead_code)]
pub fn stop_install_dir(dir: &str, self_pid: Option<u32>) -> usize {
    imp::stop_install_dir(dir, self_pid)
}

/// Normalize a Windows directory prefix for case-insensitive path matching (always ends with `\`).
pub(crate) fn normalized_dir_prefix(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_matches('"');
    let stripped = if let Some(rest) = trimmed.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = trimmed.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        trimmed.to_string()
    };
    let clean = stripped.replace('/', "\\").trim_end_matches('\\').to_ascii_lowercase();
    if clean.is_empty() {
        return None;
    }
    Some(format!("{clean}\\"))
}

/// Parse an instance name such as `pid_1234_luid_0x00000000_0x00016102_phys_0_eng_0_engtype_3D` -> `(luid, engtype)`.
pub(crate) fn parse_gpu_engine_instance(instance: &str) -> Option<(String, String)> {
    let lower = instance.to_ascii_lowercase();
    let start = lower.find("luid_0x")?;
    let rest = &lower[start..];
    let mut parts = rest.split('_');
    let prefix = parts.next()?; // "luid"
    let hi = parts.next()?; // "0x..."
    let lo = parts.next()?; // "0x..."
    if prefix != "luid" || !hi.starts_with("0x") || !lo.starts_with("0x") {
        return None;
    }
    let luid = format!("luid_{hi}_{lo}");
    let eng_idx = lower.find("_engtype_")?;
    let engtype = lower[eng_idx + "_engtype_".len()..].trim();
    if engtype.is_empty() {
        return None;
    }
    Some((luid, engtype.to_string()))
}

/// Parse a GPU adapter memory instance such as `luid_0x00000000_0x00016102_phys_0` -> `luid_0x00000000_0x00016102`.
pub(crate) fn parse_gpu_luid(instance: &str) -> Option<String> {
    let lower = instance.to_ascii_lowercase();
    let start = lower.find("luid_0x")?;
    let rest = &lower[start..];
    let mut parts = rest.split('_');
    let prefix = parts.next()?;
    let hi = parts.next()?;
    let lo = parts.next()?;
    if prefix != "luid" || !hi.starts_with("0x") || !lo.starts_with("0x") {
        return None;
    }
    Some(format!("luid_{hi}_{lo}"))
}

/// Parse `luid_0x<high>_0x<low>` into `(high: i32, low: u32)` for D3DKMT.
pub(crate) fn parse_luid_parts(luid: &str) -> Option<(i32, u32)> {
    let lower = luid.to_ascii_lowercase();
    let mut parts = lower.split('_');
    if parts.next()? != "luid" {
        return None;
    }
    let hi = u32::from_str_radix(parts.next()?.strip_prefix("0x")?, 16).ok()? as i32;
    let lo = u32::from_str_radix(parts.next()?.strip_prefix("0x")?, 16).ok()?;
    Some((hi, lo))
}

/// Extract a lowercase 4-hex PCI vendor id (`10de`, `1002`, `8086`) from a Windows PnP device ID.
pub(crate) fn pci_vendor_from_pnp(pnp: &str) -> Option<String> {
    let upper = pnp.to_ascii_uppercase();
    let idx = upper.find("VEN_")?;
    let hex = upper.get(idx + 4..idx + 8)?;
    if hex.len() == 4 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(hex.to_ascii_lowercase())
    } else {
        None
    }
}

/// Validate that an elevated script path lives strictly inside `<temp>/strata-admin-*/command.ps1`.
pub(crate) fn is_allowed_admin_script(script_path: &str, temp_dir: &std::path::Path) -> bool {
    let path = std::path::Path::new(script_path);
    if !path.is_absolute() || !path.is_file() {
        return false;
    }
    let Some(file_name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    if !file_name.eq_ignore_ascii_case("command.ps1") {
        return false;
    }
    let Some(parent) = path.parent() else {
        return false;
    };
    let Some(parent_name) = parent.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    if !parent_name.starts_with("strata-admin-") {
        return false;
    }
    let (Ok(canon_parent), Ok(canon_temp)) = (std::fs::canonicalize(parent), std::fs::canonicalize(temp_dir)) else {
        return false;
    };
    let Some(temp_prefix) = normalized_dir_prefix(&canon_temp.to_string_lossy()) else {
        return false;
    };
    let Some(parent_prefix) = normalized_dir_prefix(&canon_parent.to_string_lossy()) else {
        return false;
    };
    parent_prefix.starts_with(&temp_prefix)
}

#[cfg(windows)]
mod imp {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};
    use std::ffi::{c_void, OsStr, OsString};
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use std::path::PathBuf;
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use windows::core::{GUID, PCWSTR, PWSTR};
    use windows::Win32::Devices::DeviceAndDriverInstallation::{
        CM_Get_DevNode_PropertyW, CM_Get_Device_ID_ListW, CM_Get_Device_ID_List_SizeW,
        CM_Locate_DevNodeW, CM_GETIDLIST_FILTER_CLASS, CM_GETIDLIST_FILTER_PRESENT,
        CM_LOCATE_DEVNODE_NORMAL, CR_SUCCESS,
    };
    use windows::Win32::Devices::Properties::{
        DEVPKEY_Device_DeviceDesc, DEVPKEY_Device_FriendlyName, DEVPROPTYPE,
    };
    use windows::Win32::Foundation::{
        CloseHandle, GetLastError, DEVPROPKEY, ERROR_CANCELLED, HANDLE, HWND, MAX_PATH,
        WAIT_OBJECT_0, WAIT_TIMEOUT,
    };
    use windows::Win32::Globalization::{GetACP, GetOEMCP, MultiByteToWideChar, MULTI_BYTE_TO_WIDE_CHAR_FLAGS};
    use windows::Win32::Graphics::DirectWrite::{
        DWriteCreateFactory, IDWriteFactory, DWRITE_FACTORY_TYPE_SHARED,
    };
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE,
    };
    use windows::Win32::Storage::FileSystem::{
        CreateFileW, FILE_ATTRIBUTE_NORMAL, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
    };
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_INPROC_SERVER,
        COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE,
    };
    use windows::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
        TH32CS_SNAPPROCESS,
    };
    use windows::Win32::System::IO::DeviceIoControl;
    use windows::Win32::System::Performance::{
        PdhAddEnglishCounterW, PdhCollectQueryData, PdhGetFormattedCounterArrayW,
        PdhGetRawCounterValue, PdhOpenQueryW, PDH_FMT, PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_DOUBLE,
        PDH_FMT_LARGE, PDH_HCOUNTER, PDH_HQUERY, PDH_MORE_DATA, PDH_RAW_COUNTER,
    };
    use windows::Win32::System::Registry::{
        RegGetValueW, HKEY_LOCAL_MACHINE, RRF_RT_REG_DWORD, RRF_RT_REG_EXPAND_SZ, RRF_RT_REG_SZ,
    };
    use windows::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationProcessorCore, RelationProcessorPackage,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };
    use windows::Win32::System::Threading::{
        GetExitCodeProcess, OpenProcess, QueryFullProcessImageNameW, TerminateProcess,
        WaitForSingleObject, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
        PROCESS_TERMINATE,
    };
    use windows::Win32::UI::Shell::Common::COMDLG_FILTERSPEC;
    use windows::Win32::UI::Shell::{
        FOLDERID_Documents, FOLDERID_LocalAppData, FOLDERID_RoamingAppData, FileOpenDialog,
        FileSaveDialog, IFileOpenDialog, IFileSaveDialog, SHGetKnownFolderPath, ShellExecuteExW,
        FOS_FORCEFILESYSTEM, FOS_OVERWRITEPROMPT, FOS_PATHMUSTEXIST, FOS_PICKFOLDERS,
        KF_FLAG_DEFAULT, SEE_MASK_NOASYNC, SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW,
        SIGDN_FILESYSPATH,
    };
    use windows::Win32::UI::WindowsAndMessaging::SW_HIDE;

    const DISPLAY_CLASS_GUID: &str = "{4d36e968-e325-11ce-bfc1-08002be10318}";
    const IOCTL_STORAGE_QUERY_PROPERTY: u32 = 0x002D_1400;
    const BUS_TYPE_NVME: u8 = 17;
    const HRESULT_CANCELLED: u32 = 0x8007_04C7;
    const CANCELLED_CODE: i32 = 1223;
    const NOT_STARTED_CODE: i32 = 1224;

    fn wide(s: &str) -> Vec<u16> {
        OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
    }

    fn from_wide_nul(buf: &[u16]) -> String {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        OsString::from_wide(&buf[..len]).to_string_lossy().into_owned()
    }

    unsafe fn pwstr_to_string_and_free(ptr: PWSTR) -> Option<String> {
        if ptr.is_null() {
            return None;
        }
        let s = ptr.to_string().ok();
        CoTaskMemFree(Some(ptr.0 as *const c_void));
        s
    }

    struct ComGuard(bool);
    impl ComGuard {
        fn init_sta() -> Self {
            let hr = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE) };
            Self(hr.is_ok())
        }
    }
    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.0 {
                unsafe { CoUninitialize() };
            }
        }
    }

    fn known_folder_path(id: &GUID) -> Option<String> {
        unsafe {
            let ptr = SHGetKnownFolderPath(id, KF_FLAG_DEFAULT, None).ok()?;
            let s = pwstr_to_string_and_free(ptr)?;
            let trimmed = s.trim().to_string();
            if trimmed.is_empty() { None } else { Some(trimmed) }
        }
    }

    pub fn known_folders() -> KnownFolders {
        KnownFolders {
            documents: known_folder_path(&FOLDERID_Documents),
            app_data: known_folder_path(&FOLDERID_RoamingAppData),
            local_app_data: known_folder_path(&FOLDERID_LocalAppData),
        }
    }

    pub fn codepages() -> (u32, u32) {
        unsafe { (GetOEMCP(), GetACP()) }
    }

    fn decode_with_cp(cp: u32, bytes: &[u8]) -> String {
        if bytes.is_empty() {
            return String::new();
        }
        unsafe {
            let needed = MultiByteToWideChar(cp, MULTI_BYTE_TO_WIDE_CHAR_FLAGS(0), bytes, None);
            if needed <= 0 {
                return String::from_utf8_lossy(bytes).into_owned();
            }
            let mut out = vec![0u16; needed as usize];
            let written = MultiByteToWideChar(cp, MULTI_BYTE_TO_WIDE_CHAR_FLAGS(0), bytes, Some(&mut out));
            if written <= 0 {
                return String::from_utf8_lossy(bytes).into_owned();
            }
            OsString::from_wide(&out[..written as usize]).to_string_lossy().into_owned()
        }
    }

    pub fn decode_codepage(bytes: &[u8]) -> serde_json::Value {
        let (oem_cp, acp) = codepages();
        serde_json::json!({
            "ok": true,
            "oemCp": oem_cp,
            "acp": acp,
            "oemText": decode_with_cp(oem_cp, bytes),
            "acpText": decode_with_cp(acp, bytes),
        })
    }

    pub fn pick_folder(prompt: &str, owner_hwnd: isize) -> Result<Option<String>, String> {
        let prompt = prompt.to_string();
        let handle = std::thread::spawn(move || -> Result<Option<String>, String> {
            let _com = ComGuard::init_sta();
            unsafe {
                let dialog: IFileOpenDialog =
                    CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)
                        .map_err(|e| format!("Could not create folder dialog: {e}"))?;
                let opts = dialog.GetOptions().unwrap_or_default();
                dialog
                    .SetOptions(opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST)
                    .map_err(|e| format!("Could not configure folder dialog: {e}"))?;
                if !prompt.trim().is_empty() {
                    let title = wide(prompt.trim());
                    let _ = dialog.SetTitle(PCWSTR(title.as_ptr()));
                }
                let owner = if owner_hwnd != 0 {
                    Some(HWND(owner_hwnd as *mut c_void))
                } else {
                    None
                };
                match dialog.Show(owner) {
                    Ok(()) => {
                        let item = dialog
                            .GetResult()
                            .map_err(|e| format!("Could not read selected folder: {e}"))?;
                        let ptr = item
                            .GetDisplayName(SIGDN_FILESYSPATH)
                            .map_err(|e| format!("Could not read folder path: {e}"))?;
                        Ok(pwstr_to_string_and_free(ptr))
                    }
                    Err(e) if e.code().0 as u32 == HRESULT_CANCELLED => Ok(None),
                    Err(e) => Err(format!("The folder window could not open: {e}")),
                }
            }
        });
        handle.join().unwrap_or_else(|_| Err("The folder dialog thread failed.".to_string()))
    }

    pub fn save_file(title: &str, filename: &str, owner_hwnd: isize) -> Result<Option<String>, String> {
        let title = title.to_string();
        let filename = filename.to_string();
        let handle = std::thread::spawn(move || -> Result<Option<String>, String> {
            let _com = ComGuard::init_sta();
            unsafe {
                let dialog: IFileSaveDialog =
                    CoCreateInstance(&FileSaveDialog, None, CLSCTX_INPROC_SERVER)
                        .map_err(|e| format!("Could not create save dialog: {e}"))?;
                let opts = dialog.GetOptions().unwrap_or_default();
                dialog
                    .SetOptions(opts | FOS_OVERWRITEPROMPT | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST)
                    .map_err(|e| format!("Could not configure save dialog: {e}"))?;
                if !title.trim().is_empty() {
                    let wtitle = wide(title.trim());
                    let _ = dialog.SetTitle(PCWSTR(wtitle.as_ptr()));
                }
                if !filename.trim().is_empty() {
                    let wname = wide(filename.trim());
                    let _ = dialog.SetFileName(PCWSTR(wname.as_ptr()));
                }
                let ext = wide("png");
                let _ = dialog.SetDefaultExtension(PCWSTR(ext.as_ptr()));
                let filter_name = wide("PNG image (*.png)");
                let filter_spec = wide("*.png");
                let specs = [COMDLG_FILTERSPEC {
                    pszName: PCWSTR(filter_name.as_ptr()),
                    pszSpec: PCWSTR(filter_spec.as_ptr()),
                }];
                let _ = dialog.SetFileTypes(&specs);
                let owner = if owner_hwnd != 0 {
                    Some(HWND(owner_hwnd as *mut c_void))
                } else {
                    None
                };
                match dialog.Show(owner) {
                    Ok(()) => {
                        let item = dialog
                            .GetResult()
                            .map_err(|e| format!("Could not read save location: {e}"))?;
                        let ptr = item
                            .GetDisplayName(SIGDN_FILESYSPATH)
                            .map_err(|e| format!("Could not read save path: {e}"))?;
                        Ok(pwstr_to_string_and_free(ptr))
                    }
                    Err(e) if e.code().0 as u32 == HRESULT_CANCELLED => Ok(None),
                    Err(e) => Err(format!("The save dialog could not open: {e}")),
                }
            }
        });
        handle.join().unwrap_or_else(|_| Err("The save dialog thread failed.".to_string()))
    }

    pub fn system_fonts() -> serde_json::Value {
        let mut set = BTreeSet::new();
        unsafe {
            if let Ok(factory) = DWriteCreateFactory::<IDWriteFactory>(DWRITE_FACTORY_TYPE_SHARED) {
                let mut collection = None;
                if factory.GetSystemFontCollection(&mut collection, false).is_ok() {
                    if let Some(collection) = collection {
                        let count = collection.GetFontFamilyCount();
                        let en_us = wide("en-us");
                        for i in 0..count {
                            let Ok(family) = collection.GetFontFamily(i) else { continue };
                            let Ok(names) = family.GetFamilyNames() else { continue };
                            let mut idx = 0u32;
                            let mut exists = windows_core::BOOL(0);
                            let _ = names.FindLocaleName(PCWSTR(en_us.as_ptr()), &mut idx, &mut exists);
                            let pick = if exists.as_bool() { idx } else { 0 };
                            if let Ok(len) = names.GetStringLength(pick) {
                                let mut buf = vec![0u16; len as usize + 1];
                                if names.GetString(pick, &mut buf).is_ok() {
                                    let name = from_wide_nul(&buf).trim().to_string();
                                    if !name.is_empty() {
                                        set.insert(name);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let fonts: Vec<String> = set.into_iter().collect();
        serde_json::json!({ "ok": true, "fonts": fonts, "available": !fonts.is_empty() })
    }

    fn read_hklm_str(subkey: &str, value: &str) -> Option<String> {
        let sk = wide(subkey);
        let vn = wide(value);
        let mut bytes: u32 = 0;
        let flags = RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ;
        let rc = unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                PCWSTR(sk.as_ptr()),
                PCWSTR(vn.as_ptr()),
                flags,
                None,
                None,
                Some(&mut bytes),
            )
        };
        if rc.is_err() || bytes < 2 {
            return None;
        }
        let mut buf = vec![0u16; (bytes as usize + 1) / 2];
        let rc2 = unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                PCWSTR(sk.as_ptr()),
                PCWSTR(vn.as_ptr()),
                flags,
                None,
                Some(buf.as_mut_ptr() as *mut c_void),
                Some(&mut bytes),
            )
        };
        if rc2.is_err() {
            return None;
        }
        let s = from_wide_nul(&buf).trim().to_string();
        if s.is_empty() { None } else { Some(s) }
    }

    fn read_hklm_u32(subkey: &str, value: &str) -> Option<u32> {
        let sk = wide(subkey);
        let vn = wide(value);
        let mut out: u32 = 0;
        let mut bytes: u32 = std::mem::size_of::<u32>() as u32;
        let rc = unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                PCWSTR(sk.as_ptr()),
                PCWSTR(vn.as_ptr()),
                RRF_RT_REG_DWORD,
                None,
                Some(&mut out as *mut u32 as *mut c_void),
                Some(&mut bytes),
            )
        };
        if rc.is_ok() { Some(out) } else { None }
    }

    fn query_logical_proc_info(rel: windows::Win32::System::SystemInformation::LOGICAL_PROCESSOR_RELATIONSHIP) -> Vec<u8> {
        let mut len: u32 = 0;
        unsafe {
            let _ = GetLogicalProcessorInformationEx(rel, None, &mut len);
        }
        if len == 0 {
            return Vec::new();
        }
        let mut buf = vec![0u8; len as usize];
        let ok = unsafe {
            GetLogicalProcessorInformationEx(
                rel,
                Some(buf.as_mut_ptr() as *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX),
                &mut len,
            )
            .is_ok()
        };
        if ok {
            buf.truncate(len as usize);
            buf
        } else {
            Vec::new()
        }
    }

    fn detect_processors() -> Vec<serde_json::Value> {
        let name = read_hklm_str(
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            "ProcessorNameString",
        )
        .unwrap_or_else(|| "Unknown processor".to_string());
        let mhz = read_hklm_u32(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "~MHz").unwrap_or(0);
        let ghz = ((mhz as f64 / 1000.0) * 100.0).round() / 100.0;

        let pkg_buf = query_logical_proc_info(RelationProcessorPackage);
        let core_buf = query_logical_proc_info(RelationProcessorCore);

        let mut packages: Vec<Vec<(u16, usize)>> = Vec::new();
        let mut off = 0usize;
        // SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX is variable-sized; its union size can exceed an entry's `Size` (48 bytes for 1 group).
        const MIN_PROC_ENTRY_SIZE: usize = 8 + 24 + std::mem::size_of::<windows::Win32::System::SystemInformation::GROUP_AFFINITY>();
        while off + 8 <= pkg_buf.len() {
            let sz = u32::from_le_bytes([pkg_buf[off + 4], pkg_buf[off + 5], pkg_buf[off + 6], pkg_buf[off + 7]]) as usize;
            if sz < MIN_PROC_ENTRY_SIZE || off + sz > pkg_buf.len() {
                break;
            }
            let info = unsafe { &*(pkg_buf.as_ptr().add(off) as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) };
            let proc = unsafe { &info.Anonymous.Processor };
            let gcount = proc.GroupCount as usize;
            let masks_ptr = proc.GroupMask.as_ptr();
            let mut masks = Vec::with_capacity(gcount);
            for i in 0..gcount {
                let gm = unsafe { *masks_ptr.add(i) };
                masks.push((gm.Group, gm.Mask));
            }
            packages.push(masks);
            off += sz;
        }

        let mut cores_per_pkg = vec![0usize; packages.len()];
        let mut off = 0usize;
        while off + 8 <= core_buf.len() {
            let sz = u32::from_le_bytes([core_buf[off + 4], core_buf[off + 5], core_buf[off + 6], core_buf[off + 7]]) as usize;
            if sz < MIN_PROC_ENTRY_SIZE || off + sz > core_buf.len() {
                break;
            }
            let info = unsafe { &*(core_buf.as_ptr().add(off) as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) };
            let proc = unsafe { &info.Anonymous.Processor };
            if proc.GroupCount > 0 {
                let gm = proc.GroupMask[0];
                for (pkg_idx, pkg_masks) in packages.iter().enumerate() {
                    if pkg_masks.iter().any(|&(g, m)| g == gm.Group && (m & gm.Mask) != 0) {
                        cores_per_pkg[pkg_idx] += 1;
                        break;
                    }
                }
            }
            off += sz;
        }

        let mut out = Vec::new();
        for (idx, masks) in packages.iter().enumerate() {
            let mut threads = 0usize;
            let mut logical_ids: Vec<usize> = Vec::new();
            for &(group, mask) in masks {
                threads += mask.count_ones() as usize;
                if group == 0 {
                    for bit in 0..usize::BITS as usize {
                        if (mask & (1usize << bit)) != 0 {
                            logical_ids.push(bit);
                        }
                    }
                }
            }
            let cores = cores_per_pkg[idx].max(1);
            let threads = threads.max(cores);
            let mut obj = serde_json::json!({
                "id": format!("CPU{idx}"),
                "socket": idx.to_string(),
                "model": name,
                "cores": cores,
                "threads": threads,
                "arch": std::env::consts::ARCH,
                "ghz": ghz,
            });
            if !logical_ids.is_empty() && masks.iter().all(|&(g, _)| g == 0) {
                obj["logicalIds"] = serde_json::json!(logical_ids);
            }
            out.push(obj);
        }
        out
    }

    fn devnode_string_prop(devinst: u32, key: &DEVPROPKEY) -> Option<String> {
        let mut prop_type = DEVPROPTYPE(0);
        let mut bytes: u32 = 0;
        let _ = unsafe { CM_Get_DevNode_PropertyW(devinst, key, &mut prop_type, None, &mut bytes, 0) };
        if bytes < 2 {
            return None;
        }
        let mut buf = vec![0u8; bytes as usize];
        let cr = unsafe {
            CM_Get_DevNode_PropertyW(
                devinst,
                key,
                &mut prop_type,
                Some(buf.as_mut_ptr()),
                &mut bytes,
                0,
            )
        };
        if cr != CR_SUCCESS {
            return None;
        }
        let wides: Vec<u16> = buf
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let s = from_wide_nul(&wides).trim().to_string();
        if s.is_empty() { None } else { Some(s) }
    }

    fn present_display_devices() -> Vec<(String, String)> {
        let guid = wide(DISPLAY_CLASS_GUID);
        let flags = CM_GETIDLIST_FILTER_CLASS | CM_GETIDLIST_FILTER_PRESENT;
        let mut len: u32 = 0;
        let cr = unsafe { CM_Get_Device_ID_List_SizeW(&mut len, PCWSTR(guid.as_ptr()), flags) };
        if cr != CR_SUCCESS || len <= 1 {
            return Vec::new();
        }
        let mut buf = vec![0u16; len as usize];
        let cr2 = unsafe { CM_Get_Device_ID_ListW(PCWSTR(guid.as_ptr()), &mut buf, flags) };
        if cr2 != CR_SUCCESS {
            return Vec::new();
        }
        let mut out = Vec::new();
        for slice in buf.split(|&c| c == 0) {
            if slice.is_empty() {
                continue;
            }
            let pnp = OsString::from_wide(slice).to_string_lossy().into_owned();
            let wpnp = wide(&pnp);
            let mut devinst = 0u32;
            let name = if unsafe {
                CM_Locate_DevNodeW(&mut devinst, PCWSTR(wpnp.as_ptr()), CM_LOCATE_DEVNODE_NORMAL)
            } == CR_SUCCESS
            {
                devnode_string_prop(devinst, &DEVPKEY_Device_FriendlyName)
                    .or_else(|| devnode_string_prop(devinst, &DEVPKEY_Device_DeviceDesc))
                    .unwrap_or_default()
            } else {
                String::new()
            };
            out.push((name, pnp));
        }
        out
    }

    pub fn present_display_vendors() -> Vec<String> {
        let mut vendors = BTreeSet::new();
        for (_, pnp) in present_display_devices() {
            if let Some(v) = pci_vendor_from_pnp(&pnp) {
                vendors.insert(v);
            }
        }
        vendors.into_iter().collect()
    }

    fn dxgi_adapters() -> Vec<serde_json::Value> {
        let mut out = Vec::new();
        unsafe {
            let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else {
                return out;
            };
            let mut idx = 0u32;
            while let Ok(adapter) = factory.EnumAdapters1(idx) {
                idx += 1;
                if let Ok(desc) = adapter.GetDesc1() {
                    let description = from_wide_nul(&desc.Description).trim().to_string();
                    let luid_u64 = ((desc.AdapterLuid.HighPart as u32 as u64) << 32)
                        | (desc.AdapterLuid.LowPart as u64);
                    let software = (desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32)) != 0;
                    out.push(serde_json::json!({
                        "Description": description,
                        "VendorId": desc.VendorId.to_string(),
                        "Luid": luid_u64.to_string(),
                        "Dedicated": desc.DedicatedVideoMemory.to_string(),
                        "Software": if software { "1" } else { "0" },
                    }));
                }
            }
        }
        out
    }

    pub fn hardware_info() -> serde_json::Value {
        let processors = detect_processors();
        let devices = present_display_devices();
        let mut vendors = BTreeSet::new();
        let mut controllers = Vec::new();
        for (name, pnp) in devices {
            if let Some(v) = pci_vendor_from_pnp(&pnp) {
                vendors.insert(v);
            }
            if !name.is_empty() {
                controllers.push(serde_json::json!({ "Name": name, "PNPDeviceID": pnp }));
            }
        }
        let dx = dxgi_adapters();
        serde_json::json!({
            "ok": true,
            "processors": processors,
            "videoControllers": controllers,
            "dxAdapters": dx,
            "presentVendors": vendors.into_iter().collect::<Vec<_>>(),
        })
    }

    // ---- D3DKMT temperature (gdi32.dll) ----
    #[repr(C)]
    struct D3dkmtOpenAdapterFromLuid {
        luid_low: u32,
        luid_high: i32,
        adapter_handle: u32,
    }
    #[repr(C)]
    struct D3dkmtQueryAdapterInfo {
        adapter_handle: u32,
        query_type: i32,
        private_driver_data: *mut c_void,
        private_driver_data_size: u32,
    }
    #[link(name = "gdi32")]
    extern "system" {
        fn D3DKMTOpenAdapterFromLuid(data: *mut D3dkmtOpenAdapterFromLuid) -> i32;
        fn D3DKMTCloseAdapter(handle: *const u32) -> i32;
        fn D3DKMTQueryAdapterInfo(info: *mut D3dkmtQueryAdapterInfo) -> i32;
    }

    fn d3dkmt_temperature_c(high: i32, low: u32) -> Option<i32> {
        let mut open = D3dkmtOpenAdapterFromLuid {
            luid_low: low,
            luid_high: high,
            adapter_handle: 0,
        };
        if unsafe { D3DKMTOpenAdapterFromLuid(&mut open) } != 0 || open.adapter_handle == 0 {
            return None;
        }
        let mut buf = [0u8; 64];
        let mut q = D3dkmtQueryAdapterInfo {
            adapter_handle: open.adapter_handle,
            query_type: 62, // KMTQAITYPE_ADAPTERPERFDATA
            private_driver_data: buf.as_mut_ptr() as *mut c_void,
            private_driver_data_size: buf.len() as u32,
        };
        let status = unsafe { D3DKMTQueryAdapterInfo(&mut q) };
        let h = open.adapter_handle;
        unsafe { D3DKMTCloseAdapter(&h) };
        if status != 0 {
            return None;
        }
        let deci = i32::from_le_bytes([buf[56], buf[57], buf[58], buf[59]]);
        let c = (deci as f64) / 10.0;
        if c > 0.0 && c <= 150.0 {
            Some(c.round() as i32)
        } else {
            None
        }
    }

    // ---- PDH GPU & Disk telemetry ----
    struct GpuPdhState {
        query: PDH_HQUERY,
        eng_counter: PDH_HCOUNTER,
        mem_counter: PDH_HCOUNTER,
        primed: bool,
    }
    unsafe impl Send for GpuPdhState {}

    static GPU_PDH: OnceLock<Mutex<Option<GpuPdhState>>> = OnceLock::new();

    fn init_gpu_pdh() -> Option<GpuPdhState> {
        unsafe {
            let mut query = PDH_HQUERY::default();
            if PdhOpenQueryW(PCWSTR::null(), 0, &mut query) != 0 {
                return None;
            }
            let eng_path = wide(r"\GPU Engine(*)\Utilization Percentage");
            let mem_path = wide(r"\GPU Adapter Memory(*)\Dedicated Usage");
            let mut eng_counter = PDH_HCOUNTER::default();
            let mut mem_counter = PDH_HCOUNTER::default();
            if PdhAddEnglishCounterW(query, PCWSTR(eng_path.as_ptr()), 0, &mut eng_counter) != 0
                || PdhAddEnglishCounterW(query, PCWSTR(mem_path.as_ptr()), 0, &mut mem_counter) != 0
            {
                return None;
            }
            let _ = PdhCollectQueryData(query);
            Some(GpuPdhState {
                query,
                eng_counter,
                mem_counter,
                primed: false,
            })
        }
    }

    unsafe fn pdh_formatted_array(counter: PDH_HCOUNTER, format: PDH_FMT) -> Vec<(String, f64, i64)> {
        let mut buf_size = 0u32;
        let mut count = 0u32;
        let status = PdhGetFormattedCounterArrayW(counter, format, &mut buf_size, &mut count, None);
        if status != PDH_MORE_DATA || buf_size == 0 {
            return Vec::new();
        }
        let mut raw = vec![0u8; buf_size as usize];
        let items_ptr = raw.as_mut_ptr() as *mut PDH_FMT_COUNTERVALUE_ITEM_W;
        let status2 = PdhGetFormattedCounterArrayW(
            counter,
            format,
            &mut buf_size,
            &mut count,
            Some(items_ptr),
        );
        if status2 != 0 {
            return Vec::new();
        }
        let slice = std::slice::from_raw_parts(items_ptr, count as usize);
        let mut out = Vec::with_capacity(count as usize);
        for item in slice {
            if item.FmtValue.CStatus != 0 || item.szName.is_null() {
                continue;
            }
            if let Ok(name) = item.szName.to_string() {
                let dval = if format == PDH_FMT_DOUBLE {
                    item.FmtValue.Anonymous.doubleValue
                } else {
                    0.0
                };
                let lval = if format == PDH_FMT_LARGE {
                    item.FmtValue.Anonymous.largeValue
                } else {
                    0
                };
                out.push((name, dval, lval));
            }
        }
        out
    }

    pub fn gpu_telemetry() -> serde_json::Value {
        let lock = GPU_PDH.get_or_init(|| Mutex::new(init_gpu_pdh()));
        let Ok(mut guard) = lock.lock() else {
            return serde_json::json!({ "ok": false, "gpus": [] });
        };
        if guard.is_none() {
            *guard = init_gpu_pdh();
        }
        let Some(state) = guard.as_mut() else {
            return serde_json::json!({ "ok": false, "gpus": [] });
        };
        if !state.primed {
            std::thread::sleep(Duration::from_millis(50));
            state.primed = true;
        }
        if unsafe { PdhCollectQueryData(state.query) } != 0 {
            return serde_json::json!({ "ok": false, "gpus": [] });
        }
        let eng_items = unsafe { pdh_formatted_array(state.eng_counter, PDH_FMT_DOUBLE) };
        let mem_items = unsafe { pdh_formatted_array(state.mem_counter, PDH_FMT_LARGE) };

        let mut by_luid_type: BTreeMap<(String, String), f64> = BTreeMap::new();
        for (name, val, _) in eng_items {
            if let Some((luid, et)) = parse_gpu_engine_instance(&name) {
                if val.is_finite() && val >= 0.0 {
                    *by_luid_type.entry((luid, et)).or_insert(0.0) += val;
                }
            }
        }
        let mut best_util: BTreeMap<String, f64> = BTreeMap::new();
        for ((luid, _), total) in by_luid_type {
            let entry = best_util.entry(luid).or_insert(0.0);
            if total > *entry {
                *entry = total;
            }
        }

        let mut gpus = Vec::new();
        for (name, _, bytes) in mem_items {
            let Some(luid) = parse_gpu_luid(&name) else { continue };
            let util = best_util.get(&luid).copied().unwrap_or(0.0).clamp(0.0, 100.0).round();
            let used_gb = (bytes.max(0) as f64) / 1_073_741_824.0;
            let temp = parse_luid_parts(&luid).and_then(|(h, l)| d3dkmt_temperature_c(h, l));
            gpus.push(serde_json::json!({
                "luid": luid,
                "utilizationPct": util,
                "memoryUsedGb": used_gb,
                "temperatureC": temp,
            }));
        }
        serde_json::json!({ "ok": true, "gpus": gpus })
    }

    struct DiskPdhState {
        query: PDH_HQUERY,
        read_counter: PDH_HCOUNTER,
        write_counter: PDH_HCOUNTER,
    }
    unsafe impl Send for DiskPdhState {}

    static DISK_PDH: OnceLock<Mutex<Option<DiskPdhState>>> = OnceLock::new();

    fn init_disk_pdh() -> Option<DiskPdhState> {
        unsafe {
            let mut query = PDH_HQUERY::default();
            if PdhOpenQueryW(PCWSTR::null(), 0, &mut query) != 0 {
                return None;
            }
            let r_path = wide(r"\PhysicalDisk(_Total)\Disk Read Bytes/sec");
            let w_path = wide(r"\PhysicalDisk(_Total)\Disk Write Bytes/sec");
            let mut read_counter = PDH_HCOUNTER::default();
            let mut write_counter = PDH_HCOUNTER::default();
            if PdhAddEnglishCounterW(query, PCWSTR(r_path.as_ptr()), 0, &mut read_counter) != 0
                || PdhAddEnglishCounterW(query, PCWSTR(w_path.as_ptr()), 0, &mut write_counter) != 0
            {
                return None;
            }
            Some(DiskPdhState {
                query,
                read_counter,
                write_counter,
            })
        }
    }

    pub fn disk_counters() -> serde_json::Value {
        let lock = DISK_PDH.get_or_init(|| Mutex::new(init_disk_pdh()));
        let Ok(mut guard) = lock.lock() else {
            return serde_json::json!({ "ok": false });
        };
        if guard.is_none() {
            *guard = init_disk_pdh();
        }
        let Some(state) = guard.as_mut() else {
            return serde_json::json!({ "ok": false });
        };
        if unsafe { PdhCollectQueryData(state.query) } != 0 {
            return serde_json::json!({ "ok": false });
        }
        let mut r_raw = PDH_RAW_COUNTER::default();
        let mut w_raw = PDH_RAW_COUNTER::default();
        let r_ok = unsafe { PdhGetRawCounterValue(state.read_counter, None, &mut r_raw) } == 0
            && r_raw.CStatus == 0;
        let w_ok = unsafe { PdhGetRawCounterValue(state.write_counter, None, &mut w_raw) } == 0
            && w_raw.CStatus == 0;
        if !r_ok || !w_ok {
            return serde_json::json!({ "ok": false });
        }
        let at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        serde_json::json!({
            "ok": true,
            "read": r_raw.FirstValue.max(0) as u64,
            "write": w_raw.FirstValue.max(0) as u64,
            "at": at,
        })
    }

    pub fn drive_temp() -> serde_json::Value {
        let mut hottest: Option<i16> = None;
        for n in 0..16u32 {
            let path = wide(&format!(r"\\.\PhysicalDrive{n}"));
            let Ok(handle) = (unsafe {
                CreateFileW(
                    PCWSTR(path.as_ptr()),
                    0,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    None,
                    OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL,
                    None,
                )
            }) else {
                continue;
            };
            if handle.is_invalid() {
                continue;
            }
            // Query StorageDeviceProperty (PropertyId = 0) FIRST so we only ever ask NVMe drives (#4661).
            let dev_query = [0u8; 12];
            let mut dev_out = [0u8; 512];
            let mut returned = 0u32;
            let is_nvme = unsafe {
                DeviceIoControl(
                    handle,
                    IOCTL_STORAGE_QUERY_PROPERTY,
                    Some(dev_query.as_ptr() as *const c_void),
                    dev_query.len() as u32,
                    Some(dev_out.as_mut_ptr() as *mut c_void),
                    dev_out.len() as u32,
                    Some(&mut returned),
                    None,
                )
                .is_ok()
            } && returned >= 29
                && dev_out[28] == BUS_TYPE_NVME;

            if is_nvme {
                let mut temp_query = [0u8; 12];
                temp_query[0] = 0x34; // StorageDeviceTemperatureProperty
                let mut temp_out = [0u8; 512];
                let mut temp_ret = 0u32;
                let ok = unsafe {
                    DeviceIoControl(
                        handle,
                        IOCTL_STORAGE_QUERY_PROPERTY,
                        Some(temp_query.as_ptr() as *const c_void),
                        temp_query.len() as u32,
                        Some(temp_out.as_mut_ptr() as *mut c_void),
                        temp_out.len() as u32,
                        Some(&mut temp_ret),
                        None,
                    )
                    .is_ok()
                };
                if ok && temp_ret >= 28 {
                    let count = u16::from_le_bytes([temp_out[12], temp_out[13]]);
                    if count >= 1 {
                        let temp = i16::from_le_bytes([temp_out[26], temp_out[27]]);
                        if temp > 0 && temp < 150 {
                            hottest = Some(hottest.map_or(temp, |cur| cur.max(temp)));
                        }
                    }
                }
            }
            let _ = unsafe { CloseHandle(handle) };
        }
        serde_json::json!({ "ok": true, "ssdTempC": hottest })
    }

    // ---- Process command-line inspection (NtQueryInformationProcess ProcessCommandLineInformation = 60) ----
    #[repr(C)]
    struct UnicodeString {
        length: u16,
        maximum_length: u16,
        buffer: *const u16,
    }
    #[link(name = "ntdll")]
    extern "system" {
        fn NtQueryInformationProcess(
            process_handle: HANDLE,
            process_information_class: u32,
            process_information: *mut c_void,
            process_information_length: u32,
            return_length: *mut u32,
        ) -> i32;
    }

    fn process_command_line(handle: HANDLE) -> String {
        const PROCESS_COMMAND_LINE_INFORMATION: u32 = 60;
        let mut needed: u32 = 0;
        unsafe {
            NtQueryInformationProcess(
                handle,
                PROCESS_COMMAND_LINE_INFORMATION,
                std::ptr::null_mut(),
                0,
                &mut needed,
            );
        }
        let size = (needed as usize).max(512).min(131_072);
        let mut buf = vec![0u8; size];
        let mut actual: u32 = 0;
        let status = unsafe {
            NtQueryInformationProcess(
                handle,
                PROCESS_COMMAND_LINE_INFORMATION,
                buf.as_mut_ptr() as *mut c_void,
                buf.len() as u32,
                &mut actual,
            )
        };
        if status < 0 || (actual as usize) < std::mem::size_of::<UnicodeString>() {
            return String::new();
        }
        let us = unsafe { &*(buf.as_ptr() as *const UnicodeString) };
        if us.buffer.is_null() || us.length == 0 {
            return String::new();
        }
        let base = buf.as_ptr() as usize;
        let ptr = us.buffer as usize;
        let byte_len = us.length as usize;
        if ptr < base || ptr + byte_len > base + buf.len() {
            return String::new();
        }
        let slice = unsafe { std::slice::from_raw_parts(us.buffer, byte_len / 2) };
        OsString::from_wide(slice).to_string_lossy().into_owned()
    }

    pub fn process_info(pid_filter: Option<u32>, name_filter: Option<&str>) -> serde_json::Value {
        let mut procs = Vec::new();
        let wanted_name = name_filter.map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty());

        if let Some(pid) = pid_filter {
            if let Ok(handle) = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) } {
                let cmd = process_command_line(handle);
                let mut img_buf = vec![0u16; MAX_PATH as usize * 4];
                let mut img_len = img_buf.len() as u32;
                let exe = if unsafe {
                    QueryFullProcessImageNameW(
                        handle,
                        PROCESS_NAME_WIN32,
                        PWSTR(img_buf.as_mut_ptr()),
                        &mut img_len,
                    )
                    .is_ok()
                } {
                    OsString::from_wide(&img_buf[..img_len as usize]).to_string_lossy().into_owned()
                } else {
                    String::new()
                };
                let name = PathBuf::from(&exe)
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let _ = unsafe { CloseHandle(handle) };
                if wanted_name.as_deref().map_or(true, |w| name.eq_ignore_ascii_case(w)) {
                    procs.push(serde_json::json!({ "pid": pid, "name": name, "command": cmd }));
                }
            }
            return serde_json::json!({ "ok": true, "procs": procs });
        }

        let Ok(snap) = (unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) }) else {
            return serde_json::json!({ "ok": false, "procs": [] });
        };
        let mut entry = PROCESSENTRY32W {
            dwSize: std::mem::size_of::<PROCESSENTRY32W>() as u32,
            ..Default::default()
        };
        if unsafe { Process32FirstW(snap, &mut entry).is_ok() } {
            loop {
                let exe_name = from_wide_nul(&entry.szExeFile);
                let matches = wanted_name
                    .as_deref()
                    .map_or(true, |w| exe_name.eq_ignore_ascii_case(w));
                if matches {
                    let pid = entry.th32ProcessID;
                    let cmd = if let Ok(handle) =
                        unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) }
                    {
                        let c = process_command_line(handle);
                        let _ = unsafe { CloseHandle(handle) };
                        c
                    } else {
                        String::new()
                    };
                    procs.push(serde_json::json!({ "pid": pid, "name": exe_name, "command": cmd }));
                }
                if unsafe { Process32NextW(snap, &mut entry).is_err() } {
                    break;
                }
            }
        }
        let _ = unsafe { CloseHandle(snap) };
        serde_json::json!({ "ok": true, "procs": procs })
    }

    fn preferred_elevated_powershell() -> PathBuf {
        if let Some(pf) = std::env::var_os("ProgramFiles") {
            let pwsh = PathBuf::from(pf).join("PowerShell").join("7").join("pwsh.exe");
            if pwsh.is_file() {
                return pwsh;
            }
        }
        let root = std::env::var_os("SystemRoot")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        root.join("System32")
            .join("WindowsPowerShell")
            .join("v1.0")
            .join("powershell.exe")
    }

    pub fn run_elevated(script_path: &str, timeout_ms: u64) -> serde_json::Value {
        if !is_allowed_admin_script(script_path, &std::env::temp_dir()) {
            return serde_json::json!({
                "ok": false,
                "code": NOT_STARTED_CODE,
                "timedOut": false,
                "stderr": "Refused: elevated script path is outside the temporary Strata admin folder.",
            });
        }
        let ps = preferred_elevated_powershell();
        let verb = wide("runas");
        let file = wide(&ps.to_string_lossy());
        let escaped_script = script_path.replace('"', "\"\"");
        let params_str = format!(
            "-NoProfile -NonInteractive -ExecutionPolicy RemoteSigned -File \"{escaped_script}\""
        );
        let params = wide(&params_str);

        let mut sei = SHELLEXECUTEINFOW {
            cbSize: std::mem::size_of::<SHELLEXECUTEINFOW>() as u32,
            fMask: SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC,
            lpVerb: PCWSTR(verb.as_ptr()),
            lpFile: PCWSTR(file.as_ptr()),
            lpParameters: PCWSTR(params.as_ptr()),
            nShow: SW_HIDE.0,
            ..Default::default()
        };

        let ok = unsafe { ShellExecuteExW(&mut sei).is_ok() };
        if !ok {
            let err = unsafe { GetLastError() };
            if err == ERROR_CANCELLED {
                return serde_json::json!({
                    "ok": true,
                    "code": CANCELLED_CODE,
                    "timedOut": false,
                    "stderr": "",
                });
            }
            return serde_json::json!({
                "ok": true,
                "code": NOT_STARTED_CODE,
                "timedOut": false,
                "stderr": format!("ShellExecuteExW failed (Windows error {})", err.0),
            });
        }

        let proc_handle = sei.hProcess;
        if proc_handle.is_invalid() {
            return serde_json::json!({
                "ok": true,
                "code": NOT_STARTED_CODE,
                "timedOut": false,
                "stderr": "Elevated process handle was not returned.",
            });
        }

        let wait_ms = timeout_ms.clamp(1_000, 300_000) as u32;
        let wait = unsafe { WaitForSingleObject(proc_handle, wait_ms) };
        let result = if wait == WAIT_TIMEOUT {
            serde_json::json!({ "ok": true, "code": serde_json::Value::Null, "timedOut": true, "stderr": "" })
        } else if wait == WAIT_OBJECT_0 {
            let mut exit_code: u32 = 1;
            let _ = unsafe { GetExitCodeProcess(proc_handle, &mut exit_code) };
            serde_json::json!({ "ok": true, "code": exit_code as i32, "timedOut": false, "stderr": "" })
        } else {
            serde_json::json!({ "ok": true, "code": NOT_STARTED_CODE, "timedOut": false, "stderr": "Waiting for elevated process failed." })
        };
        let _ = unsafe { CloseHandle(proc_handle) };
        result
    }

    pub fn stop_install_dir(dir: &str, self_pid: Option<u32>) -> usize {
        let Some(prefix) = normalized_dir_prefix(dir) else {
            return 0;
        };
        let my_pid = std::process::id();
        let Ok(snap) = (unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) }) else {
            return 0;
        };
        let mut entry = PROCESSENTRY32W {
            dwSize: std::mem::size_of::<PROCESSENTRY32W>() as u32,
            ..Default::default()
        };
        let mut killed_handles: Vec<HANDLE> = Vec::new();
        if unsafe { Process32FirstW(snap, &mut entry).is_ok() } {
            loop {
                let pid = entry.th32ProcessID;
                if pid > 4 && pid != my_pid && Some(pid) != self_pid {
                    if let Ok(handle) = unsafe {
                        OpenProcess(
                            PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE,
                            false,
                            pid,
                        )
                    } {
                        let mut img = vec![0u16; MAX_PATH as usize * 4];
                        let mut len = img.len() as u32;
                        let matched = if unsafe {
                            QueryFullProcessImageNameW(
                                handle,
                                PROCESS_NAME_WIN32,
                                PWSTR(img.as_mut_ptr()),
                                &mut len,
                            )
                            .is_ok()
                        } {
                            let path = OsString::from_wide(&img[..len as usize])
                                .to_string_lossy()
                                .replace('/', "\\")
                                .to_ascii_lowercase();
                            path.starts_with(&prefix)
                        } else {
                            false
                        };
                        if matched && unsafe { TerminateProcess(handle, 1).is_ok() } {
                            killed_handles.push(handle);
                        } else {
                            let _ = unsafe { CloseHandle(handle) };
                        }
                    }
                }
                if unsafe { Process32NextW(snap, &mut entry).is_err() } {
                    break;
                }
            }
        }
        let _ = unsafe { CloseHandle(snap) };
        let count = killed_handles.len();
        if count > 0 {
            let deadline = std::time::Instant::now() + Duration::from_millis(1500);
            for h in killed_handles {
                let rem = deadline.saturating_duration_since(std::time::Instant::now());
                if !rem.is_zero() {
                    let _ = unsafe { WaitForSingleObject(h, rem.as_millis() as u32) };
                }
                let _ = unsafe { CloseHandle(h) };
            }
        }
        count
    }
}

#[cfg(not(windows))]
mod imp {
    use super::*;

    pub fn known_folders() -> KnownFolders {
        KnownFolders::default()
    }
    pub fn codepages() -> (u32, u32) {
        (65001, 65001)
    }
    pub fn present_display_vendors() -> Vec<String> {
        Vec::new()
    }
    pub fn pick_folder(_prompt: &str, _owner_hwnd: isize) -> Result<Option<String>, String> {
        Err("Win32 folder dialog is only available on Windows.".to_string())
    }
    pub fn save_file(_title: &str, _filename: &str, _owner_hwnd: isize) -> Result<Option<String>, String> {
        Err("Win32 save dialog is only available on Windows.".to_string())
    }
    pub fn gpu_telemetry() -> serde_json::Value {
        serde_json::json!({ "ok": false, "gpus": [] })
    }
    pub fn drive_temp() -> serde_json::Value {
        serde_json::json!({ "ok": false, "ssdTempC": serde_json::Value::Null })
    }
    pub fn disk_counters() -> serde_json::Value {
        serde_json::json!({ "ok": false })
    }
    pub fn hardware_info() -> serde_json::Value {
        serde_json::json!({ "ok": false, "processors": [], "videoControllers": [], "dxAdapters": [], "presentVendors": [] })
    }
    pub fn system_fonts() -> serde_json::Value {
        serde_json::json!({ "ok": false, "fonts": [], "available": false })
    }
    pub fn process_info(_pid: Option<u32>, _name: Option<&str>) -> serde_json::Value {
        serde_json::json!({ "ok": false, "procs": [] })
    }
    pub fn decode_codepage(bytes: &[u8]) -> serde_json::Value {
        let text = String::from_utf8_lossy(bytes).into_owned();
        serde_json::json!({ "ok": true, "oemCp": 65001, "acp": 65001, "oemText": text, "acpText": text })
    }
    pub fn run_elevated(_script_path: &str, _timeout_ms: u64) -> serde_json::Value {
        serde_json::json!({ "ok": false, "code": 1224, "timedOut": false, "stderr": "Windows only" })
    }
    pub fn stop_install_dir(_dir: &str, _self_pid: Option<u32>) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_instance_and_luid_parsers_work() {
        assert_eq!(
            parse_gpu_engine_instance("pid_42_luid_0x00000000_0x00016102_phys_0_eng_0_engtype_3D"),
            Some(("luid_0x00000000_0x00016102".into(), "3d".into()))
        );
        assert_eq!(
            parse_gpu_luid("luid_0x00000000_0x00016102_phys_0"),
            Some("luid_0x00000000_0x00016102".into())
        );
        assert_eq!(parse_luid_parts("luid_0x00000000_0x00016102"), Some((0, 0x16102)));
        assert_eq!(pci_vendor_from_pnp(r"PCI\VEN_10DE&DEV_2F04&SUBSYS_41A91458"), Some("10de".into()));
        assert_eq!(pci_vendor_from_pnp(r"PCI\VEN_1002&DEV_164E"), Some("1002".into()));
        assert_eq!(normalized_dir_prefix(r"\\?\C:\Apps\Strata\"), Some(r"c:\apps\strata\".into()));
    }

    #[test]
    fn allowed_admin_script_rejects_outside_temp_admin_folder() {
        let tmp = std::env::temp_dir();
        let good_dir = tmp.join(format!("strata-admin-unit-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&good_dir);
        let good = good_dir.join("command.ps1");
        let _ = std::fs::write(&good, "Write-Output ok");
        assert!(is_allowed_admin_script(&good.to_string_lossy(), &tmp));
        assert!(!is_allowed_admin_script(&good_dir.join("other.ps1").to_string_lossy(), &tmp));
        assert!(!is_allowed_admin_script(r"C:\Windows\System32\cmd.exe", &tmp));
        let _ = std::fs::remove_dir_all(&good_dir);
    }

    #[cfg(windows)]
    #[test]
    fn native_win32_probes_succeed_without_powershell() {
        let kf = known_folders();
        assert!(kf.documents.is_some(), "Documents known folder should resolve");
        assert!(kf.app_data.is_some(), "AppData known folder should resolve");
        assert!(kf.local_app_data.is_some(), "LocalAppData known folder should resolve");

        let (oem, acp) = codepages();
        assert!(oem > 0 && acp > 0);
        let decoded = decode_codepage(b"hello");
        assert_eq!(decoded["oemText"], "hello");
        assert_eq!(decoded["acpText"], "hello");

        let fonts = system_fonts();
        assert_eq!(fonts["ok"], true);
        assert!(fonts["fonts"].as_array().map_or(0, Vec::len) > 0);

        let hw = hardware_info();
        assert_eq!(hw["ok"], true);
        assert!(hw["processors"].as_array().map_or(0, Vec::len) > 0);
        assert!(hw["dxAdapters"].as_array().map_or(0, Vec::len) > 0);

        let me = process_info(Some(std::process::id()), None);
        assert_eq!(me["ok"], true);
        let procs = me["procs"].as_array().unwrap();
        assert_eq!(procs.len(), 1);
        assert_eq!(procs[0]["pid"], std::process::id());
        assert!(!procs[0]["command"].as_str().unwrap_or("").is_empty());

        let disk = disk_counters();
        assert_eq!(disk["ok"], true);
        assert!(disk["at"].as_u64().unwrap_or(0) > 0);

        let gpu = gpu_telemetry();
        assert_eq!(gpu["ok"], true);
    }
}
