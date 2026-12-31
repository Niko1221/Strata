//! Strata Desktop — Tauri shell.
//!
//! The shell is a *carrier*, not an owner. It does exactly three things:
//!
//!   1. finds its bundled resources (the private Node runtime, the App Host, the built UI) and
//!      starts the App Host on a free loopback port;
//!   2. opens one webview window on the host's own origin, so the renderer and the API share an
//!      origin exactly as the browser build does and the supplied UI's relative `/api/...` calls
//!      keep working with no rewrite;
//!   3. stops the host when the app exits, and sees to it that nothing the app started outlives it.
//!
//! One app instance runs at a time (the single-instance plugin): a second launch focuses the window that is
//! already open and starts nothing, so two apps never fight over the `app-N` engine slots. One app can still run
//! several engines (one per GPU, say): the host gives each its own `app-N` profile under Strata Control.
//!
//! Closing ends the engines this app started, on every path:
//!   - a normal exit and the window's X: the host is asked to stop them through Control (drained, then ended), with a
//!     deadline after which the host is ended;
//!   - the shell is killed, crashes, or the user logs off: on Windows the shell owns a kill-on-close Job Object that
//!     contains the host, Control, the owner host, the server and the engine, so they end with it; everywhere the host
//!     watches its parent and each engine's owner is told to follow the host (`--die-with-pid`).
//! Engines the Terminal started are not in any of this and are left alone.
//!
//! Ownership stays where the architecture puts it. The App Host owns the local client API and the
//! engine lifecycle; Strata Control owns components, models, profiles and jobs; DeepSeek Harness
//! owns the agent loop and durable sessions. There is deliberately no second supervisor, no
//! conversation store and no agent loop in this file.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
#[cfg(not(target_os = "linux"))]
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tauri::{Manager, WebviewUrl, WebviewWindowBuilder};

mod updater;
mod tray;
mod update_recovery;
mod desktoplog;
mod identity;
mod recovery;
mod shell;
mod win32_bridge;
// Plain std, built on every platform so its decisions are tested everywhere; only the Linux window process uses it.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod fontguard;
// Linux AppImage: absolute paths in the image-loader and input-method module caches (#8031).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod modulecache;
// The same for the DMA-BUF renderer choice (#5417).
mod renderer_choice;
#[cfg(target_os = "linux")]
mod supervisor;

/// Opens a separate, ordinary operating-system window for one helper. The page
/// owns the data; the shell only gives it a movable native surface on the same
/// trusted loopback origin as the main window.
fn open_helper_window(app: &tauri::AppHandle, port: u16, session_id: &str, helper_id: &str, name: &str) -> Result<(), String> {
    let valid_id = |id: &str| !id.is_empty() && id.len() <= 160 &&
        id.bytes().all(|c| c.is_ascii_alphanumeric() || b"_-.:@".contains(&c));
    if !valid_id(session_id) || !valid_id(helper_id) {
        return Err("The helper window identifier is not valid.".to_string());
    }
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    (session_id, helper_id).hash(&mut hasher);
    let label = format!("helper-{:016x}", hasher.finish());
    if let Some(window) = app.get_webview_window(&label) {
        let _ = window.unminimize(); let _ = window.show(); let _ = window.set_focus();
        return Ok(());
    }
    let title = if name.trim().is_empty() { "Strata helper" } else { name.trim() };
    let mut url: tauri::Url = format!("http://127.0.0.1:{port}/").parse().map_err(|_| "The helper window address is invalid.")?;
    url.query_pairs_mut()
        .append_pair("helperWindow", "1")
        .append_pair("sessionId", session_id)
        .append_pair("helperId", helper_id);
    let token = app.try_state::<WindowToken>().map(|t| t.0.clone()).unwrap_or_default();
    let builder = WebviewWindowBuilder::new(app, label, WebviewUrl::External(url))
        .initialization_script(window_token_script(port, &token))
        .title(title)
        .inner_size(680.0, 760.0)
        .min_inner_size(420.0, 360.0);
    #[cfg(target_os = "windows")]
    let builder = {
        let args = renderer_choice::webview2_all_browser_args(
            std::env::var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS").ok().as_deref(),
            shell::read_prefs().window_drawing,
        );
        builder.additional_browser_args(&args)
    };
    builder.build().map_err(|e| e.to_string())?;
    Ok(())
}

/// Opens a reusable floating native window showing live Monitor metrics (#12338).
fn open_monitor_window(app: &tauri::AppHandle, port: u16) -> Result<(), String> {
    const LABEL: &str = "monitor";
    if let Some(window) = app.get_webview_window(LABEL) {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
        return Ok(());
    }
    let mut url: tauri::Url = format!("http://127.0.0.1:{port}/").parse().map_err(|_| "The monitor window address is invalid.")?;
    url.query_pairs_mut().append_pair("monitorWindow", "1");
    let token = app.try_state::<WindowToken>().map(|t| t.0.clone()).unwrap_or_default();
    let builder = WebviewWindowBuilder::new(app, LABEL, WebviewUrl::External(url))
        .initialization_script(window_token_script(port, &token))
        .title("Strata Monitor")
        .inner_size(560.0, 680.0)
        .min_inner_size(380.0, 420.0);
    #[cfg(target_os = "windows")]
    let builder = {
        let args = renderer_choice::webview2_all_browser_args(
            std::env::var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS").ok().as_deref(),
            shell::read_prefs().window_drawing,
        );
        builder.additional_browser_args(&args)
    };
    builder.build().map_err(|e| e.to_string())?;
    Ok(())
}

/// The kill-on-close Job Object that holds everything this app starts (Windows). Its only handle is this process's,
/// which the system closes however the process ends; closing the last handle ends every process in the job.
#[cfg(windows)]
mod job {
    use std::ffi::c_void;

    type Handle = *mut c_void;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;
    /// A process may ask to start a child outside the job (CREATE_BREAKAWAY_FROM_JOB). Only the app updater does, for the
    /// installer that replaces this app: it must outlive the app, which the kill-on-close job would otherwise prevent.
    const JOB_OBJECT_LIMIT_BREAKAWAY_OK: u32 = 0x0800;
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;

    #[repr(C)]
    #[derive(Default)]
    struct BasicLimits {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        counts: [u64; 6],
    }

    #[repr(C)]
    #[derive(Default)]
    struct ExtendedLimits {
        basic: BasicLimits,
        io: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(attributes: *mut c_void, name: *const u16) -> Handle;
        fn SetInformationJobObject(job: Handle, class: i32, info: *mut c_void, len: u32) -> i32;
        fn AssignProcessToJobObject(job: Handle, process: Handle) -> i32;
        fn GetCurrentProcess() -> Handle;
        fn CloseHandle(handle: Handle) -> i32;
        fn IsProcessInJob(process: Handle, job: Handle, result: *mut i32) -> i32;
    }

    /// Is this process inside any job object? (The self-test asks, so an installed build proves it is contained.)
    pub fn current_process_in_a_job() -> bool {
        let mut result = 0i32;
        unsafe { IsProcessInJob(GetCurrentProcess(), std::ptr::null_mut(), &mut result) != 0 && result != 0 }
    }

    pub struct Job(Handle);

    // The handle is a plain kernel object handle, usable from any thread.
    unsafe impl Send for Job {}
    unsafe impl Sync for Job {}

    impl Job {
        /// A new job that ends all of its processes when its last handle closes. None if the system refuses.
        pub fn kill_on_close() -> Option<Job> {
            unsafe {
                let handle = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
                if handle.is_null() {
                    return None;
                }
                let mut info = ExtendedLimits::default();
                info.basic.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK;
                let ok = SetInformationJobObject(
                    handle,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                    &mut info as *mut ExtendedLimits as *mut c_void,
                    std::mem::size_of::<ExtendedLimits>() as u32,
                );
                if ok == 0 {
                    CloseHandle(handle);
                    return None;
                }
                Some(Job(handle))
            }
        }

        /// Put a process (by handle) in the job; everything it starts later joins too.
        pub fn assign_raw(&self, process: *mut c_void) -> bool {
            unsafe { AssignProcessToJobObject(self.0, process) != 0 }
        }

        /// Put this very process in the job, so the host and everything below it are contained.
        pub fn assign_current(&self) -> bool {
            self.assign_raw(unsafe { GetCurrentProcess() })
        }

        /// Stop ending the job's processes when its last handle closes: they keep running after this app exits. Only the app updater asks,
        /// when the installer could not be started outside the job and must outlive the app.
        pub fn disarm(&self) -> bool {
            unsafe {
                let mut info = ExtendedLimits::default();
                info.basic.limit_flags = JOB_OBJECT_LIMIT_BREAKAWAY_OK;
                SetInformationJobObject(
                    self.0,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                    &mut info as *mut ExtendedLimits as *mut c_void,
                    std::mem::size_of::<ExtendedLimits>() as u32,
                ) != 0
            }
        }
    }

    impl Drop for Job {
        fn drop(&mut self) {
            unsafe {
                CloseHandle(self.0);
            }
        }
    }
}

/// Held for the life of the process. The handle is deliberately never closed by us: the system closes it when the
/// process ends, by any route, and that is the moment the job ends what is left in it.
#[cfg(windows)]
static APP_JOB: std::sync::OnceLock<job::Job> = std::sync::OnceLock::new();

/// Make the app's kill-on-close job leave its processes alone when the app exits (the installer is one of them). False if there is no such job.
#[cfg(windows)]
pub(crate) fn disarm_app_job() -> bool {
    APP_JOB.get().map(|job| job.disarm()).unwrap_or(false)
}

/// Is the app inside a job object right now? Always false off Windows.
fn app_is_contained() -> bool {
    #[cfg(windows)]
    {
        job::current_process_in_a_job()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Put this process (and so everything it starts) in a kill-on-close job. True if it is contained now.
fn contain_app() -> bool {
    #[cfg(windows)]
    {
        if let Some(job) = job::Job::kill_on_close() {
            if job.assign_current() {
                let _ = APP_JOB.set(job);
                return true;
            }
        }
        eprintln!("[strata] could not put the app in a job object; engines are stopped by the host and their owners instead");
        false
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// The running App Host, kept so it can be stopped on exit.
#[cfg(not(target_os = "linux"))]
struct HostProcess(Mutex<Option<Child>>);

/// The port the App Host bound, so the window (and the frontend) can be pointed at it.
#[cfg(not(target_os = "linux"))]
struct HostPort(Mutex<Option<u16>>);

/// Notifies the page when the main desktop window regains OS focus (e.g., Alt+Tab on Windows WebView2)
/// so the Chat view can restore keyboard focus to its composer instead of leaving it on sidebar chrome (#12255).
const WINDOW_FOCUS_SCRIPT: &str = "window.dispatchEvent(new Event('strata:window-focus'));";

/// The secret of this launch's windows: the host asks for it with every change (host server/request-guard.mjs), so a command that the assistant runs cannot
/// steer the app through its port. Empty where an ordinary browser shows the page.
struct WindowToken(String);

/// Hands the secret to the page, on the app's own address only. The page of the host does not carry it.
fn window_token_script(port: u16, token: &str) -> String {
    if token.is_empty() || !token.chars().all(|c| c.is_ascii_hexdigit()) {
        return String::new();
    }
    format!("try {{ if (location.origin === 'http://127.0.0.1:{port}' && window === window.top) Object.defineProperty(window, '__STRATA_WINDOW_TOKEN__', {{ value: '{token}' }}); }} catch (e) {{}}")
}

/// The secret that lets this shell (and nothing else) ask the host for a clean stop.
#[cfg(not(target_os = "linux"))]
struct ShutdownToken(Mutex<Option<String>>);

/// 256 random bits as hex, from the standard library's per-process random hasher keys (no extra crate).
fn random_token() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    (0..4)
        .map(|i| {
            let mut h = RandomState::new().build_hasher();
            h.write_u32(i);
            h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
            format!("{:016x}", h.finish())
        })
        .collect()
}

/// The Control component that ships beside the host (`<resources>/control`): the bundled CPython, the locked
/// wheels, strata_control and the API server. None in a development checkout.
fn control_dir(res: &Path) -> Option<PathBuf> {
    let dir = res.join("control");
    let python = if cfg!(windows) { dir.join("python").join("python.exe") } else { dir.join("python").join("bin").join("python3") };
    if python.exists() && dir.join("strata.py").exists() {
        Some(dir)
    } else {
        None
    }
}

/// File name of the bundled benchmark card renderer helper.
const CARDS_EXE: &str = if cfg!(windows) { "strata-cards.exe" } else { "strata-cards" };

/// Locate the offline benchmark card renderer (`strata-cards`) from bundled resources, next to this
/// executable, or in a development checkout (`app/cards/target/release`).
fn cards_binary(res: &Path) -> Option<PathBuf> {
    let mut candidates = vec![
        res.join("cards").join(CARDS_EXE),
        res.join(CARDS_EXE),
        res.join("..").join("..").join("cards").join("target").join("release").join(CARDS_EXE),
    ];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(CARDS_EXE));
            candidates.push(dir.join("cards").join(CARDS_EXE));
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

/// What every host start gets, packaged or self-test: acquiring is forbidden, Control is where the bundle put it.
fn apply_runtime_policy(cmd: &mut Command, res: &Path) {
    cmd.env("STRATA_NO_ACQUIRE", "1");
    if let Some(dir) = control_dir(res) {
        cmd.env("STRATA_CONTROL_DIR", dir);
    }
    if std::env::var_os("STRATA_CARDS_BIN").is_none() {
        if let Some(bin) = cards_binary(res) {
            cmd.env("STRATA_CARDS_BIN", bin);
        }
    }
}

/// Ask the OS for an unused loopback port.
///
/// The port is released before the host binds it, so there is a small race; the host reports a
/// clear "port already in use" error if another process takes it first, and that surfaces in the
/// window instead of failing silently.
fn pick_port() -> Result<u16, String> {
    let listener = TcpListener::bind(("127.0.0.1", 0)).map_err(|e| format!("bind: {e}"))?;
    let port = listener.local_addr().map_err(|e| format!("addr: {e}"))?.port();
    drop(listener);
    Ok(port)
}

/// The port the app prefers. The window's origin is `http://127.0.0.1:<port>`, and the browser storage that holds the
/// theme, text size, language and the chat list belongs to that origin, so a port that changed on every launch lost all
/// of it. The preferred port is fixed; only when something else holds it does the app fall back to a free one (and that
/// launch starts with empty storage, as before).
const PREFERRED_PORT: u16 = 47831;

/// Set when the port the person (or the app) wanted was busy: "busy:<wanted>:<used>" (or "reserved:<wanted>:<used>" when nothing listens on it:
/// the system keeps it back, #7244). The host gets it as STRATA_PORT_NOTICE and tells the
/// person (the chats and settings saved on the page belong to the port, so a different port starts empty) (#3402).
static PORT_NOTICE: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

fn port_conflict_notice(wanted: u16, used: u16, bind_kind: std::io::ErrorKind) -> String {
    match bind_kind {
        // WSAEACCES on Windows Hyper-V / WSL reserved port ranges (#7244): nobody listens on it; skip HTTP connect and holder_of timeouts!
        std::io::ErrorKind::PermissionDenied => shell::reserved_notice(wanted, used),
        std::io::ErrorKind::AddrInUse => {
            // A model started from the Terminal (`strata launch`, port 8080 unless told otherwise) is the usual holder: say so (#6278).
            if health_answer(wanted) == identity::Answer::ModelServer {
                identity::terminal_notice(wanted, used)
            } else if shell::holder_of(wanted) == shell::Holder::Nobody {
                shell::reserved_notice(wanted, used)
            } else {
                shell::busy_notice(wanted, used)
            }
        }
        _ => shell::reserved_notice(wanted, used),
    }
}

fn pick_stable_port() -> Result<u16, String> {
    // The person may have chosen a port in Settings (shell-prefs.json); otherwise the app's usual one.
    let wanted = shell::wanted_port(&shell::read_prefs(), PREFERRED_PORT);
    *PORT_NOTICE.lock().unwrap() = None;
    match TcpListener::bind(("127.0.0.1", wanted)) {
        Ok(listener) => {
            drop(listener);
            Ok(wanted)
        }
        Err(bind_err) => {
            // #7244: the port used the last time this one could not be bound, if it is free now (the page's chats and settings belong to the
            // port, so one fallback port kept across starts keeps them in one place); else a new free one, remembered for the next start.
            let remembered = shell::read_fallback(wanted).filter(|p| TcpListener::bind(("127.0.0.1", *p)).is_ok());
            let used = match remembered {
                Some(port) => port,
                None => {
                    let port = pick_port()?;
                    shell::write_fallback(wanted, port);
                    port
                }
            };
            let notice = port_conflict_notice(wanted, used, bind_err.kind());
            *PORT_NOTICE.lock().unwrap() = Some(notice);
            Ok(used)
        }
    }
}

/// Locate a bundled resource.
///
/// In a packaged `.app` Tauri places `bundle.resources` under `Contents/Resources`. During
/// development they are not copied, so the repository layout is the fallback. Both are tried so
/// `tauri dev` and the packaged bundle behave the same way.
#[cfg(not(target_os = "linux"))]
fn resource_dir(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    if let Ok(dir) = app.path().resource_dir() {
        if dir.join("host").join("server").join("index.mjs").exists() {
            return Ok(plain_path(dir));
        }
    }
    // development: app/desktop/src-tauri -> ../../host  and  ./resources
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    Ok(manifest)
}

/// Tauri returns Windows paths in the verbatim form (`\\?\C:\...`). Node cannot take such a path as
/// its entry script (`EISDIR ... lstat 'C:'`), so the host died at once and the window sat
/// unresponsive until the health wait gave up. Use the ordinary drive (or UNC) form.
#[cfg_attr(target_os = "linux", allow(dead_code))]
fn plain_path(p: PathBuf) -> PathBuf {
    let text = p.to_string_lossy().into_owned();
    if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{rest}"));
    }
    match text.strip_prefix(r"\\?\") {
        Some(rest) => PathBuf::from(rest),
        None => p,
    }
}

/// File name of the bundled Node runtime: `node.exe` on Windows, `node` elsewhere.
const NODE_EXE: &str = if cfg!(windows) { "node.exe" } else { "node" };

/// Where `tauri dev` finds a Node sidecar prepared next to the checkout (`toolchain/node`).
fn dev_node_candidate(res: &Path) -> PathBuf {
    let root = res.join("..").join("..").join("..").join("toolchain").join("node");
    if cfg!(windows) {
        // the Windows zip has node.exe at the top of the folder, not under bin/
        root.join("node-v24.24.0-win-x64").join("node.exe")
    } else {
        root.join("node-v24.24.0-darwin-arm64").join("bin").join("node")
    }
}

/// The private Node runtime that ships with the bundle.
fn node_binary(res: &Path) -> Result<PathBuf, String> {
    let bundled = res.join("node").join(NODE_EXE);
    if bundled.exists() {
        return Ok(bundled);
    }
    // development fallback: the sidecar prepared alongside the checkout
    let dev = dev_node_candidate(res);
    if dev.exists() {
        return Ok(dev);
    }
    Err(format!(
        "the bundled Node runtime is missing (looked for {} and {})",
        bundled.display(),
        dev.display()
    ))
}

/// A packaged GUI app must not flash a console window for the host process on Windows.
#[cfg(windows)]
fn hide_console(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(CREATE_NO_WINDOW);
}

#[cfg(not(windows))]
fn hide_console(_cmd: &mut Command) {}

/// Non-binding occupancy probe (#12475): tests whether something is accepting TCP connections on
/// `127.0.0.1:port` without ever calling `TcpListener::bind` (which previously raced with the Node App Host's
/// `server.listen(port, '127.0.0.1')` on Windows and caused spurious `EADDRINUSE` startup crashes).
fn port_is_bound(port: u16) -> bool {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(100)).is_ok()
}

/// What a host that has ended means for the health wait (#8819): a failure ends the wait now; an exit with code 0 is the host that found another App Host on its port and
/// left it running, so the wait goes on for that one's answer, but only for `ATTACH_GRACE` after the exit was first seen.
#[cfg_attr(target_os = "linux", allow(dead_code))]
const ATTACH_GRACE: Duration = Duration::from_secs(5);
#[cfg_attr(target_os = "linux", allow(dead_code))]
fn host_exit_verdict(success: bool, why: &str, since: &mut Option<Instant>, now: Instant) -> Option<String> {
    if !success {
        return Some(why.to_string());
    }
    let first = *since.get_or_insert(now);
    if now.duration_since(first) < ATTACH_GRACE {
        None
    } else {
        Some(format!("{why} and no host answered"))
    }
}

/// Wait until the host answers `/api/health`, or give up.
fn wait_for_health(
    port: u16,
    timeout: Duration,
    mut exited: impl FnMut() -> Option<String>,
) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    let url = format!("http://127.0.0.1:{port}/api/health");
    let mut last = String::from("no attempt made");
    while Instant::now() < deadline {
        // A host that already died will never answer: say so now instead of after the timeout.
        if let Some(why) = exited() {
            return Err(format!("the Strata App Host stopped before it became healthy: {why}"));
        }
        if !port_is_bound(port) {
            last = "the host has not bound the port yet".into();
            std::thread::sleep(Duration::from_millis(15));
            continue;
        }
        // The App Host's own answer only (#6278): the Terminal's model server also answers 200 on /api/health.
        match ureq_get(&url) {
            Ok((status, body)) => match identity::classify_health(&status, &body) {
                identity::Answer::AppHost => return Ok(()),
                identity::Answer::ModelServer => last = "a Strata model server (started from the Terminal) answers on this port, not the App Host".into(),
                identity::Answer::Other => last = "the host answered with a non-2xx status".into(),
            },
            Err(e) => last = e,
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    Err(format!("the Strata App Host did not become healthy at {url}: {last}"))
}

/// A minimal blocking HTTP POST with no body (the shell's one clean-stop request). Returns the status line.
fn http_post(url: &str, headers: &[(&str, &str)]) -> Result<String, String> {
    http_request("POST", url, headers).map(|(status, _)| status)
}

/// GET returning the response body (the self-test reads `/api/control/status`).
fn http_get_body(url: &str) -> Result<(String, String), String> {
    http_request("GET", url, &[])
}

fn http_request(method: &str, url: &str, headers: &[(&str, &str)]) -> Result<(String, String), String> {
    http_request_body(method, url, headers, None)
}

/// Like `http_request`, with an optional body (sent as given; the caller sets content-type in `headers`).
fn http_request_body(method: &str, url: &str, headers: &[(&str, &str)], body: Option<&str>) -> Result<(String, String), String> {
    use std::io::{Read, Write};
    let rest = url.strip_prefix("http://").ok_or("only http:// is supported")?;
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    let mut stream = std::net::TcpStream::connect_timeout(
        &authority.parse().map_err(|e| format!("bad authority {authority}: {e}"))?,
        Duration::from_millis(800),
    )
    .map_err(|e| e.to_string())?;
    stream.set_read_timeout(Some(Duration::from_secs(20))).map_err(|e| e.to_string())?;
    let extra: String = headers.iter().map(|(k, v)| format!("{k}: {v}\r\n")).collect();
    stream
        .write_all(format!("{method} {path} HTTP/1.1\r\nHost: {authority}\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n{}", body.map(str::len).unwrap_or(0), body.unwrap_or("")).as_bytes())
        .map_err(|e| e.to_string())?;
    let mut buf = String::new();
    stream.read_to_string(&mut buf).map_err(|e| e.to_string())?;
    let status = buf.lines().next().unwrap_or_default().to_string();
    let response = buf.split_once("\r\n\r\n").map(|(_, b)| b.to_string()).unwrap_or_default();
    Ok((status, response))
}

/// Who answers `/api/health` on this loopback port: the App Host, a Strata model server from the Terminal, or something else / nothing.
pub(crate) fn health_answer(port: u16) -> identity::Answer {
    match ureq_get(&format!("http://127.0.0.1:{port}/api/health")) {
        Ok((status, body)) => identity::classify_health(&status, &body),
        Err(_) => identity::Answer::Other,
    }
}

/// A minimal blocking HTTP GET, so the shell needs no async runtime for one health probe.
fn ureq_get_ok(url: &str) -> Result<bool, String> {
    ureq_get(url).map(|(status, _)| status.contains(" 200") || status.contains(" 204"))
}

/// The same GET with a short read timeout, returning the status line and the body.
fn ureq_get(url: &str) -> Result<(String, String), String> {
    use std::io::{Read, Write};
    let rest = url.strip_prefix("http://").ok_or("only http:// is supported")?;
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    let mut stream = std::net::TcpStream::connect_timeout(
        &authority
            .parse()
            .map_err(|e| format!("bad authority {authority}: {e}"))?,
        Duration::from_millis(800),
    )
    .map_err(|e| e.to_string())?;
    stream
        .set_read_timeout(Some(Duration::from_millis(1500)))
        .map_err(|e| e.to_string())?;
    stream
        .write_all(format!("GET {path} HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\n\r\n").as_bytes())
        .map_err(|e| e.to_string())?;
    let mut buf = String::new();
    stream.read_to_string(&mut buf).map_err(|e| e.to_string())?;
    let status = buf.lines().next().unwrap_or_default().to_string();
    let body = buf.split_once("\r\n\r\n").map(|(_, b)| b.to_string()).unwrap_or_default();
    Ok((status, body))
}

/// Merge required loopback bypass entries (and any extra host patterns) into an existing `NO_PROXY` list without duplicates.
/// Node 24's `NODE_USE_ENV_PROXY=1` proxies `127.0.0.1`/`localhost` unless they are listed in `NO_PROXY`, which would break
/// local Engine and Tauri updater bridge calls whenever `HTTP_PROXY` is set.
fn merge_no_proxy(existing: Option<&str>, extra: &[String]) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut push_unique = |item: &str| {
        let s = item.trim();
        if !s.is_empty() && !out.iter().any(|x| x.eq_ignore_ascii_case(s)) {
            out.push(s.to_string());
        }
    };
    if let Some(raw) = existing {
        for part in raw.split([',', ';']) {
            push_unique(part);
        }
    }
    for required in ["127.0.0.1", "localhost", "::1"] {
        push_unique(required);
    }
    for item in extra {
        push_unique(item);
    }
    out.join(",")
}

/// Apply Node 24 environment proxy support (`NODE_USE_ENV_PROXY=1`, loopback `NO_PROXY`, and Windows system proxy fallback
/// when no proxy env vars are set) so `fetch()` in `image-models.mjs` / `updates.mjs` honors proxies (#11589) while
/// local `127.0.0.1` Engine and Tauri bridge traffic stays direct.
fn apply_host_proxy_env(cmd: &mut Command) {
    if std::env::var_os("NODE_USE_ENV_PROXY").is_none() {
        cmd.env("NODE_USE_ENV_PROXY", "1");
    }
    let has_any_proxy_env = ["HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"]
        .iter()
        .any(|k| std::env::var(k).map(|v| !v.trim().is_empty()).unwrap_or(false));
    let mut extra_no_proxy: Vec<String> = Vec::new();
    if !has_any_proxy_env {
        if let Some((https_p, http_p, bypass)) = updater::windows_system_proxy_for_env() {
            if let Some(p) = https_p {
                cmd.env("HTTPS_PROXY", p);
            }
            if let Some(p) = http_p {
                cmd.env("HTTP_PROXY", p);
            }
            extra_no_proxy = bypass;
        }
    }
    let existing_upper = std::env::var("NO_PROXY").ok();
    let existing_lower = std::env::var("no_proxy").ok();
    let merged = merge_no_proxy(
        existing_upper.as_deref().or(existing_lower.as_deref()),
        &extra_no_proxy,
    );
    cmd.env("NO_PROXY", &merged);
    if existing_lower.is_some() {
        cmd.env("no_proxy", &merged);
    }
}

/// The App Host's command, ready to start: the bundled Node runs the host on `port`, serving the built UI, on 127.0.0.1 only.
/// `shutdown_token` is the secret that lets the shell (and nothing else) ask the host for a clean stop.
fn host_command(res: &Path, port: u16, shutdown_token: &str, window_token: &str) -> Result<Command, String> {
    let host_dir = if res.join("host").join("server").join("index.mjs").exists() {
        res.join("host")
    } else {
        res.join("..").join("host")
    };
    let entry = host_dir.join("server").join("index.mjs");
    if !entry.exists() {
        return Err(format!("the App Host entry is missing at {}", entry.display()));
    }
    let dist = host_dir.join("dist");
    if !dist.exists() {
        return Err(format!(
            "the built UI is missing at {}; run \"npm --prefix host run build\"",
            dist.display()
        ));
    }
    let node = node_binary(res)?;

    let mut cmd = Command::new(&node);
    cmd.arg(&entry)
        .current_dir(&host_dir)
        .env("STRATA_PORT", port.to_string())
        .env("STRATA_DIST", &dist)
        .env("NODE_ENV", "production")
        // U12: a packaged build must have no success path that uses demo responses or demo
        // metrics. `STRATA_PACKAGED` makes the host refuse to simulate; `STRATA_REAL_ENGINE` is set
        // for the same reason, so the monitor reports `none` instead of fabricated numbers.
        .env("STRATA_PACKAGED", "1")
        .env("STRATA_REAL_ENGINE", "1")
        // the host leaves, after stopping what this app started, when this shell is gone (killed, crashed)
        .env("STRATA_EXIT_WITH_PARENT", "1")
        // the host listens on the loopback address only, whatever the caller's environment says
        .env("STRATA_BIND", "127.0.0.1")
        .env("STRATA_SHUTDOWN_TOKEN", shutdown_token)
        .env_remove("STRATA_WINDOW_TOKEN")
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    if !window_token.is_empty() {
        cmd.env("STRATA_WINDOW_TOKEN", window_token);
    }
    apply_runtime_policy(&mut cmd, res);
    apply_host_proxy_env(&mut cmd);
    apply_win32_startup_env(&mut cmd);
    hide_console(&mut cmd);
    if let Some(notice) = PORT_NOTICE.lock().unwrap().clone() {
        cmd.env("STRATA_PORT_NOTICE", notice);
    }
    // A user with the Strata API worker on a different port sets this; unset means the worker's
    // documented loopback default.
    if let Ok(url) = std::env::var("STRATA_SERVER_URL") {
        cmd.env("STRATA_SERVER_URL", url);
    }
    Ok(cmd)
}

/// Windows and macOS: start the App Host from inside the app process and return the port it serves on.
#[cfg(not(target_os = "linux"))]
fn start_host(app: &tauri::AppHandle) -> Result<u16, String> {
    let res = resource_dir(app)?;
    let port = pick_stable_port()?;
    let token = random_token();
    let window_token = random_token();
    let mut cmd = host_command(&res, port, &token, &window_token)?;
    // #8819: the host's stdin is a pipe whose write end stays in this process (the Child below): the host ends when it is closed, which the system does however this
    // process ends (window closed, crash, killed in Task Manager, logoff). The probe of this process's id the host also runs (STRATA_EXIT_WITH_PARENT) cannot say that
    // when the id was given to another program, and a host the shell lost track of kept the port for every later start.
    cmd.stdin(Stdio::piped()).env("STRATA_EXIT_WITH_STDIN", "1");
    // This process shows the page in its own window: the host says so at /api/app/mode, and the page then hands a link in an answer to
    // the host, which opens it in the default browser (#5072, #4721). Without it the mode was null and the click called window.open,
    // which the app window ignores. The Linux shell sets the same variable in supervisor.rs.
    cmd.env("STRATA_UI_MODE", "window");
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    cmd.env("STRATA_CUSTOM_CHROME", "1");
    // The signed app updater (Tauri) is reached by the host through a token-protected loopback bridge.
    let bridge = updater::start(app, random_token(), port);
    updater::apply_env(&mut cmd, app, bridge.as_ref());
    *app.state::<ShutdownToken>().0.lock().unwrap() = Some(token);
    app.manage(WindowToken(window_token));

    let node = node_binary(&res)?;
    // The host's lines go to the run log (a packaged Windows app has no console, so they were lost before).
    let log = desktoplog::run_log();
    if log.is_some() {
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("could not start the App Host on {}: {e}", node.display()))?;
    let ready_rx = if let Some(log) = log {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        if let Some(out) = child.stdout.take() {
            desktoplog::tee_with_wake(out, "host", false, None, log.clone(), Some(tx));
        }
        if let Some(err) = child.stderr.take() {
            desktoplog::tee(err, "host", true, None, log);
        }
        Some(rx)
    } else {
        None
    };
    *app.state::<HostProcess>().0.lock().unwrap() = Some(child);
    *app.state::<HostPort>().0.lock().unwrap() = Some(port);

    // Give Node ~60 ms to initialize and bind (or wake immediately once it prints its ready line) before probing.
    match ready_rx {
        Some(rx) => {
            let _ = rx.recv_timeout(Duration::from_millis(60));
        }
        None => std::thread::sleep(Duration::from_millis(60)),
    }

    let state_app = app.clone();
    let mut left_cleanly: Option<Instant> = None;
    // #8819: 120 s, not 60: a cold start that is still doing its first work (access repair, hardware read, engine checks) is progress, not a failure. A host that left with a
    // failure ends the wait at once. One that left with exit code 0 found an App Host of an earlier session answering on this port and attached the app to it (app/host
    // server/index.mjs): the answer of that host is then what the wait is for; if none comes within 5 s the wait ends as before.
    wait_for_health(port, Duration::from_secs(120), move || {
        let state = state_app.state::<HostProcess>();
        let mut guard = state.0.lock().unwrap();
        match guard.as_mut().map(|c| c.try_wait()) {
            Some(Ok(Some(status))) => host_exit_verdict(status.success(), &format!("exit status {status}"), &mut left_cleanly, Instant::now()),
            _ => None,
        }
    })?;
    Ok(port)
}

/// How long the host gets to stop the engines this app started (drain, then end) before it is ended. The host's own
/// deadline is shorter; whatever is still running when the shell exits is ended by the job object / the owners.
const HOST_STOP_SECONDS: u64 = 60;

/// Stop the App Host, and with it the engines this app started.
///
/// The host stops them through Control (profiles `app-N`), then exits. Engines another client started (the
/// Terminal's `strata runtime start`) are not touched. If the host does not finish in time it is ended, and the
/// engines are ended by the job object (Windows) or by their owners following the host (`--die-with-pid`).
#[cfg(not(target_os = "linux"))]
pub(crate) fn stop_host(app: &tauri::AppHandle) {
    let port = app.try_state::<HostPort>().and_then(|s| *s.0.lock().unwrap());
    let token = app.try_state::<ShutdownToken>().and_then(|s| s.0.lock().unwrap().clone());
    if let Some(state) = app.try_state::<HostProcess>() {
        if let Some(mut child) = state.0.lock().unwrap().take() {
            stop_host_child(&mut child, port, token.as_deref());
        }
    }
}

/// End the host at once, without the clean stop (a start that failed: there is nothing to drain).
#[cfg(not(target_os = "linux"))]
fn kill_host(app: &tauri::AppHandle) {
    if let Some(state) = app.try_state::<HostProcess>() {
        if let Ok(mut guard) = state.0.lock() {
            if let Some(mut child) = guard.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

/// A clean stop first: the host stops, through Control, the engines this app started, then exits. Engines another client
/// started (the Terminal) are not touched. If it does not finish in time the process is ended.
fn stop_host_child(child: &mut Child, port: Option<u16>, token: Option<&str>) {
    if let (Some(port), Some(token)) = (port, token) {
        let _ = http_post(&format!("http://127.0.0.1:{port}/api/control/shutdown"), &[("x-strata-shutdown", token)]);
        let deadline = Instant::now() + Duration::from_secs(HOST_STOP_SECONDS);
        while Instant::now() < deadline {
            if let Ok(Some(_)) = child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Where a packaged build keeps `bundle.resources`, found from the executable's own path.
///
/// macOS `.app`: `Contents/MacOS/<exe>` -> `Contents/Resources`. Windows NSIS: next to the exe.
/// Linux deb/AppImage: `<prefix>/bin/<exe>` -> `<prefix>/lib/<productName>`.
fn packaged_resource_dir(exe: &Path) -> Option<PathBuf> {
    let dir = exe.parent()?;
    let mut candidates = vec![dir.to_path_buf()];
    if let Some(up) = dir.parent() {
        candidates.push(up.join("Resources"));
        candidates.push(up.join("lib").join("Strata"));
        candidates.push(up.join("lib").join("strata-desktop"));
    }
    candidates
        .into_iter()
        .find(|p| p.join("host").join("server").join("index.mjs").exists())
}

/// Parse `--stop-install-dir <dir>` (or `--stop-install-dir=<dir>`) for NSIS native process cleanup (#12270).
#[cfg_attr(not(windows), allow(dead_code))]
fn stop_install_dir_arg(args: &[String]) -> Option<String> {
    let mut iter = args.iter().skip(1);
    while let Some(a) = iter.next() {
        if a == "--stop-install-dir" {
            return iter.next().cloned().filter(|v| !v.trim().is_empty());
        }
        if let Some(rest) = a.strip_prefix("--stop-install-dir=") {
            if !rest.trim().is_empty() {
                return Some(rest.to_string());
            }
        }
    }
    None
}

/// Parse optional `--self-pid <pid>` (or `--self-pid=<pid>`) paired with `--stop-install-dir`.
#[cfg_attr(not(windows), allow(dead_code))]
fn self_pid_arg(args: &[String]) -> Option<u32> {
    let mut iter = args.iter().skip(1);
    while let Some(a) = iter.next() {
        if a == "--self-pid" {
            return iter.next().and_then(|v| v.trim().parse::<u32>().ok());
        }
        if let Some(rest) = a.strip_prefix("--self-pid=") {
            return rest.trim().parse::<u32>().ok();
        }
    }
    None
}

/// Windows: export native Known Folders, OEM/ANSI codepages, and present display PCI vendor IDs so the App Host
/// resolves them synchronously at boot with zero PowerShell spawns (#12270).
#[cfg(windows)]
fn apply_win32_startup_env(cmd: &mut Command) {
    let kf = win32_bridge::known_folders();
    if let Some(docs) = kf.documents {
        cmd.env("STRATA_KNOWN_DOCUMENTS", docs);
    }
    if let Some(app_data) = kf.app_data {
        cmd.env("STRATA_KNOWN_APPDATA", app_data);
    }
    if let Some(local_app_data) = kf.local_app_data {
        cmd.env("STRATA_KNOWN_LOCALAPPDATA", local_app_data);
    }
    let (oem_cp, acp) = win32_bridge::codepages();
    if oem_cp > 0 {
        cmd.env("STRATA_WIN32_OEMCP", oem_cp.to_string());
    }
    if acp > 0 {
        cmd.env("STRATA_WIN32_ACP", acp.to_string());
    }
    let vendors = win32_bridge::present_display_vendors();
    if !vendors.is_empty() {
        cmd.env("STRATA_WIN32_DISPLAY_VENDORS", vendors.join(","));
    }
}

#[cfg(not(windows))]
fn apply_win32_startup_env(_cmd: &mut Command) {}

/// Parse `--self-test[=path]`; returns the report path when the flag is present.
fn self_test_path(args: &[String]) -> Option<String> {
    for a in args.iter().skip(1) {
        if a == "--self-test" {
            return Some(
                std::env::temp_dir()
                    .join("strata-desktop-self-test.json")
                    .to_string_lossy()
                    .into_owned(),
            );
        }
        if let Some(rest) = a.strip_prefix("--self-test=") {
            return Some(rest.to_string());
        }
    }
    None
}

/// Run `strata.py --version` on the bundle's own interpreter with a scrubbed environment.
fn control_runs(dir: &Path) -> (bool, String) {
    let python = if cfg!(windows) { dir.join("python").join("python.exe") } else { dir.join("python").join("bin").join("python3") };
    let mut cmd = Command::new(&python);
    cmd.arg(dir.join("strata.py")).arg("--version").current_dir(dir)
        .env_remove("PYTHONHOME").env_remove("PYTHONPATH").env_remove("VIRTUAL_ENV")
        .env("PYTHONNOUSERSITE", "1").env("PYTHONDONTWRITEBYTECODE", "1").env("STRATA_NO_ACQUIRE", "1");
    hide_console(&mut cmd);
    match cmd.output() {
        Ok(out) => {
            let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let ok = out.status.success() && text.contains("python 3.12") && text.contains(&dir.display().to_string());
            (ok, if text.is_empty() { String::from_utf8_lossy(&out.stderr).trim().to_string() } else { text })
        }
        Err(e) => (false, format!("could not start {}: {e}", python.display())),
    }
}

/// With an empty component folder Control must say there is no engine and name the explicit command, exit 5,
/// and must not create or fetch anything.
fn control_engine_notice(dir: &Path) -> (bool, String) {
    let python = if cfg!(windows) { dir.join("python").join("python.exe") } else { dir.join("python").join("bin").join("python3") };
    let empty = std::env::temp_dir().join(format!("strata-self-test-components-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&empty);
    let mut cmd = Command::new(&python);
    cmd.arg(dir.join("strata.py")).args(["components", "engine", "--backend", "cuda", "--output", "json"])
        .arg("--components-dir").arg(&empty).current_dir(dir)
        .env_remove("PYTHONHOME").env_remove("PYTHONPATH")
        .env("PYTHONNOUSERSITE", "1").env("PYTHONDONTWRITEBYTECODE", "1").env("STRATA_NO_ACQUIRE", "1");
    hide_console(&mut cmd);
    let result = match cmd.output() {
        Ok(out) => {
            let text = String::from_utf8_lossy(&out.stdout).to_string();
            let notice = text.contains("never downloads an engine");
            let created = empty.exists();
            (out.status.code() == Some(5) && notice && !created, format!("exit {:?}; notice={notice}; folder created={created}", out.status.code()))
        }
        Err(e) => (false, e.to_string()),
    };
    let _ = std::fs::remove_dir_all(&empty);
    result
}

/// Start the host from the packaged resources and report what actually happened.
fn run_self_test(report_path: &str) -> i32 {
    let mut steps: Vec<(String, bool, String)> = Vec::new();
    let mut record = |name: &str, ok: bool, detail: String| {
        steps.push((name.to_string(), ok, detail));
    };

    // Resolve resources the same way the real app does: `Contents/Resources` next to the
    // executable when packaged, the repository layout otherwise.
    let exe = std::env::current_exe().unwrap_or_default();
    let packaged_res = packaged_resource_dir(&exe);

    let res = match packaged_res {
        Some(p) => {
            record("resources-packaged", true, p.display().to_string());
            p
        }
        None => {
            let dev = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            record(
                "resources-packaged",
                false,
                format!("not a packaged layout; using development root {}", dev.display()),
            );
            dev
        }
    };

    let host_dir = if res.join("host").join("server").join("index.mjs").exists() {
        res.join("host")
    } else {
        res.join("..").join("host")
    };
    let entry = host_dir.join("server").join("index.mjs");
    let dist = host_dir.join("dist");
    record("host-entry-present", entry.exists(), entry.display().to_string());
    record("ui-dist-present", dist.join("index.html").exists(), dist.display().to_string());

    let node = match node_binary(&res) {
        Ok(n) => {
            let mut probe = Command::new(&n);
            probe.arg("--version");
            hide_console(&mut probe);
            let version_ok = probe
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            record("private-node-runtime", version_ok, n.display().to_string());
            n
        }
        Err(e) => {
            record("private-node-runtime", false, e.clone());
            return write_self_test_report(report_path, steps, &e);
        }
    };

    // Closing must always end what the app started: on Windows the shell sits in a kill-on-close job object.
    if cfg!(windows) {
        record("shell-contained-in-kill-on-close-job", app_is_contained(), "IsProcessInJob".into());
    }

    let port = match pick_port() {
        Ok(p) => p,
        Err(e) => return write_self_test_report(report_path, steps, &e),
    };

    let mut cmd = Command::new(&node);
    cmd.arg(&entry)
        .current_dir(&host_dir)
        .env("STRATA_PORT", port.to_string())
        .env("STRATA_DIST", &dist)
        .env("STRATA_PACKAGED", "1")
        .env("STRATA_REAL_ENGINE", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    apply_runtime_policy(&mut cmd, &res);
    hide_console(&mut cmd);
    let mut child = match cmd.spawn() {
        Ok(c) => {
            record("host-spawned", true, format!("pid {}", c.id()));
            c
        }
        Err(e) => {
            let msg = format!("spawn failed: {e}");
            record("host-spawned", false, msg.clone());
            return write_self_test_report(report_path, steps, &msg);
        }
    };

    let healthy = wait_for_health(port, Duration::from_secs(45), || match child.try_wait() {
        Ok(Some(status)) => Some(format!("exit status {status}")),
        _ => None,
    });
    record("host-healthy", healthy.is_ok(), match &healthy {
        Ok(()) => format!("http://127.0.0.1:{port}/api/health answered 2xx"),
        Err(e) => e.clone(),
    });

    // The UI must actually be served from the bundle, not merely present on disk.
    let ui_ok = ureq_get_ok(&format!("http://127.0.0.1:{port}/")).unwrap_or(false);
    record("ui-served", ui_ok, format!("http://127.0.0.1:{port}/"));

    // The API the renderer will call must be reachable on the same origin.
    let api_ok = ureq_get_ok(&format!("http://127.0.0.1:{port}/api/health")).unwrap_or(false);
    record("api-reachable-on-same-origin", api_ok, "GET /api/health".into());

    // The bundled Control component: present, runs on its own interpreter, and the host sees it with acquiring forbidden.
    match control_dir(&res) {
        Some(dir) => {
            record("control-component-present", true, dir.display().to_string());
            let (ok, detail) = control_runs(&dir);
            record("control-runs-on-bundled-python", ok, detail);
            let (ok, detail) = control_engine_notice(&dir);
            record("engine-missing-is-a-notice-not-a-download", ok, detail);
        }
        None => record("control-component-present", false, format!("no control component under {}", res.display())),
    }
    let status = http_get_body(&format!("http://127.0.0.1:{port}/api/control/status"));
    let (status_ok, status_detail) = match &status {
        Ok((line, body)) => {
            let parsed: serde_json::Value = serde_json::from_str(body).unwrap_or(serde_json::Value::Null);
            let forbidden = parsed["acquisition"]["forbidden"] == serde_json::Value::Bool(true);
            let control = parsed["control"]["python"].is_string();
            (line.contains(" 200") && forbidden && control, format!("{line}; acquisition.forbidden={forbidden}; control={control}"))
        }
        Err(e) => (false, e.clone()),
    };
    record("host-sees-control-and-forbids-acquiring", status_ok, status_detail);

    let _ = child.kill();
    let _ = child.wait();

    let msg = if steps.iter().all(|(_, ok, _)| *ok) {
        String::new()
    } else {
        "one or more steps failed".into()
    };
    write_self_test_report(report_path, steps, &msg)
}

/// Write the JSON report and return the process exit code.
fn write_self_test_report(path: &str, steps: Vec<(String, bool, String)>, error: &str) -> i32 {
    let ok = !steps.is_empty() && steps.iter().all(|(_, o, _)| *o);
    let steps_json: Vec<serde_json::Value> = steps
        .iter()
        .map(|(name, ok, detail)| {
            serde_json::json!({ "name": name, "ok": ok, "detail": detail })
        })
        .collect();
    let report = serde_json::json!({
        "schemaVersion": 1,
        "kind": "strata-desktop-self-test",
        "carrier": "tauri",
        "ok": ok,
        "error": error,
        "steps": steps_json,
    });
    let text = serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".into());
    if let Err(e) = std::fs::write(path, &text) {
        eprintln!("[strata] could not write the self-test report to {path}: {e}");
    }
    println!("{text}");
    if ok {
        0
    } else {
        1
    }
}

fn main() {
    // ------------------------------------------------------------------ self-test
    //
    // `Strata.app/Contents/MacOS/strata-desktop --self-test[=path]` starts the App Host from the
    // *packaged resources*, waits for it to answer, checks that it serves the supplied UI, writes a
    // JSON report and exits 0/1. This is what makes the shipped artifact verifiable without a human
    // at the screen — the lesson from the Electron attempt, where a packaged app that never started
    // its host hung with no output at all.
    let args: Vec<String> = std::env::args().collect();
    #[cfg(windows)]
    if let Some(dir) = stop_install_dir_arg(&args) {
        let self_pid = self_pid_arg(&args);
        let _ = win32_bridge::stop_install_dir(&dir, self_pid);
        std::process::exit(0);
    }
    // Windows and macOS: the run log and the panic hook come first, before anything that can fail. A start that goes wrong then leaves a
    // log, a crash file and a message box instead of a process that is gone with 0xc0000409 and nothing else (Linux: supervisor.rs).
    #[cfg(not(target_os = "linux"))]
    desktoplog::init_startup(self_test_path(&args).is_none());
    if let Some(wanted) = args.iter().find_map(|a|a.strip_prefix("--restore-previous=")) {
        let result=update_recovery::run(&desktoplog::data_dir().join("app-recovery"),env!("CARGO_PKG_VERSION"),wanted);
        let message=result.as_ref().map(|_|"App-only recovery handed off. Reopen Strata and check the installed version.").unwrap_or_else(|e|e.as_str());
        println!("{message}");
        #[cfg(windows)]
        desktoplog::show_error(message);
        std::process::exit(if result.is_ok() {0} else {1});
    }
    if args.iter().any(|a| a == "--recovery-status") {
        let report = update_recovery::report(&desktoplog::data_dir().join("app-recovery"), env!("CARGO_PKG_VERSION"));
        println!("{}", report);
        #[cfg(windows)]
        desktoplog::show_error(&report.to_string());
        return;
    }
    contain_app();
    if let Some(path) = self_test_path(&args) {
        let code = run_self_test(&path);
        std::process::exit(code);
    }

    // Linux: this executable is two programs. The shell (no GTK, no WebKit) owns the host and survives a crash of the window; the
    // window process (`--window-child`) only shows the page. Keep WEBKIT_DISABLE_DMABUF_RENDERER untouched in the supervisor so it
    // knows whether the user explicitly set it and can retry once with CPU drawing after an early GPU crash (#11733, #5245).
    #[cfg(target_os = "linux")]
    {
        let options = supervisor::parse_args(&args, std::env::var("STRATA_UI").ok().as_deref());
        if !options.window_child {
            std::process::exit(supervisor::run(&options));
        }
        // A window process its shell did not start is the app updater's restart (the shell that owned the window is stopping): start Strata again normally.
        if !supervisor::started_by_shell(std::env::var(supervisor::SHELL_PID_ENV).ok().as_deref(), std::os::unix::process::parent_id()) {
            std::process::exit(supervisor::restart_after_update());
        }
        if std::env::var_os("WEBKIT_DISABLE_DMABUF_RENDERER").is_none() {
            let prefs = shell::read_prefs();
            for (k, v) in renderer_choice::webkit_env_vars_here(false, prefs.window_drawing, std::path::Path::new("/sys")) {
                std::env::set_var(k, v);
            }
        }
        run_window_process();
    }
    #[cfg(not(target_os = "linux"))]
    run_embedded();
}

/// Windows and macOS: one process owns the host and the window.
#[cfg(not(target_os = "linux"))]
fn run_embedded() {
    let builder = tauri::Builder::default();
    // macOS: WKWebView ends the page's web content process under memory pressure and leaves a blank window; the page is loaded again (#5079).
    #[cfg(target_os = "macos")]
    let builder = builder.on_web_content_process_terminate(|webview| {
        let port = webview.app_handle().state::<HostPort>().0.lock().ok().and_then(|p| *p);
        let Some(port) = port else { return };
        let failed = webview.url().ok().map(|u| u.to_string());
        let target = webview.clone();
        on_renderer_failure(format!("http://127.0.0.1:{port}"), recovery::Failure::RendererExited, "web content process terminated".to_string(), failed, move |url| {
            if let Ok(url) = url.parse::<tauri::Url>() { let _ = target.navigate(url); }
        });
    });
    builder
        // First, as the plugin requires: a second launch ends here after telling the running app to show itself.
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            shell::show_main(app);
        }))
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .plugin(tauri_plugin_notification::init())
        .manage(HostProcess(Mutex::new(None)))
        .manage(HostPort(Mutex::new(None)))
        .manage(ShutdownToken(Mutex::new(None)))
        .setup(|app| {
            // A way to prove the safety net on a computer where the app starts fine (tests only): a panic at the place a setup error ends in.
            if std::env::var_os("STRATA_DESKTOP_TEST_PANIC").is_some() {
                panic!("STRATA_DESKTOP_TEST_PANIC is set: the app panics on purpose");
            }
            let handle = app.handle().clone();
            // A setup error would become a panic inside Tauri ("Failed to setup app"), and with panic = "abort" a crash with no message.
            // A failed start is reported (log, crash file, message box) and ends the app here instead.
            let port = match start_host(&handle) {
                Ok(port) => port,
                Err(e) => {
                    kill_host(&handle);
                    desktoplog::startup_failed(&e)
                }
            };
            let shell_token = handle.state::<ShutdownToken>().0.lock().map(|t| t.clone().unwrap_or_default()).unwrap_or_default();
            let prefs = shell::read_prefs();
            let cli_args: Vec<String> = std::env::args().collect();
            let start_min = shell::start_minimized_requested(&cli_args, &prefs);
            if let Err(e) = open_window(app, port, &shell_token, start_min) {
                kill_host(&handle);
                desktoplog::startup_failed(&format!("the Strata window could not be opened: {e}"))
            }
            tray::setup(app.handle(), port);
            if start_min {
                shell::apply_start_minimized(app.handle(), prefs.minimize);
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            tray::window_event(window, event);
            if window.label() == "main"
                && matches!(
                    event,
                    tauri::WindowEvent::Moved(_)
                        | tauri::WindowEvent::Resized(_)
                        | tauri::WindowEvent::Focused(true)
                )
            {
                shell::on_window_geometry_event(window);
            }
            if window.label() == "main" && matches!(event, tauri::WindowEvent::Focused(true)) {
                if let Some(webview) = window.app_handle().get_webview_window("main") {
                    let _ = webview.eval(WINDOW_FOCUS_SCRIPT);
                }
            }
            #[cfg(any(target_os = "windows", target_os = "macos"))]
            if window.label() == "main" && matches!(event, tauri::WindowEvent::Resized(_)) {
                if let Some(webview) = window.app_handle().get_webview_window("main") {
                    let maximized = webview.is_maximized().unwrap_or(false);
                    let _ = webview.eval(&format!(
                        "window.dispatchEvent(new CustomEvent('strata:window-state', {{ detail: {{ maximized: {} }} }}))",
                        maximized
                    ));
                }
            }
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                if window.label() == "main" && shell::read_prefs().tray && tray::hide(window.app_handle()) {
                    api.prevent_close();
                }
            }
            // Helper windows are independent reading surfaces. Closing one must
            // never end the app host or the conversation it is showing.
            if window.label() == "main" && matches!(event, tauri::WindowEvent::Destroyed) {
                stop_host(&window.app_handle().clone());
                window.app_handle().exit(0);
            }
        })
        .build(tauri::generate_context!())
        .unwrap_or_else(|e| desktoplog::startup_failed(&format!("the Strata application could not be built: {e}")))
        .run(|app, event| {
            #[cfg(target_os = "macos")]
            if let tauri::RunEvent::Reopen { .. } = event { shell::show_main(app); }
            if let tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit = event {
                stop_host(app);
            }
        });
}

/// Whether the window opens with the browser developer tools available (#5408): only when STRATA_DEVTOOLS is 1. A debug build has them anyway;
/// a release build has them compiled in (Cargo.toml) but off, so the packaged window behaves as it always did unless someone asks.
fn devtools_wanted(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// The one window, on the host's own origin so the page and its API share an origin exactly as the browser build does.
#[cfg_attr(windows, allow(unused_variables))]
fn open_window(app: &tauri::App, port: u16, shell_token: &str, start_minimized: bool) -> Result<(), Box<dyn std::error::Error>> {
    let origin = format!("http://127.0.0.1:{port}");
    let url = origin.parse().expect("a valid loopback URL");
    let builder = WebviewWindowBuilder::new(app, "main", WebviewUrl::External(url)).title("Strata").inner_size(1440.0, 920.0).min_inner_size(900.0, 600.0)
        .visible(!start_minimized)
        .devtools(devtools_wanted(std::env::var("STRATA_DEVTOOLS").ok().as_deref()))
        .initialization_script(window_token_script(port, &app.try_state::<WindowToken>().map(|t| t.0.clone()).unwrap_or_default()));
    // Integrated custom top window chrome on Windows (borderless with native shadow/Aero Snap) and macOS (overlay traffic lights);
    // Linux keeps native window-manager decorations so Wayland/X11 window controls and menus stay predictable.
    #[cfg(target_os = "windows")]
    let builder = {
        let args = renderer_choice::webview2_all_browser_args(
            std::env::var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS").ok().as_deref(),
            shell::read_prefs().window_drawing,
        );
        builder.decorations(false).shadow(true).additional_browser_args(&args)
    };
    #[cfg(target_os = "macos")]
    let builder = builder.title_bar_style(tauri::TitleBarStyle::Overlay).hidden_title(true);
    // Dropping pictures on the chat (QA report 1, item 4). Windows: the shell's own file-drop handler is off, because with it on the system hands
    // the dropped file to the shell and the page never sees it; with it off the page gets ordinary drag and drop events (app/host DropZone), as
    // in a browser. Linux and macOS: the page gets the drag events but WebKit gives it no files, so the handler stays on and the shell passes the
    // drop on (see drop_script and hand_over_drop below).
    #[cfg(windows)]
    let builder = builder.disable_drag_drop_handler();
    // WebKitGTK (2.50 to 2.52 at least) dereferences a null pointer in AcceleratedBackingStore::update in its UI process when a page calls
    // document.startViewTransition (the web process asks the UI process to enter accelerated compositing, and the backing store is not
    // there). The page itself does not call it on that engine (app/host/src/lib/router.ts), and this line keeps any other script from doing
    // it either: the API is simply absent, as in older WebKit versions.
    #[cfg(target_os = "linux")]
    let builder = builder.initialization_script(
        "try { Object.defineProperty(Document.prototype, 'startViewTransition', { value: undefined, configurable: true, writable: true }); } catch (e) {}",
    );
    #[cfg_attr(windows, allow(unused_variables))]
    let window = builder.on_page_load(|_, load| {
        if let Some(log) = desktoplog::run_log() {
            log.line("shell", &format!("main document {:?}", load.event()));
        }
    }).build()?;
    shell::init_window_geometry(&window, start_minimized);
    #[cfg(not(windows))]
    {
        let target = window.clone();
        let token = shell_token.to_string();
        window.on_webview_event(move |event| {
            if let tauri::WebviewEvent::DragDrop(drag) = event {
                match drag {
                    tauri::DragDropEvent::Enter { .. } => { let _ = target.eval(&drag_script("enter")); }
                    tauri::DragDropEvent::Leave => { let _ = target.eval(&drag_script("leave")); }
                    tauri::DragDropEvent::Drop { paths, .. } => {
                        let _ = target.eval(&drag_script("leave"));
                        let paths: Vec<String> = paths.iter().map(|p| p.to_string_lossy().into_owned()).collect();
                        hand_over_drop(target.clone(), port, token.clone(), paths);
                    }
                    _ => {}
                }
            }
        });
    }
    #[cfg(target_os = "linux")]
    hook_linux_drops(&window, port, shell_token);
    #[cfg(windows)]
    hook_renderer_failures(&window, port);
    Ok(())
}

/// Milliseconds since the first failure report or window (a clock that only goes forward, for the recovery limit).
#[cfg(not(target_os = "linux"))]
fn uptime_ms() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// The page's renderer is gone (#5079). Writes it to the run log, and, when the window needs the page again, loads it again through
/// `navigate` after a short wait: the same screen with `?recovery=1` the first time (the page then starts with the sidebar previews
/// closed once), the home screen the second time, and nothing after two in two minutes. The chats are the host's and are not touched.
#[cfg(not(target_os = "linux"))]
fn on_renderer_failure(origin: String, failure: recovery::Failure, detail: String, failed: Option<String>, navigate: impl FnOnce(String) + Send + 'static) {
    static GUARD: Mutex<recovery::Guard> = Mutex::new(recovery::Guard::new());
    let say = |text: &str| { if let Some(log) = desktoplog::run_log() { log.line("shell", text); } };
    say(&format!("the page's {} ({detail}); it was showing {}", failure.name(), failed.as_deref().unwrap_or("an unknown address")));
    let plan = match GUARD.lock() {
        Ok(mut guard) => recovery::plan(&mut guard, uptime_ms(), &origin, failure, failed.as_deref()),
        Err(_) => recovery::Plan::Stop,
    };
    match plan {
        recovery::Plan::Ignore => {}
        recovery::Plan::Stop => say("the renderer failed after two recoveries. Automatic recovery stopped. Choose Reload window in the tray or native menu"),
        recovery::Plan::Reload { attempt, url } => {
            say(&format!("loading the page again (recovery {attempt}): {url}"));
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(recovery::RELOAD_DELAY_MS));
                navigate(url);
            });
        }
    }
}

/// Windows: WebView2 tells the shell when a process of the page fails; the page's renderer dying is recovered by on_renderer_failure.
#[cfg(windows)]
fn hook_renderer_failures(window: &tauri::WebviewWindow, port: u16) {
    use webview2_com::Microsoft::Web::WebView2::Win32::{ICoreWebView2ProcessFailedEventArgs2, COREWEBVIEW2_PROCESS_FAILED_KIND};
    use webview2_com::{take_pwstr, ProcessFailedEventHandler};
    use windows_core::{Interface, PWSTR};
    let target = window.clone();
    let origin = format!("http://127.0.0.1:{port}");
    let _ = window.with_webview(move |platform| unsafe {
        let Ok(core) = platform.controller().CoreWebView2() else { return };
        let handler = ProcessFailedEventHandler::create(Box::new(move |sender, args| {
            let Some(args) = args else { return Ok(()) };
            let mut kind = COREWEBVIEW2_PROCESS_FAILED_KIND::default();
            args.ProcessFailedKind(&mut kind)?;
            let mut detail = format!("kind {}", kind.0);
            if let Ok(more) = args.cast::<ICoreWebView2ProcessFailedEventArgs2>() {
                let mut reason = Default::default();
                let mut exit_code = 0i32;
                if more.Reason(&mut reason).is_ok() { detail = format!("{detail}, reason {}", recovery::reason_name(reason.0)); }
                if more.ExitCode(&mut exit_code).is_ok() { detail = format!("{detail}, exit code {exit_code:#x}"); }
            }
            let failed = sender.and_then(|view| {
                let mut source = PWSTR::null();
                view.Source(&mut source).ok()?;
                Some(take_pwstr(source))
            });
            let window = target.clone();
            on_renderer_failure(origin.clone(), recovery::Failure::from_webview2(kind.0), detail, failed, move |url| {
                if let Ok(url) = url.parse::<tauri::Url>() { let _ = window.navigate(url); }
            });
            Ok(())
        }));
        let mut token = 0i64;
        let _ = core.add_ProcessFailed(&handler, &mut token);
    });
}

/// A file:// address from a drag, as a path (percent-escapes decoded); anything else (http, mailto, text) is not a dropped file.
#[cfg_attr(windows, allow(dead_code))]
fn file_uri_to_path(uri: &str) -> Option<String> {
    let rest = uri.trim().strip_prefix("file://")?;
    // file://host/path: only an empty or local host is a file on this computer
    let rest = match rest.find('/') { Some(0) => rest, Some(i) if rest[..i].eq_ignore_ascii_case("localhost") => &rest[i..], _ => return None };
    let bytes = rest.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Some(v) = std::str::from_utf8(&bytes[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok()) { out.push(v); i += 3; continue; }
        }
        out.push(bytes[i]);
        i += 1;
    }
    let path = String::from_utf8(out).ok()?;
    if path.contains('\0') { None } else { Some(path) }
}

/// Linux: WebKitGTK 2.52 gives the page a file drag without the files, and the window library's own drop handler never sees one, so the
/// shell reads the drop itself from the GTK drag signals of the page widget: the file:// addresses arrive with the drag data, the drop hands
/// them to the host exactly as the other systems do (hand_over_drop), and the page shows its drop box meanwhile (QA, drop on the chat).
#[cfg(target_os = "linux")]
fn hook_linux_drops(window: &tauri::WebviewWindow, port: u16, token: &str) {
    use gtk::prelude::*;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    let target = window.clone();
    let token = token.to_string();
    let _ = window.with_webview(move |platform| {
        let view = platform.inner();
        let paths: Rc<RefCell<Vec<String>>> = Rc::new(RefCell::new(Vec::new()));
        let hovering = Rc::new(Cell::new(false));
        let generation = Rc::new(Cell::new(0u32));
        {
            let (paths, hovering, generation, target) = (paths.clone(), hovering.clone(), generation.clone(), target.clone());
            view.connect_drag_data_received(move |_, _, _, _, data, _, _| {
                let list: Vec<String> = data.uris().iter().filter_map(|u| file_uri_to_path(u.as_str())).collect();
                if list.is_empty() { return; }
                *paths.borrow_mut() = list;
                generation.set(generation.get() + 1);
                if !hovering.replace(true) { let _ = target.eval(&drag_script("enter")); }
            });
        }
        {
            // WebKit only accepts a drag when the page says so, and the page is not given the files: once the addresses of a file drag are known,
            // the shell accepts it (as a copy) itself, so GTK goes on to deliver the drop.
            let paths = paths.clone();
            view.connect_drag_motion(move |_, ctx, _, _, time| {
                if paths.borrow().is_empty() { return false; }
                ctx.drag_status(gtk::gdk::DragAction::COPY, time);
                true
            });
        }
        {
            let (paths, hovering, generation, target) = (paths.clone(), hovering.clone(), generation.clone(), target.clone());
            let token = token.clone();
            view.connect_drag_drop(move |_, ctx, _, _, time| {
                generation.set(generation.get() + 1);
                let list = std::mem::take(&mut *paths.borrow_mut());
                if list.is_empty() { return false; }   // not a file: the page deals with it
                hovering.set(false);
                ctx.drop_finish(true, time);
                let _ = target.eval(&drag_script("leave"));
                hand_over_drop(target.clone(), port, token.clone(), list);
                true
            });
        }
        {
            let (paths, hovering, target, token) = (paths.clone(), hovering.clone(), target.clone(), token.clone());
            view.connect_drag_leave(move |widget, _, _| {
                // WebKit's own handling of a drop never reaches this widget's drop signal, but GTK does say "leave" at the moment of the drop:
                // a leave with every mouse button already up (and a file drag known) is the drop. A leave with the button still down is the
                // pointer going out of the window.
                if hovering.get() && !paths.borrow().is_empty() && pointer_buttons_up(widget) {
                    let list = std::mem::take(&mut *paths.borrow_mut());
                    hovering.set(false);
                    let _ = target.eval(&drag_script("leave"));
                    hand_over_drop(target.clone(), port, token.clone(), list);
                }
            });
        }
        view.connect_drag_leave(move |_, _, _| {
            // only a leave that nothing follows ends the drag (a drop is handled above and clears the state)
            let seen = generation.get();
            let (paths, hovering, generation, target) = (paths.clone(), hovering.clone(), generation.clone(), target.clone());
            gtk::glib::idle_add_local_once(move || {
                if generation.get() == seen && hovering.replace(false) {
                    paths.borrow_mut().clear();
                    let _ = target.eval(&drag_script("leave"));
                }
            });
        });
    });
}

/// True when no mouse button is held down (GTK drag drop: the button is already up when the drop arrives).
#[cfg(target_os = "linux")]
fn pointer_buttons_up(widget: &webkit2gtk::WebView) -> bool {
    use gtk::prelude::*;
    let Some(window) = widget.window() else { return false };
    let Some(pointer) = gtk::gdk::Display::default().and_then(|d| d.default_seat()).and_then(|s| s.pointer()) else { return false };
    let (_, _, _, mask) = window.device_position(&pointer);
    !mask.intersects(gtk::gdk::ModifierType::BUTTON1_MASK | gtk::gdk::ModifierType::BUTTON2_MASK | gtk::gdk::ModifierType::BUTTON3_MASK)
}

/// The script that tells the page a file drag is over the window (`state` is "enter" or "leave"); the page shows its drop box (app/host DropZone).
#[cfg_attr(windows, allow(dead_code))]
fn drag_script(state: &str) -> String {
    format!("window.dispatchEvent(new CustomEvent('strata:native-drag', {{ detail: '{state}' }}));")
}

/// The script that tells the page which dropped files the host holds for it (`files_json` is the host's own JSON array of { id, name, type, size }).
#[cfg_attr(windows, allow(dead_code))]
fn drop_script(files_json: &str) -> String {
    format!("window.dispatchEvent(new CustomEvent('strata:native-drop', {{ detail: {files_json} }}));")
}

/// The files of one drop, by path, to the host (which reads them and keeps each for the page to fetch once); then the page is told.
/// Off the window's own thread, so the window never waits for a big picture to be read.
#[cfg(not(windows))]
fn hand_over_drop(window: tauri::WebviewWindow, port: u16, token: String, paths: Vec<String>) {
    std::thread::spawn(move || {
        // Keep multi-GB weights out of the attachment bridge. Only the local
        // import screen receives this path. Its scan is read-only until review.
        if let [path] = paths.as_slice() {
            let file = std::path::Path::new(path);
            let model = file.extension().and_then(|s| s.to_str())
                .is_some_and(|s| s.eq_ignore_ascii_case("gguf") || s.eq_ignore_ascii_case("strata"));
            if model || file.is_dir() {
                let value = serde_json::json!(path);
                let _ = window.eval(&format!(
                    r#"if (location.origin === 'http://127.0.0.1:{port}' && ['#/models/local-import','#/models/local-builds','#/models/local'].includes(location.hash.split('?')[0])) {{
                        window.dispatchEvent(new CustomEvent('strata:model-drop', {{detail: {value}}}));
                    }}"#
                ));
                return;
            }
        }
        let body = serde_json::json!({ "paths": paths }).to_string();
        let answer = http_request_body(
            "POST",
            &format!("http://127.0.0.1:{port}/api/app/drop"),
            &[("x-strata-shutdown", token.as_str()), ("content-type", "application/json")],
            Some(&body),
        );
        let files = match answer {
            Ok((status, text)) if status.contains(" 200") => serde_json::from_str::<serde_json::Value>(&text).ok().and_then(|v| v.get("files").cloned()),
            Ok((status, _)) => { eprintln!("[strata] the host did not take the dropped files: {status}"); None }
            Err(e) => { eprintln!("[strata] the dropped files could not be handed to the host: {e}"); None }
        };
        let json = files.map(|f| f.to_string()).unwrap_or_else(|| "[]".to_string());
        let _ = window.eval(&drop_script(&json));
    });
}

/// Linux window process: shows the page of the host the shell started and registers the app updater with it. It starts no host and
/// stops nothing: when the window closes it just exits, and the shell stops the host. If WebKit crashes this process, only this
/// process dies; the shell moves to browser mode.
#[cfg(target_os = "linux")]
fn run_window_process() -> ! {
    let port: u16 = std::env::var("STRATA_WINDOW_PORT").ok().and_then(|v| v.parse().ok()).unwrap_or(PREFERRED_PORT);
    let token = std::env::var("STRATA_SHUTDOWN_TOKEN").unwrap_or_default();
    let window_token = std::env::var("STRATA_WINDOW_TOKEN").unwrap_or_default();
    std::env::remove_var("STRATA_WINDOW_TOKEN");
    // A way to prove the safety net on a computer where the window works (tests only): this process dies the way a WebKit crash does.
    if std::env::var_os("STRATA_WINDOW_TEST_CRASH").is_some() {
        eprintln!("[strata] STRATA_WINDOW_TEST_CRASH is set: the window process aborts on purpose.");
        std::process::abort();
    }
    // WebKitGTK aborts while it draws a COLRv1 colour emoji font (fontguard.rs, #4533): this process is told to leave that font out. Only this
    // process, and before WebKit starts its own: the host, the engine and the agent keep the fonts the person chose.
    {
        let env = |k: &str| std::env::var(k).ok();
        let dirs = fontguard::font_dirs(&env);
        if let Some(conf) = fontguard::config_for(&env, &desktoplog::data_dir().join("fonts"), &dirs, Path::new(fontguard::SYSTEM_CONFIG)) {
            std::env::set_var("FONTCONFIG_FILE", conf);
        }
    }
    // The AppImage names its GTK image-loader and input-method modules by bare file name; where that finds nothing the window aborts at the first SVG icon (#8031, #8580, #7607).
    // The caches are copied with absolute paths and the variables the AppImage set are pointed at the copies (modulecache.rs). Only this process, before GTK starts.
    {
        let env = |k: &str| std::env::var(k).ok();
        for (var, file) in modulecache::fixes(&env, &desktoplog::data_dir().join("module-caches")) {
            std::env::set_var(var, file);
        }
    }
    // The shell is this process's parent: when it is gone (killed, crashed, logged off) the window goes too.
    let parent = std::os::unix::process::parent_id();
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_secs(1));
        if std::os::unix::process::parent_id() != parent {
            std::process::exit(0);
        }
    });
    tauri::Builder::default()
        // First, as the plugin requires: a second window process ends here after telling the open window to show itself.
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            shell::show_main(app);
        }))
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(WindowToken(window_token))
        .setup(move |app| {
            // The signed app updater (Tauri) is reached by the host through a token-protected loopback bridge; tell the host where it is.
            let bridge_token = random_token();
            if let Some(bridge) = updater::start(app.handle(), bridge_token, port) {
                let body = serde_json::json!({ "bridge": { "url": bridge.url, "token": bridge.token } }).to_string();
                if let Err(e) = http_request_body(
                    "POST",
                    &format!("http://127.0.0.1:{port}/api/control/ui"),
                    &[("x-strata-shutdown", token.as_str()), ("content-type", "application/json")],
                    Some(&body),
                ) {
                    eprintln!("[strata] the app updater could not be registered with the host: {e}");
                }
            }
            let prefs = shell::read_prefs();
            let start_min = prefs.start_minimized || std::env::var("STRATA_START_MINIMIZED").ok().as_deref() == Some("1");
            open_window(app, port, &token, start_min)?;
            tray::setup(app.handle(), port);
            if start_min {
                shell::apply_start_minimized(app.handle(), prefs.minimize);
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            tray::window_event(window, event);
            if window.label() == "main"
                && matches!(
                    event,
                    tauri::WindowEvent::Moved(_)
                        | tauri::WindowEvent::Resized(_)
                        | tauri::WindowEvent::Focused(true)
                )
            {
                shell::on_window_geometry_event(window);
            }
            if window.label() == "main" && matches!(event, tauri::WindowEvent::Focused(true)) {
                if let Some(webview) = window.app_handle().get_webview_window("main") {
                    let _ = webview.eval(WINDOW_FOCUS_SCRIPT);
                }
            }
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                if window.label() == "main" && shell::read_prefs().tray && tray::hide(window.app_handle()) {
                    api.prevent_close();
                }
            }
            if window.label() == "main" && matches!(event, tauri::WindowEvent::Destroyed) {
                window.app_handle().exit(0);
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building the Strata application")
        .run(|_app, _event| {});
    std::process::exit(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn developer_tools_are_off_unless_asked_for() {
        assert!(!devtools_wanted(None));
        for off in ["", "0", "true", "yes", "on", "11"] { assert!(!devtools_wanted(Some(off)), "{off}"); }
        assert!(devtools_wanted(Some("1")));
        assert!(devtools_wanted(Some(" 1 ")));
    }

    #[test]
    fn dropped_file_addresses_become_paths_and_nothing_else_does() {
        assert_eq!(file_uri_to_path("file:///home/me/My%20Pictures/a%2Bb.png").as_deref(), Some("/home/me/My Pictures/a+b.png"));
        assert_eq!(file_uri_to_path("file://localhost/tmp/x.txt").as_deref(), Some("/tmp/x.txt"));
        assert_eq!(file_uri_to_path("  file:///tmp/%C4%8C.txt\r\n").as_deref(), Some("/tmp/\u{10C}.txt"));
        for bad in ["http://example.com/a.png", "file://otherhost/tmp/x", "mailto:a@b.c", "/tmp/plain", "file://", "file:///tmp/a%00b"] { assert_eq!(file_uri_to_path(bad), None, "{bad}"); }
        assert_eq!(file_uri_to_path("file:///100%").as_deref(), Some("/100%"));
    }

    #[test]
    fn the_scripts_the_shell_sends_the_page_for_a_file_drop() {
        assert_eq!(drag_script("enter"), "window.dispatchEvent(new CustomEvent('strata:native-drag', { detail: 'enter' }));");
        let files = r#"[{"id":"a","name":"x.png","type":"image/png","size":3}]"#;
        let script = drop_script(files);
        assert!(script.starts_with("window.dispatchEvent(new CustomEvent('strata:native-drop', { detail: [{"));
        assert!(script.contains("x.png") && script.ends_with("}));"));
    }

    #[test]
    fn window_focus_script_dispatches_strata_window_focus_event() {
        assert_eq!(WINDOW_FOCUS_SCRIPT, "window.dispatchEvent(new Event('strata:window-focus'));");
    }

    /// A loopback server that answers every request with `body` as a 200 (what a Strata model server or the App Host does on /api/health).
    fn answer_with(body: &'static str) -> u16 {
        use std::io::{Read, Write};
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf);
                let _ = stream.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body).as_bytes());
            }
        });
        port
    }

    #[test]
    fn a_terminal_model_server_on_the_port_is_not_taken_for_the_host() {
        // #6278: `strata launch`'s server answers 200 on /api/health too; only the App Host's own answer counts.
        let server = answer_with(r#"{"status": "ok", "model": "swift-1.5-iq3_xxs", "api_key": true, "service": "strata"}"#);
        assert_eq!(health_answer(server), identity::Answer::ModelServer);
        assert!(wait_for_health(server, Duration::from_millis(600), || None).is_err());
        let host = answer_with(r#"{"ok":true,"uptimeSec":2,"backend":"none","engine":null,"clients":0}"#);
        assert_eq!(health_answer(host), identity::Answer::AppHost);
        assert!(wait_for_health(host, Duration::from_secs(5), || None).is_ok());
    }

    #[test]
    fn a_host_that_attached_to_an_earlier_one_is_not_a_failed_start() {
        // #8819: a host that left with a failure ends the wait now; one that left with exit code 0 (an App Host already answers on the port) gets 5 s for that answer.
        let t0 = Instant::now();
        let mut since = None;
        assert!(host_exit_verdict(false, "exit status exit code: 1", &mut since, t0).is_some());
        assert!(since.is_none());
        assert!(host_exit_verdict(true, "exit status exit code: 0", &mut since, t0).is_none());
        assert!(host_exit_verdict(true, "exit status exit code: 0", &mut since, t0 + Duration::from_secs(4)).is_none());
        let late = host_exit_verdict(true, "exit status exit code: 0", &mut since, t0 + Duration::from_secs(6)).unwrap();
        assert!(late.contains("no host answered"), "{late}");
        // and the wait itself returns Ok as soon as the earlier host answers, although the child it started has already ended
        let host = answer_with(r#"{"ok":true,"uptimeSec":2,"backend":"none","engine":null,"clients":0}"#);
        let mut seen = None;
        assert!(wait_for_health(host, Duration::from_secs(5), || host_exit_verdict(true, "exit status exit code: 0", &mut seen, Instant::now())).is_ok());
    }

    #[test]
    fn the_window_origin_is_stable_unless_the_port_is_taken() {
        // free (or already ours from a previous run): the same port every launch, so browser storage survives a restart
        let first = pick_stable_port().unwrap();
        let second = pick_stable_port().unwrap();
        if first == PREFERRED_PORT {
            // (when another program already holds the preferred port, as an installed Strata does on a dev PC, every call falls back to a fresh port)
            assert_eq!(first, second);
        }
        // held by another program: a different free port, not a failure
        if first == PREFERRED_PORT {
            let held = TcpListener::bind(("127.0.0.1", PREFERRED_PORT)).unwrap();
            let fallback = pick_stable_port().unwrap();
            assert_ne!(fallback, PREFERRED_PORT);
            drop(held);
        }
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("strata-desktop-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn bundled_node_uses_the_platform_file_name() {
        let res = scratch("node");
        assert!(node_binary(&res).is_err());
        let dir = res.join("node");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(NODE_EXE), b"").unwrap();
        assert_eq!(node_binary(&res).unwrap(), dir.join(NODE_EXE));
        assert_eq!(NODE_EXE, if cfg!(windows) { "node.exe" } else { "node" });
        let _ = std::fs::remove_dir_all(&res);
    }

    #[test]
    fn verbatim_windows_paths_are_made_plain() {
        assert_eq!(plain_path(PathBuf::from(r"\\?\C:\a\b")), PathBuf::from(r"C:\a\b"));
        assert_eq!(
            plain_path(PathBuf::from(r"\\?\UNC\srv\share\x")),
            PathBuf::from(r"\\srv\share\x")
        );
        assert_eq!(plain_path(PathBuf::from("/usr/lib/Strata")), PathBuf::from("/usr/lib/Strata"));
    }

    #[test]
    fn control_is_found_only_when_whole() {
        let res = scratch("control");
        assert!(control_dir(&res).is_none());
        let dir = res.join("control");
        let py = if cfg!(windows) { dir.join("python").join("python.exe") } else { dir.join("python").join("bin").join("python3") };
        std::fs::create_dir_all(py.parent().unwrap()).unwrap();
        std::fs::write(&py, b"").unwrap();
        assert!(control_dir(&res).is_none(), "no strata.py yet");
        std::fs::write(dir.join("strata.py"), b"").unwrap();
        assert_eq!(control_dir(&res), Some(dir));
        let _ = std::fs::remove_dir_all(&res);
    }

    #[cfg(windows)]
    #[test]
    fn a_process_in_the_job_ends_when_the_job_is_closed() {
        use std::os::windows::io::AsRawHandle;
        let job = job::Job::kill_on_close().expect("a job object");
        let mut child = Command::new("ping").args(["-n", "120", "127.0.0.1"]).stdout(Stdio::null()).spawn().expect("ping");
        assert!(job.assign_raw(child.as_raw_handle() as *mut std::ffi::c_void), "the child joins the job");
        assert!(child.try_wait().unwrap().is_none(), "it runs while the job is open");
        drop(job); // what the system does when the app ends, by any route
        let deadline = Instant::now() + Duration::from_secs(10);
        while child.try_wait().unwrap().is_none() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
        }
        let ended = child.try_wait().unwrap().is_some();
        if !ended {
            let _ = child.kill();
        }
        assert!(ended, "closing the job must end its processes");
    }

    #[test]
    fn the_shells_wait_for_the_host_exceeds_the_hosts_own_deadline_and_stays_bounded() {
        // the host ends itself after 45 s (server/index.mjs); the shell must wait longer than that, but not for ever
        assert!(HOST_STOP_SECONDS > 45 && HOST_STOP_SECONDS <= 90);
    }

    #[test]
    fn the_window_secret_goes_to_the_apps_own_address_only() {
        let script = window_token_script(47831, &"ab".repeat(32));
        assert!(script.contains("location.origin === 'http://127.0.0.1:47831' && window === window.top"), "{script}");
        assert!(script.contains(&"ab".repeat(32)));
        assert_eq!(window_token_script(47831, ""), "");
        assert_eq!(window_token_script(47831, "'); alert(1); ('"), "", "only what random_token makes goes into the script");
    }

    #[test]
    fn shutdown_tokens_are_long_and_different() {
        let (a, b) = (random_token(), random_token());
        assert_eq!(a.len(), 64);
        assert_ne!(a, b);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn a_bare_node_is_not_taken_for_the_windows_runtime() {
        if !cfg!(windows) {
            return;
        }
        let res = scratch("bare");
        let dir = res.join("node");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("node"), b"").unwrap();
        assert!(node_binary(&res).is_err());
        let _ = std::fs::remove_dir_all(&res);
    }

    #[test]
    fn packaged_resources_are_found_for_each_platform_layout() {
        let root = scratch("layout");
        for (exe_rel, res_rel) in [
            ("Contents/MacOS/strata-desktop", "Contents/Resources"),
            ("install/strata-desktop.exe", "install"),
            ("usr/bin/strata-desktop", "usr/lib/Strata"),
        ] {
            let exe = root.join(exe_rel);
            let res = root.join(res_rel);
            assert!(packaged_resource_dir(&exe).is_none(), "{exe_rel}");
            let server = res.join("host").join("server");
            std::fs::create_dir_all(&server).unwrap();
            std::fs::write(server.join("index.mjs"), b"").unwrap();
            assert_eq!(packaged_resource_dir(&exe), Some(res), "{exe_rel}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_host_command_listens_on_loopback_only_and_carries_the_shutdown_secret() {
        let res = scratch("hostcmd");
        let server = res.join("host").join("server");
        std::fs::create_dir_all(&server).unwrap();
        std::fs::write(server.join("index.mjs"), b"").unwrap();
        std::fs::create_dir_all(res.join("host").join("dist")).unwrap();
        std::fs::create_dir_all(res.join("node")).unwrap();
        std::fs::write(res.join("node").join(NODE_EXE), b"").unwrap();
        // a caller's environment must not widen the bind address: the command sets it itself
        std::env::set_var("STRATA_BIND", "0.0.0.0");
        std::env::set_var("STRATA_WINDOW_TOKEN", "of the caller");
        let cmd = host_command(&res, 47831, "s3cret", "abc123").expect("a host command");
        let browser = host_command(&res, 47831, "s3cret", "").expect("a host command for a browser");
        std::env::remove_var("STRATA_BIND");
        std::env::remove_var("STRATA_WINDOW_TOKEN");
        let window_token = |c: &Command| c.get_envs().find(|(k, _)| *k == "STRATA_WINDOW_TOKEN").map(|(_, v)| v.map(|v| v.to_string_lossy().into_owned()));
        assert_eq!(window_token(&cmd), Some(Some("abc123".into())));
        assert_eq!(window_token(&browser), Some(None), "an ordinary browser is given no secret, and the caller's is not passed on");
        let env: std::collections::HashMap<String, String> = cmd
            .get_envs()
            .filter_map(|(k, v)| Some((k.to_string_lossy().into_owned(), v?.to_string_lossy().into_owned())))
            .collect();
        assert_eq!(env.get("STRATA_BIND").map(String::as_str), Some("127.0.0.1"));
        assert_eq!(env.get("STRATA_PORT").map(String::as_str), Some("47831"));
        assert_eq!(env.get("STRATA_SHUTDOWN_TOKEN").map(String::as_str), Some("s3cret"));
        assert_eq!(env.get("STRATA_PACKAGED").map(String::as_str), Some("1"));
        assert_eq!(env.get("STRATA_NO_ACQUIRE").map(String::as_str), Some("1"));
        assert_eq!(env.get("NODE_USE_ENV_PROXY").map(String::as_str), Some("1"));
        let no_proxy = env.get("NO_PROXY").map(String::as_str).unwrap_or("");
        assert!(no_proxy.contains("127.0.0.1") && no_proxy.contains("localhost") && no_proxy.contains("::1"), "{no_proxy}");
        assert!(env.get("STRATA_DIST").unwrap().ends_with("dist"));
        // a layout without the built UI or the host is refused in plain words
        assert!(host_command(&scratch("empty"), 1, "x", "").unwrap_err().contains("App Host entry is missing"));
        let _ = std::fs::remove_dir_all(&res);
    }

    #[test]
    fn merge_no_proxy_preserves_existing_entries_and_adds_loopback() {
        assert_eq!(
            merge_no_proxy(Some(".corp.local,localhost"), &[".internal".to_string()]),
            ".corp.local,localhost,127.0.0.1,::1,.internal"
        );
        assert_eq!(merge_no_proxy(None, &[]), "127.0.0.1,localhost,::1");
    }

    #[test]
    fn permission_denied_port_skips_tcp_probes_and_fast_occupancy_check_works() {
        let t0 = Instant::now();
        let notice = port_conflict_notice(47831, 51234, std::io::ErrorKind::PermissionDenied);
        assert_eq!(notice, "reserved:47831:51234");
        assert!(t0.elapsed() < Duration::from_millis(20));

        let held = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = held.local_addr().unwrap().port();
        assert!(port_is_bound(port));
        drop(held);
        assert!(!port_is_bound(port));
    }

    #[test]
    fn port_is_bound_never_steals_port_from_concurrent_binder() {
        // #12475: polling port_is_bound must never bind the port itself or race with the App Host's listen().
        let probe = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);

        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = done.clone();
        let poller = std::thread::spawn(move || {
            while !flag.load(std::sync::atomic::Ordering::Acquire) {
                let _ = port_is_bound(port);
            }
        });
        for _ in 0..10 {
            let listener = TcpListener::bind(("127.0.0.1", port))
                .expect("port_is_bound must never race with TcpListener::bind");
            assert!(port_is_bound(port));
            drop(listener);
        }
        done.store(true, std::sync::atomic::Ordering::Release);
        let _ = poller.join();
    }
}
