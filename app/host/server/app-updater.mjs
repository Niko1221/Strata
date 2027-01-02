/**
 * The App Host's client of the desktop shell's update bridge.
 *
 * The desktop app updates itself with Tauri's signed updater, which lives in the Rust shell (app/desktop/src-tauri). The
 * UI is served by this host, so it cannot call the shell directly; the shell opens a loopback listener, protected by a
 * random token it hands only to this host (STRATA_SHELL_BRIDGE, STRATA_SHELL_TOKEN), and this module is its client.
 * Outside the desktop app (a browser, a test, a source checkout) there is no bridge and `createAppUpdater` returns null.
 *
 * The shell does the checking against the signed feed (its own minisign key) and the installing; nothing here downloads
 * anything. These calls happen only for an explicit "Update" or "Check for updates", never when the host starts.
 */

/** The shell did not answer at all (its address is closed, reset or silent), as opposed to answering with an error. */
export function connectionLost(error) {
  const text = [error?.name, error?.message, error?.cause?.code, error?.cause?.message].filter(x => typeof x === 'string').join(' ');
  return /fetch failed|ECONNREFUSED|ECONNRESET|EPIPE|socket hang up|terminated|TimeoutError|AbortError|other side closed/i.test(text);
}

export function createAppUpdater({ env = process.env, fetcher = fetch, sleep = ms => new Promise(r => setTimeout(r, ms)) } = {}) {
  const base = env.STRATA_SHELL_BRIDGE;
  const token = env.STRATA_SHELL_TOKEN;
  if (!base || !token || !/^http:\/\/127\.0\.0\.1:\d+$/.test(base)) return null;
  async function call(path, method = 'GET', timeoutMs = 120_000, fallback = 'The Strata app could not check for updates') {
    const response = await fetcher(`${base}${path}`, { method, headers: { authorization: `Bearer ${token}` }, signal: AbortSignal.timeout(timeoutMs) });
    let body = null;
    try { body = await response.json(); } catch { /* no body */ }
    if (!response.ok) throw Object.assign(new Error(body?.error ?? `${fallback} (${response.status}).`), { status: response.status });
    return body;
  }
  /** The shell says an update is already running (409): an earlier press, or a job of an earlier host, started it. It is joined, not failed. */
  const alreadyRunning = error => error?.status === 409 && /already running/i.test(String(error?.message ?? ''));
  return {
    tray: (flags) => flags ? call(`/shell/tray?${new URLSearchParams(flags)}`, 'POST', 5000) : call('/shell/tray', 'GET', 5000),
    windowState: () => call('/shell/window', 'GET', 5000, 'The Strata window state is unavailable'),
    windowAction: (action) => call(`/shell/window?${new URLSearchParams({ action })}`, 'POST', 5000, 'The Strata window could not run that action'),
    openHelper: (sessionId, helperId, name) => call(
      `/shell/helper?${new URLSearchParams({ sessionId, helperId, name })}`, 'POST', 10_000,
      'The Strata app could not open the helper window',
    ),
    openMonitorWindow: () => call(
      '/shell/monitor-window', 'POST', 10_000,
      'The Strata app could not open the monitor window',
    ),
    setAutoStart: (enabled) => call(
      `/shell/autostart?enabled=${enabled === true ? '1' : '0'}`, 'POST', 5000,
      'Strata could not update its login startup setting',
    ),
    /** { available, version, current, notes } from the shell's updater (separately signed review, if available). */
    check: () => call('/app-update/check'),
    /**
     * Download and minisign-verify the app update into memory without stopping the host or exiting,
     * so models and active chats keep running until the download is 100% ready.
     */
    async download({ packageId, onProgress = () => {}, signal = null, pollMs = 500 } = {}) {
      /* A download that an earlier try left running in the shell answers 409 "already running" for as long as it runs: before, every press of Update failed with that
         sentence until the app was restarted. The running download is the one wanted, so its progress is followed instead. */
      let initial = null;
      try { initial = await call('/app-update/download' + (packageId ? '?package=' + encodeURIComponent(packageId) : ''), 'POST'); }
      catch (error) { if (!alreadyRunning(error)) throw error; }
      if (initial?.state === 'staged' || initial?.state === 'done') return initial;
      for (;;) {
        if (signal?.aborted) throw new Error('The app update was stopped.');
        const status = await call('/app-update/status', 'GET', 15_000);
        onProgress(status);
        if (status.state === 'error') throw new Error(status.error ?? 'The app update download failed.');
        if (status.state === 'staged' || status.state === 'done') return status;
        await sleep(pollMs);
      }
    },
    /**
     * Apply a previously downloaded (`staged`) app update and restart Strata.
     */
    async apply({ packageId, onProgress = () => {}, signal = null, pollMs = 500, restartGraceMs = 20_000, now = () => Date.now() } = {}) {
      try { await call('/app-update/apply' + (packageId ? '?package=' + encodeURIComponent(packageId) : ''), 'POST'); }
      catch (error) { if (!alreadyRunning(error)) throw error; /* an install is already going on in the shell: follow it */ }
      let lostAt = null;
      for (;;) {
        if (signal?.aborted) throw new Error('The app update was stopped.');
        let status;
        try {
          status = await call('/app-update/status', 'GET', 15_000);
          lostAt = null;
        } catch (error) {
          if (!connectionLost(error)) throw error;
          lostAt ??= now();
          if (now() - lostAt >= restartGraceMs) throw error;
          await sleep(pollMs);
          continue;
        }
        onProgress(status);
        if (status.state === 'error') throw new Error(status.error ?? 'The app update failed.');
        if (status.state === 'done') return status;
        await sleep(pollMs);
      }
    },
    /**
     * Download, verify and install the app update. Resolves when the shell reports it finished; on Windows the installer ends
     * the app first, so the host may be stopped before this returns.
     */
    async install({ onProgress = () => {}, signal = null, pollMs = 500, restartGraceMs = 20_000, now = () => Date.now() } = {}) {
      await call('/app-update/install', 'POST');
      let lostAt = null;
      for (;;) {
        if (signal?.aborted) throw new Error('The app update was stopped.');
        let status;
        try {
          status = await call('/app-update/status', 'GET', 15_000);
          lostAt = null;
        } catch (error) {
          /* The installer ends the app when it starts (the shell, then this host): the shell's address stops answering while the update goes through. That is how
             a successful update ends here, not a failure ("update-strata failed: fetch failed" in the log after every successful app update, 0.2.16 N-A2). The host
             waits for its own end; only when it is still here after restartGraceMs is the lost connection the error. An answer from the shell (an error status) is
             never taken for this. */
          if (!connectionLost(error)) throw error;
          lostAt ??= now();
          if (now() - lostAt >= restartGraceMs) throw error;
          await sleep(pollMs);
          continue;
        }
        onProgress(status);
        if (status.state === 'error') throw new Error(status.error ?? 'The app update failed.');
        if (status.state === 'done') return status;
        await sleep(pollMs);
      }
    },
  };
}
