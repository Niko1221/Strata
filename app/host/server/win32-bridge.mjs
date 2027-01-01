/**
 * Loopback client for the Tauri desktop shell's native Win32 bridge (`app/desktop/src-tauri/src/win32_bridge.rs`).
 * Returns null gracefully when running outside the packaged desktop shell (browser mode, tests, non-Windows).
 */
import { spawnSync } from 'node:child_process';

const LOOPBACK = /^http:\/\/(?:127\.0\.0\.1|localhost):\d+\/?$/i;

export function win32BridgeConfig(env = process.env) {
  const url = String(env?.STRATA_SHELL_BRIDGE ?? '').trim().replace(/\/+$/, '');
  const token = String(env?.STRATA_SHELL_TOKEN ?? '').trim();
  if (!url || !token || !LOOPBACK.test(url)) return null;
  return { url, token };
}

export function hasWin32Bridge(env = process.env) {
  return win32BridgeConfig(env) !== null;
}

/**
 * Call a `/shell/*` Win32 bridge route asynchronously. Resolves parsed JSON or null when unavailable.
 */
export async function win32BridgeRequest(path, { method = 'GET', body, timeoutMs = 15_000, env = process.env, fetcher = fetch, onTimeout } = {}) {
  const cfg = win32BridgeConfig(env);
  if (!cfg) return null;
  const controller = typeof AbortController === 'function' && timeoutMs > 0 ? new AbortController() : null;
  const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;
  timer?.unref?.();
  try {
    const headers = { authorization: `Bearer ${cfg.token}` };
    const init = { method, headers, ...(controller ? { signal: controller.signal } : {}) };
    if (body !== undefined) {
      headers['content-type'] = 'application/json';
      init.body = JSON.stringify(body);
    }
    const res = await fetcher(`${cfg.url}${path}`, init);
    if (!res?.ok) return null;
    return await res.json();
  } catch (err) {
    if (controller?.signal.aborted || err?.name === 'AbortError') onTimeout?.();
    return null;
  } finally {
    if (timer) clearTimeout(timer);
  }
}

/**
 * Synchronous loopback call to the Win32 bridge (used only by synchronous crash-cleanup helpers like `stopStaleAgent`).
 * Uses Node's own `process.execPath` (never PowerShell, never depends on PATH).
 */
export function win32BridgeSync(path, { method = 'GET', body, timeoutMs = 5_000, env = process.env } = {}) {
  const cfg = win32BridgeConfig(env);
  if (!cfg) return null;
  const payload = body === undefined ? '' : JSON.stringify(body);
  const script = [
    'const http = require("node:http");',
    'const u = new URL(process.env.STRATA_B_URL);',
    'const body = process.env.STRATA_B_BODY || "";',
    'const headers = { authorization: "Bearer " + process.env.STRATA_B_TOK };',
    'if (body) { headers["content-type"] = "application/json"; headers["content-length"] = Buffer.byteLength(body); }',
    'const req = http.request({ hostname: u.hostname, port: u.port, path: u.pathname + u.search, method: process.env.STRATA_B_METHOD || "GET", headers }, res => {',
    '  let out = ""; res.setEncoding("utf8"); res.on("data", c => out += c);',
    '  res.on("end", () => { if (res.statusCode >= 200 && res.statusCode < 300) process.stdout.write(out); else process.exitCode = 1; });',
    '});',
    'req.on("error", () => { process.exitCode = 1; });',
    'if (body) req.write(body);',
    'req.end();',
  ].join('');
  try {
    const r = spawnSync(process.execPath, ['-e', script], {
      encoding: 'utf8',
      windowsHide: true,
      timeout: timeoutMs,
      env: {
        SystemRoot: env?.SystemRoot ?? process.env.SystemRoot ?? 'C:\\Windows',
        STRATA_B_URL: `${cfg.url}${path}`,
        STRATA_B_TOK: cfg.token,
        STRATA_B_METHOD: method,
        STRATA_B_BODY: payload,
      },
    });
    if (r.status !== 0 || !r.stdout) return null;
    return JSON.parse(r.stdout);
  } catch {
    return null;
  }
}
