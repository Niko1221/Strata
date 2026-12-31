/**
 * Finds and probes a locally installed Cua Driver binary for desktop control.
 * Mirrors browser-probe.mjs: no PowerShell subprocesses, short TTL cache, safe failure modes.
 */
import { existsSync } from 'node:fs';
import { posix, win32 } from 'node:path';
import { spawnSync } from 'node:child_process';

const CUA_CACHE_TTL_MS = 60_000;
const PROBE_TIMEOUT_MS = 2_500;
const SEMVER_RE = /\b(\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?)\b/;
const cuaCache = new Map();

/** @returns {string[]} candidate cua-driver binary paths, best first */
export function cuaCandidates(platform = process.platform, env = process.env) {
  const explicit = [env?.CUA_DRIVER_PATH, env?.STRATA_CUA_DRIVER_PATH]
    .map(v => (typeof v === 'string' ? v.trim() : ''))
    .filter(Boolean);

  let defaults = [];
  if (platform === 'win32') {
    defaults = [
      env?.LOCALAPPDATA ? win32.join(env.LOCALAPPDATA, 'Programs', 'Cua', 'cua-driver', 'bin', 'cua-driver.exe') : '',
      env?.USERPROFILE ? win32.join(env.USERPROFILE, '.local', 'bin', 'cua-driver.exe') : '',
      env?.PROGRAMFILES ? win32.join(env.PROGRAMFILES, 'Cua', 'cua-driver', 'bin', 'cua-driver.exe') : '',
    ].filter(Boolean);
  } else if (platform === 'darwin') {
    defaults = [
      env?.HOME ? posix.join(env.HOME, '.local', 'bin', 'cua-driver') : '',
      '/opt/homebrew/bin/cua-driver',
      '/usr/local/bin/cua-driver',
      '/Applications/Cua Driver.app/Contents/MacOS/cua-driver',
    ].filter(Boolean);
  } else {
    defaults = [
      env?.HOME ? posix.join(env.HOME, '.local', 'bin', 'cua-driver') : '',
      '/usr/local/bin/cua-driver',
      '/usr/bin/cua-driver',
    ].filter(Boolean);
  }

  return [...new Set([...explicit, ...defaults])];
}

export function clearCuaCache() {
  cuaCache.clear();
}

function emptyResult() {
  return { found: false, path: null, version: null, mcpArgs: ['mcp'], supportsTextOnly: false };
}

function parseManifest(raw) {
  try {
    const parsed = JSON.parse(String(raw ?? ''));
    const mcpArgs = Array.isArray(parsed?.mcp_invocation?.args) && parsed.mcp_invocation.args.length
      ? parsed.mcp_invocation.args.map(String)
      : ['mcp'];
    const mcpCmd = Array.isArray(parsed?.subcommands)
      ? parsed.subcommands.find(sc => sc?.name === 'mcp')
      : null;
    const supportsTextOnly = Array.isArray(mcpCmd?.args)
      ? mcpCmd.args.some(arg => arg?.name === '--text-only')
      : false;
    const version = typeof parsed?.binary_version === 'string' && parsed.binary_version.trim()
      ? parsed.binary_version.trim()
      : null;
    return { mcpArgs, supportsTextOnly, version };
  } catch {
    return { mcpArgs: ['mcp'], supportsTextOnly: false, version: null };
  }
}

/**
 * Locate Cua Driver and inspect its version and manifest.
 * @returns {{found: boolean, path: string|null, version: string|null, mcpArgs: string[], supportsTextOnly: boolean}}
 */
export function findCuaDriver({
  platform = process.platform,
  env = process.env,
  customPath = '',
  exists = existsSync,
  spawnImpl = spawnSync,
  cache = exists === existsSync && spawnImpl === spawnSync,
  now = Date.now,
} = {}) {
  const override = typeof customPath === 'string' ? customPath.trim() : '';
  const cacheKey = cache
    ? `${platform}|${override}|${env?.CUA_DRIVER_PATH ?? ''}|${env?.STRATA_CUA_DRIVER_PATH ?? ''}|${env?.LOCALAPPDATA ?? ''}|${env?.PATH ?? ''}`
    : null;
  if (cacheKey) {
    const cached = cuaCache.get(cacheKey);
    if (cached && now() - cached.at < CUA_CACHE_TTL_MS) {
      return { ...cached.value, mcpArgs: [...cached.value.mcpArgs] };
    }
  }

  let binaryPath = null;
  if (override) {
    binaryPath = exists(override) ? override : null;
  } else {
    binaryPath = cuaCandidates(platform, env).find(p => exists(p)) ?? null;
    if (!binaryPath) {
      try {
        const lookup = spawnImpl(platform === 'win32' ? 'where' : 'which', ['cua-driver'], {
          encoding: 'utf8',
          timeout: PROBE_TIMEOUT_MS,
          windowsHide: true,
        });
        if (lookup?.status === 0 && typeof lookup.stdout === 'string') {
          const lines = lookup.stdout.split(/\r?\n/).map(l => l.trim()).filter(Boolean);
          binaryPath = lines.find(l => exists(l)) ?? null;
        }
      } catch {
        binaryPath = null;
      }
    }
  }

  let result;
  if (!binaryPath) {
    result = emptyResult();
  } else {
    let version = null;
    try {
      const ver = spawnImpl(binaryPath, ['--version'], {
        encoding: 'utf8',
        timeout: PROBE_TIMEOUT_MS,
        windowsHide: true,
      });
      if (ver?.status === 0) {
        const out = `${ver.stdout ?? ''}\n${ver.stderr ?? ''}`;
        version = SEMVER_RE.exec(out)?.[1] ?? null;
      }
    } catch { /* optional */ }

    let mcpArgs = ['mcp'];
    let supportsTextOnly = false;
    try {
      const mf = spawnImpl(binaryPath, ['manifest'], {
        encoding: 'utf8',
        timeout: PROBE_TIMEOUT_MS,
        windowsHide: true,
      });
      if (mf?.status === 0 && typeof mf.stdout === 'string') {
        const parsed = parseManifest(mf.stdout);
        mcpArgs = parsed.mcpArgs;
        supportsTextOnly = parsed.supportsTextOnly;
        if (!version && parsed.version) version = parsed.version;
      }
    } catch { /* fallback to defaults */ }

    result = { found: true, path: binaryPath, version, mcpArgs, supportsTextOnly };
  }

  if (cacheKey) {
    cuaCache.set(cacheKey, { at: now(), value: result });
    if (cuaCache.size > 8) cuaCache.delete(cuaCache.keys().next().value);
  }
  return { ...result, mcpArgs: [...result.mcpArgs] };
}

/**
 * Run `cua-driver test --json` to verify screen read and pointer readiness.
 */
export function runCuaSelfTest(binaryPath, { spawnImpl = spawnSync, timeoutMs = 15_000 } = {}) {
  if (!binaryPath) {
    return {
      ok: false,
      steps: [],
      fixes: [],
      note: null,
      examplePrompt: null,
      error: 'Cua Driver was not found on this computer.',
    };
  }
  try {
    const res = spawnImpl(binaryPath, ['test', '--json'], {
      encoding: 'utf8',
      timeout: timeoutMs,
      windowsHide: true,
    });
    const raw = String(res?.stdout ?? '').trim();
    if (raw) {
      try {
        const parsed = JSON.parse(raw);
        const steps = Array.isArray(parsed?.steps)
          ? parsed.steps
          : Array.isArray(parsed?.probes)
            ? parsed.probes.map((p, i) => ({
                id: String(p?.label ?? `probe-${i}`),
                message: String(p?.message ?? p?.label ?? `Probe ${i + 1}`),
                status: p?.status === 'ok' || p?.status === 'pass' ? 'pass' : 'fail',
                fix: typeof p?.fix === 'string' ? p.fix : null,
              }))
            : [];
        return {
          ok: Boolean(parsed?.ok),
          steps,
          fixes: Array.isArray(parsed?.fixes) ? parsed.fixes : [],
          note: typeof parsed?.note === 'string' ? parsed.note : null,
          examplePrompt: typeof parsed?.example_prompt === 'string' ? parsed.example_prompt : null,
          error: parsed?.ok ? null : (typeof parsed?.error === 'string' ? parsed.error : null),
        };
      } catch { /* fall through to generic error */ }
    }
    const errText = String(res?.error?.message ?? res?.stderr ?? raw).trim() || `Self-check exited with status ${res?.status ?? 'unknown'}.`;
    return { ok: false, steps: [], fixes: [], note: null, examplePrompt: null, error: errText };
  } catch (e) {
    return {
      ok: false,
      steps: [],
      fixes: [],
      note: null,
      examplePrompt: null,
      error: e instanceof Error ? e.message : String(e),
    };
  }
}

/**
 * Stop and revoke active Cua Driver sessions individually.
 * Intentionally avoids `revoke --all`, which suspends authorization for the shared daemon globally.
 * Best-effort; never throws.
 */
export function revokeCuaSessions(binaryPath, { spawnImpl = spawnSync, timeoutMs = 3_000 } = {}) {
  if (!binaryPath) return { ok: false, skipped: true, revokedCount: 0 };
  try {
    const listed = spawnImpl(binaryPath, ['sessions', 'list', '--json'], {
      encoding: 'utf8',
      timeout: timeoutMs,
      windowsHide: true,
    });
    if (listed?.status !== 0) {
      return {
        ok: false,
        revokedCount: 0,
        error: String(listed?.stderr ?? listed?.stdout ?? '').trim() || `sessions list exited with status ${listed?.status ?? 'unknown'}.`,
      };
    }
    let parsed;
    try {
      parsed = JSON.parse(String(listed.stdout ?? '').trim() || '{}');
    } catch (e) {
      return {
        ok: false,
        revokedCount: 0,
        error: e instanceof Error ? e.message : String(e),
      };
    }
    const items = Array.isArray(parsed?.sessions) ? parsed.sessions : [];
    let revokedCount = 0;
    for (const s of items) {
      const id = typeof s === 'string'
        ? s.trim()
        : String(s?.session ?? s?.id ?? s?.name ?? '').trim();
      if (!id) continue;
      const rev = spawnImpl(binaryPath, ['revoke', '--session', id], {
        encoding: 'utf8',
        timeout: timeoutMs,
        windowsHide: true,
      });
      if (rev?.status === 0) revokedCount++;
    }
    return { ok: true, revokedCount };
  } catch (e) {
    return {
      ok: false,
      revokedCount: 0,
      error: e instanceof Error ? e.message : String(e),
    };
  }
}
