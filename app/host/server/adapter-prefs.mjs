/**
 * Cleanroom MIT helpers for opt-in rank-1 reasoning adapters (--rank1-adapter)
 * on Muse-Glimmer profiles and read-only RTX 50-series (sm_120) Qwen4 ABBA status.
 */
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';

export const EFFORT_GATES = Object.freeze(['off', 'high-xhigh', 'always']);

export const DEFAULT_ADAPTER_PREFS = Object.freeze({
  enabled: false,
  adapterPath: null,
  scale: 1.0,
  effortGate: 'high-xhigh',
});

/**
 * Validate reasoning adapter preferences without mutating caller input.
 */
export function validateAdapterPrefs(input = {}) {
  const enabled = Boolean(input.enabled);
  const effortGate = input.effortGate ?? DEFAULT_ADAPTER_PREFS.effortGate;
  if (typeof effortGate !== 'string' || !EFFORT_GATES.includes(effortGate)) {
    throw new Error('Choose a valid effort gate (off, high-xhigh, or always).');
  }

  const rawScale = input.scale ?? DEFAULT_ADAPTER_PREFS.scale;
  const scale = Number(rawScale);
  if (!Number.isFinite(scale) || scale < 0 || scale > 2) {
    throw new Error('Adapter scale must be a number between 0 and 2.');
  }

  let adapterPath = null;
  if (input.adapterPath !== undefined && input.adapterPath !== null && input.adapterPath !== '') {
    if (typeof input.adapterPath !== 'string') {
      throw new Error('Adapter path must be text.');
    }
    const trimmed = input.adapterPath.trim();
    if (trimmed.length > 512 || /[\r\n\0]/.test(trimmed)) {
      throw new Error('Adapter path is invalid.');
    }
    adapterPath = trimmed || null;
  }

  return { enabled, adapterPath, scale, effortGate };
}

/**
 * Discover *.safetensors adapter files in given directories (top-level + 1 child level).
 * Never throws on missing or unreadable folders.
 */
export function discoverAdapters(dirs = []) {
  const seen = new Set();
  const out = [];

  const scanDir = (dir, depth) => {
    let entries;
    try {
      entries = readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const entry of entries) {
      const full = join(dir, entry.name);
      if (entry.isFile() && /\.safetensors$/i.test(entry.name)) {
        const key = process.platform === 'win32' ? resolve(full).toLowerCase() : resolve(full);
        if (seen.has(key)) continue;
        seen.add(key);
        let sizeBytes = 0;
        try {
          sizeBytes = statSync(full).size;
        } catch {
          // Keep 0 if unreadable.
        }
        out.push({ name: entry.name, path: resolve(full), sizeBytes });
      } else if (entry.isDirectory() && depth < 1) {
        scanDir(full, depth + 1);
      }
    }
  };

  for (const dir of dirs) {
    if (typeof dir === 'string' && dir.trim() && existsSync(dir)) {
      scanDir(dir, 0);
    }
  }

  out.sort((a, b) => a.name.localeCompare(b.name));
  return out;
}

/**
 * Return CLI flags for strata-glimmer only when enabled, adapter path is set,
 * family is glimmer, and effort passes the configured gate.
 */
export function resolveAdapterLaunchFlags(prefs, { family = '', effort = 'medium' } = {}) {
  if (!prefs || prefs.enabled !== true || !prefs.adapterPath) return [];
  if (!String(family ?? '').toLowerCase().includes('glimmer')) return [];
  const gate = String(prefs.effortGate ?? 'high-xhigh');
  if (gate === 'off') return [];
  if (gate === 'high-xhigh') {
    const eff = String(effort ?? '').toLowerCase();
    if (eff !== 'high' && eff !== 'xhigh') return [];
  }
  return ['--rank1-adapter', String(prefs.adapterPath), '--rank1-scale', String(prefs.scale ?? 1.0)];
}

/**
 * Strictly read-only inspection of RTX 50-series (sm_120) hardware and Qwen4 profile
 * STRATA_SM120_QWEN4_OPS settings. Never writes or modifies any profile file.
 */
export function inspectSm120AbbaStatus(installDir, hardware) {
  const gpus = Array.isArray(hardware?.gpus) ? hardware.gpus : [];
  const isSm120 = gpus.some(g => /\brtx\s*50\d{2}\b|\bsm_?120\b/i.test(`${g?.name ?? ''} ${g?.arch ?? ''}`));
  const profiles = [];

  if (typeof installDir === 'string' && installDir.trim() && existsSync(installDir)) {
    let entries = [];
    try {
      entries = readdirSync(installDir, { withFileTypes: true });
    } catch {
      entries = [];
    }
    for (const entry of entries) {
      if (!entry.isFile() || !/qwen4.*\.json$/i.test(entry.name)) continue;
      try {
        const raw = readFileSync(join(installDir, entry.name), 'utf8').replace(/^\uFEFF/, '');
        const parsed = JSON.parse(raw);
        const val = parsed?.env?.STRATA_SM120_QWEN4_OPS;
        const sm120Qwen4Ops = val === '0' || val === '1' ? val : 'default';
        profiles.push({ name: entry.name, sm120Qwen4Ops });
      } catch {
        // Ignore unreadable or malformed profile files.
      }
    }
  }

  profiles.sort((a, b) => a.name.localeCompare(b.name));
  const note = isSm120
    ? 'Read-only status for RTX 50-series (sm_120). Run calibrate.py ABBA checks to verify optimal STRATA_SM120_QWEN4_OPS for your workload.'
    : 'No RTX 50-series (sm_120) GPU detected.';

  return { isSm120, profiles, note };
}
