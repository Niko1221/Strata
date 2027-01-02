/**
 * Windows graphics cards that nvidia-smi does not cover (AMD, Intel): their size, load, memory in use, and temperature.
 *  - size & LUID: native DXGI (CreateDXGIFactory1) via the Tauri shell bridge (/shell/win32/hardware), zero PowerShell (#12270).
 *  - load, dedicated memory in use, and D3DKMT temperature: native PDH + gdi32 D3DKMTQueryAdapterInfo via /shell/win32/gpu-telemetry.
 */
import { win32BridgeRequest } from './win32-bridge.mjs';

/** luid_0x<high>_0x<low> in the spelling of the performance counters, from a 64-bit integer. */
export function luidName(value) {
  try {
    const n = BigInt.asUintN(64, BigInt(String(value)));
    const hex = v => '0x' + v.toString(16).padStart(8, '0');
    return `luid_${hex(n >> 32n)}_${hex(n & 0xffffffffn)}`;
  } catch { return null; }
}

/** Normalize DXGI / DirectX adapter rows: [{ description, vendorId, luid, bytes, software }]. Never throws. */
export function parseDxAdapters(raw) {
  try {
    const parsed = typeof raw === 'string' ? JSON.parse(raw) : raw;
    const rows = Array.isArray(parsed) ? parsed : [parsed];
    return rows.filter(r => r?.Description).map(r => ({
      description: String(r.Description), vendorId: Number(r.VendorId) || 0, luid: luidName(r.Luid),
      bytes: Number(r.Dedicated) || 0, software: String(r.Software) === '1' || String(r.Software).toLowerCase() === 'true',
    }));
  } catch { return []; }
}

const norm = text => String(text ?? '').toLowerCase().replace(/[^a-z0-9]/g, '');
const ZERO_LUID = luidName(0);
const hasLuid = adapter => adapter.luid && adapter.luid !== ZERO_LUID;
const VIRTUAL = /virtual|remote|indirect|mirror|basic render|meta |parsec|displaylink|idd/i;

/**
 * Display controller rows + DXGI adapter list -> the cards this app can show. A card keeps its 64-bit dedicated memory size;
 * a display driver for a virtual monitor (no size, no known maker) is not a graphics card and is dropped.
 */
export function windowsOtherGpus(videoRows, dx) {
  const used = new Set(), usedLuids = new Set();
  const out = [];
  for (const row of videoRows) {
    if (!row?.Name) continue;
    const name = norm(row.Name);
    const matches = dx.filter(a => !a.software && norm(a.description) === name);
    const available = matches.filter(a => !used.has(a));
    const preferred = available.find(a => hasLuid(a) && !usedLuids.has(a.luid));
    const match = preferred ?? available[0];
    if (match) used.add(match);
    const luid = preferred?.luid ?? null;
    if (luid) usedLuids.add(luid);
    const vendor = /amd|radeon/i.test(row.Name) ? 'amd' : /intel/i.test(row.Name) ? 'intel' : 'unknown';
    const bytes = match?.bytes || available.find(a => a.bytes)?.bytes || 0;
    const vramGb = Math.round(bytes / 1024 ** 3 * 10) / 10;
    if (vendor === 'unknown' && (!vramGb || VIRTUAL.test(row.Name))) continue;
    const card = { id: String(row.PNPDeviceID), vendor, name: row.Name, vramGb, luid };
    if (luid && matches.length > 1) {
      const alternateLuids = [...new Set(matches.filter(a => hasLuid(a) && a.luid !== luid).map(a => a.luid))];
      if (alternateLuids.length) card.alternateLuids = alternateLuids;
    }
    out.push(card);
  }
  return out;
}

/** The temperature D3DKMT reports in tenths of a degree -> whole degrees, or null when the driver gave nothing believable. */
export function d3dkmtTemperatureC(deci) {
  const c = Number(deci) / 10;
  return Number.isFinite(c) && c > 0 && c <= 150 ? Math.round(c) : null;
}

/** Parse one formatted counter line: "G <luid> <load percent> <dedicated bytes in use> [<temperature in tenths of a degree>]". */
export function parseGpuCounterLine(line) {
  const m = /^G\s+(luid_0x[0-9a-f]+_0x[0-9a-f]+)\s+(\d+(?:\.\d+)?)\s+(\d+)(?:\s+(-?\d+))?\s*$/i.exec(String(line));
  return m ? { luid: m[1].toLowerCase(), utilizationPct: Math.max(0, Math.min(100, Number(m[2]))), memoryUsedGb: Number(m[3]) / 1024 ** 3, temperatureC: d3dkmtTemperatureC(m[4]) } : null;
}

/**
 * Native Win32 bridge GPU reader (PDH + D3DKMT in Rust, zero PowerShell / zero Add-Type C#).
 * Polls asynchronously in the background when active and serves cached readings synchronously by LUID.
 */
export function createWindowsGpuReader({
  fetchTelemetry = () => win32BridgeRequest('/shell/win32/gpu-telemetry', { timeoutMs: 4000 }),
  intervalSec = 4,
  now = Date.now,
} = {}) {
  const readings = new Map();
  let timer = null, inFlight = false, stopped = false;

  const sample = async () => {
    if (inFlight || stopped) return;
    inFlight = true;
    try {
      const res = await fetchTelemetry();
      if (stopped || !res?.ok || !Array.isArray(res.gpus)) return;
      const at = now();
      for (const row of res.gpus) {
        const luid = String(row?.luid ?? '').toLowerCase();
        if (!luid) continue;
        const util = Number(row.utilizationPct);
        const mem = Number(row.memoryUsedGb);
        const temp = row.temperatureC == null ? null : Number(row.temperatureC);
        readings.set(luid, {
          luid,
          utilizationPct: Number.isFinite(util) ? Math.max(0, Math.min(100, util)) : 0,
          memoryUsedGb: Number.isFinite(mem) && mem >= 0 ? mem : 0,
          temperatureC: temp !== null && Number.isFinite(temp) && temp > 0 && temp <= 150 ? Math.round(temp) : null,
          at,
        });
      }
    } catch { /* bridge unavailable or transient error */ }
    finally { inFlight = false; }
  };

  const ensureRunning = () => {
    if (stopped) { stopped = false; }
    if (timer) return;
    void sample();
    timer = setInterval(() => { void sample(); }, intervalSec * 1000);
    timer.unref?.();
  };

  return {
    read(luid) {
      ensureRunning();
      const r = readings.get(String(luid ?? '').toLowerCase());
      return r && now() - r.at < 6 * intervalSec * 1000 ? r : null;
    },
    refresh() { return sample(); },
    stop() {
      stopped = true;
      if (timer) { clearInterval(timer); timer = null; }
    },
  };
}

let shared = null;
/** The card's load, memory in use, and D3DKMT temperature from the native Win32 bridge; null when there is no reading. */
export function windowsGpuReading(luid) {
  if (process.platform !== 'win32' || !luid) return null;
  shared ??= createWindowsGpuReader();
  return shared.read(luid);
}

/** Ends the Windows GPU telemetry polling timer when the Monitor has been idle. */
export function stopWindowsGpu() {
  if (shared) {
    shared.stop();
    shared = null;
  }
}
