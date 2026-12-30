/**
 * CPU and SSD temperatures for the Monitor's Power card (#3628). A value that this PC cannot give stays null and its line is left out,
 * so the card never shows a made-up number.
 *
 * Linux: the kernel's hwmon sensors (coretemp, k10temp, zenpower for the processor; nvme and drivetemp for the drives).
 * Windows: off by default (#7682); only when STRATA_DRIVE_TEMP=1 is explicitly set, asks the native Rust Win32 bridge
 *   (/shell/win32/drive-temp: IOCTL_STORAGE_QUERY_PROPERTY strictly on verified NVMe drives, zero PowerShell / zero C# Add-Type, #12270).
 *   There is no unprivileged, trustworthy processor temperature on Windows, so none is shown there.
 * macOS: none.
 */
import { readFile, readdir } from 'node:fs/promises';
import { existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { stateRoot } from './platform-paths.mjs';
import { win32BridgeRequest } from './win32-bridge.mjs';

const CPU_SENSORS = new Set(['coretemp', 'k10temp', 'zenpower', 'cpu_thermal', 'cpu-thermal']);
const DISK_SENSORS = new Set(['nvme', 'drivetemp']);
const plausible = c => Number.isFinite(c) && c > 0 && c < 150;

/** hwmon entries [{name, temps: [milli-degrees…]}] -> the hottest processor and drive sensor. */
export function pickTemperatures(entries) {
  let cpu = null, ssd = null;
  for (const { name, temps } of entries) {
    const hottest = Math.max(...temps.map(t => t / 1000).filter(plausible), -Infinity);
    if (!Number.isFinite(hottest)) continue;
    if (CPU_SENSORS.has(name)) cpu = Math.max(cpu ?? -Infinity, hottest);
    else if (DISK_SENSORS.has(name)) ssd = Math.max(ssd ?? -Infinity, hottest);
  }
  return { cpuTempC: cpu === null ? null : Math.round(cpu), ssdTempC: ssd === null ? null : Math.round(ssd) };
}

export async function readLinuxTemperatures({ base = '/sys/class/hwmon', read = readFile, list = readdir } = {}) {
  const entries = [];
  let folders = [];
  try { folders = await list(base); } catch { return { cpuTempC: null, ssdTempC: null }; }
  for (const folder of folders) {
    try {
      const name = String(await read(`${base}/${folder}/name`, 'utf8')).trim();
      if (!CPU_SENSORS.has(name) && !DISK_SENSORS.has(name)) continue;
      const files = (await list(`${base}/${folder}`)).filter(f => /^temp\d+_input$/.test(f));
      const temps = [];
      for (const file of files) temps.push(Number(String(await read(`${base}/${folder}/${file}`, 'utf8')).trim()));
      entries.push({ name, temps });
    } catch { /* a sensor that disappears is skipped */ }
  }
  return pickTemperatures(entries);
}

/** One formatted temperature line: "ssd 53" or "ssd -". */
export function parseSsdLine(line) {
  const m = /^\s*ssd\s+(-?\d+|-)\s*$/.exec(String(line));
  if (!m) return undefined;
  const value = m[1] === '-' ? NaN : Number(m[1]);
  return plausible(value) ? value : null;
}

/** How long the first pass of the reader may take before it is given up for good (a healthy pass takes a second or two). */
export const FIRST_PASS_MS = 45_000;

/** The marker file the reader leaves before it asks the drives and removes after its first answer. */
export const sentinelPath = (env = process.env, platform = process.platform) => join(stateRoot(env, platform), 'drive-temperature.probe');

/**
 * Native Win32 bridge SSD temperature reader (NVMe IOCTL_STORAGE_QUERY_PROPERTY in Rust, zero PowerShell).
 * Preserves the crash-marker sentinel (#4661): leaves the marker before its first query and clears it on first answer.
 */
export function createWindowsSsdReader({
  fetchTemp = () => win32BridgeRequest('/shell/win32/drive-temp', { timeoutMs: 10_000 }),
  now = Date.now,
  intervalSec = 30,
  sentinel = null,
  firstPassMs = FIRST_PASS_MS,
} = {}) {
  let latest = null, off = false, startedAt = null, timer = null, inFlight = false, starts = 0;

  const sample = async () => {
    if (off || inFlight) return;
    inFlight = true;
    starts++;
    try {
      const res = await fetchTemp();
      if (off || !res || res.ok === false) return;
      const raw = res.ssdTempC;
      const value = raw === null || raw === undefined ? null : (plausible(Number(raw)) ? Math.round(Number(raw)) : null);
      latest = { value, at: now() };
      if (sentinel) { try { sentinel.remove(); } catch { /* best effort */ } }
    } catch { /* bridge unavailable */ }
    finally { inFlight = false; }
  };

  return {
    read() {
      if (off) return null;
      if (startedAt === null) {
        if (sentinel) {
          try { if (sentinel.exists()) { off = true; return null; } sentinel.write(); } catch { off = true; return null; }
        }
        startedAt = now();
      } else if (latest === null && now() - startedAt > firstPassMs) {
        off = true;
        if (timer) { clearInterval(timer); timer = null; }
        return null;
      }
      if (!timer) {
        void sample();
        timer = setInterval(() => { void sample(); }, intervalSec * 1000);
        timer.unref?.();
      }
      return latest && now() - latest.at < 4 * intervalSec * 1000 ? latest.value : null;
    },
    stop() {
      if (timer) { clearInterval(timer); timer = null; }
    },
    get starts() { return starts; },
    get off() { return off; },
  };
}

/** The real marker file under Strata's state folder. */
export function fileSentinel(path = sentinelPath()) {
  return {
    exists: () => existsSync(path),
    write: () => { mkdirSync(dirname(path), { recursive: true }); writeFileSync(path, String(Date.now())); },
    remove: () => rmSync(path, { force: true }),
  };
}

let windowsReader = null;
let linuxCache = { at: 0, value: { cpuTempC: null, ssdTempC: null } };

/** The temperatures this PC can give now: { cpuTempC, ssdTempC } (null where unreadable). Cheap to call every few seconds. */
export async function readTemperatures({ platform = process.platform, now = Date.now, env = process.env } = {}) {
  if (platform === 'linux') {
    if (now() - linuxCache.at > 10_000) linuxCache = { at: now(), value: await readLinuxTemperatures() };
    return linuxCache.value;
  }
  if (platform === 'win32') {
    /* #7682: drive temperature is off on Windows unless STRATA_DRIVE_TEMP=1 is explicitly set. */
    if (String(env?.STRATA_DRIVE_TEMP ?? '') !== '1') return { cpuTempC: null, ssdTempC: null };
    windowsReader ??= createWindowsSsdReader({ sentinel: fileSentinel() });
    return { cpuTempC: null, ssdTempC: windowsReader.read() };
  }
  return { cpuTempC: null, ssdTempC: null };
}

/** Ends the Windows drive-temperature polling timer (the Monitor has not been open for a while). */
export function stopTemperatures() {
  if (windowsReader) { windowsReader.stop(); windowsReader = null; }
}
