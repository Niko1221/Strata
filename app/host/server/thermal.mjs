#!/usr/bin/env node
/**
 * The Stats — consent-first thermal helper.
 *
 * macOS exposes thermal *pressure* to every app (NSProcessInfo) and the battery
 * temperature through ioreg. It does not expose the CPU/GPU die temperature
 * without administrator approval, and on recent Apple silicon `powermetrics`
 * no longer ships the SMC sampler. So this helper has three tiers:
 *
 *   1. pressure   — no permission, always available
 *   2. battery    — no permission, a real sensor, clearly labelled
 *   3. die        — only after the person clicks "Allow" and authenticates
 *
 * The die reading is one-shot: the admin dialog is the permission. Nothing is
 * installed, no password is stored, and a denied dialog changes nothing.
 */
import http from 'node:http';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

const run = promisify(execFile);
const PORT = Number(process.env.THERMAL_PORT || 8792);

const STATES = ['nominal', 'fair', 'serious', 'critical'];

/** NSProcessInfo.thermalState, through JXA. Instant, no permission. */
async function readPressure() {
  try {
    const { stdout } = await run('/usr/bin/osascript', [
      '-l', 'JavaScript',
      '-e', 'ObjC.import("Foundation"); $.NSProcessInfo.processInfo.thermalState',
    ], { timeout: 4000 });
    const n = Number.parseInt(stdout.trim(), 10);
    return Number.isFinite(n) ? STATES[Math.max(0, Math.min(3, n))] : 'nominal';
  } catch {
    return 'nominal';
  }
}

/** A real sensor, no permission: the battery pack temperature, in °C. */
async function readBatteryCelsius() {
  try {
    const { stdout } = await run('/usr/sbin/ioreg', ['-r', '-c', 'AppleSmartBattery', '-l'], { timeout: 4000, maxBuffer: 4 << 20 });
    const match = stdout.match(/"Temperature"\s*=\s*(\d+)/);
    if (!match) return null;
    const celsius = Number(match[1]) / 100;
    return Number.isFinite(celsius) && celsius > -20 && celsius < 120 ? Math.round(celsius * 10) / 10 : null;
  } catch {
    return null;
  }
}

/** pmset's CPU speed limit, when the machine reports one. */
async function readSpeedLimit() {
  try {
    const { stdout } = await run('/usr/bin/pmset', ['-g', 'therm'], { timeout: 4000 });
    const match = stdout.match(/CPU_Speed_Limit\s*=\s*(\d+)/);
    return match ? Number(match[1]) : null;
  } catch {
    return null;
  }
}

/** The last die reading a person approved, held in memory only. */
let lastDie = null;
let consent = 'unknown';

function parseCelsius(text) {
  // smctemp / osx-cpu-temp: "62.3°C" or "62.3"
  const direct = text.match(/(-?\d+(?:\.\d+)?)\s*(?:°\s*C|C\b)/i);
  if (direct) return Math.round(Number(direct[1]) * 10) / 10;
  // powermetrics lines sometimes carry a temperature field.
  const labelled = text.match(/(?:die|temperature|temp)[^0-9-]*(-?\d+(?:\.\d+)?)/i);
  return labelled ? Math.round(Number(labelled[1]) * 10) / 10 : null;
}

/**
 * One-shot die temperature. The AppleScript `with administrator privileges`
 * call is the macOS permission prompt: no helper, no sudoers file, no cache.
 */
async function readDieCelsius() {
  const candidates = [
    { bin: '/opt/homebrew/bin/smctemp', args: ['-c'] },
    { bin: '/usr/local/bin/smctemp', args: ['-c'] },
    { bin: '/usr/local/bin/osx-cpu-temp', args: [] },
    { bin: '/usr/bin/powermetrics', args: ['-n', '1', '-i', '100', '--samplers', 'thermal'] },
  ];
  for (const candidate of candidates) {
    try {
      await run('/usr/bin/test', ['-x', candidate.bin], { timeout: 1000 });
    } catch {
      continue;
    }
    const command = [candidate.bin, ...candidate.args].map((part) => `'${String(part).replace(/'/g, `'\\''`)}'`).join(' ');
    const script = `do shell script "${command.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}" with administrator privileges`;
    try {
      const { stdout } = await run('/usr/bin/osascript', ['-e', script], { timeout: 120000, maxBuffer: 1 << 20 });
      const celsius = parseCelsius(stdout);
      if (celsius != null) {
        lastDie = { celsius, at: new Date().toISOString(), source: candidate.bin.split('/').pop() };
        return { ok: true, ...lastDie };
      }
    } catch (error) {
      // A dismissed dialog is a denial, not a crash. Stop trying further tools.
      if (String(error?.message || '').includes('User canceled')) {
        return { ok: false, denied: true, reason: 'The administrator prompt was dismissed.' };
      }
    }
  }
  return {
    ok: false,
    denied: false,
    reason: 'macOS did not expose a die temperature. This Mac reports thermal pressure and the battery sensor instead.',
  };
}

async function snapshot() {
  const [pressure, batteryCelsius, speedLimit] = await Promise.all([readPressure(), readBatteryCelsius(), readSpeedLimit()]);
  return {
    pressure,
    batteryCelsius,
    speedLimit,
    die: lastDie,
    consent,
    canReadDie: true,
    at: new Date().toISOString(),
    platform: process.platform,
    arch: process.arch,
    note: 'Thermal pressure and the battery sensor need no permission. The die sensor needs an administrator prompt.',
  };
}

function json(res, status, body) {
  const data = JSON.stringify(body);
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'cache-control': 'no-store',
    'content-length': Buffer.byteLength(data),
  });
  res.end(data);
}

async function body(req) {
  let raw = '';
  for await (const chunk of req) raw += chunk;
  if (!raw) return {};
  try { return JSON.parse(raw); } catch { return {}; }
}

export async function handleThermal(req, res, pathname) {
    const url = new URL(req.url || '/', `http://${req.headers.host || '127.0.0.1'}`);
    const path = pathname ?? url.pathname;
    if (path === '/thermal-api/health' || path === '/api/thermal/health') return json(res, 200, { ok: true });
    if ((path === '/thermal-api/state' || path === '/api/thermal/state') && req.method === 'GET') {
      return json(res, 200, await snapshot());
    }
    if ((path === '/thermal-api/consent' || path === '/api/thermal/consent') && req.method === 'POST') {
      const input = await body(req);
      consent = input.consent === 'granted' ? 'granted' : input.consent === 'denied' ? 'denied' : 'unknown';
      if (consent !== 'granted') lastDie = null;
      return json(res, 200, await snapshot());
    }
    if ((path === '/thermal-api/read-die' || path === '/api/thermal/read-die') && req.method === 'POST') {
      consent = 'granted';
      const result = await readDieCelsius();
      return json(res, result.ok ? 200 : 403, { ...result, state: await snapshot() });
    }
    json(res, 404, { error: 'not found' });
}

export function createThermalServer() {
  return http.createServer((req, res) => { void handleThermal(req, res); });
}

if (import.meta.url === `file://${process.argv[1]}`) {
  createThermalServer().listen(PORT, '127.0.0.1', () => {
    console.log(`The Stats thermal helper on http://127.0.0.1:${PORT}`);
  });
}
