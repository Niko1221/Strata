import { ROOMY_HOST } from './helpers/hardware.mjs';
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createServer } from 'node:net';
import { createMachineGuard, createPowermetricsStream, decideBackdown, parsePowermetricsPower, parseSwapUsageMb } from '../server/machine-guard.mjs';

test('machine guard: swapusage parsing (canonical package reader)', () => {
  assert.equal(parseSwapUsageMb('vm.swapusage: total = 2048.00M  used = 1536.50M  free = 511.50M  (encrypted)'), 1536.5);
  assert.equal(parseSwapUsageMb('used = 1.50G'), 1536);
  assert.equal(parseSwapUsageMb('used = 512.00K'), 0.5);
  assert.equal(parseSwapUsageMb('nonsense'), null);
  assert.equal(parseSwapUsageMb(null), null);
});

test('machine guard: Normal steps down at 1 GiB swap or 28 W, never faster than the cooldown', () => {
  const base = { mode: 'normal', presetCapGb: 7.9, powerW: null, reducedGb: 0, lastStepAtMs: 0 };
  let d = decideBackdown({ ...base, swapUsedMb: 1024, nowMs: 100000 });
  assert.equal(d.reducedGb, 0.5); assert.equal(d.action, 'step-down'); assert.equal(d.reason, 'swap'); assert.equal(d.effectiveCapGb, 7.4);
  d = decideBackdown({ ...base, swapUsedMb: 1023, nowMs: 100000 });
  assert.equal(d.reducedGb, 0); assert.equal(d.action, 'hold');
  d = decideBackdown({ ...base, swapUsedMb: 0, powerW: 28, nowMs: 100000 });
  assert.equal(d.reducedGb, 0.5); assert.equal(d.reason, 'power');
  d = decideBackdown({ ...base, swapUsedMb: 0, powerW: 27.9, nowMs: 100000 });
  assert.equal(d.action, 'hold');
  // Inside the 30 s cooldown a second trigger step is held; at exactly 30 s it steps.
  d = decideBackdown({ ...base, swapUsedMb: 4096, reducedGb: 0.5, lastStepAtMs: 95000, nowMs: 100000 });
  assert.equal(d.reducedGb, 0.5); assert.equal(d.reason, 'cooldown');
  d = decideBackdown({ ...base, swapUsedMb: 4096, reducedGb: 0.5, lastStepAtMs: 70000, nowMs: 100000 });
  assert.equal(d.reducedGb, 1); assert.equal(d.reason, 'swap');
});

test('machine guard: floor, restore, and non-Normal modes never back down', () => {
  // Floor: preset 7.9 can back down at most to the 5.0 GB floor.
  let d = decideBackdown({ mode: 'normal', swapUsedMb: 4096, powerW: null, reducedGb: 3, presetCapGb: 7.9, nowMs: 100000, lastStepAtMs: 0 });
  assert.equal(d.action, 'hold'); assert.equal(d.reason, 'floor'); assert.ok(Math.abs(d.effectiveCapGb - 5.0) < 0.01, String(d.effectiveCapGb));
  // Restore needs calm swap AND calm/absent power.
  d = decideBackdown({ mode: 'normal', swapUsedMb: 100, powerW: null, reducedGb: 1, presetCapGb: 7.9, nowMs: 100000, lastStepAtMs: 0 });
  assert.equal(d.action, 'step-up'); assert.equal(d.reducedGb, 0.5);
  d = decideBackdown({ mode: 'normal', swapUsedMb: 600, powerW: null, reducedGb: 1, presetCapGb: 7.9, nowMs: 100000, lastStepAtMs: 0 });
  assert.equal(d.action, 'hold'); assert.equal(d.reducedGb, 1);
  d = decideBackdown({ mode: 'normal', swapUsedMb: 0, powerW: 26, reducedGb: 1, presetCapGb: 7.9, nowMs: 100000, lastStepAtMs: 0 });
  assert.equal(d.action, 'hold');
  for (const mode of ['performance', 'sport']) {
    d = decideBackdown({ mode, swapUsedMb: 99999, powerW: 99, reducedGb: 2, presetCapGb: 12, nowMs: 100000, lastStepAtMs: 0 });
    assert.equal(d.action, 'off'); assert.equal(d.reducedGb, 0);
  }
});

test('machine guard: state machine applies presets and Sport+ turns the thermal guard off', async () => {
  let now = 1000000;
  const guard = createMachineGuard({ readSwapMb: async () => 2048, getPowerW: () => null, now: () => now });
  let state = guard.snapshot();
  assert.equal(state.mode, 'normal');
  assert.equal(state.guardOn, true);
  assert.equal(state.thermalGuardOn, true);
  state = await guard.tick();
  assert.equal(state.reducedGb, 0.5);
  assert.equal(state.effectiveCapGb, 7.4);
  state = guard.setSettings({ mode: 'performance', capGb: 12.0 });
  assert.equal(state.reducedGb, 0);
  assert.equal(state.guardOn, false);
  assert.equal(state.thermalGuardOn, true);
  assert.equal(state.effectiveCapGb, 12);
  state = guard.setSettings({ mode: 'sport' });
  assert.equal(state.thermalGuardOn, false);
  assert.equal(state.thermalLimitC, null);
  assert.throws(() => guard.setSettings({ mode: 'turbo' }), /mode must be/);
});

test('machine guard: powermetrics parsing prefers Combined, then CPU+GPU', () => {
  assert.equal(parsePowermetricsPower('CPU Power: 9000 mW\nGPU Power: 500 mW\nCombined Power: 9500 mW\n'), 9.5);
  assert.equal(parsePowermetricsPower('CPU Power: 9000 mW\nGPU Power: 500 mW\n'), 9.5);
  assert.equal(parsePowermetricsPower('Combined Power: 100 mW\nnoise\nCombined Power: 28500 mW\n'), 28.5);
  assert.equal(parsePowermetricsPower('CPU Power: 9000 mW\n'), null);
  assert.equal(parsePowermetricsPower(''), null);
  assert.equal(parsePowermetricsPower(null), null);
});

test('machine guard: opt-in power stream feeds Normal back-down; off stops it', async () => {
  let on = false;
  const fake = {
    start: async () => { on = true; return true; },
    stop: () => { on = false; },
    get: () => (on ? 30 : null),
    state: () => (on ? 'on' : 'off'),
    error: null,
  };
  let now = 1000000;
  const guard = createMachineGuard({ readSwapMb: async () => 0, getPowerW: () => null, now: () => now, powerSpawner: () => fake });
  let state = await guard.tick();
  assert.equal(state.action ?? state.lastAction, 'hold');
  assert.equal(state.powerGuard, false);
  state = guard.setSettings({ powerGuard: true });
  assert.equal(state.powerGuard, true);
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  state = await guard.tick();
  assert.equal(state.powerW, 30);
  assert.equal(state.reducedGb, 0.5);
  state = guard.setSettings({ powerGuard: false });
  assert.equal(state.powerGuard, false);
  assert.throws(() => guard.setSettings({ powerGuard: 'yes' }), /powerGuard must be a boolean/);
  const stream = createPowermetricsStream({ spawnImpl: () => { throw new Error('spawn unavailable'); } });
  assert.equal(await stream.start(), false);
  assert.equal(stream.state(), 'error');
  assert.equal(stream.get(), null);
});

test('machine guard endpoints: GET state, POST settings modes, bogus mode is 400', { timeout: 60000 }, async () => {
  const root = resolve(import.meta.dirname, '..');
  const dir = mkdtempSync(join(tmpdir(), 'strata-machine-guard-'));
  const home = join(dir, 'home');
  const socket = createServer(); await new Promise((r) => socket.listen(0, '127.0.0.1', r));
  const port = socket.address().port; await new Promise((r) => socket.close(r));
  const host = spawn(process.execPath, ['server/index.mjs'], { cwd: root, env: { ...process.env, STRATA_HOME: home, STRATA_MODELS_DIR: join(home, 'models'), STRATA_SETTINGS_FILE: join(dir, 'app-settings.json'), STRATA_TERMINAL_SETTINGS_FILE: join(dir, 'terminal-settings.json'), STRATA_WORKSPACE: join(home, 'workspace'), STRATA_COMPONENTS_DIR: join(home, 'components'), STRATA_PORT: String(port), STRATA_REAL_ENGINE: '0', STRATA_TEST_HARDWARE: ROOMY_HOST }, stdio: ['ignore', 'pipe', 'pipe'] });
  let logs = ''; host.stdout.on('data', (d) => { logs += d; }); host.stderr.on('data', (d) => { logs += d; });
  const base = `http://127.0.0.1:${port}`;
  const call = async (path, method = 'GET', body) => {
    const response = await fetch(base + path, { method, headers: body ? { 'Content-Type': 'application/json' } : undefined, body: body ? JSON.stringify(body) : undefined });
    return { status: response.status, data: await response.json() };
  };
  try {
    let ready = false;
    for (let i = 0; i < 150 && host.exitCode === null; i++) { try { if ((await call('/api/machine-guard/state')).status === 200) { ready = true; break; } } catch {} await new Promise((r) => setTimeout(r, 100)); }
    assert.ok(ready, logs);
    const initial = await call('/api/machine-guard/state');
    assert.equal(initial.data.mode, 'normal');
    assert.equal(initial.data.presetCapGb, 7.9);
    assert.equal(initial.data.guardOn, true);
    assert.equal('powerW' in initial.data, true); // null on unified Apple Silicon: reported honestly, never invented
    const perf = await call('/api/machine-guard/settings', 'POST', { mode: 'performance', capGb: 12.0, thermalLimitC: 95 });
    assert.equal(perf.status, 200, JSON.stringify(perf.data));
    assert.equal(perf.data.mode, 'performance');
    assert.equal(perf.data.reducedGb, 0);
    assert.equal(perf.data.guardOn, false);
    const bogus = await call('/api/machine-guard/settings', 'POST', { mode: 'turbo' });
    assert.equal(bogus.status, 400);
    const bogusPower = await call('/api/machine-guard/settings', 'POST', { powerGuard: 'yes' });
    assert.equal(bogusPower.status, 400);
    const powerOff = await call('/api/machine-guard/settings', 'POST', { powerGuard: false });
    assert.equal(powerOff.status, 200, JSON.stringify(powerOff.data));
    assert.equal(powerOff.data.powerGuard, false);
    const sport = await call('/api/machine-guard/settings', 'POST', { mode: 'sport', capGb: 12.0 });
    assert.equal(sport.status, 200, JSON.stringify(sport.data));
    assert.equal(sport.data.thermalGuardOn, false);
    assert.equal(sport.data.thermalLimitC, null);
    assert.equal(sport.data.effectiveCapGb, 12);
  } finally {
    if (host.exitCode === null) { host.kill('SIGTERM'); await new Promise((r) => host.once('exit', r)); }
    rmSync(dir, { recursive: true, force: true });
  }
});
