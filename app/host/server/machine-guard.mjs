/**
 * Host adapter for the canonical machine-guard package (`app/machine-guard`).
 * All threshold/step/cooldown/floor logic lives there — this module only
 * wires it to this host's readers (sysctl swap, monitor power), the
 * /api/machine-guard endpoints' settings shape, and the native-load RAM
 * reserve. The package is bundled into the .app next to host/server
 * (tauri.conf.json resources: `machine-guard/{core,runtime,platform}`), so the relative import
 * below resolves both in a source checkout and in the packaged app.
 *
 * When STRATA_MACHINE_GUARD_BIN points at the Rust helper
 * (`app/machine-guard/rust`, binary `machine-guardd` — the shell sets this
 * in the packaged app when the bundled binary exists), decisions run in
 * that ~2 MB native process instead: this adapter sends it one JSON line
 * per tick ({mode, presetCapGb, powerW}) and reads one JSON state line
 * back. Any helper failure (spawn, exit, timeout, bad line) latches to the
 * JS package below, which remains the dev/default path and the fallback.
 */
import { spawn } from 'node:child_process';
import { MachineGuard } from '../../machine-guard/runtime/controller.mjs';
import { MODE_PRESETS } from '../../machine-guard/core/guard.mjs';

export { decideBackdown, GUARD_DEFAULTS, MODE_PRESETS } from '../../machine-guard/core/guard.mjs';
export { parseSwapUsageMb } from '../../machine-guard/platform/macos.mjs';
export { extractPowerW } from '../../machine-guard/platform/telemetry.mjs';
import { readSwapUsedMb as packageReadSwapUsedMb } from '../../machine-guard/platform/macos.mjs';
export { readSwapUsedMb } from '../../machine-guard/platform/macos.mjs';

const round1 = (n) => Math.round(n * 10) / 10;

/**
 * Parse the newest power figure out of powermetrics output text.
 * Prefers `Combined Power: N mW`; falls back to CPU + GPU milliwatt lines.
 * Returns watts, or null when no complete figure is present.
 */
export function parsePowermetricsPower(text) {
  if (typeof text !== 'string' || !text) return null;
  const combined = [...text.matchAll(/Combined Power:\s*([\d.]+)\s*mW/g)];
  if (combined.length) return round1(Number(combined[combined.length - 1][1]) / 1000);
  const cpu = [...text.matchAll(/CPU Power:\s*([\d.]+)\s*mW/g)];
  const gpu = [...text.matchAll(/GPU Power:\s*([\d.]+)\s*mW/g)];
  if (cpu.length && gpu.length) {
    return round1((Number(cpu[cpu.length - 1][1]) + Number(gpu[gpu.length - 1][1])) / 1000);
  }
  return null;
}

/**
 * Opt-in package-power stream for Apple Silicon, where powermetrics (the
 * only total-power source) needs root. Starting asks for the administrator
 * password ONCE (`sudo -v` through an osascript prompt — nothing is
 * installed, no sudoers entry persists) and then runs
 * `sudo -n powermetrics` as a plain child this host can kill; stopping
 * kills it. Default is off and nothing spawns until the user toggles it on
 * in Settings. The spawner is injectable so tests never prompt.
 */
export function createPowermetricsStream({ spawnImpl = spawn, now = () => Date.now(), freshMs = 20_000 } = {}) {
  let child = null;
  let intent = false;
  let state = 'off'; // off | starting | on | error
  let error = null;
  let latestW = null;
  let latestAt = 0;
  let buffer = '';

  async function preauthorize() {
    const proc = spawnImpl('osascript', ['-e', 'do shell script "sudo -v" with administrator privileges'], { stdio: ['ignore', 'ignore', 'pipe'] });
    let stderr = '';
    proc.stderr?.on('data', (d) => { stderr += d; });
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('administrator prompt timed out')), 180_000);
      proc.on('error', (err) => { clearTimeout(timer); reject(err); });
      proc.on('exit', (code) => {
        clearTimeout(timer);
        if (code === 0) resolve();
        else reject(new Error(`administrator approval was not granted${stderr.trim() ? `: ${stderr.trim().slice(0, 120)}` : ''}`));
      });
    });
  }

  async function start() {
    if (state === 'on' || state === 'starting') return state === 'on';
    intent = true;
    state = 'starting';
    error = null;
    try {
      await preauthorize();
      if (!intent) { state = 'off'; return false; }
      child = spawnImpl('sudo', ['-n', 'powermetrics', '-n', '0', '-i', '1000', '--samplers', 'cpu_power,gpu_power'], { stdio: ['ignore', 'pipe', 'pipe'] });
    } catch (err) {
      state = 'error';
      error = err.message;
      return false;
    }
    state = 'on';
    buffer = '';
    child.stdout.setEncoding('utf8');
    child.stdout.on('data', (chunk) => {
      buffer = (buffer + chunk).slice(-16_384);
      const watts = parsePowermetricsPower(buffer);
      if (watts != null) { latestW = watts; latestAt = now(); }
    });
    child.stderr?.on('data', () => {});
    const gone = () => {
      child = null;
      latestW = null;
      if (intent && state === 'on') { state = 'error'; error = 'powermetrics stopped unexpectedly; toggle Power back-down off and on to retry.'; }
      else if (!intent) state = 'off';
    };
    child.on('error', gone);
    child.on('exit', gone);
    return true;
  }

  function stop() {
    intent = false;
    state = 'off';
    error = null;
    latestW = null;
    try { child?.kill('SIGTERM'); } catch { /* already gone */ }
    child = null;
  }

  return {
    start,
    stop,
    get: () => (latestW != null && now() - latestAt <= freshMs ? latestW : null),
    state: () => state,
    get error() { return error; },
  };
}

function createRustHelper(bin) {
  let child = null;
  let dead = false;
  let buffer = '';
  const waiters = [];

  function ensure() {
    if (child || dead) return child;
    try {
      child = spawn(bin, ['--serve'], { stdio: ['pipe', 'pipe', 'pipe'] });
    } catch {
      dead = true;
      return null;
    }
    child.stdout.setEncoding('utf8');
    child.stdout.on('data', (chunk) => {
      buffer += chunk;
      let idx;
      while ((idx = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, idx).trim();
        buffer = buffer.slice(idx + 1);
        const waiter = waiters.shift();
        if (!waiter) continue;
        try { waiter.resolve(JSON.parse(line)); } catch { waiter.reject(new Error('bad helper line')); }
      }
    });
    const fail = () => {
      dead = true;
      while (waiters.length) waiters.shift().reject(new Error('guard helper exited'));
      child = null;
    };
    child.on('error', fail);
    child.on('exit', fail);
    child.stderr?.on('data', () => {});
    return child;
  }

  async function ask(payload) {
    const proc = ensure();
    if (!proc || dead) throw new Error('guard helper unavailable');
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        dead = true;
        try { proc.kill(); } catch { /* already gone */ }
        reject(new Error('guard helper timed out'));
      }, 5_000);
      waiters.push({
        resolve: (v) => { clearTimeout(timer); resolve(v); },
        reject: (e) => { clearTimeout(timer); reject(e); },
      });
      proc.stdin.write(`${JSON.stringify(payload)}\n`, (err) => {
        if (err) {
          const waiter = waiters.shift();
          if (waiter) { clearTimeout(timer); waiter.reject(err); }
        }
      });
    });
  }

  return {
    ask,
    get dead() { return dead; },
    stop() {
      dead = true;
      try { child?.stdin.end(); } catch { /* ignore */ }
      try { child?.kill(); } catch { /* ignore */ }
      child = null;
      while (waiters.length) waiters.shift().reject(new Error('guard helper stopped'));
    },
  };
}

export function createMachineGuard({ readSwapMb, getPowerW, now = () => Date.now(), helperBin = process.env.STRATA_MACHINE_GUARD_BIN, powerSpawner } = {}) {
  const powerStream = (powerSpawner ?? createPowermetricsStream)();
  // Monitor-reported power wins when present; the opt-in powermetrics
  // stream covers machines (Apple Silicon) where the monitor has none.
  const effectivePowerW = () => getPowerW?.() ?? powerStream.get() ?? null;
  const guard = new MachineGuard({
    mode: 'normal',
    presetCapGb: MODE_PRESETS.normal.capGb,
    now,
    swapReader: readSwapMb ?? packageReadSwapUsedMb,
    powerReader: effectivePowerW,
  });
  const helper = helperBin ? createRustHelper(helperBin) : null;
  let rustState = null;
  let rustTimer = null;
  let thermalLimitC = 95;
  let ticking = false;

  async function tickRust() {
    const state = await helper.ask({
      mode: guard.mode,
      presetCapGb: guard.presetCapGb,
      powerW: effectivePowerW(),
    });
    if (!state || typeof state.mode !== 'string') throw new Error('bad helper state');
    rustState = state;
    return state;
  }

  // Helper state is only authoritative while it matches the settings the
  // host currently holds; a mode/cap change lands here before the helper's
  // reply does, and the JS guard already reflects the new settings then.
  const rustFresh = () => Boolean(rustState) && !helper?.dead && rustState.mode === guard.mode && rustState.presetCapGb === guard.presetCapGb;

  function snapshot() {
    if (rustFresh()) {
      return {
        mode: rustState.mode,
        swapUsedMb: rustState.swapUsedMb == null ? null : Math.round(rustState.swapUsedMb),
        powerW: rustState.powerW ?? null,
        powerGuard: powerStream.state() === 'on',
        powerStarting: powerStream.state() === 'starting',
        powerError: powerStream.error,
        presetCapGb: rustState.presetCapGb,
        reducedGb: rustState.reducedGb,
        effectiveCapGb: round1(rustState.effectiveCapGb),
        guardOn: rustState.mode === 'normal',
        thermalGuardOn: rustState.mode !== 'sport',
        thermalLimitC: rustState.mode === 'sport' ? null : thermalLimitC,
        lastAction: rustState.lastAction,
        reason: rustState.reason,
        at: rustState.atMs == null ? null : new Date(rustState.atMs).toISOString(),
      };
    }
    const state = guard.getState();
    return {
      mode: state.mode,
      swapUsedMb: state.swapUsedMb == null ? null : Math.round(state.swapUsedMb),
      powerW: state.powerW,
      powerGuard: powerStream.state() === 'on',
      powerStarting: powerStream.state() === 'starting',
      powerError: powerStream.error,
      presetCapGb: state.presetCapGb,
      reducedGb: state.reducedGb,
      effectiveCapGb: round1(state.effectiveCapGb),
      guardOn: state.backdown,
      thermalGuardOn: state.thermalGuard,
      thermalLimitC: state.thermalGuard ? thermalLimitC : null,
      lastAction: state.lastAction,
      reason: state.reason,
      at: state.at == null ? null : new Date(state.at).toISOString(),
    };
  }

  async function tick() {
    if (ticking) return snapshot();
    ticking = true;
    try {
      if (helper && !helper.dead) {
        try {
          await tickRust();
        } catch {
          rustState = null; // latched dead in the helper; JS path takes over
          await guard.poll();
        }
      } else {
        await guard.poll();
      }
    } finally { ticking = false; }
    return snapshot();
  }

  function setSettings({ mode, capGb, thermalLimitC: nextThermal, powerGuard } = {}) {
    if (powerGuard !== undefined && typeof powerGuard !== 'boolean') {
      throw new Error(`powerGuard must be a boolean, got ${JSON.stringify(powerGuard)}`);
    }
    if (mode !== undefined && !['normal', 'performance', 'sport'].includes(mode)) {
      throw new Error(`mode must be 'normal', 'performance' or 'sport', got ${JSON.stringify(mode)}`);
    }
    if (capGb !== undefined) {
      const value = Number(capGb);
      if (!Number.isFinite(value) || value < 5.0 || value > 64) throw new Error('capGb must be between 5 and 64');
    }
    if (nextThermal !== undefined && nextThermal !== null) {
      const value = Number(nextThermal);
      if (!Number.isFinite(value) || value < 40 || value > 120) throw new Error('thermalLimitC must be between 40 and 120');
      thermalLimitC = value;
    }
    if (powerGuard === true) void powerStream.start().catch(() => { /* surfaced via snapshot.powerError */ });
    else if (powerGuard === false) powerStream.stop();
    guard.setMode(mode ?? guard.mode, capGb !== undefined ? round1(Number(capGb)) : guard.presetCapGb);
    if (guard.mode === 'normal') void tick();
    else if (helper && !helper.dead) void tick(); // refresh helper state to the off/reduced-0 decision
    return snapshot();
  }

  function start() {
    void tick();
    if (helper && !helper.dead) {
      rustTimer = setInterval(() => { void tick(); }, 10_000);
      rustTimer.unref?.();
    } else {
      guard.start(10_000);
    }
  }

  function stop() {
    powerStream.stop();
    guard.stop();
    if (rustTimer) clearInterval(rustTimer);
    rustTimer = null;
    helper?.stop();
  }

  return {
    snapshot,
    setSettings,
    tick,
    start,
    stop,
    reducedGb: () => (rustFresh() ? rustState.reducedGb : guard.reducedGb),
  };
}
