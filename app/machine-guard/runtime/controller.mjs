import { GUARD_DEFAULTS, MODE_PRESETS, decideBackdown, normalizeMode } from '../core/guard.mjs';

/**
 * Stateful guard controller (RUNTIME layer). Transport-agnostic: the adopter supplies
 * readers (see ../platform/ for OS swap/power adapters) and a clock, and
 * applies `state.effectiveCapGb` wherever it sizes memory (engine launch
 * args, texture/arena budget, worker limits, ...). No timers run unless
 * `start()` is called; `tick()` can be driven by any loop the host owns
 * (game loop, setInterval, requestAnimationFrame throttle, ...).
 *
 * Apply rule for adopters: never resize live allocations mid-operation.
 * Apply the new effective cap at the next natural boundary (model load,
 * level load, scene change, next job). The controller only reports.
 */
export class MachineGuard {
  /**
   * @param {object} [options]
   * @param {unknown} [options.mode]            see normalizeMode()
   * @param {number} [options.presetCapGb]      defaults to the mode preset
   * @param {Partial<typeof GUARD_DEFAULTS>} [options.defaults]
   * @param {() => number} [options.now]        clock, injectable for tests
   * @param {() => (number|null|Promise<number|null>)} [options.swapReader]   → swap used MB
   * @param {() => (number|null|Promise<number|null>)} [options.powerReader]  → watts or null
   */
  constructor(options = {}) {
    this._now = options.now ?? (() => Date.now());
    this._defaults = { ...GUARD_DEFAULTS, ...(options.defaults ?? {}) };
    this._swapReader = options.swapReader ?? null;
    this._powerReader = options.powerReader ?? null;
    this._listeners = new Set();
    this._timer = null;

    this.mode = normalizeMode(options.mode);
    this.presetCapGb = finite(options.presetCapGb) ?? MODE_PRESETS[this.mode].capGb;
    this.reducedGb = 0;
    this._lastStepAtMs = 0;
    this._swapUsedMb = null;
    this._powerW = null;
    this._lastDecision = null;
    this._at = null;
  }

  /** Current preset object (capGb, thermalGuard, backdown, ...). */
  get preset() {
    return MODE_PRESETS[this.mode];
  }

  /**
   * Switch mode. Applies the mode's preset cap unless presetCapGb is given.
   * Entering a no-backdown mode clears any reduction immediately.
   */
  setMode(mode, presetCapGb) {
    this.mode = normalizeMode(mode);
    this.presetCapGb = finite(presetCapGb) ?? MODE_PRESETS[this.mode].capGb;
    if (!MODE_PRESETS[this.mode].backdown) this.reducedGb = 0;
    else this.reducedGb = Math.min(this.reducedGb, Math.max(0, this.presetCapGb - this._defaults.floorCapGb));
    this._notify('mode');
    return this.getState();
  }

  /** Subscribe to state changes. Returns an unsubscribe function. */
  on(listener) {
    this._listeners.add(listener);
    return () => this._listeners.delete(listener);
  }

  /**
   * One decision step from explicit readings (highest precedence — useful
   * when the host already polls telemetry). Readings left undefined keep
   * their last-known values; pass null explicitly for "unreported".
   */
  tick(readings = {}) {
    if ('swapUsedMb' in readings) this._swapUsedMb = cleanReading(readings.swapUsedMb);
    if ('powerW' in readings) this._powerW = cleanReading(readings.powerW);

    const nowMs = this._now();
    const decision = decideBackdown({
      mode: this.mode,
      swapUsedMb: this._swapUsedMb,
      powerW: this._powerW,
      reducedGb: this.reducedGb,
      presetCapGb: this.presetCapGb,
      nowMs,
      lastStepAtMs: this._lastStepAtMs,
      defaults: this._defaults,
    });

    const stepped = decision.action === 'step-down' || decision.action === 'step-up';
    this.reducedGb = decision.reducedGb;
    if (stepped) this._lastStepAtMs = nowMs;
    this._lastDecision = decision;
    this._at = nowMs;
    if (stepped || decision.action === 'off') this._notify('tick');
    return this.getState();
  }

  /** One decision step using the injected readers (async-safe). */
  async poll() {
    const [swapUsedMb, powerW] = await Promise.all([
      this._swapReader ? safeRead(this._swapReader) : null,
      this._powerReader ? safeRead(this._powerReader) : null,
    ]);
    const readings = {};
    if (this._swapReader) readings.swapUsedMb = swapUsedMb;
    if (this._powerReader) readings.powerW = powerW;
    return this.tick(readings);
  }

  /** Poll on an interval. Returns this; call stop() to end. */
  start(intervalMs = 10_000) {
    this.stop();
    this._timer = setInterval(() => { void this.poll(); }, intervalMs);
    this._timer.unref?.();
    return this;
  }

  stop() {
    if (this._timer) clearInterval(this._timer);
    this._timer = null;
  }

  /**
   * Serializable state — the exact JSON an adopter may expose over HTTP,
   * IPC, or a debug console. `powerW: null` means "not reported by this
   * platform/engine"; adopters must display that honestly, never invent.
   */
  getState() {
    return {
      mode: this.mode,
      label: MODE_PRESETS[this.mode].label,
      thermalGuard: MODE_PRESETS[this.mode].thermalGuard,
      backdown: MODE_PRESETS[this.mode].backdown,
      presetCapGb: this.presetCapGb,
      reducedGb: this.reducedGb,
      effectiveCapGb: this.presetCapGb - this.reducedGb,
      swapUsedMb: this._swapUsedMb,
      powerW: this._powerW,
      lastAction: this._lastDecision?.action ?? 'hold',
      reason: this._lastDecision?.reason ?? 'not-polled',
      at: this._at,
    };
  }

  _notify(_why) {
    const state = this.getState();
    for (const listener of this._listeners) {
      try { listener(state); } catch { /* a bad listener never breaks the guard */ }
    }
  }
}

function finite(value) {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function cleanReading(value) {
  const n = finite(value);
  return n != null && n >= 0 ? n : null;
}

async function safeRead(reader) {
  try {
    return cleanReading(await reader());
  } catch {
    return null; // unreadable sensor = unreported, never a crash, never a guess
  }
}
