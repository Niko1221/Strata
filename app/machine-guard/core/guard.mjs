/**
 * machine-guard core — pure, dependency-free, platform-agnostic.
 *
 * This module knows nothing about macOS, HTTP, or any UI. Feed it readings
 * ({ swapUsedMb, powerW }) and a mode; it decides whether the host app should
 * step its effective memory cap down/up. Any app (desktop, CLI, game mod,
 * worker) can import it directly, or copy the file — it has no imports.
 *
 * Behaviour contract (the "same guard" every adopter implements):
 * - Modes: `normal` (back-down ON), `performance` (back-down OFF),
 *   `sport` (back-down OFF, thermal guard OFF, requires timed acknowledgement).
 * - In Normal mode only: swap used >= 1 GB (1024 MB) OR power >= 28 W
 *   ("close to 30 W") steps the effective cap down by 0.5 GB, at most one
 *   step per cooldown, never below the floor. When readings recover
 *   (swap < 512 MB and power < 25 W, or power unreported) it steps back up.
 * - Between the recover and trigger thresholds it holds (hysteresis) so the
 *   cap does not flap.
 */

/** @typedef {'normal' | 'performance' | 'sport'} GuardMode */

export const GUARD_DEFAULTS = Object.freeze({
  /** Swap used at/above this triggers a step-down. 1 GB = 1024 MB. */
  swapTriggerMb: 1024,
  /** Swap used below this (with power also recovered) allows a step-up. */
  swapRecoverMb: 512,
  /** Power draw at/above this ("close to 30 W") triggers a step-down. */
  powerTriggerW: 28,
  /** Power below this allows a step-up. */
  powerRecoverW: 25,
  /** Cap reduction per step, GB. */
  stepGb: 0.5,
  /** Effective cap never goes below this, GB. */
  floorCapGb: 5.0,
  /** Minimum time between two steps (down or up), ms. */
  cooldownMs: 30_000,
});

/**
 * Mode presets. `capGb` is the preset the adopter applies on mode switch;
 * `thermalGuard` says whether the adopter's own thermal guard stays on
 * (Sport+ turns it off); `backdown` gates this module's swap/power logic.
 */
export const MODE_PRESETS = Object.freeze({
  normal: Object.freeze({
    id: 'normal',
    // Historical name was "Leave space for my work"; renamed to Normal mode.
    label: 'Normal mode',
    capGb: 7.9,
    thermalGuard: true,
    backdown: true,
  }),
  performance: Object.freeze({
    id: 'performance',
    label: 'Performance mode',
    capGb: 12.0,
    thermalGuard: true,
    backdown: false,
  }),
  sport: Object.freeze({
    id: 'sport',
    label: 'Sport+',
    capGb: 12.0,
    thermalGuard: false,
    backdown: false,
    requiresTimedAck: true,
    ackWaitMs: 5_000,
  }),
});

const MODE_ALIASES = new Map([
  ['normal', 'normal'],
  ['leave-space', 'normal'],
  ['leave space for my work', 'normal'],
  ['leave-space-for-my-work', 'normal'],
  ['performance', 'performance'],
  ['perf', 'performance'],
  ['sport', 'sport'],
  ['sport+', 'sport'],
  ['sport-plus', 'sport'],
]);

/**
 * Normalise a mode string (tolerates the old "Leave space for my work" name
 * and "Sport+"). Unknown values fall back to `normal` — the safe mode.
 * @param {unknown} value
 * @returns {GuardMode}
 */
export function normalizeMode(value) {
  if (typeof value !== 'string') return 'normal';
  return MODE_ALIASES.get(value.trim().toLowerCase()) ?? 'normal';
}

/**
 * Milliseconds left before Sport+ may be enabled after its warning opened.
 * UI contract: confirm stays disabled while this is > 0; Cancel is always
 * enabled and focused first.
 * @param {number} openedAtMs  timestamp when the prompt opened
 * @param {number} nowMs
 * @param {number} [waitMs]
 * @returns {number} remaining ms (0 = may enable)
 */
export function sportAckRemainingMs(openedAtMs, nowMs, waitMs = MODE_PRESETS.sport.ackWaitMs) {
  return Math.max(0, waitMs - (nowMs - openedAtMs));
}

/** @param {number} openedAtMs @param {number} nowMs @param {number} [waitMs] */
export function sportAckReady(openedAtMs, nowMs, waitMs = MODE_PRESETS.sport.ackWaitMs) {
  return sportAckRemainingMs(openedAtMs, nowMs, waitMs) <= 0;
}

/**
 * Decide one guard step. Pure: same inputs → same decision; the caller owns
 * the clock/cooldown bookkeeping (lastStepAtMs) or uses controller.mjs.
 *
 * @param {object} input
 * @param {unknown} input.mode
 * @param {number|null} [input.swapUsedMb]  null = unreported (treated as not over for swap)
 * @param {number|null} [input.powerW]      null = unreported (never triggers; counts as recovered)
 * @param {number} [input.reducedGb]        current reduction below presetCapGb
 * @param {number} input.presetCapGb        cap for the active mode (GB)
 * @param {number} [input.nowMs]
 * @param {number} [input.lastStepAtMs]
 * @param {Partial<typeof GUARD_DEFAULTS>} [input.defaults]  overrides
 * @returns {{mode: GuardMode, reducedGb: number, effectiveCapGb: number,
 *   action: 'step-down'|'step-up'|'hold'|'off', reason: string,
 *   triggeredBy: string[]}}
 */
export function decideBackdown(input = {}) {
  const d = { ...GUARD_DEFAULTS, ...(input.defaults ?? {}) };
  const mode = normalizeMode(input.mode);
  const presetCapGb = finiteOr(input.presetCapGb, MODE_PRESETS[mode].capGb);
  const maxReduction = Math.max(0, presetCapGb - d.floorCapGb);
  const clampReduced = (v) => Math.min(Math.max(finiteOr(v, 0), 0), maxReduction);
  let reducedGb = clampReduced(input.reducedGb ?? 0);

  if (!MODE_PRESETS[mode].backdown) {
    return {
      mode,
      reducedGb: 0,
      effectiveCapGb: presetCapGb,
      action: 'off',
      reason: 'mode-no-backdown',
      triggeredBy: [],
    };
  }

  const nowMs = finiteOr(input.nowMs, Date.now());
  const lastStepAtMs = finiteOr(input.lastStepAtMs, 0);
  const swapUsedMb = nullableFinite(input.swapUsedMb);
  const powerW = nullableFinite(input.powerW);

  const triggeredBy = [];
  if (swapUsedMb != null && swapUsedMb >= d.swapTriggerMb) triggeredBy.push('swap');
  if (powerW != null && powerW >= d.powerTriggerW) triggeredBy.push('power');

  const inCooldown = lastStepAtMs > 0 && nowMs - lastStepAtMs < d.cooldownMs;

  if (triggeredBy.length > 0) {
    if (inCooldown) {
      return { mode, reducedGb, effectiveCapGb: presetCapGb - reducedGb, action: 'hold', reason: 'cooldown', triggeredBy };
    }
    if (reducedGb >= maxReduction) {
      return { mode, reducedGb, effectiveCapGb: presetCapGb - reducedGb, action: 'hold', reason: 'floor', triggeredBy };
    }
    reducedGb = clampReduced(reducedGb + d.stepGb);
    return {
      mode,
      reducedGb,
      effectiveCapGb: presetCapGb - reducedGb,
      action: 'step-down',
      reason: triggeredBy.join('+'),
      triggeredBy,
    };
  }

  // Recovery: both readings below their recover thresholds (unreported
  // power counts as recovered — it can never trigger, so it must not block
  // restoring a swap-triggered reduction).
  const swapRecovered = swapUsedMb == null || swapUsedMb < d.swapRecoverMb;
  const powerRecovered = powerW == null || powerW < d.powerRecoverW;
  if (reducedGb > 0 && swapRecovered && powerRecovered) {
    if (inCooldown) {
      return { mode, reducedGb, effectiveCapGb: presetCapGb - reducedGb, action: 'hold', reason: 'cooldown', triggeredBy };
    }
    reducedGb = clampReduced(reducedGb - d.stepGb);
    return {
      mode,
      reducedGb,
      effectiveCapGb: presetCapGb - reducedGb,
      action: 'step-up',
      reason: 'recovered',
      triggeredBy,
    };
  }

  // Hysteresis band (between recover and trigger) or nothing to restore.
  return {
    mode,
    reducedGb,
    effectiveCapGb: presetCapGb - reducedGb,
    action: 'hold',
    reason: reducedGb > 0 ? 'recovery-band' : 'within-thresholds',
    triggeredBy,
  };
}

function finiteOr(value, fallback) {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function nullableFinite(value) {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;
}
