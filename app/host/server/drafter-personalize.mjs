/**
 * Cleanroom MIT opt-in idle drafter personalization scheduler & acceptance telemetry.
 *
 * Track 2 empirical gate result: hidden-state L2 regression (df_norm -> x_norm) was
 * rejected on Muse-Glimmer DFlash-2 due to a 5.0x norm mismatch (cos=-0.023).
 * Telemetry and idle duty gating are active now; live drafter weight updates remain
 * gated until a logit-KL trainer backend lands.
 */

export const MAX_DUTY_CYCLE = 0.6;
export const MIN_DUTY_CYCLE = 0.1;

export const DEFAULT_PERSONALIZE_CONFIG = Object.freeze({
  enabled: false,
  dutyCycle: 0.5,
  minIdleMinutes: 10,
  backend: 'logit-kl-pending',
});

export const EMPIRICAL_NOTE =
  'Hidden-state L2 regression (df_norm -> x_norm) was empirically rejected on Muse-Glimmer DFlash-2 (5.0x norm mismatch, cos=-0.023). Acceptance telemetry and idle duty scheduling are active now; live drafter weight updates await the logit-KL trainer backend.';

/**
 * Validate idle personalization settings. Duty cycle is strictly bounded to [0.1, 0.6].
 */
export function validatePersonalizeConfig(input = {}) {
  const enabled = Boolean(input.enabled);
  const dutyCycle = Number(input.dutyCycle ?? DEFAULT_PERSONALIZE_CONFIG.dutyCycle);
  if (!Number.isFinite(dutyCycle) || dutyCycle < MIN_DUTY_CYCLE || dutyCycle > MAX_DUTY_CYCLE) {
    throw new Error(`Duty cycle must be between ${MIN_DUTY_CYCLE} and ${MAX_DUTY_CYCLE}.`);
  }
  const minIdleMinutes = Number(input.minIdleMinutes ?? DEFAULT_PERSONALIZE_CONFIG.minIdleMinutes);
  if (!Number.isInteger(minIdleMinutes) || minIdleMinutes < 1 || minIdleMinutes > 120) {
    throw new Error('Minimum idle minutes must be an integer between 1 and 120.');
  }
  return {
    enabled,
    dutyCycle,
    minIdleMinutes,
    backend: 'logit-kl-pending',
  };
}

/**
 * Decide whether an idle drafter-personalization cycle may run right now.
 */
export function shouldRunIdleCycle(config, runtime = {}) {
  if (!config?.enabled) return { run: false, reason: 'disabled' };
  if (runtime.activeInference) return { run: false, reason: 'inference-active' };
  if (runtime.onBattery) return { run: false, reason: 'on-battery' };
  const idleMs = Number(runtime.idleMs ?? 0);
  const minIdleMs = Number(config.minIdleMinutes ?? DEFAULT_PERSONALIZE_CONFIG.minIdleMinutes) * 60_000;
  if (idleMs < minIdleMs) return { run: false, reason: 'not-idle-enough' };
  if (config.backend === 'logit-kl-pending') {
    return { run: false, reason: 'awaiting-logit-kl-trainer' };
  }
  return { run: true, reason: 'ready', dutyCycle: config.dutyCycle };
}

/**
 * Rolling ring buffer tracking speculative draft acceptance rates per model.
 */
export function createAcceptanceTracker({ maxSamples = 200 } = {}) {
  const cap = Math.max(10, Math.floor(Number(maxSamples) || 200));
  const samples = [];

  const record = ({ modelId, drafter = 'unknown', acceptRate, tokS = null, effort = null, at = Date.now() }) => {
    const rate = Number(acceptRate);
    if (!Number.isFinite(rate) || rate < 0 || rate > 1) {
      throw new Error('acceptRate must be a finite number between 0 and 1.');
    }
    const entry = {
      modelId: String(modelId ?? 'default').slice(0, 160),
      drafter: String(drafter ?? 'unknown').slice(0, 64),
      acceptRate: rate,
      tokS: Number.isFinite(Number(tokS)) ? Number(tokS) : null,
      effort: effort ? String(effort).slice(0, 32) : null,
      at: Number(at),
    };
    samples.push(entry);
    if (samples.length > cap) samples.splice(0, samples.length - cap);
    return entry;
  };

  const summary = (modelId = null) => {
    const rows = modelId ? samples.filter(s => s.modelId === modelId) : samples;
    if (!rows.length) {
      return {
        samples: 0,
        meanAcceptPct: null,
        baselineAcceptPct: null,
        deltaPp: null,
        driftAlert: false,
      };
    }
    const mean = arr => arr.reduce((sum, x) => sum + x.acceptRate, 0) / arr.length;
    const meanPct = Math.round(mean(rows) * 10000) / 100;
    const baselineSlice = rows.slice(0, Math.min(5, rows.length));
    const recentSlice = rows.slice(-Math.min(5, rows.length));
    const baselinePct = Math.round(mean(baselineSlice) * 10000) / 100;
    const recentPct = Math.round(mean(recentSlice) * 10000) / 100;
    const deltaPp = Math.round((recentPct - baselinePct) * 100) / 100;
    const driftAlert = rows.length >= 10 && deltaPp < -4.0;

    return {
      samples: rows.length,
      meanAcceptPct: meanPct,
      baselineAcceptPct: baselinePct,
      deltaPp,
      driftAlert,
    };
  };

  return { record, summary };
}
