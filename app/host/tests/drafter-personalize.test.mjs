import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_PERSONALIZE_CONFIG,
  EMPIRICAL_NOTE,
  createAcceptanceTracker,
  shouldRunIdleCycle,
  validatePersonalizeConfig,
} from '../server/drafter-personalize.mjs';

test('validatePersonalizeConfig bounds duty cycle to [0.1, 0.6] and keeps logit-kl-pending backend', () => {
  assert.deepEqual(validatePersonalizeConfig({}), DEFAULT_PERSONALIZE_CONFIG);
  assert.equal(validatePersonalizeConfig({ enabled: true, dutyCycle: 0.6, minIdleMinutes: 15 }).backend, 'logit-kl-pending');
  assert.throws(() => validatePersonalizeConfig({ dutyCycle: 0.61 }), /Duty cycle/);
  assert.throws(() => validatePersonalizeConfig({ dutyCycle: 0.05 }), /Duty cycle/);
  assert.throws(() => validatePersonalizeConfig({ minIdleMinutes: 0 }), /idle minutes/);
  assert.match(EMPIRICAL_NOTE, /5\.0x norm mismatch/i);
});

test('shouldRunIdleCycle enforces disabled, active inference, battery, idle time, and trainer gate', () => {
  const cfg = { enabled: true, dutyCycle: 0.5, minIdleMinutes: 10, backend: 'logit-kl-pending' };
  assert.equal(shouldRunIdleCycle({ ...cfg, enabled: false }, {}).reason, 'disabled');
  assert.equal(shouldRunIdleCycle(cfg, { activeInference: true, idleMs: 999_999 }).reason, 'inference-active');
  assert.equal(shouldRunIdleCycle(cfg, { onBattery: true, idleMs: 999_999 }).reason, 'on-battery');
  assert.equal(shouldRunIdleCycle(cfg, { idleMs: 60_000 }).reason, 'not-idle-enough');
  assert.equal(shouldRunIdleCycle(cfg, { idleMs: 11 * 60_000 }).reason, 'awaiting-logit-kl-trainer');
  assert.deepEqual(
    shouldRunIdleCycle({ ...cfg, backend: 'logit-kl-ready' }, { idleMs: 11 * 60_000 }),
    { run: true, reason: 'ready', dutyCycle: 0.5 },
  );
});

test('createAcceptanceTracker detects acceptance drift after baseline', () => {
  const tracker = createAcceptanceTracker({ maxSamples: 50 });
  assert.equal(tracker.summary().samples, 0);
  assert.equal(tracker.summary().driftAlert, false);

  for (let i = 0; i < 5; i++) tracker.record({ modelId: 'glimmer', drafter: 'dflash2', acceptRate: 0.42 });
  for (let i = 0; i < 5; i++) tracker.record({ modelId: 'glimmer', drafter: 'dflash2', acceptRate: 0.34 });

  const s = tracker.summary('glimmer');
  assert.equal(s.samples, 10);
  assert.equal(s.baselineAcceptPct, 42);
  assert.equal(s.meanAcceptPct, 38);
  assert.equal(s.deltaPp, -8);
  assert.equal(s.driftAlert, true);
  assert.throws(() => tracker.record({ modelId: 'glimmer', acceptRate: 1.5 }), /between 0 and 1/);
});
