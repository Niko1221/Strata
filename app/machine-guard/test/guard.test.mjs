import { describe, test } from 'node:test';
import assert from 'node:assert/strict';

import {
  GUARD_DEFAULTS,
  MODE_PRESETS,
  MachineGuard,
  decideBackdown,
  extractPowerW,
  normalizeMode,
  parseLinuxSwapUsedMb,
  parseSwapUsageMb,
  sportAckReady,
  sportAckRemainingMs,
  sumDevicePowerW,
} from '../index.mjs';

const at = (ms) => ({ nowMs: ms });

describe('mode presets + aliases', () => {
  test('normal is the renamed leave-space mode, backdown on', () => {
    assert.equal(MODE_PRESETS.normal.label, 'Normal mode');
    assert.equal(MODE_PRESETS.normal.backdown, true);
    assert.equal(MODE_PRESETS.normal.thermalGuard, true);
    assert.equal(MODE_PRESETS.normal.capGb, 7.9);
  });

  test('performance + sport never back down; sport drops the thermal guard', () => {
    assert.equal(MODE_PRESETS.performance.backdown, false);
    assert.equal(MODE_PRESETS.sport.backdown, false);
    assert.equal(MODE_PRESETS.sport.thermalGuard, false);
    assert.equal(MODE_PRESETS.sport.label, 'Sport+');
  });

  test('normalizeMode tolerates old names, falls back to normal', () => {
    assert.equal(normalizeMode('Leave space for my work'), 'normal');
    assert.equal(normalizeMode('leave-space'), 'normal');
    assert.equal(normalizeMode('Sport+'), 'sport');
    assert.equal(normalizeMode(' PERFORMANCE '), 'performance');
    assert.equal(normalizeMode('nonsense'), 'normal');
    assert.equal(normalizeMode(undefined), 'normal');
  });
});

describe('decideBackdown thresholds (Normal mode)', () => {
  const base = { mode: 'normal', presetCapGb: 7.9, lastStepAtMs: 0 };

  test('swap at exactly 1 GB steps down 0.5 GB; just under holds', () => {
    const over = decideBackdown({ ...base, swapUsedMb: 1024, powerW: null, ...at(100_000) });
    assert.equal(over.action, 'step-down');
    assert.equal(over.reason, 'swap');
    assert.equal(over.reducedGb, 0.5);
    assert.equal(over.effectiveCapGb, 7.4);

    const under = decideBackdown({ ...base, swapUsedMb: 1023, powerW: null, ...at(100_000) });
    assert.equal(under.action, 'hold');
    assert.equal(under.reducedGb, 0);
  });

  test('power at 28 W (close to 30) steps down; 27.9 holds', () => {
    assert.equal(decideBackdown({ ...base, swapUsedMb: 0, powerW: 28, ...at(1) }).action, 'step-down');
    assert.equal(decideBackdown({ ...base, swapUsedMb: 0, powerW: 27.9, ...at(1) }).action, 'hold');
  });

  test('unreported power (null) never triggers and never blocks', () => {
    const d = decideBackdown({ ...base, swapUsedMb: 2048, powerW: null, ...at(5) });
    assert.deepEqual(d.triggeredBy, ['swap']);
    assert.equal(d.action, 'step-down');
  });

  test('cooldown blocks a second step', () => {
    const d = decideBackdown({
      ...base, swapUsedMb: 4096, powerW: null, reducedGb: 0.5, lastStepAtMs: 100_000, ...at(110_000),
    });
    assert.equal(d.action, 'hold');
    assert.equal(d.reason, 'cooldown');
    assert.equal(d.reducedGb, 0.5);
  });

  test('floor: never reduces below floorCapGb', () => {
    const d = decideBackdown({
      mode: 'normal', presetCapGb: 5.5, swapUsedMb: 9999, powerW: 60, reducedGb: 0.5, lastStepAtMs: 0, ...at(9_999_999),
    });
    assert.equal(d.reducedGb, 0.5);
    assert.equal(d.effectiveCapGb, 5.0);
    assert.equal(d.action, 'hold');
    assert.equal(d.reason, 'floor');
  });

  test('hysteresis: mid-band readings hold a reduction', () => {
    const d = decideBackdown({
      ...base, swapUsedMb: 700, powerW: 26, reducedGb: 0.5, ...at(9_999_999),
    });
    assert.equal(d.action, 'hold');
    assert.equal(d.reason, 'recovery-band');
    assert.equal(d.reducedGb, 0.5);
  });

  test('recovered readings step back up (swap-triggered reduction, power null)', () => {
    const d = decideBackdown({
      ...base, swapUsedMb: 100, powerW: null, reducedGb: 1.0, ...at(9_999_999),
    });
    assert.equal(d.action, 'step-up');
    assert.equal(d.reducedGb, 0.5);
    assert.equal(d.effectiveCapGb, 7.4);
  });
});

describe('decideBackdown mode gating', () => {
  test('performance and sport force reduction to zero', () => {
    for (const mode of ['performance', 'sport']) {
      const d = decideBackdown({
        mode, presetCapGb: 12, swapUsedMb: 99999, powerW: 999, reducedGb: 2, nowMs: 1, lastStepAtMs: 0,
      });
      assert.equal(d.action, 'off');
      assert.equal(d.reducedGb, 0);
      assert.equal(d.effectiveCapGb, 12);
    }
  });

  test('defaults are the documented user values', () => {
    assert.equal(GUARD_DEFAULTS.swapTriggerMb, 1024);
    assert.equal(GUARD_DEFAULTS.powerTriggerW, 28);
    assert.equal(GUARD_DEFAULTS.stepGb, 0.5);
    assert.equal(GUARD_DEFAULTS.floorCapGb, 5.0);
  });
});

describe('readers', () => {
  test('parses macOS vm.swapusage', () => {
    const text = 'total = 2048.00M  used = 1024.50M  encrypted = 1024.50M  flags = 0x0';
    assert.equal(parseSwapUsageMb(text), 1024.5);
    assert.equal(parseSwapUsageMb('used = 1.50G'), 1536);
    assert.equal(parseSwapUsageMb('garbage'), null);
    assert.equal(parseSwapUsageMb(null), null);
  });

  test('parses Linux /proc/meminfo swap', () => {
    const text = 'SwapTotal:        2048 kB\nSwapFree:          512 kB\n';
    assert.equal(parseLinuxSwapUsedMb(text), 1.5);
    assert.equal(parseLinuxSwapUsedMb('SwapTotal: 2048 kB\n'), null);
  });

  test('power extraction is honest about nulls', () => {
    assert.equal(extractPowerW({ hardware: { powerW: 21.5 } }), 21.5);
    assert.equal(extractPowerW({ hardware: { powerW: null } }), null);
    assert.equal(extractPowerW({}), null);
    assert.equal(sumDevicePowerW([{ powerW: 10 }, { powerW: null }, { powerW: 5 }]), 15);
    assert.equal(sumDevicePowerW([{ powerW: null }]), null);
    assert.equal(sumDevicePowerW([]), null);
  });
});

describe('Sport+ timed acknowledgement', () => {
  test('confirm unlocks only after the wait', () => {
    assert.equal(sportAckReady(1_000, 5_999), false);
    assert.equal(sportAckRemainingMs(1_000, 5_999), 1);
    assert.equal(sportAckReady(1_000, 6_000), true);
    assert.equal(sportAckRemainingMs(1_000, 6_000), 0);
  });
});

describe('MachineGuard controller', () => {
  test('steps down under pressure, respects cooldown, recovers, sport+ clears', () => {
    let now = 1_000_000;
    const guard = new MachineGuard({ mode: 'normal', now: () => now });
    assert.equal(guard.getState().presetCapGb, 7.9);

    let state = guard.tick({ swapUsedMb: 2048, powerW: null });
    assert.equal(state.reducedGb, 0.5);
    assert.equal(state.effectiveCapGb, 7.4);

    // Cooldown: still over, but no second step yet.
    now += 10_000;
    state = guard.tick({ swapUsedMb: 2048, powerW: null });
    assert.equal(state.reducedGb, 0.5);
    assert.equal(state.reason, 'cooldown');

    // Cooldown elapsed: another step (power also over now).
    now += 25_000;
    state = guard.tick({ swapUsedMb: 2048, powerW: 31 });
    assert.equal(state.reducedGb, 1.0);
    assert.equal(state.reason, 'swap+power');

    // Recovered: steps back up.
    now += 31_000;
    state = guard.tick({ swapUsedMb: 64, powerW: 18 });
    assert.equal(state.reducedGb, 0.5);
    assert.equal(state.lastAction, 'step-up');

    // Sport+ clears the reduction and reports guard off.
    state = guard.setMode('sport');
    assert.equal(state.reducedGb, 0);
    assert.equal(state.effectiveCapGb, 12.0);
    assert.equal(state.thermalGuard, false);
    assert.equal(state.backdown, false);
  });

  test('listeners fire on steps and mode changes; bad listeners are contained', () => {
    const guard = new MachineGuard({ mode: 'normal', now: () => 5_000_000 });
    const seen = [];
    guard.on(() => { throw new Error('bad listener'); });
    guard.on((s) => seen.push(s.reducedGb));
    guard.tick({ swapUsedMb: 5000, powerW: null });
    guard.setMode('performance');
    assert.deepEqual(seen, [0.5, 0]);
  });

  test('poll() uses injected readers and tolerates reader failures', async () => {
    const guard = new MachineGuard({
      mode: 'normal',
      now: () => 9_000_000,
      swapReader: async () => 2048,
      powerReader: async () => { throw new Error('no sensor'); },
    });
    const state = await guard.poll();
    assert.equal(state.swapUsedMb, 2048);
    assert.equal(state.powerW, null);
    assert.equal(state.reducedGb, 0.5);
  });
});
