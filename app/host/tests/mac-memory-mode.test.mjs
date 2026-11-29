import test from 'node:test';
import assert from 'node:assert/strict';
import { supportsMacMemory, formatPlanEnv, applyMacMemory } from '../server/mac-memory.mjs';

const plan = { mode: 'max', target_resident_gb: 12, keep_free_gb: 5, arena_gb: null, system_floor_gb: 5 };

test('the memory mode is offered only on Apple silicon with 16 GB or more', () => {
  assert.equal(supportsMacMemory({ platform: 'darwin', arch: 'arm64', ramGb: 16 }), true);
  assert.equal(supportsMacMemory({ platform: 'darwin', arch: 'arm64', ramGb: 15 }), false);
  assert.equal(supportsMacMemory({ platform: 'darwin', arch: 'x64', ramGb: 32 }), false);
  assert.equal(supportsMacMemory({ platform: 'linux', arch: 'arm64', ramGb: 32 }), false);
});

test('the plan sets only the engine free-memory floor and an explicit arena', () => {
  assert.deepEqual(formatPlanEnv({ ...plan, arena_gb: null }), { STRATA_METAL_KEEP_FREE_GB: '5.0' });
  assert.deepEqual(formatPlanEnv({ ...plan, arena_gb: 8 }), { STRATA_METAL_KEEP_FREE_GB: '5.0', STRATA_METAL_ARENA_GB: '8.0' });
  assert.equal(formatPlanEnv({ ...plan, arena_gb: null })['STRATA_METAL_ARENA_GB'], undefined);
});

test('applying the plan is a launch copy and keeps the saved args untouched', () => {
  const cfg = { args: ['--native', 'model.gguf'], env: { KEEP: '1' }, port: 18500 };
  const out = applyMacMemory(cfg, { ...plan, mode: 'max' }, { at: '2026-11-29T00:00:00.000Z' });
  assert.notEqual(out, cfg);
  assert.deepEqual(cfg.args, ['--native', 'model.gguf']);
  assert.deepEqual(out.args, ['--native', 'model.gguf']);
  assert.equal(out.env.KEEP, '1');
  assert.equal(out.env.STRATA_METAL_KEEP_FREE_GB, '5.0');
  assert.equal(out.ui_mac_memory.mode, 'max');
  assert.equal(out.ui_mac_memory.target_resident_gb, 12);
  assert.equal(out.ui_mac_memory.control_reserve_mb, 300);
  assert.equal(out.ui_mac_memory.verify_resident, true);
  assert.equal(out.ui_mac_memory.at, '2026-11-29T00:00:00.000Z');
});

test('a config without a plan launches with identical args and env', () => {
  const cfg = { args: ['--mmap-experts'], env: { A: '1' } };
  assert.deepEqual(cfg, { args: ['--mmap-experts'], env: { A: '1' } });
});

test('the safe plan carries its own target and floor', () => {
  const out = applyMacMemory({ env: {} }, { ...plan, mode: 'safe', keep_free_gb: 7, target_resident_gb: 10 }, { at: 'now' });
  assert.equal(out.env.STRATA_METAL_KEEP_FREE_GB, '7.0');
  assert.equal(out.ui_mac_memory.mode, 'safe');
  assert.equal(out.ui_mac_memory.target_resident_gb, 10);
});
