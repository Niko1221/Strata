// The watchdog limits the person can lift from the app's environment (#3886). Pure: no Harness, no network.
import test from 'node:test';
import assert from 'node:assert/strict';
import { envStallMs } from '../server/agent/agent-bridge.mjs';

test('unset or empty keeps the shipped default: 4 minutes of silence, 20 minutes of tool', () => {
  assert.equal(envStallMs({}, 'STRATA_STALL_MINUTES', 4), 4 * 60_000);
  assert.equal(envStallMs({ STRATA_STALL_MINUTES: '' }, 'STRATA_STALL_MINUTES', 4), 4 * 60_000);
  assert.equal(envStallMs({ STRATA_STALL_TOOL_MINUTES: '  ' }, 'STRATA_STALL_TOOL_MINUTES', 20), 20 * 60_000);
});

test('plain minutes are honored, decimals included', () => {
  assert.equal(envStallMs({ STRATA_STALL_MINUTES: '10' }, 'STRATA_STALL_MINUTES', 4), 10 * 60_000);
  assert.equal(envStallMs({ STRATA_STALL_MINUTES: ' 45 ' }, 'STRATA_STALL_MINUTES', 4), 45 * 60_000);
  assert.equal(envStallMs({ STRATA_STALL_TOOL_MINUTES: '0.5' }, 'STRATA_STALL_TOOL_MINUTES', 20), 30_000);
});

test('0 or negative never ends the turn for silence or a long tool', () => {
  assert.equal(envStallMs({ STRATA_STALL_MINUTES: '0' }, 'STRATA_STALL_MINUTES', 4), Infinity);
  assert.equal(envStallMs({ STRATA_STALL_TOOL_MINUTES: '-1' }, 'STRATA_STALL_TOOL_MINUTES', 20), Infinity);
});

test('the 90 s "never became live" cut lifts the same way (#3886)', () => {
  assert.equal(envStallMs({}, 'STRATA_STALL_LIVE_MINUTES', 1.5), 90_000);
  assert.equal(envStallMs({ STRATA_STALL_LIVE_MINUTES: '5' }, 'STRATA_STALL_LIVE_MINUTES', 1.5), 300_000);
  assert.equal(envStallMs({ STRATA_STALL_LIVE_MINUTES: '0.25' }, 'STRATA_STALL_LIVE_MINUTES', 1.5), 15_000);
  assert.equal(envStallMs({ STRATA_STALL_LIVE_MINUTES: '0' }, 'STRATA_STALL_LIVE_MINUTES', 1.5), Infinity);
});

test('garbage is ignored, not fatal: the shipped default stands and the host starts', () => {
  assert.equal(envStallMs({ STRATA_STALL_MINUTES: 'ten minutes' }, 'STRATA_STALL_MINUTES', 4), 4 * 60_000);
  assert.equal(envStallMs({ STRATA_STALL_MINUTES: '1e999' }, 'STRATA_STALL_MINUTES', 4), 4 * 60_000);
});
