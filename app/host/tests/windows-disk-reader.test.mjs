import test from 'node:test';
import assert from 'node:assert/strict';
import { parseWindowsDiskLine, createWindowsDiskReader, diskRate } from '../server/system-telemetry.mjs';

test('native Win32 bridge disk reader caches PDH counters and expires stale values (#12270)', async () => {
  let clock = 1000, calls = 0;
  const reader = createWindowsDiskReader({
    fetchCounters: async () => { calls++; return { ok: true, read: 1000, write: 2000, at: clock }; },
    intervalSec: 4,
    now: () => clock,
  });
  try {
    await reader.refresh();
    assert.deepEqual(reader.read(), { read: 1000, write: 2000, at: 1000 });
    assert.ok(calls >= 1);
    clock += 25_000;
    assert.equal(reader.read(), null, 'stale counter reading expires');
  } finally { reader.stop(); }
});

test('unavailable bridge returns null without throwing', async () => {
  const reader = createWindowsDiskReader({ fetchCounters: async () => null, now: () => 1000 });
  try {
    await reader.refresh();
    assert.equal(reader.read(), null);
  } finally { reader.stop(); }
});

test('garbage lines are ignored and a repeated reading gives no new rate', () => {
  assert.equal(parseWindowsDiskLine('Name : x'), null);
  assert.deepEqual(parseWindowsDiskLine('12 34\r'), { read: 12, write: 34 });
  const prev = { time: 0, counters: { read: 0, write: 0, at: 1000 } };
  assert.deepEqual(diskRate(prev, { read: 1048576, write: 0, at: 2000 }, 5000), { readMbs: 1, writeMbs: 0 });
});
