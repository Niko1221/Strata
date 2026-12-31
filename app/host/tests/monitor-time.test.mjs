import test from 'node:test';
import assert from 'node:assert/strict';
import { sampleRange } from '../src/lib/monitor-time.ts';

test('monitor labels derive from the first and last sample, including irregular times and a single observation', () => {
  const start = Date.UTC(2026, 11, 18, 12, 0, 0);
  const end = start + 73000;
  const clock = new Intl.DateTimeFormat('de', { timeStyle: 'medium' });
  assert.deepEqual(sampleRange([start, start + 23000, end], 'de'), { last: end, label: `${clock.format(start)} – ${clock.format(end)}` });
  assert.deepEqual(sampleRange([end], 'de'), { last: end, label: clock.format(end) });
});

test('missing, duplicate, invalid and reversed clocks have no claimed time range', () => {
  for (const timestamps of [[], [null], [0], [1, NaN, 3], [Infinity], [1e30], [8, 8], [1, 4, 3]]) {
    assert.equal(sampleRange(timestamps, 'en'), null);
  }
});
