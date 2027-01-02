import test from 'node:test';
import assert from 'node:assert/strict';
import { nearestSample, referencePaths, sampleAxis, speedScale } from '../src/lib/monitor-chart.ts';

test('irregular clock samples use the same positions for rendering and hit-testing', () => {
  const axis = sampleAxis(4, [100, 200, 300, 1100]);
  assert.deepEqual(axis.x, [0, 10, 20, 100]);
  assert.equal(referencePaths([1, 2, 3, 4], 4, axis).points[1][0], 10);
  assert.equal(nearestSample(axis.x, 23), 2);
  assert.equal(nearestSample(axis.x, -5), 0);
  assert.equal(nearestSample(axis.x, 105), 3);
});

test('indexed history and invalid or incomplete clocks only expose sample numbers', () => {
  for (const times of [[], [10, 20], [10, 20, 20], [10, 20, 1], [1, 2, NaN]]) {
    const axis = sampleAxis(3, times);
    assert.deepEqual(axis.x, [0, 50, 100]);
    assert.deepEqual(axis.timestamps, []);
  }
});

test('isolated readings stay visible, including zero and a single observation', () => {
  const data = referencePaths([null, 8, NaN, 0, undefined, 2, 4], 8);
  assert.deepEqual(data.dots, [data.points[1], data.points[3]]);
  assert.equal(data.dots[1][1], 30);
  assert.equal(data.paths.length, 1);
  assert.deepEqual(referencePaths([42]).dots, [[50, 4]]);
  assert.deepEqual(referencePaths([null, undefined, NaN]).dots, []);
});

test('a clock outage breaks the stroke while sparse regular sampling stays connected', () => {
  const data = [1, 2, 3, 4];
  assert.equal(referencePaths(data, 10, sampleAxis(4, [1000, 2000, 40000, 41000])).paths.length, 2);
  assert.equal(referencePaths(data, 10, sampleAxis(4, [1000, 21000, 41000, 61000])).paths.length, 1);
});

test('speed tracks use stable readable scales independent of the other series', () => {
  assert.deepEqual(speedScale(26.8), { top: 30, divisions: 3 });
  assert.deepEqual(speedScale(24.8), speedScale(26.8));
  assert.deepEqual(speedScale(642), { top: 800, divisions: 2 });
  for (const peak of [0, 0.0007, 0.1, 1, 9.8, 40, 100, 20000]) {
    const scale = speedScale(peak);
    assert.ok(scale.top > 0 && scale.top >= peak);
  }
});
