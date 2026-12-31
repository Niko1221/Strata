// A check that runs longer than the watchdog allows a quiet turn: the first check and the gate are no tool call, so only the mark `gate` keeps the turn alive.
import test from 'node:test';
import assert from 'node:assert/strict';
import { CHECK, READ, bench, finish, skip, write } from './helpers/goal-rig.mjs';

test('a check three times as long as the watchdog waits does not end the turn', { skip, timeout: 240_000 }, async t => {
  const L = await bench(t, { stallMs: 4000, files: { 'a.txt': '0', 'long.mjs': 'await new Promise(r => setTimeout(r, 12000));' + CHECK.replace("import { readFileSync } from 'node:fs';", "const { readFileSync } = await import('node:fs');") } });
  L.play(/./, [READ, write('a.txt', 1), finish()]);
  L.goals.command('c', 'a.txt holds 1\ncheck: node long.mjs 1', { dir: L.dir, opts: { mode: 'bypass' } });
  const run = await L.rests('c', 180_000); assert.equal(run.state, 'done', JSON.stringify(run)); assert.deepEqual([run.rows[0].state, run.rows[0].steps], ['reached', 3]);
  assert.equal(L.asked.length, 3, 'no request was made twice'); assert.equal(L.wakes.length, 1, 'one turn, never ended and started again');
});
