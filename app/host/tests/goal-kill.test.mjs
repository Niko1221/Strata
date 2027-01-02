// A goal of the engine whose host or Harness dies like in a power cut. It must end as it would have ended without that, and no check is skipped.
import test from 'node:test';
import assert from 'node:assert/strict';
import { rmSync } from 'node:fs';
import { join } from 'node:path';
import { CHECK, HANG, READ, finish, lab, skip, sleep, until, write } from './helpers/goal-rig.mjs';
const opt = { skip, timeout: 600_000 }, one = write('a.txt', 1);
/** A lab of its own for each case: it is the host that dies. */
const own = fn => async () => { const L = await lab(); try { await L.start(); await fn(L, await L.open('kill', { files: { 'a.txt': '0', 't.mjs': CHECK } })); } finally { await L.close(); } };

test('hang: the host dies in the middle of a reply; after the start the same session goes on and reaches the goal', opt, own(async (L, P) => {
  let hold = true; L.play(/kill:/, k => [READ, hold ? HANG : write('a.txt', 2), finish()][Math.min(k, 2)]);
  await P.send('/goal kill: a.txt holds 1\ncheck: node t.mjs 1'); await until(() => L.hung, 'the model hangs');
  await L.killHost(); P.close(); hold = false; P.put('a.txt', 1);          // measured again now, the check would be "green from the start"
  await L.start(); await L.open('kill', { again: true }); const run = await L.rests('kill');
  assert.equal(run.state, 'done'); assert.deepEqual([run.rows.length, run.rows[0].state, run.rows[0].part], [1, 'reached', 1]); assert.equal(P.file('a.txt'), '2');
  assert.match(run.rows[0].why, /failed and passes now/, 'the start value of before the kill counts'); assert.ok(L.asked.some(x => /This goal was interrupted/.test(x.rec.raw)), 'the worker was told');
}));

test('claimkill: the host dies while the check behind "finish" runs; the check runs again and no model is asked', opt, own(async (L, P) => {
  // a check of over 5 s runs only at the start and behind "finish", not after each edit
  P.put('slow.mjs', "import { existsSync, writeFileSync } from 'node:fs'; if (!existsSync('begun')) { writeFileSync('begun', '1'); await new Promise(r => setTimeout(r, 5500)); } if (existsSync('hold')) { writeFileSync('in-gate', '1'); await new Promise(r => setTimeout(r, 20000)); }" + CHECK);
  L.play(/kill:/, k => (k === 2 && P.put('hold', '1'), [READ, one, finish()][Math.min(k, 2)]));
  await P.send('/goal kill: a.txt holds 1\ncheck: node slow.mjs 1'); await until(() => P.file('in-gate'), 'the check behind finish runs'); assert.equal((await L.goal('kill')).run.state, 'working');
  await L.killHost(); P.close(); for (const f of ['hold', 'in-gate']) rmSync(join(P.folder, f), { force: true }); const n = L.asked.length;
  await L.start(); await L.open('kill', { again: true }); const run = await L.rests('kill');
  assert.equal(run.state, 'done'); assert.equal(run.rows[0].state, 'reached'); assert.match(run.rows[0].why, /failed and passes now/); assert.equal(L.asked.length, n, 'no request after the start');
}));

test('checkkills: a check during which the app dies twice is not started a third time', opt, own(async (L, P) => {
  P.put('end.mjs', "import { appendFileSync, existsSync } from 'node:fs'; if (existsSync('hold')) { appendFileSync('../begun', '1'); await new Promise(r => setTimeout(r, 60000)); }" + CHECK);
  L.play(/kill:/, k => (k === 1 && P.put('hold', '1'), [READ, finish()][Math.min(k, 1)])); const begun = n => until(() => P.file('../begun')?.length === n, `check ${n} runs`);
  await P.send('/goal kill: a.txt holds 1\ncheck: node end.mjs 1'); await begun(1); await L.killHost(); P.close();
  await L.start(); await begun(2); await L.killHost(); const n = L.asked.length; await L.start(); await L.open('kill', { again: true }); const run = await L.rests('kill');
  assert.deepEqual([run.rows[0].state, run.rows[0].end, P.file('../begun'), L.asked.length], ['parked', 'crash', '11', n]);
}));

test('pausekill: paused, then the Harness dies; "/goal resume" goes on in the same session', opt, own(async (L, P) => {
  let hold = true; L.play(/kill:/, k => [READ, hold ? HANG : one, one, finish()][Math.min(k, 3)]);
  await P.send('/goal kill: a.txt holds 1\ncheck: node t.mjs 1'); await until(() => L.hung, 'the model hangs');
  assert.equal((await L.post('/api/goal/pause', { chatId: 'kill' })).status, 200); const at = await L.rests('kill'); assert.deepEqual([at.state, at.rows[0]?.state], ['paused', 'working']);
  await L.killHarness(); hold = false; const asked = L.asked.length; await sleep(1500); assert.equal(L.asked.length, asked, 'a paused goal asks nothing');
  assert.equal((await P.send('/goal resume')).text, 'Going on.'); const run = await L.rests('kill');
  assert.equal(run.state, 'done'); assert.deepEqual([run.rows.length, run.rows[0].state], [1, 'reached']);
}));
