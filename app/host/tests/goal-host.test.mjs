// The goal engine and the things around it in the host: deleting a chat, clearing, goals of the old kind, damaged rows, switching the engine off again.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { CHECK, HANG, READ, finish, lab, skip, sleep, until, write } from './helpers/goal-rig.mjs';
const opt = { skip, timeout: 600_000 }, files = { 'a.txt': '0', 't.mjs': CHECK }, line = id => `/goal ${id}: a.txt holds 1\ncheck: node t.mjs 1`, words = x => x.end?.message ?? x.text;
const plays = (L, held) => L.play(/./, k => [READ, held() ? HANG : write('a.txt', 1), write('a.txt', 1), finish()][Math.min(k, 3)]);

test('delete and clear: a chat with a working goal is not deleted, a paused one goes with its goal; a cleared goal frees the folder', opt, async () => {
  const L = await lab(); let hold = true; plays(L, () => hold);
  try {
    await L.start(); const P = await L.open('gone', { files }), H = { 'x-strata-library': '2', 'x-strata-client': 'rig', 'content-type': 'application/json' };
    const { rev } = await (await fetch(L.base + '/api/chats/gone', { method: 'PUT', headers: H, body: JSON.stringify({ id: 'gone', title: 'T', createdAt: 1, updatedAt: 1, messages: [] }) })).json();
    const del = async () => (await fetch(L.base + '/api/chats/gone', { method: 'DELETE', headers: { ...H, 'x-strata-base-rev': String(rev) } })).status;
    await P.send(line('gone')); await until(() => L.hung === 1, 'the goal runs'); assert.equal(await del(), 409);
    await L.post('/api/goal/pause', { chatId: 'gone' }); await L.rests('gone'); await until(async () => (await del()) === 200, 'a paused goal lets the chat go'); await until(async () => !(await L.goal('gone')), 'nothing of the goal is left');
    const Q = await L.open('clear', { files }); await Q.send(line('clear')); await until(() => L.hung === 2, 'the second goal runs');
    assert.match(words(await Q.send('/goal clear')), /Cleared/); await until(async () => !(await L.goal('clear')) && !(await L.get('/api/chat/active')).turns.length, 'cleared'); hold = false; const n = L.asked.length;
    const R = await L.open('after', { folder: Q.folder }); await R.send(line('after')); assert.equal((await L.rests('after', 60_000)).rows[0].state, 'reached');
    assert.ok(L.asked.slice(n).every(x => /^after:/.test(x.goal)), 'the cleared goal asks nothing more');
  } finally { await L.close(); }
});

test('two engines never work in one folder: an open goal of the old kind has to go first, also when it is the goal of another chat; switched off again, the app talks and runs no goal', opt, async () => {
  const L = await lab({ env: { STRATA_GOAL_ENGINE: '0' } }); let hold = false; plays(L, () => hold);
  try {
    await L.start(); let P = await L.open('old', { files }); void P.send('/goal an old one'); await until(async () => (await L.goal('old'))?.phase, 'the old goal');
    assert.ok(!(await L.goal('old')).run); await L.post('/api/goal/pause', { chatId: 'old' }); await until(async () => (await L.goal('old'))?.phase === 'paused', 'paused'); await sleep(500);
    await L.stop(); L.env.STRATA_GOAL_ENGINE = '1'; await L.start(); P = await L.open('old'); const Q = await L.open('beside', { folder: P.folder });
    assert.match(words(await P.send(line('old'))), /goal of the old kind is still open/); assert.match(words(await Q.send(line('beside'))), /goal of the old kind is still open/);
    await P.send('/goal clear'); hold = true; await P.send(line('old')); await until(() => L.hung, 'the new goal runs');
    await L.killHost(); await L.stop(); L.env.STRATA_GOAL_ENGINE = '0'; const n = L.asked.length; await L.start(); P = await L.open('old');
    assert.match((await P.send('SAY:hi')).text, /TALK ok/); assert.ok(!(await L.goal('old'))?.run); assert.equal(L.asked.length, n, 'no request of the goal');
  } finally { await L.close(); }
});

test('damaged rows are set aside and said, and a folder that cannot be made does not stop the host', opt, async () => {
  const L = await lab(), dir = join(L.root, 'data/continuous-goals'); plays(L, () => false);
  try {
    mkdirSync(dir, { recursive: true }); writeFileSync(join(dir, 'runs.sqlite'), 'no database at all. '.repeat(500));
    await L.start(); const P = await L.open('dam', { files }); await P.send(line('dam')); assert.equal((await L.rests('dam', 60_000)).rows[0].state, 'reached');
    assert.ok(readdirSync(dir).some(f => /damaged/.test(f)), readdirSync(dir).join()); assert.match(L.logs.join(''), /damaged/);
  } finally { await L.close(); }
  const M = await lab(); mkdirSync(join(M.root, 'data'), { recursive: true }); writeFileSync(join(M.root, 'data/continuous-goals'), 'a file, no folder');
  try { await M.start(); const P = await M.open('nof', { files }); assert.match((await P.send('SAY:hi')).text, /TALK ok/); const r = await P.send(line('nof')); assert.ok(r.end?.type === 'error', words(r)); assert.ok(words(r).length > 10); } finally { await M.close(); }
});
