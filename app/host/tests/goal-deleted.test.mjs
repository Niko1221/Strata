// A deleted chat leaves nothing of its goals behind: no run, no session, no word on the disk, no folder that nobody can free. A delete that fails changes nothing.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { CHECK, HANG, READ, finish, lab, skip, sleep, until, write } from './helpers/goal-rig.mjs';
const opt = { skip, timeout: 600_000 }, files = { 'a.txt': '0', 't.mjs': CHECK }, words = x => x.end?.message ?? x.text, goal = (id, more = '') => `/goal ${id}: a.txt holds 1${more}\ncheck: node t.mjs 1`;
const H = { 'x-strata-library': '2', 'x-strata-client': 'rig', 'content-type': 'application/json' };
const saved = async (L, id) => (await (await fetch(L.base + '/api/chats/' + id, { method: 'PUT', headers: H, body: JSON.stringify({ id, title: 'T', createdAt: 1, updatedAt: 1, messages: [] }) })).json()).rev;
const del = async (L, id, rev) => (await fetch(L.base + '/api/chats/' + id, { method: 'DELETE', headers: { ...H, 'x-strata-base-rev': String(rev) } })).status;
/** All names below a folder. A session that the app takes away in the middle ends the listing of Node: then it is asked again. */
const below = (at, again = 20) => { try { return readdirSync(at, { recursive: true }).map(String); } catch (e) { if (e.code !== 'ENOENT' || !again) throw e; return below(at, again - 1); } };
/** Files of the app that hold these words. The log of the Harness is no session. */
const holds = (L, word) => { const at = join(L.root, 'data'); return below(at).filter(f => { try { return statSync(join(at, f)).isFile() && readFileSync(join(at, f)).includes(word); } catch { return false; } }); };
const empty = (L, word) => until(() => !holds(L, word).length, () => 'gone from the disk: ' + holds(L, word), 90_000);

test('asked: deleted while the app asks its small question to a model that is away', opt, async () => {
  const L = await lab();
  try {
    await L.start(); const P = await L.open('asked', { files }), rev = await saved(L, 'asked'); await P.send('SAY:hello'); let n = 0; L.play(/^asked:/, k => { if (k < 1) return READ; n++; L.down = 400; return HANG; });
    await P.send(goal('asked', ' PRIVATE-WORDS')); await until(() => n, 'the model goes away'); L.model.hangUp(); await until(async () => (await L.goal('asked')).run.state === 'waiting', async () => JSON.stringify(await L.goal('asked')), 60_000);
    L.down = HANG; const small = L.model.requests.length; await until(() => L.model.requests.length > small, 'the small question', 60_000); assert.ok(holds(L, 'PRIVATE-WORDS').length, 'the words are there');
    assert.equal(await del(L, 'asked', rev), 200); assert.ok(!(await L.goal('asked'))); L.down = 0; L.model.hangUp(); await empty(L, 'PRIVATE-WORDS');
    const Q = await L.open('asked-next', { folder: P.folder }); L.play(/^next:/, [READ, write('a.txt', 1), finish()]); assert.match(words(await Q.send(goal('next'))), /is set/); assert.equal((await L.rests('asked-next')).rows[0].state, 'reached', 'the folder is free');
  } finally { await L.close(); }
});

test('refused: a delete that fails, because the chat changed in another window, leaves the goal its session', opt, async () => {
  const L = await lab(), left = [READ, write('b.txt', 'half'), HANG, write('a.txt', 1), finish()]; L.play(/^refused:/, () => left.shift());
  try {
    await L.start(); const P = await L.open('refused', { files }), rev = await saved(L, 'refused'); await P.send(goal('refused')); await until(() => L.hung, 'it works'); await L.post('/api/goal/pause', { chatId: 'refused' }); await L.rests('refused'); await until(async () => !(await L.get('/api/chat/active')).turns.length, 'ended');
    assert.equal(await del(L, 'refused', rev + 7), 409); const n = L.asked.length; await P.send('/goal resume'); assert.equal((await L.rests('refused')).rows[0].state, 'reached');
    const first = L.asked[n].rec.raw; assert.match(first, /This goal was interrupted/); assert.match(first, /b\.txt/, 'what it did before stands in its session'); assert.equal(L.asked.length - n, 2, 'no step is done twice');
  } finally { await L.close(); }
});

test('elsewhere: a chat deleted while the engine is off; the next start with it cleans up and the folder is free', opt, async () => {
  const L = await lab(); L.play(/^elsewhere:/, [READ, HANG]); L.play(/^other:/, [READ, write('a.txt', 1), finish()]);
  try {
    await L.start(); const P = await L.open('elsewhere', { files }), rev = await saved(L, 'elsewhere'); await P.send(goal('elsewhere', ' PRIVATE-WORDS')); await until(() => L.hung, 'it works'); await L.killHost(); await L.stop();
    L.env.STRATA_GOAL_ENGINE = '0'; await L.start(); assert.equal(await del(L, 'elsewhere', rev), 200); await L.stop(); assert.ok(holds(L, 'PRIVATE-WORDS').length, 'nobody could clean it yet');
    L.env.STRATA_GOAL_ENGINE = '1'; const n = L.asked.length; await L.start(); assert.equal(await L.goal('elsewhere'), null); await empty(L, 'PRIVATE-WORDS'); const Q = await L.open('other', { folder: P.folder }); assert.match(words(await Q.send(goal('other'))), /is set/); assert.equal((await L.rests('other')).rows[0].state, 'reached');
    assert.ok(L.asked.slice(n).every(x => /^other:/.test(x.goal)));
  } finally { await L.close(); }
});

test('open: at a start of the app the session of an open goal stays, whatever is cleaned up beside it', opt, async () => {
  const L = await lab(), left = [READ, write('b.txt', 'half'), HANG, READ, write('a.txt', 1), finish()]; L.play(/^open:/, () => left.shift());
  try {
    await L.start(); const P = await L.open('open', { files }), Q = await L.open('gone', { files }), rev = await saved(L, 'gone'); await P.send(goal('open')); await until(() => L.hung, 'it works'); await L.post('/api/goal/pause', { chatId: 'open' }); await L.rests('open'); await Q.send('SAY:hello');
    await until(async () => (await del(L, 'gone', rev)) === 200, 'another chat is deleted'); await sleep(3000); await L.stop(); await L.start(); await sleep(3000); const n = L.asked.length, R = await L.open('open', { again: true }); await R.send('/goal resume'); assert.equal((await L.rests('open')).rows[0].state, 'reached'); assert.equal(L.asked.length - n, 3, 'nothing is done twice'); assert.match(L.asked[n].rec.raw, /b\.txt/);
  } finally { await L.close(); }
});

test('looked: a chat deleted while a second look is open, right after a start of the app: what the look tried goes back before the versions go', opt, async () => {
  const L = await lab({ env: { STRATA_GOAL_WITHOUT: '' } }); let hung = false; L.play(/^looked:/, [READ, write('a.txt', 1), finish()]); L.play(/\(no card\)/, k => [READ, write('a.txt', 'tried out'), write('junk.txt', 'j')][k] ?? (hung = true, HANG));
  try {
    await L.start(); const P = await L.open('looked', { files }), rev = await saved(L, 'looked'); await P.send(goal('looked')); await until(() => hung, 'the look has tried something'); assert.equal(P.file('junk.txt'), 'j'); await L.killHost(); L.env.STRATA_GOALS_START_MS = '60000'; L.model.hangUp(); await L.start(); assert.equal((await L.goal('looked')).word, 'waits');
    assert.equal(await del(L, 'looked', rev), 200); assert.deepEqual([P.file('a.txt'), P.file('junk.txt')], ['1', null]); assert.ok(!(await L.goal('looked')));
  } finally { await L.close(); }
});
