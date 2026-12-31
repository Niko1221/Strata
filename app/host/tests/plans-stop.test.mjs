// Stop and Remove in the first moment of a goal, before its first round, and when the Harness does not confirm them: what was removed stays removed.
import fs from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';
import assert from 'node:assert/strict';
import { rig, worker, words, until, skip, json, wait } from './helpers/plans-rig.mjs';

test('Stop and Remove in the moment a goal is made or resumed, before its first round: they are quick, and a removed goal does not come back', { skip }, async t => {
  let talk = true, asked = null; const r = await rig(t, () => talk ? 'Hello.' : (asked?.(), null)); await r.say('runTurn', { message: 'hello' }); talk = false;   // the Harness is warm
  for (let i = 0; i < 9; i++) {
    const chatId = 'c' + i, resume = i % 3 === 2, workspacePath = join(r.dir, chatId), how = i % 3 ? 'clear' : 'stop'; fs.mkdirSync(workspacePath);
    const say = line => r.say('goalCommand', { chatId, workspacePath, line });
    if (resume) { const seen = new Promise(ok => { asked = ok; }), run = say('write the notes ' + i); await seen; await r.bridge.stop(chatId); await run; asked = null; }
    let over = false; const run = say(resume ? 'resume' : 'write the notes ' + i).finally(() => { over = true; });
    while (!over && r.bridge.turnOf(chatId)?.state !== 'running') await new Promise(ok => setImmediate(ok));
    const from = Date.now(), said = how === 'stop' ? await r.bridge.stop(chatId) : await r.bridge.goalControl({ chatId, action: 'clear' }), ms = Date.now() - from, f = await run;
    assert.ok(ms < 10_000, `${how} ${i}: ${ms} ms`); assert.ok(!f.some(x => x.type === 'error'), JSON.stringify(f.at(-1)));
    if (how === 'stop') assert.equal(said.stopped, true); else assert.equal(said.goal, null);
    await wait(200); assert.equal((await r.bridge.goalState(chatId))?.phase, how === 'stop' ? 'paused' : undefined, `${how} ${i}`);
    assert.equal(json(r.goals).filter(g => g.chatId === chatId).length, how === 'stop' ? 1 : 0);
  }
});

test('a goal that is paused before the first round after Resume: Stop and Remove do not wait for an end that never comes', { skip }, async t => {
  let asked = false; const r = await rig(t, () => (asked = true, null)), run = r.say('goalCommand', { line: 'write the notes' }); await until(() => asked); await r.bridge.stop('a'); await run;
  const { fetch } = globalThis; t.after(() => { globalThis.fetch = fetch; });
  for (const [how, press, phase] of [['stop', () => r.bridge.stop('a'), 'paused'], ['clear', () => r.bridge.goalControl({ chatId: 'a', action: 'clear' }), undefined]]) {
    let pressed = null; const from = Date.now();
    // The Harness says yes, but the goal is at rest: as when the pause overtakes the round. In real life that is a matter of milliseconds.
    globalThis.fetch = async (url, options) => { if (!String(url).includes('/api/goals/resume')) return fetch(url, options); setTimeout(() => { pressed = press(); }, 50); return Response.json({ result: { ok: true, value: {} } }); };
    const f = await r.say('goalCommand', { line: 'resume' }); await pressed; globalThis.fetch = fetch;
    assert.ok(Date.now() - from < 10_000, `${how}: ${Date.now() - from} ms`); assert.ok(!f.some(x => x.type === 'error'), JSON.stringify(f.at(-1)));
    await wait(300); assert.equal((await r.bridge.goalState('a'))?.phase, phase, how);
  }
  assert.deepEqual(json(r.goals), []);
});

test('Stop while the Harness still makes the goal: the goal is paused, and nothing of it runs later', { skip }, async t => {
  let asked = 0, stopped = null, made = 0; const r = await rig(t, () => (asked++, 'Not yet.'));
  const { fetch } = globalThis; t.after(() => { globalThis.fetch = fetch; });
  globalThis.fetch = async (url, options) => {
    if (!String(url).includes('/api/goals/create')) return fetch(url, options);
    stopped = r.bridge.stop('a').then(said => ({ ...said, asked })); await wait(2500); made++; return fetch(url, options);
  };
  let end = null; await r.say('goalCommand', { line: 'write the notes', onFrame: x => { if (x.type === 'done') end = made; } }); const said = await stopped;
  assert.equal(said.stopped, true); assert.equal(end, 1, 'the chat does not say "stopped" while the goal can still begin');
  await wait(1500); assert.equal((await r.bridge.goalState('a')).phase, 'paused'); assert.equal(asked, said.asked); assert.ok(asked <= 1, `${asked} rounds`);
});

test('Remove when the Harness does not confirm the stop and then answers no more: the goal is gone and is not written back', { skip }, async t => {
  let asked = false; const r = await rig(t, () => (asked = true, null)), run = r.say('goalCommand', { line: 'write the notes' }); await until(() => asked);
  const { fetch } = globalThis; let reads = 0, given = false; t.after(() => { globalThis.fetch = fetch; });
  globalThis.fetch = async (url, options) => {
    const what = /\/api\/(\w+\/\w+)/.exec(String(url))?.[1];
    if (what === 'goals/pause' || what === 'session/cancel') { given ||= what === 'session/cancel'; throw new TypeError('fetch failed'); }
    if (what === 'goals/get' && given && reads++) throw new TypeError('fetch failed');   // only the read at the end of the given-up turn is answered, and late
    const answer = await fetch(url, options); if (what === 'goals/get' && given) await wait(500); return answer;
  };
  const said = await r.bridge.goalControl({ chatId: 'a', action: 'clear' }), f = await run; globalThis.fetch = fetch;
  assert.equal(said.goal, null); assert.match(f.at(-1).message, /did not confirm that it stopped/);
  await wait(1000); assert.deepEqual(json(r.goals), []); assert.equal(await r.bridge.goalState('a'), null);
});

test('new words for a goal at work do not stop it', { skip }, async t => {
  let did = null; const r = await rig(t, async a => { await (did ??= r.bridge.goalControl({ chatId: 'a', action: 'edit', text: 'write the long notes' })); return /^Error: /.test(a.results.at(-1)) ? 'I go on.' : worker(a); });   // the next round may end the goal with its new words
  const f = await r.say('goalCommand', { line: 'write the notes' }); assert.equal((await did).goal.objective, 'write the long notes');
  assert.equal(f.at(-1).goalPhase, 'complete', words(f)); assert.match(words(f), /says the goal is done/);
});
