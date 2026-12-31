// Rare moments of helpers, goals, updates, /compact and pages that come and go: the real bridge over a made-up Harness.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { end, rig, say, sleep, until } from './helpers/bridge-rig.mjs';

const limit = { timeout: 30_000 }, HELPER = 'child-1';
const fine = s => { say(s, 'Fine.'); end(s); };
const words = agent => (agent?.replies ?? []).map(r => r.text);
/** A turn of a helper begins; `id`: the person's message that it reads. */
const begins = (s, id) => { s.emit('turn/start'); if (id) s.emit('user/message', { id, content: [] }); s.emit('step/start'); };
const answers = (s, text) => { say(s, text); end(s); };
/** A chat whose reply is over. */
async function restingChat(t, on = {}) {
  const r = rig(t, fine, on);
  assert.equal((await r.send('a', 'Work.')).type, 'done');
  return r;
}
/** A chat whose reply goes on, with a helper beside it. */
async function chatWithHelper(t, on = {}) {
  const r = rig(t, s => s.emit('subagent/catalog', { childId: HELPER, mode: 'continuable', label: 'Reader' }), on), run = r.send('a', 'Work.');
  await until(() => r.session(HELPER).follows.size, 'the helper is followed');
  return Object.assign(r, { run, helper: r.session(HELPER), rows: () => run.frames.filter(f => f.type === 'agent').map(f => f.agent) });
}
const tell = (r, text, helperId = HELPER) => r.bridge.messageHelper({ chatId: 'a', helperId, text });

test('a second message to a helper that still works beside no reply: both answers are heard', limit, async t => {
  let n = 0; const r = await restingChat(t, { 'subagents/prompt': () => ({ messageId: 'm' + ++n }) }), s = r.session(HELPER);
  await tell(r, 'Look at one.'); begins(s, 'm1'); await tell(r, 'And at two.');
  answers(s, 'One.'); assert.ok(s.follows.size, 'the second answer is still to come');
  begins(s, 'm2'); answers(s, 'Two.');
  assert.deepEqual(words(r.bridge.helperState('a', HELPER)), ['One.', 'Two.']); assert.equal(s.follows.size, 0);
});

test('a message to a helper that the Harness takes without giving its number: the answer is heard, what stood there before is not taken for it', limit, async t => {
  const r = await restingChat(t, { 'subagents/prompt': () => ({}) }), s = r.session(HELPER);
  begins(s); answers(s, 'Old.'); await tell(r, 'Look again.'); await sleep(20);
  begins(s, 'm1'); answers(s, 'New.');
  const seen = r.bridge.helperState('a', HELPER); assert.deepEqual([words(seen), seen.status], [['New.'], 'completed']);
});

test('a message to a helper that has finished, while the reply goes on: its row waits again, and the reply waits for it', limit, async t => {
  const r = await chatWithHelper(t); begins(r.helper); answers(r.helper, 'Read.');
  await until(() => r.rows().at(-1).status === 'completed', 'the helper is done');
  await tell(r, 'Read the rest.'); const row = r.rows().at(-1); assert.deepEqual([row.status, row.description], ['queued', 'Waiting for its turn.']);
  fine(r.of('a')); await sleep(1500); assert.equal(r.bridge.isRunning('a'), true, 'the reply waits for the helper');
  begins(r.helper); answers(r.helper, 'All read.'); assert.equal((await r.run).type, 'done'); assert.deepEqual(words(r.rows().at(-1)), ['Read.', 'All read.']);
});

for (const done of [false, true]) test(`new words for a helper that ${done ? 'has finished' : 'works'}: what it did before them counts no more as going round in circles`, limit, async t => {
  const r = await chatWithHelper(t), s = r.helper, stops = () => r.calls.filter(c => c.method === 'subagents/interruptByParent').length; let n = 0;
  const looks = times => { for (let i = 0; i < times; i++) { const callId = 'c' + ++n; s.emit('step/start'); s.emit('tool/call', { callId, name: 'read', arguments: '{"file_path":"a.txt"}' }); s.emit('tool/result', { message: { toolCallId: callId, content: [{ type: 'text', text: 'the same' }] } }); s.emit('step/end'); } };
  begins(s); looks(3); if (done) answers(s, 'Read.');
  await tell(r, 'Look at it once more.'); if (done) begins(s); looks(3); await sleep(50); assert.equal(stops(), 0);
  looks(1); await sleep(50); assert.equal(stops(), 1, 'four times the same without a new word');
});

test('a goal whose model server is away for a moment is still at work: the app brings it back by itself', limit, async t => {
  let goal = null;
  const r = rig(t, null, { 'goals/get': () => goal, 'goals/pause': () => (goal = { ...goal, phase: 'paused' }), 'session/cancel': s => end(s, 'aborted'),
    'goals/create': (s, { objective }) => { goal = { id: 'g', revision: 1, phase: 'active', activation: 'armed', objective, roundsStarted: 1, maxGoalRounds: 256 };
      setTimeout(() => { s.emit('turn/start'); s.emit('step/start'); goal = { ...goal, activation: 'disarmed' }; s.emit('turn/end', { reason: { kind: 'error', error: { code: 'SERVER', message: '503 no server' } } }); }, 20); return goal; } });
  const run = r.send('a', '/goal write the notes'); await until(() => goal?.activation === 'disarmed', 'the server is away'); await sleep(300);
  assert.equal((await r.bridge.goalState('a')).phase, 'active');
  await r.bridge.stop('a'); await run; assert.equal((await r.bridge.goalState('a')).phase, 'paused');
});

test('/goal resume of a goal that has used up its rounds: it gets as many again and goes on', limit, async t => {
  let goal = null;
  const change = more => (goal = { ...goal, ...more, revision: goal.revision + 1 });
  const known = work => (s, request, { ref }) => { if (ref.revision !== goal.revision) throw new Error('the revision is old'); return work(s, request); };
  const round = (s, more) => setTimeout(() => { s.emit('turn/start'); s.emit('step/start'); say(s, 'A part.'); change({ activation: 'disarmed', ...more }); end(s); }, 20);
  const r = rig(t, null, { 'goals/get': () => goal, 'goals/pause': known(() => change({ phase: 'paused' })), 'goals/edit': known((s, request) => change(request)),
    'goals/create': (s, { objective }) => { goal = { id: 'g', revision: 1, phase: 'active', activation: 'armed', objective, roundsStarted: 2, maxGoalRounds: 2 }; round(s); return goal; },
    'goals/resume': known(s => { round(s, { phase: 'complete' }); return change({ phase: 'active', activation: 'armed' }); }) });
  await r.send('a', '/goal write the notes'); assert.equal(goal.phase, 'paused');
  const last = await r.send('a', '/goal resume'); assert.deepEqual([last.type, last.goalPhase, goal.maxGoalRounds], ['done', 'complete', 4]);
});

test('an update while a helper does not stop: every helper is asked, and the update is refused with the reason', limit, async t => {
  let n = 0, tries = 0;
  const r = await restingChat(t, { 'subagents/prompt': () => ({ messageId: 'm' + ++n }),
    'subagents/interruptByParent': async (s, _, { childSessionId: id }) => { await sleep(5); if (id === HELPER && ++tries === 1) throw new Error('it is writing'); end(r.session(id), 'aborted'); } });
  for (const id of [HELPER, 'child-2']) { await tell(r, 'Look.', id); begins(r.session(id), 'm' + n); }
  const refused = await r.bridge.prepareForUpdate().then(() => null, e => e.message); assert.match(refused ?? 'it went on', /^it is writing · /);
  assert.deepEqual(JSON.parse(readFileSync(refused.split(' · ')[1], 'utf8')).receipts.map(x => [x.helperId, x.confirmed]), [[HELPER, false], ['child-2', true]]);
  assert.equal((await r.bridge.resumeAfterUpdate()).resumed, true);
});

for (const [tokens, says] of [[24_576, /^This chat is 75% full, but there is nothing older to summarize/], [3277, /^There is nothing older to summarize yet/]]) {
  test(`/compact with nothing to summarize, ${Math.round(tokens / 327.68)} percent full: the answer says what helps`, limit, async t => {
    const text = { '/strata-context': JSON.stringify({ tokens, window: 32_768 }), '/compact': 'Nothing to compact.' };
    const r = await restingChat(t, { 'commands/execute': (s, _, { line }) => (text[line] ? { result: { kind: 'success', text: text[line] } } : undefined) }), frames = [];
    await r.bridge.compactCommand({ chatId: 'a', onFrame: f => frames.push(f) }); assert.match(frames.find(f => f.type === 'delta').text, says);
  });
}

test('a page that asks for a reply at its very end and leaves before it has it does not use it up: the next page gets it', limit, async t => {
  let free; const asked = new Promise(ok => { free = ok; }), engine = createServer(async (req, res) => { reached = true; await asked; res.end('{}'); }); let reached = false;
  await new Promise(ok => engine.listen(0, '127.0.0.1', ok)); t.after(() => { engine.closeAllConnections(); engine.close(); });
  const r = rig(t, s => answers(s, 'The whole answer.')), requestId = 'r1', left = new AbortController(), first = [], second = [];
  r.list[0].baseUrl = `http://127.0.0.1:${engine.address().port}`;   // the end waits for the engine's own speed
  const run = r.send('a', 'Work.', { requestId }); await until(() => reached, 'the end is put together');
  const page = r.bridge.attach({ chatId: 'a', requestId, onFrame: f => first.push(f), signal: left.signal }); assert.equal(page.live, true);
  left.abort(); free(); await run; await page.ended; assert.deepEqual(first, []);
  assert.ok(r.bridge.attach({ chatId: 'a', requestId, onFrame: f => second.push(f) }), 'it is still there'); assert.match(second.find(f => f.type === 'resync').content, /The whole answer\./);
});
