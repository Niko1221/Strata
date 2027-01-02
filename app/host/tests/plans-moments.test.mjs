// Stop, Pause and Remove in one exact moment of a goal or a list, over a made-up Harness: what is said to be stopped is stopped, and what is gone stays gone.
import fs from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import assert from 'node:assert/strict';
import { end, gate, goals, say, sleep, until } from './helpers/bridge-rig.mjs';

const LIST = '/goal Night work: 1. write one\n2. write two';
/** One round of the goal: it is called complete, or its last call failed first. */
const round = (s, g, bad = false) => setTimeout(() => {
  if (g.goal?.phase !== 'active') return;
  s.emit('turn/start'); s.emit('user/message', { source: { kind: 'goal', round: 1 }, content: [] }); s.emit('step/start'); s.emit('tool/call', { callId: 'c', name: 'read', arguments: '{}' });
  s.emit('tool/result', { message: { toolCallId: 'c', isError: bad, content: [{ type: 'text', text: 'x' }] } }); say(s, 'Written.'); g.goal = { ...g.goal, phase: 'complete', activation: 'disarmed' }; end(s);
}, 20);
const press = (r, how) => (how === 'stop' ? r.bridge.stop('a', { waitMs: 5000 }) : r.bridge.goalControl({ chatId: 'a', action: how }));

for (const how of ['stop', 'clear']) for (const [what, line, nth, bad] of [['the first goal', '/goal write the notes', 1], ['the goal of the next step', LIST, 2], ['the goal of a second try', LIST, 2, true]]) test(`${how} while ${what} is made: the answer comes when nothing of it can run any more`, { timeout: 30_000 }, async t => {
  const making = gate(), r = goals(t, (s, n, g) => { if (n === nth) return making.wait(); setTimeout(() => round(s, g, bad), 0); });
  const run = r.send('a', line); await until(() => making.held, 'the goal is being made'); const session = r.bridge.sessionOf('a');
  let said = null; const did = press(r, how).then(x => { said = x; }); await sleep(1600); assert.equal(said, null, 'the goal can still begin'); making.free(); await did;
  const last = await run; assert.equal(last.type, 'done', JSON.stringify(last)); assert.equal(r.bridge.sessionOf('a'), session, 'the chat keeps its session');
  assert.equal(r.calls.filter(c => c.method === 'goals/create').length, nth);
  if (how === 'clear') { assert.equal(said.goal, null); assert.equal(r.g.goal, null, 'the Harness has it no more'); assert.deepEqual(r.saved(), []); assert.equal(await r.bridge.goalState('a'), null); }
  else { assert.equal(said.stopped, true); assert.equal(r.g.goal.phase, 'paused'); assert.deepEqual(r.saved().map(g => g.phase), ['paused']); }
  assert.equal(run.frames.filter(f => f.type === 'goal').at(-1).goal.phase, 'paused', 'the last frame about the goal');
  if (nth === 2) assert.equal(r.bridge.planState('a').state, how === 'clear' ? 'stopped' : 'paused');
});

for (const lost of [false, true]) test(`the goal of the next step is made only after Stop gave up${lost ? ', and the answer to that is lost' : ''}, and the person has removed it: it is paused there and does not come back`, { timeout: 30_000 }, async t => {
  const making = gate(), r = goals(t, async (s, n, g) => {
    if (n === 1) return void setTimeout(() => round(s, g), 0);
    await making.wait(); if (lost) { g.goal = { ...g.goal, id: 'goal-2', phase: 'active', activation: 'armed' }; throw new TypeError('fetch failed'); }
  }), run = r.send('a', LIST); await until(() => making.held, 'the goal is being made');
  assert.equal((await r.bridge.stop('a', { waitMs: 500 })).stopped, false); await run; assert.equal((await r.bridge.goalControl({ chatId: 'a', action: 'clear' })).goal, null);
  making.free(); await until(() => r.g.goal?.phase === 'paused', 'nothing of it runs'); await sleep(200); assert.deepEqual(r.saved(), []); assert.equal(await r.bridge.goalState('a'), null); assert.notEqual(run.frames.at(-1).type, 'delta', 'nothing is said after the end');
});

test('Pause before the first round, and Stop while the goal is looked at: it is stopped, and the chat keeps its session', { timeout: 30_000 }, async t => {
  const look = gate(), cancel = gate(); let made = false, reads = 0;
  const r = goals(t, () => {}, { 'goals/get': async () => { const now = r.g.goal; if (made && ++reads === 1) await look.wait(); return now; }, 'session/cancel': () => cancel.wait() });
  const run = r.send('a', '/goal write the notes'); await until(() => r.g.goal && r.bridge.turnOf('a')?.state === 'running', 'the goal'); await sleep(200);
  await r.bridge.goalControl({ chatId: 'a', action: 'pause' }); const session = r.bridge.sessionOf('a'); made = true;   // the pause has just asked for a look
  await until(() => look.held, 'the look'); const stop = press(r, 'stop'); await until(() => cancel.held, 'the cancel'); look.free(); await sleep(300); cancel.free();
  assert.equal((await stop).stopped, true); assert.equal((await run).type, 'done'); assert.equal(r.bridge.sessionOf('a'), session); assert.equal((await r.bridge.goalState('a')).phase, 'paused');
});

test('Stop before the first round, and the Harness does not take the cancel: it is not said to be stopped', { timeout: 30_000 }, async t => {
  const r = goals(t, () => {}, { 'session/cancel': () => { throw new TypeError('fetch failed'); } }), run = r.send('a', '/goal write the notes'); await until(() => r.saved().length, 'the goal'); await sleep(100);
  assert.equal((await r.bridge.stop('a', { waitMs: 2500 })).stopped, false); assert.match((await run).message, /did not confirm that it stopped/);
});

test('Stop of an ordinary message whose turn has just begun waits for the end of that turn', { timeout: 30_000 }, async t => {
  const r = goals(t, () => {}, { 'session/prompt': (s, { requestId, content }) => { s.emit('user/message', { source: { kind: 'user', rpcId: requestId }, content }); return {}; }, 'session/cancel': s => { setTimeout(() => end(s, 'aborted'), 900); } });
  const run = r.send('a', 'hello'); await until(() => r.of('a').events.length, 'the message'); await sleep(50); const said = await press(r, 'stop');
  assert.equal(said.stopped, true); assert.equal(r.of('a').events.at(-1).type, 'turn/end'); await run;
});

for (const [name, act, want] of [['Remove', { action: 'clear' }, []], ['new words', { action: 'edit', text: 'write less' }, [['write less', 'paused']]], ['nothing', null, [['write the notes', 'paused']]]]) test(`a Stop that was not confirmed, then ${name}: the late look at the goal changes nothing that the person did`, { timeout: 30_000 }, async t => {
  const look = gate(); let given = false; const lost = () => { throw new TypeError('fetch failed'); };
  const r = goals(t, (s, n, g) => { setTimeout(() => { s.emit('turn/start'); s.emit('step/start'); }, 20); }, { 'session/cancel': () => { given = true; lost(); }, 'goals/pause': () => { r.g.goal = { ...r.g.goal, phase: 'paused', activation: 'disarmed' }; lost(); }, 'goals/get': async () => { const now = r.g.goal; if (given && !look.held) await look.wait(); return now; } });
  const run = r.send('a', '/goal write the notes'); await until(() => r.saved().length && r.of('a').events.length, 'the round'); await sleep(100);
  const stop = r.bridge.stop('a', { waitMs: 1000 }); assert.match((await run).message, /did not confirm that it stopped/); assert.ok(look.held);   // from now on the person sees that assert.equal(r.saved()[0].phase, 'active');
  if (act) await r.bridge.goalControl({ chatId: 'a', ...act });
  look.free(); assert.equal((await stop).stopped, false); await sleep(300); assert.deepEqual(r.saved().map(g => [g.objective, g.phase]), want);
});

for (const [name, act] of [['a first goal that was never saved, a Stop that is not confirmed, then Remove', null], ['the goal of step 2 is refused after Stop gave up and the person removed the list', LIST]]) test(`${name}: nothing comes back`, { timeout: 30_000 }, async t => {
  const look = gate(), making = gate(); let slow = false, reads = 0;
  const r = act ? goals(t, async (s, n, g) => { if (n === 1) return void setTimeout(() => round(s, g), 0); await making.wait(); throw Object.assign(new Error('the goal was refused'), { code: 'goal/invalid' }); })
    : goals(t, () => { slow = true; }, { 'goals/get': async () => { const now = r.g.goal; if (slow) { if (++reads === 2) { await sleep(700); throw new TypeError('aborted'); } await look.wait(); } return now; } });
  const run = r.send('a', act ?? '/goal write the notes'); await until(() => act ? making.held : slow && r.g.goal, 'the moment'); await sleep(200);
  assert.equal((await r.bridge.stop('a', { waitMs: 800 })).stopped, false); await run; assert.equal(r.saved().length, act ? 1 : 0);
  const gone = r.bridge.goalControl({ chatId: 'a', action: 'clear' }); if (act) assert.equal((await gone).goal, null); else await assert.rejects(gone, /There is no goal in this chat yet/);
  slow = false; look.free(); making.free(); await sleep(500); assert.deepEqual(r.saved(), []); assert.equal(await r.bridge.goalState('a'), null); if (act) assert.equal(r.bridge.planState('a').state, 'stopped');
});

for (const when of ['a round begins', 'Stop reads the goal for the last time']) test(`new words typed while ${when}: they are not overwritten by the old ones`, { timeout: 30_000 }, async t => {
  const look = gate(), stops = when !== 'a round begins'; let armed = false;
  const r = goals(t, (s, n, g) => { setTimeout(() => { s.emit('turn/start'); s.emit('step/start'); }, 20); }, { 'goals/get': async () => { const now = r.g.goal; if (armed && !look.held) await look.wait(); return now; },
    'goals/edit': (s, { objective }) => (r.g.goal = { ...r.g.goal, revision: 9, objective }), 'session/cancel': s => { armed = true; r.g.goal = { ...r.g.goal, activation: 'disarmed' }; end(s, 'aborted'); } });
  const run = r.send('a', '/goal write the notes'); await until(() => r.saved().length && r.of('a').events.length, 'the round'); await sleep(100);
  let stop = null; if (stops) stop = r.bridge.stop('a'); else { armed = true; r.of('a').emit('user/message', { source: { kind: 'goal', round: 1 }, content: [] }); }
  await until(() => look.held, 'the look'); await r.bridge.goalControl({ chatId: 'a', action: 'edit', text: 'write less' }); look.free(); await stop; await sleep(200);
  assert.deepEqual(r.saved().map(g => [g.objective, g.phase]), [['write less', stops ? 'paused' : 'active']]); if (!stops) { assert.equal(run.frames.filter(f => f.type === 'goal').at(-1).goal.objective, 'write less'); await r.bridge.stop('a'); } await run;
});

// A last step that is called complete behind a failed call, while its helper still works: nobody looks at the step until the helper ends, and the app may end first.
for (const [how, order, want, brief] of [['the call failed before the claim', ['bad', 'claim'], true], ['the call failed beside the claim', ['claim', 'bad'], true], ['goals.json was held until then', ['bad', 'claim'], true], ['the call was made again and went well', ['bad', 'claim', 'good'], false], ['the check that the person asked for was not made', ['good', 'claim'], true, true], ['that check was made', ['proof', 'bad', 'claim'], false, true]]) test(`the last step is called complete while its helper works, the app dies and the list is lost; ${how}: ${want ? 'the goal stays paused' : 'nothing is held against it'}`, { timeout: 40_000 }, async t => {
  const held = how.startsWith('goals.json'), before = held ? { dir: fs.mkdtempSync(join(tmpdir(), 'held-')) } : null; if (held) { before.ws = join(before.dir, 'ws'); fs.mkdirSync(before.ws); fs.mkdirSync(join(before.dir, 'agent', 'goals.json'), { recursive: true }); t.after(() => fs.rmSync(before.dir, { recursive: true, force: true })); }
  const make = { bad: s => { s.emit('tool/call', { callId: 'c', name: 'read', arguments: '{}' }); s.emit('tool/result', { message: { toolCallId: 'c', isError: true, content: [{ type: 'text', text: 'x' }] } }); }, good: s => { s.emit('tool/call', { callId: 'd', name: 'read', arguments: '{}' }); s.emit('tool/result', { message: { toolCallId: 'd', content: [{ type: 'text', text: 'x' }] } }); },
    proof: s => { s.emit('tool/call', { callId: 'p', name: 'read', arguments: '{"file_path":"a.txt"}' }); s.emit('tool/result', { message: { toolCallId: 'p', isError: false, content: [{ type: 'text', text: 'READY' }] }, meta: { path: 'a.txt', lines: [{ number: 1, text: 'READY' }] } }); },
    claim: s => { s.emit('tool/call', { callId: 'u', name: 'update_goal', arguments: '{"action":"complete"}' }); s.emit('tool/result', { message: { toolCallId: 'u', content: [{ type: 'text', text: 'ok' }] } }); } };
  const r = goals(t, (s, n, g) => { setTimeout(() => {
    if (n === 1) return void round(s, g);
    s.emit('turn/start'); s.emit('user/message', { source: { kind: 'goal', round: 1 }, content: [] }); s.emit('step/start');
    setTimeout(() => { const child = r.session('child-1'); child.emit('turn/start'); child.emit('step/start'); s.emit('subagent/catalog', { childId: 'child-1', label: 'Write two', mode: 'continuable' }); for (const x of order) make[x](s); say(s, 'Written.'); g.goal = { ...g.goal, phase: 'complete', activation: 'disarmed' }; end(s); }, 300);
  }, 0); }, brief ? { opts: { env: { ...process.env, STRATA_AGENT_PLAN_BRIEF: '1' } } } : {}, before);
  void r.send('a', brief ? LIST + ' [verify-read a.txt | READY]' : LIST); await until(() => r.g.n === 2 && r.g.goal.phase === 'complete', 'the last step'); await sleep(300);
  if (held) { fs.rmdirSync(join(r.dir, 'agent', 'goals.json')); await until(() => r.saved().length, 'goals.json is there again'); }
  const [now] = r.saved(); assert.deepEqual([now.phase, now.step.index, now.refused], ['active', 2, want || undefined]); assert.equal(r.bridge.turnOf('a').state, 'running');
  const dead = fs.mkdtempSync(join(tmpdir(), 'dead-')); t.after(() => fs.rmSync(dead, { recursive: true, force: true })); fs.cpSync(r.dir, dead, { recursive: true }); fs.writeFileSync(join(dead, 'agent', 'plans.json'), '[{"chatId":');
  const next = goals(t, () => {}, {}, { dir: dead, ws: r.ws }); next.g.goal = { ...r.g.goal }; const talk = next.send('a', 'hello'); await until(() => next.of('a').events.length, 'the message'); say(next.of('a'), 'Hello.'); end(next.of('a')); await talk;
  assert.deepEqual(next.saved().map(g => g.phase), want ? ['paused'] : []); assert.equal(talk.frames.filter(f => f.type === 'goal').at(-1).goal.phase, want ? 'paused' : 'complete');
});

test('Stop while a Pause still looks at the goal that was just made: it does not wait for that look', { timeout: 30_000 }, async t => {
  const making = gate(), look = gate(); let armed = false;
  const r = goals(t, (s, n, g) => { if (n === 1) return void setTimeout(() => round(s, g), 0); return making.wait(); }, { 'goals/get': async () => { const now = r.g.goal; if (armed && r.g.n === 2 && now?.id === 'goal-2' && !look.held) await look.wait(); return now; } });
  const run = r.send('a', LIST); await until(() => making.held, 'the second goal'); await r.bridge.goalControl({ chatId: 'a', action: 'pause' }); armed = true; making.free(); await until(() => look.held, 'the look of the pause');
  const said = await Promise.race([press(r, 'stop'), sleep(4000)]); look.free(); assert.equal(said?.stopped, true); await run; assert.equal(r.g.goal.phase, 'paused');
});

test('a helper that shows up in the moment after Stop ends first, a round too', { timeout: 30_000 }, async t => {
  for (const what of ['helper', 'round']) {
    let cancels = 0, over = false; const chatId = 'c-' + what;
    const r = goals(t, () => {}, { 'session/cancel': s => { r.g.goal = { ...r.g.goal, activation: 'disarmed' }; if (cancels++) return; const x = what === 'helper' ? r.session('child-9') : s;
      setTimeout(() => { if (what === 'helper') { s.emit('subagent/catalog', { childId: 'child-9', label: 'Late', mode: 'continuable' }); } x.emit('turn/start'); x.emit('step/start'); }, 100); setTimeout(() => { over = true; end(x, 'aborted'); }, 1000); } });
    const run = r.send(chatId, '/goal write the notes'); await until(() => r.saved().length, 'the goal'); await sleep(100);
    const said = await r.bridge.stop(chatId, { waitMs: 8000 }); assert.deepEqual([said.stopped, over], [true, true], what); await run;
  }
});

test('Stop of an ordinary message whose round nobody saw begin or end is not said to be stopped, also when a helper has ended', { timeout: 30_000 }, async t => {
  const r = goals(t, () => {}, { 'session/prompt': (s, { requestId, content }) => { s.emit('user/message', { source: { kind: 'user', rpcId: requestId }, content }); const h = r.session('child-1'); h.emit('turn/start'); h.emit('step/start'); s.emit('subagent/catalog', { childId: 'child-1', label: 'Help', mode: 'continuable' }); return {}; }, 'session/cancel': () => { setTimeout(() => end(r.session('child-1'), 'aborted'), 100); return {}; } });
  const run = r.send('a', 'hello'); await until(() => r.of('a').events.length > 1, 'the message'); await sleep(200);
  assert.equal((await r.bridge.stop('a', { waitMs: 5000 })).stopped, false); assert.match((await run).message, /or a helper did not confirm that it stopped/);
});
