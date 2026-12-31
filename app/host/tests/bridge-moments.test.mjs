// Small promises of agent-bridge.mjs that no other test sees break, each in its exact moment over a made-up Harness.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { build, end, gate, goals, instance, jobEnds, rig, say, sleep, until } from './helpers/bridge-rig.mjs';

const O = { timeout: 30_000 };
const fine = s => { say(s, 'Fine.'); end(s); };
const tool = (s, callId, name, args, text, isError = false) => { s.emit('tool/call', { callId, name, arguments: JSON.stringify(args) }); s.emit('tool/result', { message: { toolCallId: callId, isError, content: [{ type: 'text', text }] } }); };
/** A round of a goal begins, as the Harness begins it. */
const roundOf = (s, text = 'Go on with the notes.') => { s.emit('turn/start'); s.emit('user/message', { source: { kind: 'goal', round: 1 }, content: [{ type: 'text', text }] }); s.emit('step/start'); };
/** A reply that the length limit cuts in the middle of a call. */
const cutWrite = s => { for (const f of s.follows) f.onItem({ type: 'assistant-stream', frame: { type: 'chunk', attemptId: 'x', chunk: { type: 'tool-call-delta', id: 'w1', name: 'write', argumentsDelta: '{"file_path":"long.txt","content":"one two three' } } }); end(s, 'max-tokens'); };
/** What the forwarder notes of a reply whose call names no tool, for the request with this text. */
const badCall = (r, text) => r.bridge.noteToolMarker({ users: [text], rejected: [{ name: 'make_it' }], declared: ['read', 'write'], at: Date.now() + 100 });
const fixes = r => r.calls.filter(c => c.method === 'session/prompt' && c.requestId.startsWith('toolfix-'));

test('the thinking level of each family: its own when none was picked, by its name or its architecture, and Hy4 has nothing between Off and High', O, async t => {
  const rows = [['hy4-flash-q4', null, { none: 'high', Low: 'high', Medium: 'high', Minimal: 'high', Off: 'off', Max: 'max' }], ['my-own-name', 'hy4flash', { none: 'high', Low: 'high' }],
    ['NemoChonk-nano', null, { none: 'high', Low: 'low' }], ['n2', 'nemochonk', { none: 'high' }], ['qwen4-35b-a3b-k', null, { none: 'high', Low: 'low' }], ['q2', 'qwen4exp_q4_lite', { none: 'high' }],
    ['Inkling-2-mini', null, { none: 'low', High: 'high' }], ['i2', 'inkling2_loop', { none: 'low' }], ['ling-3.2-air', null, { none: 'off', High: 'high' }], ['l2', 'ling32', { none: 'off' }], ['another', null, { none: 'medium', Low: 'low' }]];
  const r = rig(t, fine, { opts: { connections: () => [{ id: 'far', name: 'Far', baseUrl: 'https://api.example.com/v1', protocol: 'openai-chat', apiKey: 'k', models: [{ id: 'hy4-flash-far', name: 'Hy4', contextMax: 32768 }] }] } });
  r.list.push(...rows.map(([modelId, arch], i) => ({ ...instance('f' + i), modelId, arch })));
  const levelOf = async (chatId, choice, thinking) => { assert.equal((await r.send(chatId, 'hello', { choice, thinking })).type, 'done'); return r.calls.findLast(c => c.method === 'session/selectModel').reasoningEffort; };
  for (const [i, [name, arch, want]] of rows.entries()) for (const [picked, level] of Object.entries(want)) assert.equal(await levelOf(`c${i}-${picked}`, { instanceId: 'f' + i }, picked === 'none' ? null : picked), level, `${name} ${arch ?? ''} ${picked}`);
  assert.equal(await levelOf('far', { connectionId: 'far', modelId: 'hy4-flash-far' }, null), 'medium', 'a model of that name on another server is none of ours');
});

test('a call that could not run: two chats that asked the same are both left alone, one chat is corrected, also behind the correction and behind new words of the person', O, async t => {
  const r = rig(t, null);
  const a = r.send('a', 'do it'), b = r.send('b', 'do it'); await until(() => r.prompts.length === 2, 'both');
  assert.equal(r.prompts[0], r.prompts[1]); badCall(r, r.prompts[0]); fine(r.of('a')); assert.equal((await a).type, 'done'); assert.equal(fixes(r).length, 0, 'nobody knows whose reply it was');
  await r.bridge.steerMessage({ chatId: 'b', text: 'with tabs' }); badCall(r, 'with tabs'); fine(r.of('b')); await until(() => fixes(r).length === 1, 'the correction', 5000);
  assert.match(r.prompts.at(-1), /no such tool: make_it/); assert.equal(fixes(r)[0].mode, 'queue');
  badCall(r, r.prompts.at(-1)); fine(r.of('b')); await until(() => fixes(r).length === 2, 'the second correction', 5000);
  fine(r.of('b')); assert.equal((await b).type, 'done');
});

test('a call that could not run inside a goal: the correction goes into the round that still runs', O, async t => {
  const r = goals(t, s => { setTimeout(() => roundOf(s), 20); }, { 'session/prompt': () => ({}) });
  const run = r.send('a', '/goal write the notes'); await until(() => r.bridge.sessionOf('a') && r.of('a').events.some(e => e.type === 'step/start'), 'the round');
  badCall(r, 'Go on with the notes.'); say(r.of('a'), 'Now.'); r.of('a').emit('step/end'); await until(() => fixes(r).length === 1, 'the correction', 5000);
  assert.equal(fixes(r)[0].mode, 'steer', 'queued, it would wait for the end of the round'); await r.bridge.stop('a'); await run;
});

test('words of the person into a running reply reach it at its next step', O, async t => {
  const r = rig(t, null, { 'session/prompt': (s, { mode, requestId, content }) => { if (mode !== 'steer') return; s.emit('user/message', { source: { kind: 'user', rpcId: requestId }, content }); return {}; } });
  const run = r.send('a', 'write the page'); await until(() => r.prompts.length, 'the reply'); const { message } = await r.bridge.steerMessage({ chatId: 'a', text: 'use tabs' });
  assert.deepEqual(r.calls.filter(c => c.requestId === message.id).map(c => [c.mode, c.content[0].text]), [['steer', 'use tabs']]); fine(r.of('a')); assert.equal((await run).type, 'done');
  assert.equal(run.frames.filter(f => f.type === 'agent-follow-up').length, 1);
});

test('a reply that was cut in the middle of a file: its half card goes away before the next try, however long the Harness needs to take that', O, async t => {
  const r = rig(t, (s, text) => (text === 'write it' ? cutWrite(s) : (say(s, 'In parts now.'), end(s))), { opts: { controlRpcMs: 800 }, 'session/prompt': async (s, { requestId }) => { if (requestId.startsWith('cut-')) await sleep(1700); } });
  const run = r.send('a', 'write it'); assert.equal((await run).type, 'done');
  const at = what => run.frames.findIndex(what), lost = at(f => f.type === 'agent-tool-draft' && f.draft.lost), again = at(f => f.type === 'delta' && /In parts now/.test(f.text));
  assert.ok(at(f => f.noteReason === 'cut') >= 0); assert.ok(again > 0, 'the answer to a late prompt is not lost'); assert.ok(lost > 0 && lost < again, `${lost} ${again}`);
});

test('a round of a goal that was cut in the middle of a file: the chat says so, and the next round is asked for', O, async t => {
  const r = goals(t, (s, n, g) => { setTimeout(() => { roundOf(s); g.goal = { ...g.goal, activation: 'disarmed' }; cutWrite(s); }, 20); }, { 'goals/resume': s => {
    setTimeout(() => { roundOf(s); say(s, 'In parts now.'); r.g.goal = { ...r.g.goal, phase: 'complete', activation: 'disarmed' }; end(s); }, 20); return (r.g.goal = { ...r.g.goal, revision: 5, phase: 'active', activation: 'armed' }); } });
  const run = r.send('a', '/goal write the notes'); assert.equal((await run).type, 'done');
  const said = run.frames.findIndex(f => f.noteReason === 'cut'), again = run.frames.findIndex(f => f.type === 'delta' && /In parts now/.test(f.text));
  assert.ok(said > 0 && said < again, `${said} ${again}`); assert.match(run.frames[said].text, /asked the assistant to write it again/);
});

test('a helper asks the person: the question stands in its chat under its name, and the answer goes back', O, async t => {
  const r = rig(t, null), run = r.send('a', 'look around'); await until(() => r.prompts.length, 'the reply'); const s = r.of('a'), h = r.session('child-1');
  h.emit('turn/start'); h.emit('step/start'); s.emit('subagent/catalog', { childId: 'child-1', label: 'Reader', mode: 'continuable' }); await until(() => h.follows.size, 'the helper is followed');
  r.hostEvent({ type: 'waterfall', event: 'user-questions/request', eventId: 'e1', agentId: 'child-1', request: { wait: { callId: 'q' }, questions: [{ id: 'one', question: 'Which file?', options: [{ label: 'A' }, { label: 'B' }] }] } });
  const asked = run.frames.find(f => f.type === 'agent-question'); assert.deepEqual([asked?.callId, asked?.agentName], ['child-1:q', 'Reader']);
  await r.bridge.answerQuestion({ chatId: 'a', callId: 'child-1:q', answers: [{ id: 'one', selected: ['A'] }] }); assert.deepEqual(r.calls.filter(c => c.method === 'answer').map(c => c.eventId), ['e1']); assert.equal(run.frames.at(-1).type, 'agent-question-end');
  end(h); fine(s); assert.equal((await run).type, 'done');
});

test('a red check of a goal is on the disk while its round still runs: the app may die there', O, async t => {
  const r = goals(t, s => { setTimeout(() => { roundOf(s); tool(s, 'c', 'bash', { command: 'npm test' }, 'one is red\n[exit code: 1]'); }, 20); }), file = join(r.dir, 'agent', 'goal-proofs.json');
  const run = r.send('a', '/goal mend the tests'); await until(() => existsSync(file) && /npm test/.test(readFileSync(file, 'utf8')), 'the proof on the disk', 5000); await r.bridge.stop('a'); await run;
});

test('a command ends while a message is on its way that is then refused: the chat still hears of it', O, async t => {
  let first = true; const r = rig(t, build, { 'session/selectModel': (s, { model }) => {
    if (model !== 'm-two') return; if (first) { first = false; jobEnds(s); say(s, 'The build is over.'); end(s); } throw Object.assign(new Error('not there'), { code: 'session/model-unavailable' }); } });
  r.list.push(instance('two')); await r.send('a', 'build it'); await sleep(50);
  assert.match((await r.send('a', 'hello', { choice: { instanceId: 'two' } })).message, /could not use/); await until(() => r.wakes.length === 1, 'the reply about the command', 5000);
});

test('a chat that waits for a new Harness goes on as soon as the start of the other one has failed', O, async t => {
  const select = gate(), r = rig(t, fine, { 'session/selectModel': async (s, { model }) => { if (model === 'm-one') { await select.wait(); throw Object.assign(new Error('not there'), { code: 'session/model-unavailable' }); } } });
  const a = r.send('a', 'hello'); await until(() => select.held, 'the start of a'); r.list.splice(0, 1, instance('two')); const b = r.send('b', 'hello'); await sleep(300); assert.equal(r.starts.length, 1, 'a holds the Harness');
  select.free(); assert.equal((await a).type, 'thrown'); await until(() => r.starts.length === 2, 'the new Harness', 5000); assert.equal((await b).type, 'done');
});

test('Pause while a message between two points of a list is answered: the next point is not begun and not ticked off, and the bar never calls the list done', O, async t => {
  const answer = gate(), r = goals(t, (s, n, g) => { setTimeout(async () => { roundOf(s); await until(() => queued, 'the message'); say(s, 'Written.'); g.goal = { ...g.goal, phase: 'complete', activation: 'disarmed' }; end(s); }, 20); },
    { 'session/prompt': async (s, { requestId, content }) => { s.emit('turn/start'); s.emit('user/message', { source: { kind: 'user', rpcId: requestId }, content }); s.emit('step/start'); void answer.wait().then(() => fine(s)); return {}; }, opts: { onGoal: (_, goal) => bar.push(goal?.phase) } });
  let queued = false; const bar = [], run = r.send('a', '/goal Night work: 1. write one\n2. write two'); await until(() => r.g.goal && r.bridge.turnOf('a')?.state === 'running' && r.of('a').events.length > 2, 'the first point'); r.bridge.queueMessage({ chatId: 'a', text: 'is it dark?' }); queued = true;
  await until(() => answer.held, 'the message is answered'); await r.bridge.goalControl({ chatId: 'a', action: 'pause' }); const paused = run.frames.length; answer.free(); assert.equal((await run).type, 'done');
  const plan = r.bridge.planState('a'); assert.deepEqual([plan.state, ...plan.steps.map(x => x.state)], ['paused', 'done', 'pending']); assert.equal(r.g.n, 1);
  const later = run.frames.slice(paused); assert.deepEqual(later.filter(f => f.type === 'plan').map(f => f.event), ['paused']); assert.ok(!later.some(f => f.type === 'goal' && f.goal?.phase !== 'paused')); assert.ok(!bar.includes('complete'));
  const goal = later.findIndex(f => f.type === 'goal'); assert.ok(goal < 0 || later.findIndex(f => f.type === 'plan') < goal, 'the list rests before the bar is told');
});

test('four last replies are kept for a page that comes back: the oldest goes first, one that nobody has read yet stays, and what goes is let go whole', O, async t => {
  const r = rig(t, (s, text) => {
    if (text !== 'write') return text === 'build it' ? build(s, text) : fine(s);
    writeFileSync(join(r.ws, 'x.txt'), 'x'); tool(s, 'w', 'write', { file_path: 'x.txt', content: 'x' }, 'written');
  }), kept = id => r.bridge._debug().chats.get(id).last, lists = () => ['cards', 'files', 'followUps', 'boundaries'].map(k => kept('b')[k].length);
  await r.send('a', 'build it', { requestId: 'ra' }); const b = r.send('b', 'write', { requestId: 'rb' }); await until(() => r.prompts.length === 2, 'b'); await sleep(50);
  await r.bridge.steerMessage({ chatId: 'b', text: 'and this' }); assert.equal((await b).type, 'done'); assert.ok(lists().every(n => n > 0), lists().join());
  for (const id of ['c', 'd']) await r.send(id, 'hello', { requestId: 'r' + id });
  jobEnds(r.of('a')); say(r.of('a'), 'The build is over.'); end(r.of('a')); await until(() => kept('a').wake, 'the reply about the command');   // now a is the newest
  await r.send('e', 'hello', { requestId: 're' }); const back = id => { const frames = []; return r.bridge.attach({ chatId: id, requestId: kept(id).requestId, onFrame: f => frames.push(f) }) && frames.find(f => f.type === 'resync').content; };
  assert.deepEqual(lists(), [0, 0, 0, 0]); assert.deepEqual(['b', 'c', 'd', 'e', 'a'].map(back), [null, 'Fine.', 'Fine.', 'Fine.', 'The build is over.']);
});

for (const how of ['the command ends', 'Stop']) test(`a start that waits for the command of another chat says so after three seconds, once, and is quiet after its end (${how})`, O, async t => {
  const r = rig(t, build, { opts: { restartWaitMs: 30_000 }, start: n => (n === 2 ? sleep(1200) : null) }); await r.send('a', 'build it'); r.list.splice(0, 1, instance('two'));
  const asked = Date.now(), b = r.send('b', 'hello'), said = (x = b) => x.frames.filter(f => f.type === 'status' && f.code === 'waiting-command');
  await until(() => said().length || b.frames.some(f => f.type === 'done'), 'the line about the command'); const after = Date.now() - asked; assert.ok(after >= 3000 && after < 9000, `after ${after} ms`);
  await sleep(1700); assert.deepEqual(said().map(f => f.text), ['Waiting until a background command has ended (at most 2 minutes)']); assert.equal(r.starts.length, 1);
  if (how === 'Stop') assert.equal((await r.bridge.stop('b')).stopped, true); else { r.of('a').jobs[0].status = 'completed'; r.of('a').tell(); }
  await b; const n = b.frames.length; assert.equal(r.starts.length, how === 'Stop' ? 1 : 2);
  if (how === 'Stop') await sleep(1200); else { r.list.splice(0, 1, instance('three')); const d = r.send('d', 'hello'); assert.equal((await d).type, 'done'); assert.equal(r.starts.length, 3); assert.deepEqual(said(d), [], 'a later slow start waits for no command'); }
  assert.equal(b.frames.length, n);
});

test('a point whose asked-for check was not made pauses the list before the bar hears of the goal', O, async t => {
  const bar = [], r = goals(t, (s, n, g) => { setTimeout(() => { roundOf(s); say(s, 'Written.'); g.goal = { ...g.goal, phase: 'complete', activation: 'disarmed' }; end(s); }, 20); },
    { opts: { env: { ...process.env, STRATA_AGENT_PLAN_BRIEF: '1' }, onGoal: (_, goal) => bar.push(goal?.phase) } });
  const run = r.send('a', '/goal Night work: 1. write one [verify-read a.txt | READY]\n2. write two'); assert.equal((await run).type, 'done');
  const plan = r.bridge.planState('a'); assert.deepEqual([plan.state, ...plan.steps.map(x => x.state), r.g.n], ['paused', 'pending', 'pending', 1]);
  const paused = run.frames.findIndex(f => f.type === 'plan' && f.event === 'paused'); assert.ok(paused >= 0); assert.deepEqual([bar.at(-1), bar.includes('complete')], ['paused', false], bar.join());
  assert.deepEqual(run.frames.slice(0, paused).filter(f => f.type === 'goal' && f.goal?.phase !== 'active'), []);
});
