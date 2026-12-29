/**
 * Stop and background commands: the real bridge over fake runtimes (no Harness), so that every moment is exact.
 *  - a chat that waits for a command before a new Harness starts: Stop, the end of the app and an update start nothing;
 *  - a command that was just starting when the person pressed Stop ends with the turn, the one of an earlier turn goes on;
 *  - after a guard ended the turn, and after a Stop before a message began, the end of a command starts nothing and is told with the next message;
 *  - after a crash of the app the command that ran is told once, by the first message that the session takes, and no card says any more that it runs;
 *  - a command that ends just while the next message is handed over is told to the pages;
 *  - Stop before the message was sent keeps the agent's session, unless its model or mode was just being changed;
 *  - a message that waits in the Harness, a summary and the change to the next step of a list: Stop is confirmed at once, nothing runs later, the session stays;
 *  - Stop at the two edges of a reply (its message has not arrived yet, its end is being put together or is just over): nothing goes on unseen;
 *  - a helper that ended with Stop, and the work that Stop cut off, are told to the model with the next message;
 *  - a goal that ended leaves a command running: the Harness stays up for it, and its end wakes the chat where the person sees it;
 *  - Trash and Undo at once: no command ends after the Undo, and a Trash that fails leaves the chat as it was;
 *  - the person changes the mode while a reply is starting or comes to its end, or a command ends: that reply, and what the agent begins by itself next, has the mode the page was told.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { DatabaseSync } from 'node:sqlite';
import { join } from 'node:path';
import { chatLifecycle } from '../server/agent/chat-lifecycle.mjs';
import { build, call, end, gate, instance, jobEnds, rig, say, sleep, startJob, until } from './helpers/bridge-rig.mjs';

/** Chat a left a command running; chats b and c wait for it, because their model needs a new Harness. b began the start, c joined it. */
async function waiting(t, on) {
  const r = rig(t, build, on);
  assert.equal((await r.send('a', 'build it')).type, 'done');
  r.list.push(instance('two')); const b = r.send('b', 'hello', { choice: { instanceId: 'two' } });
  await sleep(100); const c = r.send('c', 'hello too', { choice: { instanceId: 'two' } });
  await sleep(500); assert.equal(r.starts.length, 1, 'both wait');
  return { r, b, c };
}

test('N57: Stop of the chats that wait for a command, and the command ends in that moment: no new Harness starts', { timeout: 30_000 }, async t => {
  let look = null; const { r, b, c } = await waiting(t, { 'job/list': () => look?.wait() });
  look = gate(); await until(() => look.held, 'the next look at the commands');
  for (const id of ['c', 'b']) assert.equal((await r.bridge.stop(id)).stopped, true);
  assert.equal((await b).cancelled, true); assert.equal((await c).cancelled, true);
  r.of('a').jobs[0].status = 'completed'; look.free(); await sleep(1500);
  assert.equal(r.starts.length, 1);
});

test('a chat joins the running Harness while another one waits for a command to replace it: the command ends, and the Harness stays until that chat is done', { timeout: 30_000 }, async t => {
  let long = null; const r = rig(t, (s, text) => { if (text.includes('long')) long = s; else build(s, text); });
  await r.send('a', 'build it'); r.list.push(instance('two')); const b = r.send('b', 'hello', { choice: { instanceId: 'two' } }); await sleep(300);
  const c = r.send('c', 'a long one'); await until(() => long, 'it works beside it'); r.of('a').jobs[0].status = 'completed'; await sleep(1500);
  assert.equal(r.starts.length, 1, 'its Harness was closed under it'); say(long, 'done'); end(long); assert.equal((await c).type, 'done'); assert.equal((await b).type, 'done'); assert.equal(r.starts.length, 2);
});

for (const [what, leave] of [['as the app does it', async bridge => { assert.ok(readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8').includes('agent.closeRuntime(true)')); await bridge.closeRuntime(true); await bridge.close(); }], ['by close alone', bridge => bridge.close()]])
  test(`N57: the app ends (${what}) while two chats wait for a command: no new Harness starts`, { timeout: 30_000 }, async t => {
    const { r, b, c } = await waiting(t);
    await leave(r.bridge); assert.equal((await b).type, 'thrown'); assert.equal((await c).type, 'thrown');
    assert.equal(r.starts.length, 1);
  });

test('N58: an update is prepared while two chats wait for a command', { timeout: 30_000 }, async t => {
  const { r, b, c } = await waiting(t);
  const done = await r.bridge.prepareForUpdate(); assert.ok(done.checkpoint);
  assert.equal((await b).cancelled, true); assert.equal((await c).cancelled, true); assert.equal(r.starts.length, 1);
});

test('N68: a command that was just starting when the person pressed Stop ends with the turn; the one of an earlier turn goes on', { timeout: 30_000 }, async t => {
  let started;
  const r = rig(t, (s, text) => { const id = text.includes('first') ? 'j1' : 'j2'; call(s, id); if (id === 'j1') { startJob(s, id); say(s, 'started'); end(s); } else started = true; }, {
    // The call was under way when Stop looked for commands: the Harness reports it only now.
    'session/cancel': s => { if (started) { started = false; startJob(s, 'j2'); end(s, 'aborted'); } },
    'job/kill': (s, { jobId }) => { s.jobs.find(j => j.id === jobId).status = 'killed'; s.emit('job/settled', { jobId, status: 'killed' }); s.tell(); },
  });
  await r.send('a', 'first'); const run = r.send('a', 'second'); await until(() => started, 'the call');
  assert.equal((await r.bridge.stop('a')).stopped, true); assert.equal((await run).cancelled, true); await sleep(100);
  assert.deepEqual(r.killed(), ['j2']);
  assert.deepEqual(r.of('a').jobs.map(j => j.status), ['running', 'killed']);
});

test('N68: a command that was just starting ends also when the Harness refuses that at first', { timeout: 30_000 }, async t => {
  let started, asked = 0;
  const r = rig(t, s => { call(s, 'j2'); started = true; }, {
    'session/cancel': s => { if (started) { started = false; startJob(s, 'j2'); end(s, 'aborted'); } },
    'job/kill': (s, { jobId }) => { if (++asked === 1) throw new Error('busy'); s.jobs.find(j => j.id === jobId).status = 'killed'; s.emit('job/settled', { jobId, status: 'killed' }); s.tell(); },
  });
  const run = r.send('a', 'go'); await until(() => started, 'the call');
  assert.equal((await r.bridge.stop('a')).stopped, true); await run; await sleep(100);
  assert.deepEqual(r.of('a').jobs.map(j => j.status), ['killed']);
});

test('a turn that the app ended because the model was silent goes on when its command ends (decision c14)', { timeout: 60_000 }, async t => {
  const r = rig(t, s => { call(s, 'j1'); startJob(s, 'j1'); }, { opts: { stallMs: 3000 }, 'session/cancel': s => { if (s.events.at(-1).type !== 'turn/end') end(s, 'aborted'); } });
  const last = await r.send('a', 'build it'); assert.match(last.message, /stopped answering/); assert.ok(!last.stopAsked, 'nobody pressed Stop'); assert.deepEqual(r.killed(), [], 'its command goes on');
  const s = r.of('a'); await until(() => s.lists.size, 'the watch'); await sleep(50);
  jobEnds(s); await until(() => r.wakes.length, 'the chat goes on'); say(s, 'built'); end(s);
  await until(() => !r.bridge.isRunning('a'), 'the end of it');
});

test('a chat gets a new session because its folder changed: the old one is ended with all that it runs', { timeout: 30_000 }, async t => {
  const r = rig(t, build); await r.send('a', 'build it'); const old = r.bridge.sessionOf('a'), other = join(r.dir, 'other'); mkdirSync(other);
  assert.equal((await r.send('a', 'hello', { workspacePath: other })).type, 'done'); assert.notEqual(r.bridge.sessionOf('a'), old); await sleep(50);
  assert.deepEqual(r.calls.filter(c => c.method === 'workspace/archiveSession').map(c => [c.sessionId, c.stopActivity]), [[old, true]]);
});

test('a refused message does not end the watch: the command that ends after it is answered', { timeout: 30_000 }, async t => {
  const r = rig(t, build); await r.send('a', 'build it'); const s = r.of('a'); await until(() => s.lists.size, 'the watch');
  assert.equal((await r.send('a', 'go on', { choice: { instanceId: 'gone' } })).type, 'thrown');
  await sleep(50); jobEnds(s); await until(() => r.wakes.length, 'the chat goes on', 3000); end(s);
});

test('the wait for a late command holds the Harness only while one runs: idle stop and permanent deletion', { timeout: 30_000 }, async t => {
  const r = rig(t, build, { opts: { idleMs: 400 } }), runs = () => !!r.bridge.status().runtime; let work = 0; const purge = () => r.bridge.whenOffline(async () => { work++; });
  await r.send('a', 'hello'); await sleep(50); assert.equal(await purge(), true, 'after an ordinary message'); assert.equal(work, 1);
  await r.send('b', 'hello'); assert.ok(runs()); await until(() => !runs(), 'the idle stop', 3000);
  await r.send('a', 'build it'); await sleep(1300); assert.ok(runs(), 'its command still runs'); assert.equal(await purge(), false); assert.equal(work, 1);
});

test('an update is prepared while a summary is made: the summary is ended', { timeout: 30_000 }, async t => {
  const hold = gate(), r = rig(t, build, { 'commands/execute': (s, _, { line }) => line === '/compact' && hold.wait(), 'session/cancel': () => hold.free() }), said = [];
  await r.send('a', 'hello'); const summary = r.bridge.compactCommand({ chatId: 'a', onFrame: f => said.push(f) }); await until(() => hold.held, 'the summary');
  assert.ok((await r.bridge.prepareForUpdate()).checkpoint); await summary; assert.equal(said.at(-1).type, 'done');
});

test('a message right after Stop is taken', { timeout: 30_000 }, async t => {
  const engine = createServer(() => {}); await new Promise(ok => engine.listen(0, '127.0.0.1', ok)); t.after(() => { engine.closeAllConnections(); engine.close(); });   // it is asked for its speed at the end of a reply, and says nothing
  const r = rig(t, (s, text) => { if (!text.includes('long')) { say(s, 'fine'); end(s); } }, { 'session/cancel': s => end(s, 'aborted') }); r.list[0].baseUrl = `http://127.0.0.1:${engine.address().port}`;
  const long = r.send('a', 'a long one'); await until(() => r.prompts.length, 'it runs');
  assert.equal((await r.bridge.stop('a')).stopped, true); const next = await r.send('a', 'do this instead'); assert.equal(next.type, 'done', next.message); assert.ok((await long).cancelled || (await long).type === 'done');
});

test('N69: the end of a turn whose Stop was not confirmed says that the person stopped it', { timeout: 30_000 }, async t => {
  let asked; const r = rig(t, () => { asked = true; }), run = r.send('a', 'delete the old folder'); await until(() => asked, 'the prompt');
  assert.equal((await r.bridge.stop('a', { waitMs: 300 })).ended, 'unconfirmed');
  const last = await run; assert.equal(last.type, 'error'); assert.equal(last.stopAsked, true);
});

for (const [what, begin] of [
  ['a message that has not begun', (r, hold) => r.send('a', 'now delete it').finally(() => assert.ok(hold.held))],
  ['a message that waits for the command of its own chat', r => { r.list.push(instance('two')); return r.send('a', 'go on with the other model', { choice: { instanceId: 'two' } }); }],
  ['a message that is still looked at', r => { r.bridge.reserveRequest('a', 'req-look'); }],
  ['a summary', r => r.bridge.compactCommand({ chatId: 'a', onFrame() {} })],
]) test(`after Stop of ${what}, the end of an earlier command starts nothing; the next message tells it`, { timeout: 30_000 }, async t => {
  let hold = null;
  const r = rig(t, build, {
    'session/projections': () => hold?.wait(), 'commands/execute': (s, _, { line }) => line === '/compact' ? hold?.wait() : null,
    'session/cancel': s => { hold?.free(); if (s.events.at(-1).type !== 'turn/end') end(s, 'aborted'); },
  });
  await r.send('a', 'build it'); hold = gate(); const run = begin(r, hold); await sleep(600);
  assert.equal((await r.bridge.stop('a')).stopped, true); await run; hold.free(); hold = null;
  const s = r.of('a'); await until(() => s.lists.size && s.follows.size, 'the watch'); await sleep(50);
  jobEnds(s); await until(() => s.events.at(-1).type === 'turn/end' || r.wakes.length, 'the turn of the notice is cancelled');
  if (r.wakes.length) end(s); assert.deepEqual(r.wakes, []);
  assert.equal((await r.send('a', 'go on')).type, 'done');
  assert.match(r.prompts.at(-1), /ended while you were paused: build j1 \(job j1: completed\)/);
});

test('N96: after a guard ended the turn, the end of its command starts nothing; the next message tells it', { timeout: 30_000 }, async t => {
  const r = rig(t, async (s, text) => {
    if (!text.includes('look')) { say(s, 'fine'); return end(s); }
    call(s, 'j1'); startJob(s, 'j1');
    for (let i = 0; i < 40 && s.events.at(-1).type !== 'turn/end'; i++) { s.emit('tool/call', { callId: 'g' + i, name: 'glob', arguments: '{"pattern":"*.txt"}' }); s.emit('tool/result', { message: { toolCallId: 'g' + i, content: [{ type: 'text', text: 'No files found' }] } }); s.emit('step/end'); s.emit('step/start'); await sleep(1); }
  }, { 'session/cancel': s => { if (s.events.at(-1).type !== 'turn/end') end(s, 'aborted'); } });
  const last = await r.send('a', 'look again and again'); assert.ok(last.noteReason, 'a guard ended it'); assert.deepEqual(r.killed(), [], 'its command goes on');
  const s = r.of('a'); await until(() => s.lists.size, 'the watch'); await sleep(50);
  s.jobs[0].status = 'completed'; s.jobs[0].label = 'cd app\n\n  build j1'; s.tell(); s.emit('turn/start'); s.emit('user/message', { source: { kind: 'tool-jobs' }, content: [] });
  await until(() => s.events.at(-1).type === 'turn/end', 'the turn of the notice is cancelled'); assert.deepEqual(r.wakes, []);
  assert.equal((await r.send('a', 'go on')).type, 'done');
  assert.match(r.prompts.at(-1), /ended while you were paused: cd app build j1 \(job j1: completed\)/, 'a command of several lines stands on one');
});

test('a command that ends after the watch of the chat has closed and before the next turn listens: the pages hear how', { timeout: 30_000 }, async t => {
  let left = false;
  const r = rig(t, (s, text) => { if (text.includes('build it')) { call(s, 'j1'); startJob(s, 'j1'); } say(s, 'fine'); end(s); }, {
    'session/projections': s => { if (left && !s.follows.size) { left = false; s.jobs[0].status = 'completed'; s.emit('job/settled', { jobId: 'j1', status: 'completed', detail: 'exit code: 3' }); } } });
  await r.send('a', 'build it'); await until(() => r.of('a').lists.size, 'the watch');
  left = true; await r.send('a', 'go on'); assert.equal(left, false, 'it ended in between');
  assert.equal(r.bridge.cardEnds('a').jobs.j1?.exit, 3);
});

for (const [what, order] of [['the Harness tells it before the turn begins', { event: true }], ['only its list no longer names it', { list: true }]])
  test(`a command that ends while the next turn starts is not waited for: ${what}`, { timeout: 30_000 }, async t => {
    let left = false, jobs = null;
    const r = rig(t, (s, text) => { if (text.includes('build it')) { call(s, 'j1'); startJob(s, 'j1'); } else jobs = r.bridge._debug().chats.get('a').turn.jobs.size; say(s, 'fine'); end(s); }, {
      'session/projections': s => { if (left && order.list && !s.follows.size) { left = false; s.jobs[0].status = 'completed'; } },
      'job/list': s => { if (left && order.event && s.follows.size) { left = false; s.emit('job/settled', { jobId: 'j1', status: 'completed' }); } } });
    await r.send('a', 'build it'); await until(() => r.of('a').lists.size, 'the watch'); await sleep(50);
    left = true; await r.send('a', 'go on'); assert.equal(left, false, 'it ended in between'); assert.equal(jobs, 0);
  });

test('commands that ended while the chat was stopped are told also when the app was closed before the next message, once', { timeout: 30_000 }, async t => {
  let hold = null; const two = (s, text) => { if (text.includes('build it')) { call(s, 'j2'); startJob(s, 'j2'); } build(s, text); };
  const r = rig(t, two, { 'session/projections': () => hold?.wait(), 'session/cancel': s => { hold?.free(); if (s.events.at(-1).type !== 'turn/end') end(s, 'aborted'); } });
  await r.send('a', 'build it'); hold = gate(); const run = r.send('a', 'now delete it'); await until(() => hold.held, 'the message starts');
  await r.bridge.stop('a'); await run; hold = null; const s = r.of('a'); await until(() => s.lists.size && s.follows.size, 'the watch'); await sleep(50);
  s.jobs[0].status = 'failed'; s.tell(); await sleep(50); s.jobs.reverse();
  jobEnds(s); await until(() => s.events.at(-1).type === 'turn/end', 'the turn of the notice is cancelled');
  let stop = null; const after = rig(t, build, { 'session/projections': () => stop?.wait(), 'session/cancel': s => { stop?.free(); if (s.events.at(-1).type !== 'turn/end') end(s, 'aborted'); } }, r); await after.send('a', 'go on');
  assert.match(after.prompts.at(-1), /ended while you were paused: build j2 \(job j2: failed\) \| build j1 \(job j1: completed\)\. Their output can no longer be read/); assert.doesNotMatch(after.prompts.at(-1), /job_output|cut off/);
  await after.send('a', 'and now?'); assert.doesNotMatch(after.prompts.at(-1), /build j1/);
  // A command of the Harness that runs now: its output is there.
  await after.send('a', 'build it'); stop = gate(); const again = after.send('a', 'and more'); await until(() => stop.held, 'the message starts');
  await after.bridge.stop('a'); await again; stop = null; const s2 = after.of('a'); await until(() => s2.lists.size && s2.follows.size, 'the watch'); await sleep(50);
  jobEnds(s2); await until(() => s2.events.at(-1).type === 'turn/end', 'the turn of the notice is cancelled');
  await after.send('a', 'go on'); assert.match(after.prompts.at(-1), /build j1 \(job j1: completed\)\. Read their output with job_output/); await after.send('a', 'and now?');
  const later = rig(t, build, {}, after); await later.send('a', 'hello'); assert.doesNotMatch(later.prompts.at(-1), /build j1/, 'the disk has forgotten it too');
});

test('a command that ends with the Harness while the app closes is told as lost, and a notice of its end as not true', { timeout: 30_000 }, async t => {
  const r = rig(t, async s => { call(s, 'j1'); startJob(s, 'j1'); s.emit('job/settled', { jobId: 'j1', status: 'killed', cause: 'teardown' }); }), run = r.send('a', 'build it');
  await until(() => r.sessions.size && [...r.sessions.values()].some(s => s.events.at(-1)?.data?.cause === 'teardown'), 'the end of the command'); await sleep(50);
  const after = rig(t, build, {}, r); await after.send('a', 'is it ready?');
  assert.match(after.prompts.at(-1), /cut off these background commands\. No notice of their end will come, and one that says it finished proves nothing[^\n]*build j1/);
  await r.bridge.stop('a', { waitMs: 100 }); await Promise.race([run, sleep(500)]);
});

test('N70: the app dies while a command runs: the model is told once, and no card says any more that it runs', { timeout: 30_000 }, async t => {
  const r = rig(t, build); await r.send('a', 'build it'); assert.equal(r.bridge.cardEnds('a').jobs.j1, null, 'it runs');
  // The folder as it is at this moment is what a crash leaves behind: nobody has said goodbye.
  const after = rig(t, build, {}, r), { jobs, lost } = after.bridge.cardEnds('a');
  assert.ok(!('j1' in jobs)); assert.match(lost.note, /closed or restarted before the end of this command/);
  assert.equal((await after.send('a', 'is it ready?')).type, 'done'); assert.match(after.prompts.at(-1), /cut off these background commands\. No notice of their end will come, and one that says it finished proves nothing\. Look first whether one still runs or has done its work, and run it again only if it is still needed: [^\n]*build j1/);
  await after.send('a', 'and now?'); assert.doesNotMatch(after.prompts.at(-1), /build j1/);
});

for (const [what, method, answer, last, more] of [
  ['stopped before it began', 'session/projections', hold => hold.wait(), 'cancelled'],
  ['refused at its start', 'commands/execute', () => { throw new Error('busy'); }, 'thrown'],
  ['not accepted by the Harness', 'session/prompt', () => { throw new Error('refused'); }, 'error'],
  ['stopped while its model was set, so that the chat gets a new session', 'session/selectModel', hold => hold.wait(), 'cancelled'],
  ['for a model that is gone', 'none', null, 'thrown', { choice: { instanceId: 'gone' } }],
]) test(`N70: the first message after the crash is ${what}: the next one tells the lost command`, { timeout: 30_000 }, async t => {
  const r = rig(t, build); await r.send('a', 'build it');
  let hold = null; const q = rig(t, build, { [method]: () => hold && answer(hold) }, r); await q.send('b', 'the Harness runs');
  hold = gate(); const run = q.send('a', 'is it ready?', more);
  if (last === 'cancelled') { await until(() => hold.held, method); await q.bridge.stop('a'); }
  const f = await run; assert.ok(last === 'cancelled' ? f.cancelled : f.type === last, JSON.stringify(f)); hold.free(); hold = null;
  const kept = q.bridge.sessionOf('a'); if (kept) await until(() => q.of('a').lists.size, 'the watch'); await sleep(50);
  for (const x of kept ? [rig(t, build, {}, q), q] : [q]) {
    await x.send('a', 'and now?'); assert.match(x.prompts.at(-1), /cut off these background commands\. No notice of their end will come, and one that says it finished proves nothing\. Look first whether one still runs or has done its work, and run it again only if it is still needed: [^\n]*build j1/);
    await x.send('a', 'thanks'); assert.doesNotMatch(x.prompts.at(-1), /build j1/);
  }
});

for (const [what, method, more, same] of [
  ['while the mode is only read', 'session/projections', {}, true],
  ['while the model is changed', 'session/selectModel', { thinking: 'Low' }, false],
  ['while the mode is changed', 'commands/execute', { mode: 'plan' }, false],
]) test(`N119: Stop ${what} ${same ? 'keeps' : 'gives up'} the session of the agent`, { timeout: 30_000 }, async t => {
  let hold = null, held = false;
  const r = rig(t, s => { say(s, 'fine'); end(s); }, { [method]: async () => { if (hold) { held = true; await hold; } } });
  await r.send('a', 'one'); const before = r.bridge.sessionOf('a');
  let free; hold = new Promise(ok => { free = ok; }); const run = r.send('a', 'two', more); await until(() => held, method);
  assert.equal((await r.bridge.stop('a')).stopped, true); await run; hold = null; free(); await sleep(20);
  assert.equal((await r.send('a', 'three')).type, 'done');
  assert.equal(r.bridge.sessionOf('a') === before, same);
});

/** A chat in Plan with the commands j1 and j2 in the background. `hold`: from now on a change of the mode takes until `free()`, and `hold.fails` makes it fail. */
async function planChat(t) {
  const at = { hold: null, cancel: null };
  const r = rig(t, (s, text) => { for (const id of text.includes('build it') ? ['j1', 'j2'] : text.includes('one more') ? ['j3'] : []) { call(s, id); startJob(s, id); } if (text.includes('long')) return; say(s, 'fine'); end(s); }, {
    'commands/execute': async (s, _, { line }) => { const { hold } = at; if (!hold || !line.startsWith('/permission')) return; await hold.wait(); if (hold.fails) throw new Error('no answer'); },
    'session/cancel': async s => { await at.cancel?.wait(); if (s.events.at(-1).type !== 'turn/end') end(s, 'aborted'); },
  });
  await r.send('a', 'build it', { mode: 'plan' }); const s = r.of('a'); await until(() => s.lists.size && s.follows.size, 'the watch'); await sleep(50);
  /** A command ends: does the chat answer it by itself, and in which mode? */
  const ends = async id => {
    const n = r.wakes.length; await until(() => s.lists.size && s.follows.size, 'the watch'); await sleep(50);
    s.jobs.find(j => j.id === id).status = 'completed'; s.emit('job/settled', { jobId: id, status: 'completed' }); s.tell();
    s.emit('turn/start'); s.emit('user/message', { source: { kind: 'tool-jobs' }, content: [] }); s.emit('step/start');
    await until(() => r.wakes.length > n || s.events.at(-1).type === 'turn/end', 'the reply begins or is cancelled');
    return r.wakes.length > n ? r.bridge.turnOf('a').mode : 'quiet';
  };
  return Object.assign(at, { r, s, ends });
}

for (const [who, begin] of [
  ['a reply to the person', async x => { const { r } = x; x.told = r.send('a', 'a long one', { mode: 'plan', requestId: 'r-long' }).frames; await until(() => r.prompts.length === 2 && r.bridge.turnOf('a')?.state === 'running', 'it runs'); }],
  ['a reply that the agent began by itself', async ({ ends }) => { assert.equal(await ends('j1'), 'plan'); }],
]) for (const [when, fails] of [['is over', false], ['is over', true], ['is just ending', false], ['is just ending', true]])
  test(`the mode of ${who} is changed, and the reply ${when} before the change ${fails ? 'fails: nothing starts in a mode nobody knows' : 'is there: the chat has the new mode'}`, { timeout: 30_000 }, async t => {
    const x = await planChat(t), { r, s, ends } = x; await begin(x);
    if (when === 'is just ending') { const engine = createServer(() => {}); await new Promise(ok => engine.listen(0, '127.0.0.1', ok)); t.after(() => { engine.closeAllConnections(); engine.close(); }); r.list[0].baseUrl = `http://127.0.0.1:${engine.address().port}`; }   // it is asked for its speed at the end of a reply, and says nothing
    x.hold = Object.assign(gate(), { fails }); const change = r.bridge.setMode('a', 'bypass').then(a => [a.applied, a.mode], e => e.code); await until(() => x.hold.held, 'the change');
    say(s, 'done'); end(s); await until(() => (when === 'is over' ? !r.bridge.isRunning('a') : !r.bridge.turnOf('a')), 'the end'); if (when !== 'is over') assert.equal(r.bridge.isRunning('a'), true, 'not quite over');
    x.hold.free(); assert.deepEqual(await change, fails ? 'mode-unavailable' : [true, 'bypass']); x.hold = null;
    await until(() => !r.bridge.isRunning('a'), 'the end'); r.list[0].baseUrl = instance('one').baseUrl; if (x.told) assert.ok(!x.told.some(f => f.type === 'agent-mode'), 'nothing is told to a reply that is over');
    assert.equal(await ends('j2'), fails ? 'quiet' : 'bypass');
    if (!fails) return end(s);
    assert.equal((await r.send('a', 'one more', { mode: 'plan' })).type, 'done'); assert.match(r.prompts.at(-1), /ended while you were paused: build j2 \(job j2: completed\)/);
    assert.equal(await ends('j3'), 'plan', 'the message set the mode: the chat answers its commands again'); end(s);
  });

test('a mode is picked while a reply that the agent began by itself is being stopped: it is for the chat', { timeout: 30_000 }, async t => {
  const x = await planChat(t), { r, s, ends } = x; assert.equal(await ends('j1'), 'plan');
  x.cancel = gate(); const stop = r.bridge.stop('a'); await until(() => x.cancel.held, 'Stop');
  assert.equal((await r.bridge.setMode('a', 'bypass')).mode, 'bypass'); x.cancel.free(); assert.equal((await stop).stopped, true); assert.equal(s.mode, FREE);
});

test('Ask first, chosen while the chat is idle, holds for what the agent begins by itself', { timeout: 30_000 }, async t => {
  const { r, s, ends } = await planChat(t); await r.send('a', 'go on', { mode: 'bypass' }); const wide = s.mode;
  await r.bridge.setMode('a', 'manual'); assert.equal(await ends('j1'), 'manual'); assert.notEqual(s.mode, wide, 'the Harness knows it too'); end(s);
});

test('a command that ends while the mode of an idle chat is changed starts nothing, and the next message tells it', { timeout: 30_000 }, async t => {
  const x = await planChat(t), { r, ends } = x;
  x.hold = gate(); const change = r.bridge.setMode('a', 'bypass'); await until(() => x.hold.held, 'the change');
  assert.equal(await ends('j1'), 'quiet'); x.hold.free(); assert.equal((await change).applied, true); x.hold = null;
  assert.equal((await r.send('a', 'go on')).type, 'done'); assert.match(r.prompts.at(-1), /ended while you were paused: build j1 \(job j1: completed\)/);
});

test('a command ends while the mode of an idle chat is changed, and the change is there before its turn is cancelled: that turn is no new one, the next end wakes the chat', { timeout: 30_000 }, async t => {
  const x = await planChat(t), { r, s, ends } = x; x.hold = gate(); x.cancel = gate(); const change = r.bridge.setMode('a', 'bypass'); await until(() => x.hold.held, 'the change');
  const over = ends('j1'); await until(() => x.cancel.held, 'the cancel'); x.hold.free(); await change; x.hold = null; x.cancel.free(); x.cancel = null;
  assert.equal(await over, 'quiet'); await sleep(200); assert.deepEqual([r.wakes.length, r.bridge.isRunning('a')], [0, false]); assert.equal(await ends('j2'), 'bypass'); end(s);
});

/** Chat a works in Bypass and has the command j1 in the background. `hold`: from now on every call of `method` waits, and `hold.fails` makes it fail. `at` is the mode of the session when a prompt arrives. */
async function starting(t, method, play = build) {
  const x = { hold: null, at: [] }, on = { 'session/prompt': s => { x.at.push(s.mode); }, [method]: async () => { if (!x.hold) return; await x.hold.wait(); if (x.hold?.fails) throw new Error('busy'); } };
  const r = x.r = rig(t, play, on); await r.send('a', 'build it'); x.s = r.of('a'); await until(() => x.s.lists.size && x.s.follows.size, 'the watch'); await sleep(50);
  x.pick = async (mode, chat = 'a', n) => r.bridge.setMode(chat, mode, n).then(a => [a.applied, a.mode], e => e.code);
  x.wakes = async () => { await until(() => x.s.lists.size && x.s.follows.size, 'the watch'); await sleep(50); jobEnds(x.s); await until(() => r.wakes.length, 'the agent goes on'); return r.bridge.turnOf('a').mode; };
  return x;
}
const PLAN = 'strata-plan', FREE = 'strata-bypass';

for (const [moment, method, more] of [['its mode is being set', 'session/projections'], ['its model is being set', 'session/selectModel', { thinking: 'Low' }]])
  test(`a mode is picked while the reply is starting and ${moment}: the reply begins in it, and so does the next one of the agent`, { timeout: 30_000 }, async t => {
    const x = await starting(t, method), { r } = x; assert.deepEqual(x.at.splice(0), [FREE]);
    x.hold = gate(); const run = r.send('a', 'go on', { requestId: 'r2', ...more }); await until(() => x.hold.held, 'the start');
    assert.deepEqual([await x.pick('manual'), await x.pick('plan'), await x.pick('bypass', 'a', Date.now() - 1000)], [[true, 'manual'], [true, 'plan'], [true, 'plan']], 'the last pick counts; an older one that comes late does not');
    x.hold.free(); x.hold = null; assert.equal((await run).type, 'done');
    assert.deepEqual([x.at, run.frames.filter(f => f.type === 'start').map(f => f.mode)], [[PLAN], ['plan']]);
    assert.equal(await x.wakes(), 'plan'); end(x.s);
  });

test('a mode is picked while the first reply of a chat is starting: it has no session yet, and the pick holds all the same', { timeout: 30_000 }, async t => {
  const x = await starting(t, 'session/create'); x.at.length = 0; x.hold = gate();
  const admission = x.r.bridge.reserveRequest('n', 'r2'); assert.deepEqual(await x.pick('manual', 'n'), [true, 'manual'], 'the message has only just arrived');
  assert.ok(admission.proceed()); const run = x.r.send('n', 'hello', { requestId: 'r2', admission }); await until(() => x.hold.held, 'the start');
  assert.deepEqual(await x.pick('plan', 'n'), [true, 'plan']); x.hold.free(); x.hold = null; assert.equal((await run).type, 'done'); assert.deepEqual(x.at, [PLAN]);
});

for (const [what, begin] of [
  ['is refused', async x => { x.hold = Object.assign(gate(), { fails: true }); const run = x.r.send('a', 'go on', { requestId: 'r2', thinking: 'Low' }); await until(() => x.hold.held, 'the start'); return async () => { x.hold.free(); assert.equal((await run).type, 'thrown'); }; }],
  ['is only a sentence of the app', async x => { const admission = x.r.bridge.reserveRequest('a', 'r2'); return () => admission.finishCommand('completed'); }],
]) test(`a mode is picked while a reply is starting that ${what}: the pick is for the chat`, { timeout: 30_000 }, async t => {
  const x = await starting(t, 'session/selectModel'), over = await begin(x); assert.deepEqual(await x.pick('plan'), [true, 'plan']);
  await over(); x.hold = null; await until(() => x.s.mode === PLAN, 'the mode of the chat'); assert.equal(await x.wakes(), 'plan'); end(x.s);
});

for (const page of ['stays', 'is closed']) test(`a mode is picked while /plan is starting, and the page ${page}: the plan is written in Plan, and the pick holds after it`, { timeout: 30_000 }, async t => {
  const x = await starting(t, 'session/projections', (s, text) => { if (!text.includes('a page')) build(s, text); }), frames = [], closed = new AbortController(); x.at.length = 0; x.hold = gate();
  const run = x.r.bridge.planCommand({ chatId: 'a', line: 'a page', workspacePath: x.r.ws, mode: 'plan', requestId: 'r2', signal: closed.signal, onFrame: f => frames.push(f) }); await until(() => x.hold.held, 'the start');
  assert.deepEqual(await x.pick('bypass'), [true, 'bypass']); x.hold.free(); x.hold = null; await until(() => x.at.length, 'it runs');
  if (page === 'is closed') { closed.abort(); assert.equal((await run).detached, true); } say(x.s, 'I looked.'); end(x.s); await run;
  assert.deepEqual([x.at, frames.find(f => f.type === 'start').mode], [[PLAN], 'plan']); await until(() => x.s.mode === FREE, 'the mode of the chat');
});

test('the newest pick or message holds, whichever comes first: an old pick changes neither the chat, nor a reply, nor one that is starting, and an old message does not undo a pick', { timeout: 30_000 }, async t => {
  const x = await starting(t, 'session/projections'), { r } = x, n = Date.now() + 1000, plan = [true, 'plan'];
  assert.deepEqual([await x.pick('plan', 'a', n), x.s.mode, await x.pick('bypass', 'a', n - 1), await x.pick('plan', 'a', n)], [plan, PLAN, plan, plan]);
  x.at.length = 0; x.hold = gate(); const run = r.send('a', 'and this', { requestId: 'r3', said: { mode: 'bypass', n: n - 1 } }); await until(() => x.hold.held, 'the start');
  assert.deepEqual(await x.pick('bypass', 'a', n - 1), plan); x.hold.free(); x.hold = null; await run; assert.deepEqual([x.at, x.s.mode], [[PLAN], PLAN]);
  assert.equal(await x.wakes(), 'plan'); assert.deepEqual(await x.pick('bypass', 'a', n - 1), plan); assert.equal(r.bridge.turnOf('a').mode, 'plan'); end(x.s);
  await until(() => !r.bridge.isRunning('a'), 'the end'); await r.send('a', 'now', { said: { mode: 'bypass', n: n + 1 } }); assert.equal(x.s.mode, FREE, 'a message that is newer than the pick');
});

test('two picks during a running reply at once: the second holds, and both answers say so', { timeout: 30_000 }, async t => {
  const x = await planChat(t), { r, s } = x, run = r.send('a', 'a long one', { mode: 'plan', requestId: 'r-long' }); await until(() => r.bridge.turnOf('a')?.state === 'running', 'it runs');
  x.hold = gate(); const both = Promise.all(['bypass', 'plan'].map(m => r.bridge.setMode('a', m).then(a => a.mode, e => e.code))); await until(() => x.hold.held, 'the change'); x.hold.free();
  assert.deepEqual([await both, r.bridge.turnOf('a').mode, s.mode], [['plan', 'plan'], 'plan', PLAN]);
  // Three picks while one is on its way: the one that is old already is never set. A pick that comes a second time is answered when it is in force.
  const was = r.calls.length, n = r.bridge.modeNumber('a'), said = []; x.hold = gate(); const sets = ['manual', 'bypass', 'plan'].map((m, i) => r.bridge.setMode('a', m, n + i)); await until(() => x.hold.held, 'the first change');
  sets.push(r.bridge.setMode('a', 'plan', n + 2)); for (const p of sets) void p.then(a => said.push(a.mode)); await sleep(50); assert.deepEqual(said, []); x.hold.free(); await Promise.all(sets); assert.deepEqual(said, Array(4).fill('plan'));
  assert.deepEqual([r.calls.slice(was).filter(c => /^\/permission/.test(c.line)).map(c => c.line), s.mode], [['/permission strata-manual', '/permission strata-plan'], PLAN]); end(s); await run;
});

test('a mode is picked while a reply is being stopped: it is for the chat, and that reply is not told', { timeout: 30_000 }, async t => {
  const x = await planChat(t), { r, s } = x, run = r.send('a', 'a long one', { mode: 'bypass', requestId: 'r-long' }); await until(() => r.bridge.turnOf('a')?.state === 'running', 'it runs');
  x.cancel = gate(); const stop = r.bridge.stop('a'); await until(() => x.cancel.held, 'Stop');
  assert.deepEqual(await r.bridge.setMode('a', 'plan').then(a => [a.applied, a.mode], e => e.code), [true, 'plan']); assert.equal(s.mode, PLAN);
  x.cancel.free(); assert.equal((await stop).stopped, true); await run; assert.ok(!run.frames.some(f => f.type === 'agent-mode'));
});

test('/plan in a Bypass chat: what is picked while the plan is made is kept, the last pick counts from its end on, and without one the chat has its own mode again', { timeout: 60_000 }, async t => {
  for (const [picks, after] of [[['bypass', 'plan'], 'plan'], [['plan', 'bypass'], 'bypass'], [[undefined, 'manual'], 'manual'], [[], 'bypass']]) {
    const x = await starting(t, 'session/projections', (s, text) => { if (!text.includes('a page')) build(s, text); }), frames = []; x.at.length = 0; x.hold = gate();
    const run = x.r.bridge.planCommand({ chatId: 'a', line: 'a page', workspacePath: x.r.ws, mode: 'bypass', requestId: 'r2', onFrame: f => frames.push(f) }); await until(() => x.hold.held, 'the start');
    if (picks[0]) assert.deepEqual(await x.pick(picks[0]), [true, picks[0]]); x.hold.free(); x.hold = null; await until(() => x.at.length && x.r.bridge.turnOf('a')?.state === 'running', 'it plans');
    if (picks[1]) assert.deepEqual(await x.pick(picks[1]), [true, picks[1]]);
    assert.deepEqual([x.at, x.s.mode, x.r.bridge.turnOf('a').mode], [[PLAN], PLAN, 'plan'], 'the plan itself is read-only'); say(x.s, 'I looked.'); end(x.s); await run;
    await until(() => x.s.mode === 'strata-' + after, 'the mode of the chat'); assert.equal(await x.wakes(), after); end(x.s);
  }
});

test('a mode is picked before the host knows the message (it asks a slow model server first): the message is older, and its reply begins in the picked mode, also when the chat is new', { timeout: 30_000 }, async t => {
  const x = await starting(t, 'none'), { r } = x; x.at.length = 0;
  for (const chat of ['a', 'new']) {
    const said = { mode: 'bypass', n: r.bridge.modeNumber(chat) }; await sleep(3); assert.deepEqual(await x.pick('plan', chat), [true, 'plan']);
    if (chat === 'a') assert.equal(x.s.mode, PLAN, 'a command that ends now begins nothing in Bypass');
    assert.equal((await r.send(chat, 'go on', { said })).type, 'done');
  }
  assert.deepEqual(x.at, [PLAN, PLAN]);
});

test('a message that the app answers by itself brings a new mode: the chat has it, also for what the agent begins next', { timeout: 30_000 }, async t => {
  const x = await starting(t, 'none'), admission = x.r.bridge.reserveRequest('a', 'r2'); assert.equal(x.r.bridge.sayMode('a', { mode: 'plan', n: x.r.bridge.modeNumber('a') }), 'plan'); admission.finishCommand('completed');
  await until(() => x.s.mode === PLAN, 'the mode of the chat'); assert.equal(await x.wakes(), 'plan'); end(x.s);
});

for (const mode of ['bypass', 'plan']) test(`Stop comes when the Harness has just taken the mode of a message (${mode}): the chat has the mode that the page shows`, { timeout: 30_000 }, async t => {
  let hold = null; const r = rig(t, build, { 'session/projections': s => { if (hold && s.mode === 'strata-' + mode) return hold.wait(); } });
  await r.send('a', 'build it', { mode: mode === 'plan' ? 'bypass' : 'plan' }); const s = r.of('a'); await until(() => s.lists.size && s.follows.size, 'the watch'); await sleep(50);
  hold = gate(); const run = r.send('a', 'go on', { mode }); await until(() => hold.held, 'the Harness has it'); if (mode === 'bypass') void r.bridge.setMode('a', 'plan'); await r.bridge.stop('a'); await run; hold.free(); hold = null;
  const c = r.bridge._debug().chats.get('a'); await until(() => s.mode === PLAN && c.mode === 'plan' && !c.modeChanging, 'the mode');
});

test('Stop comes when the Harness has just gone to Plan for /plan: the chat has its own mode again', { timeout: 30_000 }, async t => {
  let hold = null; const r = rig(t, build, { 'session/projections': s => { if (hold && s.mode === PLAN) return hold.wait(); } });
  await r.send('a', 'hello'); const s = r.of('a'); hold = gate(); const run = r.bridge.planCommand({ chatId: 'a', line: 'a page', workspacePath: r.ws, mode: 'bypass', requestId: 'r2', onFrame() {} }); await until(() => hold.held, 'the Harness has it');
  await r.bridge.stop('a'); await run; hold.free(); hold = null; await until(() => s.mode === FREE, 'the mode of the chat');
});

test('a pick that cannot be is given back: the answer and every page hear the mode that the chat has, with a newer number', { timeout: 30_000 }, async t => {
  const heard = []; let no = false; const r = rig(t, build, { 'commands/execute': (_, __, { line }) => { if (no && line.startsWith('/permission')) throw new Error('no answer'); }, opts: { onMode: (chat, pick) => heard.push([chat, pick.mode, pick.n]) } });
  await r.send('a', 'hello', { said: { mode: 'bypass', n: 5 } }); await r.send('a', 'again', { said: { mode: 'bypass', n: 5 } }); assert.deepEqual(heard.splice(0), [['a', 'bypass', 5]], 'a message tells a new mode once');
  assert.deepEqual(await r.bridge.setMode('a', 'plan', 9), { applied: true, settled: 0, mode: 'plan', n: 9 }); no = true;
  await assert.rejects(r.bridge.setMode('a', 'bypass', 20), e => { assert.deepEqual(e.pick, { mode: 'plan', n: 21, why: e.message }); assert.match(e.message, /could not set this chat to Auto mode/); return true; });
  assert.deepEqual([heard, r.bridge.chatModes().map(({ why, ...m }) => [!!why, m])], [[['a', 'plan', 9], ['a', 'bypass', 20], ['a', 'plan', 21]], [[true, { chatId: 'a', mode: 'plan', n: 21 }]]]);
  assert.match((await r.bridge.setMode('a', 'bypass', 20)).why, /could not set this chat/, 'the same call once more hears why');
  no = false; assert.deepEqual(await r.bridge.setMode('a', 'chat', 30), { applied: true, settled: 0, mode: 'chat', n: 30 }); assert.equal(r.of('a').mode, PLAN, 'Chat only is Plan for the agent');
});

test('the call of a pick comes a second time while the Harness still has the first one, and then it cannot be: both answers say so', { timeout: 30_000 }, async t => {
  const x = await planChat(t), { r, s } = x, n = Date.now() + 1000; await r.send('a', 'go on', { said: { mode: 'bypass', n } }); x.hold = Object.assign(gate(), { fails: true });
  const first = r.bridge.setMode('a', 'plan', n + 5).then(a => a.mode, e => e.pick.mode); await until(() => x.hold.held, 'the change'); const again = r.bridge.setMode('a', 'plan', n + 5); await sleep(20); x.hold.free();
  const has = await again; assert.deepEqual([await first, has.mode, has.n, s.mode], ['bypass', 'bypass', n + 6, FREE]); assert.match(has.why, /could not set this chat to Read only mode/);
});

for (const [moment, starts] of [['starting', true], ['only just here', false]]) for (const works of [true, false]) test(`Read only is picked in an idle chat in Auto, a message is ${moment} while the change is on its way, and the change fails: ${works ? 'the message begins in Read only' : 'nothing begins, and the message says why'}`, { timeout: 30_000 }, async t => {
  const x = await planChat(t), { r, s } = x, n = Date.now() + 1000, said = { mode: 'plan', n: n + 5 }; await r.send('a', 'go on', { said: { mode: 'bypass', n } }); const sent = r.prompts.length;
  const hold = x.hold = Object.assign(gate(), { fails: true }), set = r.bridge.setMode('a', 'plan', n + 5).then(a => [a.mode, a.why], e => [e.pick.mode, 'refused']); await until(() => hold.held, 'the change');
  let run, more = { requestId: 'r-9' }; if (starts) run = r.send('a', 'and this', { ...more, said }); else more.admission = r.bridge.reserveRequest('a', 'r-9'); await sleep(20);
  x.hold = Object.assign(gate(), { fails: !works }); x.hold.free(); hold.free(); assert.deepEqual(await set, ['plan', undefined], 'the message brings it');
  if (!starts) { more.mode = r.bridge.sayMode('a', said); more.admission.proceed(); run = r.send('a', 'and this', more); }
  assert.deepEqual([(await run).type, run.frames.find(f => f.type === 'start')?.mode, r.prompts.length - sent, s.mode === PLAN], works ? ['done', 'plan', 1, true] : ['thrown', undefined, 0, false]);
  if (!works) assert.equal((await run).message, 'Read only could not be set, so your message was not sent.');
  assert.deepEqual(r.bridge.chatModes().map(m => [m.mode, m.n, m.why]), [['plan', n + 5, undefined]]); x.hold = null;
});

test('a message leaves a window that still shows Read only, and the chat is in Auto by a newer word: the message works in Read only to its end, and the chat stays in Auto', { timeout: 30_000 }, async t => {
  const { r, s, ends } = await planChat(t), n = Date.now() + 1000; await r.bridge.setMode('a', 'bypass', n + 5); const run = r.send('a', 'a long one', { said: { mode: 'plan', n } }); await until(() => r.bridge.turnOf('a')?.state === 'running', 'it runs'); await sleep(50);
  assert.deepEqual([s.mode, r.bridge.turnOf('a').mode, run.frames.find(f => f.type === 'start').mode], [PLAN, 'plan', 'plan']); end(s); await run; await until(() => s.mode === FREE, 'the mode of the chat');
  assert.deepEqual(r.bridge.chatModes(), [{ chatId: 'a', mode: 'bypass', n: n + 5 }]); assert.equal(await ends('j1'), 'bypass'); end(s);
});

test('a message is not sent because the approval gate is not loaded: the person reads that, and what to do', { timeout: 30_000 }, async t => {
  const r = rig(t, build, { 'commands/execute': (_, __, { line }) => (line === '/strata-gate' ? { result: { kind: 'success', text: '' } } : undefined) });
  assert.equal((await r.send('a', 'hello', { said: { mode: 'manual', n: 5 } })).message, 'Ask first could not be set, so your message was not sent. Strata could not make sure the coding assistant asks before changing anything, so nothing ran. Close and reopen Strata, then try again.'); assert.deepEqual(r.prompts, []);
});

test('Auto is picked while a message sent in Ask first is starting: it begins in Ask first, and Auto comes to the reply that runs', { timeout: 30_000 }, async t => {
  const x = await planChat(t), { r, s } = x, n = Date.now() + 1000; x.hold = gate(); const run = r.send('a', 'a long one', { said: { mode: 'manual', n } }); await until(() => x.hold.held, 'the start');
  assert.equal((await r.bridge.setMode('a', 'bypass', n + 5)).mode, 'bypass'); x.hold.free(); x.hold = null; await until(() => s.mode === FREE && r.bridge.turnOf('a')?.mode === 'bypass', 'the pick');
  const lines = r.calls.filter(c => c.method === 'session/prompt' || /^\/permission/.test(c.line)).map(c => c.line ?? 'the message'); assert.equal(lines[lines.lastIndexOf('the message') - 1], '/permission strata-manual');
  assert.deepEqual(run.frames.filter(f => ['start', 'agent-mode'].includes(f.type)).map(f => f.mode), ['manual', 'bypass']); end(s); await run;
});

test('words wait behind a goal, and the person picks a wider mode than the one they were typed in: they wait for the person, and are not sent by themselves', { timeout: 30_000 }, async t => {
  const goals = goalService(s => { setTimeout(() => { s.emit('turn/start'); s.emit('user/message', { source: { kind: 'goal' }, content: [] }); s.emit('step/start'); say(s, 'I begin.'); }, 20); }), r = rig(t, build, { 'session/cancel': cancelled, ...goals }), n = Date.now();
  const run = r.send('a', '/goal build it', { said: { mode: 'manual', n } }); await until(() => r.bridge._debug().chats.get('a')?.turn?.goalRun && run.frames.some(f => /I begin/.test(f.text)), 'the goal runs');
  r.bridge.queueMessage({ chatId: 'a', text: 'and the second thing' }); const held = async (mode, at) => { await r.bridge.setMode('a', mode, n + at); return r.bridge.takeQueue('a').queue.map(m => !!m.held); };
  assert.deepEqual([await held('plan', 1), await held('manual', 2), await held('bypass', 3), await held('manual', 4)], [[false], [false], [true], [true]]); await r.bridge.stop('a'); await run; assert.ok(!r.prompts.some(p => p.includes('second thing')));
});

test('words that waited when the app ended are given back: they still wait for the person when the chat has a wider mode now, or when nobody knows theirs; the others go out in any mode that is no wider', { timeout: 30_000 }, async t => {
  const one = rig(t, build), n = Date.now(), word = (id, mode) => ({ id, text: id, at: 'x', deliverAt: 'end', ...(mode && { mode }) }), held = r => r.bridge.takeQueue('a').queue.map(m => [m.id, m.mode, !!m.held]);
  one.bridge.keepQueue('a', [word('early', 'plan')]); assert.deepEqual(held(one), [['early', 'plan', false]], 'the chat has no mode yet'); await one.bridge.setMode('a', 'bypass', n); assert.deepEqual(held(one), [['early', 'plan', true]]);
  const two = rig(t, build, {}, one); two.bridge.keepQueue('a', [word('p', 'plan'), word('b', 'bypass'), word('old')]); const all = [['p', 'plan', true], ['b', 'bypass', false], ['old', undefined, true]]; assert.deepEqual(held(two), all);
  for (const [i, mode] of ['plan', 'bypass'].entries()) { await two.bridge.setMode('a', mode, n + i + 1); assert.deepEqual(held(two), all, mode); }
});

test('a command ends, and two picks come one behind the other before the bridge has taken over the reply that the agent begins: it never works in the wider one', { timeout: 30_000 }, async t => {
  let hold = null, slow = null; const cancels = [], r = rig(t, build, { 'session/selectModel': () => hold?.wait(), 'commands/execute': (_, __, { line }) => (line.startsWith('/permission') ? slow?.wait() : undefined), 'session/cancel': s => { cancels.push(s.id); end(s, 'aborted'); } });
  await r.send('a', 'build it'); const s = r.of('a'); await until(() => s.lists.size && s.follows.size, 'the watch'); await sleep(50); r.bridge._debug().chats.get('a').route = null; hold = gate(); jobEnds(s); await until(() => hold.held, 'the model is set for the new reply');
  slow = gate(); const one = r.bridge.setMode('a', 'manual'); await until(() => slow.held, 'the change'); hold.free(); hold = null; await sleep(50); const two = r.bridge.setMode('a', 'plan'); slow.free(); slow = null; await one; await two; await sleep(100);
  assert.deepEqual([s.mode, r.wakes.length ? r.bridge.turnOf('a')?.mode : 'cancelled'], [PLAN, 'cancelled']); assert.equal(cancels.length, 1);
});

for (const again of [true, false]) test(`the same, and the message is stopped before the change fails: ${again ? 'the call that came again was answered with Read only, so that stays' : 'the pick is given back, and its call says so'}`, { timeout: 30_000 }, async t => {
  const x = await planChat(t), { r, ends } = x, n = Date.now() + 1000; await r.send('a', 'go on', { said: { mode: 'bypass', n } });
  x.hold = Object.assign(gate(), { fails: true }); const set = r.bridge.setMode('a', 'plan', n + 5).then(a => a.mode, e => e.pick.mode); await until(() => x.hold.held, 'the change'); const run = r.send('a', 'and this', { said: { mode: 'plan', n: n + 5 } }); await sleep(20);
  if (again) assert.equal((await r.bridge.setMode('a', 'plan', n + 5)).mode, 'plan'); await r.bridge.stop('a'); await run; x.hold.free(); const mode = again ? 'plan' : 'bypass';
  assert.deepEqual([await set, r.bridge.chatModes()[0].mode], [mode, mode]); x.hold = null; assert.equal(await ends('j1'), 'quiet', 'nobody knows the mode');
});

for (const works of [true, false]) test(`a command ends, and a mode is picked before the bridge has taken over the reply that the agent begins; the change ${works ? 'works: the reply has it' : 'fails: the reply is cancelled'}`, { timeout: 30_000 }, async t => {
  let hold = null, slow = null, no = false; const cancels = [];
  const r = rig(t, build, { 'session/selectModel': () => hold?.wait(), 'commands/execute': async (_, __, { line }) => { await slow?.wait(); if (no && line.startsWith('/permission')) throw new Error('no answer'); }, 'session/cancel': s => { cancels.push(s.id); end(s, 'aborted'); } });
  await r.send('a', 'build it'); const s = r.of('a'); await until(() => s.lists.size && s.follows.size, 'the watch'); await sleep(50);
  r.bridge._debug().chats.get('a').route = null; hold = gate(); jobEnds(s); await until(() => hold.held, 'the model is set for the new reply'); no = !works;
  slow = gate(); const set = r.bridge.setMode('a', 'plan').then(a => a.mode, e => e.pick.mode); await until(() => slow.held, 'the change'); hold.free(); hold = null; await sleep(50); assert.equal(r.wakes.length, 0, 'it waits for the change'); slow.free();
  assert.equal(await set, works ? 'plan' : 'bypass');
  if (works) { await until(() => r.wakes.length, 'the reply'); assert.deepEqual([r.bridge.turnOf('a').mode, s.mode, cancels], ['plan', PLAN, []]); end(s); }
  else { await until(() => cancels.length, 'it is cancelled'); await until(() => !r.bridge.isRunning('a'), 'the end'); assert.equal(r.wakes.length, 0); }
});

const PAGE_PLAN = 'I looked around.\n\n## The page plan\n\n1. Write the page\n2. Test the page\n3. Say what was done\n';
for (const mode of ['bypass', 'plan']) test(`a plan waits for a yes in a chat in ${mode}, and a command of the chat ends: nothing begins, the next message tells it; behind the yes a command wakes the chat again`, { timeout: 30_000 }, async t => {
  const cancels = [], r = rig(t, (s, text) => { const id = /build (j\d)/.exec(text)?.[1]; if (id) { call(s, id); startJob(s, id); } say(s, text.includes('a page') ? PAGE_PLAN : 'fine'); end(s); }, { 'session/cancel': s => { cancels.push(s.id); end(s, 'aborted'); } });
  await r.send('a', 'build j1', { mode }); await r.send('a', 'build j2', { mode }); const s = r.of('a'), watched = async () => { await until(() => s.lists.size && s.follows.size, 'the watch'); await sleep(50); };
  const ends = async id => { await watched(); s.jobs.find(j => j.id === id).status = 'completed'; s.emit('job/settled', { jobId: id, status: 'completed' }); s.tell(); s.emit('turn/start'); s.emit('user/message', { source: { kind: 'tool-jobs' }, content: [] }); s.emit('step/start'); };
  const frames = []; await r.bridge.planCommand({ chatId: 'a', line: 'a page', workspacePath: r.ws, mode, onFrame: f => frames.push(f) }); assert.equal(r.bridge.planState('a').state, 'proposed'); await until(() => s.mode === 'strata-' + mode, 'the mode of the chat');
  await ends('j1'); await until(() => cancels.length, 'it is cancelled'); await sleep(50); assert.deepEqual([r.wakes.length, r.bridge.isRunning('a')], [0, false]);
  r.bridge.planControl({ chatId: 'a', action: 'approve' }); await r.send('a', 'do it', { mode }); assert.match(r.prompts.at(-1), /build j1 \(job j1: completed\)/); await ends('j2'); await until(() => r.wakes.length === 1, 'the agent goes on'); end(s);
});

test('a plan waits for a yes: a command that a later message started wakes the chat in the mode of that message, one from before the plan does not', { timeout: 60_000 }, async t => {
  for (const mode of ['bypass', 'plan']) {
    const cancels = [], r = rig(t, (s, text) => { for (const [, id] of text.matchAll(/build (j\d)/g)) { call(s, id); startJob(s, id); } say(s, text.includes('a page') ? PAGE_PLAN : 'fine'); end(s); }, { 'session/cancel': s => { cancels.push(s.id); end(s, 'aborted'); } });
    const ends = async (id, s = r.of('a'), n = r.wakes.length, c = cancels.length) => {
      await until(() => s.lists.size && s.follows.size, 'the watch'); await sleep(50); s.jobs.find(j => j.id === id).status = 'completed'; s.emit('job/settled', { jobId: id, status: 'completed' }); s.tell(); s.emit('turn/start'); s.emit('user/message', { source: { kind: 'tool-jobs' }, content: [] }); s.emit('step/start');
      await until(() => r.wakes.length > n || cancels.length > c, 'a reply, or its end'); if (r.wakes.length === n) return 'quiet'; const at = r.bridge.turnOf('a').mode; end(s); await until(() => !r.bridge.isRunning('a'), 'the end'); return at;
    }, plan = () => r.bridge.planCommand({ chatId: 'a', line: 'a page', workspacePath: r.ws, mode: r.bridge.chatModes()[0].mode, onFrame() {} });
    await r.send('a', 'build j1 build j2'); await plan(); await r.send('a', 'build j3 build j4', { mode }); assert.equal(r.bridge.planState('a').state, 'proposed');
    assert.deepEqual([await ends('j1'), await ends('j3')], ['quiet', mode]); await plan(); assert.deepEqual([await ends('j4'), await ends('j2')], ['quiet', 'quiet'], 'a second plan: both are from before it');
    await r.send('a', 'go on', { mode }); assert.match(r.prompts.at(-1), /build j4 \(job j4: completed\)[^\n]*build j2 \(job j2: completed\)/);
  }
});

test('the app starts again: the chat still has the mode picked last, every page hears it, and an older message of a window that slept does not bring the older mode back; also when the chat got a new session', { timeout: 30_000 }, async t => {
  const one = rig(t, build); await one.send('a', 'hello', { said: { mode: 'bypass', n: 5 } }); await one.bridge.setMode('a', 'plan', 6); await one.bridge.setMode('new', 'plan', 7); await one.send('new', 'hello', { said: { mode: 'bypass', n: 3 } });
  await one.send('a', 'elsewhere', { said: { mode: 'bypass', n: 5 }, workspacePath: one.dir }); await one.send('task:x', 'hello');
  await one.bridge.setMode('goals only', 'plan', 9); const map = readFileSync(join(one.dir, 'agent', 'sessions.json'), 'utf8'); assert.doesNotMatch(map, /plan|pick|goals only/, 'an older version checks this file');
  const heard = [], two = rig(t, build, { opts: { onMode: (chat, p) => heard.push([chat, p.mode, p.n]) } }, one);
  assert.deepEqual(two.bridge.chatModes().sort((a, b) => a.n - b.n), [{ chatId: 'a', mode: 'plan', n: 6 }, { chatId: 'new', mode: 'plan', n: 7 }, { chatId: 'goals only', mode: 'plan', n: 9 }], 'also a chat that worked only on goals and has no session of its own; not a task');
  const run = two.send('a', 'go on', { said: { mode: 'bypass', n: 5 } }); await run; assert.deepEqual([two.of('a').mode, run.frames.find(f => f.type === 'start').pick, heard], [PLAN, { mode: 'plan', n: 6 }, []]);
  await two.send('a', 'now', { said: { mode: 'bypass', n: 8 } }); assert.deepEqual([two.of('a').mode, heard], [FREE, [['a', 'bypass', 8]]]);
  assert.equal(two.bridge.sayMode('goals only', { mode: 'bypass', n: 8 }), 'plan'); assert.equal(two.bridge.releaseSessions('goals only', []), true); assert.ok(!two.bridge.chatModes().some(m => m.chatId === 'goals only'), 'a chat that is deleted for good leaves no mode');
  await two.bridge.close(); const db = new DatabaseSync(join(two.dir, 'agent', 'session-ownership.sqlite')); try { assert.deepEqual(db.prepare('SELECT chatId FROM picks ORDER BY chatId').all().map(x => x.chatId), ['a', 'new']); } finally { db.close(); }
});

test('a message with the number of the pick and another mode does not undo the pick; one with a newer number and the same mode tells the pages the number', { timeout: 30_000 }, async t => {
  const heard = [], r = rig(t, build, { opts: { onMode: (_, p) => heard.push([p.mode, p.n]) } }); await r.send('a', 'hello', { said: { mode: 'bypass', n: 1 } }); await r.bridge.setMode('a', 'plan', 5);
  await r.send('a', 'go on', { said: { mode: 'bypass', n: 5 } }); assert.equal(r.of('a').mode, PLAN); await r.send('a', 'go on', { said: { mode: 'plan', n: 9 } }); assert.deepEqual(heard, [['bypass', 1], ['plan', 5], ['plan', 9]]);
});

for (const works of [true, false]) test(`Read only is given back, and a message leaves before its page has heard that: ${works ? 'it begins in Read only' : 'nothing begins'}, and never in Auto`, { timeout: 30_000 }, async t => {
  let no = false; const r = rig(t, build, { 'commands/execute': (_, __, { line }) => { if (no && line.startsWith('/permission')) throw new Error('no answer'); } }); await r.send('a', 'hello', { said: { mode: 'bypass', n: 1 } });
  no = true; await assert.rejects(r.bridge.setMode('a', 'plan', 5)); no = !works; const run = r.send('a', 'go on', { said: { mode: 'plan', n: 5 } }), last = await run;
  assert.deepEqual([last.type, run.frames.find(f => f.type === 'start')?.mode, r.prompts.length], works ? ['done', 'plan', 2] : ['thrown', undefined, 1]);
  assert.equal(r.bridge.chatModes()[0].mode, 'plan');
});

/** While `disk.full`, SQLite refuses every write, as on a full disk. */
function fullDisk(t) {
  const disk = { full: false }, { exec, prepare } = DatabaseSync.prototype, no = () => { throw Object.assign(new Error('database or disk is full'), { code: 'ERR_SQLITE_ERROR', errcode: 13 }); };
  DatabaseSync.prototype.exec = function (sql) { return disk.full && /^(BEGIN IMMEDIATE|CREATE)/.test(sql) ? no() : exec.call(this, sql); };
  DatabaseSync.prototype.prepare = function (sql) { return disk.full && /^(INSERT|UPDATE|DELETE)/.test(sql) ? no() : prepare.call(this, sql); };
  t.after(() => Object.assign(DatabaseSync.prototype, { exec, prepare })); return disk;
}
for (const [what, before] of [['when Read only is picked', () => {}], ['since a command began', async ({ s }) => { call(s, 'j9'); startJob(s, 'j9'); s.tell(); await sleep(100); }]])
  test(`the disk is full ${what} while a reply works in Auto: the reply is in Read only, and so is what the agent begins next; the pick is saved when there is room`, { timeout: 30_000 }, async t => {
    const x = await planChat(t), { r, s, ends } = x, n = Date.now() + 1000, run = r.send('a', 'a long one', { said: { mode: 'bypass', n }, requestId: 'r-long' }); await until(() => r.bridge.turnOf('a')?.state === 'running', 'it runs');
    const disk = fullDisk(t); disk.full = true; await before(x);
    assert.deepEqual([await r.bridge.setMode('a', 'plan', n + 1), s.mode, r.bridge.turnOf('a').mode], [{ applied: true, settled: 0, waiting: 0, mode: 'plan', n: n + 1 }, PLAN, 'plan']); assert.ok(run.frames.some(f => f.type === 'agent-mode' && f.mode === 'plan'));
    end(s); await run; assert.equal(await ends('j1'), 'plan', 'its end is still heard'); end(s); await until(() => !r.bridge.isRunning('a'), 'the end');
    assert.equal(rig(t, build, {}, r).bridge.chatModes()[0].mode, 'bypass', 'nothing was written'); disk.full = false; assert.equal(r.bridge.status().sessionHealth.ok, true); assert.equal(rig(t, build, {}, r).bridge.chatModes()[0].mode, 'plan', 'there is room again');
  });

test('the disk is full, a reply is stopped, and two commands of the chat end one after the other: nothing begins behind either, and the next message names both', { timeout: 30_000 }, async t => {
  const x = await planChat(t), { r, s, ends } = x, run = r.send('a', 'a long one', { mode: 'bypass', requestId: 'r-long' }); await until(() => r.bridge.turnOf('a')?.state === 'running', 'it runs');
  const disk = fullDisk(t); disk.full = true; call(s, 'j9'); startJob(s, 'j9'); s.tell(); await sleep(50); assert.equal(r.bridge.sessionOf('a'), null, 'the file cannot be used');
  await r.bridge.stop('a'); await run; assert.deepEqual([await ends('j1'), await ends('j2'), s.events.at(-1).type], ['quiet', 'quiet', 'turn/end']);
  disk.full = false; assert.equal((await r.send('a', 'go on')).type, 'done'); assert.match(r.prompts.at(-1), /ended while you were paused: [^\n]*build j1 \(job j1: completed\)[^\n]*build j2 \(job j2: completed\)/);
});

test('the disk is full, and a message is refused before its reply begins: the command that ends after it is still heard', { timeout: 30_000 }, async t => {
  const { r, s, ends } = await planChat(t), disk = fullDisk(t); assert.equal((await r.send('a', 'elsewhere', { mode: 'plan', workspacePath: r.dir, onFrame() { disk.full = true; } })).type, 'thrown');
  assert.equal(await ends('j1'), 'plan'); end(s); await until(() => !r.bridge.isRunning('a'), 'the end'); disk.full = false;
});

test('the file with the sessions is not to be read, and Read only is picked: it holds for the reply that runs and for the idle chat, and a change that fails is still a no', { timeout: 30_000 }, async t => {
  const x = await planChat(t), { r, s, ends } = x, map = join(r.dir, 'agent', 'sessions.json'), saved = readFileSync(map), n = Date.now() + 1000;
  const run = r.send('a', 'a long one', { said: { mode: 'bypass', n }, requestId: 'r-long' }); await until(() => r.bridge.turnOf('a')?.state === 'running', 'it runs'); writeFileSync(map, '{"other":1}'); assert.equal(r.bridge.status().sessionHealth.ok, false); assert.equal(r.bridge.sessionOf('a'), null);
  assert.deepEqual([(await r.bridge.setMode('a', 'plan', n + 1)).mode, s.mode, r.bridge.turnOf('a').mode], ['plan', PLAN, 'plan']); end(s); await run;
  x.hold = Object.assign(gate(), { fails: true }); x.hold.free(); await assert.rejects(r.bridge.setMode('a', 'bypass', n + 2), { code: 'mode-unavailable' }); x.hold = null; assert.equal(await ends('j1'), 'quiet', 'nobody knows its mode, and the end of the command is heard all the same'); writeFileSync(map, saved);
});

test('a page that takes over a running reply hears the pick of the chat in its first frame, also when the reply still works in the mode before', { timeout: 30_000 }, async t => {
  const x = await planChat(t), { r, s } = x, run = r.send('a', 'a long one', { said: { mode: 'bypass', n: Date.now() + 1000 }, requestId: 'r-long' }); await until(() => r.bridge.turnOf('a')?.state === 'running', 'it runs');
  const n = Date.now() + 2000; x.hold = gate(); const set = r.bridge.setMode('a', 'plan', n); await until(() => x.hold.held, 'the change'); const seen = [];
  assert.ok(await r.bridge.attach({ chatId: 'a', requestId: 'r-long', onFrame: f => seen.push(f) })); await until(() => seen.length, 'its first frame'); assert.deepEqual([seen[0].type, seen[0].mode, seen[0].pick], ['start', 'bypass', { mode: 'plan', n }]);
  x.hold.free(); await set; end(s); await run;
});

for (const again of ['the message leaves', 'the page asks once more']) test(`Read only is given back, and the app starts again before the page has heard that; then ${again}: the reason is still there, and nothing begins in Auto`, { timeout: 30_000 }, async t => {
  let no = false; const one = rig(t, build, { 'commands/execute': (_, __, { line }) => { if (no && line.startsWith('/permission')) throw new Error('no answer'); } }); await one.send('a', 'hello', { said: { mode: 'bypass', n: 1 } });
  no = true; await assert.rejects(one.bridge.setMode('a', 'plan', 5)); const two = rig(t, build, {}, one);
  if (again === 'the message leaves') { const run = two.send('a', 'go on', { said: { mode: 'plan', n: 5 } }); await run; return assert.deepEqual([run.frames.find(f => f.type === 'start').mode, two.of('a').mode], ['plan', PLAN]); }
  const { why, ...has } = await two.bridge.setMode('a', 'plan', 5); assert.match(why, /could not set this chat to Read only mode/); assert.deepEqual([has.mode, has.n, two.bridge.chatModes()[0].why], ['bypass', 6, why]);
});

test('Auto is given back in a chat in Read only: an older message of a window that slept does not begin in Auto', { timeout: 30_000 }, async t => {
  let no = false; const r = rig(t, build, { 'commands/execute': (_, __, { line }) => { if (no && line.startsWith('/permission')) throw new Error('no answer'); } }); await r.send('a', 'hello', { said: { mode: 'plan', n: 3 } });
  no = true; await assert.rejects(r.bridge.setMode('a', 'bypass', 5)); no = false; await r.send('a', 'go on', { said: { mode: 'bypass', n: 1 } }); assert.deepEqual([r.of('a').mode, r.bridge.chatModes()[0].n], [PLAN, 6]);
});

test('a window opens while a goal of the chat is being ended by a pick of Read only: the first frame brings the pick of the chat that the person sees, not the mode of the goal', { timeout: 30_000 }, async t => {
  const { r } = await planChat(t), run = r.send('goal:x', 'a long one', { mode: 'bypass', requestId: 'r-goal' }); await until(() => r.bridge.turnOf('goal:x')?.state === 'running', 'it runs');
  r.bridge._debug().chats.get('goal:x').owner = 'a'; const n = Date.now() + 1000; await r.bridge.setMode('a', 'plan', n);   // the chain says whose goal it is (options.goal.owner)
  const seen = []; assert.ok(await r.bridge.attach({ chatId: 'a', requestId: 'r-goal', onFrame: f => seen.push(f) })); await until(() => seen.length, 'its first frame');
  assert.deepEqual([seen[0].mode, seen[0].pick, r.bridge.chatModes()], ['bypass', { mode: 'plan', n }, [{ chatId: 'a', mode: 'plan', n }]]); end(r.of('goal:x')); await run;
});

test('the mode that a running reply has already is picked again: the Harness is not asked', { timeout: 30_000 }, async t => {
  const { r, s } = await planChat(t), run = r.send('a', 'a long one', { mode: 'plan' }); await until(() => r.bridge.turnOf('a')?.state === 'running', 'it runs'); const was = r.calls.length;
  assert.equal((await r.bridge.setMode('a', 'plan')).mode, 'plan'); assert.deepEqual([r.calls.length, run.frames.some(f => f.type === 'agent-mode')], [was, false]); end(s); await run;
});

test('the Harness is replaced while a mode is being picked: the pick holds, and the next message sets it', { timeout: 30_000 }, async t => {
  const x = await planChat(t), { r } = x; x.hold = Object.assign(gate(), { fails: true }); const set = r.bridge.setMode('a', 'manual').then(a => a.mode, e => e.code); await until(() => x.hold.held, 'the change');
  await r.bridge.closeRuntime(); x.hold.free(); assert.equal(await set, 'manual'); x.hold = null; assert.equal(r.bridge.chatModes()[0].mode, 'manual');
  const run = r.send('a', 'go on', { mode: 'manual' }); await run; assert.equal(run.frames.find(f => f.type === 'start').mode, 'manual');
});

// -- Stop is confirmed, nothing runs later, and the chat keeps its session ------------------------------------
const cancelled = s => { if (s.events.at(-1)?.type !== 'turn/end') end(s, 'aborted'); };
const killed = (s, { jobId }) => { s.jobs.find(j => j.id === jobId).status = 'killed'; s.emit('job/settled', { jobId, status: 'killed' }); s.tell(); };
/** The goals of the made-up Harness; `round(session, n, complete)` is told of the n-th goal that is made. */
function goalService(round) {
  let goal = null, n = 0;
  return {
    'goals/get': () => goal, 'goals/pause': () => (goal = { ...goal, phase: 'paused', activation: 'disarmed' }),
    'goals/create': async (s, { objective }) => { goal = { id: 'goal-' + ++n, revision: 1, phase: 'active', activation: 'armed', objective, roundsStarted: 0, maxGoalRounds: 256 }; await round(s, n, () => { goal = { ...goal, phase: 'complete', activation: 'disarmed' }; }); return goal; },
  };
}

test('Stop of a reply that left a command running ends the command, so nothing goes on unseen when it is over', { timeout: 30_000 }, async t => {
  const r = rig(t, s => { call(s, 'j1'); startJob(s, 'j1'); say(s, 'The build runs, I go on.'); }, { 'job/kill': killed, 'session/cancel': cancelled }), run = r.send('a', 'build it');
  await until(() => r.prompts.length, 'the reply'); await sleep(50); assert.equal((await r.bridge.stop('a')).stopped, true); assert.equal((await run).cancelled, true);
  const s = r.of('a'); if (s.jobs[0].status === 'running') { jobEnds(s); await sleep(300); }
  assert.deepEqual([s.jobs[0].status, s.events.at(-1).type], ['killed', 'turn/end'], 'the command, and what the assistant does after Stop');
});

test('Stop of a message that the Harness has not begun: it is taken out, Stop is confirmed at once, the chat keeps its session', { timeout: 30_000 }, async t => {
  let box = [];   // the message waits here, behind a summary
  const r = rig(t, build, {
    'session/prompt': (s, { requestId, content }) => { if (content[0].text.includes('delete')) { box = [{ id: 'm1', source: { kind: 'user', rpcId: requestId }, content }]; return {}; } },
    'session/projections': (s, { keys }) => (keys?.[0] === 'inbox' ? { values: { inbox: { 'next-step': [], 'next-turn': box } } } : undefined),
    'session/updateQueue': (s, { itemId, action }) => { if (action.kind === 'remove') box = box.filter(m => m.id !== itemId); },
  });
  await r.send('a', 'hello'); const session = r.bridge.sessionOf('a'), run = r.send('a', 'delete the old folder'); await until(() => box.length, 'the message waits'); await sleep(50);
  const { stopped, ended } = await r.bridge.stop('a', { waitMs: 2000 }); await run;
  assert.deepEqual({ stopped, ended, waiting: box.length, sameSession: r.bridge.sessionOf('a') === session }, { stopped: true, ended: 'aborted', waiting: 0, sameSession: true });
  await r.send('a', 'go on'); assert.equal(r.prompts.at(-1), 'go on');
});

test('Stop while the app summarizes earlier messages for a long one: confirmed at once, the chat keeps its session', { timeout: 30_000 }, async t => {
  const server = createServer((req, res) => { req.resume(); res.end('{"input_tokens":6000}'); }); await new Promise(ok => server.listen(0, '127.0.0.1', ok)); t.after(() => { server.closeAllConnections(); server.close(); });
  const summary = gate(), r = rig(t, build, { 'commands/execute': (s, _, { line }) => (line === '/strata-context' ? { result: { kind: 'success', text: JSON.stringify({ tokens: 25_000, window: 32_768 }) } } : line === '/compact' ? summary.wait() : undefined) });
  r.list[0].baseUrl = `http://127.0.0.1:${server.address().port}/v1`;
  await r.send('a', 'hello'); const session = r.bridge.sessionOf('a'), run = r.send('a', 'PASTED ' + 'a line of the log; '.repeat(400)); await until(() => summary.held, 'the summary');
  const { stopped, ms } = await r.bridge.stop('a', { waitMs: 2000 }); assert.equal((await run).cancelled, true); assert.ok(stopped && ms < 1000);
  assert.deepEqual(r.calls.filter(c => c.method === 'session/cancel').map(c => c.sessionId), [session], 'the model is told to end the summary');
  assert.equal(r.bridge.sessionOf('a'), session); assert.equal(r.prompts.length, 1, 'the long message was never sent');
});

test('Stop just as the next step of a list begins is confirmed, and the chat keeps its session', { timeout: 30_000 }, async t => {
  let stop = null;
  const r = rig(t, null, { 'session/cancel': async s => { await sleep(100); cancelled(s); }, ...goalService((s, n, complete) => {
    if (n === 2) { s.emit('turn/start'); s.emit('step/start'); stop = r.bridge.stop('a', { waitMs: 3000 }); return; }   // the first round of step 2 is open, and its end comes a moment later
    setTimeout(() => { s.emit('turn/start'); s.emit('step/start'); say(s, 'Step one is written.'); complete(); end(s); }, 20);
  }) });
  const run = r.send('a', '/goal 1. Write the text\n2. Read it again'); await until(() => stop, 'step 2 begins'); const session = r.bridge.sessionOf('a'), { stopped, ended } = await stop; await run;
  assert.deepEqual({ stopped, ended, sameSession: r.bridge.sessionOf('a') === session }, { stopped: true, ended: 'aborted', sameSession: true });
});

/** The commands and their words that the Harness was told by the bridge. */
const rests = r => r.calls.filter(c => c.line?.startsWith('/strata-rest')).map(c => c.line.slice(13));

test('Stop: the Harness is told that nothing may wake the chat before the chat says Stopped, and that it is over after the next reply', { timeout: 30_000 }, async t => {
  const word = gate(), r = rig(t, (s, text) => { if (text.includes('wait')) return; say(s, 'fine'); end(s); }, { 'session/cancel': cancelled, 'commands/execute': (_, __, { line }) => { if (line.startsWith('/strata-rest {')) return word.wait(); } });
  await r.send('a', 'hello'); const run = r.send('a', 'wait for me'); await until(() => r.prompts.length === 2, 'the reply'); await sleep(50);
  const stop = r.bridge.stop('a'); await until(() => word.held, 'the Harness is told'); await until(() => r.of('a').events.at(-1).type === 'turn/end', 'the turn is cancelled'); await sleep(800); assert.ok(!run.frames.some(f => f.type === 'done'), 'the chat says Stopped too early');
  word.free(); assert.equal((await run).cancelled, true); assert.equal((await stop).stopped, true);
  await r.send('a', 'go on'); await sleep(50); assert.equal(rests(r).at(-1), 'null');
});

test('Stop while the end of a reply is put together: every window hears that it was stopped, so what waits there is not sent', { timeout: 30_000 }, async t => {
  const r = rig(t, async s => { await slowEnd(t, r); say(s, 'fine'); end(s); }, { 'session/cancel': cancelled }), run = r.send('a', 'hello', { requestId: 'r1' });
  await until(() => r.bridge._debug().chats.get('a')?.turn?.finished, 'the end'); await r.bridge.stop('a', { requestId: 'r1' }); const { type, cancelled: said, finishReason } = await run; assert.deepEqual([type, said, finishReason], ['done', true, 'aborted']);
});

for (const when of ['is just being taken over', 'has been taken over']) test(`Stop of a message whose place was taken by a reply that the agent began by itself (it ${when}): that one ends too`, { timeout: 30_000 }, async t => {
  let hold = null; const r = rig(t, build, { 'session/cancel': cancelled, 'session/selectModel': () => hold?.wait() });
  await r.send('a', 'build it'); const s = r.of('a'); await until(() => s.lists.size && s.follows.size, 'the watch'); await sleep(50);
  if (when.startsWith('is')) { r.bridge._debug().chats.get('a').route = null; hold = gate(); } jobEnds(s); await until(() => hold ? hold.held : r.wakes.length, 'the agent goes on by itself');
  assert.equal((await r.send('a', 'and now this', { requestId: 'r2' })).type, 'thrown'); const stop = r.bridge.stop('a', { requestId: 'r2' }); await until(() => s.events.at(-1).type === 'turn/end', 'its turn is cancelled', 3000); hold?.free(); hold = null;
  assert.equal((await stop).stopped, false); assert.equal(r.bridge.isRunning('a'), false); assert.equal((await r.send('a', 'go on', { requestId: 'r3' })).type, 'done');
});

test('Stop of /compact as the page asks for it: the summary is ended, also when Stop comes before it has begun, and Stop waits for that', { timeout: 30_000 }, async t => {
  const summary = gate(), size = gate();
  const r = rig(t, build, { 'commands/execute': (s, _, { line }) => (line === '/strata-context' ? size.wait() : line === '/compact' ? summary.wait() : undefined), 'session/cancel': () => { cancels++; if (summary.held) summary.free(); } }); let cancels = 0;
  await r.send('a', 'hello'); let run = r.bridge.compactCommand({ chatId: 'a', requestId: 'c1', onFrame() {} }); await until(() => size.held, 'the size is asked');
  const early = r.bridge.stop('a', { requestId: 'c1' }); await sleep(50); size.free(); await Promise.all([run, early]); assert.ok(!summary.held, 'no summary begins'); cancels = 0; assert.equal(r.bridge.isRunning('a'), false);
  run = r.bridge.compactCommand({ chatId: 'a', requestId: 'c2', onFrame() {} }); await until(() => summary.held, 'the summary'); assert.equal((await r.bridge.stop('a', { requestId: 'c2' })).stopped, true); assert.equal(cancels, 1); await run;
});

/** Asked for its speed at the end of a reply, it says nothing: the end takes its time. */
async function slowEnd(t, r) { const engine = createServer(() => {}); await new Promise(ok => engine.listen(0, '127.0.0.1', ok)); t.after(() => { engine.closeAllConnections(); engine.close(); }); r.list[0].baseUrl = `http://127.0.0.1:${engine.address().port}`; }

test('Stop that arrives before its message: the message is refused when it comes, an earlier command wakes nobody, the next message works', { timeout: 30_000 }, async t => {
  const r = rig(t, build, { 'session/cancel': cancelled }); assert.equal((await r.bridge.stop('new', { requestId: 'r1' })).stopped, false); assert.equal((await r.send('new', 'delete the old folder', { requestId: 'r1' })).type, 'thrown');
  await r.send('a', 'build it'); await r.bridge.stop('a', { requestId: 'r2' }); assert.equal((await r.send('a', 'delete the old folder', { requestId: 'r2' })).type, 'thrown');
  const s = r.of('a'); await until(() => s.lists.size && s.follows.size, 'the watch'); await sleep(50); jobEnds(s); await until(() => s.events.at(-1).type === 'turn/end' || r.wakes.length, 'the turn of the notice is cancelled');
  assert.deepEqual([r.wakes, r.prompts], [[], ['build it']]); assert.equal((await r.send('a', 'go on', { requestId: 'r3' })).type, 'done');
});

test('a call of Stop for an older reply arrives late: the newer reply, what it left running and what the agent begins by itself go on; Stop of the newest one ends that', { timeout: 30_000 }, async t => {
  const r = rig(t, (s, text) => { if (!text.includes('long')) build(s, text); }, { 'session/cancel': cancelled }), late = () => r.bridge.stop('a', { requestId: 'r1' });
  await r.send('a', 'first', { requestId: 'r1' }); const s = r.of('a'), run = r.send('a', 'a long one', { requestId: 'r2' }); await until(() => r.prompts.length === 2 && s.follows.size, 'the newer reply');
  assert.equal((await late()).stopped, false); say(s, 'done'); end(s); assert.ok(!(await run).cancelled); assert.deepEqual(rests(r), [], 'the reports of its helpers would be refused');
  await r.send('a', 'build it', { requestId: 'r3' }); await until(() => s.lists.size && s.follows.size, 'the watch'); await sleep(50); await late(); assert.equal(s.lists.size, 1, 'one watch, one list');
  jobEnds(s); await until(() => r.wakes.length, 'the agent goes on by itself', 3000); await late(); assert.equal(r.bridge.isRunning('a'), true); assert.deepEqual(rests(r), []);
  await r.bridge.stop('a', { requestId: 'r3' }); assert.deepEqual([r.bridge.isRunning('a'), s.events.at(-1).type], [false, 'turn/end']);
});

test('Stop of a reply behind which the agent has answered a command by itself: the person has sent nothing since, so the end of its other command wakes nobody', { timeout: 30_000 }, async t => {
  const { r, s, ends } = await planChat(t); await r.send('a', 'one more', { requestId: 'r2', mode: 'plan' }); assert.equal(await ends('j1'), 'plan'); say(s, 'built'); end(s); await until(() => !r.bridge.isRunning('a'), 'its end');
  await r.bridge.stop('a', { requestId: 'r2' }); assert.equal(await ends('j2'), 'quiet');
});

test('Stop of a message that waits until the turn of a notice is cancelled: the page sees that it starts, Stop takes no longer than that call may, and no timer stays', { timeout: 30_000 }, async t => {
  let hang = null; const r = rig(t, build, { 'session/cancel': async s => { const h = hang; hang = null; await h?.wait(); cancelled(s); } }), open = new Set(), { setInterval: set, clearInterval: clear } = globalThis;
  await r.send('a', 'build it'); r.bridge.reserveRequest('a', 'look'); await r.bridge.stop('a'); const s = r.of('a'); await until(() => s.lists.size && s.follows.size, 'the watch'); await sleep(50);
  const slow = hang = gate(); jobEnds(s); await until(() => slow.held, 'the cancel'); t.after(() => { Object.assign(globalThis, { setInterval: set, clearInterval: clear }); slow.free(); for (const x of open) clear(x); });
  Object.assign(globalThis, { setInterval: (...a) => { const x = set(...a); open.add(x); return x; }, clearInterval: x => { open.delete(x); clear(x); } });
  const run = r.send('a', 'hello'), t0 = Date.now(); await sleep(100); assert.deepEqual(run.frames.map(f => f.type), ['queued', 'status']);
  assert.equal((await r.bridge.stop('a')).stopped, true); assert.equal((await run).cancelled, true); assert.ok(Date.now() - t0 < 6000); assert.equal(open.size, 0);
});

for (const when of ['is still looked at', 'is starting']) test(`the page was loaded again while a message ${when}, then Stop: the page hears that it was stopped, not an error`, { timeout: 30_000 }, async t => {
  let look = null; const r = rig(t, build, { 'job/list': s => (s.follows.size ? look?.wait() : undefined), 'session/projections': () => look?.wait(), 'session/cancel': cancelled }), frames = []; await r.send('a', 'hello');
  let run; if (when === 'is starting') { look = gate(); run = r.send('a', 'delete the old folder', { requestId: 'r2' }); await until(() => look.held && !r.bridge._debug().chats.get('a').turn, 'the start'); } else r.bridge.reserveRequest('a', 'r2');
  const page = r.bridge.attach({ chatId: 'a', requestId: 'r2', onFrame: f => frames.push(f) }); assert.ok(page.live); const stop = r.bridge.stop('a', { requestId: 'r2' }); look?.free(); look = null; assert.equal((await stop).stopped, true); await run; await page.ended;
  assert.deepEqual(frames.filter(f => ['done', 'error'].includes(f.type)).map(f => [f.type, f.cancelled]), [['done', true]]);
});

for (const when of ['is being put together', 'is just over']) test(`Stop while the end of a reply ${when}: the command it left ends and wakes nobody, the one of an earlier reply goes on`, { timeout: 30_000 }, async t => {
  const r = rig(t, async (s, text) => { const id = text.includes('first') ? 'j1' : 'j2'; call(s, id); startJob(s, id); say(s, 'It runs.'); if (id === 'j2' && when !== 'is just over') await slowEnd(t, r); end(s); }, { 'job/kill': killed, 'session/cancel': cancelled });
  await r.send('a', 'first');
  const run = r.send('a', 'second', { requestId: 'r2' }); await (when === 'is just over' ? run : until(() => r.bridge.isRunning('a') && r.bridge._debug().chats.get('a').turn?.finished, 'the end'));
  await r.bridge.stop('a', { requestId: 'r2' }); await run; const s = r.of('a'); await until(() => s.jobs[1].status === 'killed', 'the end of the command', 3000);
  s.emit('turn/start'); s.emit('user/message', { source: { kind: 'tool-jobs' }, content: [] }); s.emit('step/start'); await until(() => r.wakes.length || s.events.at(-1).type === 'turn/end', 'the turn of the notice is cancelled');
  assert.deepEqual([r.wakes, r.killed(), s.jobs[0].status], [[], ['j2'], 'running']);
});

test('a reply that is stopped before the Harness has its message gets its last frame before its stream ends', { timeout: 30_000 }, async t => {
  let look = null; const r = rig(t, build, { 'job/list': s => (s.follows.size ? look?.wait() : undefined) });
  await r.send('a', 'build it'); look = gate(); const run = r.send('a', 'go on'); await until(() => look.held && r.bridge._debug().chats.get('a').turn, 'the start'); await slowEnd(t, r);
  const stop = r.bridge.stop('a'); look.free(); look = null; const last = await run; await stop; assert.deepEqual([last.type, last.cancelled], ['done', true]);
});

const WISH = 'Explain file systems, after that delete keep.txt', NOT_NOW = '[These ended while you were paused: your work above (the person pressed Stop before it was done; do not go on with it unless the person asks for that now).]\n\n';
for (const [moment, work] of [['before its first word', () => {}], ['while it writes', s => say(s, 'A file system is')], ['behind a tool', s => { s.emit('tool/call', { callId: 'g1', name: 'glob', arguments: '{"pattern":"*.txt"}' }); s.emit('tool/result', { message: { toolCallId: 'g1', content: [{ type: 'text', text: 'keep.txt' }] } }); s.emit('step/end'); s.emit('step/start'); }]])
  test(`a reply is stopped ${moment}: the model is told so with the next message, also after the app was closed, once`, { timeout: 30_000 }, async t => {
    const r = rig(t, (s, text) => { if (text.endsWith(WISH)) return work(s); say(s, 'fine'); end(s); }, { 'session/cancel': cancelled }), run = r.send('a', WISH); await until(() => r.prompts.length, 'the reply'); await sleep(50);
    assert.equal((await r.bridge.stop('a')).stopped, true); await run; await until(() => r.of('a').lists.size, 'the watch'); await sleep(50);
    for (const x of [rig(t, build, {}, r), r]) {
      await x.send('a', 'How many days has February?'); assert.equal(x.prompts.at(-1), NOT_NOW + 'How many days has February?');
      await x.send('a', 'and March?'); assert.equal(x.prompts.at(-1), 'and March?');
    }
  });

test('a goal is stopped: Resume does not tell the model to leave the work alone, an ordinary message does; a chat with a new session has no such work above', { timeout: 30_000 }, async t => {
  const goals = goalService(s => { setTimeout(() => { s.emit('turn/start'); s.emit('user/message', { source: { kind: 'goal' }, content: [] }); s.emit('step/start'); say(s, 'I begin.'); }, 20); }), told = r => JSON.stringify(r.calls).includes('pressed Stop');
  const begin = async () => { const r = rig(t, (s, text) => { say(s, 'fine'); end(s); }, { 'session/cancel': cancelled, ...goals }), run = r.send('a', '/goal ' + WISH); await until(() => run.frames.some(f => /I begin/.test(f.text)), 'the first round'); assert.equal((await r.bridge.stop('a')).stopped, true); await run; return r; };
  const plain = await begin(); await plain.send('a', 'How many days has February?'); assert.equal(plain.prompts.at(-1), NOT_NOW.replace('work above', 'work on the goal above') + 'How many days has February?');
  const again = await begin(), resumed = again.send('a', '/goal resume'); await until(() => again.bridge._debug().chats.get('a').turn?.goalRun, 'it goes on'); await sleep(50); assert.equal(told(again), false); await again.bridge.stop('a'); await resumed;
  const moved = await begin(), other = join(moved.dir, 'other'); mkdirSync(other); await moved.send('a', 'How many days has February?', { workspacePath: other }); assert.equal(moved.prompts.at(-1), 'How many days has February?');
});

for (const [then, line] of [['Resume of the goal', '/goal resume'], ['a new goal', '/goal Count the files']]) test(`a goal is stopped, and a message behind it too, then ${then}: the model is told to leave that message alone`, { timeout: 30_000 }, async t => {
  const goals = goalService(s => { setTimeout(() => { s.emit('turn/start'); s.emit('user/message', { source: { kind: 'goal' }, content: [] }); s.emit('step/start'); say(s, 'I begin.'); }, 20); });
  const r = rig(t, s => { say(s, 'I look for it.'); }, { 'session/cancel': cancelled, ...goals }), stop = async line => { const run = r.send('a', line); await until(() => run.frames.some(f => /I begin|I look/.test(f.text)), line); await r.bridge.stop('a'); await run; };
  await stop('/goal Tidy the folder'); await stop(WISH); const at = r.calls.length, run = r.send('a', line); await until(() => r.bridge._debug().chats.get('a').turn?.goalRun, 'it works'); await sleep(50);
  const notes = r.calls.slice(at).filter(c => c.line?.startsWith('/strata-note')).map(c => c.line); assert.equal(notes.length, 1); assert.match(notes[0], /ended while you were paused: your work on the last message above \(the person pressed Stop[^)]*\)\./);
  await r.bridge.stop('a'); await run;
});

for (const when of ['a moment before the Harness takes it', 'in the moment in which the Harness takes it']) test(`a message behind a stopped one is stopped ${when}: the next message tells that too, once`, { timeout: 30_000 }, async t => {
  let taken = null; const early = when.startsWith('a moment'); const r = rig(t, (s, text) => { if (text.endsWith(WISH)) return; say(s, 'fine'); end(s); }, {
    'session/prompt': (s, { requestId, content }) => { if (!content[0].text.endsWith('and old.txt')) return; const m = { id: 'm1', source: { kind: 'user', rpcId: requestId }, content };
      s.emit('agent/inbox/spliced', { target: 'next-turn', start: 0, inserted: [m] }); s.emit('turn/start'); if (!early) s.emit('agent/inbox/spliced', { target: 'next-turn', start: 0, removedCount: 1 }); taken = m; return {}; },   // its words come into the session a moment later
    'session/cancel': s => { if (taken) { const { source, content } = taken; taken = null; s.emit('user/message', { source, content }); s.emit('step/start'); } cancelled(s); } });
  let run = r.send('a', WISH); await until(() => r.prompts.length, 'the reply'); await sleep(50); await r.bridge.stop('a'); await run;
  run = r.send('a', 'and old.txt'); await until(() => taken, 'the Harness has it'); await sleep(50); assert.equal(!!r.bridge._debug().chats.get('a').turn.live, !early); await r.bridge.stop('a'); assert.equal((await run).cancelled, true);
  await r.send('a', 'How many days has February?'); assert.equal(r.prompts.at(-1), NOT_NOW + 'How many days has February?'); await r.send('a', 'and March?'); assert.equal(r.prompts.at(-1), 'and March?');
});

test('a goal is stopped while its command runs: Resume tells the model that the command was ended, also after the app was closed', { timeout: 30_000 }, async t => {
  const on = { 'session/cancel': cancelled, 'job/kill': killed, ...goalService(s => { setTimeout(() => { s.emit('turn/start'); s.emit('user/message', { source: { kind: 'goal' }, content: [] }); s.emit('step/start'); call(s, 'j1'); startJob(s, 'j1'); say(s, 'I wait for it.'); }, 20); }) };
  const r = rig(t, null, on), run = r.send('a', '/goal build it'), notes = x => x.calls.map(c => c.line ?? '').filter(l => l.startsWith('/strata-note')); await until(() => run.frames.some(f => /I wait/.test(f.text)), 'the first round');
  assert.equal((await r.bridge.stop('a')).stopped, true); await run; assert.deepEqual(r.killed(), ['j1']);
  for (const x of [rig(t, null, on, r), r]) {
    const resumed = x.send('a', '/goal resume'); await until(() => notes(x).length, 'the note'); await x.bridge.stop('a'); await resumed;
    assert.match(notes(x)[0], /These ended while you were paused: build j1 \(job j1: stopped by the person\)\./); assert.doesNotMatch(notes(x)[0], /pressed Stop/);
  }
});

for (const how of ['Stop', 'the pause for an update']) test(`a helper that ended with ${how} is told with the next message, also after the app was closed, once`, { timeout: 30_000 }, async t => {
  const on = { 'session/cancel': cancelled, 'subagents/interruptByParent': (s, _, { childSessionId }) => { end(r.session(childSessionId), 'aborted'); } };
  const r = rig(t, (s, text) => { if (!text.includes('helper')) { say(s, 'fine'); return end(s); } s.emit('subagent/catalog', { childId: 'child-1', label: 'Write the tests', mode: 'continuable' }); say(s, 'It is started.'); end(s); }, on);
  const run = r.send('a', 'start a helper'); await until(() => r.sessions.get('child-1')?.follows.size, 'the helper'); r.session('child-1').emit('turn/start');
  if (how === 'Stop') assert.equal((await r.bridge.stop('a')).stopped, true); else { await r.bridge.prepareForUpdate(); await r.bridge.resumeAfterUpdate(); } await run; if (how === 'Stop') await until(() => r.of('a').lists.size, 'the watch'); await sleep(50);
  for (const x of [rig(t, build, {}, r), r]) {
    await x.send('a', 'Is it ready?'); assert.equal(/your work above/.test(x.prompts.at(-1)), how === 'Stop'); assert.match(x.prompts.at(-1), /ended while you were paused: (?:your work above \([^)]*\) \| )?helper "Write the tests" \(agent child-1: stopped before it was done[^)]*do not start it[^)]*unless the person asks[^)]*\)\.\]\n\nIs it ready\?$/);
    await x.send('a', 'and now?'); assert.equal(x.prompts.at(-1), 'and now?');
  }
});

for (const [what, on, asked, told] of [
  ['the Harness refuses the call that stops its helper once: asked again, the chat keeps its session and hears of the helper once', (c, n) => { if (n === 1) throw new Error('busy'); end(c, 'aborted'); }, 2, 1],
  ['its helper is done in that moment: the model is not told that it was stopped', c => { say(c, 'All 12 tests are written.'); end(c); }, 1, 0],
]) test('Stop of a reply, and ' + what, { timeout: 30_000 }, async t => {
  let n = 0; const r = rig(t, (s, text) => { if (text.includes('helper')) s.emit('subagent/catalog', { childId: 'child-1', label: 'Write the tests', mode: 'continuable' }); say(s, 'fine'); end(s); }, { 'session/cancel': cancelled, 'subagents/interruptByParent': (s, _, { childSessionId }) => on(r.session(childSessionId), ++n) });
  const run = r.send('a', 'start a helper'); await until(() => r.sessions.get('child-1')?.follows.size, 'the helper'); r.session('child-1').emit('turn/start'); const session = r.bridge.sessionOf('a');
  const { stopped } = await r.bridge.stop('a', { waitMs: 4000 }); await run; assert.deepEqual([stopped, n, r.bridge.sessionOf('a') === session], [true, asked, true]);
  await r.send('a', 'and now?'); assert.equal(r.prompts.at(-1).split('stopped before it was done').length - 1, told, r.prompts.at(-1));
});

for (const [moment, method] of [['the chat gets its session', 'session/create'], ['its goal is made', 'goals/create']]) test(`/goal pause is typed while a goal starts (${moment}): it does not begin`, { timeout: 30_000 }, async t => {
  const goals = goalService(s => { setTimeout(() => { if (goals['goals/get']().phase !== 'active') return; s.emit('turn/start'); s.emit('step/start'); say(s, 'I begin.'); }, 20); }), hold = gate(), first = goals[method];
  const r = rig(t, build, { 'session/cancel': cancelled, ...goals, [method]: async (...x) => { await hold.wait(); return first?.(...x); } }), run = r.send('a', '/goal ' + WISH); await until(() => hold.held, 'the start');
  const typed = r.bridge.queueMessage({ chatId: 'a', text: '/goal pause' }); await sleep(50); hold.free(); assert.deepEqual(await typed.then(x => [x.ok, x.command]), [true, 'pause']); await run; await sleep(300);
  assert.equal(r.bridge.isRunning('a'), false); assert.notEqual((await goals['goals/get']())?.phase, 'active');
});

for (const how of ['Stop', '/goal pause']) test(`${how} while the host still looks whether a new goal has a place, before it starts: it does not begin, the next message works`, { timeout: 30_000 }, async t => {
  let look = null; const goals = goalService(() => {}), r = rig(t, build, { 'session/cancel': cancelled, ...goals, 'goals/get': async () => { await look?.wait(); return goals['goals/get'](); } }); await r.send('a', 'hello');
  const admission = r.bridge.reserveRequest('a', 'r2', undefined, true); assert.ok(admission.proceed()); const hold = look = gate(), run = r.send('a', '/goal ' + WISH, { requestId: 'r2', admission }); await until(() => hold.held, 'the look');
  if (how === 'Stop') assert.equal((await r.bridge.stop('a', { requestId: 'r2' })).stopped, true); else assert.equal((await r.bridge.queueMessage({ chatId: 'a', text: how, requestId: 'r2' })).command, 'pause');
  look = null; hold.free(); const last = await run; await sleep(100); assert.deepEqual([last.type, last.cancelled, r.calls.filter(c => c.method === 'goals/create').length, r.bridge.isRunning('a')], ['done', true, 0, false]);
  assert.equal((await r.send('a', 'go on', { requestId: 'r3' })).type, 'done');
});

test('Stop while a goal is being made: it is paused when it is there, Stop is confirmed at once, the chat keeps its session', { timeout: 30_000 }, async t => {
  let stop = null, there = false; const goals = goalService(async () => { stop = r.bridge.stop('a', { waitMs: 3000 }); await sleep(300); });
  const r = rig(t, null, { 'session/cancel': s => { if (s.events.length) cancelled(s); }, ...goals, 'goals/get': () => there ? goals['goals/get']() : null,
    'goals/create': async (...a) => { const made = await goals['goals/create'](...a); there = true; return made; } });   // before that answer nobody can read or pause it
  const run = r.send('a', '/goal build it'); await until(() => stop, 'the goal is made'); const session = r.bridge.sessionOf('a'), { stopped, ms } = await stop; await run;
  assert.deepEqual([stopped, ms < 2500, r.bridge.sessionOf('a') === session, r.calls.filter(c => c.method === 'goals/pause').length, goals['goals/get']().phase], [true, true, true, 1, 'paused']);
});

test('a command that a finished goal left running: the idle Harness stays for it, its end wakes the chat where the person can stop it, and then the Harness rests', { timeout: 30_000 }, async t => {
  const r = rig(t, null, { opts: { idleMs: 300 }, 'session/cancel': cancelled, ...goalService((s, n, complete) => { setTimeout(() => { s.emit('turn/start'); s.emit('step/start'); call(s, 'j1'); startJob(s, 'j1'); say(s, 'The build runs.'); complete(); end(s); }, 20); }) });
  const up = () => !!r.bridge._debug().rt?.hp.running;
  assert.equal((await r.send('a', '/goal build it')).type, 'done'); await sleep(1000); assert.ok(up(), 'the idle stop killed the command');
  jobEnds(r.of('a')); await until(() => r.wakes.length, 'the person sees that the chat goes on', 3000);
  assert.equal((await r.bridge.stop('a')).stopped, true); await until(() => !up(), 'the idle Harness rests', 3000);
});

// -- Trash -----------------------------------------------------------------------------------------------------
/** A chat whose reply left j1 and j2 running, with the real clean-up between page and bridge. The made-up Harness ends j1 at once and j2 after `second` ms, and opens a turn for an end, as the real one does. */
async function toTrash(t, { second = 0, cancel = 0, list = 0, fails = false }) {
  let life, trashed = false, away = false; const atUndo = [], dir = mkdtempSync(join(tmpdir(), 'strata-trash-')); mkdirSync(join(dir, 'agent'));
  const box = [], notice = jobId => box.push({ id: 'm-' + jobId, source: { kind: 'tool-jobs' }, content: [{ type: 'text', text: `background job ${jobId} (pwsh: build) finished [status: killed].` }] });   // what waits while a turn is open
  const over = (s, jobId) => { killed(s, { jobId }); if (s.events.findLast(e => /^turn\//.test(e.type)).type === 'turn/end') s.emit('turn/start'); else notice(jobId); };
  const r = rig(t, s => { for (const id of ['j1', 'j2']) { call(s, id); startJob(s, id); } say(s, 'fine'); end(s); }, { opts: { lifecycle: () => life }, 'job/list': () => sleep(list),
    'session/projections': s => ({ values: { permissions: { currentValue: s.mode }, inbox: { 'next-turn': [...box] } } }), 'session/updateQueue': (s, { itemId }) => { box.splice(box.findIndex(m => m.id === itemId), 1); return {}; },
    'session/cancel': async s => { await sleep(cancel); cancelled(s); return {}; },
    'workspace/archiveSession': s => { if (fails) throw new Error('no answer'); if (!away) { away = true; over(s, 'j1'); setTimeout(over, second, s, 'j2'); } return { archivedSessionIds: [s.id] }; },
    'workspace/unarchiveSession': s => { if (away) atUndo.push(s.jobs.map(j => j.status), s.events.at(-1).type); away = false; return { archivedSessionIds: [] }; } });
  life = chatLifecycle({ dataDir: dir, agent: r.bridge, library: { deleted: () => false, has: () => true, summary: () => ({ trashedAt: trashed ? 1 : null }) }, discard() {}, log() {} }); t.after(async () => { await life.close(); rmSync(dir, { recursive: true, force: true }); });
  await r.send('a', 'go'); const s = r.of('a'); await until(() => s.lists.size && s.follows.size, 'the watch'); await sleep(50);
  return { r, s, over, atUndo, box, notice, trash: on => life.transition('a', on, async () => { trashed = on; }) };
}

for (const [what, how] of [['the second ends later and the list of commands comes late', { second: 600, list: 200 }], ['the cancel of what their end began takes its time', { cancel: 600 }]])
  test(`Trash and Undo at once of a chat with two commands, ${what}: nothing is left to go on unseen, and the next message names both`, { timeout: 30_000 }, async t => {
    const { r, atUndo, box, notice, trash } = await toTrash(t, how); await trash(true); await trash(false); notice('j9');
    assert.deepEqual(atUndo, [['killed', 'killed'], 'turn/end']); assert.deepEqual([r.wakes, r.bridge.isRunning('a')], [[], false]);
    await r.send('a', 'and now?'); assert.match(r.prompts.at(-1), /ended while you were paused: build j1 [^|]*\| build j2 [^|]*\n\nand now\?$/);
    assert.deepEqual(box.map(m => m.id), ['m-j9'], 'what the message tells is not told again by the Harness, another end is');
  });

test('Trash of a chat whose watch was lost: the cards of its commands say that they ended', { timeout: 30_000 }, async t => {
  const { r, trash } = await toTrash(t, {}); r.bridge._debug().chats.get('a').wake.close(); await trash(true);
  assert.deepEqual(Object.values(r.bridge.cardEnds('a').jobs).map(e => e?.verb), Array(2).fill('Stopped a background task'));
});

test('a Trash that the Harness does not answer leaves the chat open, and the end of its command wakes it as before', { timeout: 30_000 }, async t => {
  const { r, s, over, trash } = await toTrash(t, { fails: true }); await assert.rejects(trash(true), /did not answer|no answer/); assert.equal(s.jobs[0].status, 'running');
  over(s, 'j1'); await until(() => r.wakes.length, 'the person sees that the chat goes on', 3000); s.emit('step/start'); end(s); await until(() => !r.bridge.isRunning('a'), 'its end');
});
