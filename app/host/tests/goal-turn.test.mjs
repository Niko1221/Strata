// One session of a goal with a stand-in for the bridge: what comes back, in every combination of "how the turn ended" and "what the Harness knows of the goal".
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { join } from 'node:path';
import { askModel, createGoalRunner, goalChat } from '../server/agent/goal-turn.mjs';
const folder = process.platform === 'win32' ? 'C:\\p' : '/p', stopped = { reason: { kind: 'aborted' } }, DONE = { label: 'look', why: 'seen', code: null, files: ['a'] }, STUCK = { label: null, code: 'stuck', note: 'the key', files: [], progress: false };
async function play({ out = {}, outcome = null, paused = false, result = null, throws = null, close = null, during = () => {}, goal: more = {} } = {}) {
  const L = { closed: 0, sent: null, steps: [], logs: [] }, goal = { id: 'g', text: 'do it', tries: [{}], part: 1, used: 0, steps: 0, files: [], result: null, ...more };
  const agent = { status: () => ({ paused }), stop: async id => { L.stopped = id; }, endGoal: async () => { L.closed++; if (close) throw close; }, goalOutcome: async () => { if (outcome === 'dead') throw new Error('gone'); return outcome; },
    runTurn: async o => { L.sent = o; if (throws) throw throws; during(o.goal, goal); if (result) goal.result = result; return { mode: 'bypass', requestId: 'r', ended: Promise.resolve(out), taken: false }; } };
  const runner = createGoalRunner({ agent, log: x => L.logs.push(x) }); L.runner = runner; L.goal = goal;
  L.r = await runner.runGoal({ run: { chat: 'c', folder, opts: {} }, goal, max: 40, card: {}, old: [], onStep: x => { L.steps.push(x); Object.assign(goal, x); }, onCall: () => {} }); return L;
}
const of = (phase, state = null, message = '') => ({ goal: { phase, blockedReason: message ? { code: 'x', message } : null }, state });

for (const [name, given, want] of [
  ['complete, the words are in the row', { outcome: of('complete'), result: DONE }, { end: 'ended', phase: 'complete', label: 'look' }],
  ['complete, only the Harness knows the words', { outcome: of('complete', DONE) }, { end: 'ended', phase: 'complete', label: 'look' }],
  ['complete without any words is no success', { outcome: of('complete', { label: null }) }, { end: 'broken', fresh: true }],
  ['blocked by the plugin', { outcome: of('blocked'), result: STUCK }, { end: 'ended', phase: 'blocked', code: 'stuck' }],
  ['blocked by the Harness itself (queue-failed, prompt-rejected, round-limit)', { outcome: of('blocked', { code: null }, 'queue failed') }, { end: 'broken', fresh: true, why: 'queue failed' }],
  ['paused by a guard', { out: { guarded: true, ...stopped }, outcome: of('paused', { files: ['x'] }, 'the same call') }, { end: 'ended', phase: 'blocked', code: 'loop', why: 'the same call', files: ['x'] }],
  ['paused by the person', { out: stopped, outcome: of('paused') }, { end: 'stopped' }],
  ['cancelled by the person', { out: { cancelled: true }, outcome: of('active') }, { end: 'stopped' }],
  ['an update of the app stops every turn: not the person', { paused: true, out: { cancelled: true, ...stopped }, outcome: of('paused') }, { end: 'broken', by: 'app' }],
  ['an update after the end keeps the end', { paused: true, out: { cancelled: true }, outcome: of('complete'), result: DONE }, { end: 'ended', phase: 'complete' }],
  ['an end that was saved wins over the failure behind it', { out: { failure: 'socket' }, outcome: of('complete'), result: DONE }, { end: 'ended', phase: 'complete' }],
  ['a throw of runTurn', { throws: new Error('no Harness') }, { end: 'broken', by: 'engine', why: 'no Harness' }],
  ['an outage: the bridge paused the goal after half an hour', { out: { reason: { kind: 'error' } }, outcome: of('paused') }, { end: 'broken', by: 'engine', why: 'The model did not answer' }],
  ['a failure beside a living Harness', { out: { failure: 'HTTP 500' }, outcome: of('active') }, { end: 'broken', by: 'engine', why: 'HTTP 500' }],
  ['the Harness is dead', { out: { failure: 'exit 1' }, outcome: 'dead' }, { end: 'broken', by: 'process' }],
  ['the Harness came back and knows no goal', { outcome: null }, { end: 'broken', by: 'process' }],
  ['the turn ended, the goal is open', { outcome: of('active') }, { end: 'broken', by: 'engine' }],
  ['a session that cannot be closed does not take the end away', { outcome: of('complete'), result: DONE, close: new Error('busy') }, { end: 'ended', phase: 'complete' }],
]) test(name, async () => { const { r, closed, logs } = await play(given); for (const [k, v] of Object.entries(want)) assert.deepEqual(r[k], v, k); assert.equal(closed, r.end === 'ended' ? 1 : 0); if (given.close) assert.match(logs[0], /busy/); });

test('what the Harness said of the failed turn is the reason; the chain hears whether a request left', async () => {
  const end = message => ({ type: 'turn/end', data: { reason: { kind: 'error', error: { message } } } }); let { r } = await play({ outcome: of('paused'), during: g => g.onEvent(end('no such file')) }); assert.deepEqual([r.why, r.reached], ['The goal could not be started: no such file', false]);
  ({ r } = await play({ outcome: of('paused'), during: g => { g.onEvent({ type: 'request/header' }); g.onEvent(end('503')); } })); assert.deepEqual([r.why, r.reached], ['The model did not answer: 503', true]);
});
test('a reply counts as a step, a failed attempt does not; written files are named inside the folder and survive a restart', async () => {
  const call = (name, a) => ({ type: 'tool/call', data: { name, arguments: JSON.stringify(a) } });
  const L = await play({ outcome: of('active'), goal: { files: ['old.txt'], steps: 3, partSteps: 1, lastCall: 'pwsh x', acted: true }, during: g => { g.onEvent({ type: 'assistant/attempt' }); g.onEvent({ type: 'assistant/message' }); g.onEvent(call('write', { file_path: 'src/a.js' })); g.onEvent(call('edit', { file_path: join(folder, 'b.js') })); g.onEvent(call('write', { file_path: '../out.js' })); g.onEvent(call('read', { file_path: 'c.js' })); g.onEvent({ type: 'tool/call', data: { name: 'pwsh', arguments: '{bad' } }); } });
  assert.deepEqual([L.goal.steps, L.goal.partSteps], [4, 2]); assert.deepEqual(L.goal.files, ['old.txt', 'src/a.js', 'b.js']); const set = L.sent.goal.set; assert.deepEqual([set.files, set.acted, set.calls], [['old.txt'], true, 1]);
});
test('the last command stands in the row as it was run', async () => {
  const command = '$a[0] | Out-File <x>', L = await play({ outcome: of('active'), during: g => g.onEvent({ type: 'tool/call', data: { name: 'pwsh', arguments: JSON.stringify({ command }) } }) }); assert.equal(L.goal.lastCall, `pwsh ${command}`);
});
test('the session: name, owner, no page yet; settled only when the goal ended; stop and leave name the same chat', async () => {
  const L = await play({ outcome: of('active'), goal: { used: 2, part: 3, back: 'gone', lastCall: 'pwsh x' } }); assert.equal(L.sent.chatId, 'goal:g:1.3r2'); assert.equal(goalChat(L.goal), L.sent.chatId); assert.equal(L.sent.signal.aborted, true); assert.equal(L.sent.goal.owner, 'c'); assert.deepEqual(L.sent.goal.set.back, { why: 'gone', lastCall: 'pwsh x' });
  assert.deepEqual(['active', 'paused', 'complete', 'blocked'].map(phase => L.sent.goal.settled({ phase })), [false, false, true, true]); await L.runner.stopGoal({}, L.goal); assert.equal(L.stopped, 'goal:g:1.3r2'); await L.runner.leaveGoal({ chat: 'c' }, L.goal); assert.equal(L.closed, 1);
});
test('an end that is saved but whose row was not written is given back: no session is opened, nothing works again', async () => {
  for (const [saved, want] of [[STUCK, ['blocked', 'stuck', null]], [DONE, ['complete', null, 'look']]]) { const L = await play({ outcome: null, goal: { result: saved } }); assert.equal(L.sent, null); assert.deepEqual([L.r.end, L.r.phase, L.r.code, L.r.label, L.closed, L.r.requestId], ['ended', ...want, 1, 'goal-g']); }
});
test('a refusal for the amount, the credit or the key is the provider, not the goal; one that is over no longer counts', async () => {
  const end = code => ({ type: 'turn/end', data: { reason: code ? { kind: 'error', error: { code, message: 'no' } } : { kind: 'completed' } } }), by = async (...codes) => (await play({ outcome: of('paused'), during: g => codes.forEach(c => g.onEvent(end(c))) })).r.by;
  for (const code of ['RATE_LIMIT', 'QUOTA', 'ACCOUNT_QUOTA', 'AUTH']) assert.equal(await by(code), 'limit', code); assert.equal(await by('EMPTY_RESPONSE'), 'empty'); for (const codes of [['SERVER'], ['CONTEXT_WINDOW'], ['RATE_LIMIT', null], ['RATE_LIMIT', 'SERVER'], ['EMPTY_RESPONSE', null]]) assert.equal(await by(...codes), 'engine', codes.join());
});
test('the small question to an engine of this computer: words, thinking or counted tokens are an answer; an empty reply, a refusal and a page of a proxy are none', async t => {
  let code = 200, body; const seen = [], server = createServer(async (req, res) => { let raw = ''; for await (const c of req) raw += c; seen.push([req.url, req.headers.authorization, JSON.parse(raw).model]); res.writeHead(code, { 'content-type': 'application/json' }); res.end(typeof body === 'string' ? body : JSON.stringify(body)); }); await new Promise(r => server.listen(0, '127.0.0.1', r)); t.after(() => server.close());
  const ask = (x, c = 200) => { body = x; code = c; return askModel({ stream: () => assert.fail('no connection'), local: id => { assert.equal(id, 'i-1'); return { port: server.address().port, key: 'k', apiModelId: 'm' }; } })({ opts: { choice: { instanceId: 'i-1' } } }); }, says = (message, n) => ({ choices: [{ message }], ...(n !== undefined && { usage: { completion_tokens: n } }) });
  for (const x of [says({ content: 'OK' }), says({ content: '', reasoning_content: 'Say' }), says({ content: '' }, 8)]) assert.equal(await ask(x), true, JSON.stringify(x)); for (const x of [says({ content: '' }), says({ content: '' }, 0), {}, '<html>']) assert.equal(await ask(x), false, JSON.stringify(x)); assert.equal(await ask(says({ content: 'OK' }), 503), false);
  assert.deepEqual(seen[0], ['/v1/chat/completions', 'Bearer k', 'm']); const far = (...types) => askModel({ local: () => assert.fail('no engine of this computer'), stream: async o => { assert.equal(o.selection.modelId, 'm'); types.forEach(type => o.onFrame({ type })); } })({ opts: { choice: { connectionId: 'c', modelId: 'm' } } }); assert.deepEqual([await far('start', 'delta'), await far('reasoning', 'done'), await far('start', 'done')], [true, true, false]);
});
test('the plugin gets what the sessions before left: claim, start, level, the files of all parts, whose check it is', async () => {
  const start = { before: null, old: [] }, level = { state: 'failed', first: 'x' }, { sent } = await play({ outcome: of('active'), goal: { claimed: 'It works.', start, level, stand: true, all_files: ['one.js'], files: ['two.js'], check: 'node t', all: true, by: 'person' } });
  const { files, claimed, start: s, level: l, stand, check, all, by, max } = sent.goal.set; assert.deepEqual({ files, claimed, s, l, stand, check, all, by, max }, { files: ['one.js', 'two.js'], claimed: 'It works.', s: start, l: level, stand: true, check: 'node t', all: true, by: 'person', max: 40 });
});
test('a reply that a stop cut is no step; an end of the process behind a limit is the process', async () => {
  const L = await play({ out: stopped, outcome: of('paused'), during: g => { g.onEvent({ type: 'assistant/message', data: { interrupted: true } }); g.onEvent({ type: 'assistant/message', data: {} }); } }); assert.equal(L.goal.steps, 1);
  const { r } = await play({ out: { failure: 'exit 1' }, outcome: 'dead', during: g => g.onEvent({ type: 'turn/end', data: { reason: { kind: 'error', error: { code: 'RATE_LIMIT', message: '429' } } } }) }); assert.equal(r.by, 'process');
});
test('an edit that failed is no written file; one cut in the middle counts; whether a command ran is told on its own', async () => {
  const call = (callId, name, a) => ({ type: 'tool/call', data: { callId, name, arguments: JSON.stringify(a) } }), over = (id, isError) => ({ type: 'tool/result', data: { message: { toolCallId: id, isError } } });
  const L = await play({ outcome: of('active'), goal: { files: ['old.js'] }, during: g => [call('1', 'edit', { file_path: 'never.js' }), over('1', true), call('2', 'edit', { file_path: 'old.js' }), over('2', true), call('3', 'write', { file_path: 'a.js' }), over('3', false), call('4', 'edit', { file_path: 'a.js' }), over('4', true), call('5', 'write', { file_path: 'cut.js' })].forEach(g.onEvent) });
  assert.deepEqual(L.goal.files, ['old.js', 'a.js', 'cut.js']); assert.equal(L.goal.acted, false); assert.equal((await play({ outcome: of('active'), goal: { lastCall: 'edit never.js' } })).sent.goal.set.acted, false); assert.equal((await play({ outcome: of('active'), during: g => { g.onEvent(call('1', 'bash', { command: 'x' })); g.onEvent(call('2', 'edit', { file_path: 'b' })); } })).goal.acted, true);
});
test('a good edit whose result a stop cut stays a written file; a call that never began does not', async () => {
  const L = await play({ outcome: of('paused'), out: stopped, during: g => [['1', 'a.js', 'ABORTED'], ['2', 'b.js', 'ABORTED_BEFORE_DISPATCH']].forEach(([id, path, code]) => { g.onEvent({ type: 'tool/call', data: { callId: id, name: 'write', arguments: JSON.stringify({ file_path: path }) } }); g.onEvent({ type: 'tool/result', data: { message: { toolCallId: id, isError: true }, error: { name: 'AbortError', code } } }); }) }); assert.deepEqual(L.goal.files, ['a.js']);
});
test('a file whose row the disk refused stands in the next row, also when only a reply comes', async () => {
  const L = await play({ outcome: of('active'), during: (g, goal) => { g.onEvent({ type: 'tool/call', data: { callId: '1', name: 'write', arguments: '{"file_path":"page.html"}' } }); goal.files = []; g.onEvent({ type: 'assistant/message', data: {} }); } }); assert.deepEqual(L.goal.files, ['page.html']);
});
test('a file on another drive is none of the project', async () => {
  const L = await play({ outcome: of('active'), during: g => g.onEvent({ type: 'tool/call', data: { callId: '1', name: 'write', arguments: JSON.stringify({ file_path: process.platform === 'win32' ? 'D:\\other\\x.js' : '/other/x.js' }) } }) }); assert.deepEqual(L.goal.files, []);
});
