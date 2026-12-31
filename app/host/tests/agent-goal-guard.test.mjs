// #4981: a goal ran 5 h 23 min with 26 failed tool calls and nothing stopped it: goal turns had no guard at all. A goal now has its own guard:
// twelve failed calls in a row, or the same call (tool and arguments) failing four times, pauses it with one sentence. The per-turn limits
// (25 searches, plan rewrites) never apply to a goal, and a call the person denied is not a failure.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { GoalGuard, GUARD_LIMITS, GUARD_NOTES, guardNote } from '../server/agent/turn-guard.mjs';
import { guardGoals } from '../server/agent/goal-guards.mjs';
import { isCheck } from '../server/agent/goal-proof.mjs';
import { Proof as GoalProof } from './helpers/goal-rounds.mjs';
import { recoverDeadReplies } from '../server/agent/dead-reply.mjs';
import { stepObjective } from '../server/agent/plan.mjs';

let n = 0;
const call = (name, args, state) => ({ id: `c${++n}`, name, args, state });

test('twelve failed calls in a row pause the goal; a success in between starts the count again', () => {
  const g = new GoalGuard();
  for (let i = 0; i < 11; i++) assert.equal(g.card(call('read', { path: `f${i}.txt` }, 'error')), null, `failure ${i + 1}`);
  assert.equal(g.card(call('read', { path: 'ok.txt' }, 'done')), null);
  for (let i = 0; i < 11; i++) assert.equal(g.card(call('read', { path: `g${i}.txt` }, 'error')), null);
  assert.equal(g.card(call('read', { path: 'g11.txt' }, 'error')), 'goal-failures');
  assert.equal(GUARD_LIMITS.goalFailedInARow, 12);
});

test('the same call failing four times pauses it, even with other work in between', () => {
  const g = new GoalGuard();
  const same = { command: 'npm test -- --grep slow' };
  for (let i = 0; i < 3; i++) {
    assert.equal(g.card(call('bash', same, 'error')), null);
    assert.equal(g.card(call('read', { path: 'a.txt' }, 'done')), null);
  }
  assert.equal(g.card(call('bash', { command: 'npm test -- --grep fast' }, 'error')), null, 'other arguments are another call');
  assert.equal(g.card(call('bash', same, 'error')), 'goal-failures');
});

test('a denied call, a running card and the same card seen twice are not counted', () => {
  const g = new GoalGuard();
  for (let i = 0; i < 20; i++) assert.equal(g.card(call('write', { path: 'x' }, 'denied')), null);
  const running = call('bash', { command: 'make' }, 'running');
  assert.equal(g.card(running), null);
  const failed = call('bash', { command: 'make' }, 'error');
  for (let i = 0; i < 10; i++) assert.equal(g.card(failed), null, 'one card is one failure');
  assert.equal(g.failedTotal, 1);
});

test('a goal is never stopped by per-turn search and rewrite limits', () => {
  const g = new GoalGuard();
  for (let i = 0; i < 100; i++) assert.equal(g.card(call('web_search', { query: `q${i}` }, 'done')), null);
  assert.equal(g.text('1. step\n'.repeat(50)), null);
  assert.equal(g.silent({ ended: { kind: 'completed' }, wrote: false }), null);
});

test('the sentence is the approved one, with its interface key', () => {
  assert.equal(GUARD_NOTES['goal-failures'], 'This goal kept running into the same errors, so I paused it. Look at the last steps and fix what is in the way. Type /goal resume to go on.');
  assert.equal(guardNote('goal-failures').key, GUARD_NOTES['goal-failures']);
});

test('the closing line says which test or build ended how, and whether a file may have changed after it', () => {
  const run = (...steps) => { const p = new GoalProof(); for (const [name, args, text = '(no output)', meta] of steps) { const callId = `p${++n}`; p.observe({ type: 'tool/call', data: { callId, name, arguments: JSON.stringify(args) } }); p.observe({ type: 'tool/result', data: { message: { toolCallId: callId, isError: false, content: [{ type: 'text', text }] }, meta } }); } return p.closing; };
  const write = ['write', { file_path: 'a.js', content: 'x' }], sh = (command, text) => ['pwsh', { command }, text];
  const done = 'The assistant says the goal is done. ', passed = done + '“npm test” ended without an error. The assistant changed nothing after it.', changed = done + '“npm test” ended without an error. “write a.js” ran after it.', unknown = done + 'How “npm test” ended is not known.', JOB = ['job_output', { job_id: 'pwsh-1' }, 'ok\n[status: completed, exit code: 0]'];
  assert.equal(run(write, sh('npm test')), passed);
  for (const [end, ...steps] of [[done + 'Nothing checked it.', write], [done + 'Nothing checked it.', write, ['read', { file_path: 'a.js' }]], [changed, sh('npm test'), write], [unknown, write, sh('npm test', 'started background job pwsh-1')], [unknown, write, sh('npm test', '[still running after 1500ms; moved to background job pwsh-1]')], [changed, sh('npm test', 'started background job pwsh-1'), write, JOB]]) assert.equal(run(...steps), end);
  assert.equal(run(write, sh('npm test', '1 failed\n[exit code: 1]')), done + '“npm test” failed and was not run again.');
  assert.equal(run(write, sh('npm test', 'started background job pwsh-1'), ['job_output', { job_id: 'pwsh-1' }, 'ok\n[status: completed, exit code: 0]']), passed);
  assert.equal(run(['write', { file_path: 'sum.test.mjs', content: '// nothing' }, 'Updated', { operation: 'update' }], sh('node sum.test.mjs')), 'The assistant says the goal is done. It emptied or deleted a test file: sum.test.mjs. “node sum.test.mjs” ended without an error. The assistant changed nothing after it.');
  for (const c of ['npm run build', 'npx tsc --noEmit', 'python -m pytest', 'cd web; npm test', '& .\\run-tests.ps1']) assert.ok(isCheck(c), c);
  for (const c of ['Get-Content a.test.js', 'npm test || true', 'npm install', 'git commit -m "test build"']) assert.ok(!isCheck(c), c);
});

/** The listeners a guard registers, called as the Harness calls them. */
function fakeContext(jobs = []) { const on = []; return { on: (name, run, opt) => on.push({ name, run, opt }), get: k => (k === 'jobs' ? { list: () => jobs } : null), all: name => on.filter(x => x.name === name) }; }

test('a claim goes back once for each command of the goal that still runs, and never when the person spoke last', async () => {
  const jobs = [{ id: 'pwsh-1', owner: 'a', status: 'running', label: 'npm test' }], ctx = fakeContext(jobs); guardGoals(ctx);
  const session = { log: [{ type: 'user/message', data: { source: { kind: 'goal' } } }] }, claim = () => ctx.all('tools/pre-execute')[0].run({ name: 'update_goal', arguments: { action: 'complete', goal_id: 'g' }, agent: { id: 'a', session } }, () => 'next');
  for (const type of ['tool/call', 'tool/result']) ctx.all('session/event')[0].run(session, { type, data: { callId: 'c', name: 'read', message: { toolCallId: 'c', isError: false } } });
  assert.match(claim().reason, /npm test.*still runs \(job_id pwsh-1\)/); assert.equal(claim(), 'next');
  jobs.push({ id: 'pwsh-2', owner: 'a', status: 'running', label: 'npm run build' }); session.log.push({ type: 'user/message', data: { source: { kind: 'user', rpcId: 'r' } } });
  assert.equal(claim(), 'next');
});

test('the whole request of a list is written once, and again when a summary has replaced it', async () => {
  const ctx = fakeContext(); guardGoals(ctx);
  const plan = { source: 'goal', title: 'T', request: 'Say "yes".\n1. a <b>\n2. c', steps: [{ text: 'a' }, { text: 'c' }] };
  const nodes = [], session = { surface: { nodes }, eventAt: seq => seq };
  const enter = async (kind, text) => { const messages = [{ source: { kind }, content: [{ type: 'text', text }] }]; const d = await ctx.all('agent/pre-step')[0].run({ agent: { session } }, async () => ({ kind: 'enter', messages })); nodes.push({ type: 'user/message', data: d.messages[0] }); return d.messages[0].content[0].text; };
  const round = i => 'Objective: ' + JSON.stringify(stepObjective(plan, i)), whole = JSON.stringify(plan.request).slice(1, -1);
  assert.ok((await enter('goal', round(0))).includes(whole));
  const second = await enter('goal', round(1)); assert.ok(!second.includes(whole)); assert.match(second, /step 2 of 2: c.*stands earlier in this conversation/);
  const done = await ctx.all('tools/execute')[0].run({ name: 'update_goal', agent: { session } }, async () => ({ value: { goal: { id: 'g', objective: stepObjective(plan, 1) } } }));
  assert.ok(!done.value.goal.objective.includes(plan.request));
  nodes.length = 0; assert.ok((await enter('goal', round(1))).includes(whole), 'a new session or a summary without it');
  nodes.splice(0, 9, { type: 'user/message', data: { source: { kind: 'compact-checkpoint' }, content: [{ type: 'text', text: ('Goal: ' + round(1)).replaceAll('<', '\\u003c') }] } });
  assert.ok(!(await enter('goal', round(1))).includes(whole), 'the summary carries it');
});

test('a dead reply is answered before anything waits for a running command', () => {
  const ctx = fakeContext(); recoverDeadReplies(ctx);
  assert.equal(ctx.all('agent/turn-stopping')[0].opt?.prepend, true);
});

test('a call written as text: only in a chat it may be an example, and only replies that were cut are read together', () => {
  const ctx = fakeContext(), told = []; recoverDeadReplies(ctx); let turn = 0;
  const call = '<tool_call>\n<function=write>\n<parameter=file_path>\na\n</parameter>\n</function>\n</tool_call>', [head, tail] = [call.slice(0, 60), call.slice(60)], reply = (text, kind = 'stop') => ({ type: 'assistant/message', data: { message: { content: [{ type: 'text', text }] }, stream: [{ chunk: { type: 'finish', reason: { kind } } }] } });
  const say = (source, header, ...replies) => {
    turn++; const session = { header, requestHeader: () => ({ tools: [{ name: 'write' }] }), log: [{ type: 'turn/start', data: { turn } }, { type: 'user/message', data: { source: { kind: source } } }, ...replies] }; told.length = 0; session.log.at(-1).data.turn = turn;
    ctx.all('agent/turn-stopping')[0].run({ agent: { session, steer: m => told.push(m.content[0].text) }, turn, signal: {} }); return told.join('|');
  };
  const nothing = 'You wrote a call of write as plain text, so nothing was run. ', plain = nothing + 'Call the tool itself, not as text.';
  assert.match(say('user', {}, reply(call)), /If it was only an example for the person, run nothing and end your reply\.$/); assert.equal(say('goal', {}, reply(call)), plain); assert.equal(say('user', { origin: 'subagent' }, reply(call)), plain);
  assert.ok(say('user', {}, reply(head, 'max-tokens'), reply(tail)).startsWith(nothing)); assert.equal(say('user', {}, reply(head), reply(tail)), '', 'the reply before was not cut');
});

test('the bridge gives a goal turn the goal guard; a trip stops the turn, and stop() pauses the goal', () => {
  const src = readFileSync(new URL('../server/agent/agent-bridge.mjs', import.meta.url), 'utf8');
  assert.match(src, /guard = goal \? new GoalGuard\(\) : new TurnGuard\(\{ plan: !!planTask \}\)/);
  assert.match(src, /function trip\(reason\) \{[\s\S]{0,400}void stop\(chatId\)/);
  const stop = src.slice(src.indexOf('async function stop(chatId'), src.indexOf('function turnOf(chatId'));
  assert.match(stop, /await beforeAbort\(\(\) => pauseGoal\(runtime, turn\.sessionId, turn\.finished \? null : chatId, pauseSignal\), pauseSignal\)/);
});
