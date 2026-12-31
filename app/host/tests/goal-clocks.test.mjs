// A quiet goal: what a round waits for (strata-hold), what counts as waiting (progress-guard), and what the bridge makes of a command that is gone or silent.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { mkdtempSync, mkdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import * as hold from '../server/agent/plugins/strata-hold.mjs';
import * as guards from '../server/agent/progress-guard.mjs';
import { skip, until, wait, words } from './helpers/goals-rig.mjs';
const { ProgressGuard, onlyLooks } = guards;

// -- the hold, with a clock of its own ------------------------------------------------------------------------
const NOW = 1_800_000_000_000;
function held(t, { jobs = [], goal = {} } = {}) {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: NOW });
  const on = {}, hooks = {}, r = { goal: { phase: 'active', activation: 'armed', objective: 'Build it', createdAt: NOW - 1000, ...goal }, jobs };
  const session = { id: 's', header: {}, log: [], requestHeader: () => ({ tools: [{ name: 'write' }] }) }, agent = { id: 's', session, inbox: { nextStep: [], nextTurn: [] } };
  const edit = (_, ref, more) => { assert.deepEqual(ref, { id: r.goal.id, revision: r.goal.revision }); return Object.assign(r.goal, more, { revision: ref.revision + 1 }); };
  hold.apply({ on: (k, f) => { on[k] = f; (hooks[k] ??= []).push(f); }, get: service => service === 'goals' ? { get: () => r.goal, edit } : undefined, jobs: { list: () => r.jobs, events: { subscribe() {} } } });
  /** One round; gives the seconds that it stays open. `after` runs when it has waited 30 seconds. */
  r.round = async (events, { source = 'goal', after, typed = false } = {}) => {
    if (session.log.length) session.log.push({ type: 'turn/end', time: Date.now(), data: {} }, ...(typed ? [{ type: 'goal/change', time: Date.now(), data: { operation: 'create', goal: { objective: typed } } }] : []));
    session.log.push({ type: 'turn/start', time: Date.now(), data: {} }, { type: 'user/message', time: Date.now(), data: { source: { kind: source } } }, ...events.map(e => ({ time: Date.now(), ...e })));
    if (source !== 'goal') return 0;
    return seconds(() => on['agent/turn-stopping']({ agent, signal: { aborted: false } }), after);
  };
  const seconds = async (work, after) => {
    const from = Date.now(); let over = false; const done = work().then(() => { over = true; });
    for (await new Promise(setImmediate); !over; await new Promise(setImmediate)) { t.mock.timers.tick(200); if (Date.now() - from === 30_000) after?.(); }
    await done; return Math.round((Date.now() - from) / 1000);
  };
  /** One call of a tool; gives the seconds that it is held back. */
  r.call = async (name, args, after, shown) => { const exec = { agent, name, arguments: args, signal: r.signal }, waited = await seconds(() => on['tools/pre-execute'](exec, async () => null), after); if (shown !== undefined) await on['tools/post-execute'](exec, { content: [{ type: 'text', text: shown }] }, async () => null); return waited; }; r.signal = { aborted: false }; r.inbox = agent.inbox;
  r.begin = async () => { for (const f of hooks['agent/pre-step']) await f({ agent, step: 1, signal: { aborted: false } }, async () => ({ kind: 'enter', messages: [] })); };
  r.next = async () => (await on['agent/pre-step']({ agent, step: 1, signal: { aborted: false } }, async () => ({ kind: 'enter', messages: [{ source: { kind: 'goal' } }] }))).messages;
  return r;
}
const job = (over = {}) => ({ id: 'pwsh-1', owner: 's', status: 'running', label: 'npm run dev', startedAt: NOW, output: { total: 5 }, ...over });
const said = text => ({ type: 'assistant/message', data: { message: { content: [{ type: 'text', text }] }, stream: [] } });
const shell = (command, more = {}) => ({ type: 'tool/call', data: { name: 'pwsh', callId: 'c', arguments: JSON.stringify({ command, ...more }) } });
const shows = text => ({ type: 'tool/result', data: { message: { toolCallId: 'c', content: [{ type: 'text', text }] } } }), tool = name => ({ type: 'tool/call', data: { name, callId: 'c', arguments: '{}' } });

test('hold: the wait ends when the person ends the goal or changes its words', async t => {
  const r = held(t, { jobs: [job()] });
  assert.equal(await r.round([said('It builds.')], { after: () => { r.goal = { ...r.goal, objective: 'Build it twice' }; } }), 30);
  assert.equal(await r.round([said('It builds.')], { after: () => { r.goal = { ...r.goal, phase: 'complete', activation: 'disarmed' }; } }), 30);
});
test('hold: a call written as text a second time is not kept waiting', async t => {
  const r = held(t, { jobs: [job()] });
  assert.equal(await r.round([said('<tool_call>\n{"name":"write","arguments":{"file_path":"x"}}\n</tool_call>')]), 0);
  assert.equal(await r.round([said('I wait.')]), 60);
});
test('hold: the same look with the shell again is a wait, the first one and any other command is work', async t => {
  const r = held(t, { jobs: [job({ startedAt: NOW - 1 })] }), look = shell('Get-Content build.log -Tail 5'), sleep = shell('Start-Sleep -Seconds 30; Get-Content build.log'), waits = [];
  for (const e of [look, look, look, sleep, sleep, shell('npm test'), look, look]) waits.push(await r.round([e, said('It builds.')]));
  assert.deepEqual(waits, [0, 60, 120, 0, 60, 0, 60, 120]);
  // The model goes into the folder first, or throws the errors away.
  for (const c of ['cd C:/p; Get-Content build.log', 'Get-Content build.log 2>$null']) assert.deepEqual([await r.round([shell(c)]), await r.round([shell(c)])], [0, 60], c);
});
test('hold: whatever the look is made with, the same call that shows the same again is a wait', async t => {
  const r = held(t, { jobs: [job({ startedAt: NOW - 1 })] }), read = [{ type: 'tool/call', data: { name: 'read', callId: 'c', arguments: '{"file_path":"build.log"}' } }], net = [shell("[IO.File]::ReadAllText('build.log')")];
  const rounds = async (call, ...texts) => { const waits = [], idle = []; for (const text of texts) { waits.push(await r.round([...call, shows(text), said('It builds.')])); idle.push(waits.at(-1) ? (await r.next())[0].source.idle : null); } await r.round([tool('write')]); return [waits, idle]; };
  assert.deepEqual(await rounds(read, 'a', 'a', 'b', 'b'), [[0, 60, 120, 143], [null, false, false, false]]);
  // Nobody can tell from its words whether a command looks or works. A round with news makes the next wait only a little longer.
  assert.deepEqual(await rounds(net, 'a', 'a', 'a', 'a', 'b', 'b'), [[0, 60, 120, 240, 480, 571], [null, false, false, false, false, false]]);
  for (const command of ['Get-Content train.log -Tail 1 | Out-Host', 'du -sh dist', 'node next.mjs']) assert.deepEqual(await rounds([shell(command)], ...'abcdef'), [[0, 60, 71, 85, 101, 120], [null, false, false, false, false, false]], command);
  // Two looks by turns, and the same one with other words about it.
  assert.deepEqual([await r.round([shell('ls dist'), shows('')]), await r.round([shell('cat b.log'), shows('')]), await r.round([shell('ls dist'), shows('')]), await r.round([shell('cat b.log', { description: 'Look again' }), shows('')])], [0, 0, 60, 120]);
  for (const name of ['read', 'grep', 'glob']) { await r.round([tool('write')]); assert.deepEqual([await r.round([tool(name)]), await r.round([tool(name)])], [0, 60], name); }
  // A change behind the look: what it shows next is the first look at something new.
  await r.round([shell('npm test'), shows('1 failed'), tool('edit')]); assert.equal(await r.round([shell('npm test'), shows('1 failed')]), 0);
  await r.round([tool('edit')]); assert.equal(await r.round([shell('npm test'), shows('1 failed')]), 0);
  assert.deepEqual(await rounds([shell('npm test'), shows('1 failed'), tool('write')], 'ok', 'ok', 'ok'), [[0, 0, 0], [null, null, null]], 'something was done beside it');
  // A long result names the file that holds all of it, each time another one.
  const long = n => 'GET /\n'.repeat(300) + '\nWhole output: C:\\t\\' + n + '-pwsh.txt. Use read with offset/limit, or grep this path to search within it.'; let n = 0;
  await rounds([shell('cat s.log')], ...Array.from({ length: 5 }, () => long(++n))); for (let i = 0; i < 6; i++) await r.round([shell('cat s.log'), shows(long(++n))]); assert.equal((await r.next())[0].source.idle, true);
  await r.round([shell('cat s.log'), shows('POST /\n' + long(++n))]); assert.equal((await r.next())[0].source.idle, false);
});
test('hold: at a log that grows, whatever the look is made with, no round goes on at once, however often, and none counts as idle or towards the limit of rounds', async t => {
  for (const command of ['Get-Content train.log -Tail 1 | Out-Host', 'du -sh out', 'python -c "print(open(\'a.log\').read())"']) {
    const r = held(t, { jobs: [job()], goal: { id: 'g', revision: 1, roundsStarted: 0, maxGoalRounds: 5 } }); await r.round([shell(command), shows('0')]);
    for (let i = 1; i <= 60; i++) { r.goal.roundsStarted++; assert.ok(await r.round([shell(command), shows('epoch ' + i)]) >= 60, command + ' ' + i); assert.equal((await r.next())[0].source.idle, false); assert.ok(r.goal.roundsStarted < r.goal.maxGoalRounds, 'round ' + i); }
    assert.ok(r.goal.revision < 14, 'the goal is changed now and then only'); t.mock.timers.reset();
  }
});
test('hold: the same call again and again in one round waits longer each time beside a command of the goal, until one ends', async t => {
  const r = held(t, { jobs: [job()] }), call = (command, description) => r.call('pwsh', { command, description }), waits = [];
  for (let i = 0; i < 11; i++) waits.push(await call('docker ps', 'look ' + i)); assert.deepEqual(waits, [0, 0, 0, 2, 4, 8, 16, 32, 60, 60, 60]); assert.equal(await call('npm test'), 0); assert.equal(await call('docker ps'), 0);
  for (let i = 0; i < 6; i++) await call('docker ps'); assert.equal(await r.call('pwsh', { command: 'docker ps' }, () => { r.jobs = []; }), 30, 'the command ended'); assert.equal(await call('docker ps'), 0, 'nothing runs');
});
test('hold: calls by turns wait like one call, other work begins the count anew, and Stop, a message, no goal and the claim are not held back', async t => {
  const r = held(t, { jobs: [job()] }), look = command => r.call('pwsh', { command }), waits = async (n, ...calls) => { const all = []; for (let i = 0; i < n; i++) all.push(await calls[i % calls.length]()); return all; };
  const ps = () => look('docker ps'), net = () => look('netstat -an'), log = () => r.call('read', { file_path: 'a.log' }), todo = i => r.call('todo_write', { todos: [i] }); let i = 0;
  assert.deepEqual(await waits(12, ps, net), [0, 0, 0, 0, 0, 0, 0, 2, 2, 4, 4, 8]); assert.equal(await r.call('write', { file_path: 'a.js', content: 'x' }), 0); assert.deepEqual(await waits(7, ps), [0, 0, 0, 2, 4, 8, 16], 'a file was written');
  await r.begin(); assert.deepEqual(await waits(15, ps, net, log), [...Array(10).fill(0), 2, 2, 2, 4, 4], 'a new round, three looks'); await r.begin(); assert.deepEqual(await waits(10, ps, () => todo(i++)), [0, 0, 0, 0, 0, 0, 2, 0, 4, 0], 'a new list of tasks changes no file');
  await r.begin(); await waits(8, ps); assert.equal(await r.call('update_goal', { action: 'complete' }), 0); assert.equal(await look('npm test'), 0); await waits(9, ps); // 32 seconds and more from here on
  const cut = async after => { assert.equal(await r.call('pwsh', { command: 'docker ps' }, after), 30); }; await cut(() => { r.inbox.nextStep.push({}); }); r.inbox.nextStep.length = 0; await cut(() => { r.signal.aborted = true; }); r.signal.aborted = false;
  for (let k = 0; k < 6; k++) await r.call('update_goal', { action: 'complete' }); assert.equal(await r.call('update_goal', { action: 'complete' }), 0); r.goal = { ...r.goal, activation: 'disarmed' }; assert.equal(await ps(), 0, 'no goal at work');
});
test('hold: calls by turns that bring something new each time are work and wait for nothing, the same ones without news wait', async t => {
  const r = held(t, { jobs: [job()] }), B = 'mcp__strata-visual-browser__', press = [B + 'browser_press_key', { key: 'ArrowRight' }, () => 'Pressed ArrowRight'], page = [B + 'browser_snapshot', {}], next = ['pwsh', { command: 'node next.mjs' }], cat = ['pwsh', { command: 'cat n.txt' }];
  const waits = async (n, ...calls) => { const all = []; for (let i = 0; i < n; i++) { const [name, args, shows] = calls[i % calls.length]; all.push(await r.call(name, args, undefined, shows(i))); } return all; }, none = n => Array(n).fill(0), by = (call, shows) => [...call, shows];
  assert.deepEqual(await waits(40, press, by(page, i => 'slide ' + i)), none(40), 'a key and the page behind it'); await r.begin(); assert.deepEqual(await waits(40, by(next, i => `page ${i} done`), by(cat, i => String(i))), none(40), 'one piece of work with each run');
  await r.begin(); assert.deepEqual(await waits(12, press, by(page, () => 'the last slide')), [0, 0, 0, 0, 0, 0, 0, 2, 2, 4, 4, 8], 'nothing moves any more');
  await r.begin(); assert.deepEqual(await waits(10, by(cat, i => 'epoch ' + i), by(['pwsh', { command: 'ls' }], () => 'a')), [0, 0, 0, 0, 0, 0, 0, 2, 0, 4], 'a log that grows and an equal look: only the equal one waits');
  for (const command of ['cat a.log', 'docker ps']) { await r.begin(); assert.deepEqual(await waits(20, by(['pwsh', { command }], i => 'up ' + i)), none(20), 'the same call, each time with something new'); assert.deepEqual(await waits(6, by(['pwsh', { command }], () => 'up 19')), [0, 0, 2, 4, 8, 16], 'and then with nothing new'); }
  const long = i => 'GET /\n'.repeat(300) + '\nWhole output: C:\\t\\' + i + '-pwsh.txt. Use read with offset/limit, or grep this path to search within it.'; await r.begin(); assert.deepEqual(await waits(8, by(['pwsh', { command: 'docker ps' }], long), press), [0, 0, 0, 0, 0, 0, 0, 2], 'only the name of the file with the whole output is new');
});
test('hold: a new goal, new words and Resume begin with a short wait', async t => {
  const r = held(t, { jobs: [job()], goal: { id: 'g1', revision: 1 } }), five = async () => { const waits = []; for (let i = 0; i < 5; i++) waits.push(await r.round([said('It runs.')])); return waits; };
  for (const goal of [{}, { revision: 2 }, { id: 'g2', revision: 1 }]) { Object.assign(r.goal, goal); assert.deepEqual(await five(), [60, 120, 240, 480, 600], JSON.stringify(goal)); }
  // The looks of before are forgotten: the first one is work again.
  for (const goal of [{ revision: 2 }, { revision: 3 }]) { Object.assign(r.goal, goal); assert.deepEqual([await r.round([shell('dir')]), await r.round([shell('dir')])], [0, 60]); }
});
test('hold: the person writes in a long wait: the next round comes at once, and the waits begin with a minute', async t => {
  const r = held(t, { jobs: [job()] }); for (let i = 0; i < 5; i++) await r.round([said('It runs.')]);
  assert.equal(await r.round([{ type: 'user/message', data: { source: { kind: 'user' } } }, said('Good idea. I write the footer next.')]), 0);
  assert.deepEqual([await r.round([said('It runs.')]), await r.round([said('It runs.')])], [60, 120]);
});
test('hold: the start of a command gives it a minute, also with a first look behind it, and such a round is never idle', async t => {
  const r = held(t), start = n => { t.mock.timers.tick(1000); r.jobs = [job({ id: 'a', output: { total: 0 } }), job({ id: 'b' + n, startedAt: Date.now(), output: { total: 0 } })]; };
  for (let n = 0; n < 5; n++) { start(n); const more = n ? [] : [{ ...shell('dir'), time: Date.now() + 1 }, shows('')]; assert.equal(await r.round([shell('node -v'), shows('v24'), shell('npm run part', { run_in_background: true }), ...more]), 60); assert.equal((await r.next())[0].source.idle, false); }
});
test('hold: the server of the goal before it is none of a new goal of the person, but it is one of the next step of a list', async t => {
  const r = held(t, { jobs: [job()] }); await r.round([shell('npm run dev', { run_in_background: true })]);
  const next = async typed => { t.mock.timers.tick(86_400_000); r.goal = { ...r.goal, createdAt: Date.now() }; await r.round([said('It runs.')], { typed }); return (await r.next())[0].source.idle; };
  assert.equal(await next('Overall aim: a site. You are on step 2 of 3: write the text.'), false); assert.equal(await next('Overall aim: a site. You are on step 1 of 3: build it. The last try of this step was not accepted: the last read call failed.'), false); assert.equal(await next('Overall aim: a site.\nCurrent step 3 of 3: check it'), false);
  for (const words of ['Write the text', 'Overall aim: a book. You are on step 1 of 12: write the text.']) { r.jobs = [job({ startedAt: Date.now() })]; await r.round([tool('write')]); assert.equal(await next(words), true, words); }
});
test('hold: beside a command of an earlier message a round that only waits is idle, next to a command of its own run that command alone counts', async t => {
  const r = held(t, { jobs: [job({ startedAt: NOW - 5000 })] }), waits = [], idle = [];
  await r.round([], { source: 'user' }); t.mock.timers.tick(1000);
  // "Wait for the build that runs": it may end in these 15 minutes. A server keeps the goal no longer than that.
  for (let i = 0; i < 4; i++) { waits.push(await r.round([said('I wait for the build.')], { typed: !i && 'Wait for the build' })); idle.push((await r.next())[0].source.idle); }
  assert.deepEqual(waits, [60, 120, 240, 480]); assert.deepEqual(idle, [true, true, true, true]);
  assert.equal(await r.round([tool('write')]), 0, 'work goes on at once');
  // It looks at the log of that build and sees more each time.
  await r.round([shell('cat b.log'), shows('1')]); await r.round([shell('cat b.log'), shows('2')]); assert.equal((await r.next())[0].source.idle, false);
  // A list: step 1 started the build, step 2 is a new goal of the same run. The server of the earlier message does not count.
  r.jobs.push(job({ id: 'pwsh-2', startedAt: Date.now() })); await r.round([tool('write')]); t.mock.timers.tick(1000); r.goal = { ...r.goal, createdAt: Date.now() };
  assert.equal(await r.round([said('I wait for the build.')], { after: () => { r.jobs = r.jobs.slice(1); } }), 60);
  // A turn that only the notice of another command opened stands between two steps.
  await r.round([said('The lint is over.')], { source: 'tool-jobs' }); t.mock.timers.tick(1000); r.goal = { ...r.goal, createdAt: Date.now() };
  assert.equal(await r.round([said('I wait for the build.')]), 120); assert.equal((await r.next())[0].source.idle, false);
  // The model starts a build in an ordinary message and then makes a goal of it.
  r.jobs = [job({ id: 'pwsh-3', startedAt: Date.now() })]; await r.round([{ type: 'goal/change', data: { operation: 'create' } }], { source: 'user' }); t.mock.timers.tick(1000); r.goal = { ...r.goal, createdAt: Date.now() };
  assert.equal(await r.round([said('I wait for the build.')]), 240); assert.equal((await r.next())[0].source.idle, false);
});
test('hold: a whole ten minutes without a new line is said to the bridge, for a round that did nothing but wait', async t => {
  const r = held(t, { jobs: [job()] }), idle = [];
  for (let i = 0; i < 6; i++) { await r.round([said('The page is ready.')]); idle.push(!!(await r.next())[0].source.idle); }
  assert.deepEqual(idle, [false, false, false, false, true, true]);
  await r.round([said('Still.')], { after: () => { r.jobs = [job({ output: { total: 9 } })]; } }); assert.ok(!(await r.next())[0].source.idle);
  await r.round([said('Still.')]); const [line] = await r.next(); assert.ok(line.source.idle); assert.match(line.content[0].text, /such as a server, and the work is done, mark the goal complete/);
  // A call that only looks is no work: a model that makes one in each round would go on for 42 hours.
  for (const name of ['get_goal', 'todo_write', 'job_list', 'job_output']) { assert.equal(await r.round([tool(name), said('Still.')]), 600); assert.equal((await r.next())[0].source.idle, true, name); }
  // A build that writes only into its log: the look that shows more is news, the one that shows the same is not.
  const look = async text => { await r.round([shell('cat x.log'), shows(text), said('Still.')]); return (await r.next())[0].source?.idle; };
  await look('a'); for (let i = 0; i < 5; i++) await look('a'); assert.deepEqual([await look('b'), await look('b'), await look('c')], [false, true, false]);
  // What it writes while the model answers counts too, but not what a server logs when the model looks at it, or a moment later.
  r.jobs = [job({ output: { total: 10 } })]; await r.round([said('Still.')]); assert.equal((await r.next())[0].source.idle, false);
  const ask = async after => { r.jobs = [job({ output: { total: r.jobs[0].output.total + 1 } })]; await r.round([shell('curl.exe -s localhost:3000'), shows('ok')], { after }); return (await r.next())[0].source?.idle; }, logs = () => { r.jobs[0].output.total++; };
  await ask(); for (let i = 0; i < 5; i++) await ask(); assert.deepEqual([await ask(), await ask(logs), await ask()], [true, true, true]);
  assert.equal(await ask(() => { setTimeout(logs, 200_000); }), false, 'it writes by itself in the wait');
});

// -- the progress guard ---------------------------------------------------------------------------------------
const step = (guard, name, args, text, meanwhile) => { guard.observe({ type: 'tool/call', data: { callId: 'c', name, arguments: args } }); meanwhile?.(); guard.observe({ type: 'tool/result', data: { message: { toolCallId: 'c', content: [{ type: 'text', text }] } } }); return guard.observe({ type: 'step/end' }); };
/** How many equal calls, `ms` apart, until the guard stops them. */
const stopsAfter = (t, guard, ms, ...call) => { for (let n = 1; n <= 4000; n++) { if (step(guard, ...call, () => t.mock.timers.tick(ms))) return n; } return null; };

test('guard: waiting for a silent job ends after 120 waits or 60 minutes, whichever comes first', t => {
  t.mock.timers.enable({ apis: ['Date'], now: NOW });
  const output = ms => ['job_output', { job_id: 'j', wait: true, timeout_ms: ms }, '(no new output)\n[status: running]'];
  assert.ok(Math.abs(stopsAfter(t, new ProgressGuard(), 1000, ...output(1000)) - 124) <= 4);
  assert.ok(Math.abs(stopsAfter(t, new ProgressGuard(), 60_000, ...output(60_000)) - 64) <= 4);
  // New output starts the count again.
  const guard = new ProgressGuard(); for (let i = 0; i < 300; i++) { t.mock.timers.tick(1000); assert.equal(step(guard, 'job_output', { job_id: 'j', wait: true }, (i % 100 ? '(no new output)' : 'line ' + i) + '\n[status: running]'), null, String(i)); }
});
test('guard: beside a command of the goal the same answer again and again is a wait, whatever the look is made with; without one it is a loop', t => {
  t.mock.timers.enable({ apis: ['Date'], now: NOW });
  const beside = () => Object.assign(new ProgressGuard(), { commandRuns: () => true }), sleep = s => ['pwsh', { command: `Start-Sleep -Seconds ${s}; Get-Content build.log -Tail 5` }, 'compiling'];
  assert.ok(stopsAfter(t, new ProgressGuard(), 30_000, ...sleep(30)) <= 5);
  for (const s of [2, 5, 30]) { const n = stopsAfter(t, beside(), s * 1000, ...sleep(s)); assert.ok(Math.abs(n - 124) <= 4, `${n} looks with ${s} seconds`); }
  for (const command of ['Get-Content build.log', 'docker ps', 'curl -s localhost:3000']) { assert.ok(stopsAfter(t, new ProgressGuard(), 1000, 'pwsh', { command }, 'x') <= 5, command); const n = stopsAfter(t, beside(), 1000, 'pwsh', { command }, 'x'); assert.ok(Math.abs(n - 124) <= 4, n + ' ' + command); }
  const grows = beside(); for (let i = 0; i < 300; i++) { t.mock.timers.tick(500); assert.equal(step(grows, 'pwsh', { command: 'Get-Content train.log -Tail 1' }, 'epoch ' + i), null, 'look ' + i); }
  // No list of words knows all the ways to look at a build.
  for (const command of ["Start-Sleep -Seconds 60; if (-not (Test-Path dist\\app.exe)) { 'not built yet' }", "try { Start-Sleep 60; Get-Content build.log } catch { 'none' }", 'Start-Sleep 60; Get-Content build.log -Tail 5 | Out-Host', 'Start-Sleep 60; [IO.File]::ReadAllText("build.log")', 'sleep 60 && docker ps', "sleep 60; tail -5 build.log | awk '{print $1}'",
    'for i in 1 2 3; do sleep 20; tail -1 build.log; done', 'while [ ! -f app ]; do sleep 5; done', 'dir\nsleep 60', 'cmd /c "timeout /t 60 >nul & type build.log"', 'powershell -Command "Start-Sleep 60; dir"', 'bash -c "sleep 60; ls"', 'Wait-Process -Id 12 -Timeout 60']) { const n = stopsAfter(t, beside(), 60_000, 'pwsh', { command }, 'same'); assert.ok(Math.abs(n - 64) <= 4, `${n}: ${command}`); }
  // An error that comes again and again beside a command is no wait.
  const wrong = beside(); let e = 0; while (e < 50 && !(wrong.observe({ type: 'tool/call', data: { callId: 'c', name: 'read', arguments: { file_path: 'none' } } }), wrong.observe({ type: 'tool/result', data: { message: { toolCallId: 'c', isError: true, content: [{ type: 'text', text: 'Error: no such file' }] } } }), wrong.observe({ type: 'step/end' }))) e++; assert.ok(e <= 5, e + ' equal errors');
  // The file that holds a long output has another name each time.
  const long = new ProgressGuard(); let k = 0; while (k < 50 && !step(long, 'pwsh', { command: 'cat s.log' }, 'GET /\nWhole stdout: /tmp/' + k++ + '-out.log. The end of the stderr: /tmp/x.txt.')); assert.ok(k <= 5, k + ' looks at a long log');
});
test('guard: a look is what the gate lets run in Read only, with a wait, a line of text or another folder beside it', () => {
  const is = (command, name = 'pwsh') => onlyLooks({ name, args: { command } });
  for (const c of ['Get-Content a.log | Select-Object -Last 3', 'dir', 'cd C:/p; Get-Content build.log -Tail 5', 'Get-Content build.log 2>$null', 'Start-Sleep -Seconds 30; Get-Date; Get-Content build.log', 'Write-Host "log:"; Get-Content build.log -Tail 5', 'Get-Content build.log; Start-Sleep 5', 'Get-Content a # the log; again', "Select-String -Path a.js -Pattern '<div>; x'"]) assert.ok(is(c), c);
  for (const c of ['sleep 20 && tail -n 5 x.log', 'cd "C:/my (old) p" && tail -5 build.log', 'tail -5 build.log 2>&1 | grep -E "error|fail"', 'tail -n 5 build.log 2>/dev/null', 'cd web && ls -la && cat a.js', 'grep -n "a b" \\\n  a.js', 'git status\ngit diff']) assert.ok(is(c, 'bash'), c);
  for (const name of ['pwsh', 'bash']) for (const c of ['Get-Content a > b', 'ls; npm test', 'cat x | ForEach-Object { Remove-Item $_ }', 'echo "$(rm x)"', 'echo $(rm x)', 'cat a & ./build.sh', 'sleep 1 & npm test', '(Get-Item a).Delete()', 'cat a | tee b', 'type-check', '', '# only words', '$x = npm test', "sed -i 's/a/b/' a", '[IO.File]::Delete("a")', '"./build all.sh"', 'npm test', 'cd $(rm x)', 'sleep 5; "', 'x'.repeat(30_000)]) assert.ok(!is(c, name), name + ' ' + c.slice(0, 50));
  assert.ok(!onlyLooks({ name: 'pwsh', args: { command: 'Get-Content a.log', run_in_background: true } }));
});
test('guard: one look in each round of ten minutes at a log that grows goes on for the whole night, 40 quick ones in one round do not', t => {
  t.mock.timers.enable({ apis: ['Date'], now: NOW }); const guard = new ProgressGuard(), look = i => step(guard, 'pwsh', { command: 'Get-Content train.log -Tail 5' }, 'epoch ' + i);
  for (let i = 0; i < 256; i++) { assert.equal(look(i), null, 'round ' + i); t.mock.timers.tick(600_000); guard.observe({ type: 'turn/end' }); }
  let n = 0; while (n < 200 && !look('x' + n)) n++; assert.equal(n, 39);
});

// -- the bridge over a made-up Harness ------------------------------------------------------------------------
/** A goal that runs, with the command j beside it. `round` writes one round of ten minutes, or of `ms`; `idle`: what the hold says of the round before, `calls`: [name, command, result]. */
async function made(t) {
  const dir = mkdtempSync(join(tmpdir(), 'gc-')), ws = join(dir, 'ws'); mkdirSync(ws);
  let follow, goal = null, mode = null, seq = 0; const calls = [];
  const gw = { close() {}, openStream: (endpoint, args, on) => { if (endpoint === 'session/follow') { follow = on; queueMicrotask(() => on.onItem({ type: 'snapshot', cursor: 0, records: [] })); } else if (endpoint === 'job/list') queueMicrotask(() => on.onItem({ type: 'rows', jobs: [] })); return { close() {} }; },
    async rpc(method, args = {}) { calls.push(method);
      if (method === 'session/create') return { sessionId: 'sess-1' };
      if (method === 'session/projections') return { values: { permissions: { currentValue: mode } } };
      if (method === 'commands/execute') { mode = /^\/permission (\S+)/.exec(args.line)?.[1] ?? mode; return { result: { kind: 'success' } }; }
      if (method === 'goals/create') goal = { id: 'goal-1', revision: 1, phase: 'active', activation: 'armed', objective: args.request.objective, roundsStarted: 0, maxGoalRounds: 256 };
      if (method === 'goals/edit') goal = { ...goal, revision: goal.revision + 1, objective: args.request.objective };
      if (method === 'goals/pause') goal = { ...goal, phase: 'paused', activation: 'disarmed' };
      if (method === 'session/cancel') send('turn/end', { reason: { kind: 'aborted' } });
      return method.startsWith('goals/') ? goal : {}; } };
  const send = (type, data = {}) => follow.onItem({ type: 'event', event: { seq: ++seq, time: clock, type, data } }); let clock = Date.now();
  const logs = [], bridge = createAgentBridge({ dataDir: dir, log: l => logs.push(l), localInstances: () => [{ id: 'i', label: 'S', baseUrl: 'http://127.0.0.1:9', modelId: 'm', context: 32768, slots: 2 }], connections: () => [], env: process.env, startRuntimeImpl: async profile => ({ hp: { running: true, pid: 1, stop: async () => {} }, gw, profile, clientId: 'c', events: { close() {} } }) });
  t.after(async () => { await bridge.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); });
  const frames = [], run = bridge.goalCommand({ chatId: 'a', workspacePath: ws, mode: 'bypass', line: 'Make the page', onFrame: f => frames.push(f) });
  await until(() => calls.includes('goals/create'), 'the goal starts'); await wait(50);
  const event = (n, [name, command, text]) => { const callId = 'c' + n + '-' + seq; send('tool/call', { callId, name, arguments: JSON.stringify({ command }) }); send('tool/result', { message: { toolCallId: callId, content: [{ type: 'text', text }] } }); send('step/end'); send('step/start'); };
  const round = (idle, { ms = 600_000, asked = [], open = false } = {}) => { send('turn/start'); if (idle !== undefined) send('user/message', { source: { kind: 'strata-hold', idle } }); send('user/message', { source: { kind: 'goal' } }); send('step/start'); asked.forEach((c, i) => event(i, c)); send('assistant/message', { message: { content: [{ type: 'text', text: 'The page is ready.' }] } }); send('step/end'); clock += ms; if (!open) send('turn/end', { reason: { kind: 'completed' } }); };
  send('job/registered', { jobId: 'j', label: 'npm run dev' });
  return { bridge, calls, send, round, event, paused: () => logs.some(l => l.includes('turn guard')), end: async (note = /This goal made no new progress, so I paused it/) => { await Promise.race([run, wait(5000)]); assert.ok(calls.includes('goals/pause')); assert.match(words(frames), note); } };
}
test('bridge: rounds beside a silent server pause the goal after four, rounds beside one that writes do not', async t => {
  const r = await made(t);
  for (const idle of [undefined, false, false, true, true, true, false, true, true, true]) r.round(idle);
  assert.ok(!r.paused()); assert.ok(r.bridge.isRunning('a'));
  // The fourth idle wait is over when this round begins: it is not kept open for ten minutes more.
  r.send('turn/start'); r.send('user/message', { source: { kind: 'strata-hold', idle: true } }); assert.ok(r.paused()); await r.end();
});
test('bridge: a small call in each round beside a silent server does not keep the goal alive, work does', async t => {
  const r = await made(t), look = { asked: [['get_goal', '', '{}']] };
  for (const idle of [undefined, true, true, true]) r.round(idle, look);
  r.round(undefined, { asked: [['pwsh', 'npm test', 'ok']] });   // the hold did not wait: the round before worked
  for (const idle of [undefined, true, true, true]) r.round(idle, look);
  assert.ok(!r.paused()); r.round(true); assert.ok(r.paused()); await r.end();
});
for (const ms of [200, 5000]) test(`bridge: rounds that waited for nothing pause the goal after four, also when their end comes ${ms} ms after the last step`, async t => {
  const r = await made(t); for (let i = 0; i < 4; i++) { assert.ok(!r.paused(), 'round ' + i); r.round(undefined, { ms }); }
  r.send('turn/start'); r.send('user/message', { source: { kind: 'goal' } }); assert.ok(r.paused()); await r.end();
});
for (const how of ['an edit', 'a message']) test('bridge: new words of the person are read, although three rounds waited in vain before them, and an answer to the person is no idle round: ' + how, async t => {
  const r = await made(t), turn = r.bridge._debug().chats.get('a').turn; for (let i = 0; i < 3; i++) r.round();
  r.round(undefined, { open: true }); await (how === 'an edit' ? r.bridge.goalControl({ chatId: 'a', action: 'edit', text: 'Make the page and a footer' }) : r.bridge.steerMessage({ chatId: 'a', text: 'And a footer' })); r.send('turn/end', { reason: { kind: 'completed' } });
  turn.advancing = true; r.round(); turn.advancing = false;   // a message that waited is answered between two steps
  for (let i = 0; i < 4; i++) { r.round(); assert.ok(!r.paused(), 'round ' + i); }
  r.send('turn/start'); r.send('user/message', { source: { kind: 'goal' } }); assert.ok(r.paused()); await r.end();
});
test('bridge: a message of the person begins the count of equal results anew', async t => {
  const r = await made(t), three = Array.from({ length: 3 }, () => ['pwsh', 'npm test', 'ok']); r.send('job/settled', { jobId: 'j', status: 'completed' });
  r.round(undefined, { asked: three, open: true }); await r.bridge.steerMessage({ chatId: 'a', text: 'Run the tests again' }); three.forEach((c, i) => r.event(i, c)); assert.ok(!r.paused());
  r.event(4, three[0]); assert.ok(r.paused()); await r.end();
});
test('bridge: the answer to a queued message after Pause is not stopped for what the goal did before', async t => {
  const r = await made(t); r.send('job/settled', { jobId: 'j', status: 'completed' });
  r.round(undefined, { asked: Array.from({ length: 10 }, () => ['get_goal', '', '{}']), open: true }); assert.ok(!r.paused());   // eleven steps without a result, twelve are the limit
  r.bridge.queueMessage({ chatId: 'a', text: 'What is done?' }); await r.bridge.goalControl({ chatId: 'a', action: 'pause' }); r.send('turn/end', { reason: { kind: 'completed' } });
  await until(() => r.calls.includes('session/prompt'), 'the message is sent'); await wait(20);
  r.send('turn/start'); r.send('user/message', { source: { kind: 'user' } }); r.send('step/start'); r.send('assistant/message', { message: { content: [{ type: 'text', text: 'Nothing yet.' }] } }); r.send('step/end'); r.send('turn/end', { reason: { kind: 'completed' } });
  assert.ok(!r.paused());
});
test('bridge: a look that fails until the build is over does not end the goal, the same without a wait does', async t => {
  const FAILS = '(no output)\n[exit code: 1]', r = await made(t);
  r.round(undefined, { asked: Array.from({ length: 20 }, () => ['pwsh', 'Start-Sleep -Seconds 5; findstr DONE build.log', FAILS]) }); assert.ok(!r.paused(), 'it sleeps');
  for (let i = 0; i < 8; i++) { r.round(false, { asked: [['pwsh', 'findstr DONE build.log', i + FAILS]] }); assert.ok(!r.paused(), 'round ' + i); }   // the hold waited after each
  r.round(undefined, { asked: Array.from({ length: 4 }, (_, i) => ['pwsh', 'findstr DONE build.log', i + FAILS]) }); assert.ok(r.paused());
  await r.end(/kept running into the same errors/);
});
test('bridge: a round whose wait the end of another command cut short is not idle', async t => {
  const r = await made(t);
  for (let i = 0; i < 13; i++) { r.send('job/registered', { jobId: 'k' + i, label: 'lint' }); r.send('turn/start'); r.send('user/message', { source: { kind: 'goal' } }); r.send('step/start'); r.send('step/end'); r.send('job/settled', { jobId: 'k' + i, status: 'completed' }); r.send('turn/end', { reason: { kind: 'completed' } }); }
  assert.ok(!r.paused());
});
test('bridge: a model that sleeps and looks at the log is not stopped while a command runs, and is without one', async t => {
  const r = await made(t), asked = Array.from({ length: 12 }, () => ['pwsh', 'Start-Sleep -Seconds 5; Get-Content build.log', 'compiling']);
  r.round(undefined, { asked }); assert.ok(!r.paused());
  r.send('job/settled', { jobId: 'j', status: 'completed' }); r.round(undefined, { asked }); assert.ok(r.paused()); await r.end();
});

// -- the real bridge and Harness, a scripted model ------------------------------------------------------------
const textOf = m => typeof m?.content === 'string' ? m.content : (m?.content ?? []).map(p => p.text ?? '').join(' ');
/** The model starts one background command and then only says that it waits. */
async function live(t, command) {
  const asked = [], dir = mkdtempSync(join(tmpdir(), 'gc-')), ws = join(dir, 'ws'); mkdirSync(ws);
  const server = createServer(async (req, res) => {
    let raw = ''; for await (const c of req) raw += c;
    if (req.method === 'GET') return res.end(JSON.stringify({ object: 'list', data: [{ id: 'm', object: 'model' }] }));
    const body = JSON.parse(raw), send = (delta, finish = null) => res.write('data: ' + JSON.stringify({ id: 'x', object: 'chat.completion.chunk', created: 0, model: 'm', choices: [{ index: 0, delta, finish_reason: finish }] }) + '\n\n');
    const work = body.tools?.length > 0; if (work) asked.push(body.messages.filter(m => m.role === 'user').map(textOf).join('\n'));
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    if (work && asked.length === 1) { send({ role: 'assistant', tool_calls: [{ index: 0, id: 'c1', type: 'function', function: { name: process.platform === 'win32' ? 'pwsh' : 'bash', arguments: JSON.stringify({ command, description: 'Build', run_in_background: true }) } }] }); send({}, 'tool_calls'); }
    else { send({ role: 'assistant', content: work ? 'The build runs in the background. I wait for its notice.' : 'Title' }); send({}, 'stop'); }
    res.end('data: [DONE]\n\n');
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const local = [{ id: 'i', label: 'S', baseUrl: `http://127.0.0.1:${server.address().port}/v1`, modelId: 'm', context: 32768, slots: 2 }], frames = [];
  const r = { asked, ws, open: () => { r.bridge = createAgentBridge({ dataDir: dir, localInstances: () => local, connections: () => [], env: process.env, startTimeoutMs: 90_000 }); } }; r.open();
  r.goal = line => r.bridge.goalCommand({ chatId: 'a', workspacePath: ws, mode: 'bypass', line, onFrame: f => frames.push(f) });
  r.waiting = () => until(() => frames.some(f => (f.status ?? f).text?.startsWith?.('Waiting for:')), 'the goal waits', 60_000);
  t.after(async () => { try { await r.bridge.close(); } catch { /* closed */ } server.closeAllConnections(); server.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }); });
  return r;
}
const SLEEP = process.platform === 'win32' ? 'Start-Sleep -Seconds ' : 'sleep ', LOST = /cut off these background commands\. No notice of their end will come, and one that says it finished proves nothing\. Look first whether one still runs or has done its work, and run it again only if it is still needed: [^\n]*sleep/i;
const resume = async r => { const n = r.asked.length; await r.goal('resume'); return r.asked.slice(n); };

test('a command that ended with the Harness, or with the app, is told as lost, and Resume asks only a few times', { skip, timeout: 120_000 }, async t => {
  const r = await live(t, SLEEP + '60'); const run = r.goal('Build it'); await r.waiting();
  process.kill(r.bridge._debug().rt.hp.pid); await run;
  const crashed = await resume(r); assert.match(crashed[0], LOST); assert.ok(crashed.length <= 6, crashed.length + ' requests');
  // The same command, then the app is closed.
  r.asked.length = 0; const again = r.goal('resume'); await until(() => r.asked.length >= 2 && r.bridge.turnOf?.('a') !== null, 'the command runs again', 60_000); await wait(1500);
  await r.bridge.close(); await again.catch(() => {}); r.open();
  const closed = await resume(r); assert.match(closed[0], LOST); assert.ok(closed.length <= 6, closed.length + ' requests');
  assert.ok(!(await resume(r)).at(-1).slice(-3000).match(LOST), 'told once');
});
test('a command that ends while Resume starts is not waited for', { skip, timeout: 120_000 }, async t => {
  const r = await live(t, SLEEP + '60'); const run = r.goal('Build it'); await r.waiting();
  await r.bridge.goalControl({ chatId: 'a', action: 'pause' }); await run;
  const gw = r.bridge._debug().rt.gw, rpc = gw.rpc.bind(gw), sessionId = r.bridge.sessionOf('a'); let done = false;
  gw.rpc = async (m, ...a) => { if (!done && m === 'session/projections') { done = true;
    const rows = await new Promise(ok => { const s = gw.openStream('job/list', { request: { sessionId } }, { onItem: v => { ok(v.jobs); s.close(); }, onError: () => ok([]) }); });
    await rpc('job/kill', { request: { sessionId, jobId: rows.find(j => j.status === 'running').id } }); await wait(1500); } return rpc(m, ...a); };
  const asked = await resume(r); assert.ok(done); assert.ok(asked.length <= 6, asked.length + ' requests');
});
