/**
 * The card of a command says how the command really ended: in the foreground, in the background, after its turn, and when nobody can know it.
 * The live tests use the real Harness and a small scripted model; the others feed the events by hand. The page's side: page-command-cards.test.mjs.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { chatLifecycle } from '../server/agent/chat-lifecycle.mjs';
import { JOB_LOST, TurnProjector, jobEnd, shellEnd } from '../server/agent/events.mjs';
import { ChildProjector } from '../server/agent/children.mjs';
import { Proof as GoalProof } from './helpers/goal-rounds.mjs';
import { failedCheck } from '../server/agent/plugins/strata-gate.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';

const skip = !process.env.STRATA_HARNESS_DIR || !resolveHarness({ env: process.env }).ok ? 'STRATA_HARNESS_DIR is not set to a built Harness' : false;
const live = { skip, timeout: 200_000 };
const wait = ms => new Promise(r => setTimeout(r, ms));
const until = async (fn, what, ms = 40_000) => { for (const end = Date.now() + ms; Date.now() < end; await wait(50)) if (fn()) return; assert.fail('waited too long: ' + what); };
const win = process.platform === 'win32', shell = win ? 'pwsh' : 'bash';
const node = code => `${win ? '& ' : ''}'${process.execPath}' -e "${code}"`;
const textOf = m => typeof m.content === 'string' ? m.content : (m.content ?? []).map(p => p.text ?? '').join('');

/** A command that was ended holds its folder a moment longer. */
async function clean(dir) { for (let i = 0; ; i++) try { return rmSync(dir, { recursive: true, force: true }); } catch (e) { if (i > 100) throw e; await wait(200); } }

/** `steps` are named by the newest "DO name" of the person: a text, [tool, arguments], or a function of the results so far that gives one of them. */
async function rig(t, steps) {
  const asked = [];
  const server = createServer(async (req, res) => {
    let raw = ''; for await (const c of req) raw += c;
    if (req.method === 'GET') return res.end(JSON.stringify({ object: 'list', data: [{ id: 'm', object: 'model' }] }));
    const { messages = [], tools } = JSON.parse(raw), from = messages.findLastIndex(m => m.role === 'user' && textOf(m).includes('DO '));
    const later = messages.slice(from + 1), results = later.filter(m => m.role === 'tool').map(textOf);
    let act = !tools?.length ? 'Title' : later.some(m => m.role === 'user' && /^background job /.test(textOf(m))) ? 'I saw the end.' : steps[/DO (\w+)/.exec(textOf(messages[from]))[1]][results.length] ?? 'ok';
    asked.push(messages.map(textOf)); if (typeof act === 'function') act = await act(results);
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    const send = (delta, finish_reason = null) => res.write('data: ' + JSON.stringify({ id: 'x', object: 'chat.completion.chunk', created: 0, model: 'm', choices: [{ index: 0, delta, finish_reason }] }) + '\n\n');
    if (typeof act === 'string') send({ role: 'assistant', content: act });
    else send({ role: 'assistant', content: '', tool_calls: [{ index: 0, id: 'call_' + messages.length, type: 'function', function: { name: act[0], arguments: JSON.stringify(act[1]) } }] });
    send({}, typeof act === 'string' ? 'stop' : 'tool_calls'); res.end('data: [DONE]\n\n');
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const dir = mkdtempSync(join(tmpdir(), 'strata-cards-')), ws = join(dir, 'ws'), ends = [], frames = []; mkdirSync(ws); let life, trashed = false;
  const bridge = createAgentBridge({ dataDir: join(dir, 'data'), localInstances: () => [{ id: 'i', label: 'S', baseUrl: `http://127.0.0.1:${server.address().port}/v1`, modelId: 'm', context: 32768, slots: 1 }], connections: () => [], env: process.env, lifecycle: () => life, onCard: (chatId, card) => ends.push({ chatId, ...card }) });
  life = chatLifecycle({ dataDir: join(dir, 'data'), agent: bridge, library: { deleted: () => false, has: () => true, summary: () => ({ trashedAt: trashed ? 1 : null }) }, discard() {}, log() {} });
  const trash = on => life.transition('a', on, async () => { trashed = on; });
  t.after(async () => { await bridge.close(); await life.close(); server.closeAllConnections(); await new Promise(r => server.close(r)); await clean(dir); });
  const send = message => bridge.runTurn({ chatId: 'a', message, workspacePath: ws, mode: 'bypass', onFrame: f => frames.push(f) });
  /** The command with this description as the page shows it now. */
  const card = name => frames.findLast(f => f.type === 'agent-tool' && f.tool.args?.description === name).tool;
  return { bridge, ends, send, card, asked, trash };
}
const run = (command, description, more = {}) => [shell, { command, description, ...more }];
const background = { run_in_background: true };
const job = text => /background job ([\w-]+)/.exec(text)[1];

test('live: a failed command with a long output is failed on its card (N37, N63), and the end of a background command is there when the model read it or stopped it (N64, N103), also when only a program in it failed', live, async t => {
  let read = '';
  const r = await rig(t, { one: [
    run(node("for(let i=0;i<2500;i++)console.log('step '+i+' done');process.exitCode=2"), 'long'),
    run(node('setTimeout(()=>process.exit(7),1500)'), 'build', background),
    x => ['job_output', { job_id: job(x[1]), wait: true, timeout_ms: 20000 }],
    run(node('setInterval(()=>{},1000)'), 'server', background),
    x => ['job_kill', { job_id: job(x[3]) }],
    async () => { await wait(1500); return ['glob', { pattern: '*.txt' }]; },
    run(node('process.exit(7)') + (win ? "; 'after'" : ''), 'inner', background),
    x => ['job_output', { job_id: job(x[6]), wait: true, timeout_ms: 20000 }],
    x => { read = x[7]; return 'ok'; },
  ] });
  await r.send('DO one');
  assert.deepEqual([r.card('long').state, r.card('long').exit], ['error', 2]);
  const build = r.card('build'), server = r.card('server');
  assert.deepEqual([build.state, build.verb, build.exit, build.background], ['error', 'The command failed', 7, null]);
  assert.match(build.result, /\[\w+, exit code: 7\]$/);
  assert.deepEqual([server.state, server.verb, server.background], ['done', 'Stopped a background task', null]);
  const inner = r.card('inner');
  assert.deepEqual([inner.state, inner.verb, inner.exit, inner.background], ['error', 'The command failed', 7, null]);
  if (win) assert.match(read, /\[a program in this command ended with exit code 7\]\n\[status: completed, exit code: 0; a program in this command ended with exit code 7\]$/, 'a notice without the output says it too');
  // Every command is a job of the Harness. The pages hear only of the ones that a card was handed over to.
  assert.deepEqual([r.ends.length, Object.keys(r.bridge.cardEnds('a').jobs).length], [3, 3]);
});

test('live: a command that ends after its reply is told to the pages, and to a page that asks later; one that dies with the Harness is not known (screen 21)', live, async t => {
  const r = await rig(t, { late: [run(node('setTimeout(()=>process.exit(5),2500)'), 'late', background)], open: [run(node('setInterval(()=>{},1000)'), 'open', background)] });
  await r.send('DO late');
  const late = r.card('late');
  assert.equal(late.verb, 'Running in the background');
  await until(() => r.ends.length, 'the end of the command');
  assert.deepEqual([r.ends[0].chatId, r.ends[0].job, r.ends[0].state, r.ends[0].exit], ['a', late.background, 'error', 5]);
  assert.equal(r.bridge.cardEnds('a').jobs[late.background].state, 'error');
  await until(() => r.bridge.wokenTurns().length && !r.bridge.isRunning('a'), 'the reply about it');
  await r.send('DO open');
  assert.equal(r.bridge.cardEnds('a').jobs[r.card('open').background], null, 'it runs');
  await r.bridge.closeRuntime();
  assert.deepEqual(r.bridge.cardEnds('a').jobs[r.card('open').background], JOB_LOST);
  assert.equal(r.ends.length, 2, 'every end is told once');
});

test('live: Trash ends the background commands, also one that ends a second later (not on Windows, which ends it by force), and their cards say so at once after Undo', live, async t => {
  const r = await rig(t, { open: [run(node('setInterval(()=>{},1000)'), 'open', background), run(node('setInterval(()=>{},1000)'), 'twin', background), run(node("process.on('SIGTERM',()=>setTimeout(()=>process.exit(),1000));setInterval(()=>{},1000)"), 'slow', background)] });
  await r.send('DO open'); await wait(300);   // the last one listens
  const jobs = ['open', 'twin', 'slow'].map(x => r.card(x).background), stopped = Array(3).fill('Stopped a background task'), before = r.asked.length;
  assert.deepEqual(jobs.map(j => r.bridge.cardEnds('a').jobs[j]), [null, null, null], 'they run');
  await r.trash(true); assert.deepEqual(jobs.map(j => r.bridge.cardEnds('a').jobs[j]?.verb), stopped); await r.trash(false);
  assert.deepEqual([r.ends.map(e => e.job).sort(), r.ends.map(e => e.verb)], [jobs.toSorted(), stopped], 'told once');
  await wait(1500); assert.deepEqual([r.asked.length, r.bridge.isRunning('a')], [before, false], 'the end of a command starts no reply after the Undo');
  await r.send('DO open'); assert.deepEqual(r.asked[before].map(x => x.split('session archived').length - 1).filter(Boolean), [3], 'the next message tells each end, once');
});

const ev = (type, data) => ({ type: 'event', event: { type, data, time: 1, seq: 1 } });
const call = (p, id, command) => p.consume(ev('tool/call', { callId: id, name: 'pwsh', arguments: JSON.stringify({ command }) }));
const answer = (p, id, text) => p.consume(ev('tool/result', { message: { source: { callId: id }, toolCallId: id, content: [{ type: 'text', text }] }, callId: id }));
const ended = (p, jobId, status, detail) => p.consume(ev('job/settled', { jobId, status, detail }));
const last = frames => frames.findLast(f => f.type === 'agent-tool').tool;

test('the lines about a program inside the command: failed with its number, or not known', () => {
  const one = (id, text) => { const p = new TurnProjector(); call(p, id, 'x'); return last(answer(p, id, text)); };
  const red = one('a', 'after\n[a program in this command ended with exit code 7]');
  assert.deepEqual([red.state, red.exit, red.unsure], ['error', 7, undefined]);
  const cut = one('b', 'x\n[a program in this command was stopped before its end; its exit code is not known]');
  assert.deepEqual([cut.state, cut.unsure, cut.verb, cut.exit], ['error', true, 'Ran a command', undefined]);
  const crash = one('c', 'x\n[exit code: 3221225786]');
  assert.deepEqual([crash.state, crash.exit], ['error', 3221225786]);
  assert.equal(one('e', '[a program in this command ended with exit code 7]\nall is well').state, 'done', 'only the last line counts');
  assert.equal(shellEnd('read', { content: [{ text: '[exit code: 1]' }] }), null);
  // The same in the background, from the detail of the end (strata-results.mjs, tellEnds).
  const end = (status, detail) => { const e = jobEnd({ status, detail }); return [e.state, e.exit, !!e.unsure, e.verb]; };
  assert.deepEqual(end('completed', 'exit code: 0; a program in this command ended with exit code 7'), ['error', 7, false, 'The command failed']);
  assert.deepEqual(end('completed', 'exit code: 0; a program in this command was stopped before its end; its exit code is not known'), ['error', undefined, true, 'Ran a command']);
  assert.deepEqual(end('completed', 'exit code: 1; a program in this command was stopped before its end; its exit code is not known'), ['error', 1, false, 'The command failed']);
  assert.deepEqual(end('completed', 'exit code: 0'), ['done', 0, false, 'Ran a command']);
  assert.deepEqual(end('killed', 'killed before exit; a program in this command ended with exit code 7'), ['error', 7, false, 'The command failed'], 'it had failed before it was stopped');
  assert.deepEqual(end('killed', 'killed before exit; it said exit code: 1'), ['done', undefined, false, 'Stopped a background task'], 'the words of the model are no end');
  // The goal gate and the proof read the same from the notice alone.
  const command = 'node --test sum.test.mjs; Get-Date', log = [ev('tool/call', { callId: 'a', name: 'pwsh', arguments: JSON.stringify({ command }) }), ev('tool/result', { message: { toolCallId: 'a', content: [{ type: 'text', text: 'started background job pwsh-1' }] } }),
    ev('user/message', { source: { kind: 'tool-jobs' }, content: [{ type: 'text', text: `background job pwsh-1 (pwsh: ${command}) finished [status: completed, exit code: 0; a program in this command ended with exit code 1]. Read its output with job_output.` }] })].map(x => x.event), proof = new GoalProof();
  for (const e of log) proof.observe(e);
  assert.equal(proof.failed, true); assert.equal(failedCheck(log), 'a program in this command ended with exit code 1, background job pwsh-1');
});

test('a background command: running until it ends, also when it ends before its own result line; a failed row goes only when the command worked', () => {
  const p = new TurnProjector();
  call(p, 'a', 'npm test'); answer(p, 'a', 'red\n[exit code: 1]');
  call(p, 'b', 'npm test');
  const started = answer(p, 'b', '[still running after 120000ms; moved to background job pwsh-1]\nThe command keeps running.').filter(f => f.type === 'agent-tool');
  assert.deepEqual([last(started).verb, last(started).background, started.length], ['Running in the background', 'pwsh-1', 1], 'the failed row stays while nobody knows');
  const end = ended(p, 'pwsh-1', 'completed', 'exit code: 0');
  assert.deepEqual(end.map(f => [f.tool.id, f.tool.state, !!f.tool.superseded]), [['b', 'done', false], ['a', 'error', true]]);
  assert.deepEqual(ended(p, 'pwsh-1', 'completed', 'exit code: 0'), [], 'told once');
  call(p, 'c', 'quick'); assert.deepEqual(ended(p, 'pwsh-2', 'failed', 'exit code: 3221225786'), []);
  const quick = last(answer(p, 'c', 'started background job pwsh-2'));
  assert.deepEqual([quick.state, quick.exit, quick.background], ['error', 3221225786, null]);
  call(p, 'd', 'echo'); assert.equal(last(answer(p, 'd', 'the log says: started background job pwsh-9')).background, undefined, 'words in an output start nothing');
  const MOVED = '[still running after 120000ms; moved to background job pwsh-77]\nThe command keeps running in the background. You will be notified when it finishes.';
  call(p, 'e', 'Get-Content notes.log'); assert.equal(last(answer(p, 'e', `old line\n${MOVED}\nmore\nlast line`)).verb, 'Ran a command', 'a log that quotes the sentence');
  call(p, 'f', 'npm run dev'); assert.equal(last(answer(p, 'f', 'started background job pwsh-8\n[Ignored, not an argument of pwsh: cwd. It has: command.]')).background, 'pwsh-8');
});

test('a red row stays when the same command is repeated in the background and only stopped', () => {
  const p = new TurnProjector();
  call(p, 'a', 'npm test'); answer(p, 'a', '3 failed\n[exit code: 1]'); call(p, 'b', 'npm test'); answer(p, 'b', 'started background job pwsh-1');
  assert.deepEqual(ended(p, 'pwsh-1', 'killed', 'killed before exit').map(f => [f.tool.id, f.tool.verb]), [['b', 'Stopped a background task']]);
  assert.equal(p.tools.get('a').card.superseded, undefined);
});

test('a helper: the step of a background command says that it runs, then how it ended', () => {
  const c = new ChildProjector({ id: 'h' }), step = () => [...c.tools.values()].at(-1).step.verb;
  call(c, 'a', 'npm test'); answer(c, 'a', 'started background job pwsh-3');
  assert.equal(step(), 'Running in the background');
  ended(c, 'pwsh-3', 'failed', 'exit code: 1');
  assert.equal(step(), 'The command failed');
  call(c, 'b', 'quick'); ended(c, 'pwsh-4', 'completed', 'exit code: 1'); answer(c, 'b', 'started background job pwsh-4');
  assert.equal(step(), 'The command failed', 'it ended before its own result line');
  call(c, 'd', 'npm run dev'); answer(c, 'd', 'started background job pwsh-5'); c.consume(ev('job/settled', { jobId: 'pwsh-5', status: 'killed', cause: 'teardown', label: 'npm run dev' }));
  assert.equal(c.agent().steps.filter(s => s.verb === 'Stopped a background task').length, 1, 'one row, not two');
});

test('two replies of one turn do not run together when a tool call stands between them (N92)', () => {
  const p = new TurnProjector({ catchUp: true }), out = []; p.catchUp = true;
  const say = (id, text, tool) => out.push(...p.consume(ev('assistant/message', { attemptId: id, message: { content: [...(text ? [{ type: 'text', text }] : []), ...(tool ? [{ type: 'tool-call' }] : [])] } })));
  say('1', 'I will report when it is finished.', true); say('2', '', true); say('3', 'REAL REPORT: it failed.');
  assert.equal(out.filter(f => f.type === 'delta').map(f => f.text).join(''), 'I will report when it is finished.\n\nREAL REPORT: it failed.');
});

test('a question of the assistant has words of its own, not the raw data (N123)', () => {
  const card = last(new TurnProjector().consume(ev('tool/call', { callId: 'q', name: 'ask_user_question', arguments: JSON.stringify({ questions: [{ question: 'Red or blue?', options: [] }] }) })));
  assert.deepEqual([card.verb, card.effect, card.preview], ['Asking you a question', 'Asks you a question.', 'Red or blue?']);
});
