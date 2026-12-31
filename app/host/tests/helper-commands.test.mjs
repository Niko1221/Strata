// A helper or a scheduled task whose background command still runs is told once and can wait for it. A command that is ended all the same is named to the chat and in the task.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { openBridge, skip, wait } from './helpers/goals-rig.mjs';
import { LINE, finish, rig } from './helpers/plans-rig.mjs';
import { ChildProjector } from '../server/agent/children.mjs';
import { createAgentTaskRunner } from '../server/agent/task-run.mjs';
import { createTaskService } from '../server/tasks.mjs';

/** A slow command in the shell of this system: it sleeps, writes a file and says that it is ready. */
const win = process.platform === 'win32', SHELL = win ? 'pwsh' : 'bash';
const slow = (seconds, file) => (win ? `Start-Sleep -Seconds ${seconds}; Set-Content ${file} built; 'BUILD-OK'` : `sleep ${seconds}; echo built > ${file}; echo BUILD-OK`);
const textOf = m => typeof m?.content === 'string' ? m.content : (m?.content ?? []).map(p => p.text ?? '').join('\n');
/** A model that starts a slow command. CHAT hands the work to a helper; PATIENT waits as it is told, HASTY only repeats its words, BOTH starts two and waits for both,
 * SHORT and AGAIN report before they are asked; then SHORT has a short word only and AGAIN writes the report again when it is told to. INSIDE is SHORT with a command that ends before anybody asks.
 * NEXT gives SHORT a second task while the notice of the first one is on its way. LATE writes its report until after the end of its command. ENDLESS is PATIENT with a command of a minute. SLOW: the chat still writes when its helper has ended. */
async function model(t, holdMs = 1500) {
  const requests = [], state = { slow: true };
  const server = createServer(async (req, res) => {
    let raw = ''; for await (const c of req) raw += c;
    if (req.method !== 'POST') { res.writeHead(200, { 'content-type': 'application/json' }); return res.end(JSON.stringify({ ok: true, data: [{ id: 'scripted-model' }] })); }
    const messages = JSON.parse(raw).messages, users = messages.filter(m => m.role === 'user').map(textOf), tools = messages.filter(m => m.role === 'tool').map(textOf), all = users.join('\n');
    requests.push({ users, tools });
    const what = /(PATIENT|HASTY|BOTH|SHORT|AGAIN|INSIDE|LATE|ENDLESS) ([a-z]+\.txt)/.exec(all), told = /Still running in the background: .*job_output with job_id "([^"]+)", wait true, timeout_ms (\d+)/.exec(all);
    let say = '', call = null;
    if (!what) say = 'ok';
    else if (/SECOND-TASK/.test(all)) say = 'HELLO second.';
    else if (/CHAT NEXT/.test(all) && tools.length === 1) { await wait(9000); call = ['send_message', { agent_id: /started subagent ([0-9a-f-]{36})/.exec(tools[0])[1], message: 'SECOND-TASK: say hello' }]; }   // the helper has ended by then
    else if (/CHAT/.test(all)) { if (tools.length) { if (/CHAT SLOW/.test(all) && state.slow) await wait(10_000); say = 'Noted.'; } else call = ['subagent', { description: 'Builder', prompt: what[0] }]; }
    else if (what[1] === 'BOTH' && tools.length) { const id = [...all.matchAll(/job_id "([^"]+)"/g)][tools.length - 2]?.[1]; if (id) call = ['job_output', { job_id: id, wait: true, timeout_ms: 600_000 }]; else say = 'Both builds run.'; }
    else if (/INSIDE|LATE/.test(what[1]) && tools.length) { const over = /background job/i.test(users.slice(1).join('\n')); if (what[1] === 'LATE' && !over) await wait(9000); say = over ? 'The tests ended well.' : 'FULL-REPORT: port 5173, /login gives 500.'; }
    else if (/SHORT|AGAIN/.test(what[1]) && tools.length) say = all.includes('Still running in the background') && !(what[1] === 'AGAIN' && /write your whole report again/.test(all)) ? 'Nothing to add.' : 'FULL-REPORT: port 5173, /login gives 500.';
    else if (!tools.length) call = [SHELL, { description: 'Build', command: slow(/PATIENT|BOTH|INSIDE|LATE/.test(what[1]) ? 5 : 60, what[2]), run_in_background: true }];
    else if (tools.length > 1) say = `REPORT: ${/BUILD-OK/.test(tools.at(-1)) ? 'the build is good' : 'no result'}.`;
    else if (told && /PATIENT|ENDLESS/.test(what[1])) call = ['job_output', { job_id: told[1], wait: true, timeout_ms: Number(told[2]) }];
    else say = 'The build still runs. I wait for the notice.';
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    const send = (delta, finish_reason = null) => res.write(`data: ${JSON.stringify({ id: 'c', object: 'chat.completion.chunk', created: 0, model: 'scripted-model', choices: [{ index: 0, delta, finish_reason }] })}\n\n`);
    send({ role: 'assistant', content: say });
    if (call) send({ tool_calls: [call, ...what?.[1] === 'BOTH' && call[0] === SHELL ? [[SHELL, { ...call[1], command: slow(9, `second-${what[2]}`) }]] : []].map(([name, args], index) => ({ index, id: `call_${requests.length}_${index}`, type: 'function', function: { name, arguments: JSON.stringify(args) } })) });
    send({}, call ? 'tool_calls' : 'stop'); res.end('data: [DONE]\n\n');
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const dir = mkdtempSync(join(tmpdir(), 'hcmd-')), open = () => openBridge({ url: `http://127.0.0.1:${server.address().port}/v1` }, dir, { holdMs }), r = open();
  let last = r; const again = async () => { await last.bridge.close(); state.slow = false; return last = open(); };   // the app is closed and opened again
  t.after(async () => { try { await last.bridge.close(); } catch { /* closed */ } server.closeAllConnections(); server.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });
  return Object.assign(r, { requests, again, has: f => existsSync(join(r.ws, f)) });
}
/** What the chat with this word reads at the end of its helper. */
const notice = (r, word) => r.requests.filter(q => q.users.some(u => u.includes('CHAT ' + word))).flatMap(q => q.users).findLast(u => /^Background subagent/m.test(u)) ?? '';
const row = out => out.filter(f => f.type === 'agent').at(-1).agent;

test('a helper is told that its command still runs, waits for it and reports the result, also with two commands', { skip, timeout: 180_000 }, async t => {
  const r = await model(t), { out, done } = r.say('c', 'CHAT PATIENT helper.txt'), both = r.say('d', 'CHAT BOTH build.txt'); await done; await both.done;
  assert.ok(r.has('helper.txt'), 'the command came to its end');
  assert.match(notice(r, 'PATIENT'), /REPORT: the build is good/); assert.doesNotMatch(notice(r, 'PATIENT'), /was stopped before its end/);
  assert.deepEqual([r.has('build.txt'), r.has('second-build.txt')], [true, true], 'both commands came to their end'); assert.doesNotMatch(notice(r, 'BOTH'), /was stopped before its end/);
  assert.equal(r.requests.filter(q => q.users.some(u => /Still running in the background.*helper\.txt/.test(u)) && q.tools.length === 1).length, 1, 'told once');
  assert.equal(JSON.stringify(row(out).steps).split('REPORT').length, 2, 'the log holds the closing words once');
});

test('a helper that finishes all the same: the chat and the row of the helper name the command that was stopped, and the chat reads a report from before', { skip, timeout: 180_000 }, async t => {
  const r = await model(t), { out, done } = r.say('c', 'CHAT HASTY never.txt'), short = r.say('d', 'CHAT SHORT never.txt'); await done; await short.done;
  assert.match(notice(r, 'SHORT'), /Nothing to add\.[\s\S]*it had written:\nFULL-REPORT: port 5173[\s\S]*so it was stopped before its end/);
  assert.ok(notice(r, 'HASTY').includes(`Its background command "${slow(60, 'never.txt')}`), 'the command is named');
  assert.match(notice(r, 'HASTY'), /I wait for the notice\.\n?Its background command [^\n]*never\.txt[^\n]* still ran when it finished, so it was stopped before its end\. No result of it will come\./);
  const steps = row(out).steps.filter(s => s.verb === 'Stopped a background task'); assert.equal(steps.length, 1, 'one line for one command'); assert.match(steps[0].target, /never\.txt/);
  assert.equal(r.has('never.txt'), false);
});

test('the chat reads the report of a helper whose command ended before anybody asked, and of one that got its next task at once', { skip, timeout: 180_000 }, async t => {
  const inside = await model(t, 40_000), late = inside.say('d', 'CHAT LATE late.txt'); await inside.say('c', 'CHAT INSIDE early.txt').done; await late.done;
  assert.match(notice(inside, 'INSIDE'), /The tests ended well\.[\s\S]*it had written:\nFULL-REPORT: port 5173/); assert.ok(inside.has('early.txt'));
  assert.match(notice(inside, 'LATE'), /The tests ended well\.[\s\S]*it had written:\nFULL-REPORT: port 5173/, 'the command ended while the report was being written');
  const next = await model(t); await next.say('c', 'CHAT NEXT SHORT never.txt').done;
  assert.ok(next.requests.some(q => q.users.some(u => /SECOND-TASK/.test(u))), 'the helper got its next task');
  const read = next.requests.filter(q => q.users.some(u => u.includes('CHAT NEXT'))).flatMap(q => q.users).find(u => /Nothing to add/.test(u));
  assert.match(read, /it had written:\nFULL-REPORT: port 5173[\s\S]*never\.txt[^\n]* still ran when it finished/);
});

test('the app is closed before the chat reads of its helper: afterwards it reads the whole notice, or that no report will come', { skip, timeout: 180_000 }, async t => {
  const r = await model(t), first = [r.say('c', 'CHAT SLOW SHORT never.txt'), r.say('d', 'CHAT ENDLESS never.txt')];
  const until = async check => { for (const end = Date.now() + 60_000; !check() && Date.now() < end;) await wait(100); assert.ok(check()); };
  const helper = word => r.requests.filter(q => q.users.some(u => u.includes(word)) && !q.users.some(u => u.includes('CHAT')));
  await until(() => helper('SHORT').some(q => q.users.some(u => /Still running in/.test(u)))); await until(() => helper('ENDLESS').some(q => q.tools.length)); await wait(1500);
  const next = await r.again(); await Promise.all(first.map(x => x.done)); await next.say('c', 'What became of it?').done; await next.say('d', 'And of this?').done;
  assert.match(notice(r, 'SLOW'), /Nothing to add\.[\s\S]*it had written:\nFULL-REPORT: port 5173[\s\S]*never\.txt[^\n]* still ran when it finished/);
  const last = word => r.requests.filter(q => q.users.some(u => u.includes('CHAT ' + word))).at(-1).users.join('\n');
  assert.match(last('ENDLESS'), /The assistant was closed or restarted before helper [0-9a-f-]{36} finished: no report will come/); assert.doesNotMatch(last('SLOW'), /The assistant was closed or restarted before/);
  await (await r.again()).say('c', 'And now?').done; assert.match(last('SLOW'), /And now\?/); assert.deepEqual([last('SLOW').split('it had written:').length, last('SLOW').match(/^Background subagent/gm).length], [2, 1], 'the notice stands there once, also after one more start');
});

test('a scheduled task waits for its command in the same way, and names one that was stopped', { skip, timeout: 180_000 }, async t => {
  const r = await model(t), run = createAgentTaskRunner({ agent: r.bridge, workspace: r.ws, choice: () => ({ instanceId: 'inst-1' }) });
  const service = createTaskService({ read: () => [], write: () => {}, run }); t.after(() => service.close());
  const go = async prompt => { const { id } = service.put({ title: prompt, prompt, frequency: 'daily', at: '09:00', timeZone: 'UTC', mode: 'bypass' }); await service.execute(id); return service.list().find(x => x.id === id); };
  const good = await go('PATIENT task.txt');
  assert.equal(good.status, 'done'); assert.ok(r.has('task.txt')); assert.match(good.output, /for the notice\.\n\nREPORT: the build is good/); assert.deepEqual(good.stoppedCommands, []);
  const hasty = await go('HASTY never.txt');
  assert.equal(hasty.status, 'done'); assert.equal(hasty.stoppedCommands.length, 1); assert.ok(hasty.stoppedCommands[0].startsWith(slow(60, 'never.txt')), hasty.stoppedCommands[0]);
  await wait(300); assert.equal(r.has('never.txt'), false);
  const again = await go('AGAIN never.txt'); assert.equal(again.output.split('FULL-REPORT').length, 2, 'the report stands once');
});

test('a list whose points are done by helpers: the report comes into the round that asked for it, so the point can be called complete at once', { skip, timeout: 120_000 }, async t => {
  const r = await rig(t, ({ step, results, later }) => !step ? (results.length ? wait(1200).then(() => 'REPORT: written.') : ['write', { file_path: `${Math.random()}.txt`, content: 'x' }])
    : !results.length ? ['subagent', { description: 'Point ' + step, prompt: 'Write the note.' }] : /REPORT: written/.test(later) ? finish(results.slice(1)) : 'I wait for the helper.');
  const frames = await r.say('goalCommand', { line: LINE });
  assert.equal(r.states(), 'done done done done'); assert.equal(r.seen.filter(text => /^Error/.test(text)).length, 0, r.seen.join('\n'));
  assert.equal(frames.filter(f => f.type === 'goal').at(-1).goal.round, 1, 'one round for a point');
});

test('the log of a helper holds a streamed reply once and one that was not streamed too', () => {
  const cp = new ChildProjector({ id: 'c' }), chunk = (type, text) => cp.consume({ type: 'assistant-stream', frame: { type: 'chunk', chunk: { type, text } } });
  const message = text => cp.consume({ type: 'event', event: { type: 'assistant/message', time: 1, data: { message: { content: [{ type: 'text', text }] } } } });
  const long = 'word '.repeat(600).trim();
  for (const part of long.match(/[\s\S]{1,50}/g)) chunk('text-delta', part);
  message(long); const n = cp.steps.length;
  cp.consume({ type: 'event', event: { type: 'tool/call', time: 2, data: { callId: 'a', name: 'read', arguments: '{}' } } });
  message('Not streamed.');
  assert.equal(cp.steps.length, n + 2); assert.deepEqual(cp.steps.at(-1), { said: 'Not streamed.' });
  assert.ok(cp.steps.slice(0, n).map(s => s.said).join('').length <= long.length);
  chunk('reasoning-delta', 'Let me see. '); message('Only the thoughts were streamed.');
  assert.deepEqual(cp.steps.slice(-2), [{ said: 'Let me see. ' }, { said: 'Only the thoughts were streamed.' }]);
});

test('the log of a helper: a reply that came in part, broke off or follows another one', () => {
  const make = () => { const cp = new ChildProjector({ id: 'c' }), event = (type, data) => cp.consume({ type: 'event', event: { type, time: 1, data } });
    return { event, chunk: text => cp.consume({ type: 'assistant-stream', frame: { type: 'chunk', chunk: { type: 'text-delta', text } } }), message: text => event('assistant/message', { message: { content: text ? [{ type: 'text', text }] : [] } }), said: () => cp.steps.map(s => s.said) }; };
  let r = make(); r.chunk('ends well.'); r.message('The whole report ends well.'); assert.deepEqual(r.said(), ['The whole report ends well.']);
  r = make(); r.chunk('Half a rep'); r.event('assistant/attempt', {}); r.message('The second attempt.'); assert.deepEqual(r.said(), ['The second attempt.']);
  r = make(); r.chunk('\n'); r.message(''); r.message('Not streamed.'); assert.deepEqual(r.said(), ['Not streamed.']);
  r = make(); for (const x of ['First reply.', 'Second reply.']) { r.chunk(x.slice(0, 5)); r.chunk(x.slice(5)); r.message(x); } assert.deepEqual(r.said(), ['First reply.', 'Second reply.']);
  // the first word of a reply comes before the event of its step, and a turn that broke off is followed by a new one
  r = make(); r.chunk('Hel'); r.event('turn/start', {}); r.event('step/start', {}); r.chunk('lo.'); r.message('Hello.'); assert.deepEqual(r.said(), ['Hello.']);
  r = make(); r.chunk('Half a rep'); r.event('turn/end', { reason: { kind: 'aborted' } }); r.chunk('The new '); r.event('turn/start', {}); r.chunk('turn.'); r.message('The new turn.'); assert.deepEqual(r.said(), ['Half a rep', 'The new turn.']);
});

test('the log of a helper: one line for a stopped command, and none that runs on after the app was closed', () => {
  const start = () => { const cp = new ChildProjector({ id: 'c' }), event = (type, data) => cp.consume({ type: 'event', event: { type, time: 1, data } });
    event('tool/call', { callId: 'a', name: 'pwsh', arguments: '{"command":"npm run dev"}' }); event('tool/result', { message: { toolCallId: 'a', content: [{ type: 'text', text: 'started background job pwsh-1' }] } }); return { cp, event }; };
  const end = { jobId: 'pwsh-1', cause: 'teardown', status: 'killed', label: 'npm run dev' };
  let { cp, event } = start(); assert.equal(cp.steps[0].verb, 'Running in the background');
  event('job/settled', end); assert.deepEqual(cp.steps.map(s => s.verb), ['Stopped a background task']);
  ({ cp, event } = start()); for (let i = 0; i < 20; i++) event('tool/call', { callId: 'r' + i, name: 'read', arguments: '{}' });
  event('job/settled', end); assert.deepEqual([cp.steps.at(-1).verb, cp.steps.at(-1).target], ['Stopped a background task', 'npm run dev']);
  ({ cp, event } = start()); event('turn/end', { reason: { kind: 'interrupted' } }); assert.equal(cp.steps[0].verb, 'Ran a command');
});
