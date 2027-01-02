import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';
import { apply, detectExternalChanges, workingBrief } from '../server/agent/plugins/strata-working-memory.mjs';
import { buildProfile } from '../server/agent/profile.mjs';
import { certain } from '../server/agent/task-continuity.mjs';

const event = (type, seq, data) => ({ type, seq, time: Date.UTC(2026, 10, 19) + seq, data });
const user = text => ({ role: 'user', source: { kind: 'user', rpcId: 'request' }, content: [{ type: 'text', text }] });
const recall = text => ({ ...user(text), source: { kind: 'strata-working-memory' } });
const sample = [
  event('user/message', 1, user('Update the report after approval.')),
  event('tool/call', 2, { callId: 'r1', name: 'read', arguments: '{"file_path":"report.md"}' }),
  event('tool/result', 3, { message: { toolCallId: 'r1', isError: false, content: [{ type: 'text', text: 'private file contents' }] } }),
  event('todo/write', 4, { todos: [{ content: 'Wait for approval', status: 'pending' }] }),
  event('user/message', 5, user('Keep the current heading.')),
  event('user/message', 6, recall('Do not remember this memory.')),
  event('tool/call', 7, { callId: 'j1', name: 'pwsh', arguments: { description: 'Run report checks', command: 'private command text' } }),
  event('turn/end', 8, { reason: { kind: 'aborted' } }),
];

test('the brief states open work and a call that broke off, repeats no request and no ended call, and gives no order to read again', () => {
  const brief = workingBrief(sample);
  assert.match(brief, /Open task .*Wait for approval/);
  assert.match(brief, /Last recorded turn .*aborted/);
  assert.match(brief, /Tool call without a recorded result \(look whether it took effect before you repeat it\) .*Run report checks/);
  assert.doesNotMatch(brief, /private|Do not remember this memory/);
  assert.doesNotMatch(brief, /Update the report|Keep the current heading|report\.md|Before changing/, 'the chat itself, or its summary, still shows these');
  assert.doesNotMatch(brief, /Not changed since/, 'nobody looked');
  assert.match(workingBrief(sample, [], [], 'a.txt, b.txt'), /Not changed since you last read or wrote them: a\.txt, b\.txt\. What you saw of them still holds\./);
  assert.equal(workingBrief([sample[0]]), '', 'ordinary conversation has no working brief');
  assert.equal(workingBrief([sample[0], sample[7]], [], [], 'a.txt'), '', 'a stopped turn with nothing open needs none either');
});

test('the brief stays bounded for noisy, multibyte and legacy event logs', () => {
  const work = [];
  for (let n = 0; n < 1200; n++) work.push(event('tool/call', n, { callId: String(n), name: 'edit', arguments: { file_path: '測'.repeat(390) + n } }));
  work.push(event('tool/call', 10_000, { callId: 'legacy', name: 'read', arguments: '[malformed' }));
  const changes = Array.from({ length: 9 }, (_, n) => ({ path: '測'.repeat(200) + n, status: 'modified', summary: 'L1: x' }));
  const brief = workingBrief([sample[0], sample[3], ...work], [], changes);
  assert.match(brief, /External file change on disk/);
  assert.match(brief, /Wait for approval/);
  assert(Buffer.byteLength(brief, 'utf8') <= 3000);
});

test('the plugin only adds a brief to an existing human turn in its own session', async () => {
  let hook;
  const jobs = { list: id => [
    { id: 'job-own', owner: id, status: 'running', label: 'Build reports' },
    { id: 'job-other', owner: 'different-chat', status: 'running', label: 'Foreign work' },
    { id: 'job-done', owner: id, status: 'done', label: 'Finished work' },
  ] };
  apply({ jobs, on: (name, fn) => { assert.equal(name, 'agent/pre-step'); hook = fn; } });
  const request = user('Continue.');
  const input = { agent: { session: { id: 'one-chat', header: {}, log: sample } }, messages: [request], step: 1, signal: new AbortController().signal };
  const allow = messages => async () => ({ kind: 'enter', messages });
  const projected = await hook(input, allow([request]));
  assert.equal(projected.messages.length, 2);
  assert.equal(projected.messages[0].source.kind, 'strata-working-memory');
  assert.equal(projected.messages[1], request);
  assert.match(projected.messages[0].content[0].text, /Active job in this session .*job-own/);
  assert.doesNotMatch(projected.messages[0].content[0].text, /job-other|job-done/);
  assert.deepEqual(await hook({ ...input, step: 2 }, allow([])), { kind: 'enter', messages: [] });
  assert.deepEqual(await hook(input, allow([recall('old')])), { kind: 'enter', messages: [recall('old')] });
  assert.deepEqual(await hook({ ...input, agent: { session: { header: { parentSession: 'parent' }, log: sample } } }, allow([request])), { kind: 'enter', messages: [request] });
});

test('short messages after some work get no note that repeats the chat',async () => {
  let hook; apply({ jobs: { list: () => [] }, on: (_, fn) => { hook = fn; } });
  const log = [...sample.slice(0, 5)], session = { id: 'c', header: {}, log }, add = (type, data) => log.push(event(type, log.length + 1, data));
  add('turn/end', { reason: { kind: 'completed' } });
  const notes = async () => {
    const request = user('Is it fine?'), { messages } = await hook({ agent: { session }, messages: [request], step: 1, signal: new AbortController().signal }, async () => ({ kind: 'enter', messages: [request] }));
    for (const m of messages) add('user/message', m);
    add('turn/end', { reason: { kind: 'completed' } });
    return messages.length - 1;
  };
  for (let i = 0; i < 12; i++) assert.equal(await notes(), 0, `message ${i + 1}`);
  add('turn/end', { reason: { kind: 'aborted' } });
  assert.deepEqual([await notes(), await notes(), await notes()], [1, 0, 0], 'one after a turn that broke off');
});

test('a file that was read in part: the note about a change names the changed line and no other', t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-part-')), file = join(dir, 'a.txt'); t.after(() => rmSync(dir, { recursive: true, force: true }));
  const rows = Array.from({ length: 400 }, (_, i) => 'row ' + (i + 1)), lines = rows.slice(199, 219).map((text, i) => ({ number: 200 + i, text }));
  rows[209] = 'changed'; writeFileSync(file, rows.join('\n'));
  const result = data => ({ type: 'tool/result', seq: 2, time: Date.now() - 5000, data: { ...data, message: { toolCallId: 'r', isError: false, ...data.message } } });
  const text = `<path>${file}</path>\n<type>file</type>\n<content>\n${lines.map(l => `${l.number}: ${l.text}`).join('\n')}\n</content>`;
  for (const data of [{ meta: { path: file, lines } }, { message: { content: [{ type: 'text', text }] } }]) assert.equal(detectExternalChanges([result(data)])[0].summary, 'L210: changed');
});

test('a file that a command of the agent changed is not called an outside change, and it is told once', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-own-')), file = join(dir, 'a.txt'); t.after(() => rmSync(dir, { recursive: true, force: true }));
  writeFileSync(file, 'by the command\n');
  const log = [event('user/message', 1, user('Format it.')), { ...event('tool/result', 2, { message: { toolCallId: 'r', isError: false }, meta: { path: file, lines: ['before'] } }), time: Date.now() - 5000 },
    event('tool/call', 3, { callId: 's', name: 'pwsh', arguments: { command: 'format a.txt' } }), { ...event('tool/result', 4, { message: { toolCallId: 's', isError: false } }), time: Date.now() + 50 }, event('turn/end', 5, { reason: { kind: 'completed' } })];
  let hook; apply({ jobs: { list: () => [] }, on: (_, fn) => { hook = fn; } });
  const session = { id: 'c', header: {}, log }, request = user('Go on.');
  const told = async () => (await hook({ agent: { session }, messages: [request], step: 1, signal: new AbortController().signal }, async () => ({ kind: 'enter', messages: [request] }))).messages.filter(m => m !== request).map(m => m.content[0].text).join('\n');
  const first = await told(); assert.match(first, /a\.txt/); assert.match(first, /File changed since you last read it/); assert.doesNotMatch(first, /External file change/);
  assert.doesNotMatch(await told(), /changed since|External file change/);
  utimesSync(file, new Date(Date.now() + 60_000), new Date(Date.now() + 60_000)); assert.match(await told(), /External file change/, 'a later change by somebody else is one');
});

test('only a file that was looked at and is the same is called unchanged; one put back with its old time is a change', t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-same-')); t.after(() => rmSync(dir, { recursive: true, force: true }));
  const old = new Date(Date.now() - 86_400_000), file = name => join(dir, name), read = Date.now() - 5000;
  const seen = (name, lines) => ({ type: 'tool/result', seq: 1, time: read, data: { meta: { path: file(name), lines }, message: { toolCallId: name, isError: false } } });
  for (const name of ['backup.txt', 'moved.txt', 'unknown.txt']) { writeFileSync(file(name), 'one\n'); utimesSync(file(name), old, old); }
  writeFileSync(file('same.txt'), 'one\n');
  const command = [{ type: 'tool/call', seq: 2, time: read, data: { callId: 's', name: 'pwsh' } }, { type: 'tool/result', seq: 3, time: read, data: { message: { toolCallId: 's', isError: false } } }], same = [];
  const changes = detectExternalChanges([...command, seen('backup.txt', ['two']), seen('moved.txt', ['one']), seen('unknown.txt'), { ...seen('same.txt', ['one']), time: Date.now() + 5000 }], same);
  assert.deepEqual(changes.map(c => [c.path, c.summary, c.by]), [[file('backup.txt'), 'L1: one', undefined]], 'the command before it did not do it');
  assert.deepEqual(same, [file('moved.txt'), file('same.txt')], 'a file that something touched is called the same only when its lines were compared');
});

test('a goal round hears what somebody else changed, once and nothing more; more than four files are named', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-round-')); t.after(() => rmSync(dir, { recursive: true, force: true }));
  const names = ['a', 'b', 'c', 'd', 'e', 'f'].map(n => n + '.txt'), log = [sample[0], sample[3]];
  const seen = (name, i) => ({ ...event('tool/result', 10 + i, { meta: { path: join(dir, name), lines: ['old'] }, message: { toolCallId: name, isError: false } }), time: Date.now() - 5000 });
  let hook; apply({ jobs: { list: () => [{ id: 'j', owner: 'c', status: 'running', label: 'Server' }] }, on: (_, fn) => { hook = fn; } });
  const round = { ...user('<goal_round>'), source: { kind: 'goal', round: 2 } }, session = { id: 'c', header: { cwd: dir }, log };
  const told = async (kind = round) => (await hook({ agent: { session }, messages: [kind], step: 1, signal: new AbortController().signal }, async () => ({ kind: 'enter', messages: [kind] }))).messages.filter(m => m !== kind).map(m => m.content[0].text).join('\n');
  assert.equal(await told(), '', 'no news, no note');
  writeFileSync(join(dir, 'a.txt'), 'by the command\n'); log.push(seen('a.txt', 0), event('tool/call', 20, { callId: 's', name: 'bash' }), { ...event('tool/result', 21, { message: { toolCallId: 's', isError: false } }), time: Date.now() + 60 });
  assert.equal(await told(), '', 'its own command is no news for a round');
  for (const name of names) { writeFileSync(join(dir, name), 'new\n'); utimesSync(join(dir, name), new Date(Date.now() + 60_000), new Date(Date.now() + 60_000)); } log.push(...names.map(seen));
  const news = await told(); assert.equal(news.match(/External file change on disk/g).length, 4); assert.match(news, /L1: new/); assert.match(news, /More files changed on disk .*e\.txt.*f\.txt/); assert.doesNotMatch(news, /Open task|Active job|Not changed since/);
  assert.equal(await told(), ''); assert.doesNotMatch(await told(user('Go on.')), /file change on disk/);
});

test('a file is no news when only its time moved: the mark at its start and the end of a line that was too long were never shown', t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-shown-')), old = new Date(Date.now() - 86_400_000), long = 'x'.repeat(2500); t.after(() => rmSync(dir, { recursive: true, force: true }));
  const looked = (name, content, first) => { const path = join(dir, name); writeFileSync(path, content); utimesSync(path, old, old); return { type: 'tool/result', seq: 1, time: Date.now() - 5000, data: { meta: { path, lines: [{ number: 1, text: first }, { number: 2, text: 'two' }] }, message: { toolCallId: name, isError: false } } }; };
  const cut = 'x'.repeat(2000) + '... (line truncated to 2000 chars)', same = [];
  const changes = detectExternalChanges([looked('mark.cs', '\ufeffone\r\ntwo\r\n', 'one'), looked('long.txt', long + '\ntwo\n', cut), looked('other.cs', '\ufeffnew\ntwo\n', 'one'), looked('longer.txt', 'y' + long + '\ntwo\n', cut)], same);
  assert.deepEqual(same, [join(dir, 'mark.cs'), join(dir, 'long.txt')]);
  assert.deepEqual(changes.map(c => c.summary), ['L1: new', 'L1: ' + ('y' + long).slice(0, 90)], 'a line that did change is still told');
});

test('a changed file keeps its whole path, also with two spaces in a row or behind 200 characters: else the note behind a summary calls it changed by the chat', t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-path-')); t.after(() => rmSync(dir, { recursive: true, force: true }));
  for (const name of ['two  spaces.js', join('a'.repeat(50), 'b'.repeat(50), 'c'.repeat(50), 'long-name.js')]) {
    const file = join(dir, name), time = Date.now() - 60_000; mkdirSync(join(file, '..'), { recursive: true }); writeFileSync(file, 'by somebody else\n');
    const log = [{ seq: 0, type: 'tool/call', time, data: { callId: 'c', name: 'write', arguments: JSON.stringify({ file_path: file }) } }, { seq: 1, type: 'tool/result', time, data: { message: { toolCallId: 'c', isError: false, content: [{ type: 'text', text: 'ok' }] }, meta: { path: file } } }];
    assert.equal(detectExternalChanges(log)[0].path, file);
    const words = certain({ log, header: { cwd: dir } }); assert.doesNotMatch(words, /Changed by you/); assert.match(words, /by somebody else: /);
    rmSync(file); const [gone] = detectExternalChanges(log); assert.deepEqual([gone.path, gone.status], [file, 'deleted']);
  }
});

/** The real plugin over files on the disk: what a goal round, or a message of the person, is told. */
function room(t, jobs = []) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-news-')), log = []; t.after(() => rmSync(dir, { recursive: true, force: true }));
  let hook, clock = Date.now() + 60_000; apply({ jobs: { list: () => jobs }, on: (_, fn) => { hook = fn; } });
  const session = { id: 'c', header: { cwd: dir }, log }, round = { ...user('<goal_round>'), source: { kind: 'goal', round: 2 } };
  return { dir, log,
    read: (name, lines = Array(8).fill('old'), time = Date.now() - 5000) => log.push({ type: 'tool/result', seq: log.length, time, data: { meta: { path: join(dir, name), lines }, message: { toolCallId: name, isError: false } } }),
    change: (name, text) => { const at = new Date(clock += 1000); writeFileSync(join(dir, name), text); utimesSync(join(dir, name), at, at); },
    note: async (message = round) => (await hook({ agent: { session }, messages: [message], step: 1, signal: new AbortController().signal }, async () => ({ kind: 'enter', messages: [message] }))).messages.find(m => m !== message),
    async told(message) { return (await this.note(message))?.content[0].text ?? ''; } };
}

test('a file that a server of the goal writes all the time is told once until it is read again; what a person writes is told each time', async t => {
  const own = room(t, [{ id: 'j', owner: 'c', status: 'running', label: 'Server' }]); own.read('data.json');
  const news = []; for (let i = 0; i < 4; i++) { own.change('data.json', 'tick ' + i); news.push(!!await own.told()); }
  assert.deepEqual(news, [true, false, false, false]);
  own.read('data.json', ['tick 3'], Date.now() - 4000); own.change('data.json', 'tick 4'); assert.match(await own.told(), /L1: tick 4/, 'read again');
  rmSync(join(own.dir, 'data.json')); assert.match(await own.told(), /"status":"deleted"/);
  const alone = room(t); alone.read('app.js'); alone.read('server.log'); alone.change('server.log', 'tick 0');
  assert.match(await alone.told(), /server\.log/);
  for (const text of ['one', 'two']) { alone.change('app.js', text); alone.change('server.log', text); const said = await alone.told(); assert.match(said, new RegExp('L1: ' + text)); assert.doesNotMatch(said, /server\.log/, 'a program outside the list of jobs writes it'); }
});

test('every change that is marked as told is named or counted, whatever letters its lines have', async t => {
  for (const line of ['word '.repeat(30), 'слово '.repeat(30), '文字内容'.repeat(30)]) {
    const r = room(t), names = ['a.txt', 'b.txt', 'c.txt', 'd.txt']; for (const n of names) { r.read(n); r.change(n, (line + '\n').repeat(8)); }
    const said = await r.told(); for (const n of names) assert.ok(said.includes(n), n + ' ' + line.slice(0, 5)); assert.ok(Buffer.byteLength(said) <= 3000);
  }
  for (const [name, message] of [['component-number-', undefined], ['компонент-номер-', user('Go on.')]]) {
    const r = room(t), names = Array.from({ length: 40 }, (_, i) => name + i + '.tsx'); for (const n of names) { r.read(n); r.change(n, 'new\n'); }
    const said = await r.told(message), named = names.filter(n => said.includes(n)).length; assert.ok(named > 9 && named < 40, String(named)); assert.ok(said.includes(` and ${40 - named} more"`), said.slice(-200));
  }
  // However full the rows are, the line behind them has its place.
  for (let n = 0; n <= 360; n += 12) for (const letter of ['x', 'ж']) {
    const changes = Array.from({ length: 6 }, (_, i) => ({ path: letter.repeat(195) + i, status: 'modified', summary: letter.repeat(n) })), said = workingBrief([sample[3]], [], changes);
    const rows = said.match(/External file change on disk/g).length, [, named, more, none] = /More files changed on disk "(?:(.*) and (\d+) more|(\d+) files? whose name does not fit here|.*)"/.exec(said) ?? assert.fail(`no such line, ${n} ${letter}`);
    assert.equal(rows + (none ? Number(none) : named ? named.split(', ').length + Number(more) : 6 - rows), 6, `${n} ${letter}`); assert.ok(Buffer.byteLength(said) <= 3000);
  }
});

test('the names of unchanged files begin with the newest, and stay away when there is no room', async t => {
  const r = room(t), names = Array.from({ length: 30 }, (_, i) => `a-rather-long-name-${i}.txt`);
  for (const n of names) { writeFileSync(join(r.dir, n), 'old'); r.read(n, ['old'], Date.now() + 60_000); }
  r.read(names[0], ['old'], Date.now() + 60_000); r.log.push(sample[3], sample[7]);
  assert.match(await r.told(user('Go on.')), /Not changed since you last read or wrote them: a-rather-long-name-0\.txt, a-rather-long-name-29\.txt, .* and \d+ more\. What you saw/);
  const changes = Array.from({ length: 4 }, (_, i) => ({ path: '測'.repeat(120) + i, status: 'modified', summary: '測'.repeat(100) })), full = workingBrief(sample, [], changes, '測'.repeat(400));
  assert.ok(Buffer.byteLength(full) <= 3000); assert.doesNotMatch(full, /Not changed since/);
});

test('the unchanged default profile mounts the plugin only when explicitly enabled', () => {
  const baseline = buildProfile({});
  assert.deepEqual(baseline, buildProfile({ workingMemory: false }));
  assert.doesNotMatch(baseline.patch, /strata-working-memory/);
  assert.doesNotMatch(baseline.patch, /strata-edit-recovery/);
  assert.match(buildProfile({ workingMemory: true }).patch, /strata-working-memory/);
  assert.match(buildProfile({ workingMemory: true }).patch, /strata-edit-recovery/);
});


const hasHarness = process.env.STRATA_HARNESS_DIR && resolveHarness({ env: process.env }).ok;

test('the packaged Harness recalls work across restarts, edits a text that still stands in a changed file, and requires a fresh Read before a write after a missed edit', { skip: !hasHarness, timeout: 360_000 }, async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-working-memory-'));
  const workspace = join(dir, 'workspace');
  const target = join(workspace, 'target.txt');
  mkdirSync(workspace);
  writeFileSync(target, 'owner=first\nstatus=waiting\n');
  const worker = await startScriptedWorker({ chunkDelayMs: 5 });
  const newBridge = () => createAgentBridge({
    dataDir: join(dir, 'data'),
    localInstances: () => [{ id: 'local', baseUrl: worker.url, modelId: 'scripted-model', context: 32768 }],
    connections: () => [],
    env: { ...process.env, STRATA_AGENT_WORKING_MEMORY: '1' },
  });
  let bridge = newBridge();
  t.after(async () => {
    await bridge.close();
    await worker.close();
    rmSync(dir, { recursive: true, force: true, maxRetries: 3 });
  });
  const run = async message => {
    const frames = [];
    await bridge.runTurn({ chatId: 'workspace-chat', message, workspacePath: workspace, mode: 'bypass', onFrame: frame => frames.push(frame) });
    assert.equal(frames.at(-1)?.type, 'done');
    return frames.filter(frame => frame.type === 'agent-tool').map(frame => frame.tool);
  };
  assert((await run('SCRIPT:read target.txt')).some(tool => tool.name === 'read' && tool.state === 'done'));
  const sessionId = bridge.sessionOf('workspace-chat');
  const pid = bridge.status().runtime.pid;
  await bridge.close();
  writeFileSync(target, 'owner=externally-changed\nstatus=waiting\n');
  bridge = newBridge();

  // The text of the edit still stands in the file once: the edit goes through and the other change stays.
  // After a restart the Harness knows no earlier read, so it cannot say that the file had changed (small-steps.test.mjs has that case without a restart).
  const edit = 'SCRIPT:call edit {"file_path":"target.txt","old_string":"status=waiting","new_string":"status=done"}';
  const requestMark = worker.requests.length;
  const firstEdit = await run(edit);
  assert.equal(bridge.sessionOf('workspace-chat'), sessionId);
  assert.notEqual(bridge.status().runtime.pid, pid);
  assert(worker.requests.slice(requestMark).some(request => request.raw.includes('Strata working state') && request.raw.includes('External file change on disk')));
  assert(firstEdit.some(tool => tool.name === 'edit' && tool.state === 'done'));
  assert.equal(readFileSync(target, 'utf8'), 'owner=externally-changed\nstatus=done\n');

  const stale = 'SCRIPT:call edit {"file_path":"target.txt","old_string":"status=waiting","new_string":"status=approved"}';
  const recovered = 'SCRIPT:call edit {"file_path":"target.txt","old_string":"status=done","new_string":"status=approved"}';
  const beforeMiss = worker.requests.length;
  assert((await run(stale)).some(tool => tool.name === 'edit' && tool.state === 'error'));
  assert(worker.requests.slice(beforeMiss).some(request => request.raw.includes('old_string was not found') && request.raw.includes('Use Read on this file now')));
  await bridge.close();
  bridge = newBridge();
  const beforeRetry = worker.requests.length;
  assert((await run('SCRIPT:call write {"file_path":"target.txt","content":"status=approved"}')).some(tool => tool.name === 'write' && !['done', 'running'].includes(tool.state)));
  assert(worker.requests.slice(beforeRetry).some(request => request.raw.includes('A previous edit could not find its original text')));
  assert.equal(readFileSync(target, 'utf8'), 'owner=externally-changed\nstatus=done\n');
  assert((await run(recovered)).some(tool => tool.name === 'edit' && tool.state === 'done'));
  assert.equal(readFileSync(target, 'utf8'), 'owner=externally-changed\nstatus=approved\n');
});
