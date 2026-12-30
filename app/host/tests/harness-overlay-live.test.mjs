// The faults of the Strata layer 0.2.1 in the real gateway with a scripted model: red with a Harness that holds 0.2.1, green with 0.4.0.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import { syncBuiltinESMExports } from 'node:module';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';

// A goal session is known by its id. The test chooses the id through the random part of it, before the bridge is loaded.
const uuid = crypto.randomUUID; let prefix = '';
crypto.randomUUID = (...a) => prefix + uuid.apply(crypto, a); syncBuiltinESMExports();
const { createAgentBridge } = await import('../server/agent/agent-bridge.mjs');
const { openChatStore } = await import('../server/chat-library.mjs');
const { chatLifecycle } = await import('../server/agent/chat-lifecycle.mjs');

const opts = { skip: !process.env.STRATA_HARNESS_DIR, timeout: 100_000 }, sleep = ms => new Promise(r => setTimeout(r, ms));
const said = frames => frames.filter(f => f.type === 'delta' && !f.noteReason).map(f => f.text).join('');
const made = frames => frames.filter(f => f.type === 'deliverable').map(f => f.path);
async function rig(t, { worker: w, slots = 2, bridge: b } = {}) {
  const worker = await startScriptedWorker({ chunkDelayMs: 2, echoChars: 600, ...w }), dir = mkdtempSync(join(tmpdir(), 'layer-live-')), ws = join(dir, 'ws'); mkdirSync(ws);
  const bridge = createAgentBridge({ dataDir: dir, localInstances: () => [{ id: 'i', label: 'S', baseUrl: worker.url, modelId: 'scripted-model', context: 32768, slots }], connections: () => [], env: process.env, startTimeoutMs: 90_000, ...b });
  const first = [];
  t.after(async () => { for (const f of first) await f(); await bridge.close(); await worker.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 5 }); });
  const send = async (chatId, message) => { const frames = []; await bridge.runTurn({ chatId, message, workspacePath: ws, mode: 'bypass', onFrame: f => frames.push(f) }); assert.equal(frames.at(-1)?.type, 'done', JSON.stringify(frames.at(-1))); return frames; };
  return { worker, bridge, dir, ws, send, first };
}

test('a permanently deleted chat leaves the disk although an unpublished log lies in its session folder', opts, async t => {
  let life; const r = await rig(t, { bridge: { lifecycle: () => life } }), library = await openChatStore({ dir: r.dir });
  life = chatLifecycle({ dataDir: r.dir, library, agent: r.bridge, discard() {}, log() {} });
  r.first.push(async () => { await r.bridge.closeRuntime(); await life.close(); await library.close(); });
  await library.save('one', JSON.stringify({ id: 'one', title: 'one', archived: false, workspace: 'local', messages: [] }), { baseRev: 0 });
  assert.match(said(await r.send('one', 'MY SECRET SCRIPT:echo fine')), /fine/);
  const sessions = join(r.dir, 'agent/home/sessions'), folder = join(sessions, readdirSync(sessions)[0], r.bridge.sessionOf('one'));
  assert.ok(readdirSync(folder).some(n => n.startsWith('session.v4.jsonl')));
  writeFileSync(join(folder, 'session.v4.jsonl.zstd.0123456789ab.tmp'), 'half a log');
  await r.bridge.closeRuntime();
  await life.transition('one', true, () => library.remove('one', { baseRev: 1 }), true);
  for (let i = 0; i < 3; i++) await life.drain();
  assert.deepEqual(existsSync(folder) ? readdirSync(folder) : [], []);
  assert.equal(life.pendingCount(), 0);
});

test('the clean-up after a scheduled task leaves the warm Harness running, and its log goes when that is off', opts, async t => {
  let life; const r = await rig(t, { bridge: { lifecycle: () => life } }); life = chatLifecycle({ dataDir: r.dir, library: { deleted: () => false, has: () => true, summary: () => ({}) }, agent: r.bridge, discard() {}, log() {} }); r.first.push(async () => { await r.bridge.closeRuntime(); await life.close(); });
  await r.send('one', 'SCRIPT:echo a'); await r.send('task:daily', 'SCRIPT:echo b'); const { pid } = r.bridge.status().runtime; assert.equal(r.bridge.forget('task:daily'), true);
  await life.drain(); assert.equal(r.bridge.status().runtime?.pid, pid); assert.equal(r.bridge.ownedSessions('task:daily').length, 1);
  await r.bridge.closeRuntime(); await life.drain(); assert.deepEqual(r.bridge.ownedSessions('task:daily'), []); assert.equal(r.bridge.ownedSessions('one').length, 1);
});

test('a turn that only waits with job_output reports the file that the job made', { ...opts, skip: opts.skip || process.platform !== 'win32' && 'the command is written for PowerShell' }, async t => {
  const r = await rig(t);
  writeFileSync(join(r.ws, 'build.mjs'), `import { existsSync, writeFileSync } from 'node:fs'; const i = setInterval(() => { if (existsSync('.go')) { clearInterval(i); setTimeout(() => writeFileSync('built.txt', 'ok\\n'), 1500); } }, 100);`);
  const first = await r.send('a', 'SCRIPT:call pwsh ' + JSON.stringify({ command: `& '${process.execPath}' build.mjs`, description: 'Build', run_in_background: true }));
  const id = /background job ([\w-]+)/.exec(said(first))[1];
  await sleep(1500);
  setTimeout(() => writeFileSync(join(r.ws, '.go'), ''), 1000);
  const second = await r.send('a', 'SCRIPT:call job_output ' + JSON.stringify({ job_id: id, wait: true, timeout_ms: 20000 }));
  assert.ok(existsSync(join(r.ws, 'built.txt')));
  assert.deepEqual(made(second).filter(p => p.endsWith('built.txt')).length, 1, JSON.stringify(made(second)));
});

test('read_batch with an extra key brings both files, and the model reads what grep leaves out', opts, async t => {
  const r = await rig(t);
  for (const n of ['a', 'b']) writeFileSync(join(r.ws, n + '.txt'), `needle ${n}\n`);
  writeFileSync(join(r.ws, '.env'), 'needle=secret\n');
  const f = await r.send('c', 'SCRIPT:call read_batch ' + JSON.stringify({ ranges: [{ file_path: 'a.txt' }, { file_path: 'b.txt' }], description: 'Read two files' }));
  assert.match(said(f), /needle a[\s\S]*needle b/);
  const words = JSON.parse(r.worker.requests.at(-1).raw).tools.find(x => x.function.name === 'grep').function.description;
  assert.match(words, /Skips \.env, key and locked files/);
  const g = said(await r.send('c', 'SCRIPT:call grep ' + JSON.stringify({ pattern: 'needle' })));
  assert.match(g, /needle a/); assert.doesNotMatch(g, /secret/);
});

test('one slot: the message of the person is answered before the second goal request', opts, async t => {
  const r = await rig(t, { slots: 1, worker: { chunkDelayMs: 20 } });
  t.after(() => { prefix = ''; });
  await r.send('warm', 'SCRIPT:echo warm');
  prefix = 'goal-'; await r.send('g1', 'SCRIPT:echo one'); await r.send('g2', 'SCRIPT:echo two'); prefix = '';
  assert.match(r.bridge.sessionOf('g2'), /^session-goal-/); assert.doesNotMatch(r.bridge.sessionOf('warm'), /goal/);
  const from = r.worker.requests.length;
  const first = r.send('g1', 'SCRIPT:slow 300 FIRST');
  while (r.worker.requests.length === from) await sleep(20);
  const second = r.send('g2', 'SCRIPT:echo SECOND'); await sleep(1500);
  const chat = r.send('warm', 'SCRIPT:echo PERSON');
  await Promise.all([first, second, chat]);
  const seen = r.worker.requests.slice(from).map(q => /(FIRST|SECOND|PERSON)(?!.*(?:FIRST|SECOND|PERSON))/s.exec(q.raw)?.[1]);
  assert.deepEqual(seen, ['FIRST', 'PERSON', 'SECOND']);
});
