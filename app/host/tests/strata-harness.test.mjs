import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { openChatStore } from '../server/chat-library.mjs';
import { chatLifecycle } from '../server/agent/chat-lifecycle.mjs';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { identifyHarness, maintainHarness } from '../server/agent/strata-runtime.mjs';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';

const runtime = process.env.STRATA_HARNESS_DIR;
const skip = !runtime || !identifyHarness(runtime) ? 'Stage Strata Harness 0.1 first' : false;
const chat = (id, archived = false) => JSON.stringify({ id, title: id, archived, workspace: 'local', messages: [] });
const profile = t => {
  const root = mkdtempSync(join(tmpdir(), 'strata-lifecycle-'));
  t.after(() => rmSync(root, { force: true, recursive: true, maxRetries: 4 }));
  return root;
};
test('an unfinished cleanup survives restart, rejects changed ownership, then removes only committed tombstones', async t => {
  const dir = profile(t);
  mkdirSync(join(dir, 'agent'));
  const library = await openChatStore({ dir });
  await library.save('one', chat('one'), { baseRev: 0 });
  let interrupted = true, purged = 0, ids = ['original', 'retired', 'child'];
  const agent = {
    sessionOf: () => ids[0], ownedSessions: () => ids, sessionOwner: () => 'one',
    isRunning: () => false, pendingFor: () => [], archiveSession: () => true,
    whenOffline: async run => { await run(); return true; },
    purgeReceipts: () => {}, releaseSessions: () => { ids = []; return true; },
  };
  const make = () => chatLifecycle({ dataDir: dir, library, agent: { ...agent, harnessDir: () => 'test' },
    log() {}, discard() {}, maintain(dir, home, owned) {
      assert.deepEqual(owned, ['original', 'retired', 'child']);
      if (interrupted) throw Error('interrupted');
      purged++;
    } });
  let life = make();
  await assert.rejects(life.transition('one', true, () => library.remove('one', { baseRev: 99 }), true), /chang|newer|version|saved/i);
  assert.equal(life.pendingCount(), 0);
  assert.equal(life.block('one'), false);
  await life.transition('one', true, () => library.remove('one', { baseRev: 1 }), true);
  await life.close();
  assert.equal(purged, 0);
  life = make();
  assert.equal(life.pendingCount(), 1);
  interrupted = false;
  ids.push('unknown');
  await life.drain();
  assert.equal(purged, 0);
  ids.pop();
  await life.drain();
  assert.equal(life.pendingCount(), 0);
  assert.equal(purged, 1);
  await life.close();
  await library.close();
});

test('a concurrent archive blocks new work and a failed archive restores the prior state', async t => {
  const dir = profile(t);
  mkdirSync(join(dir, 'agent'));
  const signals = [];
  const library = { deleted: () => false, summary: () => ({}) };
  const agent = { sessionOf: () => 's', ownedSessions: () => ['s'], isRunning: () => false,
    pendingFor: () => [], archiveSession: (_, paused) => { signals.push(paused); return true; } };
  const life = chatLifecycle({ dataDir: dir, agent, library });
  const result = life.transition('one', true, () => { throw Error('disk full'); });
  assert.equal(life.block('one'), true);
  await assert.rejects(life.transition('one', true, () => {}), /Stop/);
  await assert.rejects(result, /disk full/);
  assert.deepEqual(signals, [true, false]);
  assert.equal(life.block('one'), false);
  await life.close();
});

test('Strata Harness refuses unknown versions and missing maintenance modules', async t => {
  const dir = profile(t);
  const manifest = join(dir, 'BUNDLE.json');
  assert.equal(identifyHarness(dir), null);
  writeFileSync(manifest, JSON.stringify({ commit: 'bad', strata: { protocol: 100 } }));
  assert.throws(() => identifyHarness(dir), /incompatible/);
  writeFileSync(manifest, '{}');
  await assert.rejects(maintainHarness(dir, dir, ['s']), /Install Strata Harness/);
});

test('the staged lease blocks purge, rejects mismatches and never follows a linked session', { skip }, async t => {
  const dir = profile(t), project = join(dir, 'sessions', 'project');
  const id = 'session-alpha', path = join(project, id);
  mkdirSync(path, { recursive: true });
  const file = join(path, 'session.v4.jsonl');
  const record = key => JSON.stringify({type: 'session', id: key, version: 4}) + '\n';
  writeFileSync(file, record('someone-else'));
  await assert.rejects(maintainHarness(runtime, dir, [id]));
  assert.ok(existsSync(file));
  writeFileSync(file, record(id));
  const { SessionWriteLease } = await import(pathToFileURL(join(runtime, 'strata/lease.mjs')));
  const lease = await SessionWriteLease.acquire(path, id);
  try { await assert.rejects(maintainHarness(runtime, dir, [id])); } finally { await lease.release(); }
  assert.ok(existsSync(file));
  symlinkSync(path, join(project, 'other'), process.platform === 'win32' ? 'junction' : 'dir');
  await assert.rejects(maintainHarness(runtime, dir, ['other']));
  await assert.rejects(maintainHarness(runtime, dir, ['..']));
  await maintainHarness(runtime, dir, [id]);
  await maintainHarness(runtime, dir, [id]);
  assert.ok(!existsSync(file));
});

test('real Harness preserves archive and trash, restores the same session and purges the right compressed log', { skip, timeout: 90000 }, async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-archive-'));
  const work = join(dir, 'work');
  mkdirSync(work);
  const worker = await startScriptedWorker({ window: 32768 });
  const library = await openChatStore({ dir });
  let life;
  const agent = createAgentBridge({ dataDir: dir, lifecycle: () => life, connections: () => [],
    localInstances: () => [{ id: 'm', label: 'Scripted', modelId: 'scripted-model', baseUrl: worker.url, context: 32768 }] });
  life = chatLifecycle({ dataDir: dir, library, agent, discard() {} });
  t.after(async () => {
    await agent.closeRuntime();
    await life.close();
    await agent.close();
    await library.close();
    await worker.close();
    rmSync(dir, { force: true, recursive: true, maxRetries: 4 });
  });
  assert.equal(agent.status().harness.release, identifyHarness(runtime).version);
  const send = async (chatId, requestId) => {
    const frames = [];
    await agent.runTurn({ chatId, requestId, workspacePath: work, mode: 'manual', message: 'SCRIPT:hello', onFrame: f => frames.push(f) });
    assert.ok(frames.some(f => f.type === 'delta'), JSON.stringify(frames.filter(f => f.type === 'error')));
  };
  for (const id of ['second', 'first']) {
    await library.save(id, chat(id), { baseRev: 0 });
    await send(id, 'req-' + id);
  }
  const first = agent.sessionOf('first'), second = agent.sessionOf('second');
  assert.ok(first && second && first !== second);
  const home = join(dir, 'agent/home');
  const folder = join(home, 'sessions', readdirSync(join(home, 'sessions'))[0]);
  const transcript = join(folder, first, 'session.v4.jsonl.zstd');
  assert.ok(existsSync(transcript));
  await life.transition('first', true, () => library.save('first', chat('first', true), { baseRev: 1 }));
  await assert.rejects(send('first', 'blocked'), /Restore/);
  await life.transition('first', true, () => library.trash('first', { baseRev: 2, restore: false }));
  await agent.closeRuntime();
  await life.transition('first', true, () => library.trash('first', { baseRev: 3, restore: true }));
  assert.ok(life.block('first'), 'restoring an archived chat keeps it archived');
  await life.transition('first', false, () => library.save('first', chat('first'), { baseRev: 4 }));
  await send('first', 'restored');
  assert.equal(agent.sessionOf('first'), first);
  await life.transition('first', true, () => library.remove('first', { baseRev: 5 }), true);
  await life.drain();
  assert.equal(life.pendingCount(), 0);
  assert.equal(agent.sessionOf('first'), null);
  assert.ok(!existsSync(transcript));
  assert.ok(!existsSync(join(home, 'storages/session_projcache/sessions', first + '.json')));
  assert.ok(existsSync(join(folder, second, 'session.v4.jsonl.zstd')));
  assert.equal(agent.sessionOf('second'), second);
  assert.equal(agent.requestReceipt('first', 'restored'), undefined);
  await send('second', 'survives');
})

test('the supervised plugin skips workspace snapshots until a tool can change a file', {
  skip: skip || !identifyHarness(runtime)?.capabilities.includes('workspace-ipc') || process.env.STRATA_AGENT_LAZY_TRACKING === '0',
  timeout: 60000,
}, async t => {
  const { DeliverableTracker } = await import('../server/agent/deliverables.mjs');
  const snapshot = t.mock.method(DeliverableTracker.prototype, 'snapshot');
  const worker = await startScriptedWorker({});
  const dir = mkdtempSync(join(tmpdir(), 'strata-lazy-'));
  const workspacePath = join(dir, 'ws');
  mkdirSync(workspacePath);
  const target = join(workspacePath, 'item.txt');
  writeFileSync(target, 'previous\n');
  const agent = createAgentBridge({ dataDir: dir, connections: () => [],
    localInstances: () => [{ id: 'm', label: 'Scripted', modelId: 'scripted-model', baseUrl: worker.url, context: 32768 }] });
  t.after(async () => {
    await agent.close(); await worker.close();
    rmSync(dir, { force: true, recursive: true, maxRetries: 4 });
  });
  const frames = [];
  const send = (chatId, message) => agent.runTurn({ chatId, message, workspacePath, mode: 'bypass', onFrame: f => frames.push(f) });
  await send('talk', 'SCRIPT:hello');
  assert.equal(snapshot.mock.callCount(), 0);
  await send('look', 'SCRIPT:call read ' + JSON.stringify({ file_path: target }));
  assert.equal(snapshot.mock.callCount(), 0);
  if (identifyHarness(runtime)?.capabilities.includes('local-efficiency') && process.env.STRATA_AGENT_EFFICIENCY !== '0') {
    await send('lookup', 'SCRIPT:call find_tools {"query":"workflow"}');
    await send('batch', 'SCRIPT:call read_batch ' + JSON.stringify({ ranges: [{file_path: target}, {file_path: target}] }));
    assert.equal(snapshot.mock.callCount(), 0, 'discovery and bounded reads do not walk the workspace');
  }
  const dst = join(workspacePath, 'result.txt');
  await send('edit', 'SCRIPT:call write ' + JSON.stringify({ file_path: dst.replaceAll('\\', '/'), content: 'written\n' }));
  assert.equal(snapshot.mock.callCount(), 1);
  assert.equal(snapshot.mock.calls[0].this.owner, 'edit');
  assert.ok(frames.some(f => f.type === 'deliverable' && f.path === 'result.txt' && f.status === 'created'));
});

test('a late restore acknowledgement cannot erase a permanent deletion', async t => {
  const dir = profile(t);
  mkdirSync(join(dir, 'agent'));
  const ready = Promise.withResolvers(), resume = Promise.withResolvers();
  let deleted = false, purged = 0;
  const agent = {
    sessionOf: () => 's', ownedSessions: () => ['s'], sessionOwner: () => 'one', isRunning: () => false,
    pendingFor: () => [], archiveSession: async (_, paused, rpc) => {
      if (!rpc) return false;
      ready.resolve();
      await resume.promise;
      return true;
    },
    harnessDir: () => dir, whenOffline: async run => { await run(); return true; },
    purgeReceipts() {}, releaseSessions: () => true,
  };
  const life = chatLifecycle({ dataDir: dir, agent, library: { deleted: () => deleted, has: () => !deleted, summary: () => ({}) },
    discard() {}, maintain: () => { purged++; } });
  await life.transition('one', false, () => {});
  assert.equal(life.pendingCount(), 1);
  const connected = life.connected(() => {});
  await ready.promise;
  await assert.rejects(life.transition('one', true, () => { deleted = true; }, true), /Stop/);
  assert.equal(deleted, false);
  resume.resolve();
  await connected;
  await life.transition('one', true, () => { deleted = true; }, true);
  await life.drain();
  assert.equal(life.pendingCount(), 0);
  assert.equal(purged, 1);
  await life.close();
});

test('damaged plans survive unrelated writes and shared update checkpoints retain other chats', async t => {
  const { PlanStore } = await import('../server/agent/plan.mjs');
  const { forgetCheckpointChat, saveCheckpoint } = await import('../server/agent/update-checkpoint.mjs');
  const { readFileSync, readdirSync } = await import('node:fs');
  const dir = profile(t), file = join(dir, 'plans.json');
  writeFileSync(file, '[{"chatId":');
  const plans = new PlanStore(file);
  plans.create('two', { title: 'test', steps: [] });
  plans.clear('one');
  assert.equal(readFileSync(join(dir, readdirSync(dir).find(f => f.startsWith('plans.json.damaged-'))), 'utf8'), '[{"chatId":');
  assert.equal(new PlanStore(file).get('two').title, 'test');
  const folder = join(dir, 'update-checkpoints', crypto.randomUUID());
  const chats = [{ chatId: 'one' }, { chatId: 'two' }];
  const workspace = { staged: 'shared' };
  const path = await saveCheckpoint(folder, 'before', { chats, receipts: chats, workspace });
  await forgetCheckpointChat(dir, 'one');
  await forgetCheckpointChat(dir, 'one');
  assert.deepEqual(JSON.parse(readFileSync(path, 'utf8')), { chats: chats.slice(1), receipts: chats.slice(1), workspace });
});

test('an update checkpoint that a virus scanner holds for a moment is written all the same', { skip: process.platform !== 'win32' && 'only Windows locks files' }, async t => {
  const { saveCheckpoint } = await import('../server/agent/update-checkpoint.mjs'), { spawn } = await import('node:child_process'), { readFileSync } = await import('node:fs');
  const dir = profile(t), file = await saveCheckpoint(dir, 'before', { n: 1 });
  const held = spawn('powershell.exe', ['-NoProfile', '-Command', `$f=[IO.File]::Open('${file}','Open','Read','None'); 'held'; Start-Sleep -Milliseconds 400; $f.Close()`], { windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] }), gone = new Promise(r => held.once('exit', r));
  await new Promise(r => held.stdout.once('data', r)); await saveCheckpoint(dir, 'before', { n: 2 }); await gone;
  assert.equal(JSON.parse(readFileSync(file, 'utf8')).n, 2); assert.deepEqual(readdirSync(dir), ['before.json']);
});

test('a damaged update checkpoint does not hold up the clean-up of a deleted chat', async t => {
  const { forgetCheckpointChat, saveCheckpoint } = await import('../server/agent/update-checkpoint.mjs');
  const { existsSync, readFileSync } = await import('node:fs');
  const dir = profile(t), folder = join(dir, 'update-checkpoints', crypto.randomUUID()), chats = [{ chatId: 'one' }, { chatId: 'two' }];
  const cut = await saveCheckpoint(folder, 'before', { chats }), whole = await saveCheckpoint(folder, 'ready', { chats });
  writeFileSync(cut, '{"chats": [{"chatId": "one"');
  await forgetCheckpointChat(dir, 'one');
  assert.equal(existsSync(cut), false, 'it still names the deleted chat, so it goes');
  assert.deepEqual(JSON.parse(readFileSync(whole, 'utf8')).chats, [{ chatId: 'two' }]);
});

test('every update leaves one checkpoint folder: the older ones, with the changes of all used folders, go', async t => {
  const dir = profile(t), kept = () => readdirSync(join(dir, 'agent', 'update-checkpoints'));
  for (let i = 0; i < 3; i++) {
    const bridge = createAgentBridge({ dataDir: dir, localInstances: () => [], connections: () => [], env: process.env });
    try {
      const { checkpoint } = await bridge.prepareForUpdate();
      assert.deepEqual(kept().map(name => join(dir, 'agent', 'update-checkpoints', name, 'ready.json')), [checkpoint], `update ${i + 1}`);
    } finally { await bridge.close(); }
  }
});

test('the installed workspace hook must match its independent pin even with a rewritten manifest', { skip }, async t => {
  const { cpSync, readFileSync } = await import('node:fs');
  const { createHash } = await import('node:crypto');
  const { verifyComponent } = await import('../server/agent/strata-runtime.mjs');
  const dir = profile(t);
  cpSync(join(runtime, 'strata'), join(dir, 'strata'), { recursive: true });
  const manifest = JSON.parse(readFileSync(join(runtime, 'BUNDLE.json')));
  const path = join(dir, 'BUNDLE.json');
  writeFileSync(path, JSON.stringify(manifest));
  assert.equal(verifyComponent(dir).protocol, 1);
  writeFileSync(join(dir, 'strata/workspace.mjs'), 'changed');
  manifest.strata.sha256['workspace.mjs'] = createHash('sha256').update('changed').digest('hex');
  writeFileSync(path, JSON.stringify(manifest));
  assert.throws(() => verifyComponent(dir), /repair/);
});

test('offline inventory counts unknown folders without migrating data or exposing chat content', async t => {
  const { inventory } = await import('../scripts/harness-inventory.mjs');
  const { openSessionOwnership } = await import('../server/agent/session-ownership.mjs');
  const dir = profile(t), path = join(dir, 'home/sessions/project');
  mkdirSync(join(path, 'known'), { recursive: true });
  mkdirSync(join(path, 'unknown'));
  writeFileSync(join(path, 'unknown/session.v4.jsonl'), 'private prompt');
  writeFileSync(join(dir, 'sessions.json'), '{"private-chat":{"sessionId":"known","cwd":"private-folder"}}');
  assert.equal(inventory(dir).unmapped, 2);
  assert.equal(existsSync(join(dir, 'session-ownership.sqlite')), false);
  const owners = openSessionOwnership(dir);
  owners.children('private-chat', 'known', ['helper']);
  owners.close();
  const summary = inventory(dir);
  assert.equal(summary.matched, 1);
  assert.equal(summary.missingFolders, 1);
  assert.equal(summary.unmapped, 1);
  assert.doesNotMatch(JSON.stringify(summary), /private|unknown|helper/);
  const details = inventory(dir, true);
  assert.equal(details.records.find(r => r.missing).sessionId, 'helper');
  assert.doesNotMatch(JSON.stringify(details), /private-folder|private prompt/);
  assert.equal(existsSync(join(path, 'unknown/session.v4.jsonl')), true);
});

test('plan reviewers see only committed edits and keep the original revision on a failed write', async t => {
  const { PlanStore } = await import('../server/agent/plan.mjs');
  const dir = profile(t), path = join(dir, 'plans.json');
  const plans = new PlanStore(path);
  const review = plans.create('one', { title: 'Initial', steps: [{ text: 'Read' }] });
  const first = review.updatedAt;
  plans.update('one', p => { p.title = 'Updated'; });
  assert.equal(plans.get('one'), review);
  assert.ok(review.updatedAt > first);
  const saved = structuredClone(review);
  rmSync(path);
  mkdirSync(path);
  assert.throws(() => plans.update('one', p => { p.steps[0].text = 'Write'; }));
  assert.deepEqual(plans.get('one'), saved);
  assert.deepEqual(review, saved);
});

test('a killed host leaves a recoverable deletion and never resends another chat’s dispatched request', { skip, timeout: 30000 }, async t => {
  const { spawnSync } = await import('node:child_process');
  const scratch = mkdtempSync(join(tmpdir(), 'strata-lifecycle-')), dir = join(scratch, 'crash'), root = join(dir, 'agent');
  const file = join(import.meta.dirname, 'helpers/interrupt-deletion.mjs');
  const killed = spawnSync(process.execPath, [file, scratch], { cwd: scratch, timeout: 15000, encoding: 'utf8' });
  assert.ifError(killed.error);
  assert.ok(existsSync(join(dir, 'committed')), killed.stderr);
  assert.notEqual(killed.status, 0);
  const library = await openChatStore({ dir });
  const agent = createAgentBridge({ dataDir: dir, localInstances: () => [], connections: () => [] });
  const life = chatLifecycle({ dataDir: dir, agent, library, discard() {} });
  t.after(async () => { await life.close(); await agent.close(); await library.close(); rmSync(scratch, { force: true, recursive: true, maxRetries: 4 }); });
  assert.equal(library.deleted('one'), true);
  assert.equal(life.pendingCount(), 1);
  assert.equal(agent.requestReceipt('two', 'write').state, 'submitted');
  assert.throws(() => agent.reserveRequest('two', 'write'), /already submitted/);
  assert.ok(existsSync(join(root, 'harness.pid')));
  await life.drain();
  assert.ok(!existsSync(join(root, 'harness.pid')));
  assert.equal(life.pendingCount(), 0);
  assert.equal(agent.sessionOf('one'), null);
  assert.equal(agent.sessionOf('two'), 'session-two');
  assert.equal(agent.requestReceipt('two', 'write').cursor, 91);
  assert.ok(!existsSync(join(root, 'home/sessions/common/session-one')));
  assert.ok(existsSync(join(root, 'home/sessions/common/session-two/session.v4.jsonl')));
});

test('maintenance leaves a live process record and an unreadable record alone', async t => {
  const { confirmedOffline } = await import('../server/agent/harness-runtime.mjs');
  const path = join(profile(t), 'harness.pid');
  for (const data of [JSON.stringify({ pid: process.pid }), '{"pid":', '{"pid":-1}']) {
    writeFileSync(path, data);
    assert.equal(confirmedOffline(path), false);
    assert.ok(existsSync(path));
  }
});
