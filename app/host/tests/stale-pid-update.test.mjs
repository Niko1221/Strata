import './helpers/isolate-profile.mjs';   // a test run never writes the owner's real Strata profile
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { settleStaleAgent, stopStaleAgent, taskkillTree } from '../server/agent/harness-runtime.mjs';
import { createNativeControl } from '../server/native-control.mjs';

/**
 * QA-0229: an app that is killed during a chat leaves agent/harness.pid with a dead PID. The in-app Update then refused ("The Harness process has no
 * confirmed exit") on every press, and a restart did not clear it. Before an update the record is cleared as the next start clears it (stopStaleAgent: the record
 * goes, a process is ended only when it is still our Harness); only a Harness of ours that is really still alive refuses the update.
 * The second half: an update whose pause failed half way left the agent paused with nothing to resume it.
 */
const ROOT = mkdtempSync(join(tmpdir(), 'strata-stalepid-'));
process.on('exit', () => { try { rmSync(ROOT, { recursive: true, force: true }); } catch { /* best effort */ } });
const win = process.platform === 'win32';
const kept = [];
process.on('exit', () => { for (const child of kept) { try { child.kill('SIGKILL'); } catch { /* gone */ } } });

/** A process that sleeps; `harness` gives it the command line of our Harness (<dir>/lib/bin.js --profile web), `stubborn` makes it ignore SIGTERM. */
function sleeper(t, { harness = false, stubborn = false } = {}) {
  const dir = mkdtempSync(join(ROOT, 's-'));
  const script = harness ? join(dir, 'lib', 'bin.js') : join(dir, 'other.js');
  mkdirSync(join(dir, 'lib'), { recursive: true });
  writeFileSync(script, `${stubborn ? "process.on('SIGTERM', () => {});" : ''} setInterval(() => {}, 1000); console.log('up');`);
  const child = spawn(process.execPath, harness ? [script, '--profile', 'web'] : [script], { stdio: ['ignore', 'pipe', 'ignore'] });
  kept.push(child);
  t.after(() => { child.stdout.destroy(); child.kill('SIGKILL'); });      // an open pipe or a live child would keep the test process from ending
  return new Promise(resolve => child.stdout.once('data', () => resolve(child)));
}
const alive = pid => { try { process.kill(pid, 0); return true; } catch { return false; } };
const deadPid = () => { const c = spawn(process.execPath, ['-e', '0']); const pid = c.pid; return new Promise(r => c.on('exit', () => r(pid))); };

function bridgeWith(record) {
  const dir = mkdtempSync(join(ROOT, 'b-'));
  const agent = join(dir, 'agent');
  mkdirSync(agent, { recursive: true });
  const pidFile = join(agent, 'harness.pid');
  if (record !== undefined) writeFileSync(pidFile, JSON.stringify(record));
  return { bridge: createAgentBridge({ dataDir: dir, connections: () => [], localInstances: () => [] }), pidFile };
}

test('a record with a dead PID no longer stops the update: the record is removed and the preparation completes', async () => {
  const { bridge, pidFile } = bridgeWith({ pid: await deadPid() });
  const report = await bridge.prepareForUpdate();
  assert.ok(existsSync(report.checkpoint));
  assert.equal(existsSync(pidFile), false, 'the stale record is gone');
});

test('an unreadable record is removed too', async () => {
  const { bridge, pidFile } = bridgeWith();
  writeFileSync(pidFile, 'not json');
  await bridge.prepareForUpdate();
  assert.equal(existsSync(pidFile), false);
});

test('a record whose PID is some other live program: the record goes, the program is left alone', async t => {
  const other = await sleeper(t);
  const { bridge, pidFile } = bridgeWith({ pid: other.pid });
  await bridge.prepareForUpdate();
  assert.equal(existsSync(pidFile), false);
  assert.equal(alive(other.pid), true, 'a PID that is not our Harness is never touched');
});

test('a record whose PID is a live Harness of ours that stays up: the update is still refused', { skip: win ? 'SIGTERM is not how a Windows process is ended' : false }, async t => {
  const stubborn = await sleeper(t, { harness: true, stubborn: true });
  const { bridge, pidFile } = bridgeWith({ pid: stubborn.pid });
  await assert.rejects(bridge.prepareForUpdate(), /no confirmed exit/);
  assert.equal(existsSync(pidFile), false, 'the record is cleared either way; the live process is what refuses');
});

test('a leftover Harness is ended at the next start when taskkill does not work', { skip: win ? false : 'taskkill is a program of Windows' }, async t => {
  const left = await sleeper(t, { harness: true }), pidFile = join(mkdtempSync(join(ROOT, 'k-')), 'harness.pid'), path = process.env.PATH;
  const ended = new Promise(resolve => left.once('exit', () => resolve(true)));
  writeFileSync(pidFile, JSON.stringify({ pid: left.pid }));
  t.after(() => { process.env.PATH = path; });
  process.env.PATH = ROOT;   // System32 is not on PATH: taskkill is not found; command line comes from the native Win32 bridge
  assert.equal(taskkillTree(left.pid).status, null, 'taskkill cannot be started here');
  assert.equal(stopStaleAgent(pidFile, { commandLine: pid => (pid === left.pid ? `${process.execPath} ${join(ROOT, 'lib', 'bin.js')} --profile web` : null) }), left.pid);
  assert.equal(await Promise.race([ended, new Promise(r => setTimeout(() => r(false), 5000))]), true, 'the leftover Harness has ended');
});

test('settleStaleAgent: a leftover Harness that ends when asked is cleared and the update goes on; the answers for the other cases', async () => {
  const dir = mkdtempSync(join(ROOT, 'p-'));
  const pidFile = join(dir, 'harness.pid');
  assert.deepEqual(await settleStaleAgent(pidFile), { live: false, pid: null }, 'no record');
  writeFileSync(pidFile, JSON.stringify({ pid: 4242 }));
  const cmd = 'node /x/lib/bin.js --profile web';
  let calls = 0;
  const stop = () => 4242;
  const gone = await settleStaleAgent(pidFile, { stop, alive: () => (calls++ < 2 ? cmd : null), waitMs: 5000 });
  assert.deepEqual(gone, { live: false, pid: 4242 }, 'it ended after being asked');
  const stays = await settleStaleAgent(pidFile, { stop, alive: () => cmd, waitMs: 250 });
  assert.deepEqual(stays, { live: true, pid: 4242 }, 'still there after the wait');
  const reused = await settleStaleAgent(pidFile, { stop, alive: () => 'some other program', waitMs: 250 });
  assert.equal(reused.live, false, 'the PID is now another program');
});

test('a pause that failed half way is undone: the agent is resumed after a failed seamless update', async () => {
  const root = mkdtempSync(join(ROOT, 'n-'));
  const install = join(root, 'install'), data = join(root, 'data');
  mkdirSync(install, { recursive: true });
  process.env.STRATA_INSTALL_DIR = install;
  const events = [];
  const control = {
    control: { dir: join(root, 'control') }, version: '0.1.74.1',
    async installedModels() { return { install_dir: install, models: [] }; },
    async engine() { return { usable: true, backend: 'cuda', components_dir: join(root, 'c'), previous: null, engine: { version: '0.1.73', platform: 'windows-x86_64', backend: 'cuda', exe: 'e', root: 'r' } }; },
    async saveProfile() { return {}; }, async start() { return { ok: true, state: 'ready' }; }, async stop() { return { ok: true }; },
    async update() { return { ok: true, results: [{ component: 'strata-control', status: 'updated' }] }; },
  };
  const appUpdater = { check: async () => ({ available: true, version: '0.2.29' }), download: async () => ({ state: 'staged' }), apply: async () => { events.push('app-apply'); return { state: 'done' }; } };
  const native = createNativeControl({
    control, appUpdater, directory: data, lockWaitMs: 200, lockPollMs: 5,
    beforeUpdate: async () => { events.push('pause'); throw new Error('The Harness process has no confirmed exit.'); },
    afterUpdate: async () => { events.push('resume'); },
    spawnProcess: () => { throw new Error('no process'); }, fetcher: async () => Response.json({}), requests: () => [],
  });
  try {
    await native.refresh(true);
    const id = native.operation('update-strata', { seamless: true }).id;
    let job;
    for (let i = 0; i < 600; i++) { job = native.state().jobs.find(j => j.id === id); if (job.state !== 'running') break; await new Promise(r => setTimeout(r, 10)); }
    assert.notEqual(job.state, 'running');
    assert.ok(events.includes('pause'), 'the pause was tried');
    assert.ok(!events.includes('app-apply'), 'the app was not installed');
    assert.ok(events.includes('resume'), 'the failed pause is undone');
  } finally { await native.close(); }
});
