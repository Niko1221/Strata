import './helpers/isolate-profile.mjs';   // a test run never writes the owner's real Strata profile
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { createAppUpdater } from '../server/app-updater.mjs';
import { createNativeControl } from '../server/native-control.mjs';

/*
 * "Update available" starts loading, stops, and offers itself again, endlessly (0.2.26 -> 0.2.27 reports, 2026-12-04).
 * App updates now install only the reviewed package. New engine and Control
 * offers cannot trigger side effects or interfere with the verified installer.
 */

const src = p => readFileSync(new URL(p, import.meta.url), 'utf8');

function fixture({ withReload = false, controlFails = false, engineFails = false, engineOffered = false, appAvailable = true, applyFails = false, lockBusyTimes = 0 } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'strata-update-stuck-'));
  const install = join(root, 'install'), data = join(root, 'data');
  mkdirSync(install, { recursive: true });
  process.env.STRATA_INSTALL_DIR = install;
  const calls = [];
  let busyLeft = lockBusyTimes;
  const reloads = [];
  const control = {
    control: { dir: join(root, 'control') }, version: '0.1.74.1',
    async installedModels() { return { install_dir: install, models: [] }; },
    async engine() { return { usable: true, backend: 'cuda', components_dir: 'E:\\c', previous: null, engine: { version: '0.1.73', platform: 'windows-x86_64', backend: 'cuda', exe: 'e', root: 'r' }, ...(engineOffered ? { update_available: { engine: '0.1.74.1' } } : {}) }; },
    async saveProfile() { return {}; }, async start() { return { ok: true, state: 'ready' }; }, async stop() { return { ok: true }; },
    async update(options) {
      calls.push(options.engine ? 'engine-update' : 'control-update');
      if (busyLeft > 0) { busyLeft--; throw Object.assign(new Error('another update is already running'), { code: 'update_busy' }); }
      if (options.engine ? engineFails : controlFails) throw new Error(options.engine ? 'engine test start failed' : 'Control archive did not unpack');
      return { ok: true, results: [{ component: options.engine ? 'engine' : 'strata-control', status: 'updated' }] };
    },
  };
  if (withReload) control.reload = () => { reloads.push(control.control.dir); control.control = { dir: join(root, 'control-new') }; control.version = '0.1.74.4'; return true; };
  const appUpdater = {
    check: async () => (appAvailable ? { available: true, version: '0.2.27' } : { available: false }),
    download: async () => { calls.push('app-download'); return { state: 'staged' }; },
    apply: async () => { calls.push('app-apply'); if (applyFails) throw new Error('could not start the installer'); return { state: 'done' }; },
  };
  const native = createNativeControl({ control, appUpdater, directory: data, lockWaitMs: 200, lockPollMs: 5, spawnProcess: () => { throw new Error('no process'); }, fetcher: async () => Response.json({}), requests: () => [] });
  return { native, calls, reloads, control, cleanup: () => rmSync(root, { recursive: true, force: true }) };
}
const finish = async (native, id) => { for (let i = 0; i < 600; i++) { const job = native.state().jobs.find(j => j.id === id); if (job.state !== 'running') return job; await new Promise(r => setTimeout(r, 10)); } throw new Error('job did not finish'); };
const press = async f => { await f.native.refresh(true); return finish(f.native, f.native.operation('update-strata', { seamless: true }).id); };

test('an app-only review never starts a separate Control update', async () => {
  const f = fixture({ controlFails: true });
  try {
    const job = await press(f);
    assert.equal(job.state, 'done', job.error);
    assert.deepEqual(f.calls, ['app-download', 'app-apply']);
    assert.match(job.summary, /app update is installed/);
    assert.doesNotMatch(job.summary, /Control step|Press Update again/);
  } finally { await f.native.close(); f.cleanup(); }
});

test('Control apply rechecks a reviewed package even if a replacement has the same version', async () => {
  const f = fixture({ appAvailable: false });
  try {
    const identity = 'a'.repeat(64);
    let advertised = 'b'.repeat(64);
    f.control.updateCheck = async () => ({ control: { status:'available', offered:'0.1.74.4', identity:advertised } });
    f.control.engines = async () => ({ families: [] });
    const apply = f.control.update;
    f.control.update = options => {
      assert.equal(options.engine, false);
      assert.equal(options.expectedControl, identity);
      return apply(options);
    };
    const review = { component:'control', packageId:identity, target:'0.1.74.4', app:{current:'0.2.26'} };
    const run = () => finish(f.native, f.native.operation('update-strata', { seamless:true, review, beforeApply:async()=>{} }).id);
    await f.native.refresh(true);
    assert.equal((await run()).state, 'error');
    assert.deepEqual(f.calls, []);
    advertised = identity;
    const job=await run();
    assert.equal(job.state, 'done', job.details || job.error);
    assert.deepEqual(f.calls, ['control-update']);
  } finally { await f.native.close(); f.cleanup(); }
});

test('a newer engine cannot force a change during an app update', async () => {
  const f = fixture({ engineOffered: true, engineFails: true });
  try {
    const job = await press(f);
    assert.equal(job.state, 'done', job.error);
    assert.deepEqual(f.calls, ['app-download', 'app-apply']);
    assert.doesNotMatch(job.summary, /Engine step/);
  } finally { await f.native.close(); f.cleanup(); }
});

test('the app job reports its own failure without attributing unrelated component failures', async () => {
  const f = fixture({ engineOffered: true, engineFails: true, controlFails: true });
  try {
    const job = await press(f);
    assert.equal(job.state, 'done', job.error);
    assert.deepEqual(f.calls.slice(-1), ['app-apply']);
  } finally { await f.native.close(); f.cleanup(); }
  const g = fixture({ controlFails: true, applyFails: true });
  try {
    const job = await press(g);
    assert.equal(job.state, 'error');
    // The raw installer failure is available under Details.
    const raw = `${job.error} ${job.details ?? ''}`;
    assert.match(raw, /could not start the installer/);
    assert.doesNotMatch(raw, /Before that: Control step/);
  } finally { await g.native.close(); g.cleanup(); }
});

test('without an app update waiting, a failing Control step is still the job error (it is all that was asked for)', async () => {
  const f = fixture({ controlFails: true, appAvailable: false });
  try {
    const job = await press(f);
    assert.equal(job.state, 'error');
    assert.deepEqual(f.calls, ['control-update']);
  } finally { await f.native.close(); f.cleanup(); }
});

test('an update lock that is held for a moment is waited for, then the update goes on', async () => {
  const f = fixture({ lockBusyTimes: 2, appAvailable: false });
  try {
    const job = await press(f);
    assert.equal(job.state, 'done', job.error);
    assert.deepEqual(f.calls, ['control-update', 'control-update', 'control-update']);
    assert.doesNotMatch(job.summary, /Not everything was updated/);
  } finally { await f.native.close(); f.cleanup(); }
});

test('the shell answering 409 "already running" is joined, not failed (a download or install left running by an earlier press)', async () => {
  const calls = [];
  let polls = 0;
  const updater = createAppUpdater({
    env: { STRATA_SHELL_BRIDGE: 'http://127.0.0.1:19992', STRATA_SHELL_TOKEN: 'tok' }, sleep: async () => {},
    fetcher: async (url, init) => {
      calls.push(`${init?.method ?? 'GET'} ${url.split('/').pop()}`);
      if (url.endsWith('/app-update/download') || url.endsWith('/app-update/apply')) return new Response(JSON.stringify({ error: 'An app update is already running.' }), { status: 409 });
      polls++;
      return Response.json({ state: polls < 3 ? (url.includes('x') ? 'downloading' : 'downloading') : 'staged', downloaded: polls, total: 10 });
    },
  });
  const staged = await updater.download();
  assert.equal(staged.state, 'staged');
  assert.ok(polls >= 3, 'its progress was followed');
  polls = 0;
  const applied = await createAppUpdater({
    env: { STRATA_SHELL_BRIDGE: 'http://127.0.0.1:19992', STRATA_SHELL_TOKEN: 'tok' }, sleep: async () => {},
    fetcher: async url => url.endsWith('/app-update/apply') ? new Response(JSON.stringify({ error: 'An app update is already running.' }), { status: 409 }) : Response.json({ state: ++polls < 2 ? 'installing' : 'done' }),
  }).apply();
  assert.equal(applied.state, 'done');
  // any other refusal is still an error
  const refused = createAppUpdater({ env: { STRATA_SHELL_BRIDGE: 'http://127.0.0.1:19992', STRATA_SHELL_TOKEN: 'tok' }, sleep: async () => {},
    fetcher: async () => new Response(JSON.stringify({ error: 'No downloaded app update is staged.' }), { status: 409 }) });
  await assert.rejects(refused.apply(), /No downloaded app update is staged/);
});

test('Settings opens the same review as the sidebar and only an explicit review decision stages a package', () => {
  const settings = src('../src/components/SettingsUpdates.tsx');
  const dialog = src('../src/components/AppUpdateReview.tsx');
  assert.match(settings, /openUpdateReview\(\)/);
  assert.doesNotMatch(settings, /startSeamlessUpdate|nativeAction/);
  assert.match(dialog, /role="alert"/);
  assert.match(dialog, /Update when idle/);
  assert.match(dialog, /Confirm update/);
  assert.match(dialog, /disabled=\{!canStage \|\| busy\}/);
  assert.match(dialog, /startSeamlessUpdate\(s.id\)/);
});

test('Settings-started Control-only update (the one-click job, no app update waiting): the running host moves to the new Control at once', async () => {
  const f = fixture({ withReload: true, appAvailable: false });
  try {
    const before = f.control.control.dir;
    const job = await press(f);
    assert.equal(job.state, 'done', job.error);
    assert.deepEqual(f.calls, ['control-update']);
    assert.deepEqual(f.reloads, [before], 'switchControl ran once: the host now uses the Control the update installed, not the one it started with');
    assert.notEqual(f.control.control.dir, before);
    assert.equal(job.result.result.reloadWindow, true, 'the page reloads onto the new Control (the host stores what the job returned: { summary, result })');
    assert.ok(src('../src/components/SidebarUpdateCard.tsx').includes('job.result?.result?.reloadWindow === true'), 'and the sidebar card reads the flag where the host puts it');
    assert.doesNotMatch(job.summary, /quit Strata completely/, 'nothing to restart, so nothing is asked of the person');
  } finally { await f.native.close(); f.cleanup(); }
});

test('the plain update-strata job (no seamless flag) also switches to the new Control at once; before it left the old one serving until a restart (APP-QA 0.2.27)', async () => {
  const f = fixture({ withReload: true, appAvailable: false });
  try {
    await f.native.refresh(true);
    const before = f.control.control.dir;
    const job = await finish(f.native, f.native.operation('update-strata', {}).id);
    assert.equal(job.state, 'done', job.error);
    assert.deepEqual(f.reloads, [before]);
    assert.match(job.summary, /^Strata is updated\./);
    assert.doesNotMatch(job.summary, /quit Strata completely/);
  } finally { await f.native.close(); f.cleanup(); }
});

test('when the switch is refused (a model is loaded), the plain job still tells the person to restart', async () => {
  const f = fixture({ withReload: false, appAvailable: false });   // a Control that cannot reload in place: the sentence that asks for the restart stays
  try {
    await f.native.refresh(true);
    const job = await finish(f.native, f.native.operation('update-strata', {}).id);
    assert.equal(job.state, 'done', job.error);
    assert.match(job.summary, /quit Strata completely/);
  } finally { await f.native.close(); f.cleanup(); }
});

test('the shell stops a download that receives nothing (it used to stay "downloading" and answer 409 for ever)', () => {
  const rs = src('../../desktop/src-tauri/src/updater.rs');
  assert.match(rs, /const DOWNLOAD_STALL: Duration/);
  assert.match(rs, /spawn_watched\(progress, download_only\(/);
  assert.match(rs, /spawn_watched\(progress, install\(/);
});
