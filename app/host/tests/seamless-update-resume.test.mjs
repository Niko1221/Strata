import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { build } from 'esbuild';
import { createAppUpdater } from '../server/app-updater.mjs';

const src = p => readFileSync(new URL(p, import.meta.url), 'utf8');

test('app-updater splits background download (staged) from apply (restart)', async () => {
  const calls = [];
  let statusIdx = 0;
  const statuses = [
    { state: 'downloading', downloaded: 50, total: 100, version: '0.2.24' },
    { state: 'staged', downloaded: 100, total: 100, version: '0.2.24' },
    { state: 'installing', downloaded: 100, total: 100, version: '0.2.24' },
    { state: 'done', downloaded: 100, total: 100, version: '0.2.24' },
  ];
  const updater = createAppUpdater({
    env: { STRATA_SHELL_BRIDGE: 'http://127.0.0.1:19991', STRATA_SHELL_TOKEN: 'secret-tok' },
    sleep: async () => {},
    fetcher: async (url, init) => {
      calls.push({ url, method: init?.method ?? 'GET' });
      if (url.endsWith('/app-update/download')) {
        return new Response(JSON.stringify({ state: 'downloading' }), { status: 202 });
      }
      if (url.endsWith('/app-update/apply')) {
        return new Response(JSON.stringify({ state: 'installing' }), { status: 202 });
      }
      const next = statuses[Math.min(statusIdx++, statuses.length - 1)];
      return new Response(JSON.stringify(next), { status: 200 });
    },
  });

  const progressSeen = [];
  const staged = await updater.download({ onProgress: p => progressSeen.push(p.state) });
  assert.equal(staged.state, 'staged');
  assert.deepEqual(progressSeen, ['downloading', 'staged']);
  assert.equal(calls[0].url, 'http://127.0.0.1:19991/app-update/download');

  const applied = await updater.apply();
  assert.equal(applied.state, 'done');
  assert.ok(calls.some(c => c.url.endsWith('/app-update/apply') && c.method === 'POST'));
});

test('ui-resume snapshots active route, chat, previewOpen, and unsent drafts across process restarts', async () => {
  const built = await build({
    stdin: { contents: "export * from './src/lib/ui-resume';", resolveDir: process.cwd() },
    bundle: true,
    write: false,
    format: 'esm',
    platform: 'node',
  });
  const mod = await import(`data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`);

  const localMap = new Map();
  const sessionMap = new Map([['strata.chat-draft.s_abc', 'Unsent draft before update']]);
  const makeStorage = map => ({
    get length() { return map.size; },
    key: i => [...map.keys()][i] ?? null,
    getItem: k => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => map.set(k, String(v)),
    removeItem: k => map.delete(k),
  });

  globalThis.localStorage = makeStorage(localMap);
  globalThis.sessionStorage = makeStorage(sessionMap);
  globalThis.window = {
    location: { hash: '#/chat/s_abc' },
    history: {
      replaceState(_s, _t, url) {
        globalThis.window.location.hash = String(url);
      },
    },
  };

  try {
    mod.saveUiResumeSnapshot({
      activeSession: 's_abc',
      remoteModel: { connectionId: 'conn_1', modelId: 'gpt-4o' },
      previewOpen: 'visual-html:s_abc',
      fromUpdate: true,
    });

    // Simulate desktop app exit & relaunch: sessionStorage wipes, URL starts at bare '/' (empty hash)
    sessionMap.clear();
    globalThis.window.location.hash = '';

    let deferredCleared = false;
    const restored = mod.hydrateInitialUiResume(() => { deferredCleared = true; });
    assert.ok(restored);
    assert.equal(deferredCleared, true, 'clears preview deferral on post-update boot');
    assert.equal(globalThis.window.location.hash, '#/chat/s_abc', 'restores exact open chat hash');
    assert.equal(sessionMap.get('strata.chat-draft.s_abc'), 'Unsent draft before update', 'restores unsent composer draft');
    assert.equal(restored.activeSession, 's_abc');
    assert.deepEqual(restored.remoteModel, { connectionId: 'conn_1', modelId: 'gpt-4o' });

    const afterConsume = mod.readUiResume();
    assert.equal(afterConsume.fromUpdate, false, 'fromUpdate flag is consumed once');
  } finally {
    delete globalThis.localStorage;
    delete globalThis.sessionStorage;
    delete globalThis.window;
  }
});

test('a background window cannot overwrite a newer draft or resurrect a sent one on navigation', async t => {
  const built = await build({ entryPoints:['src/lib/ui-resume.ts'], bundle:true, write:false, format:'esm', platform:'node' });
  const url = 'data:text/javascript;base64,' + Buffer.from(built.outputFiles[0].text).toString('base64');
  const a = await import(url+'#windowA'), b = await import(url+'#windowB');
  const storage = () => {
    const data = new Map();
    return { get length() { return data.size; }, key: i => [...data.keys()][i] ?? null,
      getItem: key => data.get(key) ?? null, setItem: (key,v) => data.set(key,v), removeItem: key => data.delete(key) };
  };
  globalThis.localStorage = storage();
  const first = storage(), second = storage();
  t.after(() => { delete globalThis.localStorage; delete globalThis.sessionStorage; });
  const key = 'strata.chat-draft.s_first';
  globalThis.sessionStorage = first;
  first.setItem(key, 'original');
  a.saveUiResumeSnapshot({activeSession:'s_first'});
  globalThis.sessionStorage = second;
  b.hydrateInitialUiResume();
  assert.equal(second.getItem(key), 'original');
  second.setItem(key, 'updated');
  b.syncDraftToResume(key, 'updated', 'original');
  globalThis.sessionStorage = first;
  a.saveUiResumeSnapshot({activeSession:'s_second'});
  assert.equal(a.readUiResume().drafts[key], 'updated');
  first.removeItem(key);
  a.syncDraftToResume(key, '', 'original');
  assert.equal(a.readUiResume().drafts[key], 'updated', 'sending the older draft must not clear a newer one');
  first.setItem(key, 'original');
  globalThis.sessionStorage = second;
  second.removeItem(key);
  b.syncDraftToResume(key, '', 'updated');
  globalThis.sessionStorage = first;
  a.saveUiResumeSnapshot({activeSession:'s_first'});
  assert.equal(a.readUiResume().drafts[key], undefined, 'do not copy stale window text back into restart state');
});

test('SidebarUpdateCard is a minimal single-button control that opens review before update-strata', () => {
  const card = src('../src/components/SidebarUpdateCard.tsx');
  const sidebar = src('../src/app/Sidebar.tsx');
  const css = src('../src/styles/liquid.css');
  const native = src('../server/native-control.mjs');
  const tauriUpdater = src('../../desktop/src-tauri/src/updater.rs');

  assert.match(card, /nav-update-btn/);
  const startUpdate = src('../src/lib/start-update.ts');
  assert.ok(card.includes('openUpdateReview'), 'the sidebar opens review');
  assert.doesNotMatch(card, /startSeamlessUpdate|nativeAction/);
  assert.ok(startUpdate.includes("nativeAction<NativeJob>('operations', { kind: 'update-strata', args: { seamless: true, reviewId } })"));
  assert.doesNotMatch(card, /Get update/, 'no secondary subtitle clutter');
  assert.doesNotMatch(card, /Pause for update/, 'automatic pause replaces manual button');

  const btnCss = css.slice(css.indexOf('.nav-update-btn {'), css.indexOf('/* Live Sidebar Visual Browser Stage'));
  assert.doesNotMatch(btnCss, /--st-accent/, 'update button uses neutral Liquid Glass styling without green accent');

  const footBlock = sidebar.slice(sidebar.indexOf('<div className="nav__foot">'), sidebar.indexOf('</aside>'));
  assert.doesNotMatch(footBlock, /route="skills"/, 'Skills moved into More dropdown');
  assert.doesNotMatch(footBlock, /route="serving"/, 'Serving moved into More dropdown');
  assert.match(sidebar, /\? \(\[\{ route: 'skills', label: 'Skills', icon: 'skills' \}, \{ route: 'serving', label: 'Serving', icon: 'link' \}\] as const\)/);

  assert.match(native, /update-resume\.json/);
  assert.match(native, /maybeResumeAfterUpdate/);
  assert.match(native, /appUpdater\.download/);
  assert.match(native, /appUpdater\.apply/);
  // Non-seamless fallback branch must also unload app-managed instances before appUpdater.install(...)
  const fallbackIdx = native.indexOf('appUpdater.install(');
  assert.ok(fallbackIdx > 0, 'non-seamless fallback calls appUpdater.install');
  const beforeInstall = native.slice(Math.max(0, fallbackIdx - 400), fallbackIdx);
  assert.match(beforeInstall, /for\(const id of \[\.\.\.instances\.keys\(\)\]\)await unload\(id,true\);/, 'unloads app-managed instances before non-seamless appUpdater.install');
  assert.match(tauriUpdater, /"\/app-update\/download"/);
  assert.match(tauriUpdater, /"\/app-update\/apply"/);
});

test('draft ownership survives an oversized paste, never a competing edit or clear', async t => {
  const built = await build({entryPoints:['src/lib/ui-resume.ts'], bundle:true, write:false, format:'esm', platform:'node'});
  const url = 'data:text/javascript;base64,' + Buffer.from(built.outputFiles[0].text).toString('base64');
  const storage = () => {
    const data = new Map();
    return {getItem:k=>data.get(k)??null,setItem:(k,v)=>data.set(k,v),removeItem:k=>data.delete(k),length:0};
  };
  globalThis.localStorage=storage();
  const tab = globalThis.sessionStorage=storage();
  t.after(()=>{delete globalThis.localStorage;delete globalThis.sessionStorage;});
  const a=await import(url+'#overflow'), b=await import(url+'#other');
  const key='strata.chat-draft.s_alice', max='🧪'.repeat(32768), long=max+'1';
  assert.equal(a.syncDraftToResume(key,max,''),true);
  assert.equal(a.syncDraftToResume(key,long,max),false);
  assert.equal(a.readUiResume().drafts[key],undefined);
  assert.equal(a.syncDraftToResume(key,long+'2',long),false);
  assert.equal(a.syncDraftToResume(key,'smaller',long+'2'),true);
  assert.equal(a.readUiResume().drafts[key],'smaller');
  a.syncDraftToResume(key,long,'smaller');
  globalThis.sessionStorage=storage();
  assert.equal(b.syncDraftToResume(key,'other',''),true);
  globalThis.sessionStorage=tab;
  assert.equal(a.syncDraftToResume(key,'stale',long),false);
  assert.equal(a.readUiResume().drafts[key],'other');
  b.syncDraftToResume(key,'','other');
  assert.equal(a.syncDraftToResume(key,'stale',long),false);
  assert.equal(a.readUiResume().drafts[key],undefined);
});
