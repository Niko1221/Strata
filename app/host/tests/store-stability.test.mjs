/**
 * Frontend stability tests for ALL-06, ALL-07, and ALL-14:
 * - ALL-06: textarea 1px zoom guard (#10879), software-renderer shadow media query (#10880), Window drawing setting (#11733)
 * - ALL-07: in-place error retry with agent session reset (#8594), clean numbered branch titles (#11428),
 *           lazy loading / host search / safe rename-pin-archive-delete for unloaded chats (#11424)
 * - ALL-14: hidden-window timer pause + coalesced focus/visibility refresh + 10 min idle refresh (#6928)
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';
import { createRequire } from 'node:module';
import { build } from 'esbuild';

const here = p => fileURLToPath(new URL(p, import.meta.url));
const root = resolve(here('..'));
const read = p => readFileSync(resolve(root, p), 'utf8');
let loads = 0;

async function loadStore({ hostChats = {}, searchHits = {}, onGet = null, failGetIds = new Set() } = {}) {
  const memory = new Map([['strata.chats.host.v1', '1']]);
  const sessionMem = new Map();
  globalThis.window ??= globalThis;
  globalThis.window.location ??= { hash: '' };
  globalThis.document = {
    hidden: false,
    visibilityState: 'visible',
    addEventListener() {},
    removeEventListener() {},
    querySelector: () => null,
    querySelectorAll: () => [],
    documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } },
  };
  globalThis.localStorage = {
    get length() { return memory.size; },
    key: i => [...memory.keys()][i] ?? null,
    getItem: k => memory.get(k) ?? null,
    setItem: (k, v) => void memory.set(k, String(v)),
    removeItem: k => void memory.delete(k),
  };
  globalThis.sessionStorage = {
    getItem: k => sessionMem.get(k) ?? null,
    setItem: (k, v) => void sessionMem.set(k, String(v)),
    removeItem: k => void sessionMem.delete(k),
  };
  globalThis.navigator ??= { language: 'en' };
  globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} });

  const host = {
    posts: [],
    streams: [],
    gets: [],
    puts: [],
    deletes: [],
    searches: [],
    chats: new Map(Object.entries(hostChats)),
    searchHits,
    failNextStream: false,
  };
  globalThis.__stabHost = host;

  const prevFetch = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    const raw = String(url).replace(/^https?:\/\/[^/]+/, '');
    const u = new URL(raw, 'http://localhost');
    const path = u.pathname;
    const method = init.method ?? 'GET';
    const reply = (status, body) => ({
      ok: status >= 200 && status < 300,
      status,
      json: async () => body,
      text: async () => JSON.stringify(body),
    });
    if (path === '/api/chats' && method === 'GET') {
      const chats = [...host.chats.values()].map(c => ({
        id: c.session.id,
        rev: c.rev,
        createdAt: c.session.createdAt,
        updatedAt: c.session.updatedAt,
        bytes: c.bytes ?? JSON.stringify(c.session).length,
        title: c.session.title,
        defaultTitle: c.session.defaultTitle,
        archived: !!c.session.archived,
        archivedAt: c.session.archivedAt ?? null,
        pinned: !!c.session.pinned,
        workspace: c.session.workspace,
        workspaceId: c.workspaceId ?? null,
        lastReadAt: c.session.lastReadAt ?? null,
        messageCount: c.session.messages.length,
      }));
      return reply(200, { chats, damaged: [], newer: [] });
    }
    if (path === '/api/chats/search' && method === 'GET') {
      const q = u.searchParams.get('q') ?? '';
      host.searches.push({ q, headers: init.headers });
      const ids = host.searchHits[q.toLowerCase()] ?? [];
      return reply(200, { query: q, ids, matches: [], total: ids.length });
    }
    const m = /^\/api\/chats\/([^/]+)$/.exec(path);
    if (m) {
      const id = decodeURIComponent(m[1]);
      if (method === 'GET') {
        host.gets.push(id);
        if (onGet) await onGet(id);
        if (failGetIds.has(id)) return reply(500, { error: 'Host read failed' });
        const found = host.chats.get(id);
        return found ? reply(200, { rev: found.rev, session: found.session }) : reply(404, { error: 'No such chat.' });
      }
      if (method === 'PUT') {
        const parsed = JSON.parse(init.body);
        host.puts.push({ id, session: parsed });
        const rev = (host.chats.get(id)?.rev ?? 0) + 1;
        host.chats.set(id, { rev, session: parsed, bytes: init.body.length });
        return reply(200, { id, rev, bytes: init.body.length, conflict: false });
      }
      if (method === 'DELETE') {
        host.deletes.push(id);
        host.chats.delete(id);
        return reply(200, { id, removed: true });
      }
    }
    return reply(404, { error: 'Not found' });
  };

  const mockClient = {
    name: 'mock-client',
    setup(b) {
      b.onResolve({ filter: /\/client$/ }, () => ({ path: 'mock-client', namespace: 'mock' }));
      b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({
        loader: 'js',
        contents: `const h = () => globalThis.__stabHost;
          export class ApiError extends Error { constructor(m, status = 500) { super(m); this.status = status; } }
          export const api = {
            get: async path => { if (path === '/api/model-providers') return { catalog: [], connections: [{ id: 'conn-1', name: 'Test', models: [{ id: 'api-model-a', name: 'A' }, { id: 'api-model-b', name: 'B' }] }, { id: 'c1', name: 'Test', models: [{ id: 'm1', name: 'M' }] }] }; throw new ApiError('offline', 503); },
            post: async (path, body) => {
              h().posts.push({ path, body });
              if (path === '/api/plan/approve') return { prompt: 'Execute approved plan for ' + body.sessionId,
                plan: { id: body.planId, title: 'Plan', state: 'approved', steps: [{ id: 's1', text: 'Do it' }], updatedAt: '2026-12-26T10:00:00Z' } };
              return { ok: true };
            },
            put: async () => ({}),
            patch: async () => ({}),
            del: async () => ({}),
          };
          export function onEvent() { return () => {}; }
          export async function streamPost(path, body, onFrame) {
            h().streams.push({ path, body });
            onFrame({ type: 'start', model: 'm', contextMax: 8192, requestId: 'r' + h().streams.length });
            if (h().failNextStream) {
              onFrame({ type: 'error', message: 'Engine crashed' });
              return;
            }
            if (h().releaseNext && h().releaseNext.length) {
              const msgs = h().releaseNext.splice(0);
              onFrame({ type: 'queued-release', messages: msgs.map(text => ({ id: 'q' + (h().released = (h().released ?? 0) + 1), text })) });
            }
            onFrame({ type: 'delta', text: 'Recovered answer' });
            onFrame({ type: 'done', tokensIn: 10, tokensOut: 4, durationMs: 25, usageSource: 'reported' });
          }`,
      }));
    },
  };

  const result = await build({
    entryPoints: [here('../src/lib/store.ts')],
    bundle: true,
    format: 'esm',
    platform: 'node',
    write: false,
    logLevel: 'silent',
    alias: { react: here('./helpers/react-stub.mjs') },
    loader: { '.json': 'json' },
    plugins: [mockClient],
  });
  const salted = `${result.outputFiles[0].text}\n/* stab-store-${++loads} */\n`;
  const store = await import(`data:text/javascript;base64,${Buffer.from(salted).toString('base64')}`);
  return { store, host, restore: () => { globalThis.fetch = prevFetch; } };
}

test('ALL-07 (#8594): retryLast after an error stays in the same chat, resets agent session, and never creates (branch) copies', async () => {
  const { store, host, restore } = await loadStore();
  try {
    const chat = store.newSession();
    chat.title = 'Debug build';
    chat.messages.push(
      { id: 'u1', role: 'user', content: 'First question', at: '2026-12-26T10:00:00Z' },
      { id: 'a1', role: 'assistant', content: 'First answer', at: '2026-12-26T10:00:01Z' },
      { id: 'u2', role: 'user', content: 'Run tests', at: '2026-12-26T10:01:00Z' },
      { id: 'a2', role: 'assistant', content: '', error: 'Connection lost', at: '2026-12-26T10:01:01Z' },
    );

    // Retry 3 times: 2 failures then 1 success.
    host.failNextStream = true;
    await store.retryLast('a2');
    assert.equal(store.getState().sessions.length, 1, 'retry 1 stays in same chat');
    assert.equal(store.getState().activeSession, chat.id);

    const err2 = store.getState().sessions[0].messages.at(-1);
    assert.ok(err2.error, 'retry 1 recorded the new error');
    await store.retryLast(err2.id);
    assert.equal(store.getState().sessions.length, 1, 'retry 2 stays in same chat');

    host.failNextStream = false;
    const err3 = store.getState().sessions[0].messages.at(-1);
    await store.retryLast(err3.id);

    const finalState = store.getState();
    assert.equal(finalState.sessions.length, 1, 'still only 1 chat after 3 error retries');
    assert.equal(finalState.activeSession, chat.id);
    const resets = host.posts.filter(p => p.path === '/api/agent/chat/reset');
    assert.equal(resets.length, 3, 'agent session was reset before every error retry');
    assert.deepEqual(resets[0].body, { chatId: chat.id });

    // The last request held the retried question once, NOT duplicated in history.
    const lastStream = host.streams.at(-1);
    assert.equal(lastStream.body.sessionId, chat.id);
    assert.equal(lastStream.body.message, 'Run tests');
    assert.equal(lastStream.body.history.filter(m => m.content === 'Run tests').length, 0, 'failed question dropped from history before retry');
    assert.equal(finalState.sessions[0].messages.filter(m => m.role === 'user' && m.content === 'Run tests').length, 1);
  } finally {
    restore();
  }
});

test('ALL-07 (#11428): real branches number cleanly as Name (2), Name (3), stripping old (branch) and storing sourceSessionId', async () => {
  const { store, restore } = await loadStore();
  try {
    const { nextBranchTitle } = store;
    assert.equal(nextBranchTitle('Build plan', ['Build plan']), 'Build plan (2)');
    assert.equal(nextBranchTitle('Build plan', ['Build plan', 'Build plan (2)']), 'Build plan (3)');
    assert.equal(nextBranchTitle('Build plan (branch)', ['Build plan (branch)']), 'Build plan (2)');
    assert.equal(nextBranchTitle('Build plan (branch) (branch)', ['Build plan (branch) (branch)']), 'Build plan (2)');
    assert.equal(nextBranchTitle('Build plan (2)', ['Build plan', 'Build plan (2)']), 'Build plan (3)');
    assert.equal(nextBranchTitle('Budget (2026)', ['Budget (2026)']), 'Budget (2026) (2)');

    const src = store.newSession();
    src.title = 'Design review (branch)';
    src.messages.push(
      { id: 'u1', role: 'user', content: 'Hello', at: '2026-12-26T10:00:00Z' },
      { id: 'a1', role: 'assistant', content: 'Hi', at: '2026-12-26T10:00:01Z' },
    );

    const b2 = store.branchFrom('a1');
    const sess2 = store.getState().sessions.find(s => s.id === b2);
    assert.equal(sess2.title, 'Design review (2)');
    assert.equal(sess2.sourceSessionId, src.id);

    store.selectSession(src.id);
    const b3 = store.branchFrom('a1');
    const sess3 = store.getState().sessions.find(s => s.id === b3);
    assert.equal(sess3.title, 'Design review (3)');
    assert.equal(sess3.sourceSessionId, src.id);
  } finally {
    restore();
  }
});

test('ALL-07 (#11424): unloaded chats lazy-load on click, load full messages before rename/pin, search via host, and delete explicitly', async () => {
  const mkSession = (id, title, updatedAt, msgText) => ({
    id, title, defaultTitle: false, createdAt: updatedAt, updatedAt, workspace: 'C:/proj', tokensIn: 0, tokensOut: 0,
    messages: [{ id: `${id}-m1`, role: 'user', content: msgText, at: updatedAt }],
  });
  // `s_huge_old` exceeds the 32 MiB startup cap via `bytes: 40_000_000`, so it starts unloaded!
  const { store, host, restore } = await loadStore({
    hostChats: {
      s_recent: { rev: 2, bytes: 1_000, session: mkSession('s_recent', 'Recent', '2026-12-26T12:00:00Z', 'recent text') },
      s_huge_old: { rev: 5, bytes: 40_000_000, session: mkSession('s_huge_old', 'Old Archive', '2026-12-20T12:00:00Z', 'secret needle in old chat') },
      s_huge_del: { rev: 3, bytes: 40_000_000, session: mkSession('s_huge_del', 'To Delete', '2026-12-19T12:00:00Z', 'bye') },
    },
    searchHits: { needle: ['s_huge_old'] },
  });
  try {
    await store.loadChatsFromHost();
    assert.deepEqual(host.gets, ['s_recent'], 'only the within-cap chat was eagerly fetched at startup');
    assert.equal(store.getState().sessions.find(s => s.id === 's_huge_old').unloaded, true);
    assert.equal(host.puts.length, 0, 'unloaded stubs are never PUT at startup');

    // Host search finds unloaded chat by message content.
    const hits = await store.searchChatsOnHost('needle');
    assert.deepEqual(hits, ['s_huge_old']);
    assert.equal(host.searches[0].headers['x-strata-client'], 'ui');

    // Renaming an unloaded chat loads its full messages first and saves the full messages + new title (never empty messages!).
    store.renameSession('s_huge_old', 'Renamed Old Archive');
    await new Promise(r => setTimeout(r, 40));
    await store.flushSessions();
    const putOld = host.puts.find(p => p.id === 's_huge_old');
    assert.ok(putOld, 'renamed unloaded chat was persisted after lazy load');
    assert.equal(putOld.session.title, 'Renamed Old Archive');
    assert.equal(putOld.session.messages.length, 1, 'full messages preserved on save');
    assert.equal(putOld.session.messages[0].content, 'secret needle in old chat');

    // Explicit delete of an unloaded chat deletes it on the host.
    assert.equal(store.getState().sessions.find(s => s.id === 's_huge_del').unloaded, true);
    store.deleteSession('s_huge_del');
    await new Promise(r => setTimeout(r, 20));
    assert.ok(host.deletes.includes('s_huge_del'), 'explicit delete removes unloaded chat from host');
  } finally {
    restore();
  }
});

test('ALL-14 (#6928): idle refresh stops timers while hidden, coalesces focus/visibility return, and uses 10-minute cadence', async (t) => {
  const { store, restore } = await loadStore();
  try {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    assert.equal(store.IDLE_REFRESH_MS, 10 * 60 * 1000);
    let hidden = false;
    let nowMs = 10_000;
    let refreshes = 0;
    const ctrl = store.createIdleRefresh({
      refresh: () => { refreshes++; },
      isHidden: () => hidden,
      now: () => nowMs,
    });

    ctrl.start();
    assert.equal(ctrl.isScheduled(), true);
    // 5 minutes passes -> no idle refresh yet (10 min cadence).
    t.mock.timers.tick(5 * 60 * 1000);
    assert.equal(refreshes, 0);
    // Another 5 minutes -> 1 idle refresh fires.
    t.mock.timers.tick(5 * 60 * 1000);
    await new Promise(r => setImmediate(r));
    assert.equal(refreshes, 1);

    // Hide window -> timer stops completely; even 30 minutes hidden triggers 0 refreshes.
    hidden = true;
    ctrl.onHide();
    assert.equal(ctrl.isScheduled(), false);
    t.mock.timers.tick(30 * 60 * 1000);
    assert.equal(refreshes, 1);

    // Visibility + focus return together -> coalesced into ONE refresh.
    hidden = false;
    nowMs = 2_000_000;
    ctrl.onReturn();
    nowMs = 2_000_050;
    ctrl.onReturn();
    await new Promise(r => setImmediate(r));
    assert.equal(refreshes, 2, 'simultaneous visibilitychange + focus coalesce to one refresh');
    assert.equal(ctrl.isScheduled(), true);
    ctrl.dispose();
  } finally {
    restore();
  }
});

test('ALL-06 (#10879, #10880, #11733): zoom guard, software-renderer shadow tokens, and Window drawing setting', async () => {
  const chatSrc = read('src/screens/Chat.tsx');
  assert.match(chatSrc, /target\.scrollHeight > target\.clientHeight \+ 1/);

  const tokensCss = read('src/styles/kit/tokens.css');
  assert.match(tokensCss, /@media \(-webkit-transform-3d: 0\)/);
  assert.match(tokensCss, /--st-sh-card:\s*0 1px 0 var\(--st-line\)/);
  assert.match(tokensCss, /--st-sh-bar:\s*0 1px 0 var\(--st-line\)/);
  assert.match(tokensCss, /--st-sh-pop:\s*0 1px 0 var\(--st-line\)/);

  const settingsSrc = read('src/screens/Settings.tsx');
  assert.match(settingsSrc, /section: 'General', label: 'Window drawing'/);
  assert.match(settingsSrc, /<WindowDrawingSetting shell=\{shell\} save=\{saveShell\} \/>/);

  // Render WindowDrawingSetting to verify exact labels & options.
  const out = await build({
    entryPoints: [resolve(root, 'src/components/ShellSettings.tsx')],
    bundle: true,
    write: false,
    platform: 'node',
    format: 'cjs',
    jsx: 'automatic',
    external: ['react', 'react-dom', 'react/jsx-runtime'],
    plugins: [{
      name: 'stubs',
      setup(b) {
        b.onResolve({ filter: /^(\.\/ui|\.\.\/lib\/client|\.\.\/lib\/store|\.\.\/lib\/attention|\.\.\/lib\/ime-keys)$/ }, a => ({ path: a.path, namespace: 'stub' }));
        b.onLoad({ filter: /.*/, namespace: 'stub' }, a => {
          if (a.path === './ui') return { loader: 'js', contents: `const R=require('react');exports.Btn=p=>R.createElement('button',null,p.children);exports.Select=p=>R.createElement('select',{'aria-label':p.ariaLabel,defaultValue:p.value},p.options.map(o=>R.createElement('option',{key:o.value,value:o.value},o.label)));` };
          return { loader: 'js', contents: `exports.api={get:async()=>({}),post:async()=>({})};exports.useStore=()=>false;exports.useImeKeys=()=>({events:{},owns:()=>false});exports.askNotificationPermission=async()=>{};exports.playDoneSound=()=>{};exports.setApprovalNotify=()=>{};exports.setAutoChatTitle=()=>{};exports.setAutoUpdateCheck=()=>{};exports.setDoneSound=()=>{};exports.setHideFailedTools=()=>{};exports.setNumberQuotes=()=>{};` };
        });
      },
    }],
  });
  const require = createRequire(resolve(root, 'package.json'));
  const mod = { exports: {} };
  new Function('module', 'exports', 'require', out.outputFiles[0].text)(mod, mod.exports, require);
  const React = require('react');
  const { renderToStaticMarkup } = require('react-dom/server');
  const html = renderToStaticMarkup(React.createElement(mod.exports.WindowDrawingSetting, {
    shell: { desktop: true, tray: false, port: 47831, defaultPort: 47831, pinnedPort: null, minimizeToTray: false, windowDrawing: 'cpu', portNotice: null },
    save: async () => null,
  }));
  assert.match(html, /aria-label="Window drawing"/);
  assert.match(html, /value="auto"[^>]*>Automatic</);
  assert.match(html, /value="gpu"[^>]*>Graphics card</);
  assert.match(html, /value="cpu"[^>]*>Processor</);
});

test('Cross-chat isolation (#57): approvePlan and releasedMessages stay pinned to Chat A even when activeSession switches to Chat B', async () => {
  const { store, host, restore } = await loadStore();
  try {
    const chatA = store.newSession();
    chatA.title = 'Chat A';
    const chatB = store.newSession();
    chatB.title = 'Chat B';
    assert.equal(store.getState().activeSession, chatB.id, 'user is currently viewing Chat B');

    // Approve plan for Chat A while viewing Chat B: turn must go strictly to Chat A!
    await store.approvePlan(chatA.id, 'plan-1');
    assert.equal(host.streams.length, 1);
    assert.equal(host.streams[0].body.sessionId, chatA.id, 'approvePlan streams into Chat A, not active Chat B');
    assert.equal(store.getState().sessions.find(s => s.id === chatB.id).messages.length, 0, 'Chat B received zero messages');
    assert.ok(store.getState().sessions.find(s => s.id === chatA.id).messages.length >= 2, 'Chat A received approved plan turn');

    // Queued follow-up released at end of Chat A's turn while viewing Chat B must also stay in Chat A!
    host.releaseNext = ['Follow-up meant for Chat A'];
    await store.sendMessage('Initial turn for A', { sessionId: chatA.id });
    await new Promise(r => setTimeout(r, 30));
    // The person is elsewhere, so nothing is sent on their behalf: the message waits in Chat A, where they can send it or take it back.
    assert.equal(host.streams.some(s => s.body.message === 'Follow-up meant for Chat A'), false, 'a released follow-up is never sent while another chat is open');
    assert.deepEqual(store.getState().sessions.find(s => s.id === chatA.id).waitingInputs?.map(m => m.text), ['Follow-up meant for Chat A'], 'it is kept in Chat A');
    assert.equal(store.getState().sessions.find(s => s.id === chatB.id).waitingInputs, undefined);

    // That it goes out by itself while its own chat is open: chat-parked-target.test.mjs.
    assert.equal(store.getState().sessions.find(s => s.id === chatB.id).messages.length, 0, 'Chat B remains completely untouched');
  } finally {
    restore();
  }
});

test('Cross-chat UI guards & Hy4.1-Flash GGUF recognition (#57)', () => {
  const storeSrc = read('src/lib/store.ts');
  const chatSrc = read('src/screens/Chat.tsx');
  const controlsSrc = read('src/components/ComposerControls.tsx');
  const photosSrc = read('src/lib/chat-photos.ts');

  assert.match(storeSrc, /is\(\['hy4flash','hy4-flash'\],\/\^hy4\(\?:\\\.1\)\?-flash\/i\)\?'High'/);
  assert.match(controlsSrc, /nativeModel\.arch === 'hy4-flash'/);
  assert.match(controlsSrc, /\/\^hy4\\\.1-flash\/i/);
  assert.match(controlsSrc, /const hy41Efforts = \['Off', 'Low', 'High', 'Max'\];/);
  assert.match(chatSrc, /if \(!cancelled && getState\(\)\.activeSession === sessionId\) revealResult\(item\)/);
  assert.match(chatSrc, /activeSessionRef\.current === sid && getState\(\)\.activeSession === sid/);
  assert.match(chatSrc, /composerRef\.current\?\.key === actions\.key \? composerRef\.current : null/, 'a sent draft is cleared in its own chat only');
  assert.match(photosSrc, /const current = pendingChatPhotos\(id\);\s*if \(signal\?\.aborted \|\| current\.length >= 3\)/, 'the picture list is read again after the picture was stored');
  assert.match(chatSrc, /if \(session\?\.unloaded\)\s*void ensureSessionLoaded\(session\.id\);/);
});

test('ALL-07 (#11424) regressions: deleting the open chat never opens or empties an unloaded one, API remoteModel restored on lazy-load, failed lazy-load aborts sendMessage, and archived chats stay unloaded', async () => {
  // 1. Deleting the open chat shows a new, empty one. The next chat in the list is neither opened nor written; opening it loads it.
  {
    const mk = (id, updatedAt, text) => ({
      rev: 1,
      bytes: 20 * 1024 * 1024,
      session: {
        id, title: `Title ${id}`, createdAt: updatedAt, updatedAt,
        messages: [{ id: `m-${id}`, role: 'user', content: text, at: updatedAt }],
        workspace: 'ws', tokensIn: 0, tokensOut: 0,
      },
    });
    const { store, host, restore } = await loadStore({
      hostChats: {
        'c-newest': mk('c-newest', '2026-04-02T00:00:00Z', 'Newest message'),
        'c-older': mk('c-older', '2026-04-01T00:00:00Z', 'Older full history'),
      },
    });
    try {
      await store.loadChatsFromHost();
      assert.equal(store.getState().sessions.find(s => s.id === 'c-older').unloaded, true);
      store.selectSession('c-newest');
      assert.equal(store.getState().activeSession, 'c-newest');
      host.gets.length = 0;

      store.deleteSession('c-newest');
      assert.equal(store.getState().activeSession, null);
      await new Promise(r => setTimeout(r, 25));
      assert.equal(host.puts.some(p => p.id === 'c-older'), false);
      store.selectSession('c-older');
      await new Promise(r => setTimeout(r, 25));

      const fallback = store.getState().sessions.find(s => s.id === 'c-older');
      assert.ok(host.gets.includes('c-older'), 'opening the unloaded chat loads it');
      assert.equal(store.getState().activeSession, 'c-older');
      assert.equal(fallback.unloaded, undefined);
      assert.equal(fallback.messages[0].content, 'Older full history');
    } finally {
      restore();
    }
  }

  // 2. ensureSessionLoaded restores active remoteModel; sendMessage loads unloaded API-model chat before capturing remoteModel and aborts safely on load failure
  {
    const remoteA = { connectionId: 'conn-1', modelId: 'api-model-a' };
    const remoteB = { connectionId: 'conn-1', modelId: 'api-model-b' };
    const mkApi = (id, updatedAt, remoteModel, msg) => ({
      rev: 1,
      bytes: 20 * 1024 * 1024,
      session: {
        id, title: `API ${id}`, createdAt: updatedAt, updatedAt,
        messages: [
          { id: `u-${id}`, role: 'user', content: msg, at: updatedAt },
          { id: `a-${id}`, role: 'assistant', content: `Reply to ${msg}`, at: updatedAt },
        ],
        workspace: 'ws', tokensIn: 0, tokensOut: 0,
        ...(remoteModel ? { preferences: { remoteModel } } : {}),
      },
    });
    const { store, host, restore } = await loadStore({
      hostChats: {
        'c-local': mkApi('c-local', '2026-04-04T00:00:00Z', null, 'Local chat'),
        'c-api-open': mkApi('c-api-open', '2026-04-03T00:00:00Z', remoteA, 'First API question'),
        'c-api-send': mkApi('c-api-send', '2026-04-02T00:00:00Z', remoteB, 'Second API question'),
        'c-broken': mkApi('c-broken', '2026-04-01T00:00:00Z', remoteA, 'Cannot load'),
      },
      failGetIds: new Set(['c-broken']),
    });
    try {
      await store.refreshModelProviders();
      await store.loadChatsFromHost();
      assert.equal(store.getState().sessions.find(s => s.id === 'c-api-open').unloaded, true);
      assert.equal(store.getState().sessions.find(s => s.id === 'c-api-send').unloaded, true);
      assert.equal(store.getState().sessions.find(s => s.id === 'c-broken').unloaded, true);

      // 2a: selecting unloaded API chat restores state.remoteModel once lazy-load resolves
      store.selectSession('c-api-open');
      await new Promise(r => setTimeout(r, 25));
      assert.deepEqual(store.getState().remoteModel, remoteA, 'ensureSessionLoaded syncs state.remoteModel for active chat');

      // 2b: sendMessage directly to an unloaded API chat loads it first so remoteModel & prior history are preserved
      await store.sendMessage('Continue API thread', { sessionId: 'c-api-send' });
      assert.equal(host.streams.length, 1);
      assert.deepEqual(host.streams[0].body.remoteModel, remoteB, 'sendMessage uses loaded chat remoteModel');
      assert.equal(host.streams[0].body.history.length, 2, 'sendMessage includes loaded prior history');

      // 2c: transient lazy-load failure aborts sendMessage with an error toast and never corrupts the unloaded stub
      const streamsBefore = host.streams.length;
      const toastsBefore = store.getState().toasts.length;
      await store.sendMessage('Should abort safely', { sessionId: 'c-broken' });
      assert.equal(host.streams.length, streamsBefore, 'failed lazy-load never starts a stream');
      assert.equal(host.puts.filter(p => p.id === 'c-broken').length, 0, 'failed lazy-load never writes stub');
      const broken = store.getState().sessions.find(s => s.id === 'c-broken');
      assert.equal(broken.unloaded, true, 'stub stays unloaded after failed lazy-load');
      assert.equal(broken.messages.length, 0, 'stub messages remain empty');
      assert.ok(store.getState().toasts.length > toastsBefore, 'error toast shown on failed lazy-load');
    } finally {
      restore();
    }
  }

  // 3. Archived chats stay until the person deletes them (only the trash expires): a start neither reads, writes nor removes them,
  //    also those archived long ago by a version that did not note when.
  {
    const mkArch = (id, updatedAt, archived) => ({
      rev: 1,
      bytes: 20 * 1024 * 1024,
      session: {
        id, title: `Chat ${id}`, createdAt: updatedAt, updatedAt,
        messages: [{ id: `m-${id}`, role: 'user', content: `Body of ${id}`, at: updatedAt }],
        workspace: 'ws', tokensIn: 0, tokensOut: 0,
        ...(archived ? { archived: true } : {}),
      },
    });
    const { store, host, restore } = await loadStore({
      hostChats: {
        'c-active': mkArch('c-active', '2026-04-05T00:00:00Z', false),
        'arch-1': mkArch('arch-1', '2026-04-04T00:00:00Z', true),
        'arch-2': mkArch('arch-2', '2026-04-03T00:00:00Z', true),
        'arch-3': mkArch('arch-3', '2026-04-02T00:00:00Z', true),
        'arch-4': mkArch('arch-4', '2026-04-01T00:00:00Z', true),
      },
    });
    try {
      await store.loadChatsFromHost();
      store.pruneExpiredTrash(Date.now() + 365 * 24 * 3600_000);
      await store.flushSessions();
      await new Promise(r => setTimeout(r, 30));
      assert.deepEqual(host.gets.filter(id => id.startsWith('arch-')), [], 'startup RAM stays within the #11424 cap');
      assert.deepEqual([host.puts, host.deletes], [[], []]);
      for (const id of ['arch-1', 'arch-2', 'arch-3', 'arch-4']) {
        const stub = store.getState().sessions.find(s => s.id === id);
        assert.equal(stub.unloaded, true, id);
        assert.equal(stub.archived, true, id);
      }
    } finally {
      restore();
    }
  }
});

