/**
 * Lightweight UI, RAM, streaming CPU, compositor VRAM & bundle diet regression tests.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const here = (p) => fileURLToPath(new URL(p, import.meta.url));
const read = (p) => readFileSync(here(`../${p}`), 'utf8');

let bundleSeq = 0;
async function bundle(entry, plugins = [], reactAlias = here('./helpers/react-stub.mjs')) {
  const result = await build({
    entryPoints: [here(entry)],
    bundle: true,
    format: 'esm',
    platform: 'node',
    write: false,
    logLevel: 'silent',
    alias: reactAlias ? { react: reactAlias } : undefined,
    loader: { '.json': 'json' },
    plugins,
  });
  const salted = `${result.outputFiles[0].text}\n/* lightweight-ui-${++bundleSeq} */\n`;
  return import(`data:text/javascript;base64,${Buffer.from(salted).toString('base64')}`);
}

function fakeStorage(initial = {}) {
  const map = new Map(Object.entries(initial));
  return {
    map,
    get length() { return map.size; },
    key: (i) => [...map.keys()][i] ?? null,
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => { map.set(k, String(v)); },
    removeItem: (k) => { map.delete(k); },
  };
}

test('session-persist: hash-only sent tracking retains zero JSON strings and serializes adopted sessions once', async () => {
  const persist = await bundle('../src/lib/session-persist.ts');
  const {
    createSessionWriter,
    serializeSession,
    sessionFingerprint,
    purgeMigratedBrowserSessions,
    LEGACY_SESSIONS_KEY,
    SESSION_INDEX_KEY,
    SESSION_KEY_PREFIX,
    HOST_FLAG_KEY,
  } = persist;

  const puts = [];
  const serialized = [];
  const transport = {
    async list() { return { chats: [] }; },
    async get() { return null; },
    async put(id, text, baseRev) {
      puts.push({ id, len: text.length, baseRev });
      return { rev: (baseRev ?? 0) + 1, conflict: false };
    },
    async remove() {},
    async importMany() { return { imported: [], skipped: [], failed: [] }; },
  };

  const writer = createSessionWriter({
    transport,
    onSerialize: (s) => serialized.push(s.id),
  });

  const secretPayload = 'UNIQUE_SESSION_PAYLOAD_' + 'X'.repeat(50_000);
  const adopted = {
    id: 's_boot',
    title: 'Boot Chat',
    createdAt: '2026-11-30T00:00:00Z',
    updatedAt: '2026-11-30T00:00:00Z',
    workspace: 'C:/w',
    tokensIn: 10,
    tokensOut: 20,
    messages: [{ id: 'm1', role: 'assistant', content: secretPayload }],
  };

  // Boot adopt + schedule + flush must serialize `adopted` only ONCE and send 0 PUTs.
  writer.adopt(adopted, 3);
  assert.deepEqual(serialized, ['s_boot'], 'adopt serializes once to record fingerprint');
  writer.schedule([adopted]);
  await writer.flush();
  assert.deepEqual(serialized, ['s_boot'], 'clean adopted session is NOT serialized a second time on schedule+flush');
  assert.equal(puts.length, 0, 'clean adopted session sends zero PUTs');
  assert.equal(writer.dirty(adopted), false);

  const info = writer.sentInfo('s_boot');
  assert.ok(info, 'fingerprint metadata recorded for adopted session');
  assert.equal(info.chars, serializeSession(adopted).length);
  assert.equal(info.fp.length, 32, 'compact 128-bit hex fingerprint');
  assert.ok(!JSON.stringify(info).includes('UNIQUE_SESSION_PAYLOAD_'), 'no session JSON text is retained in sent map');
  assert.deepEqual(info, sessionFingerprint(serializeSession(adopted)));

  // Mutating into a new Session object serializes once, sends once, and updates fingerprint without pinning JSON.
  const updated = {
    ...adopted,
    updatedAt: '2026-11-30T00:01:00Z',
    messages: [...adopted.messages, { id: 'm2', role: 'user', content: 'follow up' }],
  };
  assert.equal(writer.dirty(updated), true);
  writer.schedule([updated]);
  await writer.flush();
  assert.equal(puts.length, 1);
  assert.equal(writer.rev('s_boot'), 4);
  assert.equal(writer.dirty(updated), false);
  const nextInfo = writer.sentInfo('s_boot');
  assert.notEqual(nextInfo.fp, info.fp);
  assert.equal(nextInfo.chars, serializeSession(updated).length);
  assert.ok(!JSON.stringify(nextInfo).includes('UNIQUE_SESSION_PAYLOAD_'));

  // Legacy localStorage cleanup only runs once HOST_FLAG_KEY === '1'.
  const unmigrated = fakeStorage({
    [LEGACY_SESSIONS_KEY]: '[{"id":"a"}]',
    [SESSION_INDEX_KEY]: '{"ids":["a"]}',
    [`${SESSION_KEY_PREFIX}a`]: '{"id":"a"}',
    'strata.prefs.v2': '{"theme":"dark"}',
  });
  assert.equal(purgeMigratedBrowserSessions(unmigrated), 0, 'leaves browser storage untouched before HOST_FLAG_KEY');
  assert.ok(unmigrated.getItem(LEGACY_SESSIONS_KEY));

  unmigrated.setItem(HOST_FLAG_KEY, '1');
  assert.equal(purgeMigratedBrowserSessions(unmigrated), 3, 'removes v1 list, v2 index, and v2 per-chat keys');
  assert.equal(unmigrated.getItem(LEGACY_SESSIONS_KEY), null);
  assert.equal(unmigrated.getItem(SESSION_INDEX_KEY), null);
  assert.equal(unmigrated.getItem(`${SESSION_KEY_PREFIX}a`), null);
  assert.equal(unmigrated.getItem('strata.prefs.v2'), '{"theme":"dark"}', 'unrelated preferences stay intact');
});

test('useNative selector stability & hidden-window poll pause', async () => {
  const syncReads = [];
  const customReactPlugin = {
    name: 'custom-react',
    setup(b) {
      b.onResolve({ filter: /^react$/ }, () => ({ path: 'react', namespace: 'mock-react' }));
      b.onResolve({ filter: /\/client$/ }, () => ({ path: 'client', namespace: 'mock-client' }));
      b.onLoad({ filter: /.*/, namespace: 'mock-react' }, () => ({
        loader: 'js',
        contents: `
          export function useSyncExternalStore(subscribe, getSnapshot) {
            const unsub = subscribe(() => { globalThis.__nativeNotifies = (globalThis.__nativeNotifies || 0) + 1; });
            globalThis.__lastUnsub = unsub;
            return getSnapshot();
          }
          export function useEffect() {}
        `,
      }));
      b.onLoad({ filter: /.*/, namespace: 'mock-client' }, () => ({
        loader: 'js',
        contents: `export const api = { get: async () => ({ available: true, jobs: [], instances: [] }), post: async () => ({}) };`,
      }));
    },
  };
  void syncReads;
  const nativeMod = await bundle('../src/lib/native.ts', [customReactPlugin], null);
  const { useNative, applyNativeEvent, nativePollDelay } = nativeMod;

  const baseState = {
    available: true,
    version: '0.2.23',
    repo: '',
    summary: 'ok',
    error: null,
    catalog: null,
    installed: { models: [], data_folder: 'C:/m', engine: { version: '0.1.70' } },
    hardware: null,
    fields: [],
    defaultId: 'i1',
    jobs: [],
    capabilities: { updates: true, rollback: true, calibration: true },
    instances: [{
      id: 'i1', apiModelId: 'qwen', model: 'q2_0', label: 'Qwen', port: 8000, gpus: [0],
      status: 'ready', phase: 'generating', loadedAt: 'now', error: null,
      metrics: { live: { tok_s: 42.1 }, hardware: { gpu_temp: 61 } },
    }],
  };

  applyNativeEvent(baseState);
  assert.equal(useNative().version, '0.2.23', 'default identity selector remains compatible');

  const selectVer = (n) => `${n?.available ? '1' : '0'}|${n?.version ?? ''}|${n?.installed?.engine?.version ?? ''}`;
  const firstSlice = useNative(selectVer);
  assert.equal(firstSlice, '1|0.2.23|0.1.70');

  // Simulate 2.5s GPU telemetry update: version slice stays Object.is-identical so AppShell does not re-render.
  applyNativeEvent({
    ...baseState,
    instances: [{
      ...baseState.instances[0],
      metrics: { live: { tok_s: 48.9 }, hardware: { gpu_temp: 66 } },
    }],
  });
  const secondSlice = useNative(selectVer);
  assert.equal(Object.is(firstSlice, secondSlice), true, 'narrow selector returns identical primitive across GPU metrics ticks');

  assert.equal(nativePollDelay(baseState, false), 2500);
  assert.equal(nativePollDelay(baseState, true), null, 'polling pauses completely while document is hidden');
});

test('browser-view clears base64 frames and stageHtml on inactive event and forgets deleted sessions', async () => {
  const mockClient = {
    name: 'mock-client',
    setup(b) {
      b.onResolve({ filter: /\/client$/ }, () => ({ path: 'client', namespace: 'mock-client' }));
      b.onLoad({ filter: /.*/, namespace: 'mock-client' }, () => ({
        loader: 'js',
        contents: `
          export const closedBrowserSessions = [];
          export const api = {
            get: async () => ({ state: null }),
            post: async (path, body) => { if (path === '/api/visual-browser/close') closedBrowserSessions.push(body.sessionId); return {}; },
          };
        `,
      }));
    },
  };
  const bv = await bundle('../src/lib/browser-view.ts', [mockClient]);
  const { applyBrowserViewEvent, getBrowserViewState, hasActiveBrowserView, forgetBrowserView, closeBrowserSession } = bv;

  const bigFrame = 'data:image/jpeg;base64,' + 'A'.repeat(64_000);
  const bigHtml = '<!doctype html><html><body>' + 'B'.repeat(32_000) + '</body></html>';

  applyBrowserViewEvent({
    sessionId: 's_vb',
    active: true,
    url: 'http://127.0.0.1:8791/stage',
    title: 'Preview',
    stageHtml: bigHtml,
    frame: bigFrame,
    highlight: { x: 10, y: 10, width: 50, height: 20 },
  });
  assert.equal(hasActiveBrowserView('s_vb'), true);
  assert.equal(getBrowserViewState('s_vb').frame, bigFrame);
  assert.equal(getBrowserViewState('s_vb').stageHtml, bigHtml);

  // Inactive snapshot drops multi-MB screenshot & staged HTML immediately.
  applyBrowserViewEvent({ sessionId: 's_vb', active: false });
  assert.equal(hasActiveBrowserView('s_vb'), false);
  assert.equal(getBrowserViewState('s_vb').frame, null, 'inactive browser view releases base64 screenshot');
  assert.equal(getBrowserViewState('s_vb').stageHtml, null, 'inactive browser view releases staged HTML');
  assert.equal(getBrowserViewState('s_vb').highlight, null);

  forgetBrowserView('s_vb');
  assert.equal(getBrowserViewState('s_vb'), null, 'forgetBrowserView removes session state completely');

  applyBrowserViewEvent({ sessionId: 's_vb2', active: true, frame: bigFrame });
  await closeBrowserSession('s_vb2');
  assert.equal(getBrowserViewState('s_vb2'), null);
});

test('streaming Markdown segments keep immutable prefixes and render identical HTML; boardNeedCount skips plainLine', async () => {
  const mdEntry = `
    import React from 'react';
    import { renderToStaticMarkup } from 'react-dom/server';
    import { Markdown, splitMarkdownSegments } from './src/components/Markdown.tsx';
    export { splitMarkdownSegments };
    export const renderMd = (text) => renderToStaticMarkup(React.createElement(Markdown, { text }));
  `;
  const mdBuilt = await build({
    stdin: { contents: mdEntry, resolveDir: here('..'), loader: 'ts' },
    bundle: true,
    write: false,
    platform: 'node',
    format: 'esm',
    jsx: 'automatic',
    external: ['katex', 'katex/dist/katex.min.css', 'react', 'react-dom', 'react-dom/server', 'react/jsx-runtime'],
    plugins: [{
      name: 'ui-stub',
      setup(b) {
        b.onResolve({ filter: /^\.\/ui$/ }, () => ({ path: 'ui', namespace: 'stub' }));
        b.onLoad({ filter: /.*/, namespace: 'stub' }, () => ({
          contents: 'export const Dialog = () => null; export const IconBtn = () => null; export const Btn = () => null; export const Icon = () => null;',
        }));
      },
    }],
  });
  const { writeFileSync, mkdtempSync, rmSync } = await import('node:fs');
  const { resolve } = await import('node:path');
  const tmp = mkdtempSync(resolve(here('..'), 'node_modules', '.lw-md-'));
  const modPath = resolve(tmp, 'md.mjs');
  writeFileSync(modPath, mdBuilt.outputFiles[0].text);
  try {
    const { splitMarkdownSegments, renderMd } = await import(`file://${modPath.replaceAll('\\', '/')}`);
    const longDoc = Array.from({ length: 12 }, (_, i) => (
      `## Section ${i + 1}\n\nParagraph ${i + 1} with **bold**, \`src/file${i}.ts\`, and a list:\n\n- bullet one for section ${i + 1}\n- bullet two for section ${i + 1}\n\n\`\`\`ts\nexport const v${i} = ${i};\n\`\`\``
    )).join('\n\n');

    const segsBefore = splitMarkdownSegments(longDoc);
    assert.ok(segsBefore.length >= 3, `expected >= 3 memoizable segments, got ${segsBefore.length}`);
    const segsAfter = splitMarkdownSegments(longDoc + '\n\nStreaming tail token...');
    assert.deepEqual(
      segsAfter.slice(0, segsBefore.length - 1),
      segsBefore.slice(0, segsBefore.length - 1),
      'all completed prefix segments remain string-identical when tokens append to the tail',
    );
    assert.equal(renderMd('One\n\nTwo\n\n```js\nconst a = 1;\n```'), '<p>One</p><p>Two</p>' + renderMd('```js\nconst a = 1;\n```'));
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }

  const boardMod = await bundle('../src/lib/board.ts');
  const now = Date.now();
  const sampleInput = {
    tasks: [
      { id: 't_err', title: 'Broken', prompt: 'p', frequency: 'daily', at: '08:00', weekday: 1, timeZone: 'UTC', enabled: true, status: 'error', error: 'boom', finishedAt: new Date(now - 1000).toISOString() },
      { id: 't_ok', title: 'Done', prompt: 'p', frequency: 'daily', at: '08:00', weekday: 1, timeZone: 'UTC', enabled: true, status: 'done', finishedAt: new Date(now - 1000).toISOString() },
    ],
    sessions: [
      {
        id: 'c_wait', title: 'Wait', workspace: 'C:/w', createdAt: new Date(now - 5000).toISOString(), updatedAt: new Date(now - 1000).toISOString(), tokensIn: 0, tokensOut: 0,
        messages: [{ id: 'm1', role: 'assistant', content: '```py\n' + 'x = 1\n'.repeat(20_000), streaming: true, tools: [{ id: 'tc1', name: 'write_file', args: {}, preview: 'a.txt', effect: 'write', scope: 'write', target: 'a.txt', state: 'proposed', live: true }] }],
      },
    ],
    liveChats: ['c_wait'],
    loopChats: [],
    pending: null,
    activeSession: null,
    now,
  };
  assert.equal(boardMod.boardNeedCount(sampleInput), boardMod.boardCards(sampleInput).need);
  assert.equal(boardMod.plainLine('```ts\n' + 'const x = 1;\n'.repeat(10_000)), '', 'unclosed streaming code fence returns empty plainLine in O(1)');
});

test('source contracts: conditional sourcemaps, scoped superellipse, hidden-window animation pause, and single-blur dialogs', () => {
  const viteCfg = read('vite.config.ts');
  assert.match(viteCfg, /sourcemap:\s*process\.env\.STRATA_SOURCEMAP\s*===\s*'1'/);

  const appCss = read('src/styles/app.css');
  assert.doesNotMatch(appCss, /\*,\s*\*::before,\s*\*::after\s*\{\s*corner-shape:/);
  assert.match(appCss, /\.st-card,[\s\S]*?corner-shape:\s*var\(--st-corner-shape\)/);
  assert.match(appCss, /html\[data-window-hidden\] \*/);
  assert.match(appCss, /animation-play-state:\s*paused !important/);

  const liquidCss = read('src/styles/liquid.css');
  assert.doesNotMatch(liquidCss, /^\.dialog-surface\s*\{[^}]*backdrop-filter:/m);
  assert.doesNotMatch(liquidCss, /^\.nav\s*\{[^}]*backdrop-filter:/m);
});

test('browser view changes ignore stale updates and cannot revive closed or unrelated tabs', async () => {
  const mockClient = {
    name: 'browser-controls',
    setup(b) {
      b.onResolve({ filter: /\/client$/ }, () => ({ path: 'client', namespace: 'controls' }));
      b.onLoad({ filter: /.*/, namespace: 'controls' }, () => ({
        contents: `export const api = { post: (path, body) => path.endsWith('close') ? Promise.resolve() :
          new Promise(resolve => { globalThis.resolveBrowserView = state => resolve({state}); }) };`,
      }));
    },
  };
  const b = await bundle('../src/lib/browser-view.ts', [mockClient]);
  const view = {sessionId: 'one', active: true, viewport: {preset:'desktop'}, updatedAt: 1};
  const mobile = {...view, viewport:{preset:'mobile'}, updatedAt: 2};
  try {
    b.applyBrowserViewEvent(view);
    const wrong = b.setBrowserViewport('one', 'mobile');
    globalThis.resolveBrowserView({...mobile, sessionId:'two'});
    await assert.rejects(wrong, /not confirmed/);
    assert.equal(b.getBrowserViewState('two'), null);
    assert.equal(b.getBrowserViewState('one').viewport.preset, 'desktop');
    const changed = b.setBrowserViewport('one', 'mobile');
    b.applyBrowserViewEvent({...view, updatedAt: 3});
    globalThis.resolveBrowserView(mobile);
    await changed;
    assert.equal(b.getBrowserViewState('one').viewport.preset, 'desktop');
    const pending = b.setBrowserViewport('one', 'mobile');
    await b.closeBrowserSession('one');
    globalThis.resolveBrowserView(mobile);
    await pending;
    assert.equal(b.getBrowserViewState('one'), null);
    b.applyBrowserViewEvent(mobile);
    b.applyBrowserViewEvent({...view, openedAt:1, updatedAt:4});
    assert.equal(b.getBrowserViewState('one'), null, 'a newer frame of the closed browser stays hidden');
    b.applyBrowserViewEvent({...view, active:false, updatedAt:5});
    b.applyBrowserViewEvent({...view, updatedAt:4});
    assert.equal(b.getBrowserViewState('one'), null, 'queued stream events stay closed');
    b.applyBrowserViewEvent({...view, updatedAt:6});
    assert.equal(b.hasActiveBrowserView('one'), true, 'new browser in the same chat can open');
  } finally { delete globalThis.resolveBrowserView; }
});
