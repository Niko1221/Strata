/**
 * appreview9 regression suite (v0.2.45 RC polish):
 * - TODO 1: Calm, non-duplicate major-only thinking milestones (ReasoningBlock & reasoning.ts)
 * - TODO 2: Fix "A active" typo in lifecyclePolicy, never let remote/cloud turns block local model loads,
 *           and recommend downloaded local models with 1-click Load in ChatWelcome when no local model is loaded
 * - TODO 3: Eliminate chat vertical flickering across rapid thinking <-> writing <-> tool transitions
 *           (monotonic ReasoningBlock preview, suppressed transient StatusLine, compact DraftLines, fixed 1-line StageChecklist header)
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build, transform } from 'esbuild';
import { createChatStore } from '../server/chat-store.mjs';
import { installFakeHostFetch } from './helpers/fake-host-chats.mjs';

const require = createRequire(import.meta.url);
const here = rel => fileURLToPath(new URL(`../${rel}`, import.meta.url));
const read = rel => readFileSync(new URL(`../${rel}`, import.meta.url), 'utf8').replace(/\r\n/g, '\n');

async function loadTs(rel, extraPlugins = []) {
  const out = await build({
    entryPoints: [here(rel)],
    bundle: true,
    write: false,
    format: 'esm',
    platform: 'node',
    alias: { react: here('tests/helpers/react-stub.mjs') },
    loader: { '.css': 'empty', '.json': 'json' },
    jsx: 'automatic',
    logLevel: 'silent',
    plugins: extraPlugins,
  });
  return import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`);
}

async function bundleCjs(rel, extraPlugins = []) {
  const React = require('react');
  const { renderToStaticMarkup } = require('react-dom/server');
  const out = await build({
    entryPoints: [here(rel)],
    bundle: true,
    write: false,
    format: 'cjs',
    platform: 'node',
    jsx: 'automatic',
    external: ['react', 'react-dom', 'react/jsx-runtime'],
    loader: { '.css': 'empty', '.json': 'json' },
    logLevel: 'silent',
    plugins: extraPlugins,
  });
  const react = { ...React, useSyncExternalStore: (_, get) => get() };
  const mod = { exports: {} };
  new Function('module', 'exports', 'require', out.outputFiles[0].text)(
    mod,
    mod.exports,
    id => (id === 'react' ? react : require(id)),
  );
  return { mod: mod.exports, render: (Comp, props) => renderToStaticMarkup(React.createElement(Comp, props)) };
}

test('TODO 2: lifecyclePolicy never outputs "A active", uses numeric "1 active", and remote/cloud chats never block local model loading', async () => {
  const { code } = await transform(read('src/lib/lifecycle.ts'), { loader: 'ts', format: 'esm' });
  const { lifecyclePolicy } = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);

  const blockedStreaming = lifecyclePolicy({
    connected: true,
    streaming: true,
    stats: { running: 0, waiting: 0 },
    busy: {},
  });
  assert.equal(blockedStreaming.allowed, false);
  assert.doesNotMatch(blockedStreaming.reason, /\bA active\b/, 'never emits literal "A active"');
  assert.match(blockedStreaming.reason, /^1 active · 0 queued\. Finish or cancel requests first\.$/);

  const blockedRunning = lifecyclePolicy({
    connected: true,
    streaming: false,
    stats: { running: 2, waiting: 1 },
    busy: {},
  });
  assert.equal(blockedRunning.allowed, false);
  assert.match(blockedRunning.reason, /^2 active · 1 queued\./);

  // Store-level verification: a remote/cloud API turn (e.g. DeepSeek API) increments liveChats
  // WITHOUT incrementing localLiveChats and MUST keep lifecycleStatus().allowed === true!
  const hostDir = mkdtempSync(join(tmpdir(), 'strata-appreview9-'));
  const chatStore = createChatStore({ dir: hostDir });
  const fakeHost = installFakeHostFetch(chatStore);
  try {
    globalThis.window ??= globalThis;
    globalThis.document ??= {
      addEventListener() {},
      hasFocus: () => true,
      visibilityState: 'visible',
      documentElement: { dataset: {}, style: { setProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } },
    };
    const memory = new Map();
    globalThis.localStorage = {
      get length() { return memory.size; },
      key: i => [...memory.keys()][i] ?? null,
      getItem: k => memory.get(k) ?? null,
      setItem: (k, v) => { memory.set(k, v); },
      removeItem: k => memory.delete(k),
    };
    globalThis.navigator ??= { language: 'en' };
    globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} });

    globalThis.__streamsA9 = [];
    const mockClient = {
      name: 'mock-client-a9',
      setup(b) {
        b.onResolve({ filter: /\/client$/ }, () => ({ path: 'mock-client-a9', namespace: 'mock' }));
        b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({
          loader: 'js',
          contents: `
            export class ApiError extends Error {}
            const reject = async () => { throw new Error('offline'); };
            export const api = { get: reject, post: async () => ({}), put: reject, patch: reject, del: reject, delete: reject };
            export function onEvent() { return () => {}; }
            export async function streamPost(path, body, onFrame) {
              await new Promise(release => globalThis.__streamsA9.push({ body, onFrame, release }));
            }`,
        }));
      },
    };
    const store = await loadTs('src/lib/store.ts', [mockClient]);
    await store.loadChatsFromHost();
    Object.assign(store.getState(), {
      connection: 'live',
      serving: { stats: { running: 0, waiting: 0 } },
      busy: {},
      providers: {
        connections: [{ id: 'conn-ds', name: 'DeepSeek', models: [{ id: 'deepseek-reasoner', name: 'DeepSeek Reasoner' }] }],
      },
    });

    // Start a remote/cloud API chat turn
    store.newSession();
    store.selectRemoteModel({ connectionId: 'conn-ds', modelId: 'deepseek-reasoner' });
    const remoteTurn = store.sendMessage('Build an animated lighthouse');
    for (let i = 0; i < 200 && globalThis.__streamsA9.length < 1; i++) await new Promise(r => setTimeout(r, 5));
    assert.equal(globalThis.__streamsA9.length, 1);

    // Switch to a finished local chat while DeepSeek API is still streaming in the other chat
    const localChat = store.newSession();
    store.selectSession(localChat.id);
    store.selectRemoteModel(null);

    assert.equal(store.getState().liveChats, 1, 'remote chat counts in liveChats');
    assert.equal(store.getState().localLiveChats, 0, 'remote chat does NOT count in localLiveChats');
    const gateDuringRemote = store.lifecycleStatus();
    assert.equal(gateDuringRemote.allowed, true, 'remote/cloud streaming never blocks loading a local model');

    globalThis.__streamsA9[0].onFrame({ type: 'done', tokensIn: 10, tokensOut: 10, durationMs: 500, finishReason: 'stop' });
    globalThis.__streamsA9[0].release();
    await remoteTurn;
    assert.equal(store.getState().liveChats, 0);
    assert.equal(store.getState().localLiveChats, 0);
  } finally {
    fakeHost.restore();
    rmSync(hostDir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
  }
});

test('TODO 2: ChatWelcome recommends downloaded local models with 1-click Load instead of showing "Model change unavailable" when no local model is loaded', async () => {
  globalThis.window ??= globalThis;
  globalThis.localStorage ??= { getItem: () => null, setItem: () => {}, removeItem: () => {} };
  globalThis.navigator ??= { language: 'en' };
  const fakeNative = {
    available: true,
    checking: false,
    packaged: false,
    error: null,
    hardware: { ram_gb: 64, gpus: [{ index: 0, vendor: 'nvidia', name: 'NVIDIA GeForce RTX 5070', vram_gb: 12, usable: true }] },
    engine: { usable: true, backend: 'cuda', shapes: [] },
    instances: [], // NO local model loaded!
    jobs: [],
    catalog: {
      contexts: [131072],
      families: [{
        family: 'qwen4-35b-a3b',
        title: 'Qwen4-35B-A3B',
        images: true,
        sizes: [{ id: 'qwen4-35b-a3b-compact', model: 'Compact', download_gb: 12.1, ram_gb: 16, on_this_pc: 'fits', installed: true }],
      }],
    },
    installed: {
      models: [{ model: 'qwen4-35b-a3b-compact', model_name: 'Qwen4-35B-A3B Compact', ready: true, config: 'strata-qwen4.json' }],
    },
  };
  const stubs = {
    name: 'welcome-stubs',
    setup(b) {
      b.onResolve({ filter: /^\.\.\/lib\/native$/ }, () => ({ path: 'native', namespace: 'stub' }));
      b.onLoad({ filter: /^native$/, namespace: 'stub' }, () => ({
        loader: 'js',
        contents: `
          export const useNative = () => globalThis.__a9Native;
          export const nativeState = () => globalThis.__a9Native;
          export const installedListPending = () => false;
          export const refreshNative = async () => {};
          export const nativeAction = async () => ({ id: 'j1', state: 'done' });
        `,
      }));
      b.onResolve({ filter: /^\.\.\/lib\/store$/ }, () => ({ path: 'store', namespace: 'stub' }));
      b.onLoad({ filter: /^store$/, namespace: 'stub' }, () => ({
        loader: 'js',
        contents: `
          const st = { language: 'en', connection: 'live', engineReviewOpen: false, providers: { connections: [] } };
          export const useStore = sel => sel(st);
          export const getState = () => st;
          export const useLifecycle = () => ({ allowed: false, reason: '1 active · 0 queued. Finish or cancel requests first.' });
          export const lifecycleStatus = () => ({ allowed: false, reason: '1 active · 0 queued. Finish or cancel requests first.' });
          export const go = () => {};
          export const openEngineReview = () => {};
          export const selectRemoteModel = () => {};
          export const setSettingsSection = () => {};
          export const dismissActionError = () => {};
          export const dismissToast = () => {};
          export const holdToast = () => {};
          export const releaseToast = () => {};
        `,
      }));
      b.onResolve({ filter: /^\.\.\/lib\/engine-setup$/ }, () => ({ path: 'es', namespace: 'stub' }));
      b.onLoad({ filter: /^es$/, namespace: 'stub' }, () => ({ loader: 'js', contents: 'export const useEngineNeeded = () => false;' }));
      b.onResolve({ filter: /^\.\.\/lib\/files$/ }, () => ({ path: 'files', namespace: 'stub' }));
      b.onLoad({ filter: /^files$/, namespace: 'stub' }, () => ({
        loader: 'js',
        contents: `
          export const useDownloads = () => ({ status: 'ready', items: [], commands: new Map() });
          export const bytesLabel = () => '0 B';
          export const downloadAction = async () => {};
          export const downloadProgress = () => ({ percent: 0, phase: 'done' });
        `,
      }));
    },
  };
  globalThis.__a9Native = fakeNative;
  const { mod, render } = await bundleCjs('src/components/ChatWelcome.tsx', [stubs]);
  const html = render(mod.ChatWelcome, { owner: 'strata.chat-draft.s1', compact: true });
  assert.doesNotMatch(html, /Model change unavailable/, 'never dead-ends with Model change unavailable when no local model is loaded');
  assert.doesNotMatch(html, /A active/, 'never shows broken "A active" text');
  assert.match(html, /Qwen4 35B/, 'recommends downloaded local model');
  assert.match(html, />Load<\/button>/, 'offers clean 1-click Load action');
});

test('TODO 3: Rapid 10-transition DeepSeek-style streaming turn never unmounts ReasoningBlock preview, never flickers StatusLine, keeps DraftLines compact, and keeps StageChecklist 1-line fixed height', async () => {
  globalThis.window ??= globalThis;
  globalThis.localStorage ??= { getItem: () => null, setItem: () => {}, removeItem: () => {} };
  globalThis.navigator ??= { language: 'en' };

  const { mod: rzMod, render: renderRz } = await bundleCjs('src/components/ReasoningBlock.tsx');
  const { mod: delivMod, render: renderDeliv } = await bundleCjs('src/components/Deliverables.tsx');

  const statusStubs = {
    name: 'status-stubs',
    setup(b) {
      b.onResolve({ filter: /^\.\.\/lib\/store$/ }, () => ({ path: 'st', namespace: 'stub' }));
      b.onLoad({ filter: /^st$/, namespace: 'stub' }, () => ({
        loader: 'js',
        contents: 'export const useStore = sel => sel({ sessions: [globalThis.__a9Session] });',
      }));
      b.onResolve({ filter: /^\.\/TelemetryPopover$/ }, () => ({ path: 'tp', namespace: 'stub' }));
      b.onLoad({ filter: /^tp$/, namespace: 'stub' }, () => ({
        loader: 'js',
        contents: 'export const useChatReadout = () => globalThis.__a9Readout;',
      }));
    },
  };
  const { mod: stMod, render: renderSt } = await bundleCjs('src/components/StatusLine.tsx', [statusStubs]);

  const baseAt = new Date(1_700_000_000_000).toISOString();
  const reasoning1 = '## 1. Scene Architecture\nSetting up procedural Three.js ocean scene.\n';
  const reasoning2 = reasoning1 + '**Lighthouse Tower & Rotating Beam**: Constructing layered stonework and volumetric cone.\nRunning quick verification on coordinates.\n';
  const reasoning3 = reasoning2 + 'Step 3: Coastal foam and dynamic weather fog\nWriting final shader adjustments.\n';

  // 10 rapid DeepSeek-style transitions: thinking -> tool -> thinking -> text -> tool -> thinking -> tool -> text -> thinking -> done
  const transitions = [
    { name: 't1-thinking', streaming: true, reasoningStartedAt: 1_700_000_001_000, reasoning: reasoning1, content: '', phase: 'thinking', hasStage: false },
    { name: 't2-tool',     streaming: true, reasoningStartedAt: undefined,         reasoning: reasoning1, content: '', phase: 'tool',     hasStage: true  },
    { name: 't3-thinking', streaming: true, reasoningStartedAt: 1_700_000_004_000, reasoning: reasoning2, content: '', phase: 'thinking', hasStage: true  },
    { name: 't4-text',     streaming: true, reasoningStartedAt: undefined,         reasoning: reasoning2, content: 'Building the scene...', phase: 'answering', hasStage: true },
    { name: 't5-tool',     streaming: true, reasoningStartedAt: undefined,         reasoning: reasoning2, content: 'Building the scene...', phase: 'tool',      hasStage: true },
    { name: 't6-thinking', streaming: true, reasoningStartedAt: 1_700_000_008_000, reasoning: reasoning3, content: 'Building the scene...', phase: 'thinking',  hasStage: true },
    { name: 't7-tool',     streaming: true, reasoningStartedAt: undefined,         reasoning: reasoning3, content: 'Building the scene...', phase: 'tool',      hasStage: true },
    { name: 't8-text',     streaming: true, reasoningStartedAt: undefined,         reasoning: reasoning3, content: 'Done writing files.',   phase: 'answering', hasStage: true },
    { name: 't9-thinking', streaming: true, reasoningStartedAt: 1_700_000_012_000, reasoning: reasoning3, content: 'Done writing files.',   phase: 'thinking',  hasStage: true },
    { name: 't10-done',    streaming: false, reasoningStartedAt: undefined,        reasoning: reasoning3, content: 'All set!',              phase: 'answering', hasStage: true },
  ];

  let prevPreviewCount = 0;
  for (const step of transitions) {
    const msg = {
      id: 'm1',
      role: 'assistant',
      at: baseAt,
      requestId: 'req-ds-1',
      streaming: step.streaming,
      reasoningStartedAt: step.reasoningStartedAt,
      reasoningMs: 4000,
      reasoning: step.reasoning,
      content: step.content,
    };
    const rzHtml = renderRz(rzMod.ReasoningBlock, { message: msg, hasStageChecklist: step.hasStage });
    const hasPreview = rzHtml.includes('class="rz__live-preview"');
    const stepCount = (rzHtml.match(/class="rz__live-step"/g) ?? []).length;

    if (step.streaming) {
      assert.equal(hasPreview, true, `${step.name}: rz__live-preview MUST stay mounted throughout streaming turn (zero mount/unmount bounce)`);
      assert.ok(stepCount >= prevPreviewCount && stepCount <= 3, `${step.name}: preview step count grows monotonically (${prevPreviewCount} -> ${stepCount})`);
      prevPreviewCount = stepCount;
      // When paused mid-turn (tool or text), pulsing blue dot pauses while keeping exact same row count!
      if (step.reasoningStartedAt === undefined) {
        assert.doesNotMatch(rzHtml, /class="rz__live-dot"/, `${step.name}: pulsing dot pauses calmly during tool/text gap`);
      } else {
        assert.match(rzHtml, /class="rz__live-dot"/, `${step.name}: pulsing dot resumes during active thinking`);
      }
    } else {
      assert.equal(hasPreview, false, `${step.name}: collapses cleanly once turn finishes`);
    }

    // StatusLine NEVER flickers in/out during thinking <-> tool <-> text transitions when ReasoningBlock or StageChecklist is active!
    globalThis.__a9Session = { id: 's1', messages: [msg] };
    globalThis.__a9Readout = {
      last: msg,
      frame: { phase: step.phase, code: step.phase === 'tool' ? 'running-tool' : 'model-working' },
      stalled: false,
      status: step.phase === 'thinking' ? 'Thinking' : 'Working',
      now: 1_700_000_015_000,
      prefill: null,
    };
    const stHtml = renderSt(stMod.StatusLine, {
      sessionId: 's1',
      requestId: 'req-ds-1',
      showingDraft: false,
      hasActiveStage: step.hasStage && step.phase === 'tool',
      hasLiveWork: true,
      hasLiveHeader: true,
    });
    assert.equal(stHtml, '', `${step.name}: StatusLine stays silent (no flicker) while ReasoningBlock/StageChecklist owns live status`);
  }

  // Essential alerts (reading prefill progress bar, queued, or 90s stall) STILL show cleanly in StatusLine!
  const activeMsg = { id: 'm1', role: 'assistant', at: baseAt, requestId: 'req-ds-1', streaming: true, content: '', reasoning: reasoning1 };
  globalThis.__a9Session = { id: 's1', messages: [activeMsg] };
  globalThis.__a9Readout = { last: activeMsg, frame: { phase: 'waiting' }, stalled: true, status: 'Working', now: 1_700_000_100_000, prefill: null };
  assert.match(renderSt(stMod.StatusLine, { sessionId: 's1', requestId: 'req-ds-1', hasLiveHeader: true }), /data-stalled="true"/, 'stall alert still surfaces');

  globalThis.__a9Readout = { last: activeMsg, frame: { phase: 'reading' }, stalled: false, status: 'Reading prompt', now: 1_700_000_005_000, prefill: { kind: 'reading', done: 2000, total: 8000, pct: 25 } };
  assert.match(renderSt(stMod.StatusLine, { sessionId: 's1', requestId: 'req-ds-1', hasLiveHeader: true }), /live-status__bar/, 'prefill progress bar still surfaces');

  // Compact DraftLines omits multi-line .act__tail expansion so tool-call drafts stay single-line height!
  const sampleDrafts = [{ id: 'd1', name: 'write', target: 'lighthouse.html', bytes: 4200, lines: 120, tail: 'line 1\nline 2\nline 3' }];
  const compactDraftHtml = renderDeliv(delivMod.DraftLines, { drafts: sampleDrafts, sessionId: 's1', onPreview() {}, compact: true });
  assert.match(compactDraftHtml, /lighthouse\.html/);
  assert.doesNotMatch(compactDraftHtml, /class="act__tail"/, 'compact DraftLines suppresses multi-line .act__tail vertical expansion');

  // Chat.tsx wires compact DraftLines & single consolidated StatusLine with hasLiveHeader; StageChecklist header locks to 1-line fixed height.
  const chatSrc = read('src/screens/Chat.tsx');
  assert.match(chatSrc, /<DraftLines drafts=\{m\.drafts\} sessionId=\{sessionId\} onPreview=\{onPreview\} compact=\{hasStage \|\| !!m\.reasoning\}\/>/);
  assert.match(chatSrc, /hasLiveHeader=\{hasStage \|\| !!m\.reasoning\}/);
  const liveCss = read('src/styles/chat-live.css');
  assert.match(liveCss, /\.chatcol \.stage-card \.stage-card__head\s*\{[^}]*flex-wrap:\s*nowrap;[^}]*height:\s*30px;[^}]*white-space:\s*nowrap;/s);
});
