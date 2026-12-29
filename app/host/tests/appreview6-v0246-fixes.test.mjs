import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { TurnProjector } from '../server/agent/events.mjs';
import { FIT_TEXT } from '../server/agent/context-fit.mjs';
import { createChatStore } from '../server/chat-store.mjs';
import { installFakeHostFetch } from './helpers/fake-host-chats.mjs';

const here = rel => fileURLToPath(new URL(`../${rel}`, import.meta.url));
const read = rel => readFileSync(new URL(`../${rel}`, import.meta.url), 'utf8').replace(/\r\n/g, '\n');

const require = createRequire(import.meta.url);

async function loadTs(rel, extraPlugins = []) {
  const isTsx = rel.endsWith('.tsx');
  const out = await build({
    entryPoints: [here(rel)],
    bundle: true,
    write: false,
    format: isTsx ? 'cjs' : 'esm',
    platform: 'node',
    ...(isTsx ? { external: ['react', 'react-dom', 'react/jsx-runtime'] } : { alias: { react: fileURLToPath(new URL('./helpers/react-stub.mjs', import.meta.url)) } }),
    loader: { '.css': 'empty', '.json': 'json' },
    jsx: 'automatic',
    logLevel: 'silent',
    plugins: extraPlugins,
  });
  if (isTsx) {
    const mod = { exports: {} };
    new Function('module', 'exports', 'require', out.outputFiles[0].text)(mod, mod.exports, require);
    return mod.exports;
  }
  return import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`);
}

const LANGS = ['en', 'de', 'es', 'fr', 'he', 'ja', 'ko', 'pt', 'ru', 'zh'];

test('Problem 1a: Multi-step agent turn context never double-counts cumulative reply.tokens and updates downward after compaction', async () => {
  const { extractNativePrefill, clearTurnPrefillMemory, resetTurnPrefillContext } = await loadTs('src/lib/live-prefill.ts');
  clearTurnPrefillMemory();

  const now = 1_000_000;
  const agentSession = (overrides = {}) => ({
    id: 'chat-a6',
    messages: [{
      id: 'reply-a6',
      role: 'assistant',
      at: new Date(now - 700_000).toISOString(),
      content: '',
      reasoning: 'Building voxel lighthouse...',
      streaming: true,
      remoteModel: false,
      agentTurn: true,
      tokens: 68_456, // cumulative output tokens across earlier steps!
      inputTokens: 104,
      usageSource: 'estimated',
      contextUsed: 78_258,
      contextMax: 131_072,
      ...overrides,
    }],
  });

  // Step 5 reading prompt: prompt_tokens = 78,258, no generated yet -> contextUsed MUST be 78,258 (NOT 78,258 + 68,456 = 146,714!).
  const readingNative = {
    defaultId: 'inst-q4',
    instances: [{
      id: 'inst-q4',
      status: 'ready',
      phase: 'reading',
      context: 131_072,
      metrics: {
        time: now / 1000,
        live: {
          state: 'reading',
          running: 1,
          prompt_tokens: 78_258,
          prompt_total: 78_258,
          prompt_read: 50_000,
          prefill_tok_s_mean: 1070,
        },
        engine: { max_context: 131_072 },
        requests: [],
      },
    }],
  };
  const step5Read = extractNativePrefill(readingNative, agentSession(), [agentSession()], now);
  assert.equal(step5Read.kind, 'reading');
  assert.equal(step5Read.promptTokens, 78_258);
  assert.equal(step5Read.generatedTokens, 0);
  assert.equal(step5Read.contextUsed, 78_258, 'must not add cumulative 68,456 reply.tokens onto 78,258 prompt_tokens');
  assert.equal(step5Read.liveContext, true);
  assert.equal(step5Read.tokPerSec, 1070);

  // Step 5 generating: prompt_tokens = 78,258, generated = 1,200 -> contextUsed = 79,458 (NOT 78,258 + 68,456!).
  const genNative = {
    defaultId: 'inst-q4',
    instances: [{
      id: 'inst-q4',
      status: 'ready',
      phase: 'generating',
      context: 131_072,
      metrics: {
        time: (now + 5_000) / 1000,
        live: {
          state: 'generating',
          running: 1,
          prompt_tokens: 78_258,
          generated: 1_200,
          prefill_tok_s_mean: null,
        },
        engine: { max_context: 131_072 },
        requests: [],
      },
    }],
  };
  const step5Gen = extractNativePrefill(genNative, agentSession({ tokens: 69_656 }), [agentSession({ tokens: 69_656 })], now + 5_000);
  assert.equal(step5Gen.kind, 'busy');
  assert.equal(step5Gen.promptTokens, 78_258);
  assert.equal(step5Gen.generatedTokens, 1_200);
  assert.equal(step5Gen.contextUsed, 79_458);
  assert.equal(step5Gen.liveContext, true);
  assert.equal(step5Gen.tokPerSec, 1070, 'prefill ppts preserved into decode');

  // Idle between tool calls: Serve is idle (!info) -> NEVER fabricate cached 78,258 + cumulative 69,656!
  const idleNative = {
    defaultId: 'inst-q4',
    instances: [{
      id: 'inst-q4',
      status: 'ready',
      phase: 'idle',
      context: 131_072,
      metrics: {
        time: (now + 10_000) / 1000,
        live: { state: 'idle', running: 0 },
        engine: { max_context: 131_072 },
        requests: [{ time: (now + 4_000) / 1000, prompt_tokens: 78_258, prompt_ms: 73_100, reused: 0 }],
      },
    }],
  };
  const betweenTools = extractNativePrefill(idleNative, agentSession({ tokens: 69_656, contextUsed: 79_458 }), [agentSession()], now + 10_000);
  assert.equal(betweenTools.kind, 'busy');
  assert.equal(betweenTools.contextUsed, null, 'idle agent turn defers to authoritative reply.contextUsed');
  assert.equal(betweenTools.liveContext, false);
  assert.equal(betweenTools.tokPerSec, 1070);

  // Compaction clears stale cached promptTokens while preserving observed prefill ppts.
  resetTurnPrefillContext('chat-a6', 'reply-a6');
  const afterCompactionIdle = extractNativePrefill(idleNative, agentSession({ tokens: 69_656, contextUsed: undefined }), [agentSession()], now + 12_000);
  assert.equal(afterCompactionIdle.promptTokens, null, 'stale pre-compaction promptTokens cleared');
  assert.equal(afterCompactionIdle.contextUsed, null);
  assert.equal(afterCompactionIdle.liveContext, false);
  assert.equal(afterCompactionIdle.tokPerSec, 1070, 'prefill ppts still preserved');

  // Step 6 after compaction: smaller live prompt_tokens = 18,500 replaces previous memory cleanly!
  const compactedNative = {
    defaultId: 'inst-q4',
    instances: [{
      id: 'inst-q4',
      status: 'ready',
      phase: 'generating',
      context: 131_072,
      metrics: {
        time: (now + 20_000) / 1000,
        live: {
          state: 'generating',
          running: 1,
          prompt_tokens: 18_500,
          generated: 420,
          prefill_tok_s_mean: 980,
        },
        engine: { max_context: 131_072 },
        requests: [],
      },
    }],
  };
  const step6 = extractNativePrefill(compactedNative, agentSession({ tokens: 72_000, contextUsed: 2_400 }), [agentSession()], now + 20_000);
  assert.equal(step6.promptTokens, 18_500);
  assert.equal(step6.generatedTokens, 420);
  assert.equal(step6.contextUsed, 18_920);
  assert.equal(step6.liveContext, true);
  assert.equal(step6.tokPerSec, 980);

  // Even without calling resetTurnPrefillContext first, a smaller fresh live prompt_tokens replaces cached promptTokens.
  clearTurnPrefillMemory();
  extractNativePrefill(genNative, agentSession({ tokens: 69_656 }), [agentSession()], now + 5_000);
  const directDrop = extractNativePrefill(compactedNative, agentSession({ tokens: 72_000 }), [agentSession()], now + 25_000);
  assert.equal(directDrop.promptTokens, 18_500);
  assert.equal(directDrop.contextUsed, 18_920);
  assert.equal(directDrop.liveContext, true);
});

test('Problem 1b: TelemetryPopover allows live context to drop downward after compaction and PerformancePanel shows live step promptTokens instead of rough 104 estimate', async () => {
  globalThis.window ??= globalThis;
  globalThis.localStorage ??= { getItem: () => null, setItem: () => {} };
  globalThis.navigator ??= { language: 'en' };
  const { applyPrefillToMetrics } = await loadTs('src/components/TelemetryPopover.tsx');
  const { displayInputTokens } = await loadTs('src/components/PerformancePanel.tsx');

  // Monotonic ratchet removed: liveContext === true drops m.used & m.pct immediately from 125,000 -> 18,920!
  const metrics = { promptSpeed: null, used: 125_000, max: 131_072, pct: 95.4 };
  applyPrefillToMetrics(metrics, { kind: 'busy', tokPerSec: 1070, contextUsed: 18_920, liveContext: true });
  assert.equal(metrics.used, 18_920);
  assert.ok(metrics.pct > 14.4 && metrics.pct < 14.5, `expected ~14.4%, got ${metrics.pct}`);
  assert.equal(metrics.promptSpeed, 1070);

  // Historical / cached fallback (liveContext === false) never overwrites a known m.used, only fills null.
  applyPrefillToMetrics(metrics, { kind: 'busy', tokPerSec: 1070, contextUsed: 99_999, liveContext: false });
  assert.equal(metrics.used, 18_920, 'non-live fallback cannot ratchet m.used back up');

  const emptyMetrics = { promptSpeed: null, used: null, max: 131_072, pct: null };
  applyPrefillToMetrics(emptyMetrics, { kind: 'busy', tokPerSec: 800, contextUsed: 4_540, liveContext: false });
  assert.equal(emptyMetrics.used, 4_540);

  // PerformancePanel Input tokens row prefers live Serve promptTokens over rough 104 char/4 estimate during streaming.
  const streamingAgent = { streaming: true, agentTurn: true, inputTokens: 104, usageSource: 'estimated', contextUsed: 79_458 };
  assert.equal(displayInputTokens(streamingAgent, { liveContext: true, promptTokens: 78_258 }, false), 78_258);
  assert.equal(displayInputTokens(streamingAgent, { liveContext: true, promptTokens: 18_500 }, false), 18_500);
  assert.equal(displayInputTokens({ ...streamingAgent, contextUsed: 2_400 }, { liveContext: false, promptTokens: null }, false), 2_400);
  assert.equal(displayInputTokens({ ...streamingAgent, contextUsed: undefined }, { liveContext: false, promptTokens: null }, false), null);
  // Finished / historical replies keep exact reported reply.inputTokens.
  assert.equal(displayInputTokens({ streaming: false, agentTurn: true, inputTokens: 215_000, usageSource: 'reported', contextUsed: 22_000 }, { liveContext: true, promptTokens: 18_500 }, false), 215_000);
  assert.equal(displayInputTokens(streamingAgent, { liveContext: true, promptTokens: 78_258 }, true), 104);
});

test('Problem 1c: TurnProjector emits compacted context reset frame on compaction/end and store.ts clears/lowers contextUsed + prefill memory', async () => {
  // 1) compaction/summary with usage.outputTokens -> context resets to summary output tokens
  const p1 = new TurnProjector({ window: 131_072 });
  p1.consume({ type: 'assistant-stream', frame: { type: 'chunk', attemptId: 'a1', chunk: { type: 'usage', usage: { inputTokens: 120_000, outputTokens: 5_000 } } } });
  assert.equal(p1.contextTokens, 125_000);
  assert.deepEqual(p1.consume({ type: 'event', event: { type: 'compaction/start', data: { compactionId: 'c1' } } }), []);
  assert.deepEqual(p1.consume({ type: 'event', event: { type: 'compaction/summary', data: { compactionId: 'c1', usage: { inputTokens: 118_000, outputTokens: 2_400 } } } }), []);
  const end1 = p1.consume({ type: 'event', event: { type: 'compaction/end', data: { compactionId: 'c1' } } });
  assert.equal(end1.length, 2);
  assert.equal(end1[0].type, 'delta');
  assert.equal(end1[0].key, FIT_TEXT.summarizedWas);
  assert.deepEqual(end1[0].values, [95]);
  assert.deepEqual(end1[1], { type: 'context', contextTokens: 2_400, contextMax: 131_072, compacted: true });
  assert.equal(p1.contextTokens, 2_400);

  // 2) compaction/summary with summary text only -> approximates from summary length
  const p2 = new TurnProjector({ window: 65_536 });
  p2.consume({ type: 'assistant-stream', frame: { type: 'chunk', attemptId: 'a2', chunk: { type: 'usage', usage: { inputTokens: 58_000, outputTokens: 1_000 } } } });
  p2.consume({ type: 'event', event: { type: 'compaction/start', data: { compactionId: 'c2' } } });
  p2.consume({ type: 'event', event: { type: 'compaction/summary', data: { compactionId: 'c2', summary: 'x'.repeat(4000) } } });
  const end2 = p2.consume({ type: 'event', event: { type: 'compaction/end', data: { compactionId: 'c2' } } });
  assert.equal(end2.length, 2);
  assert.deepEqual(end2[1], { type: 'context', contextTokens: 1_000, contextMax: 65_536, compacted: true });
  assert.equal(p2.contextTokens, 1_000);

  // 3) compaction/end without summary -> resets contextTokens to null
  const p3 = new TurnProjector({ window: 131_072 });
  p3.consume({ type: 'assistant-stream', frame: { type: 'chunk', attemptId: 'a3', chunk: { type: 'usage', usage: { inputTokens: 120_000, outputTokens: 5_000 } } } });
  p3.consume({ type: 'event', event: { type: 'compaction/start', data: { compactionId: 'c3' } } });
  const end3 = p3.consume({ type: 'event', event: { type: 'compaction/end', data: { compactionId: 'c3' } } });
  assert.equal(end3.length, 2);
  assert.deepEqual(end3[1], { type: 'context', contextTokens: null, contextMax: 131_072, compacted: true });
  assert.equal(p3.contextTokens, null);

  // 4) failed compaction/end -> emits nothing and keeps pre-compaction contextTokens
  const p4 = new TurnProjector({ window: 131_072 });
  p4.consume({ type: 'assistant-stream', frame: { type: 'chunk', attemptId: 'a4', chunk: { type: 'usage', usage: { inputTokens: 120_000, outputTokens: 5_000 } } } });
  p4.consume({ type: 'event', event: { type: 'compaction/start', data: { compactionId: 'c4' } } });
  assert.deepEqual(p4.consume({ type: 'event', event: { type: 'compaction/end', data: { compactionId: 'c4', error: 'summary failed' } } }), []);
  assert.equal(p4.contextTokens, 125_000);

  // 5) Real store.ts stream handling of compacted context frames (downward drop + null reset)
  const hostDir = mkdtempSync(join(tmpdir(), 'strata-appreview6-'));
  const chatStore = createChatStore({ dir: hostDir });
  const fakeHost = installFakeHostFetch(chatStore);
  try {
    globalThis.window ??= globalThis;
    globalThis.document ??= { addEventListener() {}, hasFocus: () => true, visibilityState: 'visible', documentElement: { dataset: {}, style: { setProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } } };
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
    globalThis.__streamsA6 = [];
    const mockClient = {
      name: 'mock-client-a6',
      setup(b) {
        b.onResolve({ filter: /\/client$/ }, () => ({ path: 'mock-client-a6', namespace: 'mock' }));
        b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({
          loader: 'js',
          contents: `
            export class ApiError extends Error {}
            const reject = async () => { throw new Error('offline'); };
            export const api = { get: reject, post: async () => ({}), put: reject, patch: reject, del: reject, delete: reject };
            export function onEvent() { return () => {}; }
            export async function streamPost(path, body, onFrame) {
              await new Promise((release) => globalThis.__streamsA6.push({ body, onFrame, release }));
            }`,
        }));
      },
    };
    const store = await loadTs('src/lib/store.ts', [mockClient]);
    await store.loadChatsFromHost();
    const sess = store.newSession();
    const turn = store.sendMessage('Design a voxel lighthouse');
    for (let i = 0; i < 200 && globalThis.__streamsA6.length < 1; i++) await new Promise(r => setTimeout(r, 5));
    const s = globalThis.__streamsA6[0];
    assert.ok(s, 'stream opened');

    const latestReply = () => store.getState().sessions.find(x => x.id === sess.id).messages.at(-1);
    s.onFrame({ type: 'start', model: 'Qwen4-35B', contextMax: 131_072, requestId: 'r1', agent: true });
    s.onFrame({ type: 'context', contextTokens: 125_000, contextMax: 131_072 });
    assert.equal(latestReply().contextUsed, 125_000);

    // Compacted context frame lowers contextUsed immediately!
    s.onFrame({ type: 'context', contextTokens: 2_400, contextMax: 131_072, compacted: true });
    assert.equal(latestReply().contextUsed, 2_400, 'compacted context frame lowers contextUsed');

    // Compacted context frame with null clears stale contextUsed immediately!
    s.onFrame({ type: 'context', contextTokens: 128_000, contextMax: 131_072 });
    assert.equal(latestReply().contextUsed, 128_000);
    s.onFrame({ type: 'context', contextTokens: null, contextMax: 131_072, compacted: true });
    assert.equal(latestReply().contextUsed, undefined, 'compacted null context frame clears stale 100% occupancy');

    // Next step after compaction sets new lower measured occupancy.
    s.onFrame({ type: 'context', contextTokens: 19_200, contextMax: 131_072 });
    assert.equal(latestReply().contextUsed, 19_200);

    s.onFrame({ type: 'done', tokensIn: 18_000, tokensOut: 1_200, durationMs: 5000, contextTokens: 19_200, contextMax: 131_072, usageSource: 'reported', finishReason: 'stop' });
    s.release();
    await turn;
    assert.equal(latestReply().contextUsed, 19_200);
  } finally {
    fakeHost.restore();
    rmSync(hostDir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
  }
});

test('Problem 2: ResultFiles is hidden while streaming, shows "Delivered to" + primary deliverable on completion, and "Saved in" on incomplete runs', async () => {
  const chatSrc = read('src/screens/Chat.tsx');
  const delivSrc = read('src/components/Deliverables.tsx');

  // 1) Chat.tsx gates <ResultFiles> strictly on !m.streaming and passes incomplete={recoverable || !!m.error}.
  assert.match(chatSrc, /\{!m\.streaming && m\.deliverables\?\.length && !m\.timeSkipId \? <ResultFiles files=\{m\.deliverables\} answer=\{m\.content\} sessionId=\{sessionId\} onPreview=\{onPreview\} incomplete=\{recoverable \|\| !!m\.error\}\/> : null\}/);
  assert.doesNotMatch(chatSrc, /!\(m\.streaming && m\.drafts\?\.length\) \? <ResultFiles/);

  // 2) Chat.tsx never duplicates ToolCards across StageChecklist and outer list, keeping failed intermediate tool cards tucked inside StageChecklist while streaming.
  assert.match(chatSrc, /const outsideStageTool = \(t: ToolCall\) => !hasStage \|\| \(!!m\.streaming && \(t\.state === 'denied' \|\| !!t\.background\)\);/);

  // 3) Real Deliverables.tsx rendering via react-dom/server.
  const React = require('react');
  const { renderToStaticMarkup } = require('react-dom/server');
  const built = await build({
    entryPoints: [here('src/components/Deliverables.tsx')],
    bundle: true,
    format: 'cjs',
    platform: 'node',
    write: false,
    jsx: 'automatic',
    external: ['react', 'react-dom', 'react/jsx-runtime'],
    loader: { '.json': 'json', '.css': 'empty' },
    logLevel: 'silent',
  });
  function draw(name, props) {
    const react = { ...React, useSyncExternalStore: (_, get) => get() };
    const mod = { exports: {} };
    new Function('module', 'exports', 'require', built.outputFiles[0].text)(mod, mod.exports, id => (id === 'react' ? react : require(id)));
    return renderToStaticMarkup(React.createElement(mod.exports[name], props));
  }

  const makeFile = (path, kind, order) => ({
    path,
    abs: `/workspace/${path}`,
    name: path.split('/').at(-1),
    kind,
    status: 'created',
    size: 4096,
    lines: 120,
    added: 120,
    removed: 0,
    order,
  });
  const sixFiles = [
    makeFile('_build/scene.js', 'code', 1),
    makeFile('_build/gen.js', 'code', 2),
    makeFile('_build/check.js', 'code', 3),
    makeFile('_build/palette.js', 'code', 4),
    makeFile('_build/helpers.js', 'code', 5),
    makeFile('index.html', 'html', 6),
  ];

  // Completed run (>= 6 files with clear final index.html): surfaces primary index.html card AND "Delivered to workspace" summary.
  const finishedHtml = draw('ResultFiles', {
    files: sixFiles,
    answer: 'Built the voxel lighthouse scene in index.html.',
    sessionId: 's1',
    onPreview() {},
    incomplete: false,
  });
  assert.match(finishedHtml, /Delivered to/, 'completed run uses "Delivered to"');
  assert.doesNotMatch(finishedHtml, /Saved in/);
  assert.match(finishedHtml, /index\.html/, 'primary deliverable surfaced cleanly');
  assert.match(finishedHtml, /class="fcard"/, 'primary deliverable has a direct FileCard with Preview/Open');
  assert.match(finishedHtml, /6 files/, 'compact summary still lists all 6 files');

  // Stopped / interrupted / errored run: says "Saved in" instead of "Delivered to" and never claims final delivery!
  const stoppedHtml = draw('ResultFiles', {
    files: sixFiles,
    answer: 'Stopped mid-way.',
    sessionId: 's1',
    onPreview() {},
    incomplete: true,
  });
  assert.match(stoppedHtml, /Saved in/, 'incomplete run uses "Saved in"');
  assert.doesNotMatch(stoppedHtml, /Delivered to/, 'incomplete run must NOT say "Delivered to"');
  assert.doesNotMatch(stoppedHtml, /class="fcard"/, 'incomplete run does not promote a final primary deliverable card');
  assert.match(stoppedHtml, /6 files/);

  // Deliverables source keeps exact ResultFiles -> FilesSummary contract for gui-fb2.test.mjs.
  assert.match(delivSrc, /const placeLabel = incomplete \? 'Saved in' : 'Delivered to';/);
});

test('All 10 locale files contain synchronized apprev601 ("Saved in") translations', () => {
  const en = JSON.parse(read('src/locales/live-en.json'));
  assert.equal(en.apprev601, 'Saved in');
  for (const lang of LANGS) {
    const data = JSON.parse(read(`src/locales/live-${lang}.json`));
    assert.ok(typeof data.apprev601 === 'string' && data.apprev601.trim().length > 0, `${lang} missing apprev601`);
    if (lang !== 'en') assert.notEqual(data.apprev601, en.apprev601, `${lang} apprev601 must be translated`);
    assert.deepEqual(Object.keys(data), Object.keys(en), `${lang} keys match en`);
  }
});
