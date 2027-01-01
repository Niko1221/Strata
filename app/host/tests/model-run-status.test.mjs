import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { build } from 'esbuild';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

// Render the two actual Models branches with snapshots in place of polling a live engine.
const require = createRequire(import.meta.url);
const snapshots = {
  native: 'module.exports = { useNative: () => globalThis.fixture.native, installedListPending: () => false, nativeSettled: () => true, isTp2Active: i => !!i && (i.tpDegree === 2 || Number(i.metrics?.engine?.tp) >= 2 || i.metrics?.engine?.tp_active === true || i.metrics?.engine?.tp2 === true) };',
  store: 'module.exports = { useStore: fn => fn(globalThis.fixture.store), useLifecycle: () => ({ allowed: true }) };',
};
const bundle = await build({
  entryPoints: [resolve(import.meta.dirname, '../src/screens/ModelRun.tsx')],
  bundle: true, write: false, platform: 'node', format: 'cjs', jsx: 'automatic', logLevel: 'silent',
  loader: { '.css': 'empty' }, external: ['react', 'react-dom', 'react/jsx-runtime'],
  plugins: [{ name: 'engine-snapshot', setup(b) {
    b.onResolve({ filter: /\/(native|store)$/ }, ({ path }) => ({ path: path.split('/').at(-1), namespace: 'stub' }));
    b.onLoad({ filter: /.*/, namespace: 'stub' }, ({ path }) => ({ contents: snapshots[path] }));
  } }],
});
const mod = { exports: {} };
new Function('module', 'exports', 'require', bundle.outputFiles[0].text)(mod, mod.exports, id =>
  id === 'react' ? { ...React, useSyncExternalStore: (_, snapshot) => snapshot() } : require(id));

const ready = (patch = {}) => ({
  id: 'one', model: 'q2_0', label: 'Model One', gpus: [0], status: 'ready', phase: 'idle',
  context: 65536, metrics: { engine: { max_context: 32768 } }, ...patch,
});
function render(instances, route = 'models', store = {}) {
  const size = { id: 'q2_0', model: 'Q2_0', fit_gb: 35, download_gb: 32, experts_gb: 34, ram_needed_gb: 35 };
  globalThis.window = { location: { hash: '#/' + route } };
  globalThis.fixture = {
    store: { busy: {}, connection: 'live', ...store },
    native: instances && {
      catalog: { families: [{ family: 'qwen', title: 'Qwen', sizes: [size] }], contexts: [32768, 65536, 131072] },
      installed: { models: [{ model: size.id, ready: true, context: 32768 }] },
      instances, jobs: [], fields: [], available: true, defaultId: instances[0]?.id,
    },
  };
  return renderToStaticMarkup(React.createElement(mod.exports.ModelRunScreen));
}

test('Models starts on prepared versions with the saved context and a direct Load action', () => {
  const html = render([]);
  assert.match(html, /aria-current="page"[^>]*>[^]*?My models/);
  assert.match(html, /32K context/);
  assert.match(html, /aria-label="Load Qwen3.8 Flash Next · GSQ-RCO · Q2_0"/);
  assert.doesNotMatch(html, /selected for the next load|Download &amp; load|128K context/);
});

test('the effective window takes precedence over prepared settings and an unknown context stays unknown', () => {
  const html = render([ready()]);
  assert.match(html, /Running<\/h2>/);
  assert.match(html, /32K context/);
  assert.match(html, /Estimated memory 35 GB/);
  assert.doesNotMatch(html, /selected for the next load|aria-label="Load /);
  assert.match(render([ready({ context: 131072, metrics: null })]), /128K context/);
  assert.match(render([ready({ context: 0, metrics: null })]), /Current context unknown/);
});

test('Tuning opens Expert with per-instance activity and blocks unloading only the busy instance', () => {
  const html = render([ready({ metrics: { live: { running: 2, queued: 1 } } }), ready({ id: 'two', model: 'other', label: 'Other' })], 'tuning');
  assert.match(html, /id="native-expert-settings"/);
  assert.match(html, /2 active · 1 queued/);
  const unload = [...html.matchAll(/<button([^>]*)>Unload<\/button>/g)];
  assert.equal(unload.length, 2);
  assert.match(unload[0][1], /disabled/);
  assert.doesNotMatch(unload[1][1], /disabled/);
});

test('a different selection names the models it would replace and blocks switching during requests', () => {
  const html = render([ready({ model: 'other', metrics: { live: { running: 1 } } }), ready({ model: 'other2', id: 'two', label: 'Model Two' })]);
  assert.match(html, /Loading will replace Model One, Model Two/);
  assert.match(html, /Finish or cancel native requests before switching models/);
  assert.match(html, /<button[^>]+aria-label="Load [^"]+"[^>]*disabled/);
});

test('legacy Models and Tuning share the running context and keep a busy restart disabled', () => {
  const variant = { id: 'm', name: 'Model One', family: 'Model', quant: 'Q2', state: 'loaded', diskGb: 35, contextMax: 131072 };
  const store = {
    library: { disk: { modelsDir: '' }, loaded: 'm', mode: 'real', variants: [variant] },
    engine: { beginner: { contextLength: '128k' }, expert: [], engine: { version: 'test' } },
    runtime: {
      mode: 'real', defaultId: 'one', capabilities: {}, memory: { devices: [], budgetGb: 0, ramGb: 0, reserveGb: 0 },
      instances: [{ ...ready(), quant: 'Q2', family: 'Model', name: variant.name, variantId: 'm', active: 1, queued: 0, context: { maxTokens: 32768 }, gpuIds: [], memory: { devices: [] } }],
    },
  };
  const html = render(null, 'models', store);
  assert.match(html, /Running · Q2 · 32K context/);
  assert.doesNotMatch(html, /selected for the next load/, 'an unvalidated draft is not presented as ready');
  assert.match(html, /Finish or cancel this model’s requests first/);
  assert.match(html, /<button[^>]*disabled[^>]*>[^<]*<svg[^]*?Restart engine/);
  assert.match(render(null, 'tuning', store), /Expert settings/);
});

test('legacy library lists every installed version and only offers new loads on the simulated host', () => {
  const variant = { id: 'm', name: 'Balanced', family: 'Qwen3.8', quant: 'Q4', state: 'installed', diskGb: 12, contextMax: 131072 };
  const store = {
    library: { disk: { modelsDir: '', freeGb: 20 }, loaded: null, mode: 'simulated', variants: [
      variant, { ...variant, id: 'b', family: 'Qwen3.6', quant: 'Q6' },
      { ...variant, id: 'missing', state: 'error', local: {}, name: 'Disconnected local file' },
      { ...variant, id: 'available', state: 'available', family: 'Only in Discover' },
    ] },
    engine: { beginner: { contextLength: '32k' }, expert: [], engine: { version: 'test' } },
  };
  const html = render(null, 'models', store);
  assert.match(html, /My models/);
  assert.match(html, /Discover/);
  assert.match(html, /API connections/);
  assert.match(html, /Import model/);
  assert.match(html, /Example model · sample answers/);
  assert.match(html, /qwen-color\.svg/);
  assert.match(html, /aria-label="Load Qwen3.8 · Balanced · Q4"/);
  assert.match(html, /aria-label="Load Qwen3.6 · Balanced · Q6"/);
  assert.match(html, /<button[^>]*st-btn--icon[^>]*aria-label="Configure Qwen3.6 · Balanced · Q6"/);
  assert.doesNotMatch(html, />Model settings<|>Load model</);
  assert.match(html, /Reconnect file/);
  assert.doesNotMatch(html, /Only in Discover|Load Disconnected local file/);
  assert.match(render(null, 'models?variant=b', store), /Conversation context/);
  store.library.mode = 'real';
  const fallback = render(null, 'models', store);
  assert.match(fallback, /Connect your local installation/);
  assert.doesNotMatch(fallback, /aria-label="Load Qwen|Example model/);
});

test('legacy downloads have a separate settings icon, progress and cancellation until ready to load', () => {
  const variant = { id: 'm', name: 'Balanced', family: 'Qwen3.8', quant: 'Q4', state: 'downloading', progress: { pct: 42 }, diskGb: 12, contextMax: 131072 };
  const store = {
    library: { disk: { modelsDir: '', freeGb: 20 }, loaded: null, mode: 'simulated', variants: [variant] },
    engine: { beginner: { contextLength: '32k' }, expert: [], engine: { version: 'test' } },
  };
  const downloading = render(null, 'models', store);
  assert.match(downloading, /Downloading 42%/);
  assert.match(downloading, /Cancel download/);
  assert.match(downloading, /aria-label="Configure Qwen3.8 · Balanced · Q4"/);
  assert.doesNotMatch(downloading, /aria-label="Load Qwen/);
  variant.state = 'installed';
  const ready = render(null, 'models', store);
  assert.match(ready, /aria-label="Load Qwen3.8 · Balanced · Q4"/);
  assert.doesNotMatch(ready, /Cancel download|Downloading 42%/);
});

test('legacy library preserves a busy model when another version is installed', () => {
  const variant = { id: 'm', name: 'Balanced', family: 'Qwen', quant: 'Q4', state: 'installed', diskGb: 12, contextMax: 131072 };
  const html = render(null, 'models', {
    library: { disk: { modelsDir: '' }, loaded: 'a', mode: 'simulated', variants: [
      variant, { ...variant, id: 'a', name: 'Compact', quant: 'Q2', state: 'loaded' },
    ] },
    engine: { beginner: { contextLength: '32k' }, expert: [], engine: { version: 'test' } },
    runtime: { mode: 'simulated', instances: [{ id: 'active', variantId: 'a', name: 'Compact', active: 0, queued: 1 }] },
  });
  assert.match(html, /Finish or cancel this model’s requests first/);
  assert.match(html, /<button[^>]*aria-label="Load Qwen · Balanced · Q4"[^>]*disabled/);
});
