import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { build } from 'esbuild';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

// Exercise the real surfaces and picker with a read-only host and no browser or model files.
const src = resolve(import.meta.dirname, '../src');
const fixture = { native: null, route: 'models', kept: {}, store: {} };
const overrides = {
  native: 'export const useNative = () => fixture.native;',
  store: 'module.exports = {useStore: f => f(fixture.store)};',
  router: 'module.exports = {useLocation: () => ({route: fixture.route, param:null, query:new URLSearchParams()})};',
  'kept-state': 'module.exports = {useKept: (k, fallback) => [fixture.kept[k] ?? fallback, () => {}]};',
};
const bundle = await build({
  stdin: { resolveDir: src, contents: `
    export { ModelDiscover } from './components/ModelDiscover';
    export { firstChatModels } from './lib/first-chat-model';
    export { NativeModels } from './components/NativeModels';
    export { nativeCatalogModels } from './lib/native-catalog';` },
  bundle: true, write: false, platform: 'node', format: 'cjs', jsx: 'automatic',
  loader: { '.css': 'empty', '.svg':'dataurl', '.png':'dataurl' },
  external: ['react', 'react-dom', 'react/jsx-runtime'],
  plugins: [{ name: 'quant-fixture', setup(b) {
    b.onResolve({ filter: /\/lib\/(native|store|router|kept-state)$/ }, ({path}) =>
      ({ path: path.split('/').pop(), namespace: 'stub' }));
    b.onLoad({filter: /.*/, namespace:'stub'}, ({path}) => ({
      resolveDir: src,
      contents: path === 'native' ? `export * from './lib/native.ts'; ${overrides.native}` : overrides[path],
    }));
  }}],
});
const mod = {exports:{}};
new Function('module', 'exports', 'require', 'fixture', 'window', bundle.outputFiles[0].text)(
  mod, mod.exports, createRequire(import.meta.url), fixture, {matchMedia: () => ({matches:false})});
const {ModelDiscover, firstChatModels, NativeModels, nativeCatalogModels} = mod.exports;

const buildRow = (id, model, download_gb, fit_gb) => ({id, model, download_gb, fit_gb, experts_gb:fit_gb-1});
const setup = (size, step) => ({complete:false, choices:{onboarding:{step, family:'qwen3.8', size}}, app:{modelsDir:''}});
function render(component, {query='', selected='q2_0', missing=false, override={}, step=2}={}) {
  const native = fixture.native = {
    available:true, engine:{usable:true}, capabilities:{}, instances:[], jobs:[], fields:[],
    hardware:{ram_gb:128,engine_vendor:'nvidia',gpus:[{name:'RTX',vendor:'nvidia',index:0,usable:true,vram_gb:24}]},
    installed:{models:[{model:'q2_0',ready:true,context:32768,missing_files:missing ? ['a'] : []}]},
    catalog:{contexts:[32768], recommendation:{family:'qwen', model:'IQ3_S'}, families:[
      {family:'qwen',title:'Qwen3.8-Flash-Next',sizes:[buildRow('q2_0','Q2_0',66.4,35),buildRow('iq3_s','IQ3_S',83.6,52)]},
      {family:'unsloth',title:'Unsloth',sizes:[
        buildRow('unsloth-ud-q4_k_xl','UD-Q4_K_XL',111.3,78),
        buildRow('unsloth-ud-q6_k_xl','UD-Q6_K_XL',145.5,111),
        buildRow('unsloth-ud-iq4_xs','UD-IQ4_XS',93.7,62),
        buildRow('unsloth-ud-iq4_xs-v31','UD-IQ4_XS-v31',93.7,62)
      ]},
    ]},
    ...override,
  };
  fixture.kept = {'models.discover.query':query, 'models.family':'qwen3.8','models.size':selected};
  fixture.route = component === NativeModels ? 'tuning' : 'models';
  fixture.store = {setup:setup(selected, step)};
  if (component === firstChatModels) return firstChatModels(native, selected);
  return renderToStaticMarkup(React.createElement(component, {
    native, families:nativeCatalogModels(native.catalog.families), pending:'',
  })).replaceAll('\u00a0', ' ');
}

test('Discover searches the complete goal set and keeps a ready version directly loadable', () => {
  for (const query of ['', 'downloaded', 'speed']) {
    const html = render(ModelDiscover, {query});
    assert.match(html,/aria-label="Load · Qwen3.8 Flash Next · GSQ-RCO · Q2_0"/);
    assert.doesNotMatch(html,/Recommended for this computer/);
  }
  assert.match(render(ModelDiscover, {query:'quality'}),/Download · 145.5 GB · Qwen3.8 Flash Next · Unsloth · UD-Q6_K_XL/);
  assert.match(render(ModelDiscover, {query:'recommended'}),/Download · 83.6 GB · Qwen3.8 Flash Next · GSQ-RCO · IQ3_S/);
  assert.doesNotMatch(render(ModelDiscover, {query:'quality q4kxl'}),/UD-Q4_K_XL/);
  assert.doesNotMatch(render(ModelDiscover, {query:'downloaded', missing:true}),/aria-label="Load ·/);
});

test('Chat places verified local builds ahead of a different recommended download', () => {
  const local = render(firstChatModels);
  assert.equal(local.local[0].id,'q2_0');
  assert.equal(local.offer,null);
  const remote = render(firstChatModels, {override:{installed:{models:[]}}});
  assert.equal(remote.offer?.id,'iq3_s');
  assert.equal(remote.action,'download');
});

test('Run settings preserve an exact revision through the closed picker', () => {
  const html = render(NativeModels,{selected:'unsloth-ud-iq4_xs-v31'});
  assert.match(html,/aria-label="Model version · Qwen3.8-Flash-Next · Unsloth · UD-IQ4_XS-v31"/);
  assert.match(html,/93.7 GB download/);
});

test('Chat waits for inventory, and distinguishes missing hardware from an empty list', () => {
  const waiting = render(firstChatModels, {override:{installed:null}});
  assert.equal(waiting.offer,null);
  assert.equal(waiting.reason,null);
  const noGPU = render(firstChatModels, {override:{hardware:{ram_gb:64,gpus:[]}}});
  assert.match(noGPU.reason,/GPU/);
  assert.equal(noGPU.offer,null);
  assert.deepEqual(noGPU.local,[]);
});

test('a removed selection never starts a replacement install from stale wizard choices', () => {
  const pick = render(firstChatModels, {selected:'removed-build'});
  assert.equal(pick.local[0].id,'q2_0');
  assert.equal(pick.action,null);
});

test('a withdrawn build is reusable from disk but never becomes a new transfer', () => {
  const local = {...buildRow('q2_0','Q2_0',66.4,35), offered:false, installed:true};
  const override = {catalog:{contexts:[32768], families:[{family:'qwen',title:'Qwen3.8-Flash-Next',sizes:[local]}]}};
  const opened = render(firstChatModels,{override});
  assert.equal(opened.local[0]?.id,'q2_0');
  const absent = render(firstChatModels,{override:{...override,installed:{models:[]}}});
  assert.equal(absent.offer,null);
  assert.equal(absent.action,null);
});

test('Discover shows single-line total memory estimate excluding PLE and computes accurate fit status', () => {
  function memory(unified, backend) {
    const family = 'qwen4-35b-a3b', model = 'Compact';
    const version = { id:family+'-compact', model, download_gb:38.3, fit_gb:18, qwen4:{
      build:model, backend, engine_exists:true, mode:unified?'unified':'resident', unified,
      ram_need_gib:unified?37:13, vram_need_gib:18, context:131072,kv:'int8',
    }};
    const hardware = unified ? {ram_gb:64,gpus:[{name:'Radeon 890M',index:0,vendor:'amd',usable:true,vram_gb:20}]} : null;
    const html = render(ModelDiscover, {override:{
      catalog:{contexts:[131072],families:[{family,title:'Qwen4-35B-A3B',sizes:[version]}]},
      ...(hardware && {hardware}),
    }});
    return html.match(/class="model-discover__memory">(.*?)<\/div>/)?.[1];
  }
  const discrete = memory(false,'cuda');
  assert.match(discrete, /18 GB/);
  assert.doesNotMatch(discrete, /VRAM.*RAM/);
  const shared = memory(true,'hip');
  assert.match(shared,/18 GB/);
  assert.doesNotMatch(shared,/VRAM/);
  assert.equal(memory(true,'cuda'),undefined,'a backend mismatch must not claim memory estimates');
});
