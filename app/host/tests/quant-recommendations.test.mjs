import test from 'node:test';
import assert from 'node:assert/strict';
import { loadGpuLib } from './helpers/load-gpu-lib.mjs';

const { nativeCatalogModels } = await loadGpuLib('native-catalog');
const { quantRecommendations, quantFit, quantUnavailable, quantReadyIds, quantEligibility, starterSelection } = await loadGpuLib('quant-recommendations');

const q = (model, memory = 16, extra = {}) => ({ id: model.toLowerCase(), sourceFamily: 'qwen', model,
  download_gb: memory + 12, experts_gb: memory - 1, fit_gb: memory, ...extra });
const u = (model, memory) => q(model, memory, { sourceFamily: 'unsloth', id: 'unsloth-' + model.toLowerCase() });
const placement = (build, extra = {}) => ({ build, backend:'cuda', engine_exists:true,
  mode:'resident', ram_need_gib:13, vram_need_gib:18.32, context:131072, kv:'int8', ...extra });
const q4 = (model = 'Compact', extra = {}) => q(model, 16, {
  id:'qwen4-35b-a3b-' + model.toLowerCase(), sourceFamily:'qwen4-35b-a3b', qwen4:placement(model, extra),
});
const a = q('Q2_0', 35), b = q('IQ3_S', 52);
const models = [a, b, q('Gyro-S', 27.6, { sourceFamily: 'gyro' }),
  u('UD-Q4_K_XL', 78), u('UD-Q6_K_XL', 111), u('Q8_0', 163)];
function fixture(versions = models, chosen = b) {
  const sources = [...new Set(versions.map(v => v.sourceFamily))];
  return { available: true, engine: { usable: true },
    catalog: { families: sources.map(family => ({ family, title: family, sizes: versions.filter(v => v.sourceFamily === family) })),
      contexts: [32768, 131072, 524288], recommendation: { family: chosen.sourceFamily, model: chosen.model } },
    hardware: { ram_gb: 128, engine_vendor: 'nvidia', gpus: [{ name: 'RTX 4090', index: 0, vendor: 'nvidia', usable: true, vram_gb: 24 }] },
    installed: { models: [] },
  };
}

test('device, speed and quality choices have distinct IDs and do not depend on order or minimum download size', () => {
  const n = fixture(), before = structuredClone(n);
  const expected = [[b.id, 'system'], [a.id, 'speed'], ['unsloth-ud-q6_k_xl', 'quality']];
  assert.deepEqual([...quantRecommendations(models, n)], expected);
  assert.deepEqual([...quantRecommendations([...models].reverse(), n)], expected);
  assert.deepEqual(n, before);
  n.hardware.ram_gb = 256;
  assert.equal(quantRecommendations(models, n).get('unsloth-q8_0'), 'quality');
  n.catalog.recommendation = { family: 'qwen', model: 'Q2_0' };
  assert.deepEqual([...quantRecommendations(models, n)], [[a.id, 'system'], ['unsloth-q8_0', 'quality']]);
});

test('missing, unsupported, CPU-only, failed and still-checking devices cannot recommend a build', () => {
  const n = fixture();
  for (const patch of [
    { hardware: null }, { hardware: { ram_gb: 128, gpus: [] } }, { hardware: { ...n.hardware, engine_vendor: 'cpu' } },
    { hardware: { ...n.hardware, gpus: [{ ...n.hardware.gpus[0], usable: false }] } },
    { engine: { usable: false } }, { checking: true }, { available: false }, { error: 'Offline' },
    { installed: null }, { catalog: null }, { catalog: { ...n.catalog, error: 'Offline' } },
  ]) assert.equal(quantRecommendations(models, { ...n, ...patch }).size, 0);
  assert.equal(quantRecommendations(models, n, undefined, null).size, 0);
  assert.ok(quantUnavailable(a, { ...n, checking: true }));
  assert.ok(quantUnavailable(a, { ...n, installed: null }));
  assert.ok(quantUnavailable(a, { ...n, hardware: { gpus: [] } }));
});

test('searching cannot turn Swift, Coder, a single candidate or an identical custom code into a goal', () => {
  const variants = [a, { ...b, sourceFamily: 'swift', id: 'swift-iq3_s' },
    { ...b, sourceFamily: 'coder', id: 'coder-iq3_s' }, { ...b, id: 'custom-b', custom: true }, models[3]];
  assert.equal(quantRecommendations(variants, fixture(variants)).size, 0);
  const v = variants[3], n = fixture();
  assert.ok(quantUnavailable(v, n));
  n.installed.models = [{ model: v.id, custom: true, ready: true }];
  assert.equal(quantUnavailable(v, n), null);
  assert.equal(quantRecommendations([v], n).size, 0);
});

test('check ID, source, code and newly reported engine restrictions again at selection time', () => {
  const n = fixture();
  for (const patch of [{ id: 'missing' }, { model: 'IQ3_XXS' }, { sourceFamily: 'swift' }]) {
    const stale = { ...b, ...patch };
    assert.ok(quantUnavailable(stale, n));
    assert.equal(quantRecommendations([stale], n).size, 0);
  }
  n.catalog.families[0].sizes = [a, { ...b, needsNewerEngine: true }];
  assert.equal(quantUnavailable(b, n), 'Needs an engine update');
  assert.equal(quantRecommendations([a, b], n).size, 0);
  const arc = q('GSQ-RCO-Q2_K_XL', 14, { sourceFamily: 'qwen4-35b-a3b' });
  assert.equal(quantUnavailable(arc, fixture([arc])), 'This version requires Intel Arc.');
  const intel = fixture([arc]);
  intel.hardware.engine_vendor = intel.hardware.gpus[0].vendor = 'intel';
  assert.equal(quantUnavailable(arc, intel), null);
});

test('NVFP4 always joins Qwen3.8 under its own source and requires NVIDIA hardware', () => {
  const v = q('NVFP4', 42, { sourceFamily: 'nvfp4' });
  const n = fixture([v], v);
  n.catalog.families[0].title = 'NVIDIA checkpoint';
  const [family] = nativeCatalogModels(n.catalog.families);
  assert.equal(family.family, 'qwen3.8');
  assert.equal(family.sizes[0].sourceFamily, 'nvfp4');
  assert.equal(quantUnavailable(v, n), null);
  n.hardware.engine_vendor = n.hardware.gpus[0].vendor = 'amd';
  assert.equal(quantUnavailable(v, n), 'Requires an NVIDIA GPU.');
  assert.equal(quantRecommendations([v], n).size, 0);
});

test('partial, unavailable or retired versions do not earn advice, and ready legacy builds remain usable', () => {
  for (const patch of [{ files_on_disk: true }, { files_on_disk: true, remaining_download_gb: 2 },
    { installed: true }, { download_gb: NaN }, { offered: false }, { engine_has_program: false }]) {
    const v = { ...b, ...patch };
    assert.equal(quantRecommendations([v], fixture([v])).size, 0);
  }
  const n = fixture(), old = { ...b, offered: false };
  for (const patch of [{ ready: false }, { missing_files: ['shard'] }, { retired: { refusal: 'Retired' } }]) {
    n.installed.models = [{ model: b.id, ready: true, ...patch }];
    assert.equal(quantRecommendations([b], n).size, 0);
    assert.ok(quantUnavailable(old, n));
  }
  n.installed.models = [{ model: b.id, ready: true }];
  assert.equal(quantUnavailable(old, n), null);
  assert.equal(quantRecommendations([old], n).size, 0);
  n.downloadFreeBytes = 0;
  assert.deepEqual([...quantRecommendations(models, n)], [[b.id, 'system']]);
  assert.equal(quantUnavailable(a, n), null);
});

test('cache, drafting, available GPU allocation and SSD placement can withdraw a recommendation without blocking a choice', () => {
  const v = q('IQ3_S', 27), n = fixture([v], v);
  const hw = { ram_gb: 32, vram_gb: 10 };
  const small = { context: 32768, kv: 'int8', drafter: 'off' };
  assert.equal(quantFit(v, n, small, hw), 'fits');
  assert.equal(quantRecommendations([v], n, small, hw).get(v.id), 'system');
  for (const change of [{ drafter: 'mtp' }, { context: 524288 }, { context: 131072, kv: 'fp16' }]) {
    const cache = { ...small, ...change };
    assert.notEqual(quantFit(v, n, cache, hw), 'fits');
    assert.equal(quantRecommendations([v], n, cache, hw).size, 0);
  }
  assert.equal(quantUnavailable(v, n), null);
  const own = { ...v, context_fit: { fixed_gb: 8, bytes_per_token: 47104 } };
  assert.equal(quantFit(own, n, { context: 131072 }, hw), 'unknown');
  assert.equal(quantFit(own, n, { context: 8192 }, hw), 'fits');
});

test('Radeon 880M and 890M can run with zero dedicated VRAM, never counting shared memory twice', () => {
  for (const name of ['Radeon 880M', 'Radeon 890M']) {
    const n = fixture();
    n.hardware = { ram_gb: 64, engine_vendor: 'amd', gpus: [{ index: 0, name, vendor: 'amd', vram_gb: 32, usable: true }] };
    assert.equal(quantFit(a, n), 'fits');
    assert.equal(quantFit(models[3], n), 'ssd');
    assert.equal(quantUnavailable(a, n), null);
    assert.equal(quantRecommendations(models, n).has(models[3].id), false);
  }
});

test('native shape tiers stay within their pack, respect placement and suppress repeated goals', () => {
  for (const [sourceFamily, hi, lo, key] of [
    ['hy4-flash', 'SQ-128', 'SQ-64', 'hy4'], ['inkling-2-mini', 'SQ-20', 'SQ-15', 'inkling'],
    ['nemochonk', 'Ultra', 'Compact', 'nemochonk'], ['qwen4-35b-a3b', 'Ultra', 'Compact', 'qwen4'],
    ['qwen36', 'Q8_0', 'UD-Q4_K_XL', 'context_fit'],
  ]) {
    const one = q(hi, 24, { sourceFamily }), two = q(lo, 13, { sourceFamily });
    if (key === 'qwen4') {
      one.qwen4 = placement(hi, { mode:'hybrid', ram_need_gib:23.71, vram_need_gib:32.21 });
      two.qwen4 = placement(lo);
    }
    const versions = [two, one], n = fixture(versions, two);
    assert.deepEqual([...quantRecommendations(versions, n)], [[two.id, 'system'], [one.id, 'quality']]);
    // On Qwen4 the comfortable starter takes precedence over an oversized global hint.
    assert.deepEqual([...quantRecommendations(versions, fixture(versions, one))],
      key === 'qwen4' ? [[two.id, 'system'], [one.id, 'quality']] : [[one.id, 'system']]);
    one[key] = key === 'qwen4' ? { mode: 'drive' } : key === 'context_fit' ? { fixed_gb: 32, bytes_per_token: 47104 }
      : { mode: 'near_resident_ssd', placement: { ssd_gb: 1 } };
    assert.deepEqual([...quantRecommendations(versions, n)], [[two.id, 'system']]);
  }
});

test('a saved config awaiting conversion, refresh or a new GPU choice still opens for manual review', () => {
  const n = fixture();
  for (const patch of [{ move: { ok: true } }, { settings_epoch: { refresh: true } },
    { gpuNone: true }, { gpu: [2] }, { gpu: 0, gpuCards: { 0: 'Old GPU' } }]) {
    n.installed.models = [{ model: b.id, ready: true, ...patch }];
    assert.deepEqual([...quantReadyIds(n)], []);
    assert.equal(quantRecommendations([b], n).size, 0);
    assert.equal(quantUnavailable(b, n), null);
  }
  // The host can still load on the original engine when the migration is unavailable.
  n.installed.models = [{ model: b.id, ready: true, gpu: 0, move: { ok: false } }];
  assert.deepEqual([...quantReadyIds(n)], [b.id]);
  assert.deepEqual([...quantReadyIds(null)], []);
});

test('same-code sibling builds never share readiness, selection permission or hardware advice', () => {
  const swift = { ...b, sourceFamily: 'swift', id: 'swift-iq3_s' };
  const n = fixture([b, swift], swift);
  n.installed.models = [{ model: b.id, ready: true }];
  assert.deepEqual([...quantReadyIds(n)], [b.id]);
  assert.ok(quantUnavailable({ ...b, sourceFamily: swift.sourceFamily }, n));
  assert.deepEqual([...quantRecommendations([b, swift], n)], [[swift.id, 'system']]);
  const duplicate = { ...b, id: 'other-iq3_s' };
  assert.equal(quantRecommendations([b, duplicate], fixture([b, duplicate])).size, 0);
  n.installed.models = [{ model: swift.id, ready: true, custom: true, base_model: b.model, base_family: 'qwen' }];
  assert.ok(quantUnavailable({ ...swift, custom: true }, n));
  assert.ok(quantUnavailable(swift, n));
});

test('a newly unlisted quant can use its verified files without inheriting advice or triggering reinstallation', () => {
  const n = fixture([b]);
  n.installed.models = [{ model: b.id, ready: true }];
  assert.equal(quantRecommendations([b], n).get(b.id), 'system');
  n.catalog.families[0].sizes = [{ ...b, offered: false }];
  assert.equal(quantRecommendations([b], n).size, 0);
  assert.equal(quantUnavailable(b, n), null);
  n.installed.models[0].settings_epoch = { refresh: true };
  assert.equal(quantUnavailable(b, n), 'No longer offered');
  n.installed.models = [];
  assert.equal(quantUnavailable(b, n), 'No longer offered');
});

test('changing a Qwen4 context or cache beyond the verified fit withholds advice without blocking manual setup', () => {
  const v = q4('Compact', { contexts: [131072, 524288], kv_choices: ['int8', 'fp16'] });
  const n = fixture([v], v);
  assert.equal(quantRecommendations([v], n).get(v.id), 'system');
  assert.equal(quantRecommendations([v], n, { context: 524288 }).size, 0);
  assert.equal(quantRecommendations([v], n, { context: 131072, kv: 'fp16' }).size, 0);
  assert.equal(quantUnavailable(v, n), null);
});

test('a Qwen4 recommendation requires a current placement, matching build, engine and GPU', () => {
  const v = q4(), n = fixture([v], v);
  assert.equal(quantEligibility(v, n), 'eligible');
  for (const patch of [
    { mode: 'unexpected' }, { mode:'unified' }, { mode:'drive' }, { unified:true }, { feasible:false },
    { build:'Balanced' }, { backend:'hip' }, { backend:undefined }, { engine_exists:false }, { engine_exists:undefined },
    { ram_need_gib:0 }, { vram_need_gib:NaN }, { vram_need_gib:25 }, { ram_need_gib:150 },
    { vram_need_gib:Infinity }, { ram_need_gib:undefined }, { placement:{vram_gb:12,ram_gb:13} },
    { context:32768 }, { kv:'other' }, { kv_choices:['fp16'] }, { contexts:[] },
  ]) {
    const changed = q4('Compact', patch);
    n.catalog.families[0].sizes = [changed];
    assert.equal(quantEligibility(v, n), null, JSON.stringify(patch));
    assert.equal(quantRecommendations([v], n).size, 0, JSON.stringify(patch));
  }
  n.catalog.families[0].sizes = [{ ...v, qwen4:undefined }];
  assert.equal(quantEligibility(v,n),null,'a menu cannot lend its old fit fields to an incomplete refresh');
  n.catalog.families[0].sizes = [v,v];
  assert.equal(quantEligibility(v,n),null,'an ambiguous ID cannot receive advice');
});

test('valid hybrid placement counts the spill once, saved GPU and context changes withhold stale advice', () => {
  const v = q4('Balanced',{mode:'hybrid',ram_need_gib:18.77,vram_need_gib:27.27});
  const n = fixture([v],v);
  n.hardware.ram_gb = 24;
  assert.equal(quantFit(v,n),'fits');
  assert.equal(quantFit(v,n,null,{ram_gb:24,vram_gb:8}),'unknown','a stale spill estimate cannot certify this smaller card');
  assert.equal(quantFit(v,n,null,{ram_gb:24,vram_gb:16}),'ssd');
  assert.equal(quantFit({...v,qwen4:{...v.qwen4,vram_need_gib:95}},n),'unknown');
  n.hardware.gpus.push({...n.hardware.gpus[0],index:1,vram_gb:8});
  n.installed.models = [{model:v.id,ready:true,gpu:1}];
  assert.equal(quantEligibility(v,n),null);
  n.installed.models[0].gpu = 0;
  assert.equal(quantEligibility(v,n),'eligible');
  n.installed.models[0].context = 524288;
  assert.equal(quantEligibility(v,n),null);
  assert.equal(quantUnavailable(v,n),null);
});

test('Qwen4 unified placement respects the addressable GPU cap and counts a BIOS carve-out once', () => {
  const v = q4('Compact',{backend:'hip',mode:'unified',unified:true,ram_need_gib:37.05,vram_need_gib:18.32});
  const n = fixture([v],v);
  n.hardware = {ram_gb:32,gpus:[{name:'Radeon 890M',index:0,vendor:'amd',usable:true,vram_gb:20}]};
  assert.equal(quantEligibility(v,n),null);
  n.hardware.gpus[0].dedicated_gb = 8;
  assert.equal(quantEligibility(v,n),'eligible');
  n.hardware.gpus[0].vram_gb = 16;
  assert.equal(quantEligibility(v,n),null);
});

test('Intel and Metal suggestions require a compatible build on that backend', () => {
  const arc = q4('UD-Q4_K_XL',{backend:'sycl'});
  const intel = fixture([arc],arc);
  assert.ok(quantUnavailable(arc,intel));
  intel.hardware.engine_vendor = intel.hardware.gpus[0].vendor = 'intel';
  assert.equal(quantEligibility(arc,intel),'eligible');
  const metal = q4('GSQ-RCO-IQ3_XXS',{mode:'unified',backend:'metal',unified:true,ram_need_gib:48});
  const mac = fixture([metal],metal);
  mac.hardware = {ram_gb:64,gpus:[{name:'Apple GPU',vendor:'apple',index:0,unified_gb:64,vram_gb:64,usable:true}]};
  assert.equal(quantEligibility(metal,mac),'eligible');
  for (const stale of [{...metal,qwen4:undefined},q4('GSQ-RCO-IQ2_S',{backend:'metal'}),{...metal,engine_has_program:false}])
    assert.ok(quantUnavailable(stale,mac));
});

test('BF16 adds the selected word table RAM once and a streaming table withholds fit advice', () => {
  const opt = {id:'bf16',kind:'BF16',ram_extra_gb:19.2,download_extra_gb:19.2};
  const v = q4('GSQ-RCO-Q4_K_S',{ple_options:[opt],ram_need_gib:27,vram_need_gib:24});
  const n = fixture([v],v);
  n.hardware.ram_gb = 32;
  assert.equal(quantFit(v,n),'ssd');
  assert.equal(quantFit(v,n,{context:131072,ple:'default'}),'fits');
  assert.equal(quantFit(q4(),n,{context:131072,ple:'bf16',pleModel:v.id}),'fits');
  n.hardware.ram_gb = 64;
  assert.equal(quantFit(v,n),'fits');
  opt.note = 'Read table from drive';
  assert.equal(quantFit(v,n),'ssd');
  assert.equal(quantEligibility(v,n),null);
  assert.equal(quantUnavailable(v,n),null);
});

test('drive-mode IQ3_XXS is the starter only with a verified placement and engine, without claiming a memory fit', () => {
  const v = q4('GSQ-RCO-IQ3_XXS',{mode:'drive',ram_need_gib:26.3,vram_need_gib:19.1});
  const n = fixture([v],v);
  n.hardware.ram_gb = 16;
  assert.equal(quantFit(v,n),'ssd');
  assert.equal(quantEligibility(v,n),null);
  assert.equal(quantUnavailable(v,n),null);
  assert.equal(starterSelection(n).pick.id,v.id);
  assert.equal(quantRecommendations([v],n).get(v.id),'system');
  for (const patch of [{ram_need_gib:undefined},{vram_need_gib:-8},{backend:'sycl'},{context:32768},
    {engine_exists:false},{unified:true},{placement:{vram_gb:20,ram_gb:1}}]) {
    const changed = {...v,qwen4:{...v.qwen4,...patch}};
    n.catalog.families[0].sizes = [changed];
    assert.equal(quantFit(changed,n),'unknown',JSON.stringify(patch));
    assert.equal(starterSelection(n)?.pick,undefined);
  }
});

test('ready IDs respect a missing engine and a short placement while preserving manual drive loads', () => {
  const v = q4(), n = fixture([v], v);
  n.installed.models = [{model:v.id,ready:true}];
  assert.deepEqual([...quantReadyIds(n)],[v.id]);
  v.qwen4.mode = 'short';
  assert.deepEqual([...quantReadyIds(n)],[]);
  v.qwen4.mode = 'drive';
  assert.deepEqual([...quantReadyIds(n)],[v.id]);
  n.engine = {usable:false,shapes:[{shape:'inkling2',usable:true}]};
  assert.deepEqual([...quantReadyIds(n)],[]);
  n.engine.shapes.push({shape:'q4_lite',usable:true,backend:'hip'});
  assert.deepEqual([...quantReadyIds(n)],[]);
  n.engine.shapes[1].backend = 'cuda';
  assert.deepEqual([...quantReadyIds(n)],[v.id]);
  v.qwen4.main_route = true;
  assert.deepEqual([...quantReadyIds(n)],[v.id]);
  n.engine.shapes[1].backend = 'hip';
  assert.deepEqual([...quantReadyIds(n)],[]);
});
