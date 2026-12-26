// 0.2.35: Mistral 5 NemoChonk-Nano-95B-A7B in the app, the fifth native `.strata` family (arch `nemochonk`, engine program strata-nemochonk): the shared predicate, the host's Load/install rules,
// the Models rows, the fit verdict, the three reasoning levels, the DMTP5 draft switch, the pictures shard and the settings of the model. The Python side's names are read from
// terminal/strata_control/nemochonk_family.py so the two cannot drift.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';
import { effortWord } from '../server/effort-word.mjs';
import {
  nemochonkParallelFor, isNemochonk, isNemochonkFamily, isNemochonkInstance, nemochonkVisionShard, withoutNemochonkVision, nemochonkEffortWord, nemochonkEffortChoice, nemochonkEffortPatch, nemochonkMtpChoice, nemochonkMtpPatch,
  NEMOCHONK_READY_S, NEMOCHONK_DRAIN_S, NEMOCHONK_MODELS, NEMOCHONK_FAMILY, NEMOCHONK_ARCH, NEMOCHONK_DMTP5_KEY, NEMOCHONK_VISION_KEY, NEMOCHONK_DMTP5_FILE, NEMOCHONK_VISION_FILE, NEMOCHONK_CONTEXTS,
  NEMOCHONK_DEFAULT_CONTEXT, NEMOCHONK_PARALLEL_MAX, NEMOCHONK_SAMPLING, NEMOCHONK_DEFAULT_DMTP5, NEMOCHONK_DMTP5_GIB, nemochonkDraftingOn,
} from '../server/nemochonk.mjs';
import { isNativeStrata, isNativeStrataFamily, nativeStrataVisionShard, withoutNativeStrataVision } from '../server/native-strata.mjs';
import { runtimeVision, markPictures } from '../server/native-vision.mjs';
import { checkRunConfig } from '../server/run-config-check.mjs';
import { looksLikeStrataModelId, sameModelName } from '../server/model-ids.mjs';
import { NATIVE_FIELDS, APP_OWNED_FIELDS, speedSwitchApplies } from '../server/native-settings.mjs';
import { buildProfile, LOCAL_EFFORTS, NEMOCHONK_LOCAL_EFFORTS } from '../server/agent/profile.mjs';

const root = join(import.meta.dirname, '..');
const bundle = async entry => {
  const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: root, loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json', '.svg': 'dataurl' } });
  const tmp = mkdtempSync(join(tmpdir(), 'strata-nemochonk-test-'));
  try { writeFileSync(join(tmp, 'mod.mjs'), out.outputFiles[0].text); return await import(pathToFileURL(join(tmp, 'mod.mjs')).href); } finally { rmSync(tmp, { recursive: true, force: true }); }
};
const src = path => readFileSync(join(root, path), 'utf8');
const python = readFileSync(join(root, '..', '..', 'terminal', 'strata_control', 'nemochonk_family.py'), 'utf8');

// what setup writes for this family: arch nemochonk, the model by --model, the two shards by their keys, the engine flags of PR 10138's CUDA engine (--ctx, --chunk, --promote, --kv ...)
const cfg = { exe: 'component:strata-nemochonk', arch: 'nemochonk', tokenizer: 'tok', model_name: 'NemoChonk-Nano-95B-A7B-Ultra', port: 8080, engine_ready_s: 1800,
  nemochonk_dmtp5: '/m/NemoChonk-Nano-95B-A7B-DMTP5.strata', nemochonk_vision: '/m/NemoChonk-Nano-95B-A7B-Vision.strata',
  args: ['--model', '/m/NemoChonk-Nano-95B-A7B-Ultra.strata', '--ctx', '131072', '--chunk', '1024', '--promote', '3', '--kv', 'q8_0'] };

test('the names of the app are the names of the Python family module', () => {
  const py = name => new RegExp(`^${name}\\s*=\\s*"([^"]+)"`, 'm').exec(python)?.[1];
  assert.equal(py('FAMILY'), NEMOCHONK_FAMILY);
  assert.equal(py('ARCH'), NEMOCHONK_ARCH);
  assert.equal(py('DMTP5_CONFIG_KEY'), NEMOCHONK_DMTP5_KEY);
  assert.equal(py('VISION_CONFIG_KEY'), NEMOCHONK_VISION_KEY);
  assert.equal(py('DMTP5_FILE'), NEMOCHONK_DMTP5_FILE);
  assert.equal(py('VISION_FILE'), NEMOCHONK_VISION_FILE);
  assert.equal(py('COMPONENT'), 'strata-nemochonk');
  assert.match(python, /OFFICIAL_BUILDS = \("Ultra", "Compact"\)/);
  assert.match(python, /CHIPS_BUILDS = \("CHiPS-Ultra", "CHiPS-Compact"\)/);
  assert.deepEqual(NEMOCHONK_MODELS, ['Ultra', 'Compact', 'CHiPS-Ultra', 'CHiPS-Compact']);
  assert.match(python, /DEFAULT_CONTEXT = 131_072/);
  assert.equal(NEMOCHONK_DEFAULT_CONTEXT, 131072);
  assert.match(python, /CONTEXTS = \(4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576\)/);
  assert.deepEqual([...NEMOCHONK_CONTEXTS], [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]);
  assert.match(python, /^PARALLEL_CHOICES = \(1, 2, 3, 4\)/m);
  assert.equal(NEMOCHONK_PARALLEL_MAX, 4);
  assert.match(python, /"temperature": 1\.0, "top_p": 1\.0, "min_p": 0\.005/);
  assert.deepEqual({ ...NEMOCHONK_SAMPLING }, { temperature: 1.0, top_p: 1.0, min_p: 0.005 });
  assert.match(python, /REASONING_LEVELS = \("low", "high", "max"\)/);
});

test('NemoChonk is a native strata program next to the other four, and nothing else is', () => {
  assert.equal(isNemochonk(cfg), true);
  assert.equal(isNemochonk({ exe: 'C:\\x\\engine\\strata-nemochonk.exe' }), true);
  assert.equal(isNemochonk({ exe: '/opt/strata/strata-nemochonk' }), true);
  assert.equal(isNemochonk({ arch: 'ling32', exe: 'component:strata-ling32' }), false);
  assert.equal(isNemochonk({ arch: 'qwen4exp', exe: 'component:strata-engine' }), false);
  assert.equal(isNemochonk(null), false);
  assert.equal(isNemochonkFamily('nemochonk'), true);
  assert.equal(isNemochonkFamily('ling-3.2-air'), false);
  assert.equal(isNativeStrata(cfg), true);
  for (const family of ['hy4-flash', 'inkling-2-mini', 'ling-3.2-air', 'qwen4-35b-a3b', 'nemochonk']) assert.equal(isNativeStrataFamily(family), true);
  for (const family of ['qwen', 'gyro', 'qwen3.6', undefined]) assert.equal(isNativeStrataFamily(family), false);
  assert.equal(isNemochonkInstance({ arch: 'nemochonk' }), true);
  assert.equal(isNemochonkInstance({ model: 'nemochonk-ultra' }), true);
  assert.equal(isNemochonkInstance({ apiModelId: 'nemochonk-compact--2' }), true);
  assert.equal(isNemochonkInstance({ modelId: 'nemochonk-compact' }), true);
  assert.equal(isNemochonkInstance({ model: 'ling-3.2-air-sq-96', arch: 'ling32' }), false);
});

test('the pictures shard is the run config key or the --vision FILE of its args, and both go with the picture switch', () => {
  assert.equal(nemochonkVisionShard(cfg), '/m/NemoChonk-Nano-95B-A7B-Vision.strata');
  assert.equal(nemochonkVisionShard({ ...cfg, nemochonk_vision: undefined }), null);
  assert.equal(nemochonkVisionShard({ ...cfg, nemochonk_vision: undefined, args: ['--model', 'm', '--vision', '/m/V.strata'] }), '/m/V.strata');
  assert.equal(nemochonkVisionShard({ ...cfg, nemochonk_vision: undefined, args: ['--vision', '--graph'] }), null);
  assert.equal(nemochonkVisionShard({ arch: 'ling32', args: ['--vision', 'x'], nemochonk_vision: 'y' }), null, 'only a NemoChonk config');
  assert.deepEqual(withoutNemochonkVision(['--model', 'm', '--vision', '/m/V.strata', '--vision-max-pixels', '1000000', '--kv', 'fp8']), ['--model', 'm', '--kv', 'fp8']);
  assert.deepEqual(withoutNemochonkVision(['--vision', '--kv']), ['--kv']);
  assert.equal(nativeStrataVisionShard(cfg), '/m/NemoChonk-Nano-95B-A7B-Vision.strata');
  assert.equal(nativeStrataVisionShard({ arch: 'ling32', args: ['--vision', 'l.strata'] }), 'l.strata');
  assert.deepEqual(withoutNativeStrataVision(cfg, ['--vision', 'v', '--x']), ['--x']);
  // the run's vision section stays empty for every native program, and a start with pictures on needs the shard
  assert.equal(runtimeVision(cfg, 'yes'), undefined);
  assert.throws(() => runtimeVision({ ...cfg, nemochonk_vision: undefined }, 'yes'), /Prepare this model/);
  assert.equal(runtimeVision({ ...cfg, nemochonk_vision: undefined }, 'no'), undefined);
});

test('the catalog marks the pictures of NemoChonk as built in (no separate reader program)', () => {
  const marked = markPictures({ families: [{ family: 'nemochonk', images: true, sizes: [{ id: 'nemochonk-ultra', images: true }] }, { family: 'qwen', images: true, sizes: [{ id: 'x', images: true }] }] }, false);
  assert.equal(marked.families[0].sizes[0].images, true);
  assert.equal(marked.families[1].sizes[0].images, false);
});

test('reasoning has three levels: Off sends none, Low low, Medium and High high, Max max', () => {
  for (const [level, word] of [['Off', 'none'], ['off', 'none'], ['none', 'none'], ['Low', 'low'], ['low', 'low'], ['minimal', 'low'], ['Medium', 'high'], ['High', 'high'], [undefined, 'high'], ['Max', 'max'], ['xhigh', 'max'], ['max', 'max']]) assert.equal(nemochonkEffortWord(level), word, String(level));
  assert.deepEqual({ ...NEMOCHONK_LOCAL_EFFORTS }, { off: null, low: 'low', medium: 'high', high: 'high', max: 'max' });
  assert.notDeepEqual(NEMOCHONK_LOCAL_EFFORTS, LOCAL_EFFORTS, 'Max is max here (the generic local models send high)');
  const store = src('src/lib/store.ts');
  assert.match(store, /is\('nemochonk',\/\^nemochonk\/i\)\?'High'/, 'a chat that never chose starts on High, the model\'s own default');
  const composer = src('src/components/ComposerControls.tsx');
  assert.match(composer, /const nemoEfforts = \['Off', 'Low', 'High', 'Max'\]/);
  assert.match(composer, /isNemoActive \? nemoEfforts/);
  assert.match(composer, /isHy4Active \? 'High' : isNemoActive \? 'High'/);
  const bridge = src('server/agent/agent-bridge.mjs');
  assert.match(bridge, /\[\/\^nemochonk\/i, 'nemochonk', 'High'\]/);
  assert.deepEqual(['Off', 'Medium', 'xhigh'].map(level => effortWord({ arch: 'nemochonk' }, level)), ['none', 'high', 'max'], 'the direct chat sends the word of this family');
  for (const model of [{ arch: 'nemochonk', modelId: 'renamed' }, { modelId: 'nemochonk-nano-95b-a7b' }]) {
    const { patch } = buildProfile({ local: [{ id: 'a', baseUrl: 'http://127.0.0.1:9/v1', context: 32768, ...model }] });
    assert.deepEqual(JSON.parse(patch.slice(patch.indexOf('\n'))).find(e => e.id === 'llm-pi-ai').config.providers['strata-local'].models[0].reasoningEfforts, NEMOCHONK_LOCAL_EFFORTS);
  }
  assert.match(src('server/agent/llm-shape.mjs'), /nemochonk\|qwen4-35b-a3b/, 'it pins nothing through strata_prefix: its own prefix cache');
});

test('the Effort by default of the settings: High (the model default) is no key, Off is none', () => {
  assert.equal(nemochonkEffortChoice({}), 'high');
  assert.equal(nemochonkEffortChoice({ reasoning_effort: 'none' }), 'off');
  assert.equal(nemochonkEffortChoice({ reasoning_effort: 'off' }), 'off');
  assert.equal(nemochonkEffortChoice({ reasoning_effort: 'low' }), 'low');
  assert.equal(nemochonkEffortChoice({ reasoning_effort: 'max' }), 'max');
  assert.equal(nemochonkEffortChoice({ reasoning_effort: 'xhigh' }), 'max');
  assert.equal(nemochonkEffortChoice({ reasoning_effort: 'medium' }), 'high');
  assert.deepEqual(nemochonkEffortPatch('high'), { reasoning_effort: null });
  assert.deepEqual(nemochonkEffortPatch('off'), { reasoning_effort: 'none' });
  assert.deepEqual(nemochonkEffortPatch('low'), { reasoning_effort: 'low' });
  assert.deepEqual(nemochonkEffortPatch('max'), { reasoning_effort: 'max' });
  for (const word of ['off', 'low', 'high', 'max']) assert.equal(nemochonkEffortChoice(Object.fromEntries(Object.entries(nemochonkEffortPatch(word)).filter(([, v]) => v !== null))), word);
  const field = NATIVE_FIELDS.find(f => f.id === 'nemo_effort');
  assert.deepEqual(field.choices, ['off', 'low', 'high', 'max']);
  assert.ok(APP_OWNED_FIELDS.includes('nemo_effort'), 'the app writes it, no newer installation is needed');
});

test('the run-config checker knows what setup writes for NemoChonk and nothing in it is a warning', () => {
  const res = checkRunConfig(JSON.stringify({ ...cfg, backend: 'cuda', reasoning_effort: 'max' }));
  assert.deepEqual(res.issues.filter(i => i.level === 'error' || i.level === 'warning'), [], JSON.stringify(res.issues));
  for (const word of ['none', 'off', 'low', 'medium', 'high', 'xhigh', 'max']) assert.equal(checkRunConfig(JSON.stringify({ ...cfg, reasoning_effort: word })).ok, true, word);
  assert.equal(checkRunConfig(JSON.stringify({ ...cfg, reasoning_effort: 'turbo' })).ok, false);
  assert.equal(checkRunConfig(JSON.stringify({ ...cfg, nemochonk_dmtp5: '' })).ok, false, 'the shard key is a path');
  assert.equal(checkRunConfig(JSON.stringify({ ...cfg, nemochonk_vision: 3 })).ok, false);
  assert.equal(checkRunConfig(JSON.stringify({ arch: 'qwen4exp', reasoning_effort: 'max' })).ok, false, 'the other models keep their own list');
});

test('the Models page lists NemoChonk as a group of its own with Ultra and Compact, no K/V choice and the native-program rules', async () => {
  const { nativeCatalogModels, catalogVersionLabel, hasKvChoice, isNativeStrataFamily: groupIsNative, NEMOCHONK_FAMILY: family, NEMOCHONK_CONTEXTS: contexts, PICTURE_FETCH_FAMILIES } = await bundle('./src/lib/native-catalog');
  assert.equal(family, 'nemochonk');
  assert.deepEqual([...contexts], [...NEMOCHONK_CONTEXTS]);
  const size = (model, gb) => ({ id: `nemochonk-${model.toLowerCase()}`, model, about: '', download_gb: gb, ram_needed_gb: 16, experts_gb: gb - 4, on_this_pc: null, installed: false, images: true });
  const families = [{ family: 'qwen', title: 'Qwen3.8-Flash-Next', about: '', experimental: false, images: true, sizes: [] },
    { family: 'nemochonk', title: 'NemoChonk-Nano-95B-A7B', about: '', experimental: false, images: true, sizes: [size('Ultra', 50.7), size('Compact', 38.2)] }];
  const groups = nativeCatalogModels(families);
  const group = groups.find(g => g.family === 'nemochonk');
  assert.deepEqual(group.sizes.map(s => s.id), ['nemochonk-ultra', 'nemochonk-compact'], 'the catalog\'s order stands: Ultra first');
  assert.equal(group.sizes[0].sourceFamily, 'nemochonk');
  assert.equal(group.sizes[0].images, true);
  assert.equal(catalogVersionLabel(group.sizes[0]), 'Ultra');
  assert.equal(catalogVersionLabel(group.sizes[1]), 'Compact');
  assert.deepEqual(groups.slice(0, 2).map(g => g.family), ['qwen3.8', 'qwen3.6'], 'the existing groups keep their places');
  assert.equal(hasKvChoice('nemochonk'), false);
  assert.equal(hasKvChoice('qwen3.8'), true);
  assert.equal(groupIsNative('nemochonk') && groupIsNative('ling-3.2-air') && groupIsNative('hy4-flash') && groupIsNative('inkling-2-mini'), true);
  assert.ok(PICTURE_FETCH_FAMILIES.includes('nemochonk'), 'Load fetches a missing picture shard by itself');
});

test('the fit verdict follows the memory tier: the SSD tier is "may run slower", the others fit (an 8 GB card with the rest in RAM fits)', async () => {
  const { versionFit } = await bundle('./src/lib/native-fit');
  const hw = { ram_gb: 32, vram_gb: 8, gpus: [{ index: 0, name: 'x', vram_gb: 8, usable: true, vendor: 'nvidia' }] };
  const v = mode => ({ ram_needed_gb: 16, memory_gb: 50, fit_gb: 50, experts_gb: 46, nemochonk: { mode } });
  assert.equal(versionFit(v('cross_tier_ssd'), hw), 'ssd');
  assert.equal(versionFit(v('ram_vram_zero_ssd'), hw), 'fits');
});

test('the host installs and loads NemoChonk like the other native programs, with a 30 minute start window and the DMTP5 switch', () => {
  const control = src('server/native-control.mjs');
  assert.equal(NEMOCHONK_READY_S, 1800);
  assert.ok(NEMOCHONK_DRAIN_S >= 60, 'stopping gives back the pinned expert memory: more than the 23 s the other models get');
  assert.match(control, /drafterOnly!==true&&!isNemochonkFamily\(args\.family\)&&.*&&!isLing32Family\(args\.family\)&&!isQwen4Family\(args\.family\)&&packaged/, 'the install job runs no Qwen engine step: setup fetches the shape engine itself');
  assert.match(control, /floor=isNemochonk\(config\)\?NEMOCHONK_READY_S:isLing32\(config\)\?LING32_READY_S:/, 'a tiered start waits up to the serve window');
  assert.equal(control.split('...drainOf(instance)').length, 3, 'a start and a restart of a NemoChonk instance pass the longer drain');
  assert.match(control, /\[NEMOCHONK_ARCH\]:NEMOCHONK_DRAIN_S/);
  assert.match(control, /if\(cfg\.mtp===false\)delete cfg\[NEMOCHONK_DMTP5_KEY\]/, 'Drafting off leaves the shard out of the start, the file keeps it');
  assert.match(control, /isNemochonk\(cfg\)\?NEMOCHONK_ARCH:/, 'the instance says arch nemochonk');
  assert.match(control, /const pictureFamily=isLing32\(config\)\?'ling-3\.2-air':isNemochonk\(config\)\?'nemochonk'/, 'a missing picture shard is fetched');
  assert.match(control, /!isNemochonk\(cfg\)&&packaged&&!isHy4\(cfg\)/, 'no Flash-Next parallel rule');
  assert.match(control, /isNemochonkFamily\(args\.family\)\|\|isLing32Family\(args\.family\)/, 'no Qwen draft pack is planned for it');
  assert.match(control, /const ling=isLing32Family\(args\.family\)\|\|isNemochonkFamily\(args\.family\)/, 'setup is told --mtp on|off, nothing else of the drafting choices');
  assert.match(control, /if\(isNemochonk\(c0\)\)return null;/);
  assert.match(control, /isNemochonk\(config\)\?'nemochonk'/);
  assert.match(src('server/native-resources.mjs'), /isNativeStrata\(config\)\)return \{args/, 'no resource profile rewrites its arguments');
  assert.match(src('server/native-resources.mjs'), /isQwen4\(config\)\|\|isNemochonk\(config\)\)return null/, 'no Flash-Next memory flag to retry with');
  assert.match(src('server/native-settings.mjs'), /arch==='nemochonk'/, 'the Qwen environment switches do not apply');
  assert.equal(speedSwitchApplies('faster_long_prompts', { backend: 'cuda', arch: 'nemochonk' }), false);
  assert.match(src('server/agent/profile.mjs'), /NEMOCHONK_LOCAL_EFFORTS/);
  assert.equal(looksLikeStrataModelId('nemochonk-ultra'), true);
  assert.equal(looksLikeStrataModelId('NemoChonk-Nano-95B-A7B'), true);
  assert.equal(sameModelName('nemochonk-ultra', 'ultra'), true);
  assert.equal(sameModelName('nemochonk-ultra', 'compact'), false);
  // the model ids are nemochonk-ultra / nemochonk-compact; the long names (nemochonk-nano-95b-a7b[-ultra|-compact]) are accepted aliases everywhere a name is read
  assert.equal(looksLikeStrataModelId('nemochonk-nano-95b-a7b-compact'), true);
  assert.equal(sameModelName('nemochonk-nano-95b-a7b-ultra', 'ultra'), true);
  assert.equal(sameModelName('nemochonk-nano-95b-a7b-ultra', 'nemochonk-ultra'), true);
  assert.equal(isNemochonkInstance({ model: 'nemochonk-nano-95b-a7b-compact' }), true);
  assert.equal(isNemochonkInstance({ apiModelId: 'nemochonk-nano-95b-a7b' }), true);
});

test('the Draft layer choice is DMTP5: off is the switch false, on forces it, auto is the family default (ON in 0.2.36 with Fast Partial-MTP, 0.35 GiB VRAM)', () => {
  assert.equal(nemochonkMtpChoice({ mtp: false }), 'off');
  assert.equal(nemochonkMtpChoice({ mtp: true }), 'on');
  assert.equal(nemochonkMtpChoice({}), 'auto');
  assert.deepEqual(nemochonkMtpPatch('off'), { mtp: false });
  assert.deepEqual(nemochonkMtpPatch('on'), { mtp: true });
  assert.deepEqual(nemochonkMtpPatch('auto'), { mtp: null }, 'Auto preserves nemochonk_dmtp5 on disk');
  for (const word of ['auto', 'on', 'off']) assert.equal(nemochonkMtpChoice(Object.fromEntries(Object.entries(nemochonkMtpPatch(word)).filter(([, v]) => v !== null))), word);
  // 0.2.36: Fast Partial-MTP is ON by default on verified cards (0.35 GiB VRAM; nemochonk_family.DEFAULT_DMTP5 stays False for unknown discrete cards)
  assert.equal(NEMOCHONK_DEFAULT_DMTP5, true);
  assert.match(python, /^DRAFT_HOLD_DMTP5_GIB = 0\.35/m, 'the Python family module matches the Fast Partial-MTP VRAM hold');
  assert.equal(nemochonkMtpChoice({ nemochonk_dmtp5: '/m/D.strata' }), 'auto', 'a named shard without explicit mtp flag is auto');
  assert.equal(nemochonkMtpChoice({ mtp: false, nemochonk_dmtp5: '/m/D.strata' }), 'off');
  assert.equal(nemochonkDraftingOn({}), false, 'nothing configured: false (matches serve/nemochonk_kind.py)');
  assert.equal(nemochonkDraftingOn({ mtp: true }), true);
  assert.equal(nemochonkDraftingOn({ nemochonk_dmtp5: '/m/D.strata' }), true);
  assert.equal(nemochonkDraftingOn({ mtp: false, nemochonk_dmtp5: '/m/D.strata' }), false);
  assert.equal(NEMOCHONK_DMTP5_GIB, 0.35);
  assert.match(python, /NemoChonk-Nano-95B-A7B-DMTP5\.strata": \(1_075_544_064,/);
  const control = src('server/native-control.mjs');
  assert.match(control, /nemochonkMtpPatch\(value\)/, 'the settings save turns the choice into the run config words');
  assert.match(control, /values\.ling_mtp=nemochonkMtpChoice\(config\)/);
  assert.match(control, /values\.nemo_effort=nemochonkEffortChoice\(config\)/);
  assert.match(control, /key==='nemo_effort'/);
  assert.match(control, /isNemochonk\(cfg\)&&cfg\.ling_mtp!==undefined/, 'the host turns the choice of a Load into the run config words');
  assert.match(control, /lingMtp:isLing32\(cfg\)\?ling32MtpChoice\(cfg\):isNemochonk\(cfg\)\?nemochonkMtpChoice\(cfg\)/);
  assert.match(control, /isNemochonk\(cfg\)\?nemochonkDraftingOn\(cfg\):/, 'the switch shows what the saved model does');
});

test('NemoChonk\'s settings: the effort default and the draft layer choice, none of the Flash-Next fields, no expert skip', async () => {
  const settings = src('src/components/NativeSettings.tsx');
  assert.match(settings, /const NEMO_HIDDEN_FIELDS = new Set\(\[[^\]]*'drafting'[^\]]*'thinking', 'parallel'\]/);
  assert.match(settings, /nemoParallel && f\.id === 'parallel' \? \[1, 2, 3, 4\]/);
  assert.match(settings, /nemochonk\?\.backend === 'cuda'/);
  const { nativeFieldShown } = await bundle('./src/lib/qwen4');
  const none = { isLing: false, isQwen4: false, ownQuant4: false };
  assert.equal(nativeFieldShown('nemo_effort', { ...none, isNemo: true }), true);
  assert.equal(nativeFieldShown('nemo_effort', { ...none, isLing: true }), false);
  assert.equal(nativeFieldShown('nemo_effort', none), false);
  assert.equal(nativeFieldShown('ling_mtp', { ...none, isNemo: true }), true);
  assert.equal(nativeFieldShown('ling_mtp', { ...none, isLing: true }), true);
  assert.equal(nativeFieldShown('ling_mtp', none), false);
  assert.equal(nativeFieldShown('ling_skip', { ...none, isNemo: true }), false, 'the engine has no expert skip');
  assert.equal(nativeFieldShown('thinking', { ...none, isNemo: true }), false);
  assert.equal(nativeFieldShown('effort', { ...none, isNemo: true }), false, 'the Qwen4 effort field is not this one');
  assert.equal(nativeFieldShown('aliases', { ...none, isNemo: true }), true);
});

test('the Models panel treats NemoChonk like Ling for the engine and the drafting dropdown, with the Computer use choice', () => {
  const models = src('src/components/NativeModels.tsx');
  assert.match(models, /isNemoSelected = selectedFamily\?\.family === NEMOCHONK_FAMILY, isLingSelected = selectedFamily\?\.family === LING_FAMILY \|\| isNemoSelected/);
  assert.match(models, /ling = isLingSelected \? selectedSize\?\.ling32 \?\? selectedSize\?\.nemochonk \?\? null : null/);
  assert.match(models, /\{tr\(!isHy4Selected \|\| isLingSelected \|\| isQ4Selected \? <div className="native-choice__col"><span className="native-choice__label">\{tr\("Computer use"\)\}/, 'Computer use is offered for NemoChonk (owner rule 12-19: tests/nemochonk-reserve.test.mjs)');
  assert.match(models, /isNemoSelected \? \[\.\.\.NEMOCHONK_CONTEXTS\] : null/, 'the context menu goes up to 1M');
  assert.match(src('src/lib/native.ts'), /nemochonk\?:\{tier:'A'\|'B'\|'C'\|null;/);
  assert.match(src('src/components/EngineWarning.tsx'), /!shapeEngineUsable\(native, family\)/);
  assert.match(src('src/lib/model-pick.ts'), /'nemochonk': 'nemochonk'/);
  assert.match(src('src/lib/own-files-vision.ts'), /family === 'nemochonk'/);
});

test('a custom NemoChonk build is a version of its model, from .strata files', async () => {
  const { customGroupOf, CUSTOM_FILE_TYPES, withCustomBuilds } = await bundle('./src/lib/custom-models');
  assert.equal(customGroupOf('nemochonk'), 'nemochonk');
  assert.deepEqual([...CUSTOM_FILE_TYPES['nemochonk']], ['strata']);
  const out = withCustomBuilds([], [{ model: 'nemochonk-mine', custom: true, base_family: 'nemochonk', display_name: 'Mine', ready: true }]);
  assert.equal(out.find(g => g.family === 'nemochonk')?.title, 'NemoChonk-Nano-95B-A7B');
});

test('concurrent requests follow the selected GPU and the pack at load', () => {
  const cfg = { backend: 'cuda', args: ['--model', 'Ultra.strata'], parallel: 8 };
  const one = { gpus: [{ index: 0, vendor: 'nvidia' }] };
  const two = { gpus: [...one.gpus, { index: 1, vendor: 'nvidia' }] };
  assert.equal(nemochonkParallelFor(cfg, one), 4);
  const native = { args: ['--model', 'Ultra.strata'], parallel: 3 };
  assert.equal(nemochonkParallelFor(native, one), 3); // setup omits backend for CUDA
  const override = { ...native, user_args: ['--parallel', '4'] };
  assert.equal(nemochonkParallelFor(override, one), 4);
  assert.equal(nemochonkParallelFor(override, two), 1);
  for (const vendor of ['amd', 'intel']) {
    const mixed = { gpus: [...one.gpus, { index: 1, vendor, uma: true }] };
    assert.equal(nemochonkParallelFor(native, mixed), 3);
    assert.equal(nemochonkParallelFor({ ...native, gpu: [1] }, mixed), 1);
  }
  assert.equal(nemochonkParallelFor(cfg, two), 1);
  assert.equal(nemochonkParallelFor({ ...cfg, gpu: [1], parallel: 3 }, two), 3);
  assert.equal(nemochonkParallelFor({ ...cfg, parallel: -1 }, one), 1);
  assert.equal(nemochonkParallelFor({ ...cfg, args: ['--model', 'NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf'] }, one), 4);
  for (const hw of [{}, { gpus: [] }, { gpus: [{ index: 0, uma: true }] }, { gpus: [{ index: 0, vendor: 'amd' }] }]) {
    assert.equal(nemochonkParallelFor(cfg, hw), 1);
  }
  for (const patch of [{ gpu: [0, 1] }, { backend: 'hip' }, { args: ['--model', 'legacy.gguf'] },
    { args: [...cfg.args, '--peer-pool'] }, { args: [...cfg.args, '--gpu-ids', '0,1'] }]) {
    assert.equal(nemochonkParallelFor({ ...cfg, ...patch }, one), 1);
  }
});
