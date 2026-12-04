// 0.2.25: inclusionAI Ling-3.2-Air in the app, the third native `.strata` family (arch `ling32`, engine program strata-ling32): the shared predicate, the host's Load/install rules, the Models rows,
// the fit verdict, the thinking default and the strings of the panel.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';
import { ling32MtpChoice, ling32MtpPatch } from '../server/ling32.mjs';
import { isLing32, isLing32Family, isLing32Instance, ling32VisionShard, withoutLing32Vision, ling32EffortWord, LING32_READY_S, LING32_DRAIN_S, LING32_MODELS } from '../server/ling32.mjs';
import { isNativeStrata, isNativeStrataFamily, nativeStrataVisionShard, withoutNativeStrataVision } from '../server/native-strata.mjs';
import { runtimeVision, markPictures } from '../server/native-vision.mjs';
import { resourceSettings } from '../server/native-resources.mjs';
import { checkRunConfig } from '../server/run-config-check.mjs';
import { looksLikeStrataModelId, sameModelName } from '../server/model-ids.mjs';

const root = join(import.meta.dirname, '..');
const bundle = async entry => {
  const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: root, loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json', '.svg': 'dataurl' } });
  const tmp = mkdtempSync(join(tmpdir(), 'strata-ling32-test-'));
  try { writeFileSync(join(tmp, 'mod.mjs'), out.outputFiles[0].text); return await import(pathToFileURL(join(tmp, 'mod.mjs')).href); } finally { rmSync(tmp, { recursive: true, force: true }); }
};
const src = path => readFileSync(join(root, path), 'utf8');

// what terminal/setup.py install_ling32_air writes (arch ling32, the model by --model, the picture reader by --vision FILE [--vision-device D], the sidecar by ling32_mtp, thinking off)
const lingCfg = { exe: 'component:strata-ling32', arch: 'ling32', tokenizer: 'tok', model_name: 'Ling-3.2-Air-SQ-96', port: 8080, drafting: 'off', thinking: 'off', ling32_mtp: '/m/Ling-3.2-Air-MTP.strata',
  args: ['--model', '/m/Ling-3.2-Air-SQ-96.strata', '--ctx', '131072', '--tc', '16', '--vision', '/m/Ling-3.2-Air-Vision.strata', '--vision-device', 'gpu', '--graph'] };

test('Ling is a native strata program next to Hy4-Flash and Inkling-2-Mini, and nothing else is', () => {
  assert.equal(isLing32(lingCfg), true);
  assert.equal(isLing32({ exe: 'C:\\x\\engine\\strata-ling32.exe' }), true);
  assert.equal(isLing32({ arch: 'qwen4exp', exe: 'component:strata-engine' }), false);
  assert.equal(isLing32Family('ling-3.2-air'), true);
  assert.equal(isLing32Family('hy4-flash'), false);
  for (const cfg of [lingCfg, { arch: 'hy4flash' }, { arch: 'hy4-flash' }, { arch: 'inkling2_loop' }]) assert.equal(isNativeStrata(cfg), true);
  for (const cfg of [{ arch: 'qwen4exp' }, {}, null, undefined, { arch: 'qwen3_6' }]) assert.equal(isNativeStrata(cfg), false);
  for (const family of ['hy4-flash', 'inkling-2-mini', 'ling-3.2-air']) assert.equal(isNativeStrataFamily(family), true);
  for (const family of ['qwen', 'gyro', 'qwen3.6', undefined]) assert.equal(isNativeStrataFamily(family), false);
  assert.deepEqual(LING32_MODELS, ['SQ-96']);
  assert.equal(isLing32Instance({ arch: 'ling32' }), true);
  assert.equal(isLing32Instance({ model: 'ling-3.2-air-sq-96' }), true);
  assert.equal(isLing32Instance({ apiModelId: 'ling-3.2-air-sq-96--2' }), true);
  assert.equal(isLing32Instance({ model: 'hy4-flash-sq-64', arch: 'hy4flash' }), false);
});

test('the picture reader of a Ling start is --vision FILE and goes with its device choice', () => {
  assert.equal(ling32VisionShard(lingCfg), '/m/Ling-3.2-Air-Vision.strata');
  assert.equal(ling32VisionShard({ ...lingCfg, args: ['--model', 'm.strata'] }), null);
  assert.equal(ling32VisionShard({ arch: 'qwen4exp', args: ['--vision', 'x'] }), null);
  assert.deepEqual(withoutLing32Vision(lingCfg.args), ['--model', '/m/Ling-3.2-Air-SQ-96.strata', '--ctx', '131072', '--tc', '16', '--graph']);
  assert.deepEqual(withoutLing32Vision(['--vision', '--graph']), ['--graph']);
  assert.deepEqual(withoutLing32Vision(['--ctx', '131072', '--vision', '/m/V.strata', '--vision-device', 'cpu', '--vision-max-pixels', '1000000', '--graph']), ['--ctx', '131072', '--graph']);
  assert.equal(nativeStrataVisionShard(lingCfg), '/m/Ling-3.2-Air-Vision.strata');
  assert.equal(nativeStrataVisionShard({ arch: 'inkling2_loop', args: ['--vision', 'i.strata'] }), 'i.strata');
  assert.equal(nativeStrataVisionShard({ arch: 'hy4flash', args: ['--vision', 'h.strata'] }), 'h.strata');
  assert.deepEqual(withoutNativeStrataVision(lingCfg, lingCfg.args), withoutLing32Vision(lingCfg.args));
  assert.deepEqual(withoutNativeStrataVision({ arch: 'inkling2_loop' }, ['--vision', 'i', '--x']), ['--x']);
  // the run's vision section stays empty for every native program, and a start with pictures on needs the shard
  assert.equal(runtimeVision(lingCfg, 'yes'), undefined);
  assert.throws(() => runtimeVision({ ...lingCfg, args: ['--model', 'm'] }, 'yes'), /Prepare this model/);
  assert.equal(runtimeVision({ ...lingCfg, args: ['--model', 'm'] }, 'no'), undefined);
});

test('the catalog marks Ling\'s pictures as built in (no separate reader program)', () => {
  const marked = markPictures({ families: [{ family: 'ling-3.2-air', images: true, sizes: [{ id: 'ling-3.2-air-sq-96', images: true }] }, { family: 'qwen', images: true, sizes: [{ id: 'x', images: true }] }] }, false);
  assert.equal(marked.families[0].sizes[0].images, true);
  assert.equal(marked.families[1].sizes[0].images, false);
});

test('Ling thinks only when asked: Off is none, every other word is high', () => {
  assert.equal(ling32EffortWord('Off'), 'none');
  assert.equal(ling32EffortWord('off'), 'none');
  assert.equal(ling32EffortWord(undefined), 'none');
  assert.equal(ling32EffortWord('undefined'), 'none');
  for (const level of ['Low', 'medium', 'High', 'Max', 'xhigh']) assert.equal(ling32EffortWord(level), 'high');
  const store = src('src/lib/store.ts');
  assert.match(store, /i\.arch === 'ling32'.+return 'Off'/, 'a chat that never chose starts with thinking Off');
  const composer = src('src/components/ComposerControls.tsx');
  assert.match(composer, /const lingEfforts = \['Off', 'High'\]/);
  assert.match(composer, /isLingActive \? 'Off' : 'Medium'/);
  const bridge = src('server/agent/agent-bridge.mjs');
  assert.match(bridge, /isLingRoute \? 'Off' : 'Medium'/);
  const index = src('server/index.mjs');
  assert.equal(index.split('ling32EffortWord(thinkKey)').length, 3, 'the chat and the endpoint turn the menu level into the request the same way');
});

test('the run-config checker knows what setup writes for Ling and nothing in it is a warning', () => {
  const text = JSON.stringify({ ...lingCfg, engine_ready_s: 1800, backend: 'hip', reasoning_effort: 'none', ling32_mtp_mode: 'on' });
  const res = checkRunConfig(text);
  assert.deepEqual(res.issues.filter(i => i.level === 'error' || i.level === 'warning'), [], JSON.stringify(res.issues));
  assert.equal(checkRunConfig(JSON.stringify({ ...lingCfg, ling32_mtp_mode: 'maybe' })).ok, false);
  assert.equal(checkRunConfig(JSON.stringify({ ...lingCfg, thinking: 'maybe' })).ok, false);
  assert.equal(checkRunConfig(JSON.stringify({ ...lingCfg, ling32_spec_block: 99 })).ok, false);
  assert.equal(checkRunConfig(JSON.stringify({ ...lingCfg, reasoning_effort: 'max' })).ok, true);
  assert.equal(checkRunConfig(JSON.stringify({ arch: 'qwen4exp', reasoning_effort: 'max' })).ok, false, 'the other models keep their own list');
});

test('the Models page lists Ling as a group of its own with the one build, no K/V choice and the native-program rules', async () => {
  const { nativeCatalogModels, catalogVersionLabel, hasKvChoice, isNativeStrataFamily: groupIsNative, LING_FAMILY, PICTURE_FETCH_FAMILIES } = await bundle('./src/lib/native-catalog');
  assert.equal(LING_FAMILY, 'ling-3.2-air');
  const size = { id: 'ling-3.2-air-sq-96', model: 'SQ-96', about: '', download_gb: 88.7, ram_needed_gb: 16, experts_gb: 80, on_this_pc: null, installed: false, images: true };
  const families = [{ family: 'qwen', title: 'Qwen3.8-Flash-Next', about: '', experimental: false, images: true, sizes: [] }, { family: 'ling-3.2-air', title: 'inclusionAI Ling-3.2-Air', about: '', experimental: false, images: true, sizes: [size] }];
  const groups = nativeCatalogModels(families);
  const group = groups.find(g => g.family === 'ling-3.2-air');
  assert.deepEqual(group.sizes.map(s => s.id), ['ling-3.2-air-sq-96']);
  assert.equal(group.sizes[0].sourceFamily, 'ling-3.2-air');
  assert.equal(group.sizes[0].images, true);
  assert.equal(catalogVersionLabel(group.sizes[0]), 'High quality');
  assert.deepEqual(groups.slice(0, 2).map(g => g.family), ['qwen3.8', 'qwen3.6'], 'the existing groups keep their places');
  assert.equal(hasKvChoice('ling-3.2-air'), false);
  assert.equal(hasKvChoice('qwen3.8'), true);
  assert.equal(groupIsNative('ling-3.2-air') && groupIsNative('hy4-flash') && groupIsNative('inkling-2-mini'), true);
  assert.ok(PICTURE_FETCH_FAMILIES.includes('ling-3.2-air'), 'Load fetches a missing picture reader by itself');
});

test('the fit verdict follows the memory tier: C reads part of the experts from the SSD, A and B do not', async () => {
  const { versionFit } = await bundle('./src/lib/native-fit');
  const hw = { ram_gb: 64, vram_gb: 24, gpus: [{ index: 0, name: 'x', vram_gb: 24, usable: true, vendor: 'nvidia' }] };
  const v = mode => ({ ram_needed_gb: 16, memory_gb: 88, fit_gb: 88, experts_gb: 80, ling32: { mode } });
  assert.equal(versionFit(v('cross_tier_ssd'), hw), 'ssd');
  assert.equal(versionFit(v('ram_vram_zero_ssd'), hw), 'fits');
});

test('the host installs and loads Ling like the other native programs, with a 30 minute start window and the MTP sidecar switch', () => {
  const control = src('server/native-control.mjs');
  assert.match(control, /&&!isLing32Family\(args\.family\)&&packaged/, 'the install job runs no Qwen engine step: setup fetches the shape engine itself');
  assert.match(control, /const shape=isLing32\(config\)\?'ling32'.+\n\s*const engine=shape\?report\.shapes\?\.find\(s=>s\.shape===shape\):report/, 'a Load never asks for the Qwen engine');
  assert.match(control, /isLing32\(config\)\?LING32_READY_S:300/, 'a tiered start waits up to the serve window');
  assert.equal(LING32_READY_S, 1800);
  assert.ok(LING32_DRAIN_S >= 60, 'stopping gives back about 77 GB of pinned memory: more than the 23 s the other models get');
  assert.equal(control.split('drainSeconds:LING32_DRAIN_S').length, 3, 'a start and a restart of a Ling instance pass the longer drain');
  assert.match(control, /if\(cfg\.mtp===false\)delete cfg\[LING32_MTP_KEY\]/, 'Draft layer off leaves the sidecar out of the start, the file keeps it');
  assert.match(control, /const allowed=\[[^\]]*'mtp','tier'\]/, 'setup is told --mtp and --tier');
  assert.match(control, /isLing32\(cfg\)\?LING32_ARCH:\(cfg\.arch\?\?null\)/, 'the instance says arch ling32');
  assert.match(control, /const nativeFamily=isLing32\(config\)\?'ling-3\.2-air'/, 'a missing picture reader is fetched for Ling');
  assert.match(control, /const nativeEp=isNativeStrata\(cfg\)&&!isInkling\(cfg\);[\s\S]*?if\(!nativeEp&&cfg\.vram_reserve_mib/, 'no Flash-Next memory flag reaches it');
  assert.match(control, /packaged&&!ownEngine\(config,args\.model\)&&!isHy4\(cfg\)&&!isLing32\(cfg\)\?chooseParallel/, 'one slot');
  assert.match(control, /isLing32Family\(args\.family\)\|\|\(args\.family==='hy4-flash'/, 'no Qwen draft pack is planned for it');
  assert.deepEqual(resourceSettings(lingCfg, {}, 'work').args, lingCfg.args, 'no resource profile rewrites its arguments');
  assert.match(src('server/native-settings.mjs'), /arch==='ling32'\)return false/, 'the Qwen environment switches do not apply');
  assert.match(src('server/agent/llm-shape.mjs'), /!isLing && out\.strata_prefix === undefined/);
  assert.match(src('server/agent/profile.mjs'), /isLingModel \? LING32_LOCAL_EFFORTS : LOCAL_EFFORTS/);
  assert.equal(looksLikeStrataModelId('ling-3.2-air-sq-96'), true);
  assert.equal(sameModelName('ling-3.2-air-sq-96', 'sq-96'), true);
});

test('Ling\'s settings: a thinking default of its own, the draft layer switch, none of the Flash-Next fields', () => {
  const settings = src('src/components/NativeSettings.tsx');
  assert.match(settings, /const LING_HIDDEN_FIELDS = new Set\(\[[^\]]*'drafting'[^\]]*'parallel'/);
  assert.match(settings, /\(isLing \|\| \(f\.id !== 'thinking' && f\.id !== 'ling_mtp'\)\)/, 'only Ling shows the thinking default');
  assert.match(settings, /const LING_HIDDEN_FIELDS = new Set\(\['mtp'/, 'the boolean switch is replaced by the Auto / On / Off choice');
  assert.match(settings, /f\.id !== 'ling_mtp'/, 'only Ling shows the choice');
  assert.match(src('server/native-settings.mjs'), /id:'ling_mtp',label:'Draft layer \(MTP\)',group:'Serving',type:'enum',choices:\['auto','on','off'\]/);
  assert.match(src('server/native-control.mjs'), /ling32MtpPatch\(patch\.ling_mtp\)/, 'the settings save turns the choice into the run config words');
  assert.match(src('server/native-control.mjs'), /values\.ling_mtp=ling32MtpChoice\(config\)/);
  assert.match(src('server/native-settings.mjs'), /id:'thinking',label:'Thinking by default'/);
  assert.match(src('server/native-control.mjs'), /values\.thinking=config\.thinking\?\?'off'/);
});

test('the Ling panel writes its own sentences (no speed figure) for every make of card, and Intel lights up through engine_exists', () => {
  const models = src('src/components/NativeModels.tsx');
  assert.match(models, /lingNoEngine = !!ling && ling\.engine_exists === false/);
  assert.match(models, /\|\| lingNoEngine\} onClick=\{\(\) => void load\(\)\}/, 'the Load button is off without an engine');
  for (const code of ['mac_memory', 'intel_no_engine', 'amd_compiled', 'amd_unsupported', 'old_nvidia', 'no_card', 'mtp_off_small_card']) assert.ok(models.includes(`'${code}'`), code);
  assert.ok(!/tok\/s/.test(models.slice(models.indexOf('function LingPlan'))), 'the app prints no speed figure');
  const python = readFileSync(join(root, '..', '..', 'terminal', 'tools', 'strata_mcp.py'), 'utf8');
  for (const code of ['mac_memory', 'intel_no_engine', 'amd_', 'old_nvidia', 'no_card', 'mtp_off_small_card']) assert.ok(python.includes(`"${code}`), code);
});

test('the strings of the Ling panel are in all ten languages with the same placeholders and no speed figure', () => {
  const dir = join(root, 'src', 'locales');
  const langs = ['en', 'de', 'fr', 'es', 'ru', 'pt', 'zh', 'ja', 'ko', 'he'];
  const catalogs = Object.fromEntries(langs.map(l => [l, JSON.parse(readFileSync(join(dir, `gtui-${l}.json`), 'utf8'))]));
  const keys = Array.from({ length: 21 }, (_, i) => `lg${String(i + 1).padStart(2, '0')}`);
  for (const l of langs) for (const k of keys) assert.ok(typeof catalogs[l][k] === 'string' && catalogs[l][k].length > 0, `${l} ${k}`);
  const slots = s => (s.match(/\{\d+\}/g) ?? []).sort().join();
  for (const l of langs) for (const k of keys) assert.equal(slots(catalogs[l][k]), slots(catalogs.en[k]), `${l} ${k} placeholders`);
  for (const k of keys) assert.ok(!/tok\/s|tokens? per second/i.test(catalogs.en[k]), `${k} has no speed figure`);
  const models = src('src/components/NativeModels.tsx') + src('server/native-control.mjs') + src('server/native-settings.mjs');
  for (const k of keys) {
    const en = catalogs.en[k], escaped = en.replaceAll('\u2019', '\\u2019');
    assert.ok(models.includes(en) || models.includes(escaped) || models.includes(en.replace(/\{\d\}/g, '{')) || models.includes(en.split('{0}')[0]) || models.includes(escaped.split('{0}')[0]), `${k} is used`);
  }
  assert.match(catalogs.fr.lg03, /mémoire\u00a0:/, 'French no-break space before the colon');
});

test('the Draft layer choice: off is the switch false, on forces the sidecar, auto leaves it to the engine', () => {
  assert.equal(ling32MtpChoice({ mtp: false }), 'off');
  assert.equal(ling32MtpChoice({ mtp: false, ling32_mtp_mode: 'on' }), 'off');
  assert.equal(ling32MtpChoice({ mtp: true }), 'on');
  assert.equal(ling32MtpChoice({ ling32_mtp_mode: 'on' }), 'on');
  assert.equal(ling32MtpChoice({ ling32_mtp_mode: 'auto' }), 'auto');
  assert.equal(ling32MtpChoice({}), 'auto');
  assert.deepEqual(ling32MtpPatch('off'), { mtp: false });
  assert.deepEqual(ling32MtpPatch('on'), { mtp: true, ling32_mtp_mode: 'on' });
  assert.deepEqual(ling32MtpPatch('auto'), { mtp: null, ling32_mtp_mode: null });
  for (const word of ['auto', 'on', 'off']) assert.equal(ling32MtpChoice({ ...Object.fromEntries(Object.entries(ling32MtpPatch(word)).filter(([, v]) => v !== null)) }), word);
  const panel = src('src/components/NativeModels.tsx');
  assert.match(panel, /Auto \(on when it pays\)/);
  assert.match(panel, /live\.spec === 'mtp' \|\| live\.mtp\?\.on === true/, 'the line says what the engine does, not what the setting says');
  assert.match(panel, /ling_mtp: lingMtp/, 'a Load carries the choice only when it changed');
  assert.match(src('server/native-control.mjs'), /cfg\.ling_mtp!==undefined/, 'the host turns the choice of a Load into the run config words');
});
