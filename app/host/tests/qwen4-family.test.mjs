// 0.2.26: Qwen Qwen4-35B-A3B in the app, the fourth native `.strata` family (arch qwen4exp_q4_lite, engine component strata-q4-lite): the shared predicate, the host's Load/install rules, the Models rows,
// the fit rule, the four effort levels, the draft layer choice, Loop (2 steps) and the strings of the panel.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';
import { effortWord } from '../server/effort-word.mjs';
import {
  QWEN4_ARCH, QWEN4_FAMILY, QWEN4_COMPONENT, QWEN4_GGUF_BUILDS, QWEN4_GGUF_TITLES, QWEN4_GGUF_CATALOG_BUILDS, QWEN4_GGUF_CATALOG_TITLES, qwen4GgufBuildOf, qwen4AnyGgufBuildOf, isQwen4CatalogGgufBuild, QWEN4_MODELS, QWEN4_EFFORTS, QWEN4_DEFAULT_EFFORT, QWEN4_EFFORT_MENU, QWEN4_LOOP_FLAGS, QWEN4_LOOP_KEY, QWEN4_LOOP_FILE, QWEN4_LOOP_STEPS, QWEN4_READY_S,
  isQwen4, isQwen4Family, isQwen4Instance, qwen4VisionShard, withoutQwen4Vision, qwen4EffortWord, qwen4EffortChoice, qwen4EffortPatch, qwen4MtpChoice, qwen4MtpPatch, qwen4LoopChoice, qwen4LoopArgs,
  QWEN4_PARALLEL_CHOICES, QWEN4_PARALLEL_MAX, QWEN4_PARALLEL_DEFAULT_CAP, QWEN4_PARALLEL_EXPERT_GIB, QWEN4_PARALLEL_FREE_BY_CARD, QWEN4_PARALLEL_ENGINE_FLOOR_GIB, QWEN4_PARALLEL_SLOT_BASE_GIB, QWEN4_PARALLEL_SLOT_MIN_KV_GIB, QWEN4_PARALLEL_SLOT_KV_GIB_PER_K, qwen4ParallelOffered, qwen4ParallelDefault, qwen4ParallelFor,
  withoutQwen4Loop, qwen4WithLoop, qwen4LoopCoda, QWEN4_KV_CHOICES, QWEN4_KV_DEFAULT, QWEN4_KV_READY, QWEN4_KV_BACKENDS, QWEN4_KV_BACKEND_CHOICES, QWEN4_KV_MAC_NOTE, qwen4KvChoices, qwen4KvDefault, qwen4KvPick, QWEN4_STRATA_READY, QWEN4_STRATA_METAL_READY, qwen4MtpReady, qwen4VisionReady, qwen4MtpReadyFor, qwen4VisionReadyFor, qwen4MainRouteConfig, QWEN4_STRATA_LOOP_FLAGS, QWEN4_STRATA_COMING_LABEL, QWEN4_STRATA_COMING_NOTE, QWEN4_LOOP_READY, qwen4LoopReady, qwen4LoopSource, qwen4BuildOfConfig, qwen4LoopReadyFor, QWEN4_LOOP_COMING_LABEL, qwen4ModelArg, QWEN4_GGUF_BUILD, QWEN4_GGUF_TITLE, QWEN4_ALL_BUILDS, isQwen4GgufBuild,
} from '../server/qwen4.mjs';
import { isLing32, ling32EffortWord } from '../server/ling32.mjs';
import { isNativeStrata, isNativeStrataFamily, nativeStrataVisionShard, withoutNativeStrataVision } from '../server/native-strata.mjs';
import { runtimeVision, markPictures } from '../server/native-vision.mjs';
import { checkRunConfig } from '../server/run-config-check.mjs';
import { looksLikeStrataModelId, sameModelName } from '../server/model-ids.mjs';
import { buildProfile, QWEN4_LOCAL_EFFORTS, LOCAL_EFFORTS, LING32_LOCAL_EFFORTS, effortOf } from '../server/agent/profile.mjs';

const root = join(import.meta.dirname, '..');
const bundle = async entry => {
  const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: root, loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json', '.svg': 'dataurl' } });
  const tmp = mkdtempSync(join(tmpdir(), 'strata-qwen4-test-'));
  try { writeFileSync(join(tmp, 'mod.mjs'), out.outputFiles[0].text); return await import(pathToFileURL(join(tmp, 'mod.mjs')).href); } finally { rmSync(tmp, { recursive: true, force: true }); }
};
const src = path => readFileSync(join(root, path), 'utf8');
const problems = cfg => checkRunConfig(JSON.stringify(cfg)).issues.filter(i => i.level === 'error' || i.level === 'warning');
const problemsOf = problems;
const py = name => readFileSync(join(root, '..', '..', 'terminal', 'strata_control', name), 'utf8');

// what terminal/setup.py writes for a Qwen4 model (arch qwen4exp_q4_lite, the model by --native, the picture reader by --vision FILE, the sidecar by qwen4_mtp, effort off)
const q4Cfg = { exe: 'component:strata-q4-lite', arch: QWEN4_ARCH, tokenizer: 'tok', model_name: 'qwen4-35b-a3b-compact', port: 8080, effort: 'off', qwen4_mtp: '/m/Qwen4-35B-A3B-MTP.strata',
  args: ['--native', '/m/Qwen4-35B-A3B-Compact.strata', '--ple-gguf', '/m/Qwen4-35B-A3B-PLE-Q4.gguf', '--ctx', '131072', '--vision', '/m/Qwen4-35B-A3B-Vision.strata'] };

test('Qwen4 is a native strata program next to Hy4-Flash, Inkling-2-Mini and Ling, and nothing else is', () => {
  assert.equal(QWEN4_FAMILY, 'qwen4-35b-a3b');
  assert.equal(QWEN4_COMPONENT, 'strata-q4-lite');
  assert.equal(isQwen4(q4Cfg), true);
  assert.equal(isQwen4({ exe: 'C:\\x\\shapes\\q4_lite\\strata-q4-lite.exe' }), true);
  assert.equal(isQwen4({ arch: 'qwen4exp', exe: 'component:strata-engine' }), false);
  assert.equal(isQwen4({ arch: 'ling32' }), false);
  assert.equal(isLing32(q4Cfg), false);
  assert.equal(isQwen4Family('qwen4-35b-a3b'), true);
  assert.equal(isQwen4Family('ling-3.2-air'), false);
  assert.equal(isNativeStrata(q4Cfg), true);
  for (const cfg of [{ arch: 'qwen4exp' }, {}, null, undefined, { arch: 'qwen3_6' }]) assert.equal(isNativeStrata(cfg), false);
  for (const family of ['hy4-flash', 'inkling-2-mini', 'ling-3.2-air', 'qwen4-35b-a3b']) assert.equal(isNativeStrataFamily(family), true);
  for (const family of ['qwen', 'gyro', 'qwen3.6', undefined]) assert.equal(isNativeStrataFamily(family), false);
  assert.deepEqual(QWEN4_MODELS, ['Compact', 'Balanced', 'Ultra']);
  assert.equal(isQwen4Instance({ arch: QWEN4_ARCH }), true);
  assert.equal(isQwen4Instance({ model: 'qwen4-35b-a3b-ultra' }), true);
  assert.equal(isQwen4Instance({ apiModelId: 'qwen4-35b-a3b-compact--2' }), true);
  assert.equal(isQwen4Instance({ model: 'ling-3.2-air-sq-96', arch: 'ling32' }), false);
  assert.equal(looksLikeStrataModelId('qwen4-35b-a3b-ultra'), true);
  assert.equal(sameModelName('qwen4-35b-a3b-ultra', 'ultra'), true);
});

test('the Python side and the screens agree: builds, fit table, effort levels, Loop words', async () => {
  const fit = py('qwen4_fit.py'), family = py('qwen4_family.py');
  const table = /VRAM_BUILDS = \{([^}]*)\}/.exec(fit)[1];
  const python = Object.fromEntries([...table.matchAll(/"(\w+)":\s*([\d.]+)/g)].map(m => [m[1], Number(m[2])]));
  const { QWEN4_FIT, QWEN4_BUILDS, qwen4BuildForVram, QWEN4_EFFORT_CHOICES, QWEN4_GGUF_BUILD: screenGguf, QWEN4_GGUF_TITLE: screenTitle } = await bundle('./src/lib/qwen4');
  assert.equal(screenGguf, QWEN4_GGUF_BUILD);
  assert.equal(screenTitle, QWEN4_GGUF_TITLE);
  assert.deepEqual(QWEN4_FIT.vramBuilds, python, 'the one table of the build rule is qwen4_fit.VRAM_BUILDS');
  assert.deepEqual([...QWEN4_BUILDS], QWEN4_MODELS);
  assert.deepEqual(Object.keys(python), QWEN4_MODELS);
  const efforts = /EFFORTS = \(([^)]*)\)/.exec(family)[1].match(/"(\w+)"/g).map(s => s.replaceAll('"', ''));
  assert.deepEqual(QWEN4_EFFORTS.map(e => e.id), efforts, 'qwen4_family.EFFORTS');
  assert.deepEqual(QWEN4_EFFORT_CHOICES.map(c => c.value), efforts);
  const words = Object.fromEntries([...(/EFFORT_WORDS = \{([^}]*)\}/.exec(family)[1]).matchAll(/"(\w+)":\s*"([^"]+)"/g)].map(m => [m[1], m[2]]));
  assert.deepEqual(Object.fromEntries(QWEN4_EFFORTS.map(e => [e.id, e.label])), words, 'qwen4_family.EFFORT_WORDS');
  assert.equal(/DEFAULT_EFFORT = "(\w+)"/.exec(family)[1], QWEN4_DEFAULT_EFFORT);
  assert.equal(/EFFORT_CONFIG_KEY = "(\w+)"/.exec(family)[1], 'effort');
  assert.equal(/LOOP_CONFIG_KEY = "(\w+)"/.exec(family)[1], QWEN4_LOOP_KEY);
  assert.equal(/LOOP_FILE = "([^"]+)"/.exec(family)[1], QWEN4_LOOP_FILE);
  assert.equal(/LOOP_STEPS = (\d+)/.exec(family)[1], String(QWEN4_LOOP_STEPS));
  assert.equal(/ENGINE_FILE_FLAGS = \{[^}]*"loop": "([^"]+)"/.exec(family)[1], QWEN4_LOOP_FLAGS.file);
  assert.equal(/ENGINE_LOOP_STEPS_FLAG = "([^"]+)"/.exec(family)[1], QWEN4_LOOP_FLAGS.steps);
  assert.equal(/ENGINE_LOOP_CODA_FLAG = "([^"]+)"/.exec(family)[1], QWEN4_LOOP_FLAGS.coda);
  assert.equal(/ENGINE_LOOP_DIRECT_FLAG = "([^"]+)"/.exec(family)[1], QWEN4_LOOP_FLAGS.direct);
  assert.deepEqual(Object.values(QWEN4_LOOP_FLAGS), ['--loop-adapter', '--loop-passes', '--loop-coda', '--loop-direct-t1']);
  assert.equal(/MTP_CONFIG_KEY = "(\w+)"/.exec(family)[1], 'qwen4_mtp');
  assert.equal(/MTP_MODE_KEY = "(\w+)"/.exec(family)[1], 'qwen4_mtp_mode');
  assert.equal(/GGUF_BUILD = "([\w-]+)"/.exec(family)[1], QWEN4_GGUF_BUILD, 'the fourth build');
  assert.equal(/GGUF_TITLE = "([^"]+)"/.exec(family)[1], QWEN4_GGUF_TITLE);
  assert.match(family, /LOOP_HELP = LOOP_WORDS\s*$/m, 'the Loop help line is the one sentence of the info popover');
  assert.equal(/LOOP_WORDS = "([^"]+)"/.exec(family)[1], 'Looped transformer loops over each word twice. Performance will be slower but the quality of response will be higher with much less thinking.');
  assert.equal(/ARCH = "(\w+)"/.exec(family)[1], QWEN4_ARCH);
  assert.equal(/COMPONENT = "([\w-]+)"/.exec(family)[1], QWEN4_COMPONENT);
  // the rule: Compact for 12 to 16 GB, Balanced for 24 GB, Ultra for 32 GB and more
  for (const [vram, build] of [[0, 'Compact'], [null, 'Compact'], [12, 'Compact'], [16, 'Compact'], [23.9, 'Balanced'], [24, 'Balanced'], [31.5, 'Ultra'], [32, 'Ultra'], [96, 'Ultra']]) assert.equal(qwen4BuildForVram(vram), build, `${vram} GB`);
});

test('the picture reader of a Qwen4 start is --vision FILE', () => {
  assert.equal(qwen4VisionShard(q4Cfg), '/m/Qwen4-35B-A3B-Vision.strata');
  assert.equal(qwen4VisionShard({ ...q4Cfg, args: ['--native', 'm.strata'] }), null);
  assert.equal(qwen4VisionShard({ arch: 'ling32', args: ['--vision', 'x'] }), null);
  assert.deepEqual(withoutQwen4Vision(q4Cfg.args), ['--native', '/m/Qwen4-35B-A3B-Compact.strata', '--ple-gguf', '/m/Qwen4-35B-A3B-PLE-Q4.gguf', '--ctx', '131072']);
  assert.deepEqual(withoutQwen4Vision(['--ctx', '1', '--vision', '/m/V.strata', '--vision-device', 'cpu', '--vision-max-pixels', '1000000', '--x']), ['--ctx', '1', '--x']);
  assert.equal(nativeStrataVisionShard(q4Cfg), '/m/Qwen4-35B-A3B-Vision.strata');
  assert.deepEqual(withoutNativeStrataVision(q4Cfg, q4Cfg.args), withoutQwen4Vision(q4Cfg.args), 'pictures off drops the shard');
  assert.equal(runtimeVision(q4Cfg, 'yes'), undefined);
  assert.equal(runtimeVision({ ...q4Cfg, args: ['--native', 'm'] }, 'yes'), undefined, 'pictures asked for without a picture file never refuse a Qwen4 load (the Load fetches the file, Control drops the flag where the engine reads none)');
  assert.equal(runtimeVision({ ...q4Cfg, args: ['--native', 'm'] }, 'no'), undefined);
});

test('the catalog marks Qwen4 pictures ready only when the engine says it reads them (images=1)', () => {
  const sizes = engine_images => [{ id: 'qwen4-35b-a3b-compact', images: true, qwen4: { engine_images } }];
  const mark = engine_images => markPictures({ families: [{ family: 'qwen4-35b-a3b', images: true, sizes: sizes(engine_images) }, { family: 'qwen', images: true, sizes: [{ id: 'x', images: true }] }] }, false);
  assert.equal(mark(true).families[0].sizes[0].images, true);
  assert.equal(mark(undefined).families[0].sizes[0].images, true, 'no word from the catalog: the family default, built in');
  const off = mark(false);
  assert.equal(off.families[0].sizes[0].images, false);
  assert.equal(off.families[0].sizes[0].imagesCapable, true, 'the size is still picture capable: the engine is what is missing');
  assert.equal(off.families[1].sizes[0].images, false, 'the Qwen engines keep their own rule');
});

test('AMD (0.2.33 one engine): Read pictures for a .strata tier only where it runs on the main strata', () => {
  const row = (main_route, engine_images = true) => ({ id: 'qwen4-35b-a3b-ultra', model: 'Ultra', images: true, qwen4: { backend: 'hip', engine_images, ...(main_route === undefined ? {} : { main_route }) } });
  const mark = (...a) => markPictures({ families: [{ family: 'qwen4-35b-a3b', images: true, sizes: [row(...a)] }] }, false).families[0].sizes[0].images;
  assert.equal(mark(true), true, 'an AMD tier on the main route reads pictures (no start-time reserve)');
  assert.equal(mark(false), false, 'still on strata-q4-lite (a card of no gated class, STRATA_QWEN4_ON_MAIN=0): the reserve rule stays');
  assert.equal(mark(undefined), false, 'a Control that does not say: as before');
  assert.equal(mark(true, false), false, 'the engine has no reader: never');
  const cuda = markPictures({ families: [{ family: 'qwen4-35b-a3b', images: true, sizes: [{ ...row(false), qwen4: { backend: 'cuda', engine_images: true, main_route: false } }] }] }, false).families[0].sizes[0].images;
  assert.equal(cuda, true, 'NVIDIA unchanged');
  const moved = { model_name: 'qwen4-35b-a3b-ultra', backend: 'hip', args: ['--pack', '/m/main/ultra/pack', '--native', '/m/main/ultra/Ultra.gguf', '--native-dense-gguf', '/m/main/ultra/Ultra.gguf', '--vision'] };
  const q4lite = { model_name: 'qwen4-35b-a3b-ultra', backend: 'hip', args: ['--model', '/m/Qwen4-35B-A3B-Ultra.strata', '--vision', '/m/Qwen4-35B-A3B-Vision.strata'] };
  assert.equal(qwen4MainRouteConfig(moved), true);
  assert.equal(qwen4MainRouteConfig(q4lite), false);
  assert.equal(qwen4VisionReadyFor(moved, undefined, true), true, 'the moved run config keeps --vision at Load');
  assert.equal(qwen4VisionReadyFor(moved, undefined, false), false, 'Control says the engine reads none: off');
  assert.equal(qwen4VisionReadyFor(q4lite, undefined, true), false, 'on strata-q4-lite the hip reserve rule stays');
  assert.equal(qwen4VisionReadyFor({ ...moved, model_name: 'qwen4-35b-a3b-ud-q4_k_xl' }, undefined, true), true, 'the GGUF builds: unchanged');
});

test('Qwen4 has four effort levels and they are never collapsed', () => {
  assert.deepEqual(QWEN4_EFFORTS.map(e => e.id), ['off', 'low', 'high', 'xhigh']);
  assert.deepEqual([...QWEN4_EFFORT_MENU], ['Off', 'Low', 'High', 'X-High']);
  assert.equal(QWEN4_DEFAULT_EFFORT, 'high', 'the model\'s own default (the template defaults to high)');
  for (const [word, level] of [['off', 'off'], ['Off', 'off'], ['none', 'off'], [false, 'off'], [undefined, 'high'], ['', 'high'], ['low', 'low'], ['Low', 'low'], ['minimal', 'low'], ['high', 'high'], ['High', 'high'], ['medium', 'high'],
    ['xhigh', 'xhigh'], ['X-High', 'xhigh'], ['x high', 'xhigh'], ['max', 'xhigh'], ['nonsense', 'high']]) assert.equal(qwen4EffortWord(word), level, String(word));
  // exactly these four words go on the wire: medium and max make the chat template raise
  for (const word of ['Off', 'Low', 'Medium', 'High', 'Max', 'X-High', 'xhigh', 'minimal', 'nonsense', undefined]) assert.ok(['off', 'low', 'high', 'xhigh'].includes(qwen4EffortWord(word)), String(word));
  assert.deepEqual(new Set(QWEN4_EFFORT_MENU.map(qwen4EffortWord)).size, 4, 'the four menu words reach four different request words');
  // Ling still collapses (its model has no levels); Qwen4 must not
  assert.equal(ling32EffortWord('low'), 'high');
  assert.notEqual(qwen4EffortWord('low'), ling32EffortWord('low'));
  // the saved run config: the key "effort", off when absent
  assert.equal(qwen4EffortChoice({ effort: 'xhigh' }), 'xhigh');
  assert.equal(qwen4EffortChoice({}), 'high', 'nothing saved: the model\'s own default');
  assert.equal(qwen4EffortChoice(q4Cfg), 'off', 'what setup wrote');
  assert.equal(qwen4EffortChoice({ effort: 'off' }), 'off');
  // the coding assistant's levels: off sends none, low / high / xhigh go through as they are; the other models' tables are untouched
  assert.deepEqual(QWEN4_LOCAL_EFFORTS, { off: null, low: 'low', medium: 'high', high: 'high', max: 'xhigh' });
  assert.equal(QWEN4_LOCAL_EFFORTS[effortOf('X-High')], 'xhigh');
  assert.equal(QWEN4_LOCAL_EFFORTS[effortOf('High')], 'high');
  assert.equal(QWEN4_LOCAL_EFFORTS[effortOf('Low')], 'low');
  assert.equal(QWEN4_LOCAL_EFFORTS[effortOf('Off')], null);
  assert.deepEqual(LOCAL_EFFORTS, { off: null, low: 'low', medium: 'medium', high: 'high', max: 'high' });
  assert.deepEqual(LING32_LOCAL_EFFORTS, { off: null, low: 'high', medium: 'high', high: 'high', max: 'high' });
  assert.equal(effortOf('xhigh'), 'max');
});

test('the effort reaches the request: the chat sends the level word, the menu has four words, the default is High', async () => {
  assert.deepEqual(['Off', 'Low', 'Medium', 'X-High'].map(level => effortWord({ arch: QWEN4_ARCH }, level)), ['off', 'low', 'high', 'xhigh'], 'the direct chat sends the word of this family');
  for (const model of [{ arch: 'qwen4exp_q4_lite', modelId: 'renamed' }, { modelId: 'qwen4-35b-a3b-k' }]) {
    const { patch } = buildProfile({ local: [{ id: 'a', baseUrl: 'http://127.0.0.1:9/v1', context: 32768, ...model }] });
    assert.deepEqual(JSON.parse(patch.slice(patch.indexOf('\n'))).find(e => e.id === 'llm-pi-ai').config.providers['strata-local'].models[0].reasoningEfforts, QWEN4_LOCAL_EFFORTS);
  }
  assert.match(src('server/agent/agent-bridge.mjs'), /\[\/\^qwen4-35b-a3b\/i, 'qwen4exp_q4_lite', 'High'\]/, 'the assistant: default level High');
  assert.equal(effortOf('High'), 'high');
  const composer = src('src/components/ComposerControls.tsx');
  assert.match(composer, /isQwen4Active \? qwen4Efforts : efforts/);
  assert.match(composer, /isQwen4Active \? QWEN4_DEFAULT_EFFORT_MENU : isHy4Active/);
  assert.match(src('src/lib/store.ts'), /is\('qwen4exp_q4_lite',\/\^qwen4-35b-a3b\/i\)\?'High':is\('inkling2_loop'/);
  const screens = await bundle('./src/lib/qwen4');
  assert.equal(screens.QWEN4_DEFAULT_EFFORT_MENU, 'High');
  assert.ok(screens.QWEN4_EFFORT_MENU.includes(screens.QWEN4_DEFAULT_EFFORT_MENU));
  assert.deepEqual(problems({ ...q4Cfg, effort: 'xhigh' }), [], 'xhigh is a valid saved effort');
  assert.ok(problems({ ...q4Cfg, effort: 'extreme' }).some(i => i.key === 'effort' && i.level === 'error'));
});

test('the host installs and loads Qwen4 like the other native programs', () => {
  const control = src('server/native-control.mjs');
  assert.match(control, /&&!isQwen4Family\(args\.family\)&&packaged&&typeof control\.update/, 'the install job runs no Qwen engine step: setup fetches the shape engine itself');
  assert.match(control, /isQwen4\(config\)\?QWEN4_READY_S:300/);
  assert.ok(QWEN4_READY_S >= 300);
  assert.equal(control.split('...drainOf(instance)').length, 3, 'a start and a restart pass the drain');
  assert.match(control, /isQwen4\(cfg\)\?QWEN4_ARCH:\(companionEngine\(cfg\)\?\.arch\?\?cfg\.arch\?\?null\)/, 'the instance says arch qwen4exp_q4_lite');
  assert.match(control, /:isQwen4\(config\)\?'qwen4-35b-a3b':/, 'a missing picture reader is fetched for Qwen4');
  assert.match(control, /!isLing32\(cfg\)&&!isQwen4\(cfg\)\?chooseParallel/, 'one slot, no Flash-Next parallel rule');
  assert.match(control, /isQwen4Family\(args\.family\)\|\|\(args\.family==='hy4-flash'/, 'no Qwen draft pack is planned for it');
  assert.match(control, /\[QWEN4_ARCH\]:QWEN4_DRAIN_S/);
  assert.match(control, /if\(cfg\.mtp===false\)delete cfg\[QWEN4_MTP_KEY\]/, 'Draft layer off leaves the sidecar out of the start');
  assert.match(src('server/native-resources.mjs'), /isNativeStrata\(config\)\)return \{args/, 'no resource profile rewrites its arguments');
  assert.match(src('server/native-settings.mjs'), /arch==='qwen4exp_q4_lite'\)return false/, 'the Qwen environment switches do not apply');
  assert.match(src('server/agent/llm-shape.mjs'), /qwen4-35b-a3b\)\/i\.test\(String\(out\.model/);
  assert.match(src('src/components/EngineWarning.tsx'), /!shapeEngineUsable\(native, family\)/);
  assert.match(src('src/lib/model-pick.ts'), /'qwen4-35b-a3b': 'q4_lite'/, 'its shape engine counts as installed');
});

test('the Models page lists Qwen4 as a group of its own, three builds in order, no K/V choice and the native-program rules', async () => {
  const { nativeCatalogModels, catalogVersionLabel, hasKvChoice, isNativeStrataFamily: groupIsNative, PICTURE_FETCH_FAMILIES } = await bundle('./src/lib/native-catalog');
  const make = model => ({ id: `qwen4-35b-a3b-${model.toLowerCase()}`, model, about: '', download_gb: 25, ram_needed_gb: 16, experts_gb: 10, on_this_pc: null, installed: false, images: true });
  const families = [{ family: 'qwen', title: 'Qwen3.8-Flash-Next', about: '', experimental: false, images: true, sizes: [] },
    { family: 'qwen4-35b-a3b', title: 'Qwen Qwen4-35B-A3B', about: '', experimental: false, images: true, sizes: [make('Ultra'), make('Compact'), make('Balanced')] }];
  const groups = nativeCatalogModels(families);
  const group = groups.find(g => g.family === 'qwen4-35b-a3b');
  assert.equal(group.title, 'Qwen Qwen4-35B-A3B');
  assert.deepEqual(group.sizes.map(s => s.model), ['Compact', 'Balanced', 'Ultra']);
  assert.equal(group.sizes[0].sourceFamily, 'qwen4-35b-a3b');
  assert.deepEqual(group.sizes.map(s => catalogVersionLabel(s)), ['Compact', 'Balanced', 'Ultra']);
  assert.deepEqual(groups.slice(0, 2).map(g => g.family), ['qwen3.8', 'qwen3.6'], 'the existing groups keep their places');
  assert.equal(hasKvChoice('qwen4-35b-a3b'), false);
  assert.equal(hasKvChoice('qwen3.8'), true);
  assert.equal(groupIsNative('qwen4-35b-a3b') && groupIsNative('ling-3.2-air') && groupIsNative('hy4-flash') && groupIsNative('inkling-2-mini'), true);
  assert.ok(PICTURE_FETCH_FAMILIES.includes('qwen4-35b-a3b'), 'Load fetches a missing picture reader by itself');
  assert.ok(PICTURE_FETCH_FAMILIES.includes('ling-3.2-air') && PICTURE_FETCH_FAMILIES.includes('qwen'), 'the others stay');
});

test('the fit verdict follows the catalog: only "short" reads from the SSD', async () => {
  const { versionFit } = await bundle('./src/lib/native-fit');
  const hw = { ram_gb: 64, vram_gb: 24, gpus: [{ index: 0, name: 'x', vram_gb: 24, usable: true, vendor: 'nvidia' }] };
  const v = mode => ({ ram_needed_gb: 16, memory_gb: 23, fit_gb: 23, experts_gb: 10, qwen4: { mode } });
  assert.equal(versionFit(v('short'), hw), 'ssd');
  for (const mode of ['resident', 'hybrid', 'unified']) assert.equal(versionFit(v(mode), hw), 'fits', mode);
});

test('the Draft layer choice (MTP): off is the switch false, on forces the sidecar, auto leaves it to the engine', () => {
  assert.equal(qwen4MtpChoice({ mtp: false }), 'off');
  assert.equal(qwen4MtpChoice({ mtp: false, qwen4_mtp_mode: 'on' }), 'off');
  assert.equal(qwen4MtpChoice({ mtp: true }), 'on');
  assert.equal(qwen4MtpChoice({ qwen4_mtp_mode: 'on' }), 'on');
  assert.equal(qwen4MtpChoice({ qwen4_mtp_mode: 'auto' }), 'auto');
  assert.equal(qwen4MtpChoice({}), 'auto');
  assert.deepEqual(qwen4MtpPatch('off'), { mtp: false });
  assert.deepEqual(qwen4MtpPatch('on'), { mtp: true, qwen4_mtp_mode: 'on' });
  assert.deepEqual(qwen4MtpPatch('auto'), { mtp: null, qwen4_mtp_mode: null });
  for (const word of ['auto', 'on', 'off']) assert.equal(qwen4MtpChoice(Object.fromEntries(Object.entries(qwen4MtpPatch(word)).filter(([, v]) => v !== null))), word);
  const natives = src('server/native-settings.mjs');
  assert.match(natives, /id:'q4_mtp',label:'Draft layer \(MTP\)',group:'Serving',type:'enum',choices:\['auto','on','off'\]/);
  assert.match(src('server/native-control.mjs'), /qwen4MtpPatch\(value\?\?'auto'\)/, 'the settings save turns the choice into the run config words');
  assert.match(src('server/native-control.mjs'), /values\.q4_mtp=qwen4MtpChoice\(config\)/);
});

test('Loop (2 steps) is off by default and is the key plus the two flags, or neither', () => {
  assert.equal(qwen4LoopChoice(q4Cfg), 'off');
  assert.equal(qwen4LoopChoice({}), 'off');
  const on = qwen4WithLoop(q4Cfg, 'on', '/m/Qwen4-35B-A3B-Loop.safetensors', true);       // the engine supports Loop: the switch's on behaviour
  assert.equal(on[QWEN4_LOOP_KEY], '/m/Qwen4-35B-A3B-Loop.safetensors');
  assert.equal(qwen4LoopChoice(on), 'on');
  assert.deepEqual(on.args.slice(-4), ['--loop-adapter', '/m/Qwen4-35B-A3B-Loop.safetensors', '--loop-passes', '2'], 'Q4-LOOP\'s flags for the standalone strata-q4-lite (Compact): the two flags only, the engine picks the coda');
  assert.ok(!on.args.includes('--loop-direct-t1') && !on.args.includes('--loop-coda'), 'neither the coda nor the direct flag go to strata-q4-lite (the server itself sends loop_passes=1 for thinking off)');
  assert.deepEqual(on.user_args, ['--loop-adapter', '/m/Qwen4-35B-A3B-Loop.safetensors', '--loop-passes', '2'], 'a later setup run keeps it');
  assert.deepEqual(qwen4LoopArgs(['--ctx', '1'], '/x', '/m/Qwen4-35B-A3B-Compact.strata'), ['--ctx', '1', '--loop-adapter', '/x', '--loop-passes', '2']);
  assert.deepEqual(qwen4LoopArgs(['--ctx', '1'], '/x', '/m/trunk40.gguf'), ['--ctx', '1', '--loop-adapter', '/x', '--loop-passes', '2', '--loop-coda', 'universal'], 'the GGUF build keeps the coda, never the direct flag (no engine takes it)');
  assert.deepEqual(qwen4LoopArgs(['--ctx', '1', '--loop-adapter', '/old', '--loop-passes', '4', '--loop-coda', 'compact', '--loop-direct-t1'], '/x', '/m/Qwen4-35B-A3B-Ultra.strata'), ['--ctx', '1', '--loop-adapter', '/x', '--loop-passes', '2']);
  for (const m of ['/m/Qwen4-35B-A3B-Balanced.strata', '/m/Qwen4-35B-A3B-Ultra.strata', '/m/trunk40.gguf', null]) assert.equal(qwen4LoopCoda(m), 'universal', String(m));
  assert.equal(qwen4LoopCoda('C:\\m\\Qwen4-35B-A3B-Compact.strata'), 'compact');
  assert.deepEqual(qwen4LoopArgs(['--ctx', '1'], '/x', '/m/Qwen4-35B-A3B-Compact.strata', 'metal'), ['--ctx', '1', '--loop-adapter', '/x', '--loop-passes', '2', '--loop-coda', 'compact'], 'a Mac tier: the qwen4exp `strata` spelling with the tier coda');
  assert.deepEqual(qwen4LoopArgs(['--ctx', '1'], '/x', '/m/Qwen4-35B-A3B-Ultra.strata', 'metal'), ['--ctx', '1', '--loop-adapter', '/x', '--loop-passes', '2', '--loop-coda', 'universal']);
  assert.deepEqual(qwen4LoopArgs(['--ctx', '1'], '/x', '/m/Qwen4-35B-A3B-Compact.strata', 'hip'), ['--ctx', '1', '--loop-adapter', '/x', '--loop-passes', '2'], 'the standalone host on AMD: the two flags');
  assert.deepEqual(qwen4LoopArgs(['--ctx', '1'], null), ['--ctx', '1'], 'off passes nothing');
  const off = qwen4WithLoop(on, 'off', null);
  assert.equal(QWEN4_LOOP_KEY in off, false);
  assert.equal('user_args' in off, false);
  assert.deepEqual(off.args, q4Cfg.args, 'off is the start as it was');
  assert.deepEqual(withoutQwen4Loop(on.args), q4Cfg.args);
  assert.deepEqual(qwen4WithLoop(q4Cfg, 'off', null).args, q4Cfg.args, 'off on a config that never had it changes nothing');
  assert.equal(qwen4WithLoop(q4Cfg, 'on', null, true)[QWEN4_LOOP_KEY], undefined, 'on without a file is not written');
  assert.equal(qwen4ModelArg(q4Cfg), '/m/Qwen4-35B-A3B-Compact.strata');
  assert.equal(qwen4ModelArg({ args: ['--model', 'm.strata'] }), 'm.strata');
  assert.equal(QWEN4_LOOP_FILE, 'Qwen4-35B-A3B-Loop.safetensors');
  // the checker knows the key and wants a path
  assert.deepEqual(problems(on), []);
  assert.ok(problems({ ...q4Cfg, qwen4_loop: '' }).some(i => i.key === 'qwen4_loop' && i.level === 'error'));
  // the host: the download fetches the file only when Loop is on, only for this family
  const control = src('server/native-control.mjs');
  assert.match(control, /if\(isQwen4Family\(args\.family\)&&args\.loop==='on'&&!custom\)allowed\.push\('loop'\)/);
  assert.match(control, /QWEN4_LOOP_MISSING/);
  assert.match(src('src/components/NativeModels.tsx'), /\.\.\.\(q4LoopReady && q4Loop === 'on' \? \{ loop: 'on' \} : \{\}\)/);
});

test('Loop and the Qwen4 rows are hidden for every other family and for a custom build', async () => {
  const { nativeFieldShown } = await bundle('./src/lib/qwen4');
  const who = (isLing, isQwen4, ownQuant4 = false) => ({ isLing, isQwen4, ownQuant4 });
  const others = [who(false, false), who(true, false), who(false, false, true)];
  for (const w of others) for (const id of ['effort', 'q4_mtp', 'q4_loop']) assert.equal(nativeFieldShown(id, w), false, `${id} for ${JSON.stringify(w)}`);
  assert.equal(nativeFieldShown('effort', who(false, true)), true);
  assert.equal(nativeFieldShown('q4_mtp', who(false, true)), true);
  assert.equal(nativeFieldShown('q4_loop', who(false, true, true)), true, 'Strata\'s own Qwen4 quantization');
  assert.equal(nativeFieldShown('q4_loop', who(false, true, false)), false, 'a custom build');
  // Ling's rows are Ling's; Qwen4 shows neither its thinking default nor its skip
  for (const id of ['thinking', 'ling_mtp', 'ling_skip']) { assert.equal(nativeFieldShown(id, who(true, false)), true, id); assert.equal(nativeFieldShown(id, who(false, true, true)), false, id); assert.equal(nativeFieldShown(id, who(false, false)), false, id); }
  assert.equal(nativeFieldShown('port', who(false, false)), true);
  const settings = src('src/components/NativeSettings.tsx');
  assert.match(settings, /ownField\(f\.id\)/);
  // the lookup is in the catalog with the custom builds merged in (the raw catalog never lists one, so the old check could not see a custom build: #8588)
  assert.match(settings, /const withCustom = nativeCatalogModels\(native\?\.catalog\?\.families \?\? \[\], native\?\.installed\?\.models\)/);
  assert.match(settings, /!withCustom\.some\(f => f\.sizes\.some\(s => s\.id === model && s\.custom\)\)/, 'a custom build never shows Loop');
  const models = src('src/components/NativeModels.tsx');
  assert.match(models, /q4Own = isQ4Selected && !selectedSize\?\.custom/);
  assert.match(models, /q4NoEngine = !!q4 && q4\.engine_exists === false/);
  assert.match(models, /\|\| lingNoEngine \|\| q4NoEngine\} onClick=\{\(\) => void load\(\)\}/);
  assert.match(models, /loopOffered && q4\.engine_exists !== false/);
  const natives = src('server/native-settings.mjs');
  assert.match(natives, /id:'effort',label:'Effort by default',group:'Responses',type:'enum',choices:\['off','low','high','xhigh'\]/);
  assert.match(natives, /id:'q4_loop',label:'Loop \(2 steps\)',group:'Serving',type:'enum',choices:\['off','on'\]/);
  assert.match(natives, /APP_OWNED_FIELDS=\[[^\]]*'q4_mtp','q4_loop'\]/);
  assert.ok(!/tok\/s/.test(models.slice(models.indexOf('function Qwen4Plan'), models.indexOf('function LingPlan'))), 'the app prints no speed figure');
});

test('the run-config checker knows what setup writes for Qwen4 and nothing in it is a warning', () => {
  assert.deepEqual(problems({ ...q4Cfg, qwen4_mtp_mode: 'on', effort: 'high', thinking: 'on', engine_ready_s: 900 }), []);
  assert.ok(problems({ ...q4Cfg, qwen4_mtp_mode: 'sometimes' }).some(i => i.key === 'qwen4_mtp_mode'));
  assert.equal(checkRunConfig(JSON.stringify({ ...q4Cfg, reasoning_effort: 'xhigh' })).ok, true);
  assert.equal(checkRunConfig(JSON.stringify({ ...q4Cfg, reasoning_effort: 'extreme' })).ok, false);
  assert.equal(checkRunConfig(JSON.stringify({ ...q4Cfg, reasoning_effort: 'high' })).ok, true);
});

test('the strings of the Qwen4 panel are in all ten languages with the same placeholders and no speed figure', () => {
  const dir = join(root, 'src', 'locales');
  const langs = ['en', 'de', 'fr', 'es', 'ru', 'pt', 'zh', 'ja', 'ko', 'he'];
  const catalogs = Object.fromEntries(langs.map(l => [l, JSON.parse(readFileSync(join(dir, `gtui-${l}.json`), 'utf8'))]));
  const keys = ['q413', 'q417', 'q418', 'q419', 'q421', 'q423', 'q424', 'q425', 'q426', 'q433', 'q440'];      // the strings still in the catalogs (0.2.26.1 removed the Models-page paragraphs' strings)
  for (const l of langs) for (const k of keys) assert.ok(typeof catalogs[l][k] === 'string' && catalogs[l][k].length > 0, `${l} ${k}`);
  const slots = s => (s.match(/\{\d+\}/g) ?? []).sort().join();
  for (const l of langs) for (const k of keys) assert.equal(slots(catalogs[l][k]), slots(catalogs.en[k]), `${l} ${k} placeholders`);
  for (const k of keys) assert.ok(!/tok\/s|tokens? per second/i.test(catalogs.en[k]), `${k} has no speed figure`);
  // 0.2.26.1: the panel's paragraphs are gone from the Models page; the strings stay in the catalogs
  // the four effort words reach every language: X-High is a string of its own, Low / High / Off are the app's existing words
  assert.equal(catalogs.en.q419, 'X-High');
  for (const l of langs.filter(l => l !== 'en')) assert.notEqual(catalogs[l].q419, '', `${l} X-High`);
});

test('Unsloth UD-Q4_K_XL (the default GGUF pick) sits after the three, is never the recommendation and keeps the same settings', async () => {
  assert.equal(QWEN4_GGUF_BUILD, 'UD-Q4_K_XL');
  assert.deepEqual(QWEN4_ALL_BUILDS, ['Compact', 'Balanced', 'Ultra', 'UD-Q4_K_XL', 'UD-IQ4_XS', 'UD-IQ3_XXS', 'UD-Q5_K_XL', 'UD-Q6_K_XL', 'UD-Q8_K_XL', 'UD-Q4_K_M', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-Q2_K_XL', 'GSQ-RCO-IQ3_XXS', 'GSQ-RCO-IQ3_S', 'GSQ-RCO-IQ3_XXS-abliterated', 'GSQ-RCO-IQ2_S-abliterated', 'UkisAI-GSQ-RCO-IQ2_S', 'UkisAI-GSQ-RCO-Q2_K_XL', 'UkisAI-GSQ-RCO-IQ3_XXS', 'UkisAI-GSQ-RCO-IQ3_S', 'GSQ-RCO-Q3_K_XXS', 'GSQ-RCO-Q3_K', 'GSQ-RCO-Q3_K_XL', 'GSQ-RCO-Q4_K_S', 'AD-Uncensored-IQ2_XXS', 'AD-Uncensored-IQ2_XS', 'AD-Uncensored-IQ3_S', 'AD-Uncensored-IQ4_XS', 'AD-Uncensored-Q4_K_M', 'AD-Uncensored-Q5_K_M', 'AD-Uncensored-Q6_K', 'AD-Uncensored-Q8_0', 'GSQ-RCO-Q4_K_S-abliterated']);
  assert.deepEqual(QWEN4_MODELS, ['Compact', 'Balanced', 'Ultra'], 'the three of Strata\'s own quantization are unchanged');
  for (const name of ['UD-Q4_K_XL', 'ud-q4_k_xl', 'qwen4-35b-a3b-ud-q4_k_xl']) assert.equal(isQwen4GgufBuild(name), true, name);
  for (const name of ['Ultra', 'compact', '', null, 'ud-q4_k_xl-x']) assert.equal(isQwen4GgufBuild(name), false, String(name));
  assert.equal(looksLikeStrataModelId('qwen4-35b-a3b-ud-q4_k_xl'), true);
  assert.equal(sameModelName('qwen4-35b-a3b-ud-q4_k_xl', 'ud-q4_k_xl'), true);
  const { nativeCatalogModels, catalogVersionLabel } = await bundle('./src/lib/native-catalog');
  const make = (model, extra = {}) => ({ id: `qwen4-35b-a3b-${model.toLowerCase()}`, model, about: '', download_gb: 25, ram_needed_gb: 16, experts_gb: 10, on_this_pc: null, installed: false, images: true, ...extra });
  const families = [{ family: 'qwen4-35b-a3b', title: 'Qwen Qwen4-35B-A3B', about: '', experimental: false, images: true,
    sizes: [make('UD-Q4_K_XL', { format: 'gguf' }), make('Ultra'), make('Compact'), make('Balanced'), make('Mine', { custom: true, displayName: 'My Qwen4' })] }];
  const group = nativeCatalogModels(families).find(g => g.family === 'qwen4-35b-a3b');
  assert.deepEqual(group.sizes.map(s => s.model), ['Compact', 'Balanced', 'Ultra', 'UD-Q4_K_XL', 'Mine'], 'the three, then the GGUF build, then a person\'s own');
  assert.equal(catalogVersionLabel(group.sizes[3]), 'UD-Q4_K_XL (Unsloth GGUF)');
  assert.equal(group.sizes[3].edition, '', 'not the Hy4-Flash "GGUF · NVIDIA" edition: this one runs on every make');
  assert.equal(catalogVersionLabel(group.sizes[4]), 'My Qwen4');
  // the run config of the GGUF build: the engine's argv names the trunk, the PLE shard, the mmproj reader and the Loop file; the host reads --vision and --loop from it like the other builds
  const gguf = { ...q4Cfg, model_name: 'qwen4-35b-a3b-ud-q4_k_xl', qwen4_mtp: '/m/mtp-rt',
    args: ['--native', '/m/trunk40.gguf', '--native-dense-gguf', '/m/trunk40.gguf', '--ple-gguf', '/m/shard2.gguf', '--vision', '/m/mmproj-BF16.gguf', '--mtp', '/m/mtp-rt', '--spec', '4'] };
  assert.equal(isQwen4(gguf), true);
  assert.equal(qwen4VisionShard(gguf), '/m/mmproj-BF16.gguf', 'its picture reader is the mmproj, not Vision.strata');
  assert.deepEqual(withoutQwen4Vision(gguf.args), ['--native', '/m/trunk40.gguf', '--native-dense-gguf', '/m/trunk40.gguf', '--ple-gguf', '/m/shard2.gguf', '--mtp', '/m/mtp-rt', '--spec', '4']);
  assert.equal(qwen4ModelArg(gguf), '/m/trunk40.gguf');
  const on = qwen4WithLoop(gguf, 'on', '/m/Qwen4-35B-A3B-Loop.safetensors', true);
  assert.deepEqual(on.args.slice(-6), ['--loop-adapter', '/m/Qwen4-35B-A3B-Loop.safetensors', '--loop-passes', '2', '--loop-coda', 'universal'], 'Loop works like the other builds: universal for the GGUF build');
  assert.ok(!on.args.includes('--loop-direct-t1'), 'no engine takes the direct flag: the server bypasses the Loop for Effort Off itself');
  assert.deepEqual(qwen4WithLoop(on, 'off', null).args, gguf.args);
  assert.equal(qwen4EffortChoice({ ...gguf, effort: 'low' }), 'low', 'Effort works like the other builds');
  assert.equal(qwen4MtpChoice(gguf), 'auto');
  assert.deepEqual(problemsOf(gguf), []);
  // the fit: its own memory mode like the others, and the panel says what it is
  const { versionFit } = await bundle('./src/lib/native-fit');
  assert.equal(versionFit({ ram_needed_gb: 16, memory_gb: 31, fit_gb: 31, experts_gb: 10, qwen4: { mode: 'short' } }, { ram_gb: 16, vram_gb: 8 }), 'ssd');
  const models = src('src/components/NativeModels.tsx');
  assert.ok(!/native-spill-note/.test(src('src/components/NativeModels.tsx').slice(src('src/components/NativeModels.tsx').indexOf('function Qwen4Plan'))), 'no paragraph under a Qwen4 model');
  assert.ok(!/PLE table|IQ4_NL/.test(models.slice(models.indexOf('function Qwen4Plan'))), 'no PLE note under it (shard 2 holds the table)');
  // the Loop popover sentence is in every language (q440), the old Loop descriptions (q414-q416) and every paragraph string of the page are gone
  const dir = join(root, 'src', 'locales');
  const en = JSON.parse(readFileSync(join(dir, 'gtui-en.json'), 'utf8'));
  assert.equal(en.q440, 'Looped transformer loops over each word twice. Performance will be slower but the quality of response will be higher with much less thinking.');
  for (const l of ['de', 'fr', 'es', 'ru', 'pt', 'zh', 'ja', 'ko', 'he']) {
    const c = JSON.parse(readFileSync(join(dir, `gtui-${l}.json`), 'utf8'));
    assert.ok(typeof c.q440 === 'string' && c.q440.length > 20 && c.q440 !== en.q440, `${l} q440 is translated`);
  }
  for (const l of ['en', 'de', 'fr', 'es', 'ru', 'pt', 'zh', 'ja', 'ko', 'he']) {
    const c = JSON.parse(readFileSync(join(dir, `gtui-${l}.json`), 'utf8'));
    for (const k of [...Array.from({ length: 12 }, (_, i) => `q4${String(i + 1).padStart(2, '0')}`), 'q414', 'q415', 'q416', 'q420', 'q422', 'q427', 'q428', 'q429', 'q430', 'q431', 'q432', 'q434', 'q435', 'q436']) assert.ok(!(k in c), `${l} ${k} is gone`);
  }
  assert.ok(!/thinks each word twice|a bit more accurate|40% fewer words/.test(JSON.stringify(en) + src('server/native-settings.mjs') + src('src/components/NativeModels.tsx')), 'the old Loop description is gone everywhere');
  assert.ok(src('server/native-settings.mjs').includes(en.q440), 'the settings hint of Loop is the same sentence');
});

test('Loop (2 steps) is "coming" per model source and backend: one table, the Python, the server and the screens agree, and on writes nothing where it is not ready', async () => {
  const family = py('qwen4_family.py');
  const python = /LOOP_READY = \{([^}]*)\}/.exec(family)[1];
  const table = Object.fromEntries([...python.matchAll(/\("(\w+)", "(\w+)"\):\s*(True|False)/g)].map(m => [`${m[1]}/${m[2]}`, m[3] === 'True']));
  assert.deepEqual(Object.keys(table).sort(), ['gguf/cuda', 'gguf/hip', 'gguf/metal', 'strata/cuda', 'strata/hip', 'strata/metal'], 'qwen4_family.LOOP_READY: two sources, three backends');
  assert.deepEqual({ ...QWEN4_LOOP_READY }, table, 'server/qwen4.mjs mirrors the Python table');
  const qwen4Screen = await bundle('./src/lib/qwen4');
  assert.deepEqual({ ...qwen4Screen.QWEN4_LOOP_READY }, table, 'src/lib/qwen4.ts mirrors it');
  assert.deepEqual(Object.entries(table).filter(([, v]) => v).map(([k]) => k).sort(), ['gguf/cuda', 'gguf/hip', 'gguf/metal', 'strata/cuda', 'strata/hip', 'strata/metal'], 'the GGUF build on CUDA, HIP and Metal and the .strata builds on CUDA, HIP and Metal are ready in this release; every other combination is "coming"');
  assert.equal(QWEN4_LOOP_COMING_LABEL, /LOOP_COMING_LABEL = "([^"]+)"/.exec(family)[1]);
  // the rule, both mirrors: no backend means cuda, an unknown build or backend is false, UD-Q4_K_XL is the gguf source
  const only = { ...table, 'gguf/cuda': true, 'gguf/hip': false, 'gguf/metal': false, 'strata/cuda': false, 'strata/hip': false, 'strata/metal': false };       // the table as it was before the .strata Loop: only gguf / cuda
  for (const ready of [(b, be) => qwen4LoopReady(b, be, only), (b, be) => qwen4Screen.qwen4LoopReady(b, be, only)]) {
    assert.equal(ready('UD-Q4_K_XL'), true);
    assert.equal(ready('UD-Q4_K_XL', 'cuda'), true);
    for (const b of ['Compact', 'Balanced', 'Ultra']) assert.equal(ready(b, 'cuda'), false, b);
    for (const be of ['hip', 'metal', 'sycl']) assert.equal(ready('UD-Q4_K_XL', be), false, be);
    assert.equal(ready('Nope', 'cuda'), false);
    assert.equal(ready(null, 'cuda'), false);
  }
  assert.deepEqual(['UD-Q4_K_XL', 'Compact', 'Ultra'].map(qwen4LoopSource), ['gguf', 'strata', 'strata']);
  assert.equal(qwen4LoopReady('UD-Q4_K_XL', 'cuda'), true, 'the shipped table: gguf / cuda is ready');
  assert.equal(qwen4LoopReady('Compact', 'cuda'), true, 'and the .strata builds on cuda (the standalone host takes the Loop)');
  assert.equal(qwen4LoopReady('Compact', 'hip'), true, 'the standalone host on AMD (runtime evidence: the R9700 only; RDNA2 / RDNA3 / gfx1151 compile-checked)');
  assert.equal(qwen4LoopReady('Compact', 'metal'), true, 'a .strata tier on a Mac runs `strata` with the Loop');
  assert.equal(qwen4LoopReady('UD-Q4_K_XL', 'hip'), true, 'the GGUF build on AMD: the main engine\'s HIP q4_lite build carries the Loop');
  // the build and backend of a saved run config
  assert.equal(qwen4BuildOfConfig({ model_name: 'qwen4-35b-a3b-ud-q4_k_xl' }), 'UD-Q4_K_XL');
  assert.equal(qwen4BuildOfConfig({ model_name: 'qwen4-35b-a3b-ultra' }), 'Ultra');
  assert.equal(qwen4BuildOfConfig({ args: ['--native', '/m/Qwen4-35B-A3B-Balanced.strata'] }), 'Balanced');
  assert.equal(qwen4BuildOfConfig({ args: ['--native', '/m/trunk40.gguf'] }), 'UD-Q4_K_XL');
  assert.equal(qwen4BuildOfConfig({ args: [] }), null);
  assert.equal(qwen4LoopReadyFor({ model_name: 'qwen4-35b-a3b-ud-q4_k_xl' }, only), true);
  assert.equal(qwen4LoopReadyFor({ model_name: 'qwen4-35b-a3b-ud-q4_k_xl', backend: 'hip' }, only), false);
  assert.equal(qwen4LoopReadyFor(q4Cfg, only), false, 'a .strata build on cuda');
  // where it is not ready: on is written as off (no key, no flags), off changes nothing
  const path = '/m/Qwen4-35B-A3B-Loop.safetensors';
  const coming = qwen4WithLoop(q4Cfg, 'on', path, qwen4LoopReadyFor(q4Cfg, only));
  assert.equal(coming[QWEN4_LOOP_KEY], undefined);
  assert.deepEqual(coming.args, q4Cfg.args);
  assert.equal(qwen4LoopChoice(coming), 'off');
  // where it is ready (the table patched for gguf/cuda only): the GGUF build gets the flags, Compact on cuda and the GGUF build on hip still get nothing
  const gguf = { ...q4Cfg, model_name: 'qwen4-35b-a3b-ud-q4_k_xl', args: ['--native', '/m/trunk40.gguf', '--ctx', '1'] };
  const wrote = qwen4WithLoop(gguf, 'on', path, qwen4LoopReadyFor(gguf, only));
  assert.equal(wrote[QWEN4_LOOP_KEY], path);
  assert.equal(wrote.args[wrote.args.indexOf('--loop-coda') + 1], 'universal');
  assert.ok(!wrote.args.includes('--loop-direct-t1'));
  assert.equal(qwen4WithLoop(q4Cfg, 'on', path, qwen4LoopReadyFor(q4Cfg, only))[QWEN4_LOOP_KEY], undefined);
  assert.equal(qwen4WithLoop({ ...gguf, backend: 'hip' }, 'on', path, qwen4LoopReadyFor({ ...gguf, backend: 'hip' }, only))[QWEN4_LOOP_KEY], undefined);
  // a key an earlier version saved is taken out when the choice is written as off
  const saved = qwen4WithLoop(q4Cfg, 'on', path, true);
  assert.equal(qwen4LoopChoice(saved), 'on');
  const stripped = qwen4WithLoop(saved, 'off', null);
  assert.equal(stripped[QWEN4_LOOP_KEY], undefined);
  assert.deepEqual(stripped.args, q4Cfg.args);
  // the screens: disabled select with the coming label per build and backend, nothing sent to Download or Load where it is not ready
  const models = src('src/components/NativeModels.tsx');
  assert.match(models, /q4LoopReady = q4Own && qwen4LoopReady\(selectedSize\?\.model, q4\?\.backend\)/);
  assert.match(models, /loopReady = qwen4LoopReady\(selectedModel, q4\.backend\)/);
  assert.match(models, /disabled=\{disabled \|\| !loopReady\}/);
  assert.match(models, /<span className="native-choice__label">\{tr\("Loop \(2 steps\)"\)\}<LoopInfo\/><\/span>/, 'the label has the info icon');
  assert.match(models, /export const LOOP_INFO = "Looped transformer loops over each word twice\. Performance will be slower but the quality of response will be higher with much less thinking\.";/, 'the popover says exactly this');
  assert.match(src('src/components/VersionMemoryTooltip.tsx'), /role="tooltip"/);
  assert.match(models, /q4LoopReady && q4Loop !== \(installed\?\.q4Loop \?\? 'off'\)/);
  const settings = src('src/components/NativeSettings.tsx');
  assert.match(settings, /q4LoopReady = ownQuant4 && qwen4LoopReady\(q4Size\?\.model, q4Size\?\.qwen4\?\.backend\)/);
  assert.match(settings, /disabled=\{field\.supported === false \|\| !loopReady\}/);
  assert.match(src('server/native-control.mjs'), /qwen4LoopReadyFor\(config\)\?args\.values\?\.q4_loop:/);
  assert.equal(qwen4Screen.nativeFieldShown('q4_loop', { isLing: false, isQwen4: true, ownQuant4: true }), true, 'visible, not hidden');
});

test('a .strata build: the engine takes the draft layer and the Loop, not pictures yet: one table in the Python, the server and the screens, pictures say "coming with the engine"', async () => {
  const family = py('qwen4_family.py');
  const python = /STRATA_BUILD_FLAG_READY = \{([^}]*)\}/.exec(family)[1];
  const table = Object.fromEntries([...python.matchAll(/"(\w+)":\s*(True|False)/g)].map(m => [m[1], m[2] === 'True']));
  const optional = { mtp: table.mtp, vision: table.vision, loop: table.loop, parallel: table.parallel };
  assert.deepEqual({ ...QWEN4_STRATA_READY }, optional, 'server/qwen4.mjs mirrors the Python table');
  const screen = await bundle('./src/lib/qwen4');
  assert.deepEqual({ ...screen.QWEN4_STRATA_READY }, optional, 'src/lib/qwen4.ts mirrors it');
  assert.deepEqual(optional, { mtp: true, vision: false, loop: true, parallel: false }, 'parallel requests are OFF for the released engines (0.1.74 exits 2 on --parallel; the Control turns them on by the installed engine version, qwen4_family.engine_has); the Loop (INT #48) and the draft layer (Q4-CORE #53/#56, `--mtp <MTP.strata> --spec 2`); pictures are not in the engine yet');
  assert.equal(QWEN4_STRATA_COMING_NOTE, /STRATA_COMING_NOTE = "([^"]+)"/.exec(family)[1]);
  for (const ready of [qwen4MtpReady, screen.qwen4MtpReady]) {
    for (const b of ['Compact', 'Balanced', 'Ultra']) assert.equal(ready(b), true, b);
    assert.equal(ready('UD-Q4_K_XL'), true, 'the GGUF build has it');
    assert.equal(ready('Nope'), false);
  }
  for (const ready of [qwen4VisionReady, screen.qwen4VisionReady]) {
    for (const b of ['Compact', 'Balanced', 'Ultra']) assert.equal(ready(b), false, b);
    assert.equal(ready('UD-Q4_K_XL'), true, 'the GGUF build reads pictures');
    assert.equal(ready('Nope'), false);
  }
  // a .strata tier on a Mac runs on `strata` (converted at install): the draft layer and pictures work, Loop is coming: one more table, pinned to the Python
  const metalPython = /STRATA_METAL_READY = \{([^}]*)\}/.exec(family)[1];
  const metalTable = Object.fromEntries([...metalPython.matchAll(/"(\w+)":\s*(True|False)/g)].map(m => [m[1], m[2] === 'True']));
  assert.deepEqual({ ...QWEN4_STRATA_METAL_READY }, metalTable, 'server/qwen4.mjs mirrors the Python Mac table');
  assert.deepEqual({ ...screen.QWEN4_STRATA_METAL_READY }, metalTable, 'src/lib/qwen4.ts mirrors it');
  assert.deepEqual(metalTable, { mtp: true, vision: true, loop: true });
  for (const ready of [qwen4MtpReady, qwen4VisionReady, screen.qwen4MtpReady, screen.qwen4VisionReady]) {
    const mtp = ready === qwen4MtpReady || ready === screen.qwen4MtpReady;          // the draft layer is ready on every backend; pictures only on a Mac for the .strata tiers
    for (const b of ['Compact', 'Balanced', 'Ultra']) {
      assert.equal(ready(b, undefined, 'metal'), true, `${b} on a Mac`);
      assert.equal(ready(b, undefined, 'Metal'), true, 'the backend word is not case sensitive');
      assert.equal(ready(b, undefined, 'cuda'), mtp, `${b} on NVIDIA`);
      assert.equal(ready(b, undefined, 'hip'), mtp);
      assert.equal(ready(b, undefined, undefined), mtp);
    }
    assert.equal(ready('UD-Q4_K_XL', undefined, 'metal'), true);
  }
  assert.equal(qwen4MtpReadyFor({ model_name: 'qwen4-35b-a3b-compact', backend: 'metal' }), true);
  assert.equal(qwen4MtpReadyFor({ model_name: 'qwen4-35b-a3b-compact', backend: 'cuda' }), true);
  assert.equal(qwen4VisionReadyFor({ args: ['--native', '/m/Compact.gguf', '--vision'], model_name: 'qwen4-35b-a3b-balanced', backend: 'metal' }), true);
  const all = { mtp: true, vision: true, loop: true };
  assert.equal(qwen4MtpReady('Compact', all), true);
  assert.equal(screen.qwen4VisionReady('Ultra', all), true);
  assert.equal(qwen4MtpReadyFor({ model_name: 'qwen4-35b-a3b-compact' }), true);
  assert.equal(qwen4MtpReadyFor({ model_name: 'qwen4-35b-a3b-ud-q4_k_xl' }), true);
  assert.equal(qwen4VisionReadyFor({ args: ['--model', '/m/Qwen4-35B-A3B-Ultra.strata'] }), false);
  // the strata Loop spelling is `--loop 2 --loop-file PATH`: the server strips it with the other Loop flags
  assert.deepEqual({ ...QWEN4_STRATA_LOOP_FLAGS }, { passes: '--loop', file: '--loop-file' });
  assert.deepEqual(withoutQwen4Loop(['--model', '/m/Q.strata', '--loop', '2', '--loop-file', '/m/L', '--max-ctx', '8192']), ['--model', '/m/Q.strata', '--max-ctx', '8192']);
  // the server: no key, no flag where the engine takes none; the screens: disabled select, the coming label and sentence, nothing sent to Download
  const control = src('server/native-control.mjs');
  assert.match(control, /isQwen4\(cfg\)&&!qwen4MtpReadyFor\(cfg\)\)\{delete cfg\.q4_mtp;delete cfg\[QWEN4_MTP_KEY\];delete cfg\[QWEN4_MTP_MODE_KEY\];\}/);
  assert.match(control, /isQwen4\(cfg\)&&!qwen4VisionReadyFor\(cfg,undefined,controlPictures\(args\.model\)\)&&Array\.isArray\(cfg\.args\)\)cfg\.args=withoutQwen4Vision\(cfg\.args\)/);   // 0.2.29: the table is the default, Control's word (the catalog row's images) wins
  assert.equal(qwen4VisionReadyFor({ args: ['--model', '/m/Qwen4-35B-A3B-Ultra.strata'], backend: 'cuda' }, undefined, true), true, 'Control says the engine reads pictures: a .strata tier on cuda reads them');
  assert.equal(qwen4VisionReadyFor({ args: ['--model', '/m/Qwen4-35B-A3B-Ultra.strata'], backend: 'hip' }, undefined, true), false, 'hip: the engine reserves card memory for the reader at start (RX 7900 XT: decode 70.3 -> 22.9 tok/s), so the app keeps it off');
  assert.equal(qwen4VisionReadyFor({ args: ['--model', '/m/Qwen4-35B-A3B-Ultra.strata'], backend: 'sycl' }, undefined, true), true, 'Intel Arc: one engine (owner 2026-12-14): the tier runs on the main strata, which reads pictures with the package CPU strata-vision (QWEN4_STRATA_SYCL_READY.vision, qwen4_family.main_route_reads_pictures)');
  assert.equal(qwen4VisionReadyFor({ args: ['--model', '/m/Qwen4-35B-A3B-Ultra.strata'], backend: 'cuda' }, undefined, false), false);
  const models = src('src/components/NativeModels.tsx');
  assert.match(models, /q4MtpReady = !!q4 && qwen4MtpReady\(selectedSize\?\.model, undefined, q4\.backend\)/);
  assert.match(models, /draftLayerLocked = !!q4 && \(!q4MtpReady \|\| q4MtpPaused\)/);
  assert.match(models, /q4MtpPaused = q4MtpReady && q4Own && q4LoopReady && q4Loop === 'on' && \((?:isQwen4GgufBuild\(selectedSize\?\.model\)|q4IsGguf) \|\| q4\?\.backend !== 'metal'\)/);      // Loop on: no draft layer on the GGUF build and the standalone host; a Mac tier keeps it
  assert.ok(models.includes('disabled={!!active || pending || (usesLayer && draftLayerLocked)}'), 'the Drafting dropdown is disabled where the engine cannot run a draft layer');
  assert.match(models, /\(isQ4Selected && qwen4MtpReady\(selectedSize\?\.model, undefined, selectedSize\?\.qwen4\?\.backend\)\)\) && lingMtp !== 'auto'/);
  const settings = src('src/components/NativeSettings.tsx');
  assert.match(settings, /q4MtpReady = !isQwen4 \|\| qwen4MtpReady\(q4Size\?\.model, undefined, q4Size\?\.qwen4\?\.backend\)/);
  assert.match(settings, /mtpReady=\{q4MtpReady\}/);
  // the label and the sentence, in every language
  const dir = join(root, 'src', 'locales');
  const en = JSON.parse(readFileSync(join(dir, 'gtui-en.json'), 'utf8'));
  assert.equal(en.q425, QWEN4_STRATA_COMING_LABEL);
  assert.equal(en.q426, QWEN4_STRATA_COMING_NOTE);
  for (const l of ['de', 'fr', 'es', 'ru', 'pt', 'zh', 'ja', 'ko', 'he']) {
    const c = JSON.parse(readFileSync(join(dir, `gtui-${l}.json`), 'utf8'));
    assert.ok(typeof c.q425 === 'string' && c.q425.includes('MTP') && c.q425 !== en.q425, `${l} q425`);
    assert.ok(typeof c.q426 === 'string' && c.q426.length > 30 && c.q426 !== en.q426, `${l} q426`);
  }
});

test('the K/V format: one table in the Python, the server and the screens; only what the engine takes is offered; int8 is the default of both, fp8 is NVIDIA first, a Mac is int8 only', async () => {
  const family = py('qwen4_family.py');
  const choices = /KV_CHOICES = \{"gguf": \[([^\]]*)\], "strata": \[([^\]]*)\]\}/.exec(family);
  const words = x => [...x.matchAll(/"([\w]+)"/g)].map(m => m[1]);
  const python = { gguf: words(choices[1]), strata: words(choices[2]) };
  assert.deepEqual({ gguf: [...QWEN4_KV_CHOICES.gguf], strata: [...QWEN4_KV_CHOICES.strata] }, python, 'server/qwen4.mjs mirrors the Python list');
  const defaults = /KV_DEFAULT = \{"gguf": "(\w+)", "strata": "(\w+)"\}/.exec(family);
  assert.deepEqual({ ...QWEN4_KV_DEFAULT }, { gguf: defaults[1], strata: defaults[2] });
  assert.deepEqual({ ...QWEN4_KV_DEFAULT }, { gguf: 'int8', strata: 'int8' }, 'int8 is the default of both sources (the .strata one only once it is ready)');
  const block = /KV_READY = \{([^}]*)\}/.exec(family)[1];
  const pyReady = Object.fromEntries([...block.matchAll(/\("(\w+)", "(\w+)"\): (True|False)/g)].map(m => [`${m[1]}/${m[2]}`, m[3] === 'True']));
  assert.equal(Object.keys(pyReady).length, 10, 'every (source, format) has its own entry in the Python table');
  assert.deepEqual({ ...QWEN4_KV_READY }, pyReady, 'server/qwen4.mjs mirrors the readiness table');
  assert.deepEqual({ ...QWEN4_KV_BACKENDS }, { fp8: ['cuda'] });
  const screen = await bundle('./src/lib/qwen4');
  assert.deepEqual({ gguf: [...screen.QWEN4_KV_CHOICES.gguf], strata: [...screen.QWEN4_KV_CHOICES.strata] }, python, 'src/lib/qwen4.ts mirrors it');
  assert.deepEqual({ ...screen.QWEN4_KV_DEFAULT }, { gguf: 'int8', strata: 'int8' });
  assert.deepEqual({ ...screen.QWEN4_KV_READY }, { ...QWEN4_KV_READY });
  assert.deepEqual(pyReady, { 'gguf/fp16': true, 'gguf/int8': true, 'gguf/k8v4': true, 'gguf/q4_0': true, 'gguf/fp8': true, 'strata/fp16': true, 'strata/int8': true, 'strata/k8v4': true, 'strata/q4_0': true, 'strata/fp8': true },
    'every format is ready on both engines (the standalone host\'s crash is fixed: f-0226-q4-kvfix); a package from before the fix is turned off in the one table');
  for (const choicesOf of [qwen4KvChoices, screen.qwen4KvChoices]) {
    for (const b of ['UD-Q4_K_XL', 'Compact', 'Balanced', 'Ultra']) {
      for (const be of [undefined, 'cuda']) assert.deepEqual(choicesOf(b, be), ['int8', 'fp16', 'k8v4', 'fp8', 'q4_0'], `${b}/${be}: all five on an NVIDIA card`);
      assert.deepEqual(choicesOf(b, 'hip'), ['int8', 'fp16', 'k8v4', 'q4_0'], `${b}: fp8 is NVIDIA first`);
      assert.ok(!choicesOf(b).includes('k8v8'));
    }
  }
  for (const defaultOf of [qwen4KvDefault, screen.qwen4KvDefault]) for (const b of ['UD-Q4_K_XL', 'Compact', 'Balanced', 'Ultra']) assert.equal(defaultOf(b), 'int8', `${b}: int8 on both engines`);
  assert.equal(qwen4KvPick('UD-Q4_K_XL', 'cuda', 'q4_0'), 'q4_0');
  assert.equal(qwen4KvPick('UD-Q4_K_XL', 'cuda', 'fp8'), 'fp8');
  assert.equal(qwen4KvPick('UD-Q4_K_XL', 'hip', 'fp8'), 'int8', 'a format this card does not take falls back to the default');
  assert.equal(qwen4KvPick('Compact', 'cuda', 'k8v4'), 'k8v4', 'a .strata build takes the same formats');
  assert.equal(qwen4KvPick('UD-Q4_K_XL', 'cuda', '', 'k8v4'), 'k8v4', 'nobody chose: the catalog row\'s own (stepped down) format');
  assert.equal(qwen4KvPick('UD-Q4_K_XL', 'cuda', 'q4_0', 'k8v4'), 'q4_0', 'the person\'s word wins over the row');
  assert.equal(qwen4KvPick('Compact', 'cuda', '', null), 'int8');
  assert.equal(screen.qwen4KvPick('UD-Q4_K_XL', 'cuda', 'k8v4', ['int8', 'fp16']), 'int8', 'the catalog row decides when it names the list');
  assert.equal(screen.qwen4KvPick('UD-Q4_K_XL', 'cuda', '', ['int8', 'k8v4'], 'k8v4'), 'k8v4');
  // a Mac: the Metal window stores K/V as int8 only and ignores --kv (qwen4_family.py KV_BACKEND_CHOICES): one table in three places, the select shows the single value, one line says why
  const mac = /KV_BACKEND_CHOICES = \{"metal": \[([^\]]*)\]\}/.exec(family);
  assert.deepEqual({ metal: words(mac[1]) }, { metal: ['int8'] });
  assert.deepEqual({ metal: [...QWEN4_KV_BACKEND_CHOICES.metal] }, { metal: words(mac[1]) }, 'server/qwen4.mjs mirrors the Mac list');
  assert.deepEqual({ metal: [...screen.QWEN4_KV_BACKEND_CHOICES.metal] }, { metal: words(mac[1]) }, 'src/lib/qwen4.ts mirrors it');
  const macNote = /KV_BACKEND_NOTES = \{"metal": "([^"]*)"\}/.exec(family)[1];
  assert.equal(macNote, 'On a Mac the context memory is int8 (the only format the Mac engine has).');
  assert.equal(QWEN4_KV_MAC_NOTE, macNote);
  assert.equal(screen.QWEN4_KV_MAC_NOTE, macNote);
  for (const choicesOf of [qwen4KvChoices, screen.qwen4KvChoices]) for (const b of ['UD-Q4_K_XL', 'Compact', 'Balanced', 'Ultra']) {
    assert.deepEqual(choicesOf(b, 'metal'), ['int8'], `${b}: int8 is the only format on a Mac`);
    assert.deepEqual(choicesOf(b, 'cuda'), ['int8', 'fp16', 'k8v4', 'fp8', 'q4_0'], `${b}: cuda is what it was`);
    assert.deepEqual(choicesOf(b, 'hip'), ['int8', 'fp16', 'k8v4', 'q4_0'], `${b}: hip is what it was`);
  }
  assert.equal(qwen4KvPick('Compact', 'metal', 'q4_0'), 'int8', 'a word a Mac does not have is int8');
  assert.equal(screen.qwen4KvPick('UD-Q4_K_XL', 'metal', 'fp8'), 'int8');
  assert.equal(qwen4KvPick('Compact', 'metal', ''), 'int8', 'the .strata builds on a Mac: int8 too, although the host default elsewhere is fp16');
  assert.ok(!src('src/components/NativeModels.tsx').includes('On a Mac the context memory is int8'), '0.2.26.1: no format note under the model; the format is the engine\'s default (int8)');
  const driveLine = "If the computer's memory is too small for the whole model, the least-used parts are read from the drive: replies get slower, never wrong.";
  assert.ok(!src('src/components/NativeModels.tsx').includes(driveLine), '0.2.26.1: the panel no longer says it');
  // the table turned off the way an engine package from before the fix needs it: the three mirrors agree, the .strata default is fp16 again, a Mac is untouched
  const off = text => text.replace(/'strata\/(int8|k8v4|q4_0|fp8)': true/g, "'strata/$1': false");
  for (const [file, loader] of [['server/qwen4.mjs', 'js'], ['src/lib/qwen4.ts', 'ts']]) {
    const out = await build({ stdin: { contents: off(src(file)), resolveDir: join(root, dirname(file)), loader }, bundle: true, write: false, format: 'esm', platform: 'node' });
    const tmp = mkdtempSync(join(tmpdir(), 'strata-qwen4-kv-'));
    try {
      writeFileSync(join(tmp, 'mod.mjs'), out.outputFiles[0].text);
      const lacking = await import(pathToFileURL(join(tmp, 'mod.mjs')).href);
      for (const b of ['Compact', 'Balanced', 'Ultra']) {
        assert.deepEqual(lacking.qwen4KvChoices(b, 'cuda'), ['fp16'], `${file} ${b}`);
        assert.equal(lacking.qwen4KvDefault(b), 'fp16', `${file} ${b}`);
        assert.deepEqual(lacking.qwen4KvChoices(b, 'metal'), ['int8'], `${file} ${b}: a Mac is int8 only, whatever the table says`);
        assert.equal(lacking.qwen4KvPick(b, 'metal', 'q4_0'), 'int8', `${file} ${b}`);
      }
      assert.deepEqual(lacking.qwen4KvChoices('UD-Q4_K_XL', 'cuda'), ['int8', 'fp16', 'k8v4', 'fp8', 'q4_0'], `${file}: the GGUF source is its own entries`);
      assert.equal(lacking.qwen4KvDefault('UD-Q4_K_XL'), 'int8', file);
    } finally { rmSync(tmp, { recursive: true, force: true }); }
  }
  // the screens: a select with only the offered formats, next to the draft layer; Auto says what it comes to here
  const models = src('src/components/NativeModels.tsx');
  assert.match(models, /q4Kv = isQ4Selected \? qwen4KvPick\(selectedSize\?\.model, q4\?\.backend, kv, q4\?\.kv_choices, q4\?\.kv\) : kv/);
  assert.match(models, /kv: isQ4Selected \? q4Kv : isGlimmerSelected \? glimmerKv : hasKvChoice\(selectedFamily\?\.family\) \|\| isGgufSelected \? kv : 'int8'/, 'a Qwen4 request sends the effective format');
  assert.equal(models.split('ariaLabel={tr("Native KV format")}').length, 2, 'the Qwen3.8 select is the only one named Native KV format');
  assert.ok(!models.includes('kvList.map'), '0.2.26.1: no Context memory row on the Models page');
  assert.match(src('src/lib/native.ts'), /kv_choices\?:string\[\];kv_default\?:string;mtp_default\?:boolean;mtp_available\?:boolean;/);
  assert.match(src('server/native-settings.mjs'), /Auto turns the draft layer on for graphics cards of 6 GB or more\. On forces it, Off never loads it\./);
});

// the three Unsloth GGUF quants (owner 2026-12-04: "all quants able to be picked"): one flow, one table, every screen
test('the six Unsloth GGUF quants: the Python table, the server and the screens agree, and each takes Loop, the draft layer, pictures and int8 K/V like UD-Q4_K_XL', async () => {
  const family = py('qwen4_family.py'), fit = py('qwen4_fit.py');
  const screen = await bundle('./src/lib/qwen4');
  const pyBuilds = /GGUF_BUILDS = \(([^)]*)\)/.exec(family)[1].match(/"([\w-]+)"/g).map(w => w.replaceAll('"', ''));
  assert.deepEqual(pyBuilds, ['UD-Q4_K_XL', 'UD-IQ4_XS', 'UD-IQ3_XXS', 'UD-Q5_K_XL', 'UD-Q6_K_XL', 'UD-Q8_K_XL', 'UD-Q4_K_M', 'UD-IQ2_XS', 'UD-IQ2_S', 'UD-IQ2_M', 'UD-Q2_K_XL', 'UD-IQ3_S', 'UD-Q3_K_XL', 'UD-IQ4_NL', 'UD-Q4_K_S', 'UD-Q5_K_S', 'UD-Q5_K_M', 'UD-Q6_K', 'Q8_0', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-Q2_K_XL', 'GSQ-RCO-IQ3_XXS', 'GSQ-RCO-IQ3_S', 'GSQ-RCO-IQ3_XXS-abliterated', 'GSQ-RCO-IQ2_S-abliterated', 'UkisAI-GSQ-RCO-IQ2_S', 'UkisAI-GSQ-RCO-Q2_K_XL', 'UkisAI-GSQ-RCO-IQ3_XXS', 'UkisAI-GSQ-RCO-IQ3_S', 'GSQ-RCO-Q3_K_XXS', 'GSQ-RCO-Q3_K', 'GSQ-RCO-Q3_K_XL', 'GSQ-RCO-Q4_K_S', 'AD-Uncensored-IQ2_XXS', 'AD-Uncensored-IQ2_XS', 'AD-Uncensored-IQ3_S', 'AD-Uncensored-IQ4_XS', 'AD-Uncensored-Q4_K_M', 'AD-Uncensored-Q5_K_M', 'AD-Uncensored-Q6_K', 'AD-Uncensored-Q8_0', 'GSQ-RCO-Q4_K_S-abliterated']);
  assert.deepEqual([...QWEN4_GGUF_CATALOG_BUILDS].sort(), [...pyBuilds].sort(), 'server/qwen4.mjs catalog parity (42 builds)');
  assert.deepEqual([...screen.QWEN4_GGUF_CATALOG_BUILDS].sort(), [...pyBuilds].sort(), 'src/lib/qwen4.ts catalog parity (42 builds)');
  assert.match(fit, /def _gguf_quant_names\b[\s\S]*qwen4_family\.GGUF_BUILDS/, 'qwen4_fit.GGUF_QUANT_NAMES derives from qwen4_family.GGUF_BUILDS');
  for (const b of pyBuilds) {                                           // the title and the shard 1 name of each quant are in the one Python table
    const row = new RegExp(`"${b}": \\{"title": "([^"]+)"`).exec(family);
    assert.ok(row, b);
    assert.equal(QWEN4_GGUF_CATALOG_TITLES[b], row[1], b);
    assert.equal(screen.QWEN4_GGUF_CATALOG_TITLES[b], row[1], b);
    const stem = b === 'GSQ-RCO-Q4_K_S-abliterated' ? 'Qwen4-35B-A3B-Uncensored-GSQ-RCO-Q4_K_S' : b.startsWith('AD-Uncensored-') ? `Qwen4-35B-A3B-Uncensored-${b.endsWith('Q8_0') ? 'Q8_0' : b.replace('Uncensored-', '')}` : b.startsWith('UkisAI-GSQ-RCO-') ? `Swift-Qwen4-35B-A3B-GSQ-RCO-${b.slice('UkisAI-GSQ-RCO-'.length)}` : `Qwen4-35B-A3B-${b}`;          // UkisAI publishes its files as Swift-Qwen4-35B-A3B-GSQ-RCO-<quant>; Abiray as Qwen4-35B-A3B-Uncensored-GSQ-RCO-<quant>
    assert.match(family, new RegExp(`"shard1": \\("${stem}-00001-of-00002\\.gguf", \\d[\\d_]+, "[0-9a-f]{64}"\\)`), `${b} is pinned`);
  }
  for (const b of pyBuilds) for (const name of [b, b.toLowerCase(), `qwen4-35b-a3b-${b.toLowerCase()}`]) {
    assert.equal(isQwen4CatalogGgufBuild(name), true, name);
    assert.equal(screen.isQwen4CatalogGgufBuild(name), true, name);
    assert.equal(qwen4AnyGgufBuildOf(name), b, name);
  }
  for (const name of ['Compact', 'Ultra', '', null, 'ud-iq4_xs-x', 'qwen4-35b-a3b-iq4_xs']) assert.equal(isQwen4CatalogGgufBuild(name), false, String(name));
  // the run config of each quant: its build, Loop ready on CUDA, HIP and Metal, the draft layer, pictures and the int8 default
  for (const b of pyBuilds) {
    const cfg = { ...q4Cfg, model_name: `qwen4-35b-a3b-${b.toLowerCase()}`, args: ['--native', b === 'UD-Q4_K_XL' ? '/m/trunk40.gguf' : `/m/trunk40-${b}.gguf`, '--ple-gguf', '/m/shard2.gguf'] };
    assert.equal(qwen4BuildOfConfig(cfg), b, b);
    assert.equal(qwen4BuildOfConfig({ args: cfg.args }), b, `${b}: from the trunk view when the name is missing`);
    for (const lib of [{ ready: qwen4LoopReady, src: qwen4LoopSource, mtp: qwen4MtpReady, vision: qwen4VisionReady, kvc: qwen4KvChoices, kvd: qwen4KvDefault }, { ready: screen.qwen4LoopReady, src: null, mtp: screen.qwen4MtpReady, vision: screen.qwen4VisionReady, kvc: screen.qwen4KvChoices, kvd: screen.qwen4KvDefault }]) {
      if (lib.src) assert.equal(lib.src(b), 'gguf', b);
      assert.equal(lib.ready(b, 'cuda'), true, `${b} Loop (2 steps) on CUDA`);
      assert.equal(lib.ready(b, 'metal'), true, `${b} Loop (2 steps) on Metal`);
      assert.equal(lib.ready(b, 'hip'), true, `${b} Loop (2 steps) on HIP: the main engine's HIP q4_lite build carries it`);
      assert.equal(lib.mtp(b, undefined, 'cuda'), true, b);
      assert.equal(lib.vision(b, undefined, 'cuda'), true, b);
      assert.equal(lib.kvd(b), 'int8', `${b}: int8 K/V by default`);
      assert.deepEqual(lib.kvc(b, 'cuda'), ['int8', 'fp16', 'k8v4', 'fp8', 'q4_0'], b);
    }
    assert.equal(qwen4LoopReadyFor(cfg), true, b);
    const on = qwen4WithLoop(cfg, 'on', '/m/Qwen4-35B-A3B-Loop.safetensors', true);
    assert.deepEqual(on.args.slice(-6), ['--loop-adapter', '/m/Qwen4-35B-A3B-Loop.safetensors', '--loop-passes', '2', '--loop-coda', 'universal'], `${b}: Loop (2 steps) writes the engine's flags`);
    assert.deepEqual(qwen4WithLoop(on, 'off', null).args, cfg.args, `${b}: off takes them away`);
  }
  // the app's list: the three, then the quants in Python order, then a person's own
  const { nativeCatalogModels, catalogVersionLabel } = await bundle('./src/lib/native-catalog');
  const make = (model, extra = {}) => ({ id: `qwen4-35b-a3b-${model.toLowerCase()}`, model, about: '', download_gb: 25, ram_needed_gb: 16, experts_gb: 10, on_this_pc: null, installed: false, images: true, ...extra });
  const group = nativeCatalogModels([{ family: 'qwen4-35b-a3b', title: 'Qwen Qwen4-35B-A3B', about: '', experimental: false, images: true,
    sizes: [make('UD-Q8_K_XL', { format: 'gguf' }), make('UD-Q4_K_M', { format: 'gguf' }), make('UD-Q6_K_XL', { format: 'gguf' }), make('UD-Q5_K_XL', { format: 'gguf' }), make('UD-IQ3_XXS', { format: 'gguf' }), make('UD-IQ4_XS', { format: 'gguf' }), make('UD-Q4_K_XL', { format: 'gguf' }), make('GSQ-RCO-IQ3_S', { format: 'gguf' }), make('GSQ-RCO-IQ3_XXS', { format: 'gguf' }), make('GSQ-RCO-Q2_K_XL', { format: 'gguf' }), make('GSQ-RCO-IQ2_S', { format: 'gguf' }), make('Ultra'), make('Compact'), make('Balanced'), make('Mine', { custom: true, displayName: 'My Qwen4' })] }]).find(g => g.family === 'qwen4-35b-a3b');
  assert.deepEqual(group.sizes.map(x => x.model), ['Compact', 'Balanced', 'Ultra', 'UD-Q4_K_XL', 'UD-IQ4_XS', 'UD-IQ3_XXS', 'UD-Q5_K_XL', 'UD-Q6_K_XL', 'UD-Q8_K_XL', 'UD-Q4_K_M', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-Q2_K_XL', 'GSQ-RCO-IQ3_XXS', 'GSQ-RCO-IQ3_S', 'Mine']);
  assert.deepEqual(group.sizes.slice(3, 14).map(catalogVersionLabel), ['UD-Q4_K_XL (Unsloth GGUF)', 'UD-IQ4_XS (Unsloth GGUF)', 'UD-IQ3_XXS (Unsloth GGUF)', 'UD-Q5_K_XL (Unsloth GGUF)', 'UD-Q6_K_XL (Unsloth GGUF)', 'UD-Q8_K_XL (Unsloth GGUF)', 'UD-Q4_K_M (Unsloth GGUF)', 'GSQ-RCO-IQ2_S (ISTA-DASLab GGUF)', 'GSQ-RCO-Q2_K_XL (ISTA-DASLab GGUF)', 'GSQ-RCO-IQ3_XXS (ISTA-DASLab GGUF)', 'GSQ-RCO-IQ3_S (ISTA-DASLab GGUF)']);
  // none of them is recommended, and none has a PLE choice of its own (shard 2 holds the table)
  const models = src('src/components/NativeModels.tsx');
  assert.match(models, /isQwen4GgufBuild/);
});

test('the app\'s table offers 512K and 1M context and Loop (2 steps) for the .strata builds AND the three GGUF builds (the same menu as `strata launch`)', async () => {
  const fit = py('qwen4_fit.py'), screen = await bundle('./src/lib/qwen4');
  const python = /^CONTEXTS = \[([^\]]*)\]/m.exec(fit)[1].split(',').map(n => Number(n.trim()));
  assert.deepEqual(python, [8192, 32768, 65536, 131072, 262144, 524288, 1048576]);
  assert.deepEqual([...screen.QWEN4_CONTEXTS], python, 'src/lib/qwen4.ts QWEN4_CONTEXTS is qwen4_fit.CONTEXTS');
  assert.ok(python.includes(524288) && python.includes(1048576), '512K and 1M');
  // one maximum per source (qwen4_fit.CONTEXTS_STRATA / contexts_for): 0.2.27 lifted the .strata cap, every build goes up to 1M (in 0.2.26 the .strata builds stopped at 512K)
  assert.match(fit, /^CONTEXTS_STRATA = list\(CONTEXTS\[:-1\]\)/m);
  assert.deepEqual([...screen.QWEN4_CONTEXTS_STRATA], python.slice(0, -1), 'src/lib/qwen4.ts QWEN4_CONTEXTS_STRATA is qwen4_fit.CONTEXTS_STRATA (512K: the released engines)');
  for (const b of ['Compact', 'Balanced', 'Ultra']) assert.deepEqual(screen.qwen4Contexts(b), python.slice(0, -1), `${b}: up to 512K with the released engines`);
  for (const b of ['UD-Q4_K_XL', 'UD-IQ4_XS', 'UD-IQ3_XXS', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-IQ3_XXS', 'GSQ-RCO-IQ3_S']) assert.deepEqual(screen.qwen4Contexts(b), python, `${b}: up to 1M`);
  const models = src('src/components/NativeModels.tsx');
  assert.match(models, /const contextList = \(isQ4Selected \? \(q4\?\.contexts\?\.length \? q4\.contexts : qwen4Contexts\(selectedSize\?\.model\)\) : null\)/, 'a Qwen4 build shows its own menu (the catalog row\'s, whichever build it is)');
  assert.match(models, /if \(top && context > top\) setContext\(top\)/, 'a build with a smaller maximum takes the largest context it has');
  const { contextLabel } = await bundle('./src/lib/model-context');
  assert.equal(contextLabel(1048576), '1M');
  // the Loop row is shown for every build of the family that is not a person's own file (q4Own), and its ready state is the table's per build and backend
  assert.match(models, /q4Own = isQ4Selected && !selectedSize\?\.custom/);
  for (const b of ['Compact', 'Balanced', 'Ultra', 'UD-Q4_K_XL', 'UD-IQ4_XS', 'UD-IQ3_XXS', 'UD-Q5_K_XL', 'UD-Q6_K_XL', 'UD-Q8_K_XL', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-IQ3_XXS', 'GSQ-RCO-IQ3_S']) {
    assert.equal(screen.qwen4LoopReady(b, 'cuda'), true, `${b}: Loop (2 steps) is offered and ready on CUDA`);
    assert.equal(qwen4LoopReady(b, 'cuda'), true, `${b} (server)`);
  }
});

test('parallel requests on the .strata builds (0.2.27): one table in the Python, the server and the screens; the engine takes the flag, the default is the measured rule, Loop on is one request, the string is in ten languages', async () => {
  const family = py('qwen4_family.py');
  const choices = /PARALLEL_CHOICES = \(([^)]*)\)/.exec(family)[1].split(',').map(s => s.trim()).filter(Boolean).map(Number);
  const max = Number(/^PARALLEL_MAX = (\d+)/m.exec(family)[1]);          // (^: not MAIN_PARALLEL_MAX, the main route's batch cap)
  const cap = Number(/PARALLEL_DEFAULT_CAP = (\d+)/.exec(family)[1]);
  const num = name => Number(new RegExp(`${name} = ([\\d.]+)`).exec(family)[1]);
  const experts = Object.fromEntries([...(/PARALLEL_EXPERT_GIB = \{([^}]*)\}/.exec(family)[1]).matchAll(/"(\w+)": ([\d.]+)/g)].map(m => [m[1].toLowerCase(), Number(m[2])]));
  const freeByCard = [...(/PARALLEL_FREE_BY_CARD = \(((?:\([^)]*\),?\s*)+)\)/.exec(family)[1]).matchAll(/\(([\d.]+),\s*([\d.]+)\)/g)].map(m => [Number(m[1]), Number(m[2])]);
  assert.deepEqual([...QWEN4_PARALLEL_CHOICES], choices, 'server/qwen4.mjs mirrors PARALLEL_CHOICES');
  assert.equal(QWEN4_PARALLEL_MAX, max);
  assert.equal(QWEN4_PARALLEL_DEFAULT_CAP, cap, 'and the default cap');
  assert.deepEqual(QWEN4_PARALLEL_EXPERT_GIB, experts, 'and the expert GiB of each tier');
  assert.deepEqual(QWEN4_PARALLEL_FREE_BY_CARD.map(r => [...r]), freeByCard, 'and the card free after the trunk');
  assert.equal(QWEN4_PARALLEL_ENGINE_FLOOR_GIB, num('PARALLEL_ENGINE_FLOOR_GIB'));
  assert.equal(QWEN4_PARALLEL_SLOT_BASE_GIB, num('PARALLEL_SLOT_BASE_GIB'));
  assert.equal(QWEN4_PARALLEL_SLOT_MIN_KV_GIB, num('PARALLEL_SLOT_MIN_KV_GIB'));
  assert.equal(QWEN4_PARALLEL_SLOT_KV_GIB_PER_K, num('PARALLEL_SLOT_KV_GIB_PER_K'));
  assert.deepEqual(choices, [1, 2, 4, 8, 16, 32, 64]);
  assert.equal(max, 64);
  assert.equal(cap, 16);
  const screen = await bundle('./src/lib/qwen4');
  assert.deepEqual([...screen.QWEN4_PARALLEL_CHOICES], choices);
  assert.equal(screen.QWEN4_PARALLEL_MAX, max);
  assert.equal(QWEN4_STRATA_READY.parallel, false, 'the released engines do not take --parallel');
  assert.equal(screen.QWEN4_STRATA_READY.parallel, false);
  for (const offered of [qwen4ParallelOffered, screen.qwen4ParallelOffered]) {
    assert.equal(offered('Compact', 'cuda'), false, 'the released engines (default table): hidden');
    assert.equal(offered('Compact', 'cuda', { parallel: false }), false, 'not ready: hidden');
    assert.equal(offered('Compact', 'cuda', { parallel: true }), true, 'ready: a .strata build on NVIDIA');
    assert.equal(offered('Ultra', 'hip', { parallel: true }), true);
    assert.equal(offered('Compact', 'metal', { parallel: true }), false, 'a Mac runs `strata`: one request at a time');
    assert.equal(offered('UD-Q4_K_XL', 'cuda', { parallel: true }), false, 'the GGUF build');
  }
  // Q4-CORE's measured rule: Balanced 24 GB 9 at 8K and 4 at 32K, Compact 24 GB 16 (the cap), Compact 12 GB 3 at 4K, Ultra 24 GB 1, every 48 GB card 16; the same numbers as qwen4_family.parallel_default
  assert.equal(qwen4ParallelDefault('Balanced', 24, 8192, false, undefined, { parallel: true }), 9);
  const ON = { parallel: true };          // an engine that takes the flag (the table is off for the released ones)
  assert.equal(qwen4ParallelDefault('Compact', 24, 32768), 1, 'the released engines: one request');
  assert.equal(qwen4ParallelDefault('Balanced', 24, 32768, false, undefined, ON), 4);
  assert.equal(qwen4ParallelDefault('Compact', 24, 32768, false, undefined, ON), 16);
  assert.equal(qwen4ParallelDefault('Compact', 12, 4096, false, undefined, ON), 3);
  assert.equal(qwen4ParallelDefault('Ultra', 24, 8192, false, undefined, ON), 1);
  for (const b of ['Compact', 'Balanced', 'Ultra']) assert.equal(qwen4ParallelDefault(b, 48, 32768, false, undefined, ON), 16, `${b} on 48 GB`);
  assert.equal(qwen4ParallelDefault('Compact', 24, 32768, true, undefined, ON), 1, 'Loop on = one request');
  assert.equal(qwen4ParallelDefault('Compact', 24, 32768, false, 'hip', ON), 1, 'an AMD card is not measured');
  assert.equal(qwen4ParallelDefault('Compact', 24, 32768, false, 'metal', ON), 1);
  assert.equal(qwen4ParallelDefault('UD-Q4_K_XL', 24, 32768, false, undefined, ON), 1, 'the GGUF build');
  assert.equal(qwen4ParallelDefault('Compact', 0, 32768, false, undefined, ON), 1, 'an unknown card');
  const cfg = { model_name: 'qwen4-35b-a3b-compact', backend: 'cuda', parallel: 4 };
  assert.equal(qwen4ParallelFor(cfg, { parallel: false }), undefined, 'not ready: the saved number is dropped, one request at a time');
  assert.equal(qwen4ParallelFor(cfg), undefined, 'the released engines (default table): dropped');
  assert.equal(qwen4ParallelFor(cfg, ON), 4, 'ready: the saved number');
  assert.equal(qwen4ParallelFor({ ...cfg, parallel: 99 }, ON), 64, 'clamped to the maximum');
  assert.equal(qwen4ParallelFor({ ...cfg, parallel: 1 }, ON), 1, 'an explicit 1 stays one request (nothing saved = the measured default at the start)');
  assert.equal(qwen4ParallelFor({ ...cfg, parallel: undefined }, ON), undefined);
  assert.equal(qwen4ParallelFor({ ...cfg, qwen4_loop: 'x/Loop.safetensors' }, ON), undefined, 'Loop on: one request at a time');
  assert.equal(qwen4ParallelFor({ ...cfg, model_name: 'qwen4-35b-a3b-ud-q4_k_xl' }, ON), undefined, 'the GGUF build');
  assert.match(src('server/native-control.mjs'), /isQwen4\(cfg\)&&cfg\.parallel!==undefined\)\{.*const slots=qwen4ParallelFor\(cfg\)/);
  const settings = src('src/components/NativeSettings.tsx');
  assert.match(settings, /q4ParallelOffered = ownQuant4 && qwen4ParallelOffered\(q4Size\?\.model, q4Size\?\.qwen4\?\.backend\)/);
  assert.match(settings, /q4ParallelLocked = q4ParallelOffered && values\.q4_loop === 'on'/);
  assert.match(settings, /f\.id === 'parallel' && q4ParallelOffered/, 'the field is shown for a ready .strata build only (the Qwen4 hidden set otherwise)');
  assert.match(settings, /parallelDefault=\{q4Size\?\.glimmer\?\.parallel \?\? q4Size\?\.dsv41\?\.parallel \?\? q4Size\?\.qwen4\?\.parallel_default\}/, 'the select shows the card\'s measured default until the person picks');
  const note = /LOOP_ONE_REQUEST_NOTE = "([^"]+)"/.exec(family)[1];
  assert.ok(settings.includes(`"${note}"`), 'the Settings screen says it');
  const dir = join(root, 'src', 'locales');
  for (const l of ['en', 'de', 'es', 'fr', 'pt', 'ru', 'zh', 'ja', 'ko', 'he']) {
    const c = JSON.parse(readFileSync(join(dir, `gtui-${l}.json`), 'utf8'));
    assert.ok(typeof c.q437 === 'string' && c.q437.length > 10, `${l} q437`);
  }
  assert.equal(JSON.parse(readFileSync(join(dir, 'gtui-en.json'), 'utf8')).q437, note);
});

// setup and `strata launch` write `ui_thinking_written` beside effort and thinking (qwen4_family.effort_keys). The name starts with ui_ on purpose: the run-config check of a released app
// (0.2.28 included) takes ui_* for the app's own notes and does not warn "not a setting Strata reads" about it.
test('ui_thinking_written is a ui_* note: the run-config check says nothing about it', async () => {
  const py = readFileSync(join(root, '..', '..', 'terminal', 'strata_control', 'qwen4_family.py'), 'utf8');
  const key = /THINKING_WRITTEN_KEY = "([a-z_]+)"/.exec(py)?.[1];
  assert.equal(key, 'ui_thinking_written');
  const result = checkRunConfig(JSON.stringify({ effort: 'off', thinking: 'off', [key]: 'off' }));
  assert.deepEqual(result.issues.filter(i => i.key === key), []);
});

// 0.2.28 thinking-off report: saving Effort writes the pair serve reads (serve treats `thinking: "off"` as stronger than any `effort`), so High saved after an Off is High.
test('qwen4 Effort saved from the settings writes the level and the thinking switch together', () => {
  assert.deepEqual(qwen4EffortPatch('off'), { effort: 'off', thinking: 'off' });
  assert.deepEqual(qwen4EffortPatch('low'), { effort: 'low', thinking: 'on' });
  assert.deepEqual(qwen4EffortPatch('high'), { effort: 'high', thinking: 'on' });
  assert.deepEqual(qwen4EffortPatch('xhigh'), { effort: 'xhigh', thinking: 'on' });
  assert.deepEqual(qwen4EffortPatch('X-High'), { effort: 'xhigh', thinking: 'on' });
  assert.deepEqual(qwen4EffortPatch(null), { effort: null, thinking: null });
  for (const word of ['off', 'low', 'high', 'xhigh']) assert.equal(qwen4EffortChoice(qwen4EffortPatch(word)), word);
});

test('qwen4 opt-in DFlash2 choice is gated on dflash2_ready and round-trips cleanly', async () => {
  const { validateNativeSettings } = await import('../server/native-settings.mjs');
  assert.equal(qwen4MtpChoice({ drafting: 'dflash2' }), 'dflash2');
  assert.equal(qwen4MtpChoice({ drafting: 'dflash2', mtp: false }), 'off', 'explicit Off still wins');
  assert.equal(qwen4MtpChoice({ drafting: 'off' }), 'auto', 'setup default drafting:off still reads as Auto');
  assert.deepEqual(qwen4MtpPatch('dflash2'), { drafting: 'dflash2', mtp: null, qwen4_mtp_mode: null });
  assert.deepEqual(validateNativeSettings({ q4_mtp: 'dflash2' }), { q4_mtp: 'dflash2' });
  assert.throws(() => validateNativeSettings({ q4_mtp: 'unknown' }));
  const models = src('src/components/NativeModels.tsx');
  assert.match(models, /q4Dflash2Ready = !!q4 && q4\.dflash2_ready === true/);
  // 0.2.33 (owner: everyone can select DFlash2): every Qwen4 build lists it; where it cannot run here it is disabled with Control's line, never hidden
  assert.match(models, /draftLayerChoices = q4 \? \['auto', 'on', 'dflash2', 'off'\] : \['auto', 'on', 'off'\]/);
  assert.match(models, /q4Dflash2Note = !!q4 && !q4Dflash2Ready \? \(q4\.dflash2_note \|\| "DFlash2 isn't available on this card yet\."\) : null/);
  const picker = src('src/components/DrafterPicker.tsx');
  assert.ok(models.includes('note={q4Dflash2Note} hint={q4Dflash2Hint}'));
  assert.ok(picker.includes("v === 'dflash2' && note") && picker.includes('disabled: unavailable'));
  assert.ok(picker.includes("value === 'dflash2' && hint") && picker.includes('role="status"'));
  // Pascal (0.2.33 KQV): DFlash2 can be chosen there but is slower than the MTP: Control's line beside the entry, and under the menu while it is the choice
  assert.match(models, /const q4Dflash2Hint = q4Dflash2Ready && q4\?\.dflash2_hint \? q4\.dflash2_hint : null;/);
  assert.match(src('src/lib/native.ts'), /dflash2_note\?:string\|null;/);
  assert.match(src('src/lib/native.ts'), /dflash2_hint\?:string\|null;/);
  const settings = src('src/components/NativeSettings.tsx');
  assert.match(settings, /dflash2Ready=\{q4Size\?\.qwen4\?\.dflash2_ready === true\}/);
  assert.match(src('src/lib/native.ts'), /dflash2_ready\?:boolean;/);
  assert.match(src('server/native-control.mjs'), /next\.drafting='off'/, 'switching away from DFlash2 restores setup default');
});

test('C1 backend sync + #10318: all 12 verified non-mixed C1 Unsloth builds are known in backend qwen4.mjs and qwen4exp local profiles keep Qwen4 effort levels', async () => {
  const q4 = await import('../server/qwen4.mjs');
  const { buildProfile, connectionReasoningEfforts, isQwen4ModelId, QWEN4_EFFORT_API_LEVELS } = await import('../server/agent/profile.mjs');
  const expectedC1 = [
    'UD-IQ2_XS', 'UD-IQ2_S', 'UD-IQ2_M',
    'UD-Q2_K_XL', 'UD-IQ3_S', 'UD-Q3_K_XL', 'UD-IQ4_NL', 'UD-Q4_K_S',
    'UD-Q5_K_S', 'UD-Q5_K_M', 'UD-Q6_K', 'Q8_0',
  ];
  assert.deepEqual([...q4.QWEN4_GGUF_EXTRA_BUILDS], expectedC1);
  for (const excluded of ['UD-IQ1_S', 'UD-IQ1_M', 'UD-IQ2_XXS']) {
    assert.equal(q4.isQwen4CatalogGgufBuild(excluded), false, `excluded #11171 mixed build ${excluded}`);
  }
  assert.equal(q4.QWEN4_GGUF_CATALOG_BUILDS.length, q4.QWEN4_GGUF_BUILDS.length + expectedC1.length);
  for (const b of expectedC1) {
    assert.equal(q4.qwen4GgufExtraBuildOf(b), b, b);
    assert.equal(q4.qwen4AnyGgufBuildOf(b), b, b);
    assert.equal(q4.isQwen4CatalogGgufBuild(b), true, b);
    assert.equal(q4.qwen4BuildOfConfig({ model_name: `qwen4-35b-a3b-${b.toLowerCase()}` }), b, b);
    assert.equal(q4.qwen4MtpReady(b, 'cuda'), true, `MTP ready for ${b}`);
    assert.equal(q4.qwen4VisionReady(b, 'cuda'), true, `Vision ready for ${b}`);
  }
  assert.equal(q4.qwen4BuildOfConfig({ args: ['--native', '/m/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf'] }), 'Q8_0');
  assert.equal(q4.qwen4BuildOfConfig({ args: ['--native', '/m/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf'] }), 'UD-IQ4_NL');

  // #10318: local agent profile with arch='qwen4exp' or Qwen/Qwen4 model ID preserves Qwen4 effort levels
  assert.equal(isQwen4ModelId('Qwen/Qwen4-35B-A3B'), true);
  assert.equal(isQwen4ModelId('qwen4exp'), true);
  const prof = buildProfile({
    local: [{ id: 'q4', baseUrl: 'http://127.0.0.1:18599/v1', modelId: 'custom-gguf', arch: 'qwen4exp', context: 65536 }],
  });
  assert.match(prof.patch, /xhigh/, 'qwen4exp local profile emits xhigh reasoning effort');
  assert.doesNotMatch(prof.patch, /medium:\s*medium/, 'qwen4exp local profile maps medium to high');
  const explicitEffort = connectionReasoningEfforts(
    { protocol: 'openai-chat', reasoningFormat: 'effort', baseUrl: 'http://127.0.0.1:18599/v1' },
    { id: 'Qwen4-35B-A3B-Q4_K_S', reasoning: true },
  );
  assert.deepEqual(explicitEffort, QWEN4_EFFORT_API_LEVELS);
});

test('UI 42-build Qwen4 GGUF parity (GG-06/GG-08/#11171): src/lib/qwen4, native-catalog, model-search and qwen4-budget recognize all 42 verified builds', async () => {
  const screen = await bundle('./src/lib/qwen4');
  const { catalogVersionLabel } = await bundle('./src/lib/native-catalog');
  const { versionSource, versionGroup } = await bundle('./src/lib/model-search');
  const { qwen4BudgetGb } = await import('../server/qwen4-budget.mjs');
  const expectedExtra = [
    'UD-IQ2_XS', 'UD-IQ2_S', 'UD-IQ2_M',
    'UD-Q2_K_XL', 'UD-IQ3_S', 'UD-Q3_K_XL', 'UD-IQ4_NL', 'UD-Q4_K_S',
    'UD-Q5_K_S', 'UD-Q5_K_M', 'UD-Q6_K', 'Q8_0',
  ];
  assert.equal(screen.QWEN4_GGUF_CATALOG_BUILDS.length, 42);
  assert.deepEqual([...screen.QWEN4_GGUF_EXTRA_BUILDS], expectedExtra);
  for (const excluded of ['UD-IQ1_S', 'UD-IQ1_M', 'UD-IQ2_XXS']) {
    assert.equal(screen.isQwen4CatalogGgufBuild(excluded), false, `UI excludes #11171 mixed build ${excluded}`);
  }
  for (const b of expectedExtra) {
    assert.equal(screen.isQwen4CatalogGgufBuild(b), true, b);
    assert.equal(screen.qwen4AnyGgufBuildOf(`qwen4-35b-a3b-${b.toLowerCase()}`), b, b);
    assert.equal(screen.qwen4MtpReady(b, undefined, 'cuda'), true, `MTP ${b}`);
    assert.equal(screen.qwen4VisionReady(b, undefined, 'cuda'), true, `Vision ${b}`);
    assert.equal(screen.qwen4LoopReady(b, 'cuda'), true, `Loop ${b}`);
    assert.deepEqual(screen.qwen4Contexts(b), [...screen.QWEN4_CONTEXTS], `1M contexts ${b}`);
    const row = { id: `qwen4-35b-a3b-${b.toLowerCase()}`, model: b, sourceFamily: 'qwen4-35b-a3b', edition: '', images: true, about: '', download_gb: 20, ram_needed_gb: 16, experts_gb: 10, on_this_pc: null, installed: false };
    assert.equal(catalogVersionLabel(row), `${b} (Unsloth GGUF)`, b);
    assert.equal(versionSource(row), 'Unsloth', `source ${b}`);
    assert.equal(versionGroup(row), 'Unsloth', `group ${b}`);
    assert.ok(qwen4BudgetGb(b, 20) >= 36, `budget ${b}`);
  }
  const ordered = screen.orderQwen4Sizes([
    { model: 'Custom', custom: true },
    { model: 'Q8_0' },
    { model: 'UD-Q4_K_S' },
    { model: 'GSQ-RCO-Q4_K_S' },
    { model: 'Ultra' },
    { model: 'Compact' },
  ]);
  assert.deepEqual(ordered.map(x => x.model), ['Compact', 'Ultra', 'GSQ-RCO-Q4_K_S', 'UD-Q4_K_S', 'Q8_0', 'Custom']);
});
