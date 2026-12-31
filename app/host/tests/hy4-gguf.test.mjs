// Hy4.1-Flash GGUF builds (AngelSlim/Hy4.1-flash-GGUF) in the app across all 4 GPU vendors (CUDA, HIP, Metal, SYCL):
// IQ2_CH, IQ2_AH, Q4_K_M, 30x512 SWA ring KV (1.70 GiB FP16 / <1.0 GiB Q8_0 @ 128K), DFly2.1, --vision-mode cpu|gpu.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';
import {
  isHy4, isHy4Gguf, isHy4Family, isHy4GgufModel, isHy41TwoLevelModel, isHy41TwoLevelInstance, hy41EffortWord,
  hy4VisionShard, hy4VisionMode, withoutHy4Vision, withoutHy4GgufDrafting,
  hy4StampAutoDefaults, hy4AutoMigrate, hy4SpeedHealth, hy4NormalizeEffort,
  HY4_GGUF_MODELS, HY4_GSQ_RCO_MODELS, HY4_GSQ_RCO_ALIASES, HY4_GSQ_RCO_REPO, HY4_GSQ_RCO_REVISION,
  HY4_GSQ_RCO_ENGRAM_FILE, HY4_GSQ_RCO_DFLY_FILE, HY4_VISION_FILE, HY4_VISION_BYTES, HY4_VISION_LEGACY_FILE,
  HY4_SWA_KV_FP16_128K_GIB, HY4_SWA_KV_Q8_128K_GIB, HY4_TUNING_VERSION, HY41_EFFORTS, HY41_OFFICIAL_EFFORTS,
  HY4_CONTEXTS as HY4_SERVER_CONTEXTS, HY4_MAX_CONTEXT, HY4_DEFAULT_PARALLEL, HY4_PARALLEL_CHOICES,
} from '../server/hy4.mjs';
import { buildProfile, HY41_LOCAL_EFFORTS, HY41_OFFICIAL_LOCAL_EFFORTS } from '../server/agent/profile.mjs';
import { clampHy4Effort, shapeBody } from '../server/agent/llm-shape.mjs';
import { checkRunConfig } from '../server/run-config-check.mjs';

const root = join(import.meta.dirname, '..');
const bundle = async entry => {
  const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: root, loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json', '.tsx': 'tsx' }, logLevel: 'silent', banner: { js: "import { createRequire } from 'node:module'; const require = createRequire(import.meta.url);" } });
  const tmp = mkdtempSync(join(tmpdir(), 'strata-hy4-gguf-test-'));
  try { writeFileSync(join(tmp, 'mod.mjs'), out.outputFiles[0].text); return await import(pathToFileURL(join(tmp, 'mod.mjs')).href); } finally { rmSync(tmp, { recursive: true, force: true }); }
};
const src = path => readFileSync(join(root, path), 'utf8');

const strataCfg = { arch: 'hy4flash', exe: 'component:strata-hy4', args: ['--native', 'a.strata', '--engram', 'e.strata', '--max-context', '131072', '--vision', 'v.strata'] };
const ggufCfg = {
  arch: 'hy4-flash',
  exe: 'component:strata-engine',
  args: ['--native', 'Hy4.1-flash-IQ2_CH-00001-of-00002.gguf', '--pack', 'p', '--context', '131072', '--expert-vram', '14.5',
    '--vision-shard', 'mmproj-Hy4.1-flash-bf16.gguf', '--vision-mode', 'cpu',
    '--draft', 'dfly2.1', '--draft-model', 'Hy4.1-flash-DFly2.1-Q8_0.gguf', '--draft-max', '5'],
  env: { STRATA_HY4_FLASH_KV: 'q8_0' },
  parallel: 1,
};

test('both forms of Hy4-Flash are one engine kind for the app: no Flash-Next option reaches either', () => {
  assert.equal(isHy4(strataCfg), true);
  assert.equal(isHy4(ggufCfg), true);
  assert.equal(isHy4Gguf(ggufCfg), true);
  assert.equal(isHy4Gguf(strataCfg), false);
  assert.equal(isHy4({ arch: 'qwen4exp', exe: 'component:strata-engine' }), false);
  assert.equal(isHy4Gguf({ arch: 'inkling2_loop' }), false);
  assert.equal(isHy4Family('hy4-flash'), true);
});

test('the Hy4.1 GGUF builds match Terminal hy4_gguf.py and keep read-only legacy recognition', () => {
  assert.equal(HY4_GSQ_RCO_REPO, 'ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF');
  assert.equal(HY4_GSQ_RCO_REVISION, 'd889a8ef40bc02a08db0719920607c095de81541');
  assert.equal(HY4_GSQ_RCO_ENGRAM_FILE, 'Hy4.1-flash-Engram-BF16.gguf');
  assert.equal(HY4_GSQ_RCO_DFLY_FILE, 'dfly-Hy4.1-flash-Q8_0.gguf');
  assert.equal(HY4_VISION_FILE, 'mmproj-Hy4.1-flash-Q8_0.gguf');
  assert.equal(HY4_VISION_BYTES, 784_523_840);
  assert.equal(HY4_VISION_LEGACY_FILE, 'mmproj-Hy4.1-flash-bf16.gguf');
  assert.deepEqual(HY4_GSQ_RCO_MODELS, [
    'GSQ-RCO-IQ2_XXS', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-Q2_K_XL', 'GSQ-RCO-Q3_K_S',
  ]);
  assert.deepEqual(HY4_GSQ_RCO_ALIASES, [
    'GSQ-RCO-2.25', 'GSQ-RCO-2.75', 'GSQ-RCO-3.0', 'GSQ-RCO-3.5', 'GSQ-RCO-Q3_K_XXS', 'GSQ-RCO-Q3_K',
  ]);
  assert.deepEqual(HY4_GGUF_MODELS, [
    'GSQ-RCO-IQ2_XXS', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-Q2_K_XL', 'GSQ-RCO-Q3_K_S',
    'IQ2_CH', 'IQ2_AH', 'Q4_K_M',
    'IQ2_M', 'IQ3_XXS', 'IQ3_S', 'IQ4_XS',
  ]);
  assert.equal(isHy4GgufModel('GSQ-RCO-IQ2_XXS'), true);
  assert.equal(isHy4GgufModel('GSQ-RCO-Q2_K_XL'), true);
  assert.equal(isHy4GgufModel('GSQ-RCO-Q3_K_S'), true);
  assert.equal(isHy4GgufModel('GSQ-RCO-Q3_K_XXS'), true);
  assert.equal(isHy4GgufModel('GSQ-RCO-Q3_K'), true);
  assert.equal(isHy4GgufModel('GSQ-RCO-2.25'), true);
  assert.equal(isHy4GgufModel('iq2_ch'), true);
  assert.equal(isHy4GgufModel('IQ2_AH'), true);
  assert.equal(isHy4GgufModel('Q4_K_M'), true);
  assert.equal(isHy4GgufModel('IQ3_S'), true);
  assert.equal(isHy4GgufModel('Q4_K_M_MTP_Q8_0'), true);
  assert.equal(isHy4GgufModel('SQ-64'), false);
  assert.equal(isHy4GgufModel(undefined), false);
  const python = readFileSync(join(root, '..', '..', 'terminal', 'strata_control', 'hy4_gguf.py'), 'utf8');
  for (const name of HY4_GGUF_MODELS) assert.ok(python.includes(`"${name}"`), name);
});

test('the picture reader of a GGUF build is --vision-shard with --vision-mode cpu|gpu, of a .strata build --vision', () => {
  assert.equal(hy4VisionShard(strataCfg), 'v.strata');
  assert.equal(hy4VisionShard(ggufCfg), 'mmproj-Hy4.1-flash-bf16.gguf');
  assert.equal(hy4VisionMode(ggufCfg), 'cpu');
  assert.equal(hy4VisionShard({ ...ggufCfg, args: ['--native', 'm.gguf'] }), null);
  assert.equal(hy4VisionShard({ arch: 'qwen4exp', args: ['--vision', 'x'] }), null);
  assert.deepEqual(withoutHy4Vision(strataCfg.args), ['--native', 'a.strata', '--engram', 'e.strata', '--max-context', '131072']);
  assert.deepEqual(withoutHy4Vision(ggufCfg.args), [
    '--native', 'Hy4.1-flash-IQ2_CH-00001-of-00002.gguf', '--pack', 'p', '--context', '131072', '--expert-vram', '14.5',
    '--draft', 'dfly2.1', '--draft-model', 'Hy4.1-flash-DFly2.1-Q8_0.gguf', '--draft-max', '5',
  ]);
});

test('drafting off takes DFly2.1 or built-in MTP out cleanly', () => {
  assert.deepEqual(withoutHy4GgufDrafting(ggufCfg.args), [
    '--native', 'Hy4.1-flash-IQ2_CH-00001-of-00002.gguf', '--pack', 'p', '--context', '131072', '--expert-vram', '14.5',
    '--vision-shard', 'mmproj-Hy4.1-flash-bf16.gguf', '--vision-mode', 'cpu',
  ]);
  assert.deepEqual(withoutHy4GgufDrafting(['--native', 'm.gguf', '--mtp', '--draft-tokens', '3', '--context', '8192']), ['--native', 'm.gguf', '--context', '8192']);
  assert.deepEqual(withoutHy4GgufDrafting(['--native', 'm.gguf']), ['--native', 'm.gguf']);
});

test('the Models page lists official ISTA-DASLab GSQ-RCO, AngelSlim, and Xylolabs Hy4.1-Flash GGUFs in order and keeps installed legacy .strata read-only', async () => {
  const { nativeCatalogModels, catalogVersionLabel, hy4VersionBadge, hy4VersionHint, versionNote, HY4_CONTEXTS } = await bundle('./src/lib/native-catalog');
  assert.ok(HY4_CONTEXTS.includes(131072) && HY4_CONTEXTS.includes(262144));
  const size = (model, extra = {}) => ({ id: `hy4-flash-${model.toLowerCase()}`, model, about: '', download_gb: 126, ram_needed_gb: 64, experts_gb: 41.4, on_this_pc: null, installed: false, images: true, ...extra });
  const families = [{
    family: 'hy4-flash', title: 'Tencent Hy4.1-Flash', about: '', experimental: false, images: true, sizes: [
      size('Q4_K_M', { format: 'gguf' }),
      size('IQ3_S', { format: 'gguf' }),
      size('GSQ-RCO-Q3_K_S', { format: 'gguf', download_gb: 197.3 }),
      size('IQ2_CH', { format: 'gguf' }),
      size('GSQ-RCO-IQ2_XXS', { format: 'gguf', download_gb: 173.0 }),
      size('GSQ-RCO-IQ2_S', { format: 'gguf', download_gb: 182.7 }),
      size('GSQ-RCO-Q2_K_XL', { format: 'gguf', download_gb: 187.5 }),
      size('IQ2_AH', { format: 'gguf' }),
      size('SQ-64', { format: 'strata', offered: false, installed: true }),
      size('SQ-96', { format: 'strata', offered: false, installed: false }),
    ],
  }];
  const group = nativeCatalogModels(families).find(g => g.family === 'hy4-flash');
  assert.deepEqual(group.sizes.map(s => s.model), [
    'GSQ-RCO-IQ2_XXS', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-Q2_K_XL', 'GSQ-RCO-Q3_K_S',
    'IQ2_CH', 'IQ2_AH', 'Q4_K_M', 'IQ3_S', 'SQ-64',
  ]);
  const labels = Object.fromEntries(group.sizes.map(s => [s.model, catalogVersionLabel(s)]));
  assert.equal(labels['GSQ-RCO-IQ2_XXS'], 'GSQ-RCO · IQ2_XXS');
  assert.equal(labels['GSQ-RCO-IQ2_S'], 'GSQ-RCO · IQ2_S');
  assert.equal(labels['GSQ-RCO-Q2_K_XL'], 'GSQ-RCO · Q2_K_XL');
  assert.equal(labels['GSQ-RCO-Q3_K_S'], 'GSQ-RCO · Q3_K_S');
  assert.equal(labels['IQ2_CH'], 'GGUF · Compact');
  assert.equal(labels['IQ2_AH'], 'GGUF · Balanced');
  assert.equal(labels['Q4_K_M'], 'GGUF · Full quality');
  assert.equal(labels['IQ3_S'], 'Xylolabs · IQ3_S');
  assert.equal(labels['SQ-64'], 'Flagship');
  assert.equal(hy4VersionBadge('GSQ-RCO-IQ2_XXS'), 'Smallest GGUF');
  assert.equal(hy4VersionBadge('GSQ-RCO-Q3_K_S'), 'Smartest GSQ-RCO');
  assert.equal(hy4VersionBadge('GSQ-RCO-Q3_K'), 'Smartest GSQ-RCO');
  assert.equal(hy4VersionBadge('GSQ-RCO-Q3_K_XXS'), 'Balanced GSQ-RCO');
  assert.match(hy4VersionHint('GSQ-RCO-IQ2_XXS'), /shared 126\.7 GB BF16 Engram/);
  assert.match(hy4VersionHint('GSQ-RCO-IQ2_XXS'), /Q8 DFly2\.1/);
  assert.match(versionNote('GSQ-RCO-IQ2_XXS'), /ISTA-DASLab GSQ-RCO 2\.25 bpw/);
  assert.match(versionNote('GSQ-RCO-2.25'), /ISTA-DASLab GSQ-RCO 2\.25 bpw/);
  assert.equal(versionNote('IQ3_S'), '');
  assert.equal(versionNote('IQ3_S', 'qwen'), '');
  assert.equal(versionNote('Q4_K_M', 'qwen'), '');
  assert.match(versionNote('IQ3_S', 'hy4-flash'), /Xylolabs 3-bit fast/);
});

test('30x512 SWA ring KV calculator reports 1.70 GiB FP16 and <1.0 GiB Q8_0 at 128K', async () => {
  const { hy4SwaKvGib, versionFit } = await bundle('./src/lib/native-fit');
  assert.equal(hy4SwaKvGib(131072, 'fp16'), HY4_SWA_KV_FP16_128K_GIB);
  assert.equal(hy4SwaKvGib(131072, 'int8'), HY4_SWA_KV_Q8_128K_GIB);
  assert.ok(hy4SwaKvGib(131072, 'int8') < 1.0);
  const hw = { ram_gb: 64, vram_gb: 16, gpus: [{ index: 0, name: 'x', vram_gb: 16, usable: true, vendor: 'amd' }] };
  const v = level => ({ ram_needed_gb: 64, memory_gb: 58.4, fit_gb: 58.4, experts_gb: 41.4, hy4: { mode: 'near_resident_ssd', gguf: true, ram_need_gb: 64, kv_gb: 0.994, fit: { level, suggest: null } } });
  assert.equal(versionFit(v('tight'), hw), 'ssd');
  assert.equal(versionFit(v('ok'), hw), 'fits');
});

test('run-config check accepts Hy4.1-Flash DFly2.1, no_think reasoning_effort, and vision_mode cpu|gpu', () => {
  const cfg = {
    exe: 'component:strata-engine',
    arch: 'hy4-flash',
    model_name: 'hy4-flash-iq2_ch',
    hy4_gguf_build: 'IQ2_CH',
    port: 8095,
    drafting: 'dfly2.1',
    reasoning_effort: 'no_think',
    vision_mode: 'cpu',
    args: ['--native', 'Hy4.1-flash-IQ2_CH-00001-of-00002.gguf', '--context', '131072'],
  };
  const checked = checkRunConfig(JSON.stringify(cfg, null, 2));
  assert.equal(checked.ok, true, JSON.stringify(checked.issues));
  assert.equal(checked.issues.length, 0, JSON.stringify(checked.issues));
});

test('the host sets up a GGUF build with the engine step, no Qwen draft plan, and a context only when picked', () => {
  const control = src('server/native-control.mjs');
  assert.match(control, /\(!isHy4Family\(args\.family\)\|\|isHy4GgufModel\(args\.model\)\)&&!isInklingFamily/);
  assert.match(control, /args\.contextChosen===true\?\{\}:\{context:undefined\}/);
  assert.match(control, /isHy4Gguf\(readJson\(configFile\)\)\)return null/);
  assert.match(control, /&&isHy4Gguf\(cfg\)&&Array\.isArray\(cfg\.args\)\)cfg\.args=withoutHy4GgufDrafting\(cfg\.args\)/);
  assert.match(src('server/native-settings.mjs'), /arch==='hy4flash'\|\|arch==='hy4-flash'/);
});

test('the strings of the GGUF versions are in all supported languages with the same placeholders', () => {
  const dir = join(root, 'src', 'locales');
  const langs = ['en', 'de', 'fr', 'es', 'ru', 'pt', 'zh', 'ja', 'ko', 'he', 'sv'];
  const catalogs = Object.fromEntries(langs.map(l => [l, JSON.parse(readFileSync(join(dir, `gtui-${l}.json`), 'utf8'))]));
  const keys = ['hg01', 'hg02', 'hg03', 'hg04', 'hg05', 'hg06'];
  for (const l of langs) for (const k of keys) assert.ok(typeof catalogs[l][k] === 'string' && catalogs[l][k].length > 0, `${l} ${k}`);
  const slots = s => (s.match(/\{\d+\}/g) ?? []).sort().join();
  for (const l of langs) for (const k of keys) assert.equal(slots(catalogs[l][k]), slots(catalogs.en[k]), `${l} ${k} placeholders`);
  assert.match(catalogs.fr.hg05, /Go :/, 'French no-break space before the colon');
  assert.equal(catalogs.en.hg01, 'GGUF · NVIDIA');
  assert.equal(catalogs.en.hg02, 'Full model');
  assert.ok(readdirSync(dir).includes('gtui-he.json'));
});

test('the Models page exposes SWA ring KV choices, Image encoder device selector, and RAM warning for Hy4.1 GGUF', () => {
  const models = src('src/components/NativeModels.tsx');
  assert.match(models, /const isGgufSelected = selectedFamily\?\.family === HY4_FAMILY && selectedSize\?\.format === 'gguf'/);
  assert.match(models, /isGgufSelected \? <div className="native-field-grid" data-single><label className="input-field"><span>\{tr\("Context memory"\)\}<\/span><Select ariaLabel=\{tr\("Context memory"\)\} value=\{kv === 'fp16' \? 'fp16' : 'int8'\} options=\{KV_GGUF_CHOICES/);
  assert.match(models, /1\.7 GB at 128K/);
  assert.match(models, /< 1\.0 GB at 128K/);
  assert.match(models, /expert && \(!isHy4Selected \|\| isNemoSelected \|\| isGgufSelected \|\| isGlimmerSelected \|\| isDsv41Selected\) && vision !== 'no' \? <Select ariaLabel=\{tr\("Image encoder device"\)\}/);
});

test('pilot 1: hy4StampAutoDefaults & hy4AutoMigrate refresh stale auto-defaults while preserving explicit user_args', () => {
  const stamped = hy4StampAutoDefaults(ggufCfg, ['--vision-mode', 'cpu']);
  assert.equal(stamped.tuning_version, HY4_TUNING_VERSION);
  assert.deepEqual(stamped.user_args, ['--vision-mode', 'cpu']);
  assert.ok(stamped.auto_args.includes('--expert-vram'));
  assert.ok(!stamped.auto_args.includes('--vision-mode'));

  // Up-to-date config is untouched
  assert.equal(hy4AutoMigrate(stamped, ['--expert-vram', '20.0']).migrated, false);

  // Stale config refreshes --expert-vram and --context, but preserves explicit user --vision-mode cpu
  const stale = { ...stamped, tuning_version: 'hy40-legacy' };
  const { config: migrated, migrated: changed } = hy4AutoMigrate(stale, ['--context', '262144', '--expert-vram', '22.5', '--vision-mode', 'gpu']);
  assert.equal(changed, true);
  assert.equal(migrated.tuning_version, HY4_TUNING_VERSION);
  assert.equal(migrated.args[migrated.args.indexOf('--expert-vram') + 1], '22.5');
  assert.equal(migrated.args[migrated.args.indexOf('--context') + 1], '262144');
  assert.equal(migrated.args[migrated.args.indexOf('--vision-mode') + 1], 'cpu');
});

test('pilot 2: hy4SpeedHealth formats plain-English bottleneck diagnostics and other-app VRAM pressure warning', () => {
  const healthy = hy4SpeedHealth(ggufCfg, { expert_vram_hit_pct: 92, engram_tier: 'async NVMe', dfly_state: 'on', dfly_speedup: 2.3 });
  assert.equal(healthy.ok, true);
  assert.match(healthy.summary, /VRAM experts: 92% hit/);
  assert.match(healthy.summary, /Engram: async NVMe/);
  assert.match(healthy.summary, /KV: SWA ring 0\.99 GiB Q8_0/);
  assert.match(healthy.summary, /DFly2\.1: ON \(2\.3x\)/);
  assert.match(healthy.summary, /Vision: CPU \(0 VRAM\)/);

  const pressured = hy4SpeedHealth(ggufCfg, { expert_vram_hit_pct: 58, dfly_state: 'backoff', other_apps_vram_gib: 3.4 });
  assert.equal(pressured.ok, false);
  assert.equal(pressured.warnings.length, 1);
  assert.match(pressured.warnings[0], /3\.4 GiB VRAM used by other apps/);
  assert.match(pressured.summary, /DFly2\.1: backoff/);
});

test('delta check: Hy4.1 effort normalization supports no_think, low, high, max and quant quality notes are honest', async () => {
  assert.deepEqual(HY41_EFFORTS, ['no_think', 'low', 'high', 'max']);
  for (const off of ['none', 'off', 'no_think', false]) assert.equal(hy4NormalizeEffort(off), 'no_think');
  assert.equal(hy4NormalizeEffort('low'), 'low');
  assert.equal(hy4NormalizeEffort('low', { allowLow: false }), 'high');
  for (const high of ['medium', 'high', undefined]) assert.equal(hy4NormalizeEffort(high), 'high');
  for (const max of ['max', 'xhigh']) assert.equal(hy4NormalizeEffort(max), 'max');
  assert.equal(hy4NormalizeEffort('max', false), 'high');
  const { versionNote, HY4_CONTEXTS, HY4_PARALLEL_CHOICES: UI_PAR } = await bundle('./src/lib/native-catalog');
  assert.match(versionNote('Q4_K_M'), /Closest to BF16/i);
  assert.match(versionNote('IQ2_AH'), /Compact balanced/i);
  assert.match(versionNote('IQ2_CH'), /Compact tier/i);
  // Owner default confirmation: C1 (parallel=1) baseline with opt-in concurrency, full 4K..1M context scale
  assert.equal(HY4_DEFAULT_PARALLEL, 1);
  assert.deepEqual(HY4_PARALLEL_CHOICES, [1, 2, 4, 8]);
  assert.deepEqual([...UI_PAR], [1, 2, 4, 8]);
  assert.equal(HY4_MAX_CONTEXT, 1048576);
  assert.deepEqual(HY4_SERVER_CONTEXTS, [4096, 8192, 32768, 65536, 131072, 262144, 524288, 1048576]);
  assert.deepEqual([...HY4_CONTEXTS], [4096, 8192, 32768, 65536, 131072, 262144, 524288, 1048576]);
  const settingsSrc = src('src/components/NativeSettings.tsx');
  assert.match(settingsSrc, /isHy4Gguf && f\.id === 'parallel' \? HY4_PARALLEL_CHOICES/);
  assert.match(settingsSrc, /String\(value \?\? parallelDefault \?\? 1\)/);
});

test('official 2-level Hy4.1-Flash (tencent / ISTA-DASLab GSQ-RCO / Xylolabs) vs 4-level AngelSlim thinking wiring', () => {
  assert.deepEqual(HY41_OFFICIAL_EFFORTS, ['no_think', 'high']);
  assert.equal(isHy41TwoLevelModel('hy4-flash-gsq-rco-q3_k_s'), true);
  assert.equal(isHy41TwoLevelModel('hy4-flash-gsq-rco-q2_k_xl'), true);
  assert.equal(isHy41TwoLevelModel('hy4-flash-iq3_s'), true);
  assert.equal(isHy41TwoLevelModel('hy4-flash-iq2_ch'), false);
  assert.equal(isHy41TwoLevelModel('hy4-flash-q4_k_m'), false);

  // Live server-advertised reasoning_efforts overrides model-name heuristics
  assert.equal(isHy41TwoLevelInstance({ modelId: 'hy4-flash-iq2_ch', reasoningEfforts: ['no_think', 'high'] }), true);
  assert.equal(isHy41TwoLevelInstance({ modelId: 'hy4-flash-gsq-rco-q3_k_s', reasoningEfforts: ['no_think', 'low', 'high', 'max'] }), false);
  assert.equal(isHy41TwoLevelInstance({ modelId: 'hy4-flash-gsq-rco-q3_k_s' }), true);
  assert.equal(isHy41TwoLevelInstance({ modelId: 'hy4-flash-iq2_ch' }), false);

  // Direct chat effort mapping
  const gsqInst = { arch: 'hy4-flash', apiModelId: 'hy4-flash-gsq-rco-q3_k_s', metrics: { engine: { reasoning_efforts: ['no_think', 'high'] } } };
  assert.equal(hy41EffortWord('off', gsqInst), 'none');
  assert.equal(hy41EffortWord('low', gsqInst), 'high');
  assert.equal(hy41EffortWord('high', gsqInst), 'high');
  assert.equal(hy41EffortWord('max', gsqInst), 'high');

  const angelInst = { arch: 'hy4-flash', apiModelId: 'hy4-flash-iq2_ch', metrics: { engine: { reasoning_efforts: ['no_think', 'low', 'high', 'max'] } } };
  assert.equal(hy41EffortWord('off', angelInst), 'none');
  assert.equal(hy41EffortWord('low', angelInst), 'low');
  assert.equal(hy41EffortWord('high', angelInst), 'high');
  assert.equal(hy41EffortWord('max', angelInst), 'max');

  // Agent profile + llm-shape clamp 2-level GSQ-RCO cleanly to no_think/high while keeping AngelSlim 4-level
  const prof = buildProfile({
    proxyBase: 'http://127.0.0.1:4444/api/internal/agent-llm',
    local: [
      { id: 'gsq', label: 'GSQ', baseUrl: 'http://127.0.0.1:18501/v1', modelId: 'hy4-flash-gsq-rco-q3_k_s', arch: 'hy4-flash', context: 131072, reasoningEfforts: ['no_think', 'high'] },
      { id: 'ang', label: 'Angel', baseUrl: 'http://127.0.0.1:18502/v1', modelId: 'hy4-flash-iq2_ch', arch: 'hy4-flash', context: 131072, reasoningEfforts: ['no_think', 'low', 'high', 'max'] },
    ],
  });
  const gsqRoute = prof.routes.find(r => r.instanceId === 'gsq');
  const angRoute = prof.routes.find(r => r.instanceId === 'ang');
  assert.equal(gsqRoute.hy41TwoLevel, true);
  assert.equal(angRoute.hy41TwoLevel, undefined);
  const entries = JSON.parse(prof.patch.replace(/^#[^\n]*\n/, ''));
  const providers = entries.find(e => e.id === 'llm-pi-ai').config.providers;
  assert.deepEqual(providers[gsqRoute.route].models[0].reasoningEfforts, HY41_OFFICIAL_LOCAL_EFFORTS);
  assert.deepEqual(providers[angRoute.route].models[0].reasoningEfforts, HY41_LOCAL_EFFORTS);
  assert.deepEqual(prof.shapeTargetMeta[gsqRoute.shaped[0]], { hy4: true, hy41: true, hy41TwoLevel: true });
  assert.deepEqual(prof.shapeTargetMeta[angRoute.shaped[0]], { hy4: true, hy41: true });

  assert.equal(clampHy4Effort('low', { allowLow: false, allowMax: false }), 'high');
  assert.equal(clampHy4Effort('max', { allowLow: false, allowMax: false }), 'high');
  assert.equal(clampHy4Effort('off', { allowLow: false, allowMax: false }), 'no_think');
  const shaped2 = shapeBody({ model: 'hy4-flash-gsq-rco-q3_k_s', reasoning_effort: 'max', chat_template_kwargs: { reasoning_effort: 'low' }, messages: [] }, { hy4: true, hy41: true, hy41TwoLevel: true });
  assert.equal(shaped2.reasoning_effort, 'high');
  assert.equal(shaped2.chat_template_kwargs.reasoning_effort, 'high');

  const composer = src('src/components/ComposerControls.tsx');
  assert.match(composer, /const hy41OfficialEfforts = \['Off', 'High'\];/);
  assert.match(composer, /isHy41TwoLevel \? hy41OfficialEfforts : isHy41Active \? hy41Efforts/);
});
