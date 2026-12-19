// 0.2.25: AngelSlim's Hy4-Flash GGUF builds in the app (NVIDIA only): the host's one test for both forms of Hy4-Flash, the Models page rows and the strings.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';
import { isHy4, isHy4Gguf, isHy4Family, isHy4GgufModel, hy4VisionShard, withoutHy4Vision, withoutHy4GgufDrafting, HY4_GGUF_MODELS } from '../server/hy4.mjs';

const root = join(import.meta.dirname, '..');
const bundle = async entry => {
  const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: root, loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json', '.tsx': 'tsx' }, logLevel: 'silent', banner: { js: "import { createRequire } from 'node:module'; const require = createRequire(import.meta.url);" } });
  const tmp = mkdtempSync(join(tmpdir(), 'strata-hy4-gguf-test-'));
  try { writeFileSync(join(tmp, 'mod.mjs'), out.outputFiles[0].text); return await import(pathToFileURL(join(tmp, 'mod.mjs')).href); } finally { rmSync(tmp, { recursive: true, force: true }); }
};
const src = path => readFileSync(join(root, path), 'utf8');

const strataCfg = { arch: 'hy4flash', exe: 'component:strata-hy4', args: ['--native', 'a.strata', '--engram', 'e.strata', '--max-context', '131072', '--vision', 'v.strata'] };
const ggufCfg = { arch: 'hy4-flash', exe: 'component:strata-engine', args: ['--native', 'Hy4-flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf', '--pack', 'p', '--context', '131072', '--expert-vram', '9.5', '--vision-shard', 'mmproj.gguf', '--mtp', '--draft-tokens', '3'], env: { STRATA_HY4_FLASH_KV: 'q8_0' }, parallel: 1 };

test('both forms of Hy4-Flash are one engine kind for the app: no Flash-Next option reaches either', () => {
  assert.equal(isHy4(strataCfg), true);
  assert.equal(isHy4(ggufCfg), true);
  assert.equal(isHy4Gguf(ggufCfg), true);
  assert.equal(isHy4Gguf(strataCfg), false);
  assert.equal(isHy4({ arch: 'qwen4exp', exe: 'component:strata-engine' }), false);
  assert.equal(isHy4Gguf({ arch: 'inkling2_loop' }), false);
  assert.equal(isHy4Family('hy4-flash'), true);
});

test('the GGUF builds are named as the Terminal names them', () => {
  assert.deepEqual(HY4_GGUF_MODELS, ['Q4_K_M_MTP_Q8_0', 'Q4_K_M_MTP_Q8_0_Prune25']);
  assert.equal(isHy4GgufModel('q4_k_m_mtp_q8_0'), true);
  assert.equal(isHy4GgufModel('Q4_K_M_MTP_Q8_0_Prune25'), true);
  assert.equal(isHy4GgufModel('SQ-64'), false);
  assert.equal(isHy4GgufModel(undefined), false);
  const python = readFileSync(join(root, '..', '..', 'terminal', 'strata_control', 'hy4_gguf.py'), 'utf8');
  for (const name of HY4_GGUF_MODELS) assert.ok(python.includes(`"${name}"`) || python.includes(`= "${name}"`), name);
});

test('the picture reader of a GGUF build is --vision-shard, of a .strata build --vision', () => {
  assert.equal(hy4VisionShard(strataCfg), 'v.strata');
  assert.equal(hy4VisionShard(ggufCfg), 'mmproj.gguf');
  assert.equal(hy4VisionShard({ ...ggufCfg, args: ['--native', 'm.gguf'] }), null);
  assert.equal(hy4VisionShard({ arch: 'qwen4exp', args: ['--vision', 'x'] }), null);
  assert.deepEqual(withoutHy4Vision(strataCfg.args), ['--native', 'a.strata', '--engram', 'e.strata', '--max-context', '131072']);
  assert.deepEqual(withoutHy4Vision(ggufCfg.args), ['--native', 'Hy4-flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf', '--pack', 'p', '--context', '131072', '--expert-vram', '9.5', '--mtp', '--draft-tokens', '3']);
});

test('drafting off takes the whole of a GGUF start\'s drafter out: --mtp with --draft-tokens, or Dfly', () => {
  assert.deepEqual(withoutHy4GgufDrafting(ggufCfg.args), ['--native', 'Hy4-flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf', '--pack', 'p', '--context', '131072', '--expert-vram', '9.5', '--vision-shard', 'mmproj.gguf']);
  assert.deepEqual(withoutHy4GgufDrafting(['--native', 'm.gguf', '--draft', 'dfly', '--draft-model', 'd.gguf', '--draft-max', '3', '--context', '8192']), ['--native', 'm.gguf', '--context', '8192']);
  assert.deepEqual(withoutHy4GgufDrafting(['--native', 'm.gguf']), ['--native', 'm.gguf']);
});

test('the Models page lists the GGUF builds in the Hy4-Flash group as "GGUF · NVIDIA", in the catalog\'s order (the full model first)', async () => {
  const { nativeCatalogModels, catalogVersionLabel } = await bundle('./src/lib/native-catalog');
  const size = (model, extra = {}) => ({ id: `hy4-flash-${model.toLowerCase()}`, model, about: '', download_gb: 100, ram_needed_gb: 128, experts_gb: 80, on_this_pc: null, installed: false, images: true, ...extra });
  const families = [{ family: 'hy4-flash', title: 'Tencent Hy4-Flash', about: '', experimental: false, images: true, sizes: [
    size('Q4_K_M_MTP_Q8_0', { format: 'gguf', gpu_vendor: 'nvidia' }), size('Q4_K_M_MTP_Q8_0_Prune25', { format: 'gguf', gpu_vendor: 'nvidia' }), size('SQ-64')] }];
  const group = nativeCatalogModels(families).find(g => g.family === 'hy4-flash');
  assert.deepEqual(group.sizes.map(s => s.model), ['SQ-64', 'Q4_K_M_MTP_Q8_0', 'Q4_K_M_MTP_Q8_0_Prune25']);        // the .strata builds keep their order; the GGUF ones follow in the catalog's order
  const labels = Object.fromEntries(group.sizes.map(s => [s.model, catalogVersionLabel(s)]));
  assert.equal(labels['Q4_K_M_MTP_Q8_0'], 'GGUF · NVIDIA · Full model');
  assert.equal(labels['Q4_K_M_MTP_Q8_0_Prune25'], 'GGUF · NVIDIA · Less RAM');
  assert.equal(labels['SQ-64'], 'Flagship');
});

test('a GGUF build with less RAM than it wants counts as "may run slower", and a PC with enough does not', async () => {
  const { versionFit } = await bundle('./src/lib/native-fit');
  const hw = { ram_gb: 100, vram_gb: 32, gpus: [{ index: 0, name: 'x', vram_gb: 32, usable: true, vendor: 'nvidia' }] };
  const v = level => ({ ram_needed_gb: 128, memory_gb: 128, fit_gb: 128, experts_gb: 80, hy4: { mode: 'near_resident_ssd', gguf: true, ram_need_gb: 128, fit: { level, suggest: null } } });
  assert.equal(versionFit(v('tight'), hw), 'ssd');
  assert.equal(versionFit(v('ok'), { ...hw, ram_gb: 192 }), 'fits');
});

test('the host sets up a GGUF build with the engine step, no drafting plan, and a context only when the person picked it', () => {
  const control = src('server/native-control.mjs');
  assert.match(control, /\(!isHy4Family\(args\.family\)\|\|isHy4GgufModel\(args\.model\)\)&&!isInklingFamily/, 'the same job makes sure the Strata engine is there');
  assert.match(control, /args\.contextChosen===true\?\{\}:\{context:undefined\}/, 'no context chosen: the engine\'s own fit');
  assert.match(control, /isHy4Gguf\(readJson\(configFile\)\)\)return null/, 'no Qwen draft pack is planned for a GGUF build');
  assert.match(control, /&&isHy4Gguf\(cfg\)&&Array\.isArray\(cfg\.args\)\)cfg\.args=withoutHy4GgufDrafting\(cfg\.args\)/);
  assert.match(control, /if\(isHy4Gguf\(config\)\)return asked\|\|shard\?/, 'a missing picture reader is not fetched as a .strata file');
  assert.match(src('server/native-settings.mjs'), /arch==='hy4flash'\|\|arch==='hy4-flash'/, 'the Qwen environment switches do not apply to it');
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
  const models = src('src/components/NativeModels.tsx');
  for (const k of keys.slice(3)) assert.ok(models.includes(catalogs.en[k].replace(/\{\d\}/g, '{')) || models.includes(catalogs.en[k].split('{0}')[0]), k);
  assert.ok(readdirSync(dir).includes('gtui-he.json'));
  assert.match(src('src/lib/native-catalog.ts'), /GGUF · NVIDIA/);
  assert.match(src('src/lib/native-catalog.ts'), /Q4_K_M_MTP_Q8_0:'Full model'/);
});

test('the Models page shows the GGUF RAM warning and its own Context memory choice (INT8 or FP16)', () => {
  const models = src('src/components/NativeModels.tsx');
  assert.match(models, /const isGgufSelected = selectedFamily\?\.family === HY4_FAMILY && selectedSize\?\.format === 'gguf'/);
  assert.match(models, /\{tr\(isGgufSelected \? <div className="native-field-grid" data-single><label className="input-field"><span>\{tr\("Context memory"\)\}<\/span><Select ariaLabel=\{tr\("Context memory"\)\} value=\{kv === 'fp16' \? 'fp16' : 'int8'\} options=\{KV_GGUF_CHOICES/);
  assert.equal(models.split('ariaLabel={tr("Native KV format")}').length, 2, 'the Flash-Next select is still the only one of its kind');
  assert.match(models, /selectedSize\?\.hy4\?\.fit\?\.level === 'tight'/);
  assert.match(models, /This build wants about \{0\} GB of RAM and this PC has \{1\} GB/);
});
