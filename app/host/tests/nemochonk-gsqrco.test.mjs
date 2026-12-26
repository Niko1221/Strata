// NemoChonk-Nano-95B-A7B GSQ-RCO GGUF integration in App/Host: verified build metadata mirror,
// URL-swap-ready release switch, unified ncx pack-style vision flags (--vision / --vision-mode)
// for GSQ-RCO GGUFs while preserving --mmproj for legacy community GGUFs, and zero private URLs.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';
import {
  NEMOCHONK_MODELS, NEMOCHONK_GSQRCO_MODELS, NEMOCHONK_ALL_MODELS, NEMOCHONK_GSQRCO_FILES, NEMOCHONK_GSQRCO_SIZES, NEMOCHONK_GSQRCO_RELEASED,
  isNemochonkGsqrcoPath, nemochonkIsPack, nemochonkPictureArgs, nemochonkVisionSync, isNemochonkInstance,
} from '../server/nemochonk.mjs';

const root = join(import.meta.dirname, '..');
const bundle = async entry => {
  const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: root, loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json', '.svg': 'dataurl' } });
  const tmp = mkdtempSync(join(tmpdir(), 'strata-nemochonk-gsq-'));
  try { writeFileSync(join(tmp, 'mod.mjs'), out.outputFiles[0].text); return await import(pathToFileURL(join(tmp, 'mod.mjs')).href); } finally { rmSync(tmp, { recursive: true, force: true }); }
};
const python = readFileSync(join(root, '..', '..', 'terminal', 'strata_control', 'nemochonk_family.py'), 'utf8');
const sourcesJson = JSON.parse(readFileSync(join(root, '..', '..', 'terminal', 'data', 'nemochonk-sources.json'), 'utf8'));
const card = vram_gb => ({ vram_gb, usable: true });
const V = '/m/NemoChonk-Nano-95B-A7B-Vision.strata';

test('GSQ-RCO builds, filenames, sizes and release switch mirror Python and nemochonk-sources.json', async () => {
  const cat = await bundle('./src/lib/nemochonk-catalog');
  assert.deepEqual([...NEMOCHONK_GSQRCO_MODELS], ['GSQ-RCO-IQ3_S', 'GSQ-RCO-IQ3_XXS', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-IQ2_XS', 'GSQ-RCO-IQ2_XXS']);
  assert.deepEqual([...NEMOCHONK_ALL_MODELS], ['GSQ-RCO-IQ3_S', 'GSQ-RCO-IQ3_XXS', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-IQ2_XS', 'GSQ-RCO-IQ2_XXS', 'Ultra', 'Compact', 'CHiPS-Ultra', 'CHiPS-Compact']);
  assert.deepEqual([...NEMOCHONK_MODELS], ['Ultra', 'Compact', 'CHiPS-Ultra', 'CHiPS-Compact']);
  assert.deepEqual([...cat.NEMOCHONK_CHIPS_MODELS], ['CHiPS-Ultra', 'CHiPS-Compact']);
  assert.equal(cat.nemochonkVersionLabel('CHiPS-Ultra'), 'Kujirachan CHiPS · Ultra');
  assert.equal(cat.nemochonkVersionLabel('CHiPS-Compact'), 'Kujirachan CHiPS · Compact');
  assert.equal(cat.nemochonkVersionLabel('GSQ-RCO-IQ3_S'), 'GSQ-RCO · IQ3_S');
  assert.equal(cat.nemochonkVersionLabel('GSQ-RCO-IQ2_XXS'), 'GSQ-RCO · IQ2_XXS');
  assert.equal(cat.nemochonkVersionBadge('GSQ-RCO-IQ3_S'), 'Smartest GGUF');
  assert.equal(cat.nemochonkVersionBadge('GSQ-RCO-IQ2_XXS'), 'Smallest GGUF');
  assert.equal(cat.nemochonkVersionBadge('GSQ-RCO-IQ2_S'), 'Balanced');
  assert.equal(cat.nemochonkVersionLabel('Ultra'), 'Ultra');
  assert.deepEqual([...cat.NEMOCHONK_GSQRCO_MODELS], ['GSQ-RCO-IQ3_S', 'GSQ-RCO-IQ3_XXS', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-IQ2_XS', 'GSQ-RCO-IQ2_XXS']);
  assert.equal(NEMOCHONK_GSQRCO_RELEASED, true);
  assert.equal(cat.NEMOCHONK_GSQRCO_RELEASED, true);
  assert.equal(sourcesJson.gsqrco_released, true);
  assert.equal(sourcesJson.gsqrco_sources.length, 3);
  assert.match(sourcesJson.gsqrco_sources[0].base, /ISTA-DASLab\/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF\/resolve\/e91443894077fb5c48c426c242fe05e277bf9137/);
  assert.match(sourcesJson.gsqrco_sources[1].base, /ISTA-DASLab\/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF\/resolve\/main$/);
  assert.match(sourcesJson.gsqrco_sources[2].base, /modelscope\.cn\/models\/ISTA-DASLab\/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF\/resolve\/master$/);
  assert.match(python, /^GSQRCO_RELEASED = True/m);
  assert.match(python, /^GSQRCO_SOURCE_BASE = ""/m);

  const expected = {
    'GSQ-RCO-IQ3_S': { file: 'NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf', bytes: 39_965_122_144, trunkGib: 2.56, embdRamGib: 1.50, expertsGib: 33.16 },
    'GSQ-RCO-IQ3_XXS': { file: 'NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf', bytes: 37_009_231_456, trunkGib: 2.48, embdRamGib: 1.50, expertsGib: 30.49 },
    'GSQ-RCO-IQ2_S': { file: 'NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf', bytes: 34_051_706_464, trunkGib: 2.36, embdRamGib: 1.50, expertsGib: 27.86 },
    'GSQ-RCO-IQ2_XS': { file: 'NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf', bytes: 31_086_095_968, trunkGib: 2.20, embdRamGib: 1.50, expertsGib: 25.25 },
    'GSQ-RCO-IQ2_XXS': { file: 'NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf', bytes: 28_141_301_344, trunkGib: 2.18, embdRamGib: 1.50, expertsGib: 22.54 },
  };
  for (const [k, exp] of Object.entries(expected)) {
    assert.equal(NEMOCHONK_GSQRCO_FILES[k], exp.file);
    assert.equal(NEMOCHONK_GSQRCO_SIZES[k], exp.bytes);
    assert.equal(cat.NEMOCHONK_GSQRCO_META[k].file, exp.file);
    assert.equal(cat.NEMOCHONK_GSQRCO_META[k].bytes, exp.bytes);
    assert.equal(cat.NEMOCHONK_GSQRCO_META[k].trunkGib, exp.trunkGib);
    assert.equal(cat.NEMOCHONK_GSQRCO_META[k].embdRamGib, exp.embdRamGib);
    assert.equal(cat.NEMOCHONK_GSQRCO_META[k].expertsGib, exp.expertsGib);
    assert.equal(cat.isNemochonkGsqrcoModel(k), true);
    assert.ok(python.includes(exp.file), `${exp.file} in Python`);
    assert.equal(isNemochonkInstance({ model: `nemochonk-${k.toLowerCase()}` }), true);
  }
  assert.equal(cat.isNemochonkGsqrcoModel('Ultra'), false);
  assert.equal(cat.isNemochonkGsqrcoModel('Compact'), false);
});

test('GSQ-RCO GGUFs use unified ncx pack-style flags (--vision / --vision-mode), legacy GGUFs keep --mmproj', () => {
  for (const file of Object.values(NEMOCHONK_GSQRCO_FILES)) {
    const full = `/m/${file}`;
    assert.equal(isNemochonkGsqrcoPath(full), true, file);
    const cfg = { arch: 'nemochonk', exe: 'component:strata-nemochonk', args: ['--model', full, '--ctx', '131072'] };
    assert.equal(nemochonkIsPack(cfg), true, file);
    assert.deepEqual(nemochonkPictureArgs(cfg, V, 'cpu'), ['--vision', V, '--vision-mode', 'cpu']);
    assert.deepEqual(nemochonkPictureArgs(cfg, V, 'gpu'), ['--vision', V, '--vision-mode', 'gpu']);

    const syncedCpu = nemochonkVisionSync({ ...cfg, args: [...cfg.args, '--vision', V] }, card(16));
    assert.equal(syncedCpu.nemochonk_vision_device, 'cpu');
    assert.deepEqual(syncedCpu.args.slice(4), ['--vision', V, '--vision-mode', 'cpu']);

    assert.equal(nemochonkVisionSync({ ...cfg, args: [...cfg.args, '--vision', V] }, card(24)).nemochonk_vision_device, 'cpu');
    const syncedGpu = nemochonkVisionSync({ ...cfg, args: [...cfg.args, '--vision', V] }, card(40));
    assert.equal(syncedGpu.nemochonk_vision_device, 'gpu');
    assert.deepEqual(syncedGpu.args.slice(4), ['--vision', V, '--vision-mode', 'gpu']);
  }

  // Legacy community GGUF and companion files remain non-GSQ-RCO
  for (const no of ['/m/NemoChonk-Nano-95B-A7B-Preview-Q4_K_M.gguf', '/m/mtp-NemoChonk-GSQ-RCO.gguf', '/m/mmproj-NemoChonk-GSQ-RCO.gguf']) {
    assert.equal(isNemochonkGsqrcoPath(no), false, no);
  }
  const legacy = { arch: 'nemochonk', exe: 'component:strata-nemochonk', args: ['--model', '/m/NemoChonk-Nano-95B-A7B-Preview-Q4_K_M.gguf', '--ctx', '131072'] };
  assert.equal(nemochonkIsPack(legacy), false);
  assert.deepEqual(nemochonkPictureArgs(legacy, '/m/mmproj.gguf', 'cpu'), ['--mmproj', '/m/mmproj.gguf']);
});

test('no staging URLs exist in App NemoChonk modules', () => {
  const combined = (
    readFileSync(join(root, 'server', 'nemochonk.mjs'), 'utf8') +
    readFileSync(join(root, 'src', 'lib', 'nemochonk-catalog.ts'), 'utf8') +
    readFileSync(join(root, 'src', 'lib', 'nemochonk-pictures.ts'), 'utf8')
  ).toLowerCase();
  assert.ok(!combined.includes('huggingface.co/'), 'hardcoded HF repo URL must not appear in App modules');
});
