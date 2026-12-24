import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';
import {
  GLIMMER_ARCH,
  GLIMMER_FAMILY,
  GLIMMER_COMPONENT,
  GLIMMER_GSQ_REPO,
  GLIMMER_GSQ_REVISION,
  GLIMMER_GSQ_BUILDS,
  GLIMMER_GSQ_FILES,
  GLIMMER_UNSLOTH_BUILDS,
  GLIMMER_KUJIRACHAN_GSQ_REPO,
  GLIMMER_KUJIRACHAN_GSQ_REVISION,
  GLIMMER_KUJIRACHAN_GSQ_BUILDS,
  GLIMMER_KUJIRACHAN_GSQ_FILES,
  GLIMMER_KUJIRACHAN_UNSLOTH_REPO,
  GLIMMER_KUJIRACHAN_UNSLOTH_REVISION,
  GLIMMER_KUJIRACHAN_UNSLOTH_BUILDS,
  GLIMMER_KUJIRACHAN_UNSLOTH_FILES,
  GLIMMER_UEP1UP_REPO,
  GLIMMER_UEP1UP_REVISION,
  GLIMMER_UEP1UP_BUILDS,
  GLIMMER_UEP1UP_FILES,
  GLIMMER_MODELS,
  GLIMMER_DFLASH_FILE,
  GLIMMER_VISION_FILE,
  GLIMMER_VISION_BF16_FILE,
  GLIMMER_CONTEXTS,
  GLIMMER_DEFAULT_CONTEXT,
  GLIMMER_PARALLEL_MAX,
  GLIMMER_SAMPLING,
  GLIMMER_EFFORTS,
  GLIMMER_DEFAULT_EFFORT,
  GLIMMER_VISION_GPU_MIN_GB,
  glimmerDownloadUrl,
  isGlimmer,
  isGlimmerFamily,
  isGlimmerInstance,
  glimmerVisionDevice,
  glimmerVisionShard,
  withoutGlimmerVision,
  glimmerEffortChoice,
  glimmerEffortPatch,
  glimmerEffortWord,
} from '../server/glimmer.mjs';
import { isNativeStrata, isNativeStrataFamily, nativeStrataVisionShard, withoutNativeStrataVision } from '../server/native-strata.mjs';
import { checkRunConfig } from '../server/run-config-check.mjs';
import { engineRefusal } from '../server/engine-version.mjs';
import { looksLikeStrataModelId, sameModelName } from '../server/model-ids.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = resolve(HERE, '..', '..', '..');

test('Glimmer server constants match Python glimmer_family.py and glimmer_fit.py', () => {
  const pyFam = readFileSync(resolve(REPO, 'terminal/strata_control/glimmer_family.py'), 'utf8');
  const pyFit = readFileSync(resolve(REPO, 'terminal/strata_control/glimmer_fit.py'), 'utf8');
  const tsCat = readFileSync(resolve(REPO, 'app/host/src/lib/glimmer-catalog.ts'), 'utf8');

  assert.equal(GLIMMER_ARCH, 'muse-glimmer');
  assert.equal(GLIMMER_FAMILY, 'glimmer');
  assert.equal(GLIMMER_COMPONENT, 'strata-glimmer');
  assert.equal(GLIMMER_GSQ_REPO, 'ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF');
  assert.equal(GLIMMER_GSQ_REVISION, '50d3ef7c9a9df569ab7ada95cb9bd816bb9279e1');
  assert.deepEqual(GLIMMER_GSQ_BUILDS, ['GSQ-RCO-IQ2_XS', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-IQ3_XXS', 'GSQ-RCO-IQ3_S']);
  assert.equal(GLIMMER_DFLASH_FILE, 'dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf');
  assert.equal(GLIMMER_VISION_FILE, 'mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf');
  assert.equal(GLIMMER_VISION_BF16_FILE, 'mmproj-Muse-Glimmer-1.5-30B-BF16.gguf');
  assert.equal(Object.keys(GLIMMER_GSQ_FILES).length, 7);
  for (const [fname, pin] of Object.entries(GLIMMER_GSQ_FILES)) {
    assert.ok(pyFam.includes(fname), `missing ${fname} in glimmer_family.py`);
    assert.ok(pyFam.includes(pin.sha256), `missing sha256 for ${fname} in glimmer_family.py`);
    assert.equal(
      glimmerDownloadUrl(fname),
      `https://huggingface.co/${GLIMMER_GSQ_REPO}/resolve/${GLIMMER_GSQ_REVISION}/${fname}`,
    );
  }
  for (const q of ['GSQ-RCO-IQ2_XS', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-IQ3_XXS', 'GSQ-RCO-IQ3_S']) {
    assert.ok(pyFam.includes(`"${q}"`), `missing ${q} in glimmer_family.py`);
    assert.ok(tsCat.includes(`'${q}'`), `missing ${q} in glimmer-catalog.ts`);
  }
  for (const q of ['UD-Q4_K_XL', 'UD-Q5_K_XL', 'UD-Q6_K_XL', 'Q8_0', 'UD-IQ4_XS', 'NVFP4']) {
    assert.ok(GLIMMER_UNSLOTH_BUILDS.includes(q), `missing base Unsloth quant ${q}`);
    assert.ok(GLIMMER_MODELS.includes(q), `missing ${q} in GLIMMER_MODELS`);
    assert.ok(pyFam.includes(`"${q}"`), `missing ${q} in glimmer_family.py`);
    assert.ok(tsCat.includes(`'${q}'`), `missing ${q} in glimmer-catalog.ts`);
  }
  assert.deepEqual(GLIMMER_SAMPLING, { temperature: 1.0, top_p: 0.95, top_k: 64 });
  assert.deepEqual(GLIMMER_EFFORTS, ['low', 'medium', 'high', 'xhigh']);
  assert.equal(GLIMMER_DEFAULT_EFFORT, 'xhigh');
  assert.equal(GLIMMER_DEFAULT_CONTEXT, 131072);
  assert.equal(GLIMMER_PARALLEL_MAX, 64);
  assert.equal(GLIMMER_CONTEXTS[0], 4096);
  assert.equal(GLIMMER_CONTEXTS[GLIMMER_CONTEXTS.length - 1], 1048576);
  assert.equal(GLIMMER_VISION_GPU_MIN_GB, 23.5);
  assert.equal(pyFam.match(/GSQ_REPO\s*=\s*"([^"]+)"/)?.[1], GLIMMER_GSQ_REPO, 'official ISTA-DASLab GSQ_REPO present');
  assert.equal(pyFam.match(/GSQ_REVISION\s*=\s*"([^"]+)"/)?.[1], GLIMMER_GSQ_REVISION, 'official ISTA-DASLab GSQ_REVISION present');
  assert.ok(pyFit.includes('def fit_row('), 'glimmer_fit.fit_row present');

  // Pin GLIMMER_ROW_KEYS between TS catalog and Python glimmer_fit.fit_row
  const m = /export const GLIMMER_ROW_KEYS = \[([\s\S]*?)\] as const;/.exec(tsCat);
  assert.ok(m, 'GLIMMER_ROW_KEYS found in glimmer-catalog.ts');
  const keys = [...m[1].matchAll(/'([^']+)'/g)].map(x => x[1]);
  assert.ok(keys.length >= 20);
  for (const k of keys) {
    assert.ok(pyFit.includes(`"${k}":`), `glimmer_fit.py fit_row missing key ${k}`);
  }
});

test('Glimmer vision placement defaults CPU on < 22 GB discrete cards and GPU on >= 24 GB / UMA with override', () => {
  assert.equal(glimmerVisionDevice({ vram_gb: 8 }), 'cpu');
  assert.equal(glimmerVisionDevice({ vram_gb: 12 }), 'cpu');
  assert.equal(glimmerVisionDevice({ vram_gb: 16 }), 'cpu');
  assert.equal(glimmerVisionDevice({ vram_gb: 20 }), 'cpu');
  assert.equal(glimmerVisionDevice({ vram_gb: 22 }), 'cpu');
  assert.equal(glimmerVisionDevice({ vram_gb: 24 }), 'gpu');
  assert.equal(glimmerVisionDevice({ vram_gb: 32 }), 'gpu');
  assert.equal(glimmerVisionDevice({ vram_gb: 16, uma: true }), 'gpu');
  assert.equal(glimmerVisionDevice({ unified_gb: 119 }), 'gpu');
  // Explicit overrides always win
  assert.equal(glimmerVisionDevice({ vram_gb: 12 }, 'gpu'), 'gpu');
  assert.equal(glimmerVisionDevice({ vram_gb: 32 }, 'cpu'), 'cpu');
});

test('Glimmer effort mapping, native-strata helpers, model IDs, and run-config validation', () => {
  assert.equal(glimmerEffortWord('low'), 'low');
  assert.equal(glimmerEffortWord('medium'), 'medium');
  assert.equal(glimmerEffortWord('high'), 'high');
  assert.equal(glimmerEffortWord('xhigh'), 'xhigh');
  assert.equal(glimmerEffortWord('max'), 'xhigh');
  assert.equal(glimmerEffortWord(undefined), 'xhigh');
  assert.equal(glimmerEffortChoice({}), 'xhigh');
  assert.equal(glimmerEffortChoice({ reasoning_effort: 'medium' }), 'medium');
  assert.deepEqual(glimmerEffortPatch('xhigh'), { reasoning_effort: null });
  assert.deepEqual(glimmerEffortPatch('medium'), { reasoning_effort: 'medium' });

  const cfg = {
    exe: 'component:strata-glimmer',
    arch: 'muse-glimmer',
    args: ['--model', 'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf', '--ctx', '131072', '--parallel', '16', '--mmproj', GLIMMER_VISION_FILE, '--vision-mode', 'cpu'],
    glimmer_mmproj: GLIMMER_VISION_FILE,
    glimmer_draft: GLIMMER_DFLASH_FILE,
    glimmer_vision_device: 'cpu',
    reasoning_effort: 'xhigh',
    parallel: 64,
    sampling: { temperature: 1.0, top_p: 0.95, top_k: 64 },
  };
  assert.equal(isGlimmer(cfg), true);
  assert.equal(isGlimmerFamily('glimmer'), true);
  assert.equal(isGlimmerInstance({ arch: 'muse-glimmer' }), true);
  assert.equal(isNativeStrata(cfg), true);
  assert.equal(isNativeStrataFamily('glimmer'), true);
  assert.equal(glimmerVisionShard(cfg), GLIMMER_VISION_FILE);
  assert.equal(nativeStrataVisionShard(cfg), GLIMMER_VISION_FILE);
  assert.deepEqual(withoutGlimmerVision(cfg.args), ['--model', 'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf', '--ctx', '131072', '--parallel', '16']);
  assert.deepEqual(withoutNativeStrataVision(cfg, cfg.args), ['--model', 'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf', '--ctx', '131072', '--parallel', '16']);

  const checked = checkRunConfig(JSON.stringify(cfg));
  assert.equal(checked.ok, true, JSON.stringify(checked.issues));
  assert.equal(checked.issues.filter(i => i.level === 'warning').length, 0, JSON.stringify(checked.issues));

  assert.equal(looksLikeStrataModelId('muse-glimmer-1.5-30b'), true);
  assert.equal(looksLikeStrataModelId('glimmer-gsq-rco-iq3_s'), true);
  assert.equal(sameModelName('muse-glimmer-1.5-30b-gsq-rco-iq3_s', 'glimmer-gsq-rco-iq3_s'), true);

  const refused = engineRefusal(
    { families: [{ family: 'glimmer', sizes: [{ id: 'glimmer-gsq-rco-iq2_xs', model: 'GSQ-RCO-IQ2_XS', offered: false, offered_note: 'No Metal engine yet.', glimmer: { shipped: false } }] }] },
    'glimmer-gsq-rco-iq2_xs',
    null,
  );
  assert.equal(refused, 'No Metal engine yet.');
});

test('Kujirachan CHiPS-Abliterated Glimmer GSQ-RCO and Unsloth repos mirror Python pins and download URLs', () => {
  const pyFam = readFileSync(resolve(REPO, 'terminal/strata_control/glimmer_family.py'), 'utf8');
  const tsCat = readFileSync(resolve(REPO, 'app/host/src/lib/glimmer-catalog.ts'), 'utf8');

  assert.equal(GLIMMER_KUJIRACHAN_GSQ_REPO, 'Kujirachan/Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-GGUF');
  assert.equal(GLIMMER_KUJIRACHAN_GSQ_REVISION, '9e3e604a7b647394e010210f46a21a3c8cc1be33');
  assert.equal(GLIMMER_KUJIRACHAN_UNSLOTH_REPO, 'Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF');
  assert.equal(GLIMMER_KUJIRACHAN_UNSLOTH_REVISION, 'aabba3b4719fd57174013a62edaf77c0accb6708');
  assert.deepEqual(GLIMMER_KUJIRACHAN_GSQ_BUILDS, ['GSQ-RCO-CHiPS-IQ2_XS', 'GSQ-RCO-CHiPS-IQ2_S', 'GSQ-RCO-CHiPS-IQ3_XXS', 'GSQ-RCO-CHiPS-IQ3_S']);
  assert.deepEqual(GLIMMER_KUJIRACHAN_UNSLOTH_BUILDS, ['CHiPS-NVFP4', 'CHiPS-UD-Q4_K_XL', 'CHiPS-UD-IQ4_XS', 'CHiPS-UD-Q5_K_XL', 'CHiPS-UD-Q6_K_XL', 'CHiPS-Q8_0', 'CHiPS-BF16']);

  for (const [fname, pin] of Object.entries(GLIMMER_KUJIRACHAN_GSQ_FILES)) {
    assert.ok(pyFam.includes(fname), `missing ${fname} in glimmer_family.py`);
    assert.ok(pyFam.includes(pin.sha256), `missing sha256 for ${fname} in glimmer_family.py`);
    assert.equal(
      glimmerDownloadUrl(fname),
      `https://huggingface.co/${GLIMMER_KUJIRACHAN_GSQ_REPO}/resolve/${GLIMMER_KUJIRACHAN_GSQ_REVISION}/${fname}`,
    );
  }
  for (const [fname, pin] of Object.entries(GLIMMER_KUJIRACHAN_UNSLOTH_FILES)) {
    assert.ok(pyFam.includes(fname), `missing ${fname} in glimmer_family.py`);
    assert.ok(pyFam.includes(pin.sha256), `missing sha256 for ${fname} in glimmer_family.py`);
    assert.equal(
      glimmerDownloadUrl(fname),
      `https://huggingface.co/${GLIMMER_KUJIRACHAN_UNSLOTH_REPO}/resolve/${GLIMMER_KUJIRACHAN_UNSLOTH_REVISION}/${fname}`,
    );
  }
  for (const b of [...GLIMMER_KUJIRACHAN_GSQ_BUILDS, ...GLIMMER_KUJIRACHAN_UNSLOTH_BUILDS]) {
    assert.ok(GLIMMER_MODELS.includes(b), `missing ${b} in GLIMMER_MODELS`);
    assert.ok(tsCat.includes(`'${b.toUpperCase()}'`), `missing ${b.toUpperCase()} in GLIMMER_ORDER`);
    assert.equal(looksLikeStrataModelId(`glimmer-${b.toLowerCase()}`), true);
  }
});

test('uep1up JA-EN Abliterated Glimmer repo mirrors Python pins and download URLs', () => {
  const pyFam = readFileSync(resolve(REPO, 'terminal/strata_control/glimmer_family.py'), 'utf8');
  const tsCat = readFileSync(resolve(REPO, 'app/host/src/lib/glimmer-catalog.ts'), 'utf8');

  assert.equal(GLIMMER_UEP1UP_REPO, 'uep1up/Muse-Glimmer-1.5-30B-JA-EN-Abliterated-GGUF');
  assert.equal(GLIMMER_UEP1UP_REVISION, '81434ffb92297021d3b6d1d8d14852784df36d0d');
  assert.deepEqual(GLIMMER_UEP1UP_BUILDS, [
    'GSQ-RCO-JA-EN-IQ2_XS',
    'GSQ-RCO-JA-EN-IQ2_S',
    'GSQ-RCO-JA-EN-IQ3_XXS',
    'GSQ-RCO-JA-EN-IQ3_S',
    'JA-EN-IQ2_M',
    'JA-EN-Dyn-Q3_K_XL',
    'JA-EN-QAT-Q4_K',
    'JA-EN-Dyn-Q5_K_XL',
    'JA-EN-Q8_0',
  ]);

  for (const [fname, pin] of Object.entries(GLIMMER_UEP1UP_FILES)) {
    assert.ok(pyFam.includes(fname), `missing ${fname} in glimmer_family.py`);
    assert.ok(pyFam.includes(pin.sha256), `missing sha256 for ${fname} in glimmer_family.py`);
    assert.equal(
      glimmerDownloadUrl(fname),
      `https://huggingface.co/${GLIMMER_UEP1UP_REPO}/resolve/${GLIMMER_UEP1UP_REVISION}/${fname}`,
    );
  }
  for (const b of GLIMMER_UEP1UP_BUILDS) {
    assert.ok(GLIMMER_MODELS.includes(b), `missing ${b} in GLIMMER_MODELS`);
    assert.ok(tsCat.includes(`'${b.toUpperCase()}'`), `missing ${b.toUpperCase()} in GLIMMER_ORDER`);
    assert.equal(looksLikeStrataModelId(`glimmer-${b.toLowerCase()}`), true);
  }
});
