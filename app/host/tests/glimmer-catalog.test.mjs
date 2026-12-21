import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';
import {
  GLIMMER_ARCH,
  GLIMMER_FAMILY,
  GLIMMER_COMPONENT,
  GLIMMER_GSQ_BUILDS,
  GLIMMER_UNSLOTH_BUILDS,
  GLIMMER_MODELS,
  GLIMMER_CONTEXTS,
  GLIMMER_DEFAULT_CONTEXT,
  GLIMMER_PARALLEL_MAX,
  GLIMMER_SAMPLING,
  GLIMMER_EFFORTS,
  GLIMMER_DEFAULT_EFFORT,
  GLIMMER_VISION_GPU_MIN_GB,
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
  assert.deepEqual(GLIMMER_GSQ_BUILDS, ['GSQ-RCO-2.5', 'GSQ-RCO-2.75', 'GSQ-RCO-3.0', 'GSQ-RCO-3.25']);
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
  assert.ok(pyFam.includes('GSQ_REPO = '), '1-line GSQ_REPO constant present');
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
    args: ['--model', '2.5.gguf', '--ctx', '131072', '--parallel', '16', '--mmproj', 'mmproj.gguf', '--vision-mode', 'cpu'],
    glimmer_mmproj: 'mmproj.gguf',
    glimmer_draft: 'dflash.gguf',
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
  assert.equal(glimmerVisionShard(cfg), 'mmproj.gguf');
  assert.equal(nativeStrataVisionShard(cfg), 'mmproj.gguf');
  assert.deepEqual(withoutGlimmerVision(cfg.args), ['--model', '2.5.gguf', '--ctx', '131072', '--parallel', '16']);
  assert.deepEqual(withoutNativeStrataVision(cfg, cfg.args), ['--model', '2.5.gguf', '--ctx', '131072', '--parallel', '16']);

  const checked = checkRunConfig(JSON.stringify(cfg));
  assert.equal(checked.ok, true, JSON.stringify(checked.issues));
  assert.equal(checked.issues.filter(i => i.level === 'warning').length, 0, JSON.stringify(checked.issues));

  assert.equal(looksLikeStrataModelId('muse-glimmer-1.5-30b'), true);
  assert.equal(looksLikeStrataModelId('glimmer-gsq-rco-3.25'), true);
  assert.equal(sameModelName('muse-glimmer-1.5-30b-gsq-rco-3.25', 'glimmer-gsq-rco-3.25'), true);

  const refused = engineRefusal(
    { families: [{ family: 'glimmer', sizes: [{ id: 'glimmer-gsq-rco-2.5', model: 'GSQ-RCO-2.5', offered: false, offered_note: 'No Metal engine yet.', glimmer: { shipped: false } }] }] },
    'glimmer-gsq-rco-2.5',
    null,
  );
  assert.equal(refused, 'No Metal engine yet.');
});
