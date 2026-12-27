import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  DSV41_ARCH,
  DSV41_FAMILY,
  DSV41_COMPONENT,
  DSV41_GSQ_REPO,
  DSV41_GSQ_BUILDS,
  DSV41_DEFAULT_BUILD,
  DSV41_BUILD_SHARDS,
  DSV41_BUILD_FILES,
  DSV41_BUILD_SIZES_GIB,
  DSV41_ENGRAM_IQ4_BYTES,
  DSV41_ENGRAM_IQ4_GIB,
  DSV41_ENGRAM_MXFP8_GIB,
  DSV41_DSPARK_FILE,
  DSV41_VISION_FILE,
  DSV41_VISION_BF16_FILE,
  DSV41_SAMPLING,
  DSV41_VISION_GIB,
  DSV41_VISION_GPU_MIN_GB,
  isDsv41,
  isDsv41Family,
  isDsv41Instance,
  dsv41VisionDevice,
  dsv41PictureArgs,
  dsv41EffortWord,
} from '../server/dsv41.mjs';
import { isNativeStrata, isNativeStrataFamily, nativeStrataVisionShard, withoutNativeStrataVision } from '../server/native-strata.mjs';
import { looksLikeStrataModelId, sameModelName } from '../server/model-ids.mjs';
import { checkRunConfig } from '../server/run-config-check.mjs';

const hostRoot = dirname(dirname(fileURLToPath(import.meta.url)));
const repoRoot = dirname(dirname(hostRoot));

test('DSV41 server constants match Python dsv41_family.py and dsv41_fit.py', () => {
  assert.equal(DSV41_ARCH, 'deepseek41');
  assert.equal(DSV41_FAMILY, 'deepseek41');
  assert.equal(DSV41_COMPONENT, 'strata-dsv41');
  assert.equal(DSV41_GSQ_REPO, 'ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF');
  assert.deepEqual(DSV41_GSQ_BUILDS, ['GSQ-RCO-IQ1_S', 'GSQ-RCO-IQ1_M', 'GSQ-RCO-IQ2_XXS']);
  assert.equal(DSV41_DEFAULT_BUILD, 'GSQ-RCO-IQ1_S');
  for (const b of DSV41_GSQ_BUILDS) {
    assert.equal(DSV41_BUILD_SHARDS[b].length, 5);
    assert.equal(DSV41_BUILD_FILES[b], DSV41_BUILD_SHARDS[b][0]);
    assert.ok(DSV41_BUILD_FILES[b].endsWith('-00001-of-00005.gguf'));
  }
  assert.deepEqual(DSV41_BUILD_SIZES_GIB, {
    'GSQ-RCO-IQ1_S': 96.71,
    'GSQ-RCO-IQ1_M': 112.73,
    'GSQ-RCO-IQ2_XXS': 129.27,
  });
  assert.equal(DSV41_ENGRAM_IQ4_BYTES, 110_595_290_720);
  assert.equal(DSV41_ENGRAM_IQ4_GIB, 103.0);
  assert.equal(DSV41_ENGRAM_MXFP8_GIB, 189.12);
  assert.equal(DSV41_DSPARK_FILE, 'dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf');
  assert.equal(DSV41_VISION_FILE, 'mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf');
  assert.equal(DSV41_VISION_BF16_FILE, 'mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf');
  assert.deepEqual(DSV41_SAMPLING, { temperature: 1.0, top_p: 1.0 });
  assert.equal(DSV41_VISION_GIB, 0.48);
  assert.equal(DSV41_VISION_GPU_MIN_GB, 23.5);

  const fitPy = readFileSync(join(repoRoot, 'terminal', 'strata_control', 'dsv41_fit.py'), 'utf8');
  const catTs = readFileSync(join(hostRoot, 'src', 'lib', 'dsv41-catalog.ts'), 'utf8');
  const m = catTs.match(/export const DSV41_ROW_KEYS = \[([\s\S]*?)\] as const;/);
  assert.ok(m, 'DSV41_ROW_KEYS missing');
  const keys = [...m[1].matchAll(/'([^']+)'/g)].map(x => x[1]);
  assert.ok(keys.length >= 20);
  for (const k of keys) {
    assert.ok(fitPy.includes(`"${k}":`), `dsv41_fit.py missing pinned key ${k}`);
  }
});

test('DSV41 vision placement defaults CPU on < 22 GB discrete cards and GPU on >= 24 GB / UMA with override', () => {
  assert.equal(dsv41VisionDevice({ vram_gb: 12 }, null), 'cpu');
  assert.equal(dsv41VisionDevice({ vram_gb: 16 }, null), 'cpu');
  assert.equal(dsv41VisionDevice({ vram_gb: 20 }, null), 'cpu');
  assert.equal(dsv41VisionDevice({ vram_gb: 24 }, null), 'gpu');
  assert.equal(dsv41VisionDevice({ vram_gb: 32 }, null), 'gpu');
  assert.equal(dsv41VisionDevice({ vram_gb: 16, uma: true }, null), 'gpu');
  assert.equal(dsv41VisionDevice({ vendor: 'apple', unified_gb: 64 }, null), 'gpu');
  assert.equal(dsv41VisionDevice({ vram_gb: 12 }, 'gpu'), 'gpu');
  assert.equal(dsv41VisionDevice({ vram_gb: 32 }, 'cpu'), 'cpu');
  assert.deepEqual(dsv41PictureArgs('/m/mmproj-Q8_0.gguf', 'cpu'), ['--mmproj', '/m/mmproj-Q8_0.gguf', '--vision-mode', 'cpu']);
  assert.deepEqual(dsv41PictureArgs('/m/mmproj-Q8_0.gguf', 'gpu'), ['--mmproj', '/m/mmproj-Q8_0.gguf', '--vision-mode', 'gpu', '--vision-resident']);
});

test('DSV41 effort mapping, native-strata helpers, model IDs, and run-config validation', () => {
  assert.equal(dsv41EffortWord('off'), 'none');
  assert.equal(dsv41EffortWord('low'), 'low');
  assert.equal(dsv41EffortWord('medium'), 'medium');
  assert.equal(dsv41EffortWord('high'), 'high');
  assert.equal(dsv41EffortWord('max'), 'max');
  assert.equal(dsv41EffortWord('xhigh'), 'max');

  const cfg = {
    exe: 'component:strata-dsv41',
    arch: 'deepseek41',
    args: [
      '--model', `/m/${DSV41_BUILD_FILES['GSQ-RCO-IQ1_S']}`,
      '--engram', '/m/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf',
      '--dspark-gguf', `/m/${DSV41_DSPARK_FILE}`,
      '--mmproj', `/m/${DSV41_VISION_FILE}`,
      '--vision-mode', 'cpu',
    ],
    dsv41_engram: '/m/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf',
    dsv41_dspark: `/m/${DSV41_DSPARK_FILE}`,
    dsv41_mmproj: `/m/${DSV41_VISION_FILE}`,
    dsv41_vision_device: 'cpu',
    reasoning_effort: 'high',
    port: 8080,
  };
  assert.ok(isDsv41(cfg));
  assert.ok(isDsv41Family('deepseek41'));
  assert.ok(isNativeStrata(cfg));
  assert.ok(isNativeStrataFamily('deepseek41'));
  assert.ok(isDsv41Instance({ arch: 'deepseek41', model: 'deepseek-v4.1-flash-gsq-rco-iq1_s' }));
  assert.equal(nativeStrataVisionShard(cfg), `/m/${DSV41_VISION_FILE}`);
  assert.deepEqual(withoutNativeStrataVision(cfg, cfg.args), [
    '--model', `/m/${DSV41_BUILD_FILES['GSQ-RCO-IQ1_S']}`,
    '--engram', '/m/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf',
    '--dspark-gguf', `/m/${DSV41_DSPARK_FILE}`,
  ]);

  assert.ok(looksLikeStrataModelId('deepseek-v4.1-flash-gsq-rco-iq1_s'));
  assert.ok(looksLikeStrataModelId('deepseek41'));
  assert.ok(sameModelName('gsq-rco-iq1_s', 'deepseek-v4.1-flash-gsq-rco-iq1_s'));

  const checked = checkRunConfig(JSON.stringify(cfg));
  assert.equal(checked.ok, true, JSON.stringify(checked.issues));
});

test('no private staging URLs or third-party fork names in DSV41 App modules', () => {
  const combined = (
    readFileSync(join(hostRoot, 'server', 'dsv41.mjs'), 'utf8') +
    readFileSync(join(hostRoot, 'src', 'lib', 'dsv41-catalog.ts'), 'utf8')
  ).toLowerCase();
  for (const banned of ['ca92cfea', 'tmp-dec-26', 'basalt']) {
    assert.ok(!combined.includes(banned), `${banned} must not appear`);
  }
});
