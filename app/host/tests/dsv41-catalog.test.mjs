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
  DSV41_BUILD_SIZES_GIB,
  DSV41_ENGRAM_IQ4_BYTES,
  DSV41_ENGRAM_IQ4_GIB,
  DSV41_ENGRAM_MXFP8_GIB,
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
  assert.deepEqual(DSV41_GSQ_BUILDS, ['GSQ-RCO-1.25', 'GSQ-RCO-1.5', 'GSQ-RCO-1.75', 'GSQ-RCO-2.0', 'GSQ-RCO-2.25']);
  assert.deepEqual(DSV41_BUILD_SIZES_GIB, {
    'GSQ-RCO-1.25': 80.7,
    'GSQ-RCO-1.5': 96.7,
    'GSQ-RCO-1.75': 112.7,
    'GSQ-RCO-2.0': 129.3,
    'GSQ-RCO-2.25': 144.8,
  });
  assert.equal(DSV41_ENGRAM_IQ4_BYTES, 110_595_290_400);
  assert.equal(DSV41_ENGRAM_IQ4_GIB, 103.0);
  assert.equal(DSV41_ENGRAM_MXFP8_GIB, 189.12);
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
    args: ['--model', '/m/1.25.gguf', '--engram', '/m/engram.gguf', '--dspark-gguf', '/m/dspark.gguf', '--mmproj', '/m/mmproj-Q8_0.gguf', '--vision-mode', 'cpu'],
    dsv41_engram: '/m/engram.gguf',
    dsv41_dspark: '/m/dspark.gguf',
    dsv41_mmproj: '/m/mmproj-Q8_0.gguf',
    dsv41_vision_device: 'cpu',
    reasoning_effort: 'high',
    port: 8080,
  };
  assert.ok(isDsv41(cfg));
  assert.ok(isDsv41Family('deepseek41'));
  assert.ok(isNativeStrata(cfg));
  assert.ok(isNativeStrataFamily('deepseek41'));
  assert.ok(isDsv41Instance({ arch: 'deepseek41', model: 'deepseek-v4.1-flash-gsq-rco-1.25' }));
  assert.equal(nativeStrataVisionShard(cfg), '/m/mmproj-Q8_0.gguf');
  assert.deepEqual(withoutNativeStrataVision(cfg, cfg.args), ['--model', '/m/1.25.gguf', '--engram', '/m/engram.gguf', '--dspark-gguf', '/m/dspark.gguf']);

  assert.ok(looksLikeStrataModelId('deepseek-v4.1-flash-gsq-rco-1.25'));
  assert.ok(looksLikeStrataModelId('deepseek41'));
  assert.ok(sameModelName('gsq-rco-1.25', 'deepseek-v4.1-flash-gsq-rco-1.25'));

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
