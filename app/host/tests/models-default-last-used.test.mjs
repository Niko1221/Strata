import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { createNativeControl } from '../server/native-control.mjs';

const here = p => fileURLToPath(new URL(p, import.meta.url));
const built = await build({ entryPoints: [here('../src/lib/models-param.ts')], bundle: true, write: false, platform: 'node', format: 'esm' });
const { initialModelSelection } = await import(`data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`);

const families = [
  { family: 'qwen', sizes: [{ id: 'iq3_s', model: 'IQ3_S' }, { id: 'q4_0', model: 'Q4_0', files_on_disk: true }] },
  { family: 'qwen4-35b-a3b', sizes: [{ id: 'qwen4-35b-a3b-ud-q4_k_xl', model: 'UD-Q4_K_XL' }, { id: 'qwen4-custom-ablit', model: 'UD-Q4_K_XL' }] },
];

test('current loaded instance wins over lastLoadedModel', () => {
  const pick = initialModelSelection(families, {
    currentModel: 'qwen4-35b-a3b-ud-q4_k_xl',
    lastLoadedModel: 'qwen4-custom-ablit',
    readyIds: new Set(['iq3_s', 'qwen4-custom-ablit']),
    recommendation: { family: 'qwen', model: 'IQ3_S' },
  });
  assert.deepEqual(pick, { family: 'qwen4-35b-a3b', sizeId: 'qwen4-35b-a3b-ud-q4_k_xl' });
});

test('lastLoadedModel wins over first installed model (e.g. Flash-Next)', () => {
  const pick = initialModelSelection(families, {
    currentModel: null,
    lastLoadedModel: 'qwen4-custom-ablit',
    readyIds: new Set(['iq3_s', 'qwen4-custom-ablit']),
    recommendation: { family: 'qwen', model: 'IQ3_S' },
  });
  assert.deepEqual(pick, { family: 'qwen4-35b-a3b', sizeId: 'qwen4-custom-ablit' });
});

test('stale or removed lastLoadedModel falls back to first installed ready model', () => {
  const pick = initialModelSelection(families, {
    currentModel: null,
    lastLoadedModel: 'deleted-model-id',
    readyIds: new Set(['iq3_s']),
    recommendation: { family: 'qwen4-35b-a3b', model: 'UD-Q4_K_XL' },
  });
  assert.deepEqual(pick, { family: 'qwen', sizeId: 'iq3_s' });
});

test('absent lastLoadedModel keeps installed -> files_on_disk -> recommendation -> first fallback', () => {
  assert.deepEqual(
    initialModelSelection(families, { readyIds: new Set(['qwen4-35b-a3b-ud-q4_k_xl']), recommendation: { family: 'qwen', model: 'IQ3_S' } }),
    { family: 'qwen4-35b-a3b', sizeId: 'qwen4-35b-a3b-ud-q4_k_xl' },
  );
  assert.deepEqual(
    initialModelSelection(families, { readyIds: new Set(), recommendation: { family: 'qwen4-35b-a3b', model: 'UD-Q4_K_XL' } }),
    { family: 'qwen', sizeId: 'q4_0' },
  );
  const noDisk = [{ family: 'qwen', sizes: [{ id: 'iq3_s', model: 'IQ3_S' }] }, { family: 'qwen4-35b-a3b', sizes: [{ id: 'q4', model: 'UD-Q4_K_XL' }] }];
  assert.deepEqual(
    initialModelSelection(noDisk, { readyIds: new Set(), recommendation: { family: 'qwen4-35b-a3b', model: 'UD-Q4_K_XL' } }),
    { family: 'qwen4-35b-a3b', sizeId: 'q4' },
  );
  assert.deepEqual(initialModelSelection(noDisk, { readyIds: new Set(), recommendation: null }), { family: 'qwen', sizeId: 'iq3_s' });
  assert.equal(initialModelSelection([], { readyIds: new Set() }), null);
});

test('NativeModels waits for installed list and passes lastLoadedModel into initialModelSelection', () => {
  const page = readFileSync(here('../src/components/NativeModels.tsx'), 'utf8');
  assert.match(page, /installedListPending\(native\)/);
  assert.match(page, /initialModelSelection\(families,\s*\{[\s\S]*lastLoadedModel:\s*native\.lastLoadedModel/);
});

test('createNativeControl exposes state().lastLoadedModel from saved native-host.json', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-last-loaded-'));
  try {
    writeFileSync(join(dir, 'native-host.json'), JSON.stringify({
      lastLoaded: { model: 'qwen4-35b-a3b-custom-abliterated', resourceProfile: 'work', vision: 'yes' },
      autoLoadLastModel: false,
    }));
    const ctl = createNativeControl({ directory: dir });
    assert.equal(ctl.state().lastLoadedModel, 'qwen4-35b-a3b-custom-abliterated');
    ctl.close();
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
