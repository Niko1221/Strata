import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { transform } from 'esbuild';

const source = readFileSync(new URL('../src/lib/composer-model.ts', import.meta.url), 'utf8');
const { code } = await transform(source, { loader: 'ts', format: 'esm' });
const { sidebarModel } = await import('data:text/javascript;base64,' + Buffer.from(code).toString('base64'));

const local = { modelName: 'Qwen', modelQuant: 'Q4', family: 'qwen', modelState: { status: 'Loading', loaded: false } };
const resident = { label: 'MoE-4', phase: 'ready', phaseLabel: '常駐中', cards: [{ index: 1 }, { index: 0 }] };

test('a selected API keeps its name and connection through native loading, Muse chat and benchmarks', () => {
  const chosen = { ...local, modelName: 'API model', modelQuant: 'My endpoint' };
  for (const muse of [null, resident, { ...resident, phase: 'generating', phaseLabel: 'Running' }]) {
    const selected = sidebarModel(chosen, true, muse);
    assert.equal(selected.modelName, 'API model');
    assert.equal(selected.modelQuant, 'My endpoint');
    assert.equal(selected.modelState.loaded, true);
    assert.equal(selected.modelState.status, 'Ready');
    assert.equal(selected.family, undefined);
  }
});

test('resident and running Muse keep display card order and permit the working-chat line', () => {
  for (const phase of ['ready', 'generating']) {
    const selected = sidebarModel(local, false, { ...resident, phase });
    assert.equal(selected.modelState.loaded, true);
    assert.equal(selected.modelName, 'Muse-Glimmer · MoE-4');
    assert.equal(selected.modelQuant, '常駐中 · GPU 1 → GPU 0');
    assert.equal(selected.family, undefined);
  }
  assert.equal(sidebarModel(local, false, null), local);
});

test('a transitional or failed resident keeps its own phase without a dangling GPU separator', () => {
  for (const phase of ['loading', 'stopping', 'error']) {
    const selected = sidebarModel(local, false, { ...resident, phase, phaseLabel: phase, cards: [] });
    assert.equal(selected.modelState.loaded, false);
    assert.equal(selected.modelState.phaseLine, phase);
    assert.equal(selected.modelQuant, phase);
  }
});
