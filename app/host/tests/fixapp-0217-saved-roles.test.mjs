// 0217 lane FIX-APP, #6117: the Graphics cards box showed "Recommended" (both cards) while the Load kept the one card the model's run config named, and the box
// flipped to "Your choice" afterwards. The page now shows the roles the run config holds (gpu_roles); the server hands them over with the installed model.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { transform } from 'esbuild';
import { nativeFixture } from './helpers/native-fixture.mjs';

const { code } = await transform(await readFile(new URL('../src/lib/gpu-roles.ts', import.meta.url), 'utf8'), { loader: 'ts', format: 'esm' });
const R = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
const CARDS = [{ index: 0, name: 'RTX 3060', vram_gb: 12 }, { index: 1, name: 'RTX 5060 Ti', vram_gb: 16 }];

test('savedRoles reads the roles the run config holds, for the cards this PC has', () => {
  assert.deepEqual(R.savedRoles({ 0: 'main', 1: 'off' }, CARDS), { 0: 'main', 1: 'off' });
  assert.deepEqual(R.savedRoles({ 0: 'helper', 1: 'main' }, CARDS), { 0: 'helper', 1: 'main' });
});

test('savedRoles is null when the file has none, names the wrong cards, or has no single Main', () => {
  assert.equal(R.savedRoles(undefined, CARDS), null);
  assert.equal(R.savedRoles({ 0: 'main' }, CARDS), null);                          // a card of this PC is missing from the file
  assert.equal(R.savedRoles({ 0: 'main', 1: 'main' }, CARDS), null);               // two Mains
  assert.equal(R.savedRoles({ 0: 'helper', 1: 'off' }, CARDS), null);              // no Main
  assert.equal(R.savedRoles({ 0: 'main', 1: 'sideways' }, CARDS), null);
  assert.equal(R.savedRoles({ 0: 'main' }, CARDS.slice(0, 1)), null);              // one card: no roles box
});

test('the installed model carries the roles of its run config', async () => {
  const f = nativeFixture();
  try {
    const path = join(f.repo, 'strata-iq2_xs.json');
    const config = JSON.parse(await readFile(path, 'utf8'));
    await writeFile(path, JSON.stringify({ ...config, gpu: 1, gpu_roles: { 0: 'off', 1: 'main' } }));
    await f.control.refresh(true);
    const entry = f.control.state().installed.models.find(m => m.model === 'iq2_xs');
    assert.deepEqual(entry.gpuRoles, { 0: 'off', 1: 'main' });
    await writeFile(path, JSON.stringify({ ...config }));
    await f.control.refresh(true);
    assert.equal(f.control.state().installed.models.find(m => m.model === 'iq2_xs').gpuRoles, undefined);
  } finally { await f.cleanup(); }
});

test('savedRoles falls back to valid legacy gpu and gpu_order when modern gpu_roles are absent or unusable', () => {
  assert.deepEqual(R.savedRoles(undefined, CARDS, 0), { 0: 'main', 1: 'off' });
  assert.deepEqual(R.savedRoles(null, CARDS, 1), { 0: 'off', 1: 'main' });
  assert.deepEqual(R.savedRoles(undefined, CARDS, [1, 0], 'as_given'), { 0: 'main', 1: 'helper' });
  assert.deepEqual(R.savedRoles(undefined, CARDS, [0, 1], 'as_given'), { 0: 'helper', 1: 'main' });
  assert.deepEqual(R.savedRoles(undefined, CARDS, [1, 0]), R.fromLegacy([1, 0], CARDS));
  assert.deepEqual(R.savedRoles(undefined, CARDS, '1, 0', 'as_given'), { 0: 'main', 1: 'helper' });
  assert.deepEqual(R.savedRoles(undefined, CARDS, '0'), { 0: 'main', 1: 'off' });

  // Modern gpu_roles takes precedence when valid; invalid/incomplete modern roles fall back to legacy
  assert.deepEqual(R.savedRoles({ 0: 'off', 1: 'main' }, CARDS, 0), { 0: 'off', 1: 'main' });
  assert.deepEqual(R.savedRoles({ 0: 'helper', 1: 'main' }, CARDS, [1, 0], 'as_given'), { 0: 'helper', 1: 'main' });
  assert.deepEqual(R.savedRoles({ 0: 'main' }, CARDS, 0), { 0: 'main', 1: 'off' });
  assert.deepEqual(R.savedRoles({ 0: 'main', 1: 'main' }, CARDS, [1, 0], 'as_given'), { 0: 'main', 1: 'helper' });
  assert.deepEqual(R.savedRoles({ 0: 'helper', 1: 'off' }, CARDS, '0'), { 0: 'main', 1: 'off' });
  assert.deepEqual(R.savedRoles({ 0: 'main', 1: 'sideways' }, CARDS, 1), { 0: 'off', 1: 'main' });
});

test('savedRoles returns null when legacy gpu is absent, invalid, or names cards not on this PC', () => {
  assert.equal(R.savedRoles(undefined, CARDS, undefined), null);
  assert.equal(R.savedRoles(undefined, CARDS, null), null);
  assert.equal(R.savedRoles(undefined, CARDS, ''), null);
  assert.equal(R.savedRoles(undefined, CARDS, '   '), null);
  assert.equal(R.savedRoles(undefined, CARDS, []), null);
  assert.equal(R.savedRoles({ 0: 'off', 1: 'off' }, CARDS, []), null);
  assert.equal(R.savedRoles(undefined, CARDS, 2), null);
  assert.equal(R.savedRoles(undefined, CARDS, [0, 2], 'as_given'), null);
  assert.equal(R.savedRoles(undefined, CARDS, '0, 2', 'as_given'), null);
  assert.equal(R.savedRoles(undefined, CARDS, [0, 0], 'as_given'), null);
  assert.equal(R.savedRoles(undefined, CARDS, '0,0', 'as_given'), null);
  assert.equal(R.savedRoles(undefined, CARDS, 'bad'), null);
  assert.equal(R.savedRoles(undefined, CARDS, '0,'), null);
  assert.equal(R.savedRoles(undefined, CARDS, -1), null);
  assert.equal(R.savedRoles(undefined, CARDS, false), null);
  assert.equal(R.savedRoles(undefined, CARDS, [false]), null);
  assert.equal(R.savedRoles(undefined, CARDS.slice(0, 1), 0), null);
});

test('the installed model exposes optional legacy gpu and gpu_order metadata and preserves precedence', async () => {
  const f = nativeFixture();
  try {
    const path = join(f.repo, 'strata-iq2_xs.json');
    const { gpu: _gpu, gpu_order: _gpuOrder, gpu_roles: _gpuRoles, ...bare } = JSON.parse(await readFile(path, 'utf8'));
    await f.control.refresh(true);
    const hw = f.control.state().hardware;
    const cards = (hw?.gpus ?? []).filter(g => g.usable !== false && (!hw?.engine_vendor || !g.vendor || g.vendor === hw.engine_vendor));
    assert.ok(cards.length >= 2);

    await writeFile(path, JSON.stringify(bare));
    await f.control.refresh(true);
    let entry = f.control.state().installed.models.find(m => m.model === 'iq2_xs');
    assert.equal(entry.gpuRoles, undefined);
    assert.equal(entry.legacyGpu, undefined);
    assert.equal(entry.legacyGpuOrder, undefined);
    assert.equal(R.savedRoles(entry.gpuRoles, cards, entry.legacyGpu, entry.legacyGpuOrder), null);

    await writeFile(path, JSON.stringify({ ...bare, gpu: 0 }));
    await f.control.refresh(true);
    entry = f.control.state().installed.models.find(m => m.model === 'iq2_xs');
    assert.equal(entry.gpuRoles, undefined);
    assert.equal(entry.legacyGpu, 0);
    assert.equal(entry.legacyGpuOrder, undefined);
    assert.deepEqual(
      R.savedRoles(entry.gpuRoles, cards, entry.legacyGpu, entry.legacyGpuOrder),
      Object.fromEntries(cards.map(c => [c.index, c.index === 0 ? 'main' : 'off']))
    );

    await writeFile(path, JSON.stringify({ ...bare, gpu: [1, 0], gpu_order: 'as_given' }));
    await f.control.refresh(true);
    entry = f.control.state().installed.models.find(m => m.model === 'iq2_xs');
    assert.equal(entry.gpuRoles, undefined);
    assert.deepEqual(entry.legacyGpu, [1, 0]);
    assert.equal(entry.legacyGpuOrder, 'as_given');
    assert.deepEqual(
      R.savedRoles(entry.gpuRoles, cards, entry.legacyGpu, entry.legacyGpuOrder),
      Object.fromEntries(cards.map(c => [c.index, c.index === 0 ? 'main' : c.index === 1 ? 'helper' : 'off']))
    );

    await writeFile(path, JSON.stringify({ ...bare, gpu: '1,0', gpu_order: 'as_given' }));
    await f.control.refresh(true);
    entry = f.control.state().installed.models.find(m => m.model === 'iq2_xs');
    assert.equal(entry.legacyGpu, '1,0');
    assert.equal(entry.legacyGpuOrder, 'as_given');
    assert.deepEqual(
      R.savedRoles(entry.gpuRoles, cards, entry.legacyGpu, entry.legacyGpuOrder),
      Object.fromEntries(cards.map(c => [c.index, c.index === 0 ? 'main' : c.index === 1 ? 'helper' : 'off']))
    );

    const modernRoles = Object.fromEntries(cards.map(c => [c.index, c.index === 1 ? 'main' : 'off']));
    await writeFile(path, JSON.stringify({ ...bare, gpu: 0, gpu_roles: modernRoles }));
    await f.control.refresh(true);
    entry = f.control.state().installed.models.find(m => m.model === 'iq2_xs');
    assert.deepEqual(entry.gpuRoles, modernRoles);
    assert.equal(entry.legacyGpu, 0);
    assert.deepEqual(R.savedRoles(entry.gpuRoles, cards, entry.legacyGpu, entry.legacyGpuOrder), modernRoles);
  } finally { await f.cleanup(); }
});
