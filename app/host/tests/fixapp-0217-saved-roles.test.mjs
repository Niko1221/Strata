// 0217 lane FIX-APP, #6117: the Graphics cards box showed "Recommended" (both cards) while the Load kept the one card the model's run config named, and the box
// flipped to "Your choice" afterwards. The page now shows the roles the run config holds (gpu_roles); the server hands them over with the installed model.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { createRequire } from 'node:module';
import { build, transform } from 'esbuild';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { nativeFixture } from './helpers/native-fixture.mjs';

const { code } = await transform(await readFile(new URL('../src/lib/gpu-roles.ts', import.meta.url), 'utf8'), { loader: 'ts', format: 'esm' });
const R = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
const CARDS = [{ index: 0, name: 'RTX 3060', vram_gb: 12 }, { index: 1, name: 'RTX 5060 Ti', vram_gb: 16 }];

test('savedRoles reads the roles the run config holds, for the cards this PC has', () => {
  assert.deepEqual(R.savedRoles({ 0: 'main', 1: 'off' }, CARDS), { 0: 'main', 1: 'off' });
  assert.deepEqual(R.savedRoles({ 0: 'helper', 1: 'main' }, CARDS), { 0: 'helper', 1: 'main' });
});

test('#10912: a conflicting gpu selects the cards used for Load and the memory estimate', () => {
  const cards = [0, 1].map(index => ({ index, name: 'Tesla V100', vram_gb: 16 }));
  const both = { 0: 'helper', 1: 'main' };
  const { roles: actual, conflict } = R.savedSelection(both, cards, 0, 'as_given');
  assert.equal(conflict, true);
  assert.deepEqual(actual, { 0: 'main', 1: 'off' });
  assert.deepEqual(R.order(actual, cards), [0]);
  assert.equal(R.vramOn(actual, cards), 16);
  assert.equal(R.sameRoles(actual, R.recommend(cards).roles), false, 'Back to recommended must count as an explicit change');
  for (const gpu of [[1, 0], '1,0']) {
    assert.deepEqual(R.savedSelection(both, cards, gpu, 'as_given'), { roles: { 0: 'main', 1: 'helper' }, conflict: true });
  }
  assert.deepEqual(R.savedSelection(actual, cards, [0, 1], 'as_given'), { roles: both, conflict: true });
});

test('#10912: absent or matching gpu keeps the saved Main even when a helper is faster', () => {
  const cards = CARDS.map(c => ({ ...c, speed: c.index ? 200 : 100 }));
  const saved = { 0: 'main', 1: 'helper' };
  for (const gpu of [undefined, [], [1, 0]]) assert.deepEqual(R.savedSelection(saved, cards, gpu), { roles: saved, conflict: false });
  assert.deepEqual(R.savedSelection({ 0: 'off', 1: 'main' }, cards, [1, 0]), { roles: { 0: 'helper', 1: 'main' }, conflict: true });
  assert.equal(R.savedSelection(undefined, cards, 0), null);
  for (const gpu of [[0, 2], [0, 0], 'bad']) assert.equal(R.savedSelection(saved, cards, gpu), null);
});

test('#10912: the cards box names the selection in force and lets the user resolve a conflict', async () => {
  const bundle = await build({
    entryPoints: [join(import.meta.dirname, '../src/components/GpuRoles.tsx')],
    platform: 'node', format: 'cjs', jsx: 'automatic', bundle: true, write: false,
    external: ['react', 'react-dom'], loader: { '.css': 'empty' },
  });
  const mod = { exports: {} };
  new Function('module', 'exports', 'require', bundle.outputFiles[0].text)(mod, mod.exports, createRequire(import.meta.url));
  const render = (custom, savedConflict) => renderToStaticMarkup(createElement(mod.exports.GpuRoles, {
    cards: CARDS, roles: { 0: 'main', 1: 'off' }, custom, savedConflict,
  }));
  const conflict = render(true, true);
  assert.match(conflict, /gpu ≠ gpu_roles/);
  assert.match(conflict, /Strata will use your GPU 1\./);
  assert.doesNotMatch(conflict, /You changed the roles/);
  assert.match(render(false, true), /Back to recommended/);
  assert.doesNotMatch(render(false, false), /gpu ≠ gpu_roles|Back to recommended/);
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
