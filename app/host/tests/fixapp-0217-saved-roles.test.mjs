// 0217 lane FIX-APP, #6117: the Graphics cards box showed "Recommended" (both cards) while the Load kept the one card the model's run config named, and the box
// flipped to "Your choice" afterwards. The page now shows the roles the run config holds (gpu_roles); the server hands them over with the installed model.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { loadGpuLib } from './helpers/load-gpu-lib.mjs';
import { nativeFixture } from './helpers/native-fixture.mjs';

const R = await loadGpuLib('gpu-roles');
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

test('a saved GPU 0, legacy order and manually edited GPU list agree with Control', () => {
  const cards = CARDS.map((card, index) => ({ ...card, speed: index ? 100 : 60 }));
  const resolve = config => R.rolesForConfig(config, cards);
  assert.deepEqual(resolve({}), { roles: null, invalid: false });
  assert.deepEqual(resolve({ gpu: 0 }), { roles: { 0: 'main', 1: 'off' }, invalid: false });
  assert.deepEqual(resolve({ gpu: [1, 0] }).roles, { 0: 'helper', 1: 'main' });
  assert.deepEqual(resolve({ gpu: [1, 0], gpuOrder: 'as_given' }).roles, { 0: 'main', 1: 'helper' });
  assert.deepEqual(resolve({ gpu: 0, gpuRoles: { 0: 'off', 1: 'main' } }).roles, { 0: 'main', 1: 'off' });
});

test('GPU roles referencing a removed, disabled or replaced GPU need an explicit new selection', () => {
  const cards = [{ ...CARDS[0], bus: '01:00.0' }, { ...CARDS[1], usable: false }];
  const config = { gpu: 0, gpuCards: { 0: 'RTX 3060|01:00.0' } };
  assert.equal(R.rolesForConfig(config, cards).invalid, false);
  for (const bad of [{ gpu: 1 }, { gpu: 7 }, { gpu: [0, 0] }, { gpu: [] }, { gpu: '' }, { gpu: [], gpuNone: true },
    { gpuRoles: { 0: 'off', 1: 'off' } }, { gpuRoles: { 0: 'main', 1: 'helper' } },
    { gpu: 0, gpuCards: { 0: 'RTX 3060|03:00.0' } }, { gpu: 0, gpuCards: { 0: 'RTX 5090' } }]) {
    assert.deepEqual(R.rolesForConfig(bad, cards), { roles: null, invalid: true });
  }
  assert.equal(R.savedRoles({ 0: 'main', 1: 'helper' }, cards), null);
});

test('the last active GPU cannot turn off and unusable GPUs cannot be promoted or add memory', () => {
  const cards = [CARDS[0], { ...CARDS[1], usable: false }];
  const roles = { 0: 'main', 1: 'off' };
  for (const role of ['off', 'helper']) assert.deepEqual(R.setRole(roles, cards, 0, role), { roles, note: 'only_main' });
  for (const role of ['main', 'helper']) assert.deepEqual(R.setRole(roles, cards, 1, role).roles, roles);
  const stale = { 0: 'main', 1: 'helper' };
  assert.deepEqual(R.order(stale, cards), [0]);
  assert.equal(R.vramOn(stale, cards), 12);
  assert.equal(R.warnings({ 0: 'off', 1: 'off' }, cards)[0].text, R.NO_CARD_LINE);
  assert.equal(R.warnings({}, [cards[1]])[0].code, 'no_gpu');
});

test('an iGPU can run alone and only contributes its reserved memory', () => {
  const igpu = { index: 0, name: 'AMD Radeon 890M', vendor: 'amd', vram_gb: 16 };
  const roles = R.recommend([igpu], 'amd').roles;
  assert.deepEqual(roles, { 0: 'main' });
  assert.deepEqual(R.order(roles, [igpu]), [0]);
  assert.equal(R.vramOn(roles, [igpu]), 0);
  assert.deepEqual(R.warnings(roles, [igpu]), []);
  const halo = { ...igpu, arch: 'gfx1151', name: 'Radeon 8060S', uma: true, vram_gb: 40, dedicated_gb: 32 };
  const pair = [halo, { index: 1, name: 'RX 6600', vendor: 'amd', vram_gb: 8 }];
  assert.equal(R.vramOn(R.recommend(pair, 'amd', { modelMemoryGb: 30 }).roles, pair), 32);
});

test('layer split examples match the host rule for each number of GPUs', () => {
  assert.equal(R.layerSplitExample(2), 'auto or 24');
  for (let count = 2; count <= 8; count++) {
    const example = R.layerSplitExample(count).split(' or ').at(-1);
    assert.equal(R.layerSplitIssue(example, count), null);
    assert.equal(R.layerSplitIssue('auto', count), null);
  }
  for (const invalid of ['0', '48', '1e1', '16,32', '-5', '12.3', '']) assert.ok(R.layerSplitIssue(invalid, 2));
  for (const invalid of ['12', '16,16', '32,16', '16,']) assert.ok(R.layerSplitIssue(invalid, 3));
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
