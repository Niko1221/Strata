// 0.2.35 release review: ncx (the engine of Strata's own packs) reads `--vision FILE --vision-mode cpu|gpu` and not `--mmproj`; --mmproj stays for a community GGUF (the PR engine). The run config keys
// nemochonk_vision / nemochonk_vision_device say the same (serve rebuilds the flags from them). And the app writes reasoning_effort `max`, never `xhigh` (serve maps only some words), but still reads xhigh.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';
import {
  nemochonkIsPack, nemochonkPictureArgs, nemochonkVisionSync, nemochonkNormalized, nemochonkVisionShard, withoutNemochonkVision, nemochonkEffortPatch, nemochonkEffortWord, nemochonkEffortChoice,
} from '../server/nemochonk.mjs';
import { withoutNativeStrataVision, nativeStrataVisionShard } from '../server/native-strata.mjs';
import { checkRunConfig } from '../server/run-config-check.mjs';

const root = join(import.meta.dirname, '..');
const src = path => readFileSync(join(root, path), 'utf8');
const card = vram_gb => ({ vram_gb, usable: true });
const V = '/m/NemoChonk-Nano-95B-A7B-Vision.strata';
const pack = (extra = [], over = {}) => ({ arch: 'nemochonk', exe: 'component:strata-nemochonk', args: ['--model', '/m/NemoChonk-Nano-95B-A7B-Ultra.strata', '--ctx', '131072', ...extra], ...over });
const gguf = (extra = []) => ({ arch: 'nemochonk', exe: 'component:strata-nemochonk', args: ['--model', '/m/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf', '--ctx', '131072', ...extra] });
const value = (args, flag) => args[args.indexOf(flag) + 1];

test('a .strata pack is told --vision FILE --vision-mode cpu|gpu, a GGUF --mmproj FILE', () => {
  assert.equal(nemochonkIsPack(pack()), true);
  assert.equal(nemochonkIsPack(gguf()), false);
  assert.equal(nemochonkIsPack({ args: ['--ctx', '1'] }), false);
  assert.deepEqual(nemochonkPictureArgs(pack(), V, 'cpu'), ['--vision', V, '--vision-mode', 'cpu']);
  assert.deepEqual(nemochonkPictureArgs(pack(), V, 'gpu'), ['--vision', V, '--vision-mode', 'gpu']);
  assert.deepEqual(nemochonkPictureArgs(pack(), V, null), ['--vision', V]);
  assert.deepEqual(nemochonkPictureArgs(gguf(), '/m/mmproj-x.gguf', 'cpu'), ['--mmproj', '/m/mmproj-x.gguf']);
  const control = src('server/native-control.mjs');
  assert.match(control, /\.\.\.\(isNemochonk\(config\)\?nemochonkPictureArgs\(config,got\.mmproj,device\):(?:isHy4Gguf\(config\)\?\['--vision-shard',got\.mmproj,\.\.\.\(hy4Mode\?\['--vision-mode',hy4Mode\]:\[\]\)\]:)?\['--vision',got\.mmproj\]\)/, 'a fetched shard is written in the engine\'s own form');
  assert.doesNotMatch(control, /isNemochonk\(config\)\?'--mmproj':'--vision'/, 'no longer --mmproj for a pack');
  assert.match(control, /nemochonk_vision:got\.mmproj,nemochonk_vision_device:device/, 'the keys follow');
});

test('a legacy --mmproj becomes --vision using the saved reader or the 24 GB rule with 1 GiB reporting slack', () => {
  const old = pack(['--mmproj', V]);
  for (const [vram, want] of [[8, 'cpu'], [12, 'cpu'], [16, 'cpu'], [20, 'cpu'], [22.99, 'cpu'],
    [23, 'gpu'], [24, 'gpu'], [32, 'gpu'], [40, 'gpu'], [48, 'gpu']]) {
    const s = nemochonkVisionSync(old, card(vram));
    assert.equal(value(s.args, '--vision'), V, `${vram}`);
    assert.equal(value(s.args, '--vision-mode'), want, `${vram}`);
    assert.ok(!s.args.includes('--mmproj'), 'ncx reads no --mmproj');
    assert.equal(s.nemochonk_vision, V);
    assert.equal(s.nemochonk_vision_device, want);
    assert.deepEqual(s.args.slice(0, 4), ['--model', '/m/NemoChonk-Nano-95B-A7B-Ultra.strata', '--ctx', '131072'], 'the rest of the arguments stay');
  }
  // the person's choice (saved in the key) wins, and an old --vision-mode is replaced, never doubled
  for (const [vram, stale, saved] of [[48, 'gpu', 'cpu'], [8, 'cpu', 'gpu']]) {
    const chosen = nemochonkVisionSync(pack(['--vision', V, '--vision-mode', stale], { nemochonk_vision_device: saved }), card(vram));
    assert.deepEqual(chosen.args.slice(4), ['--vision', V, '--vision-mode', saved]);
    assert.equal(chosen.args.filter(a => a === '--vision-mode').length, 1);
    assert.equal(chosen.nemochonk_vision_device, saved);
  }
  // Unified memory needs no minimum dedicated allocation.
  assert.equal(nemochonkVisionSync(old, { vram_gb: 4, uma: true }).nemochonk_vision_device, 'gpu');
  // the key alone names the shard (no flag in the args): the keys are filled, the args are not made up
  const keyOnly = nemochonkVisionSync(pack([], { nemochonk_vision: V }), card(8));
  assert.equal(keyOnly.nemochonk_vision_device, 'cpu');
  assert.deepEqual(keyOnly.args, pack().args);
  // a GGUF keeps the PR engine's --mmproj and gets no --vision-mode
  const g = nemochonkVisionSync(gguf(['--mmproj', '/m/mmproj-x.gguf']), card(8));
  assert.deepEqual(g.args.slice(4), ['--mmproj', '/m/mmproj-x.gguf']);
  assert.ok(!g.args.includes('--vision') && !g.args.includes('--vision-mode'));
  // no shard, nothing
  assert.deepEqual(nemochonkVisionSync(pack(), card(8)), {});
});

test('a load uses the planned picture reader, a chosen Main GPU, then an explicit reader in order of precedence', async () => {
  const f = nativeFixture();
  try {
    const model = 'nemochonk-ultra', config = 'strata-' + model + '.json';
    const shard = join(f.repo, 'NemoChonk-Nano-95B-A7B-Vision.strata');
    const weights = join(f.repo, 'NemoChonk-Nano-95B-A7B-Ultra.strata');
    f.setHardware({ ram_gb: 128, engine_vendor: 'nvidia', gpus: [12, 48].map((vram, index) =>
      ({ ...card(vram), index, vendor: 'nvidia', name: 'GPU ' + index })) });
    f.catalog.families = [{ family: 'nemochonk', title: 'NemoChonk-Nano-95B-A7B', images: true, sizes: [
      { id: model, model: 'Ultra', images: true, installed: true, nemochonk: { vision_device: 'cpu', shipped: true } }
    ] }];
    f.installed.models = [{ model, config, ready: true, context: 32768, images: 'gpu', model_name: 'NemoChonk Ultra' }];
    writeFileSync(shard, 'fixture');
    writeFileSync(weights, 'fixture');
    writeFileSync(join(f.repo, config), JSON.stringify(pack([], { tokenizer: 't',
      args: ['--model', weights, '--ctx', '32768', '--mmproj', shard] })));
    await f.control.refresh(true);
    for (const [selection, expected] of [
      [{}, 'cpu'],
      [{ gpus: [1], gpusFromRecommendation: true }, 'cpu'],
      [{ gpuRoles: { 0: 'main', 1: 'helper' } }, 'cpu'],
      [{ gpuRoles: { 0: 'helper', 1: 'main' } }, 'gpu'],
      [{ gpus: [0], vision: 'gpu' }, 'gpu'],
      [{ gpus: [1], vision: 'cpu' }, 'cpu'],
      [{ visionUnavailable: true }, null],
      [{ vision: 'no' }, null],
      [{ vision: undefined }, null], // The previous load disabled the reader.
    ]) {
      const request = { model, vision: 'yes', ...selection };
      const done = await finishJob(f.control, f.control.operation('load', request).id);
      assert.equal(done.state, 'done', done.error);
      const instance = f.control.resolveInstance(done.result.instanceId);
      const cfg = JSON.parse(readFileSync(instance.configPath, 'utf8'));
      assert.equal(cfg.nemochonk_vision_device, expected ?? undefined, JSON.stringify(selection));
      assert.equal(cfg.nemochonk_vision, expected ? shard : undefined);
      assert.ok(!cfg.args.includes('--mmproj'));
      for (const [flag, expectedValue] of [['--vision', shard], ['--vision-mode', expected]]) {
        assert.equal(cfg.args.filter(arg => arg === flag).length, expected ? 1 : 0);
        if (expected) assert.equal(value(cfg.args, flag), expectedValue);
      }
      await f.control.unload(done.result.instanceId);
    }
  } finally { await f.cleanup(); }
});

test('a --vision FILE is the picture shard (a --mmproj FILE of a GGUF too), and Read pictures off takes the mode with it', () => {
  assert.equal(nemochonkVisionShard(pack(['--vision', V, '--vision-mode', 'cpu'])), V);
  assert.equal(nativeStrataVisionShard(pack(['--vision', V])), V);
  assert.equal(nemochonkVisionShard(gguf(['--mmproj', '/m/mmproj-x.gguf'])), '/m/mmproj-x.gguf');
  assert.deepEqual(withoutNemochonkVision(pack(['--vision', V, '--vision-mode', 'cpu', '--kv', 'q8_0']).args), ['--model', '/m/NemoChonk-Nano-95B-A7B-Ultra.strata', '--ctx', '131072', '--kv', 'q8_0']);
  assert.deepEqual(withoutNativeStrataVision(pack(), ['--vision', V, '--vision-mode', 'gpu', '--x']), ['--x']);
  assert.deepEqual(withoutNemochonkVision(['--mmproj', 'm', '--vision-mode', 'cpu']), []);
});

test('reasoning_effort is written max, never xhigh; xhigh is still accepted when read', () => {
  assert.deepEqual(nemochonkEffortPatch('max'), { reasoning_effort: 'max' });
  for (const choice of ['off', 'low', 'high', 'max', 'xhigh', undefined]) assert.notEqual(nemochonkEffortPatch(choice).reasoning_effort, 'xhigh', String(choice));
  assert.equal(nemochonkEffortWord('xhigh'), 'max', 'a request carries max');
  assert.equal(nemochonkEffortChoice({ reasoning_effort: 'xhigh' }), 'max', 'xhigh in a file is read as Max');
  assert.equal(nemochonkNormalized({ arch: 'nemochonk', reasoning_effort: 'xhigh' }).reasoning_effort, 'max');
  assert.equal(nemochonkNormalized({ arch: 'nemochonk', reasoning_effort: 'XHigh' }).reasoning_effort, 'max');
  assert.equal(nemochonkNormalized({ arch: 'nemochonk', reasoning_effort: 'maximum' }).reasoning_effort, 'max');
  for (const w of ['low', 'high', 'none', 'off', 'medium']) assert.equal(nemochonkNormalized({ reasoning_effort: w }).reasoning_effort, w, 'other words stay');
  const same = { arch: 'nemochonk' };
  assert.equal(nemochonkNormalized(same), same, 'nothing to do: the same object');
  // the checker still takes xhigh
  const base = { exe: 'component:strata-nemochonk', arch: 'nemochonk', tokenizer: 't', args: ['--model', 'm.strata'] };
  for (const w of ['xhigh', 'max', 'high', 'low', 'none']) assert.equal(checkRunConfig(JSON.stringify({ ...base, reasoning_effort: w })).ok, true, w);
  // a start and a save of a NemoChonk file write max
  const control = src('server/native-control.mjs');
  assert.match(control, /if\(isNemochonk\(cfg\)\)Object\.assign\(cfg,nemochonkNormalized\(cfg\)\);/, 'a start');
  assert.match(control, /if\(isNemochonk\(next\)\)next=nemochonkNormalized\(next\);copyFileSync\(path,path\+'\.bak'\)/, 'a save of the settings');
});
