// End-to-end native-control Hy4.1-Flash GGUF drafter Load tests (P0-1):
// 1. Default CUDA Load with hy4_flash.py config (`drafting: "dfly2.1"`, `--draft dfly`, no `--draft-max`) never crashes or rewrites args.
// 2. Models-screen Load (`values: { drafting: 'dfly2.1' | 'auto' }`) preserves ARCH-18 C4 omitted `--draft-max` and CUDA/SYCL/Metal CLI flags.
// 3. GSQ-RCO `dfly-Hy4.1-flash-Q8_0.gguf` survives Off -> DFly2.1 round-trip cleanly.
// 4. MTP-less Hy4.1-Flash GGUF trunks report MTP unavailable, reject explicit MTP load, and fall back Auto to Off when DFly is absent.
import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdirSync, readFileSync, rmSync, truncateSync, writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {HY4_GSQ_RCO_DFLY_FILE} from '../server/hy4.mjs';
import {finishJob, nativeFixture} from './helpers/native-fixture.mjs';

function addHy4Model(f, {
  id = 'hy4-flash-gsq-rco-iq2_xxs',
  build = 'GSQ-RCO-IQ2_XXS',
  trunkFile = 'Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf',
  backend = 'cuda',
  dflyFile = HY4_GSQ_RCO_DFLY_FILE,
  dflySize = 100_000_001,
  args,
  drafting = 'dfly2.1',
  mtp = false,
  extra = {},
} = {}) {
  const modelDir = join(f.repo, 'models', id);
  mkdirSync(modelDir, {recursive: true});
  const trunk = join(modelDir, trunkFile);
  writeFileSync(trunk, 'GGUF');
  let dfly = null;
  if (dflyFile) {
    dfly = join(modelDir, dflyFile);
    writeFileSync(dfly, 'GGUF');
    if (dflySize > 4) truncateSync(dfly, dflySize);
  }
  const configName = `strata-${id}.json`;
  const configPath = join(f.repo, configName);
  const resolvedArgs = args ? args({trunk, dfly, modelDir}) : [
    '--native', trunk, '--context', '131072', '--expert-vram', '14.5',
    ...(dfly ? ['--draft', backend === 'cuda' ? 'dfly' : backend === 'hip' ? 'dfly2.1' : 'dfly21', '--draft-model', dfly,
      ...(backend === 'metal' ? [] : ['--draft-window', 'confidence'])] : []),
  ];
  const cfg = {
    exe: backend === 'metal' ? 'component:strata-hy4-metal' : 'component:strata-engine',
    arch: 'hy4-flash',
    backend,
    model_name: id,
    hy4_gguf_build: build,
    args: resolvedArgs,
    mtp,
    ...(drafting !== undefined ? {drafting} : {}),
    ...extra,
  };
  writeFileSync(configPath, JSON.stringify(cfg, null, 2));
  f.catalog.families.push({
    family: 'hy4-flash',
    title: 'Tencent Hy4.1-Flash',
    images: true,
    sizes: [{id, model: build, format: 'gguf', images: true, installed: true}],
  });
  f.installed.models.push({
    model: id,
    config: configName,
    model_name: id,
    context: 131072,
    backend,
    ready: true,
  });
  return {id, trunk, dfly, configPath};
}

test('CUDA Hy4.1-Flash GSQ-RCO default Load and Models-screen Load succeed without crashing or injecting --draft-max 3', async t => {
  const f = nativeFixture();
  t.after(() => f.cleanup());
  const {id, dfly, configPath} = addHy4Model(f, {backend: 'cuda'});
  await f.control.refresh(true);

  // 1. Normal Load (values.drafting === undefined) — previously crashed with "This drafter is unavailable...".
  const j1 = await finishJob(f.control, f.control.operation('load', {model: id, gpus: [0]}).id);
  assert.equal(j1.state, 'done', j1.error);
  const launch1 = JSON.parse(readFileSync(f.control.resolveInstance(j1.result.instanceId).configPath, 'utf8'));
  assert.equal(launch1.args[launch1.args.indexOf('--draft') + 1], 'dfly');
  assert.equal(launch1.args[launch1.args.indexOf('--draft-model') + 1], dfly);
  assert.equal(launch1.args[launch1.args.indexOf('--draft-window') + 1], 'confidence');
  assert.equal(launch1.args.includes('--draft-max'), false, 'normal Load must preserve ARCH-18 C4 omitted --draft-max');
  assert.equal(launch1.drafting, 'dfly2.1');
  assert.equal(launch1.mtp, undefined);

  // 2. Models-screen Load with explicit values: { drafting: 'dfly2.1' } also preserves --draft dfly and omits --draft-max.
  await f.control.unload(j1.result.instanceId);
  const j2 = await finishJob(f.control, f.control.operation('load', {model: id, gpus: [0], values: {drafting: 'dfly2.1'}}).id);
  assert.equal(j2.state, 'done', j2.error);
  const launch2 = JSON.parse(readFileSync(f.control.resolveInstance(j2.result.instanceId).configPath, 'utf8'));
  assert.equal(launch2.args[launch2.args.indexOf('--draft') + 1], 'dfly');
  assert.equal(launch2.args[launch2.args.indexOf('--draft-model') + 1], dfly);
  assert.equal(launch2.args[launch2.args.indexOf('--draft-window') + 1], 'confidence');
  assert.equal(launch2.args.includes('--draft-max'), false, 'Models-screen Load must never inject --draft-max 3');

  // 3. Switch to Auto (deletes saved "drafting" while "mtp": false stays in saved config), then plain Load still keeps DFly active.
  await f.control.unload(j2.result.instanceId);
  const j3 = await finishJob(f.control, f.control.operation('load', {model: id, gpus: [0], values: {drafting: 'auto'}}).id);
  assert.equal(j3.state, 'done', j3.error);
  const savedAfterAuto = JSON.parse(readFileSync(configPath, 'utf8'));
  assert.equal(savedAfterAuto.drafting, undefined);
  assert.equal(savedAfterAuto.mtp, false);
  await f.control.unload(j3.result.instanceId);
  const j4 = await finishJob(f.control, f.control.operation('load', {model: id, gpus: [0]}).id);
  assert.equal(j4.state, 'done', j4.error);
  const launch4 = JSON.parse(readFileSync(f.control.resolveInstance(j4.result.instanceId).configPath, 'utf8'));
  assert.equal(launch4.args[launch4.args.indexOf('--draft') + 1], 'dfly');
  assert.equal(launch4.args[launch4.args.indexOf('--draft-model') + 1], dfly);
  assert.equal(launch4.args.includes('--draft-max'), false);

  // 4. Switch to Off -> drafterOptions still reports GSQ-RCO DFly2.1 ready & MTP unavailable -> switch back to DFly2.1 cleanly.
  await f.control.unload(j4.result.instanceId);
  const jOff = await finishJob(f.control, f.control.operation('load', {model: id, gpus: [0], values: {drafting: 'off'}}).id);
  assert.equal(jOff.state, 'done', jOff.error);
  const launchOff = JSON.parse(readFileSync(f.control.resolveInstance(jOff.result.instanceId).configPath, 'utf8'));
  assert.equal(launchOff.args.includes('--draft'), false);
  assert.equal(launchOff.args.includes('--draft-model'), false);
  assert.equal(launchOff.drafting, 'off');

  const opts = await f.control.drafterOptions({model: id});
  assert.deepEqual(opts.options.map(o => [o.id, o.state]), [['mtp', 'unavailable'], ['dfly2.1', 'ready']]);
  assert.equal(opts.auto, 'dfly2.1');

  await f.control.unload(jOff.result.instanceId);
  const jBack = await finishJob(f.control, f.control.operation('load', {model: id, gpus: [0], values: {drafting: 'dfly2.1'}}).id);
  assert.equal(jBack.state, 'done', jBack.error);
  const launchBack = JSON.parse(readFileSync(f.control.resolveInstance(jBack.result.instanceId).configPath, 'utf8'));
  assert.equal(launchBack.args[launchBack.args.indexOf('--draft') + 1], 'dfly');
  assert.equal(launchBack.args[launchBack.args.indexOf('--draft-model') + 1], dfly);
  assert.equal(launchBack.args.includes('--draft-max'), false);
});

test('Metal and SYCL Hy4.1-Flash Loads preserve --draft dfly21 and Metal never receives --draft-max or --draft-window', async t => {
  const f = nativeFixture();
  t.after(() => f.cleanup());
  f.setHardware({
    ram_gb: 128,
    engine_vendor: 'apple',
    gpus: [{index: 0, name: 'Apple M4 Max', vendor: 'apple', vram_gb: 128, usable: true}],
  });
  const metal = addHy4Model(f, {
    id: 'hy4-flash-gsq-rco-iq2_s',
    build: 'GSQ-RCO-IQ2_S',
    trunkFile: 'Hy4.1-flash-GSQ-RCO-IQ2_S.gguf',
    backend: 'metal',
  });
  await f.control.refresh(true);

  const jMetalNormal = await finishJob(f.control, f.control.operation('load', {model: metal.id, gpus: [0]}).id);
  assert.equal(jMetalNormal.state, 'done', jMetalNormal.error);
  const launchNormal = JSON.parse(readFileSync(f.control.resolveInstance(jMetalNormal.result.instanceId).configPath, 'utf8'));
  assert.equal(launchNormal.args[launchNormal.args.indexOf('--draft') + 1], 'dfly21');
  assert.equal(launchNormal.args[launchNormal.args.indexOf('--draft-model') + 1], metal.dfly);
  assert.equal(launchNormal.args.includes('--draft-max'), false);
  assert.equal(launchNormal.args.includes('--draft-window'), false);
  assert.equal(launchNormal.args.includes('--draft-tokens'), false);

  await f.control.unload(jMetalNormal.result.instanceId);
  const jMetalUi = await finishJob(f.control, f.control.operation('load', {model: metal.id, gpus: [0], values: {drafting: 'dfly2.1'}}).id);
  assert.equal(jMetalUi.state, 'done', jMetalUi.error);
  const launchUi = JSON.parse(readFileSync(f.control.resolveInstance(jMetalUi.result.instanceId).configPath, 'utf8'));
  assert.equal(launchUi.args[launchUi.args.indexOf('--draft') + 1], 'dfly21');
  assert.equal(launchUi.args[launchUi.args.indexOf('--draft-model') + 1], metal.dfly);
  assert.equal(launchUi.args.includes('--draft-max'), false);
  assert.equal(launchUi.args.includes('--draft-window'), false);
  assert.equal(launchUi.args.includes('--draft-tokens'), false);

  // SYCL preserves --draft dfly21 and --draft-window confidence without --draft-max.
  const fSycl = nativeFixture();
  t.after(() => fSycl.cleanup());
  fSycl.setHardware({
    ram_gb: 128,
    engine_vendor: 'intel',
    gpus: [{index: 0, name: 'Intel Arc Pro B70', vendor: 'intel', vram_gb: 32, usable: true}],
  });
  const sycl = addHy4Model(fSycl, {
    id: 'hy4-flash-iq2_ch',
    build: 'IQ2_CH',
    trunkFile: 'Hy4.1-flash-IQ2_CH-00001-of-00002.gguf',
    backend: 'sycl',
  });
  await fSycl.control.refresh(true);
  const jSycl = await finishJob(fSycl.control, fSycl.control.operation('load', {model: sycl.id, gpus: [0], values: {drafting: 'dfly2.1'}}).id);
  assert.equal(jSycl.state, 'done', jSycl.error);
  const launchSycl = JSON.parse(readFileSync(fSycl.control.resolveInstance(jSycl.result.instanceId).configPath, 'utf8'));
  assert.equal(launchSycl.args[launchSycl.args.indexOf('--draft') + 1], 'dfly21');
  assert.equal(launchSycl.args[launchSycl.args.indexOf('--draft-model') + 1], sycl.dfly);
  assert.equal(launchSycl.args[launchSycl.args.indexOf('--draft-window') + 1], 'confidence');
  assert.equal(launchSycl.args.includes('--draft-max'), false);
});

test('MTP-less Hy4.1-Flash GGUF refuses MTP load and falls back Auto to Off when DFly is absent', async t => {
  const f = nativeFixture();
  t.after(() => f.cleanup());
  const {id} = addHy4Model(f, {
    id: 'hy4-flash-iq3_s',
    build: 'IQ3_S',
    trunkFile: 'Hy4.1-flash-IQ3_S-00001-of-00002.gguf',
    backend: 'cuda',
    dflyFile: null,
    drafting: 'off',
  });
  await f.control.refresh(true);

  const opts = await f.control.drafterOptions({model: id});
  assert.deepEqual(opts.options.map(o => [o.id, o.state]), [['mtp', 'unavailable'], ['dfly2.1', 'unavailable']]);
  assert.equal(opts.auto, 'off');

  const badMtp = await finishJob(f.control, f.control.operation('load', {model: id, gpus: [0], values: {drafting: 'mtp'}}).id);
  assert.equal(badMtp.state, 'error');
  assert.match(badMtp.error, /unavailable/i);

  const autoOff = await finishJob(f.control, f.control.operation('load', {model: id, gpus: [0], values: {drafting: 'auto'}}).id);
  assert.equal(autoOff.state, 'done', autoOff.error);
  const launch = JSON.parse(readFileSync(f.control.resolveInstance(autoOff.result.instanceId).configPath, 'utf8'));
  assert.equal(launch.drafting, 'off');
  assert.equal(launch.args.includes('--mtp'), false);
  assert.equal(launch.args.includes('--draft-model'), false);
});
