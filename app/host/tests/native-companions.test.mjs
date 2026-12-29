import test from 'node:test';
import assert from 'node:assert/strict';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { applyCompanionOptions, companionEngine } from '../server/native-companions.mjs';
import { launchRecord, unchanged } from '../server/local-readiness.mjs';
import { validateNativeSettings } from '../server/native-settings.mjs';
import { resourceSettings, saferStart } from '../server/native-resources.mjs';
import { backendReason } from '../server/model-support.mjs';

const hardware = { gpus: [{index: 0, vram_gb: 32}, {index: 1, vram_gb: 16}] };
for (const [arch, fileKey, draftKey, draftFlag, slots] of [
  ['muse-glimmer', 'glimmer_mmproj', 'glimmer_draft', '--draft', 32],
  ['deepseek41', 'dsv41_mmproj', 'dsv41_dspark', '--dspark-gguf', 1],
]) {
  test(arch + ' uses selected GPU capacity and honors explicit vision, drafter and parallel settings', () => {
    const source = {
      arch, gpu: [1], [fileKey]: 'vision.gguf', [draftKey]: 'draft.gguf',
      args: ['--model', 'main.gguf', draftFlag, 'draft.gguf', '--mmproj', 'vision.gguf', '--vision-mode', 'gpu', '--parallel', '4'],
      parallel: arch === 'deepseek41' ? 8 : 32,
    };
    const cfg = {...source};
    applyCompanionOptions(cfg, 'yes', hardware, '.');
    assert.equal(cfg.args[cfg.args.indexOf('--vision-mode') + 1], 'cpu');
    assert.equal(cfg.args[cfg.args.indexOf('--parallel') + 1], String(slots));
    assert.equal(cfg.args.filter(arg => arg === '--parallel').length, 1);
    applyCompanionOptions(cfg, 'gpu', hardware, '.');
    assert.equal(cfg.args[cfg.args.indexOf('--vision-mode') + 1], 'gpu');
    cfg.ling_mtp = 'off';
    applyCompanionOptions(cfg, 'no', hardware, '.');
    assert.equal(companionEngine(cfg).shard(cfg), null);
    assert.equal(cfg[draftKey], undefined);
    assert.equal(cfg.args.includes('draft.gguf'), false);
    assert.equal(cfg.args.includes('--vision-resident'), false);
    assert.equal(cfg.ui_vision_enabled, false);
    assert.equal(source.args.includes('draft.gguf'), true);
    assert.equal(source.args.includes('vision.gguf'), true);
    assert.deepEqual(resourceSettings(cfg, hardware, 'work').args, cfg.args);
    assert.equal(saferStart(cfg, hardware, {}, 'out of memory'), null);
  });
  test(arch + ' settings and load keep the right vision and drafting switches without an install', async t => {
    const f = nativeFixture();
    t.after(f.cleanup);
    const engine = companionEngine({arch});
    const model = engine.family + '-gsq-rco-iq2_xxs';
    const name = 'GSQ-RCO-IQ2_XXS';
    const path = join(f.repo, 'strata-' + model + '.json');
    const main = join(f.repo, 'main.gguf'), vision = join(f.repo, 'vision.gguf'), draft = join(f.repo, 'draft.gguf');
    for (const file of [main, vision, draft]) writeFileSync(file, 'fixture');
    f.catalog.families.push({family:engine.family, title:arch, images:true, sizes:[{id:model, model:name, images:true, installed:true}]});
    f.installed.models.push({model, config:'strata-' + model + '.json', model_name:model, context:32768, ready:true});
    writeFileSync(path, JSON.stringify({
      model, arch, exe:'component:strata-' + (arch === 'deepseek41' ? 'dsv41' : 'glimmer'),
      [fileKey]:vision, [draftKey]:draft, args:['--model', main, draftFlag, draft, '--mmproj', vision],
    }));
    const state = await f.control.refresh(true);
    assert.equal(state.installed.models.find(item => item.model === model).visionPrepared, true);
    const base = f.control.settings(model).values;
    const values = {...base, [engine.effort]:'low', ling_mtp:'off'};
    f.control.save(model, {base, values});
    assert.equal(f.control.settings(model).values[engine.effort], 'low');
    const job = await finishJob(f.control, f.control.operation('load', {model, vision:'no'}).id);
    assert.equal(job.state, 'done', job.error);
    const instance = f.control.resolveInstance(job.result.instanceId);
    assert.equal(instance.arch, arch);
    assert.equal(instance.vision, false);
    const launch = JSON.parse(readFileSync(instance.configPath, 'utf8'));
    assert.equal(launch.args.includes(draft), false);
    assert.equal(launch.args.includes(vision), false);
    assert.equal(JSON.parse(readFileSync(path, 'utf8'))[fileKey], vision);
    assert.equal(f.rpcCalls.some(call => call.name === 'strata_install'), false);
  });

  test(arch + ' companion-only files invalidate a reviewed launch on older Control versions', t => {
    const dir = mkdtempSync(join(tmpdir(), 'strata-companion-'));
    t.after(() => rmSync(dir, {recursive:true, force:true}));
    const file = join(dir, 'vision.gguf');
    writeFileSync(file, 'original');
    const config = {arch, args: [], [fileKey]: file};
    const record = launchRecord({entry:{model:arch, ready:true}, native:true, raw:JSON.stringify(config), config});
    assert.equal(unchanged(record), true);
    rmSync(file);
    assert.equal(unchanged(record), false);
  });
}

// #12263: setup writes "drafting": "off" into every Muse-Glimmer config, also when it installed the drafter.
for (const [name, saved, args, drafted] of [
  ['Auto', {}, {values:{ling_mtp:'auto'}}, true],
  ['DFlash2', {}, {values:{ling_mtp:'on'}}, true],
  ['no choice passed', {}, {}, true],
  ['Off', {}, {values:{ling_mtp:'off'}}, false],
  ['a saved Off', {mtp:false}, {}, false],
  ['one load without drafting', {mtp:true}, {localOnly:true, onceWithout:'drafting', values:{ling_mtp:'on'}}, false],
]) {
  test('muse-glimmer with the config setup writes: ' + name + (drafted ? ' keeps' : ' leaves out') + ' the drafter', async t => {
    const f = nativeFixture();
    t.after(f.cleanup);
    const model = 'glimmer-gsq-rco-iq3_xxs', size = 'GSQ-RCO-IQ3_XXS';
    const path = join(f.repo, 'strata-' + model + '.json');
    const main = join(f.repo, 'main.gguf'), draft = join(f.repo, 'draft.gguf');
    for (const file of [main, draft]) writeFileSync(file, 'fixture');
    f.catalog.families.push({family:'glimmer', title:'Muse-Glimmer', images:true, sizes:[{id:model, model:size, images:true, installed:true}]});
    f.installed.models.push({model, config:'strata-' + model + '.json', model_name:model, context:32768, ready:true});
    writeFileSync(path, JSON.stringify({
      model, arch:'muse-glimmer', family:'glimmer', exe:'component:strata-glimmer', drafting:'off', glimmer_draft:draft,
      args:['--model', main, '--ctx', '32768', '--draft', draft], ...saved,
    }));
    await f.control.refresh(true);
    const job = await finishJob(f.control, f.control.operation('load', {model, vision:'no', ...args}).id);
    assert.equal(job.state, 'done', job.error);
    const launch = JSON.parse(readFileSync(f.control.resolveInstance(job.result.instanceId).configPath, 'utf8'));
    assert.equal(launch.args.includes('--draft'), drafted);
    assert.equal(launch.args.includes(draft), drafted);
    if (name === 'one load without drafting') assert.equal(JSON.parse(readFileSync(path, 'utf8')).mtp, true);
  });
}

test('standalone settings and device eligibility remain specific to each family', () => {
  assert.deepEqual(validateNativeSettings({parallel:64}, {arch:'muse-glimmer'}), {parallel:64});
  assert.throws(() => validateNativeSettings({parallel:64}, {arch:'deepseek41'}));
  assert.deepEqual(validateNativeSettings({drafting:'dfly2.1'}, {arch:'hy4-flash'}), {drafting:'dfly2.1'});
  assert.throws(() => validateNativeSettings({drafting:'dfly2.1'}, {arch:'muse-glimmer'}));
  const mac = {engine_vendor:'apple', gpus:[{vendor:'apple', index:0, vram_gb:96}]};
  assert.equal(backendReason(mac, 'hy4-flash', 'IQ2_AH', {format:'gguf'}), null);
  assert.match(backendReason(mac, 'hy4-flash', 'Q4_K_M_MTP_Q8_0', {format:'gguf'}), /NVIDIA/);
  assert.equal(backendReason(mac, 'deepseek41', 'GSQ-RCO-IQ1_S', {dsv41:{shipped:false,backend_words:'Unavailable'}}), 'Unavailable');
});
