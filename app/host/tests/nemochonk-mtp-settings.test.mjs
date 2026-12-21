// The shared UI key must save the selected model's own MTP settings.
import assert from 'node:assert/strict';
import {readFileSync, writeFileSync} from 'node:fs';
import {join} from 'node:path';
import test from 'node:test';
import {nativeFixture} from './helpers/native-fixture.mjs';
import {applyOrdinaryKv, assertServingSettings, nativeServingPolicy} from '../server/native-serving-policy.mjs';
import {NEMOCHONK_DMTP5_FILE, NEMOCHONK_DMTP5_KEY} from '../server/nemochonk.mjs';

test('NemoChonk saves its own draft-layer choice without writing Ling mode', async t => {
  const fixture = nativeFixture({packaged: true, genericEngineUsable: false});
  t.after(() => fixture.cleanup());
  const {catalog, control, repo} = fixture;
  const model = 'iq2_xs'; // Opaque fixture id. Only the saved architecture identifies the model.
  const path = join(repo, `strata-${model}.json`);
  const weights = join(repo, 'NemoChonk-Nano-95B-A7B-Ultra.strata');
  const sidecar = join(repo, NEMOCHONK_DMTP5_FILE);
  const args = ['--model', weights, '--ctx', '32768', '--chunk', '1024', '--promote', '3', '--kv', 'q8_0'];
  writeFileSync(weights, 'fixture');
  writeFileSync(sidecar, 'fixture');
  writeFileSync(path, JSON.stringify({
    exe: 'component:strata-nemochonk', arch: 'nemochonk', model_name: 'NemoChonk-Nano-95B-A7B-Ultra',
    port: 8080, tokenizer: 'tok', engine_ready_s: 1800, args, [NEMOCHONK_DMTP5_KEY]: sidecar,
  }));
  catalog.families[0].family = 'nemochonk';
  await control.refresh(true);

  for (const choice of ['off', 'on', 'auto']) {
    const saved = await control.saveChecked(model, {values: {ling_mtp: choice}});
    assert.equal(saved.values.ling_mtp, choice);
    const config = JSON.parse(readFileSync(path, 'utf8'));
    assert.equal(Object.hasOwn(config, 'ling32_mtp_mode'), false);
    assert.equal(Object.hasOwn(config, 'ling32_mtp'), false);
    assert.equal(Object.hasOwn(config, 'ling_mtp'), false);
    if (choice === 'auto') {
      assert.equal(Object.hasOwn(config, 'mtp'), false);
      assert.equal(Object.hasOwn(config, NEMOCHONK_DMTP5_KEY), false);
    } else {
      assert.equal(config.mtp, choice === 'on');
      assert.equal(config[NEMOCHONK_DMTP5_KEY], sidecar);
    }
    assert.deepEqual(config.args, args);
    assert.equal(readFileSync(sidecar, 'utf8'), 'fixture');
  }
  const before = readFileSync(path, 'utf8');
  await assert.rejects(control.saveChecked(model, {values: {ling_mtp: 'invalid'}}), /Draft layer|ling_mtp/i);
  assert.equal(readFileSync(path, 'utf8'), before);
});

test('NemoChonk preserves engine KV in saved configurations and keeps ordinary KV and Spin(8) unavailable', () => {
  const cfg = {arch: 'nemochonk', exe: 'component:strata-nemochonk', args: ['--model', 'local.gguf']};
  const policy = nativeServingPolicy(cfg, 'qwen');
  assert.equal(policy.id, 'nemochonk');
  assert.equal(policy.runtimeArch, cfg.arch);
  assert.deepEqual(policy.ordinaryKv, []);
  assertServingSettings(cfg, policy);
  for (const format of ['bf16', 'q8_0', 'q4_0']) {
    assertServingSettings({...cfg, args: [...cfg.args, '--kv', format]}, policy);
    assert.throws(() => applyOrdinaryKv(cfg, format, policy), {code: 'unsupported_serving_setting'});
  }
  const invalid = {code: 'unsupported_serving_setting'};
  for (const args of [['--kv'], ['--kv=q8_0'], ['--kv', '--ctx', '8192'], ['--kv', 'int8'], ['--kv', 'k8v4'],
                      ['--kv', 'q8_0', '--kv', 'q8_0'], ['--kv', 'q4_0', '--kv', 'bf16']]) {
    assert.throws(() => assertServingSettings({...cfg, args}, policy), invalid);
  }
  for (const patch of [{spin8_mode: 'off'}, {cache_type_k: 'f16'}, {user_args: ['--kv', 'fp16']}]) {
    assert.throws(() => assertServingSettings({...cfg, ...patch}, policy), invalid);
  }
  for (const arch of [undefined, 'future', 'ling32', 'qwen35moe']) {
    const other = {...cfg, arch, args: ['--kv', 'q8_0']};
    assert.throws(() => assertServingSettings(other, nativeServingPolicy(other, 'nemochonk')), invalid);
  }
});
