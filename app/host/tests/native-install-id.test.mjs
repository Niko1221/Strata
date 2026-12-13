import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';

const family = 'qwen4exp_q4_lite', model = 'Q4_K_M', id = 'qwen4-35b-q4_k_m';

function qwen4Fixture(t) {
  const f = nativeFixture();
  t.after(() => f.cleanup());
  const own = join(f.directory, 'my-gguf'), config = 'strata-' + id + '.json';
  mkdirSync(own, { recursive: true });
  writeFileSync(join(f.repo, config), JSON.stringify({ model: id, gpu: 0, own_gguf_dir: own, args: ['--max-context', '32768'] }));
  f.installed.models.push({ model: id, config, ready: true, context: 32768 });
  const size = { ...f.catalog.families[0].sizes[0], id, model };
  f.catalog.families.push({ family, title: 'Qwen4-35B', sizes: [size] });
  return { ...f, own, size, config, last: () => f.rpcCalls.filter(c => c.name === 'strata_install').at(-1).arguments };
}

test('preparing a Qwen4 run id uses its exact catalog size and keeps the external GGUF folder', async t => {
  const f = qwen4Fixture(t);
  for (const args of [{ family, model: id }, { model: id }, { family, model }]) {
    await f.control.plan(args);
    const sent = f.last();
    assert.equal(sent.model, model);
    assert.equal(sent.family, family);
    assert.equal(sent.gguf_dir, f.own);
    assert.equal(sent.confirm, false);
  }
  const job = f.control.operation('install', { family, model: id, context: 32768 });
  const done = await finishJob(f.control, job.id);
  assert.equal(done.state, 'done', done.error);
  const sent = f.rpcCalls.find(c => c.name === 'strata_install' && c.arguments.confirm).arguments;
  assert.equal(sent.model, model);
  assert.equal(sent.gguf_dir, f.own);
});

test('after setup, load and the context choice use the run id supplied by the catalog', async t => {
  const f = qwen4Fixture(t);
  await f.control.refresh();
  const job = f.control.operation('install', { family, model, context: 32768, contextChosen: true, loadAfter: true });
  const done = await finishJob(f.control, job.id);
  assert.equal(done.state, 'done', done.error);
  assert.equal(f.control.resolveInstance(done.result.instanceId).model, id);
  assert.equal(JSON.parse(readFileSync(join(f.repo, f.config))).ui_context_chosen, true);
});

test('unknown, mismatched or ambiguous run ids stay unchanged for Control to reject', async t => {
  const f = qwen4Fixture(t);
  f.catalog.families.push({ family: 'other', title: 'Other', sizes: [{ ...f.size, model: 'Q8_0' }] });
  for (const args of [{ model: id }, { family: 'qwen', model: id }, { family, model: id + '-custom' }]) {
    await f.control.plan(args);
    assert.equal(f.last().model, args.model);
    assert.equal(f.last().family, args.family);
    assert.equal(f.last().gguf_dir, undefined);
  }
});
