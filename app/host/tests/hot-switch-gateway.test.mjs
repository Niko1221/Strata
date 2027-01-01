import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { createHotSwitcher, HotSwitchError, readyInstalledModels } from '../server/hot-switch.mjs';
import { nativeGateway } from '../server/native-gateway.mjs';
import { installedModelEntries, nativeModelEntries } from '../server/native-models.mjs';
import * as serving from '../server/serving.mjs';

function makeMockRes() {
  const res = new EventEmitter();
  res.statusCode = 0;
  res.headers = {};
  res.headersSent = false;
  res.writableEnded = false;
  res.destroyed = false;
  let body = '';
  res.writeHead = (status, headers = {}) => { res.statusCode = status; res.headers = headers; res.headersSent = true; };
  res.write = chunk => { body += Buffer.isBuffer(chunk) ? chunk.toString('utf8') : String(chunk); return true; };
  res.end = chunk => { if (chunk) body += Buffer.isBuffer(chunk) ? chunk.toString('utf8') : String(chunk); res.writableEnded = true; res.emit('close'); };
  res.json = () => JSON.parse(body);
  res.text = () => body;
  return res;
}

function makeFakeControl() {
  const installed = [
    { model: 'qwen4-compact', model_name: 'Qwen4-35B-A3B-Compact', ready: true, context: 32768, images: 'gpu', aliases: ['compact'] },
    { model: 'glimmer-q4', model_name: 'Muse-Glimmer-1.5-Q4', ready: true, context: 65536, images: 'off', aliases: ['glimmer'] },
  ];
  let instances = [
    { id: 'inst-1', model: 'qwen4-compact', apiModelId: 'Qwen4-35B-A3B-Compact', label: 'Qwen4 Compact', status: 'ready', phase: 'idle', port: 18501, key: 'eng-key', gpus: [0], aliases: ['compact'], context: 32768 },
  ];
  const jobs = [];
  let seq = 1;
  let unloadCount = 0;
  let loadCount = 0;
  let loadDelayMs = 10;
  let failLoadFor = null;

  const control = {
    state: () => ({ available: true, instances, jobs, installed: { models: installed } }),
    readyInstances: () => instances.filter(i => i.status === 'ready'),
    resolveInstance(asked) {
      if (!asked) {
        if (instances.length === 1) return instances[0];
        throw new Error('Choose a loaded model ID.');
      }
      const hit = instances.find(i => i.status === 'ready' && (i.apiModelId === asked || i.model === asked || i.id === asked || (i.aliases ?? []).includes(asked)));
      if (!hit) throw new Error('Choose a loaded model ID.');
      return hit;
    },
    async unload(id) {
      unloadCount++;
      instances = instances.filter(i => i.id !== id);
    },
    async operation(kind, args) {
      assert.equal(kind, 'load');
      loadCount++;
      const job = { id: `load-${++seq}`, kind: 'load', state: 'running', model: args.model, error: null };
      jobs.push(job);
      setTimeout(() => {
        if (failLoadFor === args.model) {
          job.state = 'error';
          job.error = 'Simulated VRAM failure';
          return;
        }
        const meta = installed.find(m => m.model === args.model);
        instances = [{
          id: `inst-${seq}`,
          model: meta.model,
          apiModelId: meta.model_name,
          label: meta.model_name,
          status: 'ready',
          phase: 'idle',
          port: 18500 + seq,
          key: 'eng-key',
          gpus: [0],
          aliases: meta.aliases,
          context: meta.context,
        }];
        job.state = 'done';
      }, loadDelayMs);
      return job;
    },
    counts: () => ({ unloadCount, loadCount, instanceCount: instances.length }),
    setLoadDelay: ms => { loadDelayMs = ms; },
    setFailLoadFor: model => { failLoadFor = model; },
  };
  return control;
}

test('G-37 (#6332, #7078): hotSwitchModels is OFF by default and uninstalled/unloaded Strata model stays 404 when OFF', async () => {
  assert.equal(serving.state().hotSwitchModels, false, 'hotSwitchModels must default to OFF');

  const control = makeFakeControl();
  const res = makeMockRes();
  await nativeGateway({
    req: { headers: { 'user-agent': 'OpenAI-JS' } },
    res,
    path: '/v1/chat/completions',
    body: { model: 'iq3_s', messages: [{ role: 'user', content: 'hi' }] },
    control,
    serving,
    fetcher: async () => Response.json({ choices: [{ message: { content: 'ok' } }] }),
    hotSwitch: null,
  });
  assert.equal(res.statusCode, 404);
  assert.equal(res.json().error.code, 'model_not_found');
});

test('G-37 (#6332, #6931, #7078, #7914): 10x A<->B hot-switches via unified gateway leave 0 orphan engines, coalesce concurrent calls, and return 404 for uninstalled models', async () => {
  const control = makeFakeControl();
  const switcher = createHotSwitcher({ control, serving, pollMs: 5, defaultTimeoutMs: 5000 });
  const hotSwitch = (asked, signal) => switcher.switchTo(asked, { signal, timeoutMs: 5000 });

  const fetcher = async (url, init) => {
    const sent = JSON.parse(init.body);
    return Response.json({
      model: sent.model,
      choices: [{ message: { content: `reply-from-${sent.model}` } }],
      usage: { prompt_tokens: 10, completion_tokens: 5 },
    });
  };

  // 10 alternating switches between Model B and Model A.
  for (let i = 0; i < 10; i++) {
    const want = i % 2 === 0 ? 'Muse-Glimmer-1.5-Q4' : 'Qwen4-35B-A3B-Compact';
    const res = makeMockRes();
    await nativeGateway({
      req: { headers: { authorization: 'Bearer sk-strata-stable-key-1234', 'user-agent': 'Cursor/1.0' } },
      res,
      path: '/v1/chat/completions',
      body: { model: want, messages: [{ role: 'user', content: `turn ${i}` }] },
      control,
      serving,
      fetcher,
      hotSwitch,
    });
    assert.equal(res.statusCode, 200);
    assert.equal(res.json().model, want);
    assert.equal(control.counts().instanceCount, 1, 'exactly one engine instance must remain loaded');
  }
  assert.equal(control.counts().loadCount, 10);
  assert.equal(control.counts().unloadCount, 10);

  // Concurrent requests targeting the same target model coalesce into ONE switch.
  control.setLoadDelay(40);
  const res1 = makeMockRes(), res2 = makeMockRes();
  await Promise.all([
    nativeGateway({ req: { headers: {} }, res: res1, path: '/v1/chat/completions', body: { model: 'Muse-Glimmer-1.5-Q4', messages: [] }, control, serving, fetcher, hotSwitch }),
    nativeGateway({ req: { headers: {} }, res: res2, path: '/v1/chat/completions', body: { model: 'glimmer-q4', messages: [] }, control, serving, fetcher, hotSwitch }),
  ]);
  assert.equal(res1.statusCode, 200);
  assert.equal(res2.statusCode, 200);
  assert.equal(control.counts().loadCount, 11, 'concurrent same-target requests must coalesce into a single load');

  // Uninstalled Strata catalog model STILL returns 404 even when hot-switch is ON!
  const missingRes = makeMockRes();
  await nativeGateway({
    req: { headers: {} },
    res: missingRes,
    path: '/v1/chat/completions',
    body: { model: 'iq3_s', messages: [] },
    control,
    serving,
    fetcher,
    hotSwitch,
  });
  assert.equal(missingRes.statusCode, 404);
  assert.equal(missingRes.json().error.code, 'model_not_found');

  // Failed load returns 503 and does NOT wedge subsequent switches.
  control.setLoadDelay(5);
  control.setFailLoadFor('qwen4-compact');
  const failRes = makeMockRes();
  await nativeGateway({
    req: { headers: {} },
    res: failRes,
    path: '/v1/chat/completions',
    body: { model: 'qwen4-compact', messages: [] },
    control,
    serving,
    fetcher,
    hotSwitch,
  });
  assert.equal(failRes.statusCode, 503);
  assert.equal(failRes.json().error.code, 'model_switch_failed');

  // Lock must still work cleanly after a failed load.
  control.setFailLoadFor(null);
  const recoverRes = makeMockRes();
  await nativeGateway({
    req: { headers: {} },
    res: recoverRes,
    path: '/v1/chat/completions',
    body: { model: 'qwen4-compact', messages: [] },
    control,
    serving,
    fetcher,
    hotSwitch,
  });
  assert.equal(recoverRes.statusCode, 200);
  assert.equal(recoverRes.json().model, 'Qwen4-35B-A3B-Compact');
});

test('G-37: installedModelEntries exposes unloaded installed models on GET /v1/models without duplicating loaded ones', () => {
  const control = makeFakeControl();
  const liveRows = nativeModelEntries(control.readyInstances());
  const seen = new Set(liveRows.map(r => r.id));
  const extra = installedModelEntries(readyInstalledModels(control), seen);
  const all = [...liveRows, ...extra];
  assert.ok(all.some(r => r.id === 'Qwen4-35B-A3B-Compact' && r.status.value === 'loaded'));
  assert.ok(all.some(r => r.id === 'Muse-Glimmer-1.5-Q4' && r.status.value === 'unloaded' && r.status.on_demand === true));
  assert.equal(all.filter(r => r.id === 'Qwen4-35B-A3B-Compact').length, 1);
});

test('G-37: switchTo times out cleanly with 503 when an active request refuses to drain', async () => {
  const control = makeFakeControl();
  const stuckServing = { state: () => ({ requests: [{ id: 'busy-1', state: 'generating' }] }) };
  const switcher = createHotSwitcher({ control, serving: stuckServing, pollMs: 10, defaultTimeoutMs: 60 });
  await assert.rejects(
    () => switcher.switchTo('glimmer-q4', { timeoutMs: 60 }),
    err => err instanceof HotSwitchError && err.status === 503 && err.code === 'model_switch_timeout',
  );
  assert.equal(control.counts().unloadCount, 0, 'must never unload while active request has not drained');
});
