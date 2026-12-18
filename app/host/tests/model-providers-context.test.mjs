import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createModelProviders } from '../server/model-providers.mjs';

const MODELS_BODY = { data: [{ id: 'qwen4-35b-a3b', meta: { n_ctx: 1048576 } }] };

function providersWith(fetchImpl) {
  const directory = mkdtempSync(join(tmpdir(), 'strata-providers-'));
  return createModelProviders({ directory, fetchImpl });
}

test('discover stores the advertised context from meta.n_ctx', async () => {
  const seen = [];
  const providers = providersWith(async (url) => {
    seen.push(String(url));
    return { ok: true, status: 200, json: async () => MODELS_BODY, body: null };
  });
  const found = await providers.discover({ kind: 'custom', name: 'Local', baseUrl: 'http://127.0.0.1:8090/v1', protocol: 'openai-chat', models: [] });
  assert.equal(found.models[0].contextMax, 1048576);
  assert.ok(seen.some(u => u.endsWith('/models')));
});

test('announcedContextMax fetches once per connection/model and caches the result', async () => {
  let calls = 0;
  const providers = providersWith(async () => { calls++; return { ok: true, status: 200, json: async () => MODELS_BODY, body: null }; });
  const connection = { id: 'c1', baseUrl: 'http://127.0.0.1:8090/v1', protocol: 'openai-chat', apiKey: '' };
  assert.equal(await providers.announcedContextMax(connection, 'qwen4-35b-a3b'), 1048576);
  assert.equal(await providers.announcedContextMax(connection, 'qwen4-35b-a3b'), 1048576);
  assert.equal(calls, 1);
});

test('announcedContextMax is null for anthropic without fetching, and null on fetch failure', async () => {
  let calls = 0;
  const providers = providersWith(async () => { calls++; throw new Error('down'); });
  assert.equal(await providers.announcedContextMax({ id: 'a1', baseUrl: 'http://x/v1', protocol: 'anthropic', apiKey: '' }, 'm'), null);
  assert.equal(calls, 0);
  assert.equal(await providers.announcedContextMax({ id: 'c2', baseUrl: 'http://x/v1', protocol: 'openai-chat', apiKey: '' }, 'm'), null);
  assert.equal(calls, 1);
});

test('stream start frame carries the announced context when the saved model has none', async () => {
  const providers = providersWith(async (url) => {
    const u = String(url);
    if (u.endsWith('/models')) return { ok: true, status: 200, json: async () => MODELS_BODY, body: null };
    const encoder = new TextEncoder();
    let sent = false;
    return {
      ok: true, status: 200,
      body: { getReader: () => ({ read: async () => {
        if (sent) return { done: true };
        sent = true;
        return { done: false, value: encoder.encode('data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n') };
      }, cancel: async () => {}, releaseLock: () => {} }) },
    };
  });
  providers.save({ kind: 'custom', name: 'Local', baseUrl: 'http://127.0.0.1:8090/v1', protocol: 'openai-chat', models: [{ id: 'qwen4-35b-a3b' }] });
  const frames = [];
  const list = providers.list();
  const connectionId = list.connections[0].id;
  await providers.stream({ selection: { connectionId, modelId: 'qwen4-35b-a3b' }, message: 'hi', onFrame: f => frames.push(f) });
  assert.equal(frames[0].type, 'start');
  assert.equal(frames[0].contextMax, 1048576);
});
