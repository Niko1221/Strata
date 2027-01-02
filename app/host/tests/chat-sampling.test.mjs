import test from 'node:test';
import assert from 'node:assert/strict';
import { proxyCompletion } from '../server/inference.mjs';
import { get } from '../server/store.mjs';

test('direct chat forwards only non-default response settings', async () => {
  const previousFetch = globalThis.fetch;
  const previousExpert = get().expert;
  let body;
  globalThis.fetch = async (_url, options) => {
    body = JSON.parse(options.body);
    return new Response('data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n', { headers: { 'content-type': 'text/event-stream' } });
  };
  try {
    get().expert = {};
    await proxyCompletion({ baseUrl: 'http://example.test/v1', message: 'Hello', onFrame() {} });
    for (const field of ['temperature', 'top_p', 'top_k', 'repeat_penalty', 'seed', 'experimental_speed_projection', 'max_tokens']) {
      assert.equal(Object.hasOwn(body, field), false, `${field} should be left to the model`);
    }
    get().expert = { 'sample.temp': 0.2, 'sample.topK': 10, 'sample.seed': 7, 'sample.speedProjection': false, 'sample.maxTokens': 500 };
    await proxyCompletion({ baseUrl: 'http://example.test/v1', message: 'Hello', onFrame() {} });
    assert.equal(body.temperature, 0.2);
    assert.equal(body.top_k, 10);
    assert.equal(body.seed, 7);
    assert.equal(body.experimental_speed_projection, false);
    assert.equal(body.max_tokens, 500);
    assert.equal(Object.hasOwn(body, 'top_p'), false);
  } finally {
    globalThis.fetch = previousFetch;
    get().expert = previousExpert;
  }
});
