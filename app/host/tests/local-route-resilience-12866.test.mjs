import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { createLlmProxy } from '../server/agent/llm-shape.mjs';
import { activeLocalTarget } from '../server/agent/agent-bridge.mjs';
import { buildProfile } from '../server/agent/profile.mjs';
import { friendlyFailure } from '../server/agent/events.mjs';

test('#12866: Qwen4 GSQ-RCO-Q4_K_S local routes resolve cleanly even with mixed routes and missing strata-local returns retryable 503', async t => {
  const qwen4 = {
    id: 'inst-qwen4',
    label: 'Qwen4-35B-A3B GSQ-RCO-Q4_K_S',
    modelId: 'qwen4-35b-a3b-gsq-rco-q4_k_s',
    arch: 'qwen4exp_q4_lite',
    baseUrl: 'http://127.0.0.1:18511/v1',
    context: 65536,
    key: 'launch-secret-q4',
  };
  const profile = buildProfile({
    guardLocal: true,
    local: [qwen4],
    connections: [{ id: 'cloud', name: 'Cloud', baseUrl: 'https://api.example.com/v1', protocol: 'openai-chat', apiKey: 'k', models: [{ id: 'm' }] }],
    proxyBase: 'http://127.0.0.1:9050/api/internal/agent-llm',
  });
  const localRoute = profile.routes.find(r => r.kind === 'local');
  assert.ok(localRoute);
  for (const key of [localRoute.route, ...Object.values(localRoute.shaped)]) {
    assert.equal(activeLocalTarget(profile, key, [qwen4]), qwen4.baseUrl, `resolves ${key}`);
  }
  // Even if a non-local route appeared earlier in profile.routes, local key lookup uses local-only index
  const reordered = { ...profile, routes: [...profile.routes.filter(r => r.kind !== 'local'), ...profile.routes.filter(r => r.kind === 'local')] };
  assert.equal(activeLocalTarget(reordered, localRoute.shaped[0], [qwen4]), qwen4.baseUrl);
  // Security invariant still holds: changed instance id, model id, baseUrl, or key is refused
  for (const change of [{ key: 'other' }, { modelId: 'other' }, { id: 'other' }, { baseUrl: 'http://127.0.0.1:18512/v1' }]) {
    assert.equal(activeLocalTarget(profile, localRoute.shaped[0], [{ ...qwen4, ...change }]), null);
  }

  // Proxy returns retryable 503 for temporarily missing strata-local* routes and 404 for unknown non-local/API routes
  const proxy = createLlmProxy({ targetOf: () => null, samplingNow: () => null });
  const server = http.createServer((req, res) => {
    const m = /^\/api\/internal\/agent-llm\/([^/]+)(\/.*)$/.exec(req.url);
    proxy(req, res, m[1], m[2]);
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => server.close());
  const base = `http://127.0.0.1:${server.address().port}/api/internal/agent-llm`;

  for (const localKey of ['strata-local', 'strata-local~s0', 'strata-local~s8192', 'strata-local-inst-qwen4~s0']) {
    const r = await fetch(`${base}/${localKey}/v1/chat/completions`, { method: 'POST', body: '{}' });
    assert.equal(r.status, 503, localKey);
    assert.equal(r.headers.get('retry-after'), '1', localKey);
    const body = await r.json();
    assert.equal(body.error, 'Local model route unavailable.');
  }

  for (const apiKey of ['api-cloud~s0', 'nope']) {
    const r = await fetch(`${base}/${apiKey}/v1/chat/completions`, { method: 'POST', body: '{}' });
    assert.equal(r.status, 404, apiKey);
    const body = await r.json();
    assert.equal(body.error, 'Unknown model route.');
  }
});

test('#12866: friendlyFailure distinguishes local route reload/stop from removed API connection', () => {
  assert.equal(
    friendlyFailure({ message: '503: {"error":"Local model route unavailable."}' }),
    'The local model stopped or reloaded during this turn. Send your message again to continue.',
  );
  assert.equal(
    friendlyFailure({ message: '404 "Unknown model route."' }),
    'This API model is no longer available. Choose another model in the chat picker.',
  );
});
