import test from 'node:test';
import assert from 'node:assert/strict';
import { apply as applyContextPlugin } from '../server/agent/plugins/strata-context.mjs';
import { buildProfile, localOutputBudget } from '../server/agent/profile.mjs';

async function localRequestStream(contextWindow, provider = 'strata-local', maxTokens = localOutputBudget(contextWindow), config = {}, holds = 0) {
  const adapter = {
    modelOf: () => ({ contextWindow, maxTokens }),
    streamWithSnapshot: options => options,
  };
  const llm = {
    adapters: new Map([[provider, { adapter }]]),
    prepareCall: async () => ({ stream: options => adapter.streamWithSnapshot(options) }),
  };
  const session = { id: 's', log: [], surface: { nodes: [] }, eventAt: () => undefined };
  applyContextPlugin({ llm, inject: () => {}, on: () => {}, get: name => (name === 'agents' ? { get: () => ({ session }) } : undefined), tokenMeter: { measure: () => ({ nodes: [], surfaceTokens: holds, totalTokens: holds }) } }, config);
  const { stream } = await llm.prepareCall({ provider });
  return {
    maxTokens,
    request: options => stream({ provider, model: 'test-model', ...options }),
  };
}

test('the local reply ceiling still expands the profile default at 512K', async () => {
  const { maxTokens, request } = await localRequestStream(524288);
  assert.equal(maxTokens, 32768);
  assert.equal(request({ maxTokens }).maxTokens, 65536);
  assert.equal(request({}).maxTokens, 65536);
});

test('auxiliary requests and distinct explicit limits keep their output budgets', async () => {
  const { maxTokens, request } = await localRequestStream(65536);
  assert.equal(request({ maxTokens }).maxTokens, 32768);
  assert.equal(request({ maxTokens, purpose: 'compaction' }).maxTokens, maxTokens);
  assert.equal(request({ maxTokens, purpose: 'session-title' }).maxTokens, maxTokens);
  assert.equal(request({ maxTokens: 16384 }).maxTokens, 16384);
});

test('a provider model with a small window keeps the share of a local one free and may still write half its window, never more than its provider allows', async () => {
  const rows = [['far', 40_960, 40_960], ['open', 32_768, null], ['short', 32_768, 8192], ['wide', 200_000, 64_000]];
  const { patch } = buildProfile({ connections: [{ id: 'c1', name: 'C', baseUrl: 'https://api.example.com/v1', protocol: 'openai-chat', apiKey: 'k', models: rows.map(([id, contextMax, maxOutput]) => ({ id, contextMax, maxOutput })) }] });
  const entries = JSON.parse(patch.split('\n').slice(1).join('\n')), [route, { models }] = Object.entries(entries.find(e => e.id === 'llm-pi-ai').config.providers)[0], { config } = entries.flatMap(e => e.insert ?? []).find(e => e.id === 'strata-context');
  const asked = await Promise.all(models.map(async m => [m.maxTokens, (await localRequestStream(m.contextWindow, route, m.maxTokens, config)).request({ model: m.id }).maxTokens ?? m.maxTokens]));
  assert.deepEqual(asked, [[10_240, 20_480], [8192, 16_384], [8192, 8192], [64_000, 64_000]]);
  for (const [holds, reply] of [[20_000, 10_720], [23_000, 8192]]) { const { request } = await localRequestStream(32_768, route, 8192, config, holds); assert.equal(request({ model: 'open', maxTokens: 8192 }).maxTokens, reply, `a provider that counts prompt and reply together is not asked for more than is free beside ${holds}`); }
});
