// Host modules called directly: discovery of limits, plain chat that was cut, and what the usage frames say about cost.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fakeProvider, load } from './rmc-rig.mjs';
const { createModelProviders } = await load('server/model-providers.mjs');
const { buildProfile } = await load('server/agent/profile.mjs');
const { TurnProjector } = await load('server/agent/events.mjs');

// The row shape of Anthropic's Models API (bundled reference shared/models.md).
const ROW = { type: 'model', id: 'claude-opus-5-6', display_name: 'Claude Opus 5.6', created_at: '2026-11-01T00:00:00Z', max_input_tokens: 1000000, max_tokens: 128000, capabilities: { image_input: { supported: true }, thinking: { supported: true, types: { adaptive: { supported: true }, enabled: { supported: false } } }, effort: { supported: true } } };
async function service(t, protocol, script, models) {
  const fake = await fakeProvider({ protocol, script, models }), directory = mkdtempSync(join(tmpdir(), 'rmc-h-'));
  t.after(async () => { await fake.close(); rmSync(directory, { recursive: true, force: true }); });
  return { fake, s: createModelProviders({ directory }) };
}
test('anthropic discovery reads the window, the output limit, pictures and thinking', async t => {
  const { fake, s } = await service(t, 'anthropic', () => ({ text: 'x' }), [ROW]);
  const { models } = await s.discover({ kind: 'custom', name: 'A', baseUrl: fake.url, protocol: 'anthropic', apiKey: 'k' });
  console.log('discovered', JSON.stringify(models[0]));
  const p = buildProfile({ connections: [{ id: 'a', name: 'A', baseUrl: fake.url, protocol: 'anthropic', apiKey: 'k', models }] });
  const m = JSON.parse(p.patch.split('\n').slice(1).join('\n')).find(e => e.id === 'llm-pi-ai').config.providers['api-a'].models[0];
  console.log('profile entry', JSON.stringify(m));
  assert.equal(models[0].contextMax, 1000000); assert.equal(models[0].maxOutput, 128000); assert.equal(models[0].vision, true); assert.equal(models[0].reasoning, true);
});
for (const [protocol, stop] of [['anthropic', 'max_tokens'], ['openai-chat', 'length'], ['openai-responses', 'length']]) test(`plain chat over ${protocol}: a cut reply says so`, async t => {
  const { fake, s } = await service(t, protocol, () => ({ text: 'The first half of the', stop }));
  const c = s.save({ kind: 'custom', name: 'A', baseUrl: fake.url, protocol, apiKey: 'k', models: [{ id: 'm', maxOutput: 64000 }] }).connections[0];
  const frames = []; let error = null;
  try { await s.stream({ selection: { connectionId: c.id, modelId: 'm' }, message: 'long', onFrame: f => frames.push(f) }); } catch (e) { error = e.message; }
  console.log('plain chat', protocol, 'asked max_tokens', fake.requests[0].body.max_tokens, 'last frame', JSON.stringify(frames.at(-1)), 'error', error);
  if (protocol !== 'openai-responses') assert.equal(frames.at(-1).finishReason, 'length'); else assert.match(String(error), /stopped before completing/);
});
test('two turns with the same tokens and a 13-fold price difference look different', { todo: 'no frame carries a price yet: a wish, not a fault' }, () => {
  const turn = usage => { const p = new TurnProjector(); p.consume({ type: 'event', event: { type: 'assistant/message', time: 10, data: { usage } } }); p.ended = { kind: 'completed' }; return p.finish({}).at(-1); };
  const cached = turn({ inputTokens: 0, outputTokens: 0, cacheReadTokens: 1_000_000, cacheWriteTokens: 0 }), fresh = turn({ inputTokens: 0, outputTokens: 100_000, cacheReadTokens: 0, cacheWriteTokens: 900_000 });
  const price = u => (u.i * 4 + u.o * 20 + u.r * 0.2 + u.w * 5) / 1e6;
  console.log('cached', JSON.stringify(cached.agentUsage), '= $', price({ i: 0, o: 0, r: 1e6, w: 0 }), '\nfresh', JSON.stringify(fresh.agentUsage), '= $', price({ i: 0, o: 1e5, r: 0, w: 9e5 }));
  const keys = [...Object.keys(cached), ...Object.keys(cached.agentUsage)]; console.log('fields', keys.join(','));
  assert.equal(cached.agentUsage.reportedTokens, fresh.agentUsage.reportedTokens);
  assert.ok(keys.some(k => /cost|price|usd/i.test(k)), 'a frame says what the turn cost');
});
