// What the agent really sends to a paid provider: cache marks, output limit, effort, pictures, keys, and what it counts.
import test from 'node:test';
import assert from 'node:assert/strict';
import { fakeProvider, rig, errorOf, textOf, brief, marks, load } from './rmc-rig.mjs';

const PNG = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
const say = () => ({ text: 'ok' });

test('openrouter: a Claude model gets cache marks', async t => {
  const fake = await fakeProvider({ protocol: 'openai-chat', script: say });
  const r = await rig(t, fake, { conn: { protocol: 'openai-chat', kind: 'provider', provider: 'openrouter', name: 'OpenRouter' }, model: { id: 'anthropic/claude-opus-5.6', contextMax: 1_000_000, maxOutput: 128_000, reasoning: true } });
  await r.run('one'); await r.run('two');
  console.log('openrouter claude marks per request', fake.requests.map(x => marks(x.body)).join(' '), 'body keys', Object.keys(fake.requests[0].body).join(','), 'reasoning', JSON.stringify(fake.requests[0].body.reasoning));
  assert.ok(marks(fake.requests[1].body) > 0);
});

test('openrouter: another model gets no cache marks', async t => {
  const fake = await fakeProvider({ protocol: 'openai-chat', script: say });
  const r = await rig(t, fake, { conn: { protocol: 'openai-chat', kind: 'provider', provider: 'openrouter' }, model: { id: 'openai/gpt-5.5', contextMax: 272_000, reasoning: true } });
  await r.run('one'); assert.equal(marks(fake.requests[0].body), 0);
});

test('openai: gpt-4o is asked for no more than it can write (16,384)', async t => {
  const fake = await fakeProvider({ protocol: 'openai-responses', script: say, maxOutput: 16384 });
  const r = await rig(t, fake, { conn: { protocol: 'openai-responses', kind: 'provider', provider: 'openai', name: 'OpenAI' }, model: { id: 'gpt-4o' } });
  const f = await r.run('one'), g = await r.run('two');
  console.log('gpt-4o asked', fake.requests.map(x => `${x.body.max_output_tokens}:${x.status}`).join(' '), brief(errorOf(f) ?? f.at(-1)), brief(errorOf(g) ?? g.at(-1)));
  assert.equal(errorOf(f), null);
});

test('an unknown model: a refusal that names the maximum is corrected', async t => {
  const fake = await fakeProvider({ protocol: 'openai-chat', script: say, maxOutput: 8192 });
  const r = await rig(t, fake, { conn: { protocol: 'openai-chat' }, model: { id: 'some-model' } });
  const f = await r.run('one'), g = await r.run('two');
  console.log('unknown model asked', fake.requests.map(x => `${x.body.max_tokens ?? x.body.max_completion_tokens}:${x.status}`).join(' '), brief(errorOf(f) ?? f.at(-1)));
  assert.equal(errorOf(f), null); assert.equal(errorOf(g), null);
});

for (const [name, protocol, provider, id] of [['anthropic', 'anthropic', 'anthropic', 'claude-opus-5-6'], ['openai', 'openai-responses', 'openai', 'gpt-5.5']]) {
  test(`${name}: the chosen effort is sent`, async t => {
    const fake = await fakeProvider({ protocol, script: say });
    // reasoning and vision are what the host passes when its owner said yes (or, for pictures, by default: server/index.mjs:378)
    const r = await rig(t, fake, { conn: { protocol, kind: 'provider', provider, name }, model: { id, contextMax: 272_000, maxOutput: 128_000, reasoning: true, vision: true } });
    const seen = {};
    for (const level of ['Low', 'High', 'Max', 'Off']) { const f = await r.run(`at ${level}`, { thinking: level }); const b = fake.requests.at(-1).body; seen[level] = b.output_config?.effort ?? b.reasoning?.effort ?? null; assert.equal(errorOf(f), null, brief(errorOf(f))); }
    const b = fake.requests.at(-1).body;
    console.log(name, 'effort sent', JSON.stringify(seen), 'thinking', JSON.stringify(b.thinking), 'include', JSON.stringify(b.include));
    assert.equal(seen.Low, 'low'); assert.equal(seen.High, 'high');
  });
  test(`${name}: a picture reaches the model`, async t => {
    const fake = await fakeProvider({ protocol, script: say });
    const r = await rig(t, fake, { conn: { protocol, kind: 'provider', provider, name }, model: { id, contextMax: 272_000, maxOutput: 128_000, reasoning: true, vision: true } });
    const f = await r.run('What is on it?', { images: [{ name: 'p.png', url: PNG }] });
    const sent = JSON.stringify(fake.requests.at(-1)?.body ?? {}).includes('iVBORw0KGgo');
    console.log(name, 'picture sent', sent, 'requests', fake.requests.length, brief(errorOf(f) ?? f.at(-1)), 'notes', JSON.stringify(f.filter(x => /pictur|image/i.test(JSON.stringify(x))).slice(0, 2)).slice(0, 300));
    assert.equal(sent, true);
  });
}

for (const [protocol] of [['anthropic'], ['openai-responses'], ['openai-chat']]) {
  test(`keyless ${protocol} server answers`, async t => {
    const fake = await fakeProvider({ protocol, script: say });
    const r = await rig(t, fake, { conn: { protocol, apiKey: '' } });
    const f = await r.run('hello');
    console.log('keyless', protocol, 'requests', fake.requests.length, brief(errorOf(f) ?? f.at(-1)), '| log:', r.log().split('\n').filter(l => /No API key|credential/i.test(l)).slice(-1).join('').slice(0, 200));
    assert.equal(errorOf(f), null); assert.equal(textOf(f), 'ok');
  });
}

for (const protocol of ['anthropic', 'openai-responses', 'openai-chat']) test(`${protocol}: a stated zero cache read is counted as reported`, async t => {
  const fake = await fakeProvider({ protocol, script: say, cache: false });
  const r = await rig(t, fake, { conn: { protocol } });
  const done = (await r.run('hello')).at(-1);
  console.log('zero cache', protocol, 'cachedTokens', done.cachedTokens, 'tokensIn', done.tokensIn, JSON.stringify(done.agentUsage));
  assert.equal(done.agentUsage.readReports, 1); assert.equal(done.agentUsage.freshInput, done.tokensIn);
});
