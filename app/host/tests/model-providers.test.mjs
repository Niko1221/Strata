import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createModelProviders, normalizeBaseUrl, PROVIDER_CATALOG } from '../server/model-providers.mjs';
import { createMockModelApi } from './mock-model-api.mjs';
import { assertPrivate } from './helpers/assert-private.mjs';
import { countTokens } from '../server/agent/context-budget.mjs';

test('connections persist, redact keys, retain unchanged keys, and validate endpoints/models', async t => {
  const directory = mkdtempSync(join(tmpdir(), 'strata-providers-'));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const service = createModelProviders({ directory });
  const draft = { kind: 'custom', name: 'Other PC', baseUrl: 'http://192.168.1.20:1234/v1/', protocol: 'openai-chat', apiKey: 'test-key', models: [{ id: 'my-model', name: 'My model' }] };
  const saved = service.save(draft).connections[0];
  assert.equal(saved.baseUrl, 'http://192.168.1.20:1234/v1');
  assert.equal(saved.apiKeySet, true); assert.equal('apiKey' in saved, false);
  assertPrivate(join(directory, 'model-providers.json'));
  service.save({ ...saved, apiKey: '' });
  assert.equal(JSON.parse(readFileSync(join(directory, 'model-providers.json')))[0].apiKey, 'test-key');
  const reopened = createModelProviders({ directory });
  assert.deepEqual(reopened.list(), service.list());
  reopened.save({ ...saved, apiKey: '', baseUrl: 'http://192.168.1.21:1234/v1' });
  assert.equal(reopened.list().connections[0].apiKeySet, false);
  assert.throws(() => service.save({ ...draft, models: [] }), /at least one/);
  assert.throws(() => service.save({ ...draft, models: [{ id: 'a' }, { id: 'a' }] }), /unique/);
  for (const url of ['file:///tmp', 'https://user:pass@example.com/v1', 'https://a/v1?key=secret', 'https://a/v1/chat/completions']) assert.throws(() => normalizeBaseUrl(url));
  reopened.remove(saved.id); assert.equal(reopened.list().connections.length, 0);
  assert.throws(() => reopened.resolve({ connectionId: saved.id, modelId: 'my-model' }), /no longer/);
});

test('discovery uses provider auth, pagination, and avoids redirect/error credential leaks', async t => {
  const mock = await createMockModelApi(), directory = mkdtempSync(join(tmpdir(), 'strata-providers-'));
  t.after(async () => { await mock.close(); rmSync(directory, { recursive: true, force: true }); });
  const service = createModelProviders({ directory });
  const draft = { kind: 'custom', name: 'Mock', baseUrl: mock.baseUrl, protocol: 'openai-chat', apiKey: 'test-key', models: [{ id: 'mock-chat' }] };
  assert.equal((await service.discover(draft)).models.length, 2);
  assert.equal(mock.requests[0].headers.authorization, 'Bearer test-key');
  assert.equal((await service.discover({ ...draft, protocol: 'anthropic' })).models.length, 3);
  assert.equal(mock.requests[1].headers['x-api-key'], 'test-key');
  const before = mock.requests.length;
  await assert.rejects(service.discover({ ...draft, baseUrl: mock.baseUrl.replace('/v1', '/redirect') }), /Could not reach/);
  assert.equal(mock.requests.length, before + 1);
  await assert.rejects(service.discover({ ...draft, baseUrl: mock.baseUrl.replace('/v1', '/bad') }), err => !err.message.includes('test-key') && /credentials/.test(err.message));
});

for (const protocol of ['openai-chat', 'openai-responses', 'anthropic']) test(`${protocol} forwards history, streams text, and records reported usage`, async t => {
  const mock = await createMockModelApi(), directory = mkdtempSync(join(tmpdir(), 'strata-providers-'));
  t.after(async () => { await mock.close(); rmSync(directory, { recursive: true, force: true }); });
  const service = createModelProviders({ directory });
  const connection = service.save({ kind: 'custom', name: 'Mock', baseUrl: mock.baseUrl, protocol, apiKey: 'test-key', models: [{ id: 'mock-chat' }] }).connections[0];
  const frames = [];
  const result = await service.stream({ selection: { connectionId: connection.id, modelId: 'mock-chat' }, message: 'New prompt', history: [{ role: 'user', content: 'Earlier prompt' }, { role: 'assistant', content: 'Earlier answer' }], systemPrompt: 'Be clear.', onFrame: frame => frames.push(frame) });
  assert.match(frames.filter(f => f.type === 'delta').map(f => f.text).join(''), /Hello.*test API/);
  assert.equal(result.tokensIn, 14); assert.equal(result.tokensOut, 7); assert.equal(result.usageSource, 'reported');
  assert.equal(frames.at(-1).type, 'done');
  const body = mock.requests[0].body;
  assert.deepEqual((body.messages ?? body.input).slice(-3).map(m => m.content), ['Earlier prompt', 'Earlier answer', 'New prompt']);
  if (protocol === 'openai-responses') assert.equal(body.store, false);
});

test('truncated streams, provider stream errors, and cancellation preserve output without a false done', async t => {
  const mock = await createMockModelApi(), directory = mkdtempSync(join(tmpdir(), 'strata-providers-'));
  t.after(async () => { await mock.close(); rmSync(directory, { recursive: true, force: true }); });
  const service = createModelProviders({ directory });
  const connection = service.save({ kind: 'custom', name: 'Mock', baseUrl: mock.baseUrl, protocol: 'openai-chat', apiKey: 'test-key', models: ['truncated', 'stream-error', 'slow'].map(id => ({ id })) }).connections[0];
  for (const modelId of ['truncated', 'stream-error']) {
    const frames = [];
    await assert.rejects(service.stream({ selection: { connectionId: connection.id, modelId }, message: 'Test', onFrame: frame => frames.push(frame) }), err => !err.message.includes('test-key'));
    assert.equal(frames.some(f => f.type === 'done'), false);
  }
  const controller = new AbortController(), frames = [];
  await assert.rejects(service.stream({ selection: { connectionId: connection.id, modelId: 'slow' }, message: 'Test', signal: controller.signal, onFrame: frame => { frames.push(frame); if (frame.type === 'delta') controller.abort(); } }), { name: 'AbortError' });
  assert.equal(frames.find(f => f.type === 'delta').text, 'Partial'); assert.equal(frames.some(f => f.type === 'done'), false);
});


test('a chat that is too long, missing credit and a broken answer are named, without the words of the server', async t => {
  const directory = mkdtempSync(join(tmpdir(), 'strata-providers-')); let reply;
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const service = createModelProviders({ directory, fetchImpl: async () => reply() }), frames = [];
  const connection = service.save({ kind: 'custom', name: 'Mock', baseUrl: 'http://127.0.0.1:9/v1', protocol: 'openai-chat', apiKey: 'test-key', models: [{ id: 'm' }] }).connections[0];
  const said = answer => { reply = answer; return service.stream({ selection: { connectionId: connection.id, modelId: 'm' }, message: 'Test', onFrame: f => frames.push(f) }).then(() => 'done', e => e.message); };
  const refused = (status, message) => said(() => new Response(JSON.stringify({ error: { message } }), { status }));
  const LONG = 'This chat is too long for the model. Start a new chat, or choose a model with a larger window.';
  assert.equal(await refused(400, "This model's maximum context length is 8192 tokens. However, your messages resulted in 21000 tokens. test-key"), LONG);
  assert.equal(await refused(413, 'Request exceeds the maximum size'), LONG);
  assert.equal(await refused(429, 'Request too large for m on tokens per min (TPM): Limit 30000, Requested 40133.'), LONG, 'later is no better');
  assert.match(await refused(402, 'Insufficient credits.'), /out of credit/);
  assert.match(await refused(403, 'Access to the 1M context window is not enabled for your account'), /rejected the credentials/);
  assert.match(await refused(429, 'Extra usage is required for a context window of 1M tokens'), /rate limited or out of credit/);
  assert.equal(await refused(400, 'Unsupported value test-key'), 'The model API returned HTTP 400. Check the connection and try again.');
  let n = 0;
  assert.equal(await said(() => new Response(new ReadableStream({ pull(c) { if (n++) c.error(new TypeError('terminated')); else c.enqueue(new TextEncoder().encode('data: {"choices":[{"index":0,"delta":{"content":"Half"}}]}\n\n')); } }))), 'The API connection ended early. Partial output is preserved; try again.');
  assert.equal(frames.findLast(f => f.type === 'delta').text, 'Half');
});

for (const protocol of ['openai-chat', 'openai-responses', 'anthropic']) test(`${protocol}: a chat without the agent that is longer than the window goes on without its oldest messages`, async t => {
  const directory = mkdtempSync(join(tmpdir(), 'strata-providers-')), sent = []; t.after(() => rmSync(directory, { recursive: true, force: true }));
  const done = { 'openai-chat': 'data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n', 'openai-responses': 'data: {"type":"response.output_text.delta","delta":"ok"}\n\ndata: {"type":"response.completed","response":{}}\n\n', anthropic: 'data: {"type":"content_block_delta","delta":{"text":"ok"}}\n\ndata: {"type":"message_stop"}\n\n' }[protocol];
  const service = createModelProviders({ directory, fetchImpl: async (url, { body }) => { const said = JSON.parse(body), list = said.messages ?? said.input, tokens = countTokens(JSON.stringify(list)); sent.push({ list, tokens }); return tokens > 7900 ? new Response('{"error":{"message":"This model\'s maximum context length is 8192 tokens."}}', { status: 400 }) : new Response(done); } });
  const { connections } = service.save({ kind: 'custom', name: 'Own', baseUrl: 'http://127.0.0.1:9/v1', protocol, models: [{ id: 'known', contextMax: 8192 }, { id: 'unknown' }] });
  const history = Array.from({ length: 30 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: `MESSAGE-${i} ` + 'words of the talk '.repeat(200) }));
  const ask = async (modelId, message) => { sent.length = 0; await service.stream({ selection: { connectionId: connections[0].id, modelId }, message, history, systemPrompt: 'Be clear.', onFrame() {} }); return sent; };
  for (const [model, most] of [['known', 1], ['unknown', 4]]) {
    const tries = await ask(model, 'NEWEST'), { list, tokens } = tries.at(-1), talk = list.filter(m => m.role !== 'system');
    assert.ok(tries.length <= most, `${tries.length} requests`); assert.ok(tokens > 2000 && tokens < 7000);
    assert.equal(talk.at(-1).content, 'NEWEST'); assert.match(talk.at(-2).content, /MESSAGE-29 /); assert.equal(talk[0].role, 'user', 'it begins with a message of the person');
    if (protocol === 'openai-chat') assert.equal(list[0].content, 'Be clear.');
  }
  await assert.rejects(ask('unknown', 'word '.repeat(9000)), /too long for the model/); assert.equal(sent.at(-1).list.filter(m => m.role !== 'system').length, 1, 'a message that never fits is still refused, and it ends');
});

test('every API key preset discovers and streams with its configured protocol', async t => {
  const mock = await createMockModelApi(), directory = mkdtempSync(join(tmpdir(), 'strata-presets-'));
  t.after(async () => { await mock.close(); rmSync(directory, { recursive: true, force: true }); });
  const service = createModelProviders({ directory });
  assert.ok(PROVIDER_CATALOG.length >= 20);
  assert.equal(new Set(PROVIDER_CATALOG.map(p => p.id)).size, PROVIDER_CATALOG.length);
  for (const preset of PROVIDER_CATALOG) {
    if (preset.baseUrl) assert.equal(normalizeBaseUrl(preset.baseUrl), preset.baseUrl);
    const draft = { kind: 'provider', provider: preset.id, baseUrl: mock.baseUrl, apiKey: 'test-key', models: [{ id: 'mock-chat' }] };
    assert.ok((await service.discover(draft)).models.length > 0, preset.name);
    const connection = service.save(draft).connections.at(-1);
    assert.equal(connection.protocol, preset.protocol);
    const frames = [];
    await service.stream({ selection: { connectionId: connection.id, modelId: 'mock-chat' }, message: 'Test', onFrame: f => frames.push(f) });
    assert.equal(frames.at(-1).type, 'done', preset.name);
    const request = mock.requests.at(-1);
    if (preset.protocol === 'anthropic') assert.equal(request.headers['x-api-key'], 'test-key');
    else assert.equal(request.headers.authorization, 'Bearer test-key');
    if (preset.protocol === 'openai-chat' && !['deepseek','openrouter','google','moonshotai'].includes(preset.id)) assert.equal(request.body.stream_options, undefined, 'optional usage parameter is not assumed for newly added providers');
  }
  assert.throws(() => service.save({ kind: 'provider', provider: 'qwen', apiKey: 'test-key', models: [{ id: 'test' }] }), /full http/);
});

test('each configured protocol distinguishes terminal success from limits on an open connection', { timeout: 5000 }, async t => {
  const directory = mkdtempSync(join(tmpdir(), 'strata-api-end-'));
  t.after(() => rmSync(directory, { recursive:true, force:true }));
  let events;
  const fetchImpl = async () => new Response(new ReadableStream({
    start(c) {
      for (const event of events)
        c.enqueue(Buffer.from('data: ' + (typeof event === 'string' ? event : JSON.stringify(event)) + '\r\n\r\n'));
    },
  }));
  const service = createModelProviders({directory, fetchImpl});
  for (const [protocol, prefix, good, bad] of [
    ['openai-chat', {choices:[{delta:{reasoning:'thinking',content:'visible'}}]},
      [{choices:[{finish_reason:'stop'}]}, {usage:{prompt_tokens:2,completion_tokens:3}}, '[DONE]'],
      [{choices:[{finish_reason:'length'}]}, '[DONE]']],
    ['openai-responses', {type:'response.output_text.delta',delta:'visible'},
      [{type:'response.completed',response:{status:'completed'}}], [{type:'response.incomplete'}]],
    ['anthropic', {type:'content_block_delta',delta:{text:'visible'}},
      [{type:'message_stop'}], [{type:'message_delta',delta:{stop_reason:'max_tokens'}},{type:'message_stop'}]],
  ]) {
    const connection = service.save({kind:'custom', name:protocol, baseUrl:'http://127.0.0.1:5999/v1',protocol,models:[{id:'m'}]}).connections.at(-1);
    const selection = {connectionId:connection.id, modelId:'m'};
    const frames = [];
    const run = () => service.stream({selection, message:'Hi', onFrame:f=>frames.push(f)});
    events = [prefix, ...bad];
    if (protocol === 'openai-responses') {   // it does not say why it stopped
      await assert.rejects(run());
      assert.equal(frames.at(-1).text, 'visible');
      assert(!frames.some(f=>f.type === 'done'));
    } else {
      assert.equal((await run()).finishReason, 'length', 'cut at its limit: the page says how to go on');
      assert.deepEqual(frames.slice(-2).map(f=>f.text ?? f.finishReason), ['visible', 'length']);
    }
    events = [prefix, ...good];
    await run();
    assert.equal(frames.at(-1).finishReason,'stop');
    if (protocol === 'openai-chat') assert.equal(frames.at(-1).tokensOut,3);
  }
});
