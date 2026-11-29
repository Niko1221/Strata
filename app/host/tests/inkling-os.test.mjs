import assert from 'node:assert/strict';
import http from 'node:http';
import { once } from 'node:events';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';
import { createLlmProxy } from '../server/agent/llm-shape.mjs';
import { buildProfile } from '../server/agent/profile.mjs';
import { inklingOsCompletion, isInklingOsConnection } from '../server/inkling-os.mjs';

const model = 'Inkling-2-Mini-SQv2-20-CHiPS';
const connection = { id: 'inkling', protocol: 'openai-chat', name: 'Inkling2 CUDA Engine (local)',
  baseUrl: 'http://127.0.0.1:18083/v1', models: [{ id: model, vision: true, contextMax: 131072 }] };
const resident = { state: 'ready', pid: 123, model, context_length: 4096 };
const payload = { model, stream: true, max_completion_tokens: 1024, reasoning_effort: 'medium',
  messages: [{ role: 'developer', content: [{ type: 'text', text: 'Answer briefly.\u000c\n\t' }] }, { role: 'user', content: '2 + 2?' }] };
const capacityError = () => Response.json({ error: 'context_length must fit the prompt and output and be at most 131072' }, { status: 400 });
const tools = [{ type: 'function', function: { name: 'example', parameters: { type: 'object' } } }];

test('the named loopback connection uses the resident guard on all Harness model selections', () => {
  assert.ok(isInklingOsConnection(connection));
  for (const baseUrl of ['https://example.org/v1', 'http://10.0.0.1/v1', 'http://127.0.0.1/v1?x=1']) {
    assert.equal(isInklingOsConnection({ ...connection, baseUrl }), false);
  }
  assert.equal(isInklingOsConnection({ ...connection, name: 'Other local server' }), false);
  const proxyBase = 'http://127.0.0.1:47876/api/internal/agent-llm';
  const profile = buildProfile({ connections: [connection], proxyBase });
  const [{ route }] = profile.routes;
  const rows = JSON.parse(profile.patch.slice(profile.patch.indexOf('[')));
  const provider = rows.find(row => row.id === 'llm-pi-ai').config.providers[route];
  assert.equal(provider.baseURL, proxyBase + '/' + route + '/v1');
  assert.equal(provider.compat.supportsDeveloperRole, false);
  assert.equal(provider.streamIdleTimeoutMs, 60 * 60_000);
  assert.deepEqual(provider.models[0].input, ['text']);
  assert.equal(provider.models[0].reasoningEfforts, false);
  assert.deepEqual(profile.shapeTargets[route], { baseUrl: connection.baseUrl, kind: 'inkling-os' });
  assert.equal(rows.flatMap(row => row.insert ?? []).find(row => row.id === 'preset-inkling-compact').config.id, 'strata-inkling-compact');
  assert.equal(buildProfile({ connections: [connection] }).routes.length, 0);
});

test('the Strata Host sends guarded input directly to the loopback engine and returns its SSE', async t => {
  const received = [];
  const upstream = http.createServer(async (req, res) => {
    received.push(req.url);
    if (req.url === '/v1/engine/status') return res.end(JSON.stringify(resident));
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    received.push(JSON.parse(Buffer.concat(chunks)));
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    res.end('data: 4\n\ndata: [DONE]\n\n');
  });
  upstream.listen(0, '127.0.0.1');
  await once(upstream, 'listening');
  t.after(() => upstream.close());
  const baseUrl = 'http://127.0.0.1:' + upstream.address().port + '/v1';
  const proxy = createLlmProxy({ targetOf: () => ({ baseUrl, kind: 'inkling-os' }), samplingNow: () => null });
  const host = http.createServer((req, res) => proxy(req, res, 'api-inkling', req.url));
  host.listen(0, '127.0.0.1');
  await once(host, 'listening');
  t.after(() => host.close());
  const origin = 'http://127.0.0.1:' + host.address().port;
  const result = await fetch(origin + '/v1/chat/completions', { method: 'POST', body: JSON.stringify(payload) });
  assert.equal(result.status, 200);
  assert.equal(result.headers.get('content-type'), 'text/event-stream');
  assert.equal(await result.text(), 'data: 4\n\ndata: [DONE]\n\n');
  assert.equal((await fetch(origin + '/v1/engine/unload', { method: 'POST' })).status, 404);
  assert.deepEqual(received, ['/v1/engine/status', '/v1/chat/completions', {
    model, stream: true, messages: [{ role: 'system', content: 'Answer briefly.\\u000c\n\t' }, payload.messages[1]],
    context_length: 4096, max_tokens: 512,
  }]);
});

test('a busy or different resident and image messages are refused before any completion POST', async () => {
  for (const status of [{ state: 'busy' }, { state: 'idle' }, { ...resident, model: 'different-model' }, { ...resident, context_length: null }]) {
    const methods = [];
    const fetcher = async (url, options) => { methods.push(options.method ?? 'GET'); return Response.json(status); };
    assert.equal((await inklingOsCompletion(connection.baseUrl, payload, { fetcher })).status, 409);
    assert.deepEqual(methods, ['GET']);
  }
  const image = { role: 'user', content: [{ type: 'image_url', image_url: { url: 'https://example.org/image' } }] };
  assert.equal((await inklingOsCompletion(connection.baseUrl, { ...payload, messages: [image] }, {
    fetcher: () => assert.fail('image request contacted the engine'),
  })).status, 400);
});

test('an idle bridge can load the first model while the OS guards against replacement', async () => {
  const calls = [];
  const fetcher = async (url, options) => {
    calls.push([new URL(url).pathname, options.body && JSON.parse(options.body)]);
    if (!options.method) return Response.json({ state:'idle', allow_idle_load:true, context_preference:131072 });
    return new Response('occupied after the status check', { status:409 });
  };
  const response = await inklingOsCompletion(connection.baseUrl, { ...payload, context_length:4096 }, { fetcher });
  assert.equal(response.status,409);
  assert.deepEqual(calls, [
    ['/v1/engine/status', undefined],
    ['/v1/chat/completions', {
      model, stream:true, messages:[{ role:'system', content:'Answer briefly.\\u000c\n\t' }, payload.messages[1]],
      max_tokens:1024, preserve_resident:true,
    }],
  ]);
});

test('an OS context refusal keeps the tool definitions and never increases capacity on retry', async () => {
  const posts = [];
  const fetcher = async (url, options) => {
    if (!options.method) return Response.json(resident);
    posts.push(JSON.parse(options.body));
    return capacityError();
  };
  const reply = await inklingOsCompletion(connection.baseUrl, { ...payload, tools, tool_choice: 'required' }, { fetcher });
  assert.equal(reply.status, 400);
  assert.equal(posts.length, 1);
  assert.deepEqual(posts[0].tools, tools);
  assert.equal(posts[0].tool_choice, 'required');
  assert.equal(posts[0].context_length, 4096);
});

test('the pinned Harness preserves a slow compact Manual turn past the remote stall limit',
  { skip: !process.env.STRATA_HARNESS_DIR || !resolveHarness({ env: process.env }).ok, timeout: 90_000 }, async t => {
    const posts = [];
    const upstream = http.createServer(async (req, res) => {
      if (req.url === '/v1/engine/status') return res.end(JSON.stringify(resident));
      const chunks = [];
      for await (const chunk of req) chunks.push(chunk);
      posts.push(JSON.parse(Buffer.concat(chunks)));
      const chunk = { id: 'fixture', object: 'chat.completion.chunk', model };
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      res.flushHeaders();
      await delay(4000);
      res.end('data: ' + JSON.stringify({ ...chunk, choices: [{ index: 0, delta: { role: 'assistant', content: '4' }, finish_reason: null }] })
        + '\n\ndata: ' + JSON.stringify({ ...chunk, choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] }) + '\n\ndata: [DONE]\n\n');
    });
    upstream.listen(0, '127.0.0.1');
    await once(upstream, 'listening');
    const baseUrl = 'http://127.0.0.1:' + upstream.address().port + '/v1';
    const dataDir = mkdtempSync(join(tmpdir(), 'strata-inkling-test-'));
    let bridge;
    const proxy = createLlmProxy({ targetOf: key => bridge.llmTarget(key), samplingNow: () => null });
    const host = http.createServer((req, res) => {
      const match = /^\/agent-llm\/([^/]+)(\/.*)$/.exec(req.url);
      proxy(req, res, match[1], match[2]);
    });
    host.listen(0, '127.0.0.1');
    await once(host, 'listening');
    bridge = createAgentBridge({ dataDir, localInstances: () => [], connections: () => [{ ...connection, baseUrl }],
      proxyBase: 'http://127.0.0.1:' + host.address().port + '/agent-llm', stallMs: 2500, localStallMs: 10_000 });
    t.after(async () => {
      await bridge.close();
      host.close();
      upstream.close();
      rmSync(dataDir, { recursive: true, force: true, maxRetries: 3 });
    });
    const frames = [];
    await bridge.runTurn({ chatId: 'inkling-compact', workspacePath: dataDir, choice: { connectionId: connection.id, modelId: model },
      message: 'What is 2 + 2? Reply with only the number.', mode: 'manual', onFrame: frame => frames.push(frame) });
    assert.equal(bridge._debug().sessionMap['inkling-compact'].agentPreset, 'strata-inkling-compact');
    assert.ok(frames.some(frame => frame.type === 'start' && frame.agent && frame.mode === 'manual' && frame.contextMax === 4096));
    assert.equal(frames.filter(frame => frame.type === 'delta' && !frame.own).map(frame => frame.text).join(''), '4');
    assert.ok(posts.length > 0);
    for (const post of posts) {
      assert.equal(post.context_length, 4096);
      assert.ok((post.tools ?? []).every(tool => ['audit_inventory', 'working_directory'].includes(tool.function?.name)));
      assert.ok(post.messages.reduce((total, message) => total + (message.content?.length ?? 0), 0) < 8000);
    }
  });
