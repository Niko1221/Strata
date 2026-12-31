// Connect an app: Anthropic-style apps get the server root (they add /v1/messages themselves), OpenAI-style apps keep /v1,
// and the host accepts /v1/v1/messages as the same request for people who pasted the old address.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import http from 'node:http';
import { build } from 'esbuild';
import { apiPath } from '../server/api-paths.mjs';
import { createLocalShare } from '../server/local-share.mjs';

const bundled = await build({ entryPoints: ['src/lib/connect-urls.ts'], bundle: true, write: false, format: 'esm', platform: 'node' });
const { serverRoot, appBaseUrl, connectionTargets, servingModels, supportsResponses, requestTemplate } =
  await import(`data:text/javascript;base64,${Buffer.from(bundled.outputFiles[0].text).toString('base64')}`);

test('the Anthropic tab shows the address without /v1, the other tabs keep it', () => {
  const base = 'http://127.0.0.1:8792/v1';
  assert.equal(appBaseUrl(base, 'anthropic'), 'http://127.0.0.1:8792');
  assert.equal(appBaseUrl(base, 'openai'), base);
  assert.equal(appBaseUrl(base, 'responses'), base);
  assert.equal(serverRoot('https://abc.trycloudflare.com/v1/'), 'https://abc.trycloudflare.com');
  assert.equal(serverRoot('http://192.168.1.5:8792'), 'http://192.168.1.5:8792');
  assert.equal(serverRoot('http://host/api/v1'), 'http://host/api');
});

test('the Connect dialog gives the Anthropic tab the root address and says why in plain words', async () => {
  const screen = await readFile('src/components/ServingGuide.tsx', 'utf8');
  assert.match(screen, /appBaseUrl\(selected\.url, protocol\)/);
  assert.match(screen, /ANTHROPIC_BASE_URL/);
});

test('the local port comes first while sharing, followed by active interfaces and the connected public tunnel', () => {
  const localUrl = 'http://127.0.0.1:8080/v1';
  const lan = 'http://192.168.1.12:8081/v1';
  const wifi = 'http://192.168.2.12:8081/v1';
  const tunnel = 'https://example.invalid/v1';
  const urls = [{ interfaceName: 'LAN', url: lan }, { interfaceName: 'Wi-Fi', url: wifi }];
  const state = { localUrl, baseUrl: lan, sharing: { active: true, url: lan }, tunnel: { status: 'connected', url: tunnel } };
  assert.deepEqual(connectionTargets(state, urls), [
    { kind: 'local', url: localUrl }, { kind: 'lan', name: 'LAN', url: lan },
    { kind: 'lan', name: 'Wi-Fi', url: wifi }, { kind: 'tunnel', url: tunnel },
  ]);
  assert.equal(connectionTargets({ ...state, localUrl: undefined }, urls)[0].kind, 'lan', 'never label the shared port local');
  for (const status of ['starting', 'stopping', 'error', 'idle']) {
    const stopped = { ...state, sharing: { active: false }, tunnel: { status, url: tunnel } };
    assert.deepEqual(connectionTargets(stopped, urls), [{ kind: 'local', url: localUrl }]);
  }
});

test('the overview default ignores guide selection and only ready models can receive requests', () => {
  const first = { id: 'one', apiModelId: 'model-a', status: 'ready' };
  const second = { id: 'two', apiModelId: 'model-b', status: 'ready' };
  const loading = { id: 'three', apiModelId: 'pending', status: 'loading' };
  const runtime = { defaultId: 'two', instances: [first, loading, second] };
  const { available, loaded } = servingModels(runtime);
  assert.deepEqual(available, [first, second]);
  assert.equal(loaded, second);
  assert.equal(servingModels({ ...runtime, defaultId: 'three' }).loaded, first);
  assert.equal(servingModels({ instances: [loading] }).loaded, undefined);
  assert.equal(servingModels(null).loaded, undefined);
  const native = { instances: [first, loading], capabilities: { responses: true } };
  assert.ok(supportsResponses(native, first));
  assert.equal(supportsResponses(native, second), false);
  assert.equal(supportsResponses(native, loading), false);
  assert.equal(supportsResponses({ ...native, capabilities: { responses: false } }, first), false);
  assert.equal(supportsResponses(null, first), false);
});

test('curl uses the selected address, correct protocol path and only a placeholder key', () => {
  const endpoints = { openai: '/chat/completions', anthropic: '/messages', models: '/models' };
  const address = 'https://example.invalid/v1/';
  for (const [protocol, path, field] of [
    ['openai', '/chat/completions', '"messages"'], ['responses', '/responses', '"input"'], ['anthropic', '/messages', '"max_tokens"'],
  ]) {
    const code = requestTemplate(address, protocol, "Joe's model", endpoints, true);
    assert.ok(code.startsWith("curl 'https://example.invalid/v1" + path + "'"));
    assert.ok(code.includes(field));
    assert.ok(code.includes('Bearer YOUR_API_KEY'));
    assert.ok(code.includes("Joe'\\''s model"));
    assert.doesNotMatch(requestTemplate(address, protocol, 'id', endpoints, false), /Bearer|YOUR_API_KEY/);
  }
});

test('/v1/v1/messages is read as /v1/messages, and nothing else is aliased', () => {
  assert.equal(apiPath('/v1/v1/messages'), '/v1/messages');
  assert.equal(apiPath('/v1/v1/messages/'), '/v1/messages');
  assert.equal(apiPath('/v1/v1/messages/count_tokens'), '/v1/messages/count_tokens');
  assert.equal(apiPath('/v1/messages'), '/v1/messages');
  for (const other of ['/v1/v1/chat/completions', '/v1/v1/models', '/v1/v1/responses', '/v1/v1/v1/messages']) assert.equal(apiPath(other), other);
});

test('the shared (key-protected) listener serves /v1/v1/messages as /v1/messages', async () => {
  const seen = [];
  const share = createLocalShare({ handle: async (req, res, path) => { seen.push(path); res.writeHead(200); res.end('ok'); }, hasKey: () => true, host: '127.0.0.1', port: 0 });
  const { url } = await share.start();
  try {
    const root = url.replace(/\/v1$/, '');
    for (const path of ['/v1/messages', '/v1/v1/messages']) {
      const res = await fetch(root + path, { method: 'POST', body: '{}' });
      assert.equal(res.status, 200, path);
    }
    assert.deepEqual(seen, ['/v1/messages', '/v1/messages']);
    assert.equal((await fetch(root + '/v1/v1/chat/completions', { method: 'POST', body: '{}' })).status, 404);
  } finally { await share.stop(); }
});
