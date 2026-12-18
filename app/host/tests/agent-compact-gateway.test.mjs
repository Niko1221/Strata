import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer } from 'node:http';
import test from 'node:test';
import { GatewayClient, GatewayError } from '../server/agent/gateway-client.mjs';

async function gateway(t, reply) {
  const requests = [];
  const server = createServer(async (req, res) => {
    if (req.method === 'GET') {
      res.writeHead(302, { location: '/', 'set-cookie': 'dsh-auth-test=fixture; Path=/' }).end();
      return;
    }
    let body = '';
    for await (const chunk of req) body += chunk;
    const request = { path: req.url, cookie: req.headers.cookie, type: req.headers['content-type'], body: JSON.parse(body) };
    requests.push(request);
    reply(res, request);
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const client = new GatewayClient({ baseUrl: `http://127.0.0.1:${server.address().port}`, token: 'test' });
  t.after(() => {
    client.close();
    server.closeAllConnections();
    return new Promise(resolve => server.close(resolve));
  });
  await client.connect();
  return { client, requests };
}

const compact = { agentId: 'session', line: '/compact', submittedAttachments: [] };
const ok = { result: { ok: true, value: 'done' } };

test('compaction bypasses the fetch header clock and sends the same authenticated RPC envelope', async t => {
  const { client, requests } = await gateway(t, res => res.writeHead(200).end(JSON.stringify(ok)));
  const fetch = t.mock.method(globalThis, 'fetch', globalThis.fetch);
  assert.equal(await client.rpc('commands/execute', { ...compact, line: '/help' }), 'done');
  assert.equal(await client.rpc('commands/execute', compact), 'done');
  assert.deepEqual(fetch.mock.calls.map(call => JSON.parse(call.arguments[1].body).payload.args.line), ['/help']);
  assert.deepEqual(requests[1], { path: '/api/commands/execute', cookie: 'dsh-auth-test=fixture', type: 'application/json',
    body: { type: 'client-request', method: 'commands/execute', rpcId: 'h2', payload: { args: compact } } });
});

test('aborting a compaction before its headers closes the request and a later call succeeds', async t => {
  const started = Promise.withResolvers();
  const closed = Promise.withResolvers();
  const { client } = await gateway(t, (res, req) => {
    if (req.body.payload.args.line !== '/compact') return res.writeHead(200).end(JSON.stringify(ok));
    res.once('close', closed.resolve);
    started.resolve();
  });
  const controller = new AbortController();
  const pending = client.rpc('commands/execute', compact, { signal: controller.signal });
  const rejected = assert.rejects(pending, { name: 'AbortError' });
  await started.promise;
  controller.abort();
  await rejected;
  await closed.promise;
  assert.equal(await client.rpc('commands/execute', { ...compact, line: '/help' }), 'done');
});

test('compaction reports a malformed response and retains structured Harness errors', async t => {
  const { client } = await gateway(t, (res, req) => {
    if (req.body.payload.args.agentId === 'broken') return res.writeHead(502).end('bad gateway');
    res.writeHead(409).end(JSON.stringify({ result: { ok: false, error: { code: 'not-idle', message: 'busy', details: { active: true } } } }));
  });
  await assert.rejects(client.rpc('commands/execute', { ...compact, agentId: 'broken' }),
    e => e instanceof GatewayError && e.code === 'gateway/bad-response' && e.message.endsWith('(HTTP 502)'));
  await assert.rejects(client.rpc('commands/execute', compact),
    e => e instanceof GatewayError && e.code === 'not-idle' && e.details.active === true);
});
