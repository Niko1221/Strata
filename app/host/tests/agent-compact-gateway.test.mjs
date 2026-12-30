import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { createServer } from 'node:http';
import test from 'node:test';
import { GatewayClient, GatewayError } from '../server/agent/gateway-client.mjs';

async function gateway(t, reply) {
  const requests = []; let logins = 0;
  const server = createServer(async (req, res) => {
    if (req.method === 'GET') {
      res.writeHead(302, { location: '/', 'set-cookie': `dsh-auth-test=fixture${logins++ || ''}; Path=/` }).end();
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
  return { client, requests, server };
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

test('a login that the Harness no longer takes (after 30 days, or after the clock was set back) is renewed: Stop and a summary arrive, once', async t => {
  let good = 'fixture'; const ran = [];
  const { client, requests } = await gateway(t, (res, req) => {
    if (req.cookie !== 'dsh-auth-test=' + good) return res.writeHead(401).end('unauthorized');   // as the gateway does it, before anything runs
    ran.push(req.body.payload.args.line ?? req.body.method); res.writeHead(200).end(JSON.stringify(ok));
  });
  good = 'fixture1'; assert.equal(await client.rpc('session/cancel', {}), 'done');
  good = 'fixture2'; assert.equal(await client.rpc('commands/execute', compact), 'done');
  assert.deepEqual(ran, ['session/cancel', '/compact']);
  good = 'none'; const before = requests.length; await assert.rejects(client.rpc('session/cancel', {}), GatewayError); assert.equal(requests.length - before, 2, 'one new login, then the error is told');
});

test('the event stream comes back after a dropped connection, also when the login has to be renewed for it', async t => {
  let good = 'fixture', open = null; const seen = [];
  const { client, server } = await gateway(t, () => {});
  server.on('upgrade', (req, socket) => {
    socket.on('error', () => {}); if (req.headers.cookie !== 'dsh-auth-test=' + good) return socket.end('HTTP/1.1 401 Unauthorized\r\n\r\n');
    seen.push(good); open = socket; const accept = createHash('sha1').update(req.headers['sec-websocket-key'] + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest('base64');
    socket.write(`HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`);
  });
  const reaches = async n => { for (let i = 0; i < 300 && seen.length < n; i++) await new Promise(r => setTimeout(r, 10)); };
  client.openStream('session/follow', {}, {}); await reaches(1); good = 'fixture1'; open.destroy(); await reaches(2);
  client.close(); open.destroy();   // the server does not end by itself while a socket of its own is open
  assert.deepEqual(seen, ['fixture', 'fixture1']);
});
