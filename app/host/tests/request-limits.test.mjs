// What the host does with a request that is too big, with a window that no longer reads its chat stream, and with old tool outputs in the temp folder.
import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import net from 'node:net';
import { existsSync, mkdirSync, mkdtempSync, rmSync, symlinkSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { EVENT_BACKLOG_MAX, error, json, readBody, readRaw, writeFrame } from '../server/util.mjs';
import { sweepShellOutputs } from '../server/artifacts.mjs';

const pause = ms => new Promise(r => setTimeout(r, ms));
async function listen(t, handler) {
  const server = http.createServer(handler);
  const port = await new Promise(r => server.listen(0, '127.0.0.1', () => r(server.address().port)));
  t.after(() => { server.closeAllConnections(); server.close(); });
  return port;
}

test('a request over the limit is answered with 413, and the next one at once', { timeout: 30000 }, async t => {
  const port = await listen(t, async (req, res) => {
    try { json(res, 200, { got: JSON.stringify(await readBody(req, 1024 * 1024)).length }); }
    catch (e) { error(res, e.status ?? 500, e.message); }
  });
  const agent = new http.Agent({ keepAlive: true, maxSockets: 1 });
  t.after(() => agent.destroy());
  const post = body => new Promise((resolve, reject) => {
    const at = Date.now();
    const req = http.request({ host: '127.0.0.1', port, method: 'POST', agent, headers: { 'content-length': Buffer.byteLength(body) } }, res => {
      let text = ''; res.on('data', d => { text += d; }); res.on('end', () => resolve({ status: res.statusCode, text, ms: Date.now() - at, connection: res.headers.connection }));
    });
    req.on('error', reject); req.end(body);
  });
  for (const mb of [2, 20]) {
    const big = await post(JSON.stringify({ x: 'x'.repeat(mb * 1024 * 1024) }));
    assert.equal(big.status, 413); assert.equal(big.connection, 'close'); assert.match(big.text, /too big/);
    const next = await post('{"a":1}');
    assert.equal(next.status, 200); assert.ok(next.ms < 3000, `${next.ms} ms`);
  }
  assert.equal((await post('{broken')).status, 400);
  assert.equal((await post('')).status, 200);
});

test('a body that does not end is not read for ever', async () => {
  let mb = 0; const chunk = Buffer.alloc(1024 * 1024);
  await assert.rejects(readRaw((async function* () { while (mb < 500) { mb++; yield chunk; } })(), 1024 * 1024), { status: 413 }); assert.ok(mb < 100, mb + ' MB');
});

test('a chat window that no longer reads is let go; a large catch-up to one that reads arrives whole', { timeout: 30000 }, async t => {
  const held = [];
  const port = await listen(t, (req, res) => { res.writeHead(200); held.push(res); });
  const client = net.connect(port, '127.0.0.1'); client.on('error', () => {}); client.pause();
  t.after(() => client.destroy());
  client.write('GET / HTTP/1.1\r\nHost: x\r\n\r\n');
  while (!held.length) await pause(20);
  const frame = { type: 'delta', text: 'x'.repeat(256 * 1024) };
  for (let i = 0; i < 40 && !held[0].destroyed; i++) { writeFrame(held[0], frame, 200); await pause(20); }
  assert.ok(held[0].destroyed, 'closed');

  const got = new Promise((resolve, reject) => { http.get({ host: '127.0.0.1', port }, res => { let n = 0; res.on('data', d => { n += d.length; }); res.on('end', () => resolve(n)); res.on('error', reject); }).on('error', reject); });
  while (held.length < 2) await pause(20);
  for (let i = 0; i < 60; i++) writeFrame(held[1], frame);
  assert.ok(held[1].writableLength > EVENT_BACKLOG_MAX && !held[1].destroyed);
  held[1].end();
  assert.equal(await got, 60 * (JSON.stringify(frame).length + 1));
});

test('whole tool outputs go after 7 days, in both temp folders of the Harness, and a link is not followed', t => {
  const root = mkdtempSync(join(tmpdir(), 'strata-sweep-')); t.after(() => rmSync(root, { recursive: true, force: true }));
  const make = (name, days) => { const path = join(root, name); mkdirSync(join(path, '..'), { recursive: true }); writeFileSync(path, 'output'); const at = new Date(Date.now() - days * 864e5); utimesSync(path, at, at); return path; };
  const gone = [make('dsh-subprocess-AbCdEf/old.log', 8), make('dsh-spill-AbCdEf/session-0123456789ab/old.txt', 8)];
  const kept = [make('dsh-subprocess-AbCdEf/new.log', 1), make('dsh-spill-AbCdEf/session-0123456789ab/new.txt', 6), make('dsh-other-AbCdEf/old.txt', 90), make('mine/old.txt', 90)];
  symlinkSync(join(root, 'mine'), join(root, 'dsh-spill-AbCdEf', 'link'), 'junction');
  assert.equal(sweepShellOutputs(root), 2);
  for (const f of gone) assert.equal(existsSync(f), false, f);
  for (const f of kept) assert.equal(existsSync(f), true, f);
});
