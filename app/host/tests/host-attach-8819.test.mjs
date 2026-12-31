import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import net from 'node:net';
import { spawn } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { stopAndRemove } from './helpers/stop-host.mjs';
import { appHostAnswers } from '../server/ports.mjs';
import { removeLast, stopChild, stopFirst } from './helpers/scratch.mjs';

// #8819: closing the desktop window (or ending a hung shell) could leave an App Host holding its port, and every later start failed with "Port N is already in use".
// The host now (1) asks the port's holder whether it is an App Host and, if so, leaves it running and exits 0 so the shell attaches to it, and (2) ends when the pipe the shell
// keeps open as its stdin is closed, which the system does however the shell ends.
const cwd = fileURLToPath(new URL('..', import.meta.url));
const freePort = () => new Promise(resolve => { const s = net.createServer(); s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => resolve(p)); }); });
const answerWith = (body, status = 200) => new Promise(resolve => {
  const server = http.createServer((req, res) => { res.writeHead(status, { 'content-type': 'application/json' }); res.end(typeof body === 'string' ? body : JSON.stringify(body)); });
  server.listen(0, '127.0.0.1', () => resolve({ server, port: server.address().port }));
});
const HOST_BODY = { ok: true, uptimeSec: 3, backend: 'none', engine: { state: 'idle' }, clients: 0 };

test('an App Host answers like one, a model server or a stranger does not', async t => {
  const host = await answerWith(HOST_BODY);
  const model = await answerWith({ status: 'ok', loaded: true, service: 'strata', uptimeSec: 9, ok: true });
  const stranger = await answerWith('<html>hello</html>');
  const broken = await answerWith(HOST_BODY, 503);
  t.after(() => { for (const s of [host, model, stranger, broken]) s.server.close(); });
  assert.equal(await appHostAnswers(host.port), true);
  assert.equal(await appHostAnswers(host.port, '0.0.0.0'), true, 'a host bound on all addresses is asked on the loopback one');
  assert.equal(await appHostAnswers(model.port), false);
  assert.equal(await appHostAnswers(stranger.port), false);
  assert.equal(await appHostAnswers(broken.port), false);
  assert.equal(await appHostAnswers(await freePort()), false, 'nothing listens');
  const slow = http.createServer(() => { /* never answers */ });
  await new Promise(r => slow.listen(0, '127.0.0.1', r));
  t.after(() => { slow.closeAllConnections?.(); slow.close(); });
  assert.equal(await appHostAnswers(slow.address().port, '127.0.0.1', { timeoutMs: 300 }), false);
});

function startHost(t, env) {
  const home = realpathSync(mkdtempSync(join(tmpdir(), 'strata-8819-')));
  const child = spawn(process.execPath, ['server/index.mjs'], { cwd, env: { ...process.env, STRATA_HOME: home, STRATA_MODELS_DIR: join(home, 'm'), STRATA_BIND: '127.0.0.1', ...env }, stdio: ['pipe', 'pipe', 'pipe'] });
  let err = ''; child.stderr.on('data', d => { err += d; }); child.stdout.on('data', () => {});
  const exited = new Promise(resolve => child.once('exit', (code, signal) => resolve({ code, signal })));
  t.after(() => stopAndRemove(child, home));
  return { child, exited, home, stderr: () => err };
}
const withTimeout = (promise, ms, what) => Promise.race([promise, new Promise((_, rej) => setTimeout(() => rej(new Error(`timeout: ${what}`)), ms).unref())]);

test('a host whose port is held by an App Host leaves it running and exits 0; held by anything else it fails with 1', async t => {
  const held = await answerWith(HOST_BODY);
  t.after(() => held.server.close());
  const attach = startHost(t, { STRATA_PORT: String(held.port) });
  const r = await withTimeout(attach.exited, 60000, 'attach exit: ' + attach.stderr().slice(-300));
  assert.equal(r.code, 0, attach.stderr().slice(-400));
  assert.match(attach.stderr(), /already in use/);
  assert.match(attach.stderr(), /already answers on port/);

  const other = await answerWith('<html>not strata</html>');
  t.after(() => other.server.close());
  const fail = startHost(t, { STRATA_PORT: String(other.port) });
  const f = await withTimeout(fail.exited, 60000, 'fail exit');
  assert.equal(f.code, 1, fail.stderr().slice(-400));
  assert.doesNotMatch(fail.stderr(), /already answers on port/);
});

test('a host started with a pipe as stdin ends when the pipe is closed (the shell is gone), and not before', async t => {
  const port = await freePort();
  const host = startHost(t, { STRATA_PORT: String(port), STRATA_EXIT_WITH_STDIN: '1' });
  let up = false;
  for (let i = 0; i < 300 && !up; i++) { try { up = (await fetch(`http://127.0.0.1:${port}/api/health`)).ok; } catch { await new Promise(r => setTimeout(r, 100)); } }
  assert.ok(up, 'the host answers: ' + host.stderr().slice(-400));
  await new Promise(r => setTimeout(r, 1500));
  assert.equal(host.child.exitCode, null, 'it keeps running while the shell holds the pipe open');
  const rules = join(host.home, 'data/agent/home'); mkdirSync(rules, { recursive: true }); writeFileSync(join(rules, 'person-rules.md'), 'RULE-ONE');
  host.child.stdin.end();                                  // what the system does when the shell process ends
  const r = await withTimeout(host.exited, 60000, 'exit after the pipe closed');
  assert.equal(r.code, 0, host.stderr().slice(-300));
  assert.equal(readFileSync(join(rules, 'AGENTS.md'), 'utf8'), 'RULE-ONE', 'somebody who goes back to 0.2.1 has his rules there');
});

test('a host with a window of its own: the page holds no secret, a program changes nothing, the shell may still speak; in browser mode the page has it', { timeout: 120_000 }, async t => {
  const port = await freePort(), window = 'a'.repeat(64), shell = 'b'.repeat(64), base = `http://127.0.0.1:${port}`, host = startHost(t, { STRATA_PORT: String(port), STRATA_WINDOW_TOKEN: window, STRATA_SHUTDOWN_TOKEN: shell, STRATA_UI_MODE: 'window', STRATA_PACKAGED: '1' });
  let health = null; for (let i = 0; i < 300 && !health; i++) { try { const r = await fetch(`${base}/api/health`); health = r.ok ? await r.json() : null; } catch { await new Promise(r => setTimeout(r, 100)); } }
  assert.equal(health?.ownWindow, true, host.stderr().slice(-400)); assert.equal(await appHostAnswers(port), 'own-window');
  const post = (path, body, headers = {}) => fetch(base + path, { method: 'POST', headers: { 'content-type': 'application/json', 'x-strata-client': 'ui', ...headers }, body: JSON.stringify(body) }), page = async () => { const r = await fetch(base + '/'); return r.ok ? r.text() : ''; };
  assert.equal((await post('/api/agent/goals-night', {})).status, 403, 'a program on this PC'); assert.equal((await post('/api/agent/goals-night', {}, { 'x-strata-token': window })).status, 200, 'the window'); assert.doesNotMatch(await page(), /strata-token|a{64}/);
  assert.equal((await post('/api/control/ui', { open: false })).status, 403, 'not without the secret of the shell'); assert.equal((await post('/api/control/ui', {}, { 'x-strata-shutdown': shell })).status, 200); assert.equal((await fetch(`${base}/api/health`).then(r => r.json())).ownWindow, true);
  // A second start of the app may not take this host: its window would have another secret.
  const second = startHost(t, { STRATA_PORT: String(port), STRATA_WINDOW_TOKEN: 'c'.repeat(64) }), r = await withTimeout(second.exited, 60000, 'the second start'); assert.equal(r.code, 1, second.stderr().slice(-300)); assert.match(second.stderr(), /still running from before/);
  assert.equal((await post('/api/control/ui', { mode: 'browser', open: false }, { 'x-strata-shutdown': shell })).status, 200); assert.equal((await fetch(`${base}/api/health`).then(r => r.json())).ownWindow, undefined); const html = await page(); if (html) assert.match(html, /name="strata-token" content="a{64}"/);
});

test('without the variable a closed stdin does not end the host', async t => {
  const port = await freePort();
  const host = startHost(t, { STRATA_PORT: String(port) });
  let up = false;
  for (let i = 0; i < 300 && !up; i++) { try { up = (await fetch(`http://127.0.0.1:${port}/api/health`)).ok; } catch { await new Promise(r => setTimeout(r, 100)); } }
  assert.ok(up, host.stderr().slice(-300));
  host.child.stdin.end();
  await new Promise(r => setTimeout(r, 2500));
  assert.equal(host.child.exitCode, null);
});
