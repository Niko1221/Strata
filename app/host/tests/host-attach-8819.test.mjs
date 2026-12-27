import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import net from 'node:net';
import { spawn } from 'node:child_process';
import { mkdtempSync, realpathSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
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
  const home = removeLast(t, realpathSync(mkdtempSync(join(tmpdir(), 'strata-8819-'))));
  const child = spawn(process.execPath, ['server/index.mjs'], { cwd, env: { ...process.env, STRATA_HOME: home, STRATA_MODELS_DIR: join(home, 'm'), STRATA_BIND: '127.0.0.1', ...env }, stdio: ['pipe', 'pipe', 'pipe'] });
  let err = ''; child.stderr.on('data', d => { err += d; }); child.stdout.on('data', () => {});
  const exited = new Promise(resolve => child.once('exit', (code, signal) => resolve({ code, signal })));
  stopFirst(t, () => stopChild(child));
  return { child, exited, stderr: () => err };
}
const withTimeout = (promise, ms, what) => Promise.race([promise, new Promise((_, rej) => setTimeout(() => rej(new Error(`timeout: ${what}`)), ms))]);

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
  host.child.stdin.end();                                  // what the system does when the shell process ends
  const r = await withTimeout(host.exited, 60000, 'exit after the pipe closed');
  assert.equal(r.code, 0, host.stderr().slice(-300));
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
