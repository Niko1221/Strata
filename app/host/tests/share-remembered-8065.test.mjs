import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { fork } from 'node:child_process';
import { once } from 'node:events';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { findFreePort } from '../server/ports.mjs';

/**
 * #8065, #8564: the LAN sharing switch the person chose is kept across a restart of the app. A fresh install stays off; a switch turned off stays off.
 */
async function startHost(home) {
  const port = await findFreePort(0);
  const host = fork('server/index.mjs', [], {
    cwd: new URL('..', import.meta.url),
    stdio: ['ignore', 'ignore', 'inherit', 'ipc'],
    windowsHide: true,
    env: {
      ...process.env,
      STRATA_HOME: home, STRATA_WORKSPACE: join(home, 'workspace'), STRATA_MODELS_DIR: join(home, 'models'),
      STRATA_PORT: String(port), STRATA_BIND: '127.0.0.1', STRATA_SHARE_PORT: '0', STRATA_TUNNEL_PORT: '0',
      STRATA_CONTROL_DIR: join(home, 'no-control'), STRATA_REAL_ENGINE: '0', STRATA_NO_ACQUIRE: '1',
    },
  });
  const exited = once(host, 'exit');
  const stop = async () => { if (host.exitCode === null && host.signalCode === null) host.kill(); await exited; };
  const [ready] = await Promise.race([
    once(host, 'message', { signal: AbortSignal.timeout(15000) }),
    exited.then(([code]) => { throw new Error(`Host exited during startup (${code})`); }),
  ]).catch(async error => { await stop(); throw error; });   // a host that comes up late would keep this test file from exiting
  assert.equal(ready.type, 'strata-ready');
  const url = `http://127.0.0.1:${port}`;
  return { url, stop };
}

const sharing = async url => (await (await fetch(url + '/api/serving')).json()).sharing;
const json = { 'content-type': 'application/json' };
const settled = async url => { for (let i = 0; i < 40; i++) { const s = await sharing(url); if (s.active) return s; await new Promise(r => setTimeout(r, 100)); } return await sharing(url); };

test('the LAN sharing switch is off on a fresh install, stays on after a restart once turned on, and stays off once turned off', { timeout: 90000 }, async t => {
  const home = await mkdtemp(join(tmpdir(), 'strata-share-kept-'));
  t.after(() => rm(home, { recursive: true, force: true, maxRetries: 3 }));

  let host = await startHost(home);
  assert.equal((await sharing(host.url)).active, false, 'fresh install: off');
  await new Promise(r => setTimeout(r, 500));
  assert.equal((await sharing(host.url)).active, false, 'nothing switches it on by itself');
  const on = await fetch(host.url + '/api/serving/share', { method: 'POST', headers: json, body: '{"enabled":true}' });
  assert.equal(on.status, 200);
  assert.equal((await on.json()).sharing.active, true);
  await host.stop();

  host = await startHost(home);
  assert.equal((await settled(host.url)).active, true, 'after the restart the switch the person turned on is on again');
  const off = await fetch(host.url + '/api/serving/share', { method: 'POST', headers: json, body: '{"enabled":false}' });
  assert.equal((await off.json()).sharing.active, false);
  await host.stop();

  host = await startHost(home);
  await new Promise(r => setTimeout(r, 1000));
  assert.equal((await sharing(host.url)).active, false, 'a switch the person turned off stays off');
  await host.stop();
});
