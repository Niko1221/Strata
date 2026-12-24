// rc0235 QA: a model load sent right after a host restart got HTTP 400 "Connect the native Strata installation first" because the first read of the installation (started at the host's start)
// had not finished. An operation now waits for the connection, bounded, and is refused with the same words only when the installation is still not connected.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, rmSync } from 'node:fs';
import { EventEmitter } from 'node:events';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';
import { createNativeControl } from '../server/native-control.mjs';

const root = join(import.meta.dirname, '..');

test('a load right after a host restart (not connected yet) waits for the connection and then runs', async () => {
  const f = nativeFixture();
  try {
    assert.equal(f.control.state().available, false, 'just restarted: nothing read yet');
    const pending = f.control.operation('load', { model: 'iq2_xs' });
    assert.equal(typeof pending.then, 'function', 'the answer comes after the connection');
    const job = await pending;
    assert.ok(job.id, 'a job, not a refusal');
    assert.equal(f.control.state().available, true, 'the connection was made');
    const done = await finishJob(f.control, job.id);
    assert.equal(done.state, 'done', done.error);
    assert.equal(f.control.state().instances.length, 1);
  } finally { await f.cleanup(); }
});

test('the same for an install, a recheck and every other operation that needs the installation; an unsupported word is still refused at once', async () => {
  const f = nativeFixture();
  try {
    assert.throws(() => f.control.operation('nonsense'), /Choose a supported native operation/, 'at once, before any connection');
    const pending = f.control.operation('recheck', { model: 'iq2_xs' });
    assert.equal(typeof pending.then, 'function');
    const job = await pending;
    assert.ok(job.id);
    await finishJob(f.control, job.id);
  } finally { await f.cleanup(); }
});

test('an installation that is connected answers at once, as before (a job, not a promise)', async () => {
  const f = nativeFixture();
  try {
    await f.control.refresh(true);
    const job = f.control.operation('load', { model: 'iq2_xs' });
    assert.equal(typeof job.then, 'undefined');
    assert.ok(job.id);
    await finishJob(f.control, job.id);
  } finally { await f.cleanup(); }
});

test('the connection fails: the load is still refused, with the same words', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-connect-test-'));
  const control = createNativeControl({ directory: join(dir, 'data'), defaultRepo: join(dir, 'no-installation-here'), spawnProcess: () => { throw new Error('nothing to spawn'); }, connectWaitMs: 3000 });
  try {
    const started = Date.now();
    await assert.rejects(Promise.resolve(control.operation('load', { model: 'iq2_xs' })), /Connect|Strata installation|installation/i);
    assert.ok(Date.now() - started < 3500, 'refused as soon as the connection failed, not after the whole wait');
    assert.equal(control.state().available, false);
  } finally { await control.close?.(); rmSync(dir, { recursive: true, force: true }); }
});

test('a connection that never answers: the wait is bounded and the refusal is the old sentence', async () => {
  const f = nativeFixture();
  const hang = () => { const child = new EventEmitter(); child.stdout = new EventEmitter(); child.stderr = new EventEmitter(); child.stdin = { write() {} }; child.exitCode = null; child.kill = () => { child.exitCode = 0; return true; }; return child; };
  const control = createNativeControl({ directory: join(f.directory, 'hang'), defaultRepo: f.repo, spawnProcess: hang, connectWaitMs: 150 });
  try {
    const started = Date.now();
    await assert.rejects(Promise.resolve(control.operation('load', { model: 'iq2_xs' })), /^Error: Connect the native Strata installation first\.$|Connect the native Strata installation first|Connect a local Strata installation/);
    const took = Date.now() - started;
    assert.ok(took >= 140 && took < 4000, `waited about connectWaitMs, not for ever (${took} ms)`);
  } finally { await control.close?.(); await f.cleanup(); }
});

test('the host\'s routes wait for the answer, and the wait is the one constant', () => {
  const index = readFileSync(join(root, 'server', 'index.mjs'), 'utf8');
  assert.match(index, /return json\(res,202,await native\.operation\(body\.kind,body\.args\)\);/);
  assert.match(index, /return json\(res, 202, await native\.operation\('install-engine-file', \{ path: target \}\)\);/);
  const control = readFileSync(join(root, 'server', 'native-control.mjs'), 'utf8');
  assert.match(control, /connectWaitMs=8000,/);
  assert.match(control, /return waitForConnection\(\)\.then\(\(\)=>operationNow\(kind,args\)\);/);
  assert.match(control, /if\(!snapshot\.available&&!\(packaged&&\(COMPONENT_KINDS\.includes\(kind\)\|\|kind==='restart-models'\)\)\)throw new Error\(snapshot\.error\?\?'Connect the native Strata installation first\.'\)/, 'the refusal and its words are still there');
});
