import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { chmodSync, existsSync, linkSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, statSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, isAbsolute, join, relative } from 'node:path';
import net from 'node:net';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { createMemoryDocumentStore, MAX_DOCUMENT_BYTES, readManagedDocument } from '../server/memory-documents.mjs';

function fixture(t) {
  const root = realpathSync(mkdtempSync(join(tmpdir(), 'strata-managed-memory-')));
  t.after(() => {
    const inside = relative(realpathSync(tmpdir()), root);
    assert(!isAbsolute(inside) && inside !== '..' && !inside.startsWith(`..${process.platform === 'win32' ? '\\' : '/'}`));
    rmSync(root, { recursive: true, force: true });
  });
  const dataDir = join(root, 'profile', 'data');
  const store = createMemoryDocumentStore({ dataDir, privateDir: () => {} });
  return { root, dataDir, store, path: name => join(dataDir, 'memory-documents', name) };
}
const fails = (fn, status, code) => assert.throws(fn, e => e.status === status && (!code || e.code === code));

test('reads are absent without disk changes; only dedicated files are adopted, including explicit empty overrides', t => {
  const f = fixture(t);
  assert.deepEqual(f.store.get('SOUL.md'), { name: 'SOUL.md', exists: false, revision: null, content: '' });
  assert.equal(readManagedDocument(f.dataDir, 'MEMORY.md'), null);
  assert(!existsSync(f.dataDir));
  mkdirSync(f.dataDir, { recursive: true });
  writeFileSync(join(f.dataDir, 'SOUL.md'), 'LEGACY_MUST_NOT_LOAD');
  assert.equal(readManagedDocument(f.dataDir, 'SOUL.md'), null);
  const saved = f.store.put('SOUL.md', { content: '', revision: null });
  assert(saved.exists);
  assert.match(saved.revision, /^[a-f0-9]{64}$/);
  assert.equal(readManagedDocument(f.dataDir, 'SOUL.md'), '');
  assert.equal(readFileSync(join(f.dataDir, 'SOUL.md'), 'utf8'), 'LEGACY_MUST_NOT_LOAD');
});

test('create/update/delete require the current content revision and preserve a competing edit', t => {
  const f = fixture(t), second = createMemoryDocumentStore({ dataDir: f.dataDir, privateDir: () => {} });
  const first = f.store.put('MEMORY.md', { content: '日本語\r\nfirst\n', revision: null });
  assert.equal(first.content, '日本語\r\nfirst\n');
  fails(() => second.put('MEMORY.md', { content: 'clobber', revision: null }), 409, 'revision-conflict');
  const next = second.put('MEMORY.md', { content: 'second', revision: first.revision });
  fails(() => f.store.put('MEMORY.md', { content: 'stale', revision: first.revision }), 409);
  fails(() => f.store.remove('MEMORY.md', { revision: first.revision }), 409);
  assert.equal(f.store.get('MEMORY.md').content, 'second');
  assert.deepEqual(f.store.remove('MEMORY.md', { revision: next.revision }), { name: 'MEMORY.md', exists: false, revision: null, content: '' });
  fails(() => f.store.remove('MEMORY.md', { revision: next.revision }), 409);
});

test('trusted relative data directories retain the existing Host configuration behavior', t => {
  const f = fixture(t);
  const store = createMemoryDocumentStore({ dataDir: relative(process.cwd(), f.dataDir), privateDir: () => {} });
  store.put('MEMORY.md', { content: 'synthetic relative profile', revision: null });
  assert.equal(readManagedDocument(f.dataDir, 'MEMORY.md'), 'synthetic relative profile');
});

test('configured trusted profile parents are canonicalized and pinned, including relocated folders', t => {
  const f = fixture(t), target = join(f.root, 'actual-profile'), alias = join(f.root, 'configured-profile');
  mkdirSync(target);
  symlinkSync(target, alias, process.platform === 'win32' ? 'junction' : 'dir');
  const store = createMemoryDocumentStore({ dataDir: join(alias, 'data'), privateDir: () => {} });
  store.put('SOUL.md', { content: 'synthetic relocated profile', revision: null });
  assert.equal(readManagedDocument(join(target, 'data'), 'SOUL.md'), 'synthetic relocated profile');
  rmSync(alias);
  const replacement = join(f.root, 'replacement-profile'); mkdirSync(replacement);
  symlinkSync(replacement, alias, process.platform === 'win32' ? 'junction' : 'dir');
  assert.equal(store.get('SOUL.md').content, 'synthetic relocated profile');
  assert.equal(readManagedDocument(join(alias, 'data'), 'SOUL.md'), 'synthetic relocated profile');
  assert(!existsSync(join(replacement, 'data')));
});

test('a failed first privacy step is retried before any later save', t => {
  const f = fixture(t); let calls = 0;
  const store = createMemoryDocumentStore({ dataDir: f.dataDir, privateDir() { if (++calls === 1) throw Object.assign(new Error('synthetic ACL refusal'), { code: 'EPERM' }); } });
  fails(() => store.put('SOUL.md', { content: 'not yet saved', revision: null }), 403);
  assert(!existsSync(f.path('SOUL.md')));
  store.put('SOUL.md', { content: 'privacy step succeeded', revision: null });
  assert.equal(calls, 2);
});

test('POSIX temporary files remain owner-readable and private under a restrictive umask', { skip: process.platform === 'win32' }, t => {
  const f = fixture(t);
  mkdirSync(f.dataDir, { recursive: true });
  const store = createMemoryDocumentStore({ dataDir: f.dataDir, privateDir: path => chmodSync(path, 0o700) });
  const prior = process.umask(0o777);
  try {
    store.put('SOUL.md', { content: 'private synthetic document', revision: null });
    assert.equal(statSync(f.path('SOUL.md')).mode & 0o777, 0o600);
  } finally { process.umask(prior); }
});

test('names and request shapes cannot select another file or bypass revision checks', t => {
  const f = fixture(t);
  for (const name of ['../SOUL.md', 'soul.md', 'USER.md', 'SOUL.md:stream', '/MEMORY.md']) fails(() => f.store.get(name), 404);
  for (const body of [null, [], { content: 'x' }, { content: 3, revision: null }, { content: 'x', revision: 2 }, { content: 'x', revision: null, path: '../outside' }]) {
    fails(() => f.store.put('SOUL.md', body), 400);
  }
  for (const body of [null, {}, { revision: null }, { revision: 'bad' }, { revision: 'a'.repeat(64), content: 'extra' }]) fails(() => f.store.remove('SOUL.md', body), 400);
  assert(!existsSync(f.dataDir));
});

test('bounded UTF-8 validation covers byte limits, malformed disk data, NUL and unpaired surrogates', t => {
  const f = fixture(t);
  const full = f.store.put('SOUL.md', { content: 'a'.repeat(MAX_DOCUMENT_BYTES), revision: null });
  assert.equal(full.content.length, MAX_DOCUMENT_BYTES);
  fails(() => f.store.put('SOUL.md', { content: 'あ'.repeat(MAX_DOCUMENT_BYTES / 2), revision: full.revision }), 413);
  fails(() => f.store.put('MEMORY.md', { content: '\ud800', revision: null }), 400);
  fails(() => f.store.put('MEMORY.md', { content: 'binary\0text', revision: null }), 422);
  writeFileSync(f.path('MEMORY.md'), Buffer.from([0xc3, 0x28]));
  fails(() => f.store.get('MEMORY.md'), 422);
  writeFileSync(f.path('MEMORY.md'), Buffer.alloc(MAX_DOCUMENT_BYTES + 1, 65));
  fails(() => readManagedDocument(f.dataDir, 'MEMORY.md'), 413);
  assert.equal(f.store.get('SOUL.md').revision, full.revision);
});

test('directories and hard-linked files are not documents', t => {
  const f = fixture(t);
  mkdirSync(dirname(f.path('SOUL.md')), { recursive: true });
  mkdirSync(f.path('SOUL.md'));
  fails(() => f.store.get('SOUL.md'), 403);
  const outside = join(f.root, 'outside.md'); writeFileSync(outside, 'outside');
  linkSync(outside, f.path('MEMORY.md'));
  fails(() => f.store.get('MEMORY.md'), 403);
  fails(() => f.store.put('MEMORY.md', { content: 'must not overwrite', revision: null }), 403);
  assert.equal(readFileSync(outside, 'utf8'), 'outside');
});

test('a linked managed folder cannot read or overwrite its target', t => {
  const f = fixture(t), outside = join(f.root, 'outside');
  mkdirSync(outside); writeFileSync(join(outside, 'SOUL.md'), 'outside');
  mkdirSync(f.dataDir, { recursive: true });
  symlinkSync(outside, join(f.dataDir, 'memory-documents'), process.platform === 'win32' ? 'junction' : 'dir');
  fails(() => f.store.get('SOUL.md'), 403);
  fails(() => f.store.put('SOUL.md', { content: 'changed', revision: null }), 403);
  assert.equal(readFileSync(join(outside, 'SOUL.md'), 'utf8'), 'outside');
});

test('a linked document is rejected without following it', t => {
  const f = fixture(t), outside = join(f.root, 'outside.md');
  mkdirSync(dirname(f.path('SOUL.md')), { recursive: true }); writeFileSync(outside, 'outside');
  try { symlinkSync(outside, f.path('SOUL.md'), 'file'); }
  catch (e) { if (process.platform === 'win32' && e.code === 'EPERM') return t.skip('Windows file symlink privilege unavailable; directory junction is tested'); throw e; }
  fails(() => f.store.get('SOUL.md'), 403);
  fails(() => readManagedDocument(f.dataDir, 'SOUL.md'), 403);
  assert.equal(readFileSync(outside, 'utf8'), 'outside');
});

async function freePort() {
  const s = net.createServer(); await new Promise(r => s.listen(0, '127.0.0.1', r));
  const port = s.address().port; await new Promise(r => s.close(r)); return port;
}
test('actual Host API enforces local browser security and revision-safe document CRUD', async t => {
  const f = fixture(t), home = join(f.root, 'host-home'), dist = join(f.root, 'dist');
  mkdirSync(dist); writeFileSync(join(dist, 'index.html'), '<html><head></head><body>synthetic</body></html>');
  const port = await freePort(), base = `http://127.0.0.1:${port}`;
  const env = { ...process.env, STRATA_HOME: home, STRATA_WORKSPACE: join(f.root, 'workspace'), STRATA_PORT: String(port),
    STRATA_SHARE_PORT: String(await freePort()), STRATA_TUNNEL_PORT: String(await freePort()), STRATA_BIND: '127.0.0.1',
    STRATA_REAL_ENGINE: '0', STRATA_NO_ACQUIRE: '1', STRATA_COMPONENTS_DIR: join(f.root, 'components'),
    STRATA_SETTINGS_FILE: join(f.root, 'app-settings.json'), HERMES_HOME: join(f.root, 'hermes') };
  for (const key of ['HOME', 'USERPROFILE', 'LOCALAPPDATA', 'APPDATA', 'XDG_DATA_HOME', 'XDG_CONFIG_HOME', 'XDG_STATE_HOME', 'STRATA_PROFILE_DIR', 'STRATA_RUNTIME_DIR']) env[key] = join(f.root, key);
  const host = spawn(process.execPath, ['server/index.mjs', '--dist', dist], { cwd: fileURLToPath(new URL('..', import.meta.url)), env, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
  let diagnostics = ''; for (const stream of [host.stdout, host.stderr]) stream.on('data', b => { diagnostics = (diagnostics + b).slice(-5000); });
  const exited = new Promise(r => host.once('exit', r));
  t.after(async () => { if (host.exitCode === null) host.kill(); await exited; });
  let ready = false;
  for (let i = 0; i < 150 && host.exitCode === null; ++i) {
    try { if ((await fetch(`${base}/api/health`, { signal: AbortSignal.timeout(1000) })).ok) { ready = true; break; } } catch { /* starting */ }
    await new Promise(r => setTimeout(r, 100));
  }
  assert(ready, diagnostics);
  const html = await (await fetch(base)).text(), token = /name="strata-token" content="([^"]+)"/.exec(html)?.[1];
  assert(token, 'real host page supplies browser CSRF token');
  const url = `${base}/api/memory/documents/SOUL.md`;
  const call = (method = 'GET', body, extra = {}) => fetch(url, { method, headers: { 'content-type': 'application/json', ...extra }, ...(body === undefined ? {} : { body: JSON.stringify(body) }) });
  const absent = await call(); assert.equal(absent.status, 200); assert.equal((await absent.json()).exists, false);
  assert.equal(absent.headers.get('access-control-allow-origin'), null);
  assert.equal((await call('GET', undefined, { origin: 'https://untrusted.invalid' })).status, 403);
  assert.equal((await call('GET', undefined, { 'sec-fetch-site': 'cross-site' })).status, 403);
  assert.equal((await call('PUT', { content: 'blocked', revision: null }, { origin: base })).status, 403);
  const browser = { origin: base, 'x-strata-token': token };
  const created = await call('PUT', { content: 'first', revision: null }, browser); assert.equal(created.status, 200);
  const first = await created.json();
  const edits = await Promise.all(['second', 'third'].map(content => call('PUT', { content, revision: first.revision }, browser)));
  assert.deepEqual(edits.map(r => r.status).sort(), [200, 409]);
  const stale = await call('DELETE', { revision: first.revision }, browser); assert.equal(stale.status, 409); assert.equal((await stale.json()).code, 'revision-conflict');
  const current = await (await call()).json();
  assert.equal((await call('PUT', { content: 'x'.repeat(MAX_DOCUMENT_BYTES + 1), revision: current.revision }, browser)).status, 413);
  assert.equal((await fetch(`${base}/api/memory/documents/USER.md`)).status, 404);
  const removed = await call('DELETE', { revision: current.revision }, browser); assert.equal(removed.status, 200); assert.equal((await removed.json()).exists, false);
  assert.equal(readManagedDocument(join(home, 'data'), 'SOUL.md'), null);
});
