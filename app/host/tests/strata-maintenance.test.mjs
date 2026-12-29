import test from 'node:test';
import assert from 'node:assert/strict';
import { closeSync, existsSync, linkSync, mkdirSync, mkdtempSync, openSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { zstdCompressSync } from 'node:zlib';
import { identifyHarness, maintainHarness } from '../server/agent/strata-runtime.mjs';

const runtime = process.env.STRATA_HARNESS_DIR;
const skip = !runtime || !identifyHarness(runtime) ? 'Stage Strata Harness 0.1 first' : false;
const record = id => JSON.stringify({ type: 'session', id, version: 4 }) + '\n';
function profile(t) {
  const home = mkdtempSync(join(tmpdir(), 'strata-maintenance-'));
  t.after(() => rmSync(home, { force: true, recursive: true, maxRetries: 4 }));
  const path = (...parts) => {
    const dir = join(home, ...parts);
    mkdirSync(dir, { recursive: true });
    return dir;
  };
  return {
    live: id => path('sessions', 'project', id),
    staged: id => path('strata-pending-removal', id),
    storage: path('storages'),
    purge: (...ids) => maintainHarness(runtime, home, ids),
  };
}

test('retry verifies the staged transcript and reacquires its lease before moving or deleting anything', { skip }, async t => {
  const { live, staged, purge } = profile(t);
  const a = 'session-alpha', b = 'session-beta';
  const current = join(live(a), 'session.v4.jsonl');
  const dir = staged(b), resumed = join(dir, 'session.v4.jsonl.zstd');
  writeFileSync(current, record(a));
  writeFileSync(resumed, zstdCompressSync(record('session-different')));
  await assert.rejects(purge(a, b), /Unverified/);
  assert.ok(existsSync(resumed) && existsSync(current));

  writeFileSync(resumed, zstdCompressSync(record(b)));
  const { SessionWriteLease } = await import(pathToFileURL(join(runtime, 'strata/lease.mjs')));
  const lease = await SessionWriteLease.acquire(dir, b);
  try { await assert.rejects(purge(a, b)); } finally { await lease.release(); }
  assert.ok(existsSync(resumed) && existsSync(current));
  await purge(a, b);
  assert.ok(!existsSync(dir) && !existsSync(current));
});

test('only an empty or lock-only staging directory can resume without a v4 header', { skip }, async t => {
  const { staged, purge } = profile(t);
  const a = staged('a'), b = staged('b'), c = staged('c');
  writeFileSync(join(b, 'session.lock'), '');
  const older = join(c, 'session.v3.jsonl');
  writeFileSync(older, 'older log');
  await assert.rejects(purge('a', 'b', 'c'), /Unverified/);
  assert.ok(existsSync(older) && existsSync(a) && existsSync(b));
  writeFileSync(join(c, 'session.v4.jsonl'), record('c'));
  await purge('a', 'b', 'c');
  await purge('a', 'b', 'c');
  assert.ok([a, b, c].every(dir => !existsSync(dir)));
});

function workspace() {
  return {
    unit: { name: 'workspace', version: 2 },
    global: {
      initialized: true, defaultWorkspaceId: 'old', workspaceIds: ['old', 'second'],
      archivedSessionIds: ['old', 'old-extra'], pinnedSessionIds: ['new', 'OLD', 'keep'],
    },
    tables: { workspaces: {
      old: { title: 'old', path: '/old', sessionIds: ['old-extra', 'old', 'OLD'], createdAt: 't', updatedAt: 't' },
      second: { title: 'new', path: '/new', sessionIds: ['new', 'keep'], createdAt: 't', updatedAt: 't' },
    } },
  };
}

test('offline cleanup atomically prunes only exact v2 session references and leaves no-op retries untouched', { skip }, async t => {
  const { live, storage, purge } = profile(t);
  const path = join(storage, 'workspace.json');
  const original = JSON.stringify(workspace(), null, 2) + '\n';
  writeFileSync(path, original);
  writeFileSync(join(live('old'), 'session.v4.jsonl'), record('old'));
  // The open handle proves a replacement by rename on POSIX. On Windows it would itself block the rename.
  const before = process.platform === 'win32' ? null : openSync(path, 'r');
  try {
    await purge('old', 'new'); // 'new' already lost its directory before this retry
    if (before !== null) assert.equal(readFileSync(before, 'utf8'), original);
  } finally { if (before !== null) closeSync(before); }
  const expected = workspace();
  expected.global.archivedSessionIds = ['old-extra'];
  expected.global.pinnedSessionIds = ['OLD', 'keep'];
  expected.tables.workspaces.old.sessionIds = ['old-extra', 'OLD'];
  expected.tables.workspaces.second.sessionIds = ['keep'];
  assert.deepEqual(JSON.parse(readFileSync(path, 'utf8')), expected);
  assert.deepEqual(readdirSync(storage), ['workspace.json']);
  const beforeRetry = statSync(path, { bigint: true });
  await purge('old', 'new');
  const after = statSync(path, { bigint: true });
  assert.equal(after.ino, beforeRetry.ino);
  assert.equal(after.mtimeNs, beforeRetry.mtimeNs);
});

test('foreign, corrupt or linked workspace state keeps logs and registry intact for recovery', { skip }, async t => {
  const { storage, live, purge } = profile(t);
  const current = join(live('old'), 'session.v4.jsonl');
  writeFileSync(current, record('old'));
  const path = join(storage, 'workspace.json');
  const foreign = workspace(), malformed = workspace(), corrupt = workspace();
  foreign.unit.version = 3;
  malformed.tables.workspaces.old.sessionIds = null;
  corrupt.global.pinnedSessionIds.push(42);
  const duplicate = JSON.stringify(workspace()).replace('"global":', '"global":{},"global":');
  for (const raw of ['{', duplicate, ...[foreign, malformed, corrupt].map(value => JSON.stringify(value))]) {
    writeFileSync(path, raw);
    await assert.rejects(purge('old'));
    assert.equal(readFileSync(path, 'utf8'), raw);
    assert.ok(existsSync(current));
  }
  writeFileSync(path, JSON.stringify(workspace()));
  linkSync(path, join(storage, 'other.json'));
  await assert.rejects(purge('old'), /Unverified/);
  assert.ok(existsSync(current));
  assert.deepEqual(JSON.parse(readFileSync(path, 'utf8')), workspace());
});
