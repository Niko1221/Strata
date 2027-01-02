// Strata Harness 0.1. Offline only. Call while holding the owning host's
// maintenance barrier and with the gateway stopped. Never walk a user's project.
import { randomUUID } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { lstat, mkdir, open, readdir, readFile, rename, rmdir, unlink } from 'node:fs/promises';
import { createZstdDecompress } from 'node:zlib';
import { join } from 'node:path';
import { SessionWriteLease } from './lease.mjs';

const valid = id => typeof id === 'string' && /^(?:session-)?[a-zA-Z0-9][a-zA-Z0-9._-]{0,184}$/.test(id) && !id.endsWith('.');
const check = ok => { if (!ok) throw new Error('Unverified agent session. Cleanup deferred.'); };
// The two names the session writer gives a file before it publishes it: a new log and a migrated log.
const stage = /^session(?:\.v[1-4]\.jsonl(?:\.zstd)?\.[a-f0-9]{12}|\.migration\.[a-f0-9]{16}(?:\.v[1-4])?\.jsonl(?:\.zstd)?)\.tmp$/;
async function stat(path) {
  try { return await lstat(path); }
  catch (e) { if (e.code === 'ENOENT') return null; throw e; }
}
async function directory(path) {
  const info = await stat(path);
  if (info) check(info.isDirectory());
  return !!info;
}
async function file(path) {
  const info = await stat(path);
  if (info) check(info.isFile() && info.nlink === 1);
  return !!info;
}

// Never silently drop a duplicate key or round a value when republishing a
// registry. The pinned JSON backend serializes with JSON.stringify.
function decode(bytes) {
  const text = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  const value = JSON.parse(text);
  const compact = text.replace(/"(?:\\.|[^"\\])*"|[ \n\t\r]+/g, match => match[0] === '"' ? match : '');
  check(JSON.stringify(value) === compact);
  return value;
}

// Read and validate before moving any sessions. Commit after staging, so a
// restart cannot rediscover an unarchived transcript in the live collection.
async function workspaceUpdate(storage, ids) {
  const path = join(storage, 'workspace.json');
  if (!await file(path)) return;
  const original = await readFile(path);
  const doc = decode(original);
  const object = value => value !== null && typeof value === 'object' && !Array.isArray(value);
  check(doc?.unit?.name === 'workspace' && doc.unit.version === 2 && object(doc.tables));
  let changed = false;
  function prune(record, key) {
    const list = record[key];
    check(Array.isArray(list) && list.every(id => typeof id === 'string'));
    const kept = list.filter(id => !ids.has(id));
    if (kept.length !== list.length) {
      record[key] = kept;
      changed = true;
    }
  }
  if (doc.global !== null) {
    check(object(doc.global));
    for (const key of ['archivedSessionIds', 'pinnedSessionIds']) {
      if (Object.hasOwn(doc.global, key)) prune(doc.global, key);
    }
  }
  if (Object.hasOwn(doc.tables, 'workspaces')) {
    check(object(doc.tables.workspaces));
    for (const record of Object.values(doc.tables.workspaces)) {
      check(object(record));
      prune(record, 'sessionIds');
    }
  }
  if (!changed) return;
  return async () => {
    const tmp = join(storage, '.' + randomUUID() + '.tmp');
    const handle = await open(tmp, 'wx', 0o600);
    try {
      try {
        await handle.writeFile(JSON.stringify(doc, null, 2) + '\n');
        await handle.sync();
      } finally { await handle.close(); }
      check(await file(path) && original.equals(await readFile(path)));
      await rename(tmp, path);
    } catch (error) {
      await unlink(tmp).catch(() => {});
      throw error;
    }
    if (process.platform !== 'win32') {
      const dir = await open(storage, 'r');
      try { await dir.sync(); } finally { await dir.close(); }
    }
  };
}

// DSH v4 stores the header in the first independent zstd frame. Limit both
// compressed input and decoded output. A transcript can be multiple GB.
async function identity(path) {
  const input = createReadStream(path, { highWaterMark: 4096, end: 131071 });
  const reader = path.endsWith('.zstd') ? createZstdDecompress() : input;
  if (reader !== input) input.on('error', e => reader.destroy(e)).pipe(reader);
  const parts = [];
  let size = 0;
  try {
    for await (const part of reader) {
      const end = part.indexOf(10);
      parts.push(end < 0 ? part : part.subarray(0, end));
      size += parts.at(-1).length;
      check(size <= 65536);
      if (end >= 0) return decode(Buffer.concat(parts));
    }
    throw new Error('Incomplete agent transcript header.');
  } finally { input.destroy(); reader.destroy(); }
}

export async function purgeSessions(home, ids) {
  check(Array.isArray(ids) && ids.every(valid) && new Set(ids.map(x => x.toLowerCase())).size === ids.length);
  if (!ids.length || !await directory(home)) return;
  const sessions = join(home, 'sessions'), storage = join(home, 'storages');
  const cache = join(storage, 'session_projcache', 'sessions');
  const haveStorage = await directory(storage);
  const haveCache = haveStorage && await directory(join(storage, 'session_projcache')) && await directory(cache);
  const staging = join(home, 'strata-pending-removal');
  if (!await directory(staging)) await mkdir(staging, { mode: 0o700 });
  const wanted = new Map(ids.map(id => [id.toLowerCase(), id]));
  const found = new Map();
  if (await directory(sessions)) {
    for (const project of await readdir(sessions, { withFileTypes: true })) {
      check(!project.isSymbolicLink());
      if (!project.isDirectory()) continue;
      const path = join(sessions, project.name);
      for (const entry of await readdir(path, { withFileTypes: true })) {
        const id = wanted.get(entry.name.toLowerCase());
        if (!id) continue;
        check(entry.name === id && entry.isDirectory() && !found.has(id));
        found.set(id, join(path, entry.name));
      }
    }
  }
  // Acquire every lease and verify the whole set before moving any transcript.
  // Previously staged logs require the same proof as live sessions on retry.
  const held = new Map();
  try {
    for (const id of ids) {
      const stagedPath = join(staging, id);
      const staged = await directory(stagedPath);
      check(!staged || !found.has(id));
      const path = staged ? stagedPath : found.get(id);
      if (haveCache) await file(join(cache, id + '.json'));
      if (!path) continue;
      check(await directory(path));
      await file(join(path, 'session.lock'));
      const entry = { lease: await SessionWriteLease.acquire(path, id), logs: [] };
      held.set(id, entry);
      const names = (await readdir(path)).filter(x => x !== 'session.lock');
      // A stage was never published: its writer was killed first. No session reads it.
      const stages = names.filter(x => stage.test(x)), logs = names.filter(x => !stage.test(x));
      const links = new Map();
      for (const name of stages) {
        const info = await lstat(join(path, name), { bigint: true });
        check(info.isFile());
        const key = info.dev + ':' + info.ino;
        links.set(key, (links.get(key) ?? 0n) + 1n);
      }
      for (const name of logs) {
        check(/^session(?:\.v[1-4])?\.jsonl(?:\.zstd)?$/.test(name));
        // POSIX publishes by a hard link. The stage can still be the second name of the log.
        const info = await lstat(join(path, name), { bigint: true });
        check(info.isFile() && info.nlink === 1n + (links.get(info.dev + ':' + info.ino) ?? 0n));
      }
      entry.logs = stages;
      if (!logs.length) continue; // nothing was ever published, or interrupted after the last log
      let current = logs.filter(x => /^session\.v4\.jsonl(?:\.zstd)?$/.test(x)), version = 4;
      // A migration that was killed before it published leaves the older log. Its header is the proof then.
      if (!current.length && stages.some(x => x.startsWith('session.migration.'))) {
        version = Math.max(...logs.map(x => Number(/^session\.v([1-3])\./.exec(x)?.[1] ?? 0)));
        current = logs.filter(x => version > 0 && x.startsWith('session.v' + version + '.'));
      }
      check(current.length === 1);
      const header = await identity(join(path, current[0]));
      check(header.type === 'session' && header.version === version && header.id === id);
      // Keep the proof of ownership until every older generation is gone.
      entry.logs = [...stages, ...logs.filter(x => x !== current[0]), current[0]];
    }
    const publish = haveStorage ? await workspaceUpdate(storage, new Set(ids)) : null;
    for (const [id, path] of found) await rename(path, join(staging, id));
    await publish?.();
    for (const id of ids) {
      if (haveCache && await file(join(cache, id + '.json'))) await unlink(join(cache, id + '.json'));
      // The cache writes .<uuid>.tmp and renames it. One that is left was never published and can hold words of this chat.
      if (haveCache) for (const name of await readdir(cache)) {
        if (/^\.[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}\.tmp$/.test(name) && (await stat(join(cache, name)))?.isFile()) await unlink(join(cache, name));
      }
      const entry = held.get(id);
      if (!entry) continue;
      const dir = join(staging, id);
      for (const name of entry.logs) await unlink(join(dir, name));
      await entry.lease.release();
      held.delete(id);
      const lock = join(dir, 'session.lock');
      if (await file(lock)) await unlink(lock);
      await rmdir(dir);
    }
  } finally { await Promise.all(Array.from(held.values(), entry => entry.lease.release())); }
}
