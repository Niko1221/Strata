/**
 * The UI host owns only the summary cache. The worker exclusively owns the
 * writable profile and returns an update after each durable transaction.
 * The v1 JSON store is retained for migration and explicit rollback.
 */
import { Worker } from 'node:worker_threads';
import { join } from 'node:path';
import { mkdirSync } from 'node:fs';
import { makePrivateDir } from './private-file.mjs';
import { ChatStoreError, validChatId } from './chat-store.mjs';
import { tell } from './atomic-file.mjs';

export function libraryPaths(dir) {
  const home = join(dir, 'history');
  return {
    home, root: join(home, 'chats'), database: join(home, 'library.sqlite'),
    legacy: join(dir, 'chats'), rollback: join(home, 'rollback'), mode: join(home, 'active'),
  };
}

export async function openChatStore({ dir, privateDir = makePrivateDir, onSaved, target, progress }) {
  const paths = libraryPaths(dir);
  mkdirSync(paths.home, { recursive: true, mode: 0o700 });
  privateDir(paths.home);
  const worker = new Worker(new URL('./chat-library-worker.mjs', import.meta.url), {
    workerData: { paths, target },
    execArgv: [],
  });
  const calls = new Map(), index = new Map(), deleted = new Set(), conflicts = new Set();
  const newer = new Set(), damaged = new Set();
  let next = 0, closed = false, failed;
  function fail(error) {
    failed = error;
    for (const { reject } of calls.values()) reject(error);
    calls.clear();
  }
  worker.on('error', fail);
  worker.on('exit', () => {
    if (!closed || calls.size) fail(new ChatStoreError('The chat storage worker stopped.', 503, 'storage-stopped'));
  });
  function fill(info) {
    index.clear(); conflicts.clear();
    for (const entry of info.chats) index.set(entry.id, entry);
    for (const id of info.conflicts) conflicts.add(id);
    for (const id of info.deleted) deleted.add(id.toLowerCase());
  }
  worker.on('message', ({ serial, value, update, retained, error, status, notice, info }) => {
    if (status) { progress?.(status); return; }
    if (notice) { tell(notice); return; }
    if (info) { fill(info); return; }   // the library was damaged and is a new one
    const call = calls.get(serial);
    if (!call) return;
    calls.delete(serial);
    if (!calls.size) worker.unref();
    if (retained) { conflicts.add(retained.id); index.set(retained.id, retained); }
    if (error) {
      call.reject(new ChatStoreError(error.message, error.status, error.code));
      return;
    }
    if (update?.entry) {
      const { entry, tail } = update;
      index.set(entry.id, entry);
      // The recovery journal needs only the identity and state of the last turn.
      try { if (!update.metadataOnly) onSaved?.(entry.id, { id: entry.id, messages: tail ? [tail] : [] }, entry.rev); }
      catch { /* a durable receipt cannot be invalidated by a cleanup failure */ }
    }
    if (update?.removed) {
      const id = update.removed;
      index.delete(id); conflicts.delete(id); damaged.delete(id); deleted.add(id.toLowerCase());
    }
    call.resolve(value);
  });
  function enqueue(method, args, signal) {
    if (signal?.aborted) return Promise.reject(signal.reason);
    if (failed || closed) return Promise.reject(failed ?? new Error('Chat library closed.'));
    return new Promise((resolve, reject) => {
      const serial = ++next;
      worker.ref();
      const cancel = () => worker.postMessage({ serial, method: 'cancel' });
      signal?.addEventListener('abort', cancel, { once: true });
      const cleanup = () => signal?.removeEventListener('abort', cancel);
      const call = {
        resolve(value) { cleanup(); if (signal?.aborted) reject(signal.reason); else resolve(value); },
        reject(error) { cleanup(); reject(signal?.aborted ? signal.reason : error); },
      };
      calls.set(serial, call);
      try { worker.postMessage({ serial, method, args }); }
      catch (error) { calls.delete(serial); if (!calls.size) worker.unref(); call.reject(error); }
    });
  }
  const run = (method, ...args) => enqueue(method, args);
  let info;
  try { info = await run('open'); }
  catch (error) { await worker.terminate(); throw error; }
  fill(info);
  for (const id of info.damaged) damaged.add(id);
  for (const id of info.newer) newer.add(id);
  const incremental = info.incremental;
  const save = (id, text, options = {}) => run('save', id, text, options);
  return {
    root: paths.root,
    incremental,
    has: id => index.has(id),
    deleted: id => validChatId(id) && deleted.has(id.toLowerCase()),
    rev: id => index.get(id)?.rev ?? 0,
    summary: id => index.get(id)?.summary,
    photoIds() {
      const refs = new Set();
      for (const chat of index.values()) for (const ref of chat.summary.photoIds) refs.add(ref);
      return refs;
    },
    list(includeDeleted = false) {
      const chats = [...index.values()].sort((a, b) => String(b.createdAt ?? '').localeCompare(String(a.createdAt ?? '')) || a.id.localeCompare(b.id));
      return { v: 1, incremental, chats, ...(includeDeleted ? { deleted: [...deleted] } : {}), damaged: [...damaged], newer: [...newer], conflicts: [...conflicts].filter(id => index.has(id)) };
    },
    resume: (profile, edit) => run('resume', profile, edit),
    read: id => run('read', id),
    readVersion: (id, token) => run('readVersion', id, token),
    listVersions: id => run('listVersions', id),
    search: (term, signal) => enqueue('search', [term], signal),
    save,
    saveMessageDelta: (id, message) => run('saveMessage', id, message),
    trash: (id, options) => run('trash', id, options),
    remove: (id, options = {}) => run('remove', id, options),
    async importMany(sessions) {
      const imported = [], skipped = [], failed = [];
      for (const session of Array.isArray(sessions) ? sessions : []) {
        const id = session?.id;
        if (index.has(id)) { skipped.push(id); continue; }
        try { await save(id, JSON.stringify(session), { baseRev: 0 }); imported.push(id); }
        catch (e) {
          if (e.code === 'chat-deleted' || (e.code === 'chat-conflict' && index.has(id))) skipped.push(id);
          else failed.push({ id, error: e.message, code: e.code });
          if (e.code === 'disk-full') break;
        }
      }
      return { imported, skipped, failed };
    },
    idle: () => run('idle'),
    flushIndex: () => run('flush'),
    async close() {
      if (closed) return;
      const done = run('close');
      closed = true;
      try { await done; } finally { await worker.terminate(); }
    },
  };
}

/** Verify committed data independently of the live window's summary cache. */
export async function readCommittedChat(dir, id) {
  if (!validChatId(id)) return null;
  const { database, mode, rollback } = libraryPaths(dir);
  const { readFile } = await import('node:fs/promises');
  const current = (await readFile(mode, 'utf8')).trim();
  if (current === 'rollback') {
    try { return JSON.parse(await readFile(join(rollback, 'chats', id + '.json'), 'utf8')); }
    catch (e) { if (e.code === 'ENOENT') return null; throw e; }
  }
  if (current !== 'sqlite') throw new Error('Unrecognized chat library format.');
  const { DatabaseSync } = await import('node:sqlite');
  const { readEnvelope } = await import('./chat-sql.mjs');
  const db = new DatabaseSync(database, { readOnly: true });
  try {
    db.exec('BEGIN');
    return readEnvelope(db, id);
  } finally { db.close(); }
}
