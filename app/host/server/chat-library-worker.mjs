import './safe-rm.mjs';
import { parentPort, workerData } from 'node:worker_threads';
import { existsSync, readdirSync, unlinkSync } from 'node:fs';
import { join } from 'node:path';
import { ChatStoreError, storeFailure, syncDirectory, validChatId } from './chat-store.mjs';
import { activate, exceptions, lockProfile, mendLibrary, openDatabase } from './chat-migration.mjs';
import { changeTrash, conflict, createSqlChats, legacySummary, parseSave, rejectId, tailOf } from './chat-sql.mjs';
import { openResumeJournal } from './ui-resume.mjs';
import { firstMatch, searchChats } from './chat-search.mjs';
import { onFileNotice } from './atomic-file.mjs';
import { isDamaged } from './agent/request-receipts.mjs';

const { paths, target } = workerData;
const progress = status => parentPort.postMessage({ status });
onFileNotice(notice => { parentPort.postMessage({ notice }); return true; });
let owner, db, sql, legacy, excluded, scanning, resume;
const broken = e => sql && (isDamaged(e) || e.code === 'chat-damaged' || e instanceof SyntaxError);

/** `seen`: the library that the failed call used. Another call may have mended it since. */
async function mend(seen) {
  scanning?.controller.abort();   // a search reads with a connection of its own, which would hold the file
  await scanning?.done;
  if (db !== seen) return;
  try { db = mendLibrary(paths, db); } finally { if (!db.isOpen) db = openDatabase(paths.database); sql = createSqlChats(db); }
  parentPort.postMessage({ info: sql.list() });
}

/** The space of deleted chats goes back to the disk when Strata ends: a delete itself gives back only a little, so that it stays quick. In steps, and
 * for half a second at most; what is left is used by new chats, or goes back the next time. */
function giveSpaceBack() {
  const until = Date.now() + 500, free = () => db.prepare('PRAGMA freelist_count').get().freelist_count;
  try {
    for (let left = free(); left >= 64 && Date.now() < until;) {
      db.exec('PRAGMA incremental_vacuum(1024)');
      const now = free();
      if (now >= left) break;
      left = now;
    }
  } catch { /* the pages stay free for later chats */ }
}

async function close() {
  try {
    await legacy?.flushIndex();
    if (db) giveSpaceBack();
    // Nothing of a finished session stays in the side file: a copy of library.sqlite alone is complete.
    try { db?.exec('PRAGMA wal_checkpoint(TRUNCATE)'); } catch { /* another reader: the next start does it */ }
    db?.close();
  } finally { owner?.close(); }
}

async function legacyIndex() {
  const list = legacy.list();
  for (const chat of list.chats) {
    const { session } = JSON.parse(await legacy.read(chat.id));
    chat.summary = await withVersions(legacySummary(session), chat.id);
  }
  const folder = join(legacy.root, '.deleted');
  const deleted = existsSync(folder) ? readdirSync(folder).filter(id => validChatId(id) && !legacy.has(id)) : [];
  return { ...list, incremental: false, deleted };
}

async function withVersions(summary, id) {
  const refs = new Set(summary.photoIds);
  for (const v of await legacy.listVersions(id)) {
    const { session } = await legacy.readVersion(id, v.token);
    for (const ref of legacySummary(session).photoIds) refs.add(ref);
  }
  return { ...summary, photoIds: [...refs] };
}

async function open() {
  owner = lockProfile(paths.home);
  ({ db, sql, legacy } = await activate(paths, target, progress));
  excluded = exceptions(paths.root);
  let info;
  try { info = sql ? sql.list() : await legacyIndex(); }
  catch (e) { if (!broken(e)) throw e; await mend(db); info = sql.list(); }
  return { ...info, damaged: [...(info.damaged ?? []), ...excluded.damaged], newer: [...(info.newer ?? []), ...excluded.newer] };
}

function checkWritable(id, removing = false) {
  if (!validChatId(id)) throw rejectId();
  if (excluded.newer.some(name => name.toLowerCase() === id.toLowerCase())) {
    throw new ChatStoreError('Update Strata to open this conversation.', 409, 'newer-format');
  }
  if (excluded.damaged.some(name => name.toLowerCase() === id.toLowerCase() && !(removing && id === name))) throw conflict();
}

async function save(id, text, options, moving = false) {
  checkWritable(id);
  if (sql) return sql.save(id, text, options);
  if (options.delta || (legacy.has(id) && options.baseRev == null)) throw conflict();
  parseSave(id, text);
  const session = JSON.parse(text);
  if (!moving && legacy.has(id) && (session.trashedAt || JSON.parse(await legacy.read(id)).session.trashedAt)) throw conflict();
  try { await legacy.save(id, text, options); }
  catch (error) {
    if (error.code === 'chat-conflict' && legacy.has(id)) error.retained = (await legacyIndex()).chats.find(c => c.id === id);
    throw error;
  }
  const entry = legacy.list().chats.find(c => c.id === id);
  entry.summary = await withVersions(legacySummary(session), id);
  return { entry, tail: tailOf(session.messages.at(-1)) };
}

async function remove(id, options) {
  checkWritable(id, true);
  if (legacy?.has(id) && options.baseRev == null) throw conflict();
  const result = await (sql || legacy).remove(id, options);
  if (excluded.damaged.includes(id)) {
    unlinkSync(join(paths.root, id + '.json'));
    await syncDirectory(paths.root);
    excluded.damaged = excluded.damaged.filter(name => name !== id);
  }
  return result;
}

async function trash(id, { baseRev, restore }) {
  checkWritable(id);
  if (sql) return sql.trash(id, { baseRev, restore });
  if (!legacy.has(id) || legacy.rev(id) !== baseRev) throw conflict();
  const { session } = JSON.parse(await legacy.read(id));
  changeTrash(session, restore);
  return save(id, JSON.stringify(session), { baseRev }, true);
}

async function search(term) {
  const query = term.trim().toLowerCase();
  const results = [];
  if (query) for (const { id, rev } of legacy.list().chats) {
    const { session } = JSON.parse(await legacy.read(id));
    if (session.trashedAt) continue;
    const hit = firstMatch(session.title, session.messages, query);
    if (hit) results.push({ id, rev, ...hit });
  }
  return results;
}

async function run(method, args) {
  switch (method) {
    case 'open': return { value: await open() };
    case 'close': return { value: await close() };
    case 'idle': return {};
    case 'resume': return { value: (resume ??= openResumeJournal(db))(...args) };
    case 'flush': return { value: await legacy?.flushIndex() };
    case 'search': return { value: await search(...args) };
    case 'save': {
      const update = await save(...args);
      const options = args[2];
      if (db && options?.durable !== false && !update.tail?.streaming) {
        // Flush completed turns from the WAL into library.sqlite without blocking readers (#12823).
        try { db.exec('PRAGMA wal_checkpoint(PASSIVE)'); } catch { /* another reader holds a lock */ }
      }
      const { id, rev, bytes } = update.entry;
      return { value: { id, rev, bytes, conflict: false,
        ...(update.preservedCheckpoint ? { preservedCheckpoint: true } : {}) }, update };
    }
    case 'saveMessage': {
      const [id, message] = args;
      checkWritable(id);
      if (!sql) return { value: await legacy.saveMessageDelta(id, message) };
      const update = sql.saveMessage(id, message);
      return { value: { id, rev: update.entry.rev, bytes: update.entry.bytes, delta: true }, update };
    }
    case 'trash': {
      const { entry } = await trash(...args);
      return { value: { rev: entry.rev, trashedAt: entry.summary.trashedAt ?? null }, update: { entry, metadataOnly: true } };
    }
    case 'remove': return { value: await remove(...args), update: { removed: args[0] } };
    case 'read': case 'readVersion': case 'listVersions': return { value: await (sql || legacy)[method](...args) };
    default: throw new Error('Unsupported chat storage operation.');
  }
}

function failure(e) {
  if ([5, 6].includes(e.errcode & 255)) return new ChatStoreError('The chat database is busy. Try again.', 503, 'storage-busy');
  if ((e.errcode & 255) === 13) return storeFailure({ code: 'ENOSPC' });
  if ([3, 8, 14].includes(e.errcode & 255)) return storeFailure({ code: 'EACCES' });
  if ([10, 11, 26].includes(e.errcode & 255)) return new ChatStoreError('Cannot read the chat database. Keep the profile intact for recovery.', 500, 'storage-damaged');
  return storeFailure(e);
}

let queue = Promise.resolve(), scans = Promise.resolve();
const controllers = new Map();

async function respond(serial, method, args, controller, again) {
  const seen = db;
  try {
    if (controller) {
      controller.signal.throwIfAborted();
      const found = searchChats(paths.database, args[0], controller.signal);
      scanning = { controller, done: found.catch(() => {}) };
      const value = await found.finally(() => { scanning = null; });
      parentPort.postMessage({ serial, value });
    } else parentPort.postMessage({ serial, ...await run(method, args) });
  } catch (e) {
    if (!again && method !== 'open' && broken(e)) {
      try { await mend(seen); return await respond(serial, method, args, controller, true); } catch (failed) { e = failed; }
    }
    if (method === 'open') await close().catch(() => {});
    const { message, status, code } = failure(e);
    parentPort.postMessage({ serial, error: { message, status, code }, retained: e.retained });
  } finally { controllers.delete(serial); }
}

parentPort.on('message', ({ serial, method, args }) => {
  if (method === 'cancel') { controllers.get(serial)?.abort(); return; }
  if (method === 'search' && sql) {
    const controller = new AbortController();
    controllers.set(serial, controller);
    scans = Promise.all([queue, scans]).then(() => respond(serial, method, args, controller));
    return;
  }
  if (method === 'close') {
    for (const controller of controllers.values()) controller.abort();
    queue = Promise.all([queue, scans]);
  }
  queue = queue.then(() => respond(serial, method, args));
});
