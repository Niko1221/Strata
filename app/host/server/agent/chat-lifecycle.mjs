// The chat library's durable tombstone is the commit point. An intent by
// itself can never authorize transcript deletion, even after a power loss.
import { DatabaseSync } from 'node:sqlite';
import { closeSync, existsSync, lstatSync, openSync } from 'node:fs';
import { join } from 'node:path';
import { validChatId, ChatStoreError } from '../chat-store.mjs';
import { maintainHarness } from './strata-runtime.mjs';
import { forgetCheckpointChat } from './update-checkpoint.mjs';

export function chatLifecycle({ dataDir, agent, library, discard, maintain = maintainHarness, log = console.warn }) {
  const root = join(dataDir, 'agent');
  const path = join(root, 'lifecycle.sqlite');
  const changing = new Map(), uncertain = new Set();
  function lock(id) {
    const change = Promise.withResolvers();
    changing.set(id, change.promise);
    return () => { changing.delete(id); change.resolve(); };
  }
  const unavailable = id => !!(library.deleted(id) || library.summary(id)?.trashedAt || library.summary(id)?.archived);
  let db, draining, timer, closed = false;
  function journal() {
    if (!db) {
      try { closeSync(openSync(path, 'wx', 0o600)); }
      catch (e) { if (e.code !== 'EEXIST') throw e; }
      const st = lstatSync(path);
      if (!st.isFile() || st.nlink !== 1) throw Error('Invalid maintenance journal.');
      const conn = new DatabaseSync(path);
      try {
        conn.exec('PRAGMA trusted_schema=OFF; PRAGMA synchronous=FULL; PRAGMA secure_delete=ON; CREATE TABLE IF NOT EXISTS pending(chat TEXT PRIMARY KEY, ids TEXT NOT NULL, removing INTEGER NOT NULL) STRICT');
        db = conn;
      } catch (e) { conn.close(); throw e; }
    }
    return db;
  }
  const rows = () => db || existsSync(path) ? journal().prepare('SELECT * FROM pending').all() : [];
  const clear = id => {
    journal().prepare('DELETE FROM pending WHERE chat=?').run(id);
    uncertain.delete(id);
  };
  const retry = e => log('[strata] Agent session maintenance pending (' + (e.code || 'retry') + ').');
  function block(id) { return changing.has(id) || uncertain.has(id) || unavailable(id); }
  async function sync(id, rpc) {
    const current = agent.sessionOf(id);
    if (!current) return true;
    try { return await agent.archiveSession(id, unavailable(id), rpc); }
    catch (e) { uncertain.add(id); throw e; }
  }
  // Apply offline restores before the first turn on a newly started gateway.
  async function connected(rpc) {
    for (const { chat } of rows()) {
      while (changing.has(chat)) await changing.get(chat);
      if (library.deleted(chat)) continue;
      const unlock = lock(chat);
      try { if (await sync(chat, rpc)) clear(chat); }
      finally { unlock(); }
    }
  }
  async function transition(id, pause, write, removing = false) {
    if (!validChatId(id)) throw new ChatStoreError('Invalid conversation.', 400, 'bad-id');
    if (changing.has(id) || agent.isRunning(id) || agent.pendingFor(id).length)
      throw new ChatStoreError('Stop this chat before moving or deleting it.', 409, 'chat-busy');
    if (library.deleted(id)) {
      if (removing) { schedule(); return { id, removed: false }; }
      throw new ChatStoreError('This conversation has been deleted.', 409, 'chat-deleted');
    }
    const unlock = lock(id);
    let logged = false;
    try {
      const ids = agent.ownedSessions(id);
      // Persist before either store changes. Every retry rechecks live ownership.
      if (removing || ids.length) {
        journal().prepare('INSERT OR REPLACE INTO pending VALUES(?,?,?)').run(id, JSON.stringify(ids), Number(removing));
        logged = true;
        if (pause && agent.sessionOf(id)) await agent.archiveSession(id, true);
      }
      const result = await write();
      if (removing) {
        try { await discard(id); } catch (e) { retry(e); }
        schedule(0);
      } else if (logged) {
        try { if (await sync(id)) clear(id); } catch (e) { retry(e); schedule(); }
      }
      return result;
    } catch (e) {
      // A stale base revision must not archive a still-active chat.
      if (logged) {
        try { if (!library.deleted(id) && await sync(id)) clear(id); }
        catch (restoreError) { retry(restoreError); }
        schedule();
      }
      throw e;
    } finally { unlock(); }
  }

  async function sweep() {
    for (const { chat } of rows()) {
      if (!validChatId(chat) || changing.has(chat)) continue;
      const unlock = lock(chat);
      try {
        const row = journal().prepare('SELECT ids,removing FROM pending WHERE chat=?').get(chat);
        if (!row) continue;
        const { ids, removing } = row;
        if (!library.deleted(chat)) {
          if (await sync(chat)) clear(chat);
          continue;
        }
        if (!removing || library.has(chat) || agent.isRunning(chat) || agent.pendingFor(chat).length) continue;
        const expected = JSON.parse(ids);
        const owned = agent.ownedSessions(chat);
        if (!Array.isArray(expected)) throw Error('Invalid cleanup journal');
        if (owned.length || existsSync(join(root, 'update-checkpoints'))) {
          if (owned.length && (owned.length !== expected.length || owned.some(id => !expected.includes(id) || agent.sessionOwner(id) !== chat)))
            throw Error('Unconfirmed session ownership');
          const completed = await agent.whenOffline(async () => {
            if (owned.length) await maintain(agent.harnessDir(), join(root, 'home'), owned);
            await forgetCheckpointChat(root, chat);
          });
          if (!completed) continue;
        }
        await discard(chat);
        agent.purgeReceipts(chat);
        if (!agent.releaseSessions(chat, owned)) continue;
        clear(chat);
      } catch (e) { retry(e); }
      finally { unlock(); }
    }
  }
  function drain() {
    if (!draining) draining = sweep().catch(retry).finally(() => {
      draining = null;
      if (pendingCount()) schedule();
    });
    return draining;
  }
  function pendingCount() {
    try { return db || existsSync(path) ? journal().prepare('SELECT count(*) n FROM pending').get().n : 0; }
    catch (e) { retry(e); return null; }
  }
  function schedule(ms = 60000) {
    if (closed || (timer && ms)) return;
    clearTimeout(timer);
    timer = setTimeout(() => { timer = null; void drain(); }, ms);
    timer.unref();
  }
  async function close() {
    closed = true;
    clearTimeout(timer);
    await drain();
    db?.close();
  }
  return { block, transition, drain, connected, pendingCount, close };
}
