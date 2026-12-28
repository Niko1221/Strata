// The chat library's durable tombstone is the commit point. An intent by
// itself can never authorize transcript deletion, even after a power loss.
import { DatabaseSync } from 'node:sqlite';
import { closeSync, existsSync, lstatSync, openSync } from 'node:fs';
import { join } from 'node:path';
import { validChatId, ChatStoreError } from '../chat-store.mjs';
import { untilWritable } from '../atomic-file.mjs';
import { isDamaged, isHeld, setAsideRows } from './request-receipts.mjs';
import { maintainHarness } from './strata-runtime.mjs';
import { forgetCheckpointChat } from './update-checkpoint.mjs';

const RUN = /^(task|timeskip|ts):/;

/** over(chat): nothing can go on with this session of a goal (goal:<goal>:...). */
export function chatLifecycle({ dataDir, agent, library, discard, over = () => false, maintain = maintainHarness, log = console.warn }) {
  const root = join(dataDir, 'agent');
  const path = join(root, 'lifecycle.sqlite');
  const changing = new Map(), uncertain = new Set();
  function lock(id) {
    const change = Promise.withResolvers();
    changing.set(id, change.promise);
    return () => { changing.delete(id); change.resolve(); };
  }
  const unavailable = id => !!(library.deleted(id) || library.summary(id)?.trashedAt || library.summary(id)?.archived);
  let db, draining, timer, due = 0, closed = false, waiting = false;
  const stuck = new Set();   // logs of runs that could not be removed: left alone until the next start
  // No run is live yet: one that the end of the app cut off has nobody left to give its session up.
  try { for (const { chatId, state } of agent.sessionInventory?.() ?? []) if (state === 'active' && RUN.test(chatId)) agent.forget(chatId); } catch { /* the session index is blocked, and says so itself */ }
  function open(forMs) {
    try { closeSync(openSync(path, 'wx', 0o600)); }
    catch (e) { if (e.code !== 'EEXIST') throw e; }
    const st = lstatSync(path);
    if (!st.isFile() || st.nlink !== 1) throw Error('Invalid maintenance journal.');
    untilWritable(path, forMs);
    const conn = new DatabaseSync(path);
    try {
      conn.exec('PRAGMA trusted_schema=OFF; PRAGMA synchronous=FULL; PRAGMA secure_delete=ON; CREATE TABLE IF NOT EXISTS pending(chat TEXT PRIMARY KEY, ids TEXT NOT NULL, removing INTEGER NOT NULL) STRICT');
      if (conn.prepare('PRAGMA quick_check(1)').get().quick_check !== 'ok') throw Object.assign(Error('Damaged maintenance journal.'), { errcode: 11 });
      return conn;
    } catch (e) { conn.close(); throw e; }
  }
  /** A damaged list would refuse every deletion for ever: a new one takes over what can still be read. */
  function journal(forMs) {
    if (db) return db;
    try { return db = open(forMs); } catch (e) { if (!isDamaged(e)) throw e; }
    const left = setAsideRows(path, 'pending', log); db = open();
    for (const { chat, ids, removing } of left) try { db.prepare('INSERT INTO pending VALUES(?,?,?)').run(chat, ids, removing); } catch { /* a damaged row */ }
    return db;
  }
  /** Only the first look waits for a file that is held: a wait stops the whole host, and the later looks come every 5 seconds. */
  const rows = () => db || existsSync(path) ? journal(due ? 0 : undefined).prepare('SELECT * FROM pending').all() : [];
  const clear = id => {
    journal().prepare('DELETE FROM pending WHERE chat=?').run(id);
    uncertain.delete(id);
  };
  const retry = e => log('[strata] Agent session maintenance pending (' + (e.code || 'retry') + ').');
  /** What another program holds is looked at again soon: until then a chat that was brought back is still closed for the Harness and refuses its messages. */
  const again = e => { retry(e); schedule(isHeld(e) ? 5000 : 60_000); };
  function block(id) { return changing.has(id) || uncertain.has(id) || unavailable(id); }
  async function sync(id, rpc) {
    const current = agent.ownedSessions(id).length && agent.sessionOf(id);   // the first throws while the index is held: then nothing is known, and the entry stays
    if (!current) return true;
    try { return await agent.archiveSession(id, unavailable(id), rpc); }
    catch (e) { uncertain.add(id); throw e; }
  }
  // Apply offline restores before the first turn on a newly started gateway.
  async function connected(rpc) {
    let list = [];
    try { list = rows(); } catch (e) { again(e); }   // held by another program: the clean-up waits, not the chats
    for (const { chat } of list) {
      while (changing.has(chat)) await changing.get(chat);
      if (library.deleted(chat)) continue;
      const unlock = lock(chat);
      try { if (await sync(chat, rpc)) clear(chat); }
      catch (e) { retry(e); schedule(); }   // this chat stays blocked and waits; the others can start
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
        if (expected.length || owned.length || existsSync(join(root, 'update-checkpoints'))) {
          // An index that was built again from the map knows only the newest session. The written list names the others too: they go when no other chat has one.
          if (owned.some(id => !expected.includes(id)) || expected.some(id => ![chat, null].includes(agent.sessionOwner(id))))
            throw Error('Unconfirmed session ownership');
          const completed = await agent.whenOffline(async () => {
            if (expected.length) await maintain(agent.harnessDir(), join(root, 'home'), expected);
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
  /** Finished runs of scheduled tasks and trials, and goals that have ended: nothing can continue them, so their logs go as soon as the Harness is off by itself. `stop`: an idle Harness ends for it. */
  async function sweepRuns(stop = false) {
    const runs = new Map(), goals = new Map();   // chat -> its sessions, each with its helpers. An ended goal belongs to the person's chat (endGoal), which goes on
    for (const { chatId, sessionId, parentSessionId } of agent.sessionInventory?.() ?? []) {
      const own = /^goal:/.test(chatId), first = parentSessionId ?? sessionId, ended = !own && first.startsWith('session-goal-'); if (stuck.has(sessionId)) continue;
      const lost = own && over(chatId); if (lost && agent.sessionOf(chatId)) agent.forget(chatId);
      if (!ended && (!(lost || RUN.test(chatId)) || agent.isRunning(chatId) || agent.sessionOf(chatId))) continue;
      const list = ended ? goals : runs, groups = list.get(chatId) ?? new Map();
      list.set(chatId, groups.set(first, [...(groups.get(first) ?? []), sessionId]));
    }
    if (!runs.size && !goals.size) { waiting = false; return; }
    waiting = !await agent.whenOffline(async () => {
      for (const [chat, groups] of [...runs, ...goals]) {
        const remove = async (chat, ids) => { await maintain(agent.harnessDir(), join(root, 'home'), ids); agent.releaseSessions(chat, ids, goals.get(chat) === groups); };
        // One log that cannot be removed keeps neither the others, of this run or of another, nor the Harness from going on.
        try { await remove(chat, [...groups.values()].flat()); }
        catch {
          let failed = null;
          for (const ids of groups.values()) try { await remove(chat, ids); } catch (e) { failed = e; for (const id of ids) stuck.add(id); }
          if (failed) retry(failed);
        }
      }
    }, stop);
  }
  /** A rest between two goals: the idle Harness ends, what ended goals left goes, the next goal gets a new Harness. False: somebody works, ask again later. */
  async function rest() { await draining; await drain(true); return !waiting; }
  function drain(stop = false) {
    if (!draining) draining = sweep().then(() => sweepRuns(stop)).catch(e => (isHeld(e) ? again : retry)(e)).finally(() => {
      draining = null;
      if (waiting || pendingCount()) schedule();
    });
    return draining;
  }
  function pendingCount() {
    try { return db || existsSync(path) ? journal(0).prepare('SELECT count(*) n FROM pending').get().n : 0; }
    catch (e) { retry(e); return null; }
  }
  function schedule(ms = 60000) {
    if (closed || (timer && ms && Date.now() + ms >= due)) return;
    clearTimeout(timer); due = Date.now() + ms;
    // A clean-up that runs now has read its list already: this one comes after it.
    timer = setTimeout(async () => { await draining; timer = null; if (!closed) void drain(); }, ms);
    timer.unref();
  }
  async function close() {
    closed = true;
    clearTimeout(timer);
    await drain();
    db?.close();
  }
  const runEnded = () => { waiting = true; schedule(); };
  return { runEnded, rest, block, transition, drain, connected, pendingCount, close };
}
