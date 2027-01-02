import { closeSync, existsSync, lstatSync, openSync } from 'node:fs';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { LOCKED, setAside, untilWritable } from '../atomic-file.mjs';

const READONLY = 8, HELD = new Set(process.platform === 'win32' ? [5, READONLY, 14] : [5]);   // SQLITE_BUSY, SQLITE_CANTOPEN: another program has it, or lets it only be read
export const isDamaged = e => [11, 26].includes(e.errcode & 0xff);   // SQLITE_CORRUPT, SQLITE_NOTADB
export const isHeld = e => HELD.has(e.errcode & 0xff) || (process.platform === 'win32' && LOCKED.has(e.code));

/** A damaged database gets another name and stays. -> the rows of `table` that can still be read, for the new one */
export function setAsideRows(file, table, log) {
  const kept = setAside(file, log, undefined, undefined, 'part'), rows = [];
  try {
    const old = new DatabaseSync(kept, { readOnly: true });
    old.enableDefensive?.(false);            // on by default since Node 24.14, and it makes SQLite ignore the pragma below
    old.exec('PRAGMA writable_schema = ON');   // else a file that was cut off is refused as a whole
    try { for (const row of old.prepare(`SELECT * FROM ${table}`).iterate()) rows.push(row); } finally { old.close(); }
  } catch { /* the rest cannot be read */ }
  return rows;
}

/**
 * Persist one claim before an agent request can affect a session. A crash
 * between submission and a terminal receipt is deliberately ambiguous. Every
 * state blocks resubmission. Reconnecting clients must read the live turn or
 * its checkpoint, never replay the prompt. No prompt or tool arguments here.
 */
export function requestReceipts(root, log = () => {}) {
  const file = join(root, 'requests.sqlite');
  let db;
  function open() {
    if (db) return db;
    let fresh = false;
    try { closeSync(openSync(file, 'wx', 0o600)); fresh = true; }
    catch (e) { if (e.code !== 'EEXIST') throw e; }
    const stat = lstatSync(file);
    if (!stat.isFile() || stat.nlink !== 1 || !(stat.mode & 0o200)) throw new Error('Invalid request storage.');
    untilWritable(file);
    const connection = new DatabaseSync(file);
    try {
      connection.exec('PRAGMA trusted_schema = OFF; PRAGMA synchronous = FULL; PRAGMA secure_delete = ON;');
      fresh ||= !connection.prepare('SELECT 1 FROM sqlite_schema LIMIT 1').get() && connection.prepare('PRAGMA user_version').get().user_version === 0;   // cut off before the first write: no receipt was ever in it
      if (fresh) connection.exec(`
        PRAGMA journal_mode = WAL;
        BEGIN;
        CREATE TABLE requests (
          chat TEXT NOT NULL, request TEXT NOT NULL, state TEXT NOT NULL,
          session TEXT, cursor INTEGER, PRIMARY KEY (chat, request)
        ) WITHOUT ROWID;
        PRAGMA user_version = 1;
        COMMIT;
      `);
      if (connection.prepare('PRAGMA user_version').get().user_version !== 1) throw new Error('Unknown request storage version.');
    } catch (e) { connection.close(); throw e; }
    return db = connection;
  }
  const close = () => { db?.close(); db = undefined; };
  /** A damaged file would refuse every message for ever. It is set aside, and the receipts that can still be read go into a new one. */
  function renew() {
    close();   // takes what stood only in the -wal into the file
    const rows = setAsideRows(file, 'requests', log);
    const add = open().prepare('INSERT OR IGNORE INTO requests(chat,request,state,session,cursor) VALUES (?,?,?,?,?)');
    for (const { chat, request, state, session, cursor } of rows) try { add.run(chat, request, state, session, cursor); } catch { /* a damaged row */ }
  }
  function use(work) {
    try {
      try { return work(open()); } catch (e) { if (!isDamaged(e)) throw e; }
      renew();
      return work(open());
    } catch (e) {
      if ((e.errcode & 0xff) === READONLY) close();   // it would stay so until Strata ends
      if (!isHeld(e)) throw e;
      throw Object.assign(new Error('Another program is using the file that remembers which messages were sent. Wait a moment, then try again.', { cause: e }), { code: 'file-held' });
    }
  }
  const receipt = (chat, id) => (db || existsSync(file))
    ? use(db => db.prepare('SELECT state, session, cursor FROM requests WHERE chat=? AND request=?').get(chat, id))
    : undefined;
  function reserve(chat, id) {
    const result = use(db => db.prepare("INSERT INTO requests(chat,request,state) VALUES (?,?,'reserved') ON CONFLICT DO NOTHING").run(chat, id));
    if (!result.changes) return null;
    let taken = false, closed = false;
    function finish(state, cursor = null) {
      if (closed) return;
      closed = true;
      try {
        use(db => db.prepare('UPDATE requests SET state=?, cursor=COALESCE(?,cursor) WHERE chat=? AND request=?').run(state, cursor, chat, id));
      } catch (e) {
        // The original durable claim remains authoritative on a disk error.
        log(`agent · could not record the final request state: ${e.message}`);
      }
    }
    return {
      take(chatId, requestId) {
        if (taken || closed || chatId !== chat || requestId !== id) return null;
        taken = true;
        return {
          dispatch(sessionId, cursor) {
            const result = use(db => db.prepare("UPDATE requests SET state='submitted', session=?, cursor=? WHERE chat=? AND request=? AND state='reserved'")
              .run(sessionId, cursor, chat, id));
            if (!result.changes) throw new Error('The saved request has changed.');
          },
          finish,
        };
      },
      finishCommand(state) { if (!taken) finish(state); },
    };
  }
  return {
    reserve, receipt,
    purge(chat) {
      if (db || existsSync(file)) {
        use(db => { db.prepare('DELETE FROM requests WHERE chat=?').run(chat); db.exec('PRAGMA wal_checkpoint(TRUNCATE)'); });
      }
    },
    close,
  };
}
