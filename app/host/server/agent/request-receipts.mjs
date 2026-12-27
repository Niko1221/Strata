import { closeSync, existsSync, lstatSync, openSync } from 'node:fs';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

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
    if (!stat.isFile() || stat.nlink !== 1 || (!fresh && !stat.size)) throw new Error('Invalid request storage.');
    const connection = new DatabaseSync(file);
    try {
      connection.exec('PRAGMA trusted_schema = OFF; PRAGMA synchronous = FULL; PRAGMA secure_delete = ON;');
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
  const receipt = (chat, id) => (db || existsSync(file))
    ? open().prepare('SELECT state, session, cursor FROM requests WHERE chat=? AND request=?').get(chat, id)
    : undefined;
  function reserve(chat, id) {
    const result = open().prepare("INSERT INTO requests(chat,request,state) VALUES (?,?,'reserved') ON CONFLICT DO NOTHING").run(chat, id);
    if (!result.changes) return null;
    let taken = false, closed = false;
    function finish(state, cursor = null) {
      if (closed) return;
      closed = true;
      try {
        open().prepare('UPDATE requests SET state=?, cursor=COALESCE(?,cursor) WHERE chat=? AND request=?').run(state, cursor, chat, id);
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
            const result = open().prepare("UPDATE requests SET state='submitted', session=?, cursor=? WHERE chat=? AND request=? AND state='reserved'")
              .run(sessionId, cursor, chat, id);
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
        open().prepare('DELETE FROM requests WHERE chat=?').run(chat);
        db.exec('PRAGMA wal_checkpoint(TRUNCATE)');
      }
    },
    close() { db?.close(); db = undefined; },
  };
}
