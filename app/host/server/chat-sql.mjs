/** The storage worker is the sole writer. Revisions, turns, photo references,
 * search filters and the history row all commit or roll back together. */
import { createHash } from 'node:crypto';
import { ChatStoreError, validChatId } from './chat-store.mjs';
import { sameInterruptedSnapshot } from './interrupted-snapshot.mjs';
import { buildFilter, visible } from './chat-search.mjs';

export const schema = `
  PRAGMA auto_vacuum=INCREMENTAL;
  PRAGMA user_version=1;
  PRAGMA application_id=1398035009;
  CREATE TABLE chats (
    id TEXT PRIMARY KEY, rev INTEGER NOT NULL CHECK(rev>0), saved TEXT, meta TEXT NOT NULL,
    count INTEGER NOT NULL, contentBytes INTEGER NOT NULL, bytes INTEGER NOT NULL,
    title TEXT NOT NULL, trashed INTEGER NOT NULL, summary TEXT NOT NULL, operation TEXT, digest TEXT
  );
  CREATE UNIQUE INDEX unique_name ON chats(id COLLATE NOCASE);
  CREATE TABLE messages (
    id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE DEFERRABLE INITIALLY DEFERRED,
    seq INTEGER NOT NULL, body TEXT NOT NULL, bytes INTEGER NOT NULL,
    work INTEGER NOT NULL, assistant INTEGER NOT NULL, photos TEXT,
    UNIQUE(id,seq)
  );
  CREATE INDEX work ON messages(id) WHERE work=1;
  CREATE INDEX assistants ON messages(id,seq) WHERE assistant=1;
  CREATE INDEX photos ON messages(id) WHERE photos IS NOT NULL;
  CREATE TABLE filters (
    id TEXT PRIMARY KEY REFERENCES chats(id) ON DELETE CASCADE DEFERRABLE INITIALLY DEFERRED,
    rev INTEGER NOT NULL, bits BLOB NOT NULL, checksum INTEGER NOT NULL
  );
  CREATE TABLE versions (id TEXT, token TEXT, envelope BLOB NOT NULL, photos TEXT, PRIMARY KEY(id,token));
  CREATE TABLE deleted (id TEXT COLLATE NOCASE PRIMARY KEY);
  CREATE TABLE migrated (name TEXT PRIMARY KEY, digest TEXT NOT NULL);
`;
export const conflict = () => new ChatStoreError('This conversation changed in another window.', 409, 'chat-conflict');
export const damaged = () => new ChatStoreError('The conversation cannot be read. The original was kept.', 500, 'chat-damaged');
export const rejectId = () => new ChatStoreError('That is not a chat id.', 400, 'bad-id');
export const digest = data => createHash('sha256').update(data).digest('hex');

export function transaction(db, work) {
  db.exec('BEGIN IMMEDIATE');
  try {
    const value = work();
    db.exec('COMMIT');
    return value;
  } catch (error) {
    try { db.exec('ROLLBACK'); } catch { /* SQLite may already have rolled back */ }
    throw error;
  }
}

export function readEnvelope(db, id) {
  const row = db.prepare('SELECT rev,saved,meta,count FROM chats WHERE id=?').get(id);
  if (!row) return null;
  const session = JSON.parse(row.meta);
  if (session.id !== id || !Array.isArray(session.messages)) throw damaged();
  for (const { seq, body } of db.prepare('SELECT seq,body FROM messages WHERE id=? ORDER BY seq').iterate(id)) {
    if (seq !== session.messages.length) throw damaged();
    session.messages.push(JSON.parse(body));
  }
  if (session.messages.length !== row.count) throw damaged();
  return { v: 1, rev: row.rev, savedAt: row.saved, session };
}

export function entryOf(id, rev, bytes, summary) {
  return {
    id, rev, bytes, summary, title: typeof summary.title === 'string' ? summary.title.slice(0, 200) : '',
    createdAt: summary.createdAt ?? null, updatedAt: summary.updatedAt ?? null,
  };
}

export function tailOf(m) {
  if (!m) return null;
  const { id, role, requestId, streaming, interrupted } = m;
  return { id, role, requestId, streaming, interrupted };
}

function photoRefs(messages) {
  const ids = [];
  for (const m of messages) {
    if (Array.isArray(m?.photos)) for (const p of m.photos) if (typeof p?.id === 'string') ids.push(p.id);
  }
  return ids.length ? JSON.stringify(ids) : null;
}

function hasWork(object) {
  // Completed calls are history. Loading every chat that has ever used
  // a tool would defeat summary-first opening for a Harness-heavy library.
  if (Array.isArray(object?.tools) && object.tools.some(t => ['running','proposed'].includes(t?.state))) return true;
  if (Array.isArray(object?.agents) && object.agents.some(a => ['working','queued'].includes(a?.status))) return true;
  if (Array.isArray(object?.timeSkips) && object.timeSkips.some(run => run && !run.completedAt)) return true;
  if (object?.loop?.state === 'running') return true;
  return ['approval','approvals','agent','task','tasks','goal','goals','followUps','waitingInputs'].some(key => {
    const v = object?.[key];
    return Array.isArray(v) ? v.length > 0 : Boolean(v);
  });
}

// A later failed turn must not erase the last successful completion. Keep just
// its timestamp in the derived summary so the tray never opens chat bodies.
function finishedAt(m) {
  if (m?.role !== 'assistant' || m.local || m.demo || m.example || m.interrupted || m.stopped || m.error ||
      m.streaming || m.completedAt === null || !visible(m).trim()) return 0;
  const at = m.completedAt ?? (Date.parse(m.at) + (m.durationMs ?? 0));
  return Number.isFinite(at) ? at : 0;
}

export function summaryOf(meta, count, last, assistant, work, photoIds, latestFinishedAt = 0) {
  const { messages, agents, timeSkips, dismissedAgentIds, closedPreviews, ...fields } = meta;
  const preview = visible(last).trim().slice(0, 160);
  const needsRecovery = Boolean(last?.streaming || last?.interrupted || (last?.error && !last.stopped && !last.usageSource && last.interrupted === undefined) || work || hasWork(meta));
  const boardMessages = assistant ? [{
    ...tailOf(assistant), at: assistant.at, completedAt: assistant.completedAt, durationMs: assistant.durationMs,
    demo: assistant.demo, example: assistant.example, stopped: assistant.stopped, goalEnd: assistant.goalEnd, error: assistant.error?.slice?.(0, 240),
    content: visible(assistant).slice(0, 240), appLines: assistant.appLines,
  }] : [];
  // A local notice or unanswered prompt after an assistant reply means that
  // reply is no longer the final message. Tasks must not call it newly finished.
  if (last && last.id !== assistant?.id) boardMessages.push({ ...tailOf(last), at: last.at, local: last.local, content: '' });
  return { ...fields, messageCount: count, preview, needsRecovery, boardMessages, latestFinishedAt, photoIds: [...photoIds] };
}

export function legacySummary(session) {
  const { messages = [] } = session;
  const refs = JSON.parse(photoRefs(messages) ?? '[]');
  return summaryOf(session, messages.length, messages.at(-1), messages.findLast(m => m?.role === 'assistant' && !m.local), messages.some(hasWork), refs, finishedAt(messages.findLast(finishedAt)));
}

export function parseSave(id, text, { delta = false, baseRev = null } = {}) {
  if (!validChatId(id)) throw rejectId();
  let body;
  try { body = JSON.parse(text); }
  catch { throw new ChatStoreError('The chat must be JSON.', 400, 'bad-json'); }
  const meta = delta ? body?.meta : body;
  const messages = body?.messages;
  const from = delta ? body?.from : 0;
  // A row the page never opened knows only the name of the chat: written back it would empty the stored one (#11424).
  if (meta?.unloaded === true || meta?.partial === true) throw new ChatStoreError('Unloaded chat metadata cannot overwrite a stored chat.', 400, 'unloaded-stub');
  if (meta?.id !== id || !Array.isArray(messages) || meta.summary || !Number.isSafeInteger(from) || from < 0 ||
      (delta && (Object.hasOwn(meta, 'messages') || !Number.isSafeInteger(baseRev) || baseRev < 0))) {
    throw new ChatStoreError('That chat update is incomplete or does not match its id.', 400, 'bad-chat');
  }
  return { meta: { ...meta, messages: [] }, from, messages };
}

export function changeTrash(meta, restore) {
  if (restore) {
    const when = Date.parse(meta.trashedAt);
    if (!Number.isFinite(when)) throw conflict();
    if (Date.now() - when >= 7 * 86400000) {
      throw new ChatStoreError('This conversation has passed its seven days in Trash.', 409, 'trash-expired');
    }
    delete meta.trashedAt;
  } else {
    if (meta.trashedAt) throw conflict();
    meta.trashedAt = new Date().toISOString();
  }
}

export function createSqlChats(db) {
  const statements = new Map();
  function sql(query) {
    if (!statements.has(query)) statements.set(query, db.prepare(query));
    return statements.get(query);
  }
  const rowOf = id => sql('SELECT * FROM chats WHERE id=?').get(id);
  function entry(row) {
    let summary;
    try { summary = JSON.parse(row.summary); } catch { /* rebuild derived data below */ }
    if (summary?.id !== row.id || summary.messageCount !== row.count || !Array.isArray(summary.photoIds)) {
      const session = readEnvelope(db, row.id).session;
      summary = { ...legacySummary(session), photoIds: [...refs(row.id)] };
      sql('UPDATE chats SET summary=? WHERE id=?').run(JSON.stringify(summary), row.id);
    }
    return entryOf(row.id, row.rev, row.bytes, summary);
  }
  const last = id => JSON.parse(sql('SELECT body FROM messages WHERE id=? ORDER BY seq DESC LIMIT 1').get(id)?.body ?? 'null');
  const ids = query => sql(query).all().map(row => row.id);
  function refs(id) {
    const all = new Set();
    for (const { photos } of sql(`SELECT photos FROM messages WHERE id=? AND photos IS NOT NULL
      UNION ALL SELECT photos FROM versions WHERE id=? AND photos IS NOT NULL`).iterate(id, id)) {
      for (const ref of JSON.parse(photos)) all.add(ref);
    }
    return all;
  }

  // This method is shared with the importer, which supplies the original revision.
  function write({ meta, messages, from }, rev, saved, previous, operation = null, hash = null) {
    const { id } = meta;
    const count = from + messages.length;
    const title = typeof meta.title === 'string' ? meta.title : '';
    const metadata = JSON.stringify(meta);
    let bytes = 0;
    if (from) {
      bytes = previous.contentBytes;
      if (from < previous.count) bytes -= sql('SELECT sum(bytes) AS total FROM messages WHERE id=? AND seq>=?').get(id, from).total;
    }
    if (previous?.count > count) sql('DELETE FROM messages WHERE id=? AND seq>=?').run(id, count);
    const insert = sql(`INSERT INTO messages(id,seq,body,bytes,work,assistant,photos) VALUES(?,?,?,?,?,?,?)
      ON CONFLICT(id,seq) DO UPDATE SET body=excluded.body,bytes=excluded.bytes,
        work=excluded.work,assistant=excluded.assistant,photos=excluded.photos WHERE body!=excluded.body`);
    for (let i = 0; i < messages.length; i++) {
      const m = messages[i], body = JSON.stringify(m), length = Buffer.byteLength(body);
      insert.run(id, from + i, body, length, +hasWork(m), +(m?.role === 'assistant' && !m.local), photoRefs([m]));
      bytes += length;
    }
    const current = messages.length ? messages.at(-1) : last(id);
    const assistant = messages.findLast(m => m?.role === 'assistant' && !m.local)
      ?? JSON.parse(sql('SELECT body FROM messages WHERE id=? AND assistant=1 ORDER BY seq DESC LIMIT 1').get(id)?.body ?? 'null');
    let finished = finishedAt(messages.findLast(finishedAt));
    if (!finished && assistant && from) {
      for (const row of sql('SELECT body FROM messages WHERE id=? AND assistant=1 AND seq<? ORDER BY seq DESC').iterate(id, from)) {
        finished = finishedAt(JSON.parse(row.body));
        if (finished) break;
      }
    }
    const summary = summaryOf(meta, count, current, assistant, sql('SELECT 1 FROM messages WHERE id=? AND work=1 LIMIT 1').get(id), refs(id), finished);
    const total = bytes + Math.max(0, count - 1) + Buffer.byteLength(JSON.stringify({ v: 1, rev, savedAt: saved, session: meta }));
    sql(`INSERT INTO chats VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
      ON CONFLICT(id) DO UPDATE SET rev=excluded.rev,saved=excluded.saved,meta=excluded.meta,
      count=excluded.count,contentBytes=excluded.contentBytes,bytes=excluded.bytes,title=excluded.title,
      trashed=excluded.trashed,summary=excluded.summary,operation=excluded.operation,digest=excluded.digest`)
      .run(id, rev, saved, metadata, count, bytes, total, title, +!!meta.trashedAt, JSON.stringify(summary), operation, hash);
    const filter = buildFilter(from ? sql('SELECT bits,checksum FROM filters WHERE id=? AND rev=?').get(id, previous.rev) : null, title, messages);
    if (filter) sql(`INSERT INTO filters VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET
      rev=excluded.rev,bits=excluded.bits,checksum=excluded.checksum`).run(id, rev, filter.bits, filter.checksum);
    return { entry: entryOf(id, rev, total, summary), tail: tailOf(current) };
  }

  function addVersion(id, token, bytes) {
    let photos = null;
    try {
      const data = JSON.parse(bytes.toString('utf8'));
      if (Array.isArray(data?.session?.messages)) photos = photoRefs(data.session.messages);
    } catch { /* opaque backups must round trip unchanged */ }
    sql('INSERT INTO versions VALUES(?,?,?,?)').run(id, token, bytes, photos);
  }

  function version(bytes, id) {
    try {
      const v = JSON.parse(Buffer.from(bytes).toString('utf8'));
      if (v?.v === 1 && v.session?.id === id && Array.isArray(v.session.messages)) {
        return { rev: Number(v.rev) || 0, savedAt: String(v.savedAt ?? ''), session: v.session };
      }
    } catch { /* not readable in this version */ }
    return null;
  }

  function rejectEdit(row, body, rev) {
    const { id } = row;
    transaction(db, () => {
      const token = 'rejected-' + Date.now() + '-' + Math.floor(Math.random() * 1e12);
      addVersion(id, token, Buffer.from('{"v":1,"rev":' + rev + ',"savedAt":"' + new Date().toISOString() + '","session":' + body + '}'));
      sql(`DELETE FROM versions WHERE id=? AND token IN
        (SELECT token FROM versions WHERE id=? AND token LIKE 'rejected-%' ORDER BY rowid DESC LIMIT -1 OFFSET 5)`).run(id, id);
      const summary = { ...JSON.parse(row.summary), photoIds: [...refs(id)] };
      sql('UPDATE chats SET summary=? WHERE id=?').run(JSON.stringify(summary), id);
    });
    const error = conflict();
    error.retained = entry(rowOf(id));
    throw error;
  }

  function current(id) {
    if (!validChatId(id)) throw rejectId();
    const row = rowOf(id);
    if (!row && sql('SELECT 1 FROM chats WHERE id=? COLLATE NOCASE').get(id)) throw conflict();
    return row;
  }

  return {
    write, addVersion,
    list() {
      return {
        incremental: true, chats: sql('SELECT id,rev,bytes,count,summary FROM chats').all().map(entry),
        deleted: ids('SELECT id FROM deleted'), conflicts: ids('SELECT DISTINCT id FROM versions'),
      };
    },
    read(id) {
      const envelope = readEnvelope(db, id);
      return envelope && JSON.stringify(envelope);
    },
    readVersion(id, token) {
      const row = sql('SELECT envelope FROM versions JOIN chats USING(id) WHERE id=? AND token=?').get(id, token);
      return row ? version(row.envelope, id) : null;
    },
    listVersions(id) {
      const versions = [];
      for (const row of sql('SELECT token,envelope FROM versions JOIN chats USING(id) WHERE id=?').iterate(id)) {
        const data = version(row.envelope, id);
        if (!data) continue;
        const { session, rev, savedAt } = data;
        versions.push({ token: row.token, rev, savedAt, kind: row.token.startsWith('rev') ? 'previous' : 'rejected',
          title: typeof session.title === 'string' ? session.title.slice(0, 200) : '', messages: session.messages.length });
      }
      return versions.sort((a, b) => b.savedAt.localeCompare(a.savedAt));
    },
    save(id, text, options) {
      const { baseRev = null, operationId = null, delta = false } = options;
      const prev = current(id);
      const edit = parseSave(id, text, options);
      const hash = digest(text.trim());
      if (!prev && (baseRev > 0 || sql('SELECT 1 FROM deleted WHERE id=?').get(id))) {
        throw new ChatStoreError('This conversation was deleted.', 409, 'chat-deleted');
      }
      if (prev && prev.rev !== baseRev) {
        // A delta's text alone cannot identify its prefix. Require the exact
        // operation AND predecessor, or compare the complete replacement.
        if (prev.rev === baseRev + 1 && prev.digest === hash && (!delta || (operationId && operationId === prev.operation))) {
          return { entry: entry(prev), tail: tailOf(last(id)) };
        }
        if (baseRev === null) throw conflict();
        if (delta) {
          if (edit.from !== 0) throw conflict();
          // A pagehide save can land after the new page has read its base.
          // Acknowledge only a full, identical live checkpoint for this request.
          // Keep the host row untouched so the new renderer can still attach.
          if (baseRev > 0 && prev.rev === baseRev + 1 && !prev.trashed &&
              edit.messages.at(-1)?.interrupted === true &&
              sameInterruptedSnapshot({ ...edit.meta, messages: edit.messages }, readEnvelope(db, id).session)) {
            return { entry: entry(prev), tail: tailOf(last(id)), preservedCheckpoint: true };
          }
          // A complete stale edit is useful in Compare versions. Never mix a
          // delta based on an older prefix with the currently saved transcript.
          return rejectEdit(prev, JSON.stringify({ ...edit.meta, messages: edit.messages }), baseRev);
        }
        if (JSON.stringify(readEnvelope(db, id).session) === text.trim()) return { entry: entry(prev), tail: tailOf(last(id)) };
        return rejectEdit(prev, text, baseRev);
      }
      if (prev?.trashed || (prev && edit.meta.trashedAt)) throw conflict();
      if (edit.from > (prev?.count ?? 0) || (operationId && operationId === prev?.operation)) throw conflict();
      return transaction(db, () => write(edit, (prev?.rev ?? 0) + 1, new Date().toISOString(), prev, operationId, hash));
    },
    /** One message of a reply that is being written: only its row and the chat's own row change, however long the chat is (#7435). */
    saveMessage(id, { baseRev = null, message, updatedAt = null, tokensIn = null, tokensOut = null, title = null }) {
      const row = current(id);
      if (!row) throw new ChatStoreError('No such chat.', 404, 'not-found');
      if (!message || typeof message !== 'object' || Array.isArray(message) || typeof message.id !== 'string' || !message.id) throw new ChatStoreError('A message object with an id is required.', 400, 'bad-message');
      if (row.rev !== (Number.isInteger(baseRev) ? baseRev : row.rev)) throw new ChatStoreError('The chat revision changed before this checkpoint.', 409, 'stale-rev');
      if (row.trashed) throw conflict();
      let from = row.count;
      for (const { seq, body } of sql('SELECT seq,body FROM messages WHERE id=? ORDER BY seq DESC LIMIT 8').iterate(id)) if (JSON.parse(body)?.id === message.id) { from = seq; break; }
      const later = sql('SELECT body FROM messages WHERE id=? AND seq>? ORDER BY seq').all(id, from).map(r => JSON.parse(r.body));
      const meta = {
        ...JSON.parse(row.meta),
        ...(typeof updatedAt === 'string' ? { updatedAt } : {}), ...(typeof title === 'string' ? { title } : {}),
        ...(Number.isFinite(tokensIn) ? { tokensIn } : {}), ...(Number.isFinite(tokensOut) ? { tokensOut } : {}),
      };
      return transaction(db, () => write({ meta, from, messages: [message, ...later] }, row.rev + 1, new Date().toISOString(), row));
    },
    trash(id, { baseRev, restore }) {
      const row = current(id);
      if (!row || row.rev !== baseRev) throw conflict();
      const meta = JSON.parse(row.meta), summary = JSON.parse(row.summary);
      changeTrash(meta, restore);
      if (restore) delete summary.trashedAt;
      else summary.trashedAt = meta.trashedAt;
      const rev = baseRev + 1, saved = new Date().toISOString();
      const bytes = row.contentBytes + Math.max(0, row.count - 1) + Buffer.byteLength(JSON.stringify({ v: 1, rev, savedAt: saved, session: meta }));
      transaction(db, () => {
        sql('UPDATE chats SET meta=?,rev=?,saved=?,bytes=?,trashed=?,summary=?,operation=NULL,digest=NULL WHERE id=?')
          .run(JSON.stringify(meta), rev, saved, bytes, +!restore, JSON.stringify(summary), id);
        sql('UPDATE filters SET rev=? WHERE id=? AND rev=?').run(rev, id, baseRev);
      });
      return { entry: entryOf(id, rev, bytes, summary) };
    },
    remove(id, { baseRev = null }) {
      const row = current(id);
      if (row && row.rev !== baseRev) throw conflict();
      transaction(db, () => {
        sql('INSERT OR IGNORE INTO deleted VALUES(?)').run(id);
        sql('DELETE FROM chats WHERE id=?').run(id);
        sql('DELETE FROM versions WHERE id=?').run(id);
      });
      // Bound the extra work on the delete path. Free pages remain available
      // for subsequent saves even if a maintenance step cannot run.
      try {
        if (sql('PRAGMA freelist_count').get().freelist_count >= 128) db.exec('PRAGMA incremental_vacuum(128)');
      } catch { /* deletion already committed */ }
      return { id, removed: !!row };
    },
  };
}
