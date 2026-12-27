/**
 * The bridge's durable identity index. No messages, requests or tool arguments.
 * One writer per profile. SQLite commits before its old-format sessions.json
 * projection, so an interrupted projection can always be rebuilt. A valid,
 * divergent map (for example one written by another version) requires review.
 */
import { DatabaseSync } from 'node:sqlite';
import { isUtf8 } from 'node:buffer';
import { createHash, randomUUID } from 'node:crypto';
import { closeSync, lstatSync, openSync, readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Legacy bridge clients used display labels as opaque keys. Only the gateway
// session ID becomes a filesystem component during maintenance.
const validId = id => typeof id === 'string' && /^[\p{L}\p{N}][^/\\\p{Cc}\p{Cs}]{0,255}$/u.test(id);
const validSessionId = id => typeof id === 'string' && /^[a-zA-Z0-9][\w.-]{0,184}$/.test(id) && !id.endsWith('.');
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const row = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const message = 'Strata could not verify which chats own these agent sessions. Keep the profile intact and restart Strata after restoring access or a verified backup. Chat without tools is still available.';
function check(ok) { if (!ok) throw new Error('Invalid session ownership'); }
function recoveryError() { return Object.assign(new Error(message), { code: 'AGENT_SESSION_RECOVERY', status: 409 }); }
function stat(file) {
  try {
    const s = lstatSync(file, { bigint: true });
    check(s.isFile() && s.nlink === 1n);
    return [s.dev, s.ino, s.mtimeNs, s.ctimeNs, s.size].join(':');
  } catch (e) { if (e.code === 'ENOENT') return null; throw e; }
}
function detail(info) {
  check(row(info) && validSessionId(info.sessionId));
  check(info.cwd == null || typeof info.cwd === 'string' && !info.cwd.includes('\0'));
  check(info.vision === undefined || typeof info.vision === 'boolean');
  check(info.createdAt === undefined || typeof info.createdAt === 'string');
  check(info.plainThrough === undefined || typeof info.plainThrough === 'string' && info.plainThrough.length <= 160);
  const { sessionId, cwd, vision, createdAt, plainThrough } = info;
  return { sessionId, cwd, vision, createdAt, plainThrough };
}
function parseLegacy(db, bytes) {
  check(isUtf8(bytes));
  const text = bytes.toString('utf8');
  const obj = JSON.parse(text);
  check(row(obj));
  // JSON.parse alone silently takes the last occurrence of a repeated key.
  check(!db.prepare('SELECT 1 FROM json_tree(?) GROUP BY parent,key HAVING count(*)>1 LIMIT 1').get(text));
  const owners = new Set();
  for (const [chat, record] of Object.entries(obj)) {
    check(validId(chat));
    const { sessionId } = detail(record);
    check(!owners.has(sessionId.toLowerCase()));
    owners.add(sessionId.toLowerCase());
  }
  return obj;
}

const schema = `
  PRAGMA user_version=1;
  CREATE TABLE sessions(
    sessionId TEXT PRIMARY KEY, chatId TEXT NOT NULL, generation INTEGER NOT NULL CHECK(generation>0),
    state TEXT NOT NULL CHECK(state IN ('active','retired','creating','child')),
    parentSessionId TEXT REFERENCES sessions(sessionId) ON DELETE CASCADE,
    data TEXT NOT NULL, CHECK((state='child')=(parentSessionId IS NOT NULL))
  ) STRICT;
  CREATE INDEX byChat ON sessions(chatId,generation);
  CREATE UNIQUE INDEX storageIdentity ON sessions(sessionId COLLATE NOCASE);
  CREATE UNIQUE INDEX current ON sessions(chatId) WHERE state IN ('active','creating');
  CREATE TABLE projection(id INTEGER PRIMARY KEY CHECK(id=1), prior TEXT, expected TEXT, mapHash TEXT NOT NULL) STRICT;
`;

export function openSessionOwnership(root, log = () => {}) {
  const file = join(root, 'sessions.json');
  const database = join(root, 'session-ownership.sqlite');
  const active = Object.create(null);
  // Two creates may finish in a different order than their reservations.
  const projection = () => JSON.stringify(Object.fromEntries(Object.keys(active).sort().map(id => [id, active[id]])));
  let db, stamp, insertRow, findRow, failure, recovered = false;
  function block(e) {
    failure ??= recoveryError();
    log('agent · session ownership paused (' + String(e?.code ?? 'invalid') + ')');
    return failure;
  }
  function ready() {
    if (failure || !db) throw failure ?? recoveryError();
    try { check(stat(file) === stamp); } catch (e) { throw block(e); }
  }
  function publish(text) {
    const temporary = file + '.' + randomUUID() + '.tmp';
    writeFileSync(temporary, text, { flag: 'wx', mode: 0o600, flush: true });
    try { check(stat(file) === stamp); renameSync(temporary, file); }
    catch (e) { try { unlinkSync(temporary); } catch {} throw e; }
    stamp = stat(file);
  }
  function transact(work, mirror = false) {
    ready();
    try {
      db.exec('BEGIN IMMEDIATE');
      work();
      const text = mirror ? projection() : undefined;
      if (mirror) {
        const digest = hash(text);
        db.prepare('UPDATE projection SET prior=expected,expected=?,mapHash=?').run(digest, digest);
      }
      db.exec('COMMIT');
      if (mirror) publish(text);
    } catch (e) {
      if (db.isTransaction) db.exec('ROLLBACK');
      // Stop any further work. Never use speculative in-memory values when
      // storage is full or the commit result is unknown.
      for (const id of Object.keys(active)) delete active[id];
      throw block(e);
    }
  }
  function insert(chat, info, generation, state, parent = null) {
    check(validId(chat));
    const data = detail(info);
    insertRow ??= db.prepare('INSERT INTO sessions VALUES (?,?,?,?,?,?)');
    insertRow.run(data.sessionId, chat, generation, state, parent, JSON.stringify(data));
    if (state === 'active') active[chat] = data;
  }
  function load() {
    stamp = stat(file);
    const bytes = stamp === null ? null : readFileSync(file);
    if (!stat(database)) closeSync(openSync(database, 'wx', 0o600));
    db = new DatabaseSync(database);
    db.exec('PRAGMA trusted_schema=OFF; PRAGMA foreign_keys=ON; PRAGMA synchronous=FULL; PRAGMA secure_delete=ON; PRAGMA locking_mode=EXCLUSIVE; PRAGMA journal_mode=TRUNCATE; BEGIN EXCLUSIVE; COMMIT;');
    const version = db.prepare('PRAGMA user_version').get().user_version;
    if (version === 0) {
      check(!db.prepare('SELECT 1 FROM sqlite_schema LIMIT 1').get());
      const legacy = bytes ? parseLegacy(db, bytes) : {};
      transact(() => {
        db.exec(schema);
        for (const [chat, data] of Object.entries(legacy)) insert(chat, data, 1, 'active');
        db.prepare('INSERT INTO projection VALUES(1,NULL,?,?)').run(bytes && hash(bytes), hash(projection()));
      });
      return;
    }
    check(version === 1 && db.prepare('PRAGMA quick_check(1)').get().quick_check === 'ok');
    check(!db.prepare(`SELECT 1 FROM sessions c LEFT JOIN sessions p ON p.sessionId=c.parentSessionId
      WHERE c.state='child' AND (p.sessionId IS NULL OR c.chatId<>p.chatId OR c.generation<>p.generation OR p.state='child') LIMIT 1`).get());
    for (const entry of db.prepare('SELECT * FROM sessions ORDER BY rowid').iterate()) {
      const info = detail(JSON.parse(entry.data));
      check(validId(entry.chatId) && entry.sessionId === info.sessionId);
      if (entry.state === 'active') active[entry.chatId] = info;
    }
    const { prior, expected, mapHash } = db.prepare('SELECT * FROM projection').get();
    check(hash(projection()) === mapHash);
    const actual = bytes && hash(bytes);
    if (actual === expected) return;
    if (bytes && actual !== prior) {
      // Only a missing or syntactically corrupt projection is unambiguous.
      // A structurally invalid but parseable map might describe another host.
      let parsed = false;
      if (isUtf8(bytes)) { try { JSON.parse(bytes.toString('utf8')); parsed = true; } catch {} }
      check(!parsed);
      writeFileSync(file + '.damaged-' + randomUUID(), bytes, { flag: 'wx', mode: 0o600, flush: true });
    }
    transact(() => {}, true);
    recovered = true;
    log('agent · restored the session map from the verified ownership index');
  }
  function close() { if (db) { db.close(); db = null; } }
  try { load(); } catch (e) {
    for (const chat of Object.keys(active)) delete active[chat];
    close();
    block(e);
  }

  function lookup(sessionId) {
    findRow ??= db.prepare('SELECT * FROM sessions WHERE sessionId=?');
    return findRow.get(sessionId);
  }
  function owned(chat) {
    ready();
    return db.prepare('SELECT sessionId FROM sessions WHERE chatId=? ORDER BY generation,rowid').all(chat).map(r => r.sessionId);
  }
  function retire(chat, sessionId) {
    ready();
    if (sessionId && active[chat]?.sessionId !== sessionId) return false;
    if (!active[chat] && !db.prepare("SELECT 1 FROM sessions WHERE chatId=? AND state='creating'").get(chat)) return false;
    transact(() => {
      db.prepare("UPDATE sessions SET state='retired' WHERE chatId=? AND state IN ('active','creating')").run(chat);
      delete active[chat];
    }, !!active[chat]);
    return true;
  }
  return {
    active, ready, owned, retire, close,
    health() {
      if (!failure && db) { try { ready(); } catch { /* ready recorded the error */ } }
      return { ok: !failure, recovered, code: failure?.code ?? null, message: failure?.message ?? null };
    },
    owner(id) { ready(); return lookup(id)?.chatId ?? null; },
    currentOwner(id) {
      const entry = !failure && db && id && lookup(id);
      return entry?.state === 'active' ? entry.chatId : null;
    },
    inventory() {
      ready();
      return db.prepare('SELECT * FROM sessions ORDER BY chatId,generation,rowid').all().map(({ data, ...entry }) =>
        ({ ...entry, cwd: JSON.parse(data).cwd ?? null }));
    },
    // The pinned gateway accepts a host-chosen ID when creating a blank
    // session. Retrying after a crash can claim precisely this reservation.
    reserve(chat, cwd, vision) {
      ready();
      check(validId(chat) && !active[chat]);
      const pending = db.prepare("SELECT * FROM sessions WHERE chatId=? AND state='creating'").get(chat);
      if (pending) {
        const previous = JSON.parse(pending.data);
        if (previous.cwd === cwd && previous.vision === vision) return { ...previous, resumed: true };
        retire(chat);
      }
      const info = detail({ sessionId: 'session-' + randomUUID(), cwd, vision, createdAt: new Date().toISOString() });
      const next = db.prepare('SELECT coalesce(max(generation),0)+1 AS n FROM sessions WHERE chatId=?').get(chat).n;
      transact(() => insert(chat, info, next, 'creating'));
      return info;
    },
    activate(chat, reservation, id) {
      ready();
      const intent = lookup(reservation.sessionId);
      check(intent?.state === 'creating' && intent.chatId === chat && validSessionId(id));
      if (id !== intent.sessionId && lookup(id)) throw recoveryError();
      const info = detail({ ...JSON.parse(intent.data), sessionId: id });
      transact(() => {
        if (reservation.resumed && id !== intent.sessionId) {
          db.prepare("UPDATE sessions SET state='retired' WHERE sessionId=?").run(intent.sessionId);
          insert(chat, info, intent.generation + 1, 'active');
        } else {
          db.prepare("UPDATE sessions SET state='active',sessionId=?,data=? WHERE sessionId=?").run(id, JSON.stringify(info), intent.sessionId);
          active[chat] = info;
        }
      }, true);
    },
    update(chat, patch) {
      ready();
      const info = detail({ ...active[chat], ...patch });
      check(active[chat]?.sessionId === info.sessionId);
      transact(() => {
        db.prepare('UPDATE sessions SET data=? WHERE sessionId=?').run(JSON.stringify(info), info.sessionId);
        active[chat] = info;
      }, true);
    },
    children(chat, parent, ids) {
      const unique = new Set(ids);
      if (!unique.size) return;
      ready();
      const root = lookup(parent);
      check(root?.chatId === chat && root.state === 'active');
      const added = [];
      for (const id of unique) {
        const known = validSessionId(id) && lookup(id);
        if (!validSessionId(id) || known && (known.chatId !== chat || known.parentSessionId !== parent)) throw recoveryError();
        if (!known) added.push(id);
      }
      if (added.length) transact(() => {
        for (const sessionId of added) insert(chat, { sessionId, cwd: active[chat].cwd }, root.generation, 'child', parent);
      });
    },
    release(chat, ids) {
      const present = owned(chat);
      const expected = new Set(ids);
      if (present.length !== expected.size || present.some(id => !expected.has(id))) return false;
      if (present.length) transact(() => {
        db.prepare('DELETE FROM sessions WHERE chatId=?').run(chat);
        delete active[chat];
      }, !!active[chat]);
      return true;
    },
  };
}
