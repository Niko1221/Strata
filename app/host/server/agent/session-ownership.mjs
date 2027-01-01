/** Which chat owns which session: no messages, no arguments. One writer for a profile. SQLite commits before sessions.json, its copy for older versions,
 *  so a copy that was cut off is made again. A backup made while Strata works can hold the two of two moments. The index decides then; a session that only the
 *  map knows is newer and goes on in its chat. A map that gives a session to another chat than the index is refused, unless a goal had it there and has handed
 *  it to its chat since (give). */
import { DatabaseSync } from 'node:sqlite';
import { isUtf8 } from 'node:buffer';
import { createHash, randomUUID } from 'node:crypto';
import { closeSync, lstatSync, openSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { LOCKED, renameRetry, setAside } from '../atomic-file.mjs';
import { isDamaged, isHeld } from './request-receipts.mjs';

// Old clients used display labels as ids of chats. Only the id of a session becomes a part of a path.
const validId = id => typeof id === 'string' && /^[\p{L}\p{N}][^/\\\p{Cc}\p{Cs}]{0,255}$/u.test(id);
const validSessionId = id => typeof id === 'string' && /^[a-zA-Z0-9][\w.-]{0,184}$/.test(id) && !id.endsWith('.');
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const row = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const message = 'Strata could not verify which chats own these agent sessions. Close Strata and put the whole folder data/agent back from one backup, not single files of it. Chat without tools is still available.';
function check(ok) { if (!ok) throw new Error('Invalid session ownership'); }
function recoveryError() { return Object.assign(new Error(message), { code: 'AGENT_SESSION_RECOVERY', status: 409 }); }
const heldError = () => Object.assign(new Error('Another program is using the file that remembers which chat owns which session. Wait a moment, then try again.'), { code: 'file-held', status: 503 });
/** What SQLite and the system say for a full disk or a used-up quota. */
const isFull = e => [10, 13].includes(e.errcode & 0xff) || ['ENOSPC', 'EDQUOT', 'EFBIG'].includes(e.code);
const fullError = () => Object.assign(new Error('Strata could not write the file that remembers which chat owns which session. The disk may be full. Make some room, then try again.'), { code: 'file-held', status: 503 });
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
  check(info.blank === undefined || info.blank === true);   // no message of ours is in this session yet: the next one carries the chat's earlier messages
  for (const list of [info.commands, info.ended]) check(list === undefined || Array.isArray(list) && list.every(c => typeof c === 'string'));
  const { sessionId, cwd, vision, createdAt, plainThrough, blank, commands, ended } = info;
  return { sessionId, cwd, vision, createdAt, plainThrough, blank, commands, ended };
}
function parseLegacy(db, bytes) {
  check(isUtf8(bytes));
  const text = bytes.toString('utf8');
  const obj = JSON.parse(text);
  check(row(obj));
  // JSON.parse takes the last of two equal keys without a word.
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

/** onGivenUp(sessionId): the chat does not use this session any more. */
export function openSessionOwnership(root, log = () => {}, onGivenUp = () => {}) {
  const file = join(root, 'sessions.json');
  const database = join(root, 'session-ownership.sqlite');
  const active = Object.create(null);
  /** The newest word about the mode of each chat (agent-bridge.mjs, c.pick), also of one that has no session. An older version does not know the table. */
  const picks = new Map(), unsaved = new Set();
  // Sorted: two creates may end in another order than they began. Without `blank`, `commands` and `ended`: an older version knows this file and its hash without them.
  const projection = () => JSON.stringify(Object.fromEntries(Object.keys(active).sort().map(id => [id, { ...active[id], blank: undefined, commands: undefined, ended: undefined }])));
  let db, stamp, digest = null, pending = null, insertRow, findRow, failure, held = false, told = false, recovered = false;
  function drop() {
    for (const id of Object.keys(active)) delete active[id];
    close();
  }
  /** What another program holds, or a full disk, is over some time: the next call opens again and looks at what stands on the disk. The rest needs a person. */
  function block(e) {
    if (failure) return failure;
    drop();
    held = isHeld(e) || isFull(e);
    failure = !held ? recoveryError() : isFull(e) ? fullError() : heldError();
    if (!told) log('agent · session ownership paused (' + String(e?.code ?? 'invalid') + ')');
    told = true;
    return failure;
  }
  function ready() {
    if (held) open();
    if (failure || !db) throw failure ?? recoveryError();
    try { unchanged(); if (pending !== null) mirrorOut(pending, 0); } catch (e) { throw block(e); }
    if (unsaved.size) savePicks();
  }
  /** What finds no room is written on a later call. It never takes the sessions away: a reply that runs could not be told its mode then. */
  function savePicks() {
    try {
      db.exec('CREATE TABLE IF NOT EXISTS picks(chatId TEXT PRIMARY KEY, data TEXT NOT NULL) STRICT');
      for (const chat of unsaved) {
        const pick = picks.get(chat);
        if (pick) db.prepare('INSERT OR REPLACE INTO picks VALUES (?,?)').run(chat, JSON.stringify(pick)); else db.prepare('DELETE FROM picks WHERE chatId=?').run(chat);
        unsaved.delete(chat);
      }
    } catch { /* the next call */ }
  }
  /** The file is still the one of this process. Another time stamp or access right alone does not count. */
  function unchanged() {
    const now = stat(file);
    if (now === stamp) return;
    check(now !== null && stamp !== null);
    let bytes;
    try { bytes = readFileSync(file); } catch (e) { if (LOCKED.has(e.code)) return; throw e; }   // looked at again on the next call
    check(hash(bytes) === digest);
    stamp = now;
  }
  /** SQLite is already committed. A file that another program holds open, or that finds no room, is written on a later call; it never stops the chats. */
  function mirrorOut(text, forMs) {
    try { publish(text, forMs); }
    catch (e) { if (!LOCKED.has(e.code) && !isFull(e)) throw e; const known = pending !== null; pending = text; if (!known) log(`agent · ${isFull(e) ? 'the disk is too full for the session map' : 'the session map is in use by another program'}; it is written again with the next change`); }
  }
  function publish(text, forMs) {
    const temporary = file + '.' + randomUUID() + '.tmp';
    try { writeFileSync(temporary, text, { flag: 'wx', mode: 0o600, flush: true }); unchanged(); renameRetry(temporary, file, forMs); }
    catch (e) { try { unlinkSync(temporary); } catch {} throw e; }
    stamp = stat(file); digest = hash(text); pending = null;
  }
  function transact(work, mirror = false) {
    ready();
    try {
      db.exec('BEGIN IMMEDIATE');
      work();
      const text = mirror ? projection() : undefined;
      if (mirror) {
        const next = hash(text);
        db.prepare('UPDATE projection SET prior=?,expected=?,mapHash=?').run(digest, next, next);
      }
      db.exec('COMMIT');
      if (mirror) mirrorOut(text, 1000);
    } catch (e) {
      if (db.isTransaction) db.exec('ROLLBACK');
      // Nothing goes on in memory when it is not known whether the commit worked.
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
    digest = bytes && hash(bytes);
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
    check(version === 1);
    let prior, expected;
    try {
      check(db.prepare('PRAGMA quick_check(1)').get().quick_check === 'ok');
      check(!db.prepare(`SELECT 1 FROM sessions c LEFT JOIN sessions p ON p.sessionId=c.parentSessionId
        WHERE c.state='child' AND (p.sessionId IS NULL OR c.chatId<>p.chatId OR c.generation<>p.generation OR p.state='child') LIMIT 1`).get());
      for (const entry of db.prepare('SELECT * FROM sessions ORDER BY rowid').iterate()) {
        const info = detail(JSON.parse(entry.data));
        check(validId(entry.chatId) && entry.sessionId === info.sessionId);
        if (entry.state === 'active') active[entry.chatId] = info;
      }
      const row = db.prepare('SELECT * FROM projection').get(); ({ prior, expected } = row);
      check(hash(projection()) === row.mapHash);
      if (db.prepare("SELECT 1 FROM sqlite_schema WHERE name='picks'").get()) for (const { chatId, data } of db.prepare('SELECT * FROM picks').all()) {
        let pick = null; try { pick = JSON.parse(data); } catch { /* no mode */ }
        if (['manual', 'plan', 'bypass', 'chat'].includes(pick?.mode) && Number.isSafeInteger(pick.n) && ['undefined', 'string'].includes(typeof pick.why) && !unsaved.has(chatId)) picks.set(chatId, pick);
      }
    } catch (e) { e.errcode ??= 11; throw e; }   // it contradicts itself: damaged, as one that SQLite refuses
    const actual = bytes && hash(bytes);
    if (actual === expected) return;
    let newer = [];
    if (bytes && actual !== prior) {
      let parsed = false;
      if (isUtf8(bytes)) { try { JSON.parse(bytes.toString('utf8')); parsed = true; } catch {} }
      if (parsed) newer = Object.entries(parseLegacy(db, bytes)).filter(([chat, { sessionId }]) => { const known = lookup(sessionId); check(!known || known.chatId === chat || known.state === 'retired' && chat.startsWith('goal:')); return !known; });
      else writeFileSync(file + '.damaged-' + randomUUID(), bytes, { flag: 'wx', mode: 0o600, flush: true });
    }
    transact(() => { for (const [chat, info] of newer) { retired(chat); insert(chat, info, generation(chat), 'active'); } }, true);
    recovered = true;
    log('agent · restored the session map from the verified ownership index');
  }
  function close() { held = false; db?.close(); db = insertRow = findRow = pending = null; }
  function open() {
    held = false; failure = null;
    try {
      try { load(); } catch (e) {
        // A damaged index is built again from the map, and set aside only when the map is whole.
        if (!isDamaged(e) || !digest) throw e;
        drop();
        const scratch = new DatabaseSync(':memory:'); try { parseLegacy(scratch, readFileSync(file)); } finally { scratch.close(); }
        setAside(database, log, undefined, undefined, 'again');
        load();
      }
      told = false;
    } catch (e) { block(e); }
  }
  open();

  function lookup(sessionId) {
    findRow ??= db.prepare('SELECT * FROM sessions WHERE sessionId=?');
    return findRow.get(sessionId);
  }
  function owned(chat) {
    ready();
    return db.prepare('SELECT sessionId FROM sessions WHERE chatId=? ORDER BY generation,rowid').all(chat).map(r => r.sessionId);
  }
  function retired(chat) { db.prepare("UPDATE sessions SET state='retired' WHERE chatId=? AND state IN ('active','creating')").run(chat); }
  function generation(chat) { return db.prepare('SELECT coalesce(max(generation),0)+1 AS n FROM sessions WHERE chatId=?').get(chat).n; }
  function retire(chat, sessionId) {
    ready();
    if (sessionId && active[chat]?.sessionId !== sessionId) return false;
    if (!active[chat] && !db.prepare("SELECT 1 FROM sessions WHERE chatId=? AND state='creating'").get(chat)) return false;
    const given = active[chat]?.sessionId;
    transact(() => {
      retired(chat);
      delete active[chat];
    }, !!active[chat]);
    if (given) onGivenUp(given);
    return true;
  }
  return {
    active, picks, ready, owned, retire,
    close() { if (unsaved.size) { try { ready(); } catch { /* still no room */ } } close(); },
    keep(chat, pick) { check(validId(chat)); picks.set(chat, pick); unsaved.add(chat); ready(); },
    health() {
      if (held || !failure && db) { try { ready(); } catch { /* ready recorded the error */ } }
      return { ok: !failure, recovered, code: failure?.code ?? null, message: failure?.message ?? null };
    },
    owner(id) { ready(); return lookup(id)?.chatId ?? null; },
    /** `helpers`: also of a helper of that chat. */
    currentOwner(id, helpers = false) {
      const entry = !failure && db && id && lookup(id);
      return entry?.state === 'active' || (helpers && entry?.state === 'child') ? entry.chatId : null;
    },
    inventory() {
      ready();
      return db.prepare('SELECT * FROM sessions ORDER BY chatId,generation,rowid').all().map(({ data, ...entry }) =>
        ({ ...entry, cwd: JSON.parse(data).cwd ?? null }));
    },
    // The gateway takes our id for a new session. After a crash the same reservation is claimed again.
    reserve(chat, cwd, vision) {
      ready();
      check(validId(chat) && !active[chat]);
      const pending = db.prepare("SELECT * FROM sessions WHERE chatId=? AND state='creating'").get(chat);
      if (pending) {
        const previous = JSON.parse(pending.data);
        if (previous.cwd === cwd && previous.vision === vision) return { ...previous, resumed: true };
        retire(chat);
      }
      const info = detail({ sessionId: (chat.startsWith('task:') ? 'session-task-' : chat.startsWith('goal:') ? 'session-goal-' : 'session-') + randomUUID(), cwd, vision, createdAt: new Date().toISOString() });
      transact(() => insert(chat, info, generation(chat), 'creating'));
      return info;
    },
    activate(chat, reservation, id) {
      ready();
      const intent = lookup(reservation.sessionId);
      check(intent?.state === 'creating' && intent.chatId === chat && validSessionId(id));
      if (id !== intent.sessionId && lookup(id)) throw recoveryError();
      const info = detail({ ...JSON.parse(intent.data), sessionId: id, blank: true });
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
      }, Object.keys(patch).some(key => !['commands', 'ended'].includes(key)));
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
    /** A finished goal's session goes to its chat, so that deleting the chat deletes it too. */
    give(from, to) {
      ready(); check(validId(to));
      if (owned(from).length) transact(() => { db.prepare("UPDATE sessions SET chatId=?,state=CASE state WHEN 'child' THEN state ELSE 'retired' END WHERE chatId=?").run(to, from); delete active[from]; }, !!active[from]);
    },
    /** All sessions of a chat, or (`part`) ended goals of a chat that goes on. A session goes together with its helpers (ON DELETE CASCADE). */
    release(chat, ids, part = false) {
      const present = new Set(owned(chat));
      const expected = new Set(ids), given = active[chat]?.sessionId;
      if ([...expected].some(id => !present.has(id)) || (part ? expected.has(given) : expected.size < present.size && (given || !expected.size))) return false;
      if (expected.size) transact(() => {
        for (const id of expected) db.prepare('DELETE FROM sessions WHERE sessionId=?').run(id);
        if (!part) delete active[chat];
      }, !part && !!active[chat]);
      if (given && !part) onGivenUp(given);
      if (!part && picks.delete(chat)) unsaved.add(chat);   // written with the next call
      return true;
    },
  };
}
