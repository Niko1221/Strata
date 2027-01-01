/** The active marker is the commit point. Until its replacement is synced,
 * the source is authoritative. An interrupted copy is never merged into it. */
import { isUtf8 } from 'node:buffer';
import { DatabaseSync } from 'node:sqlite';
import { closeSync, existsSync, lstatSync, mkdirSync, openSync, readFileSync, readdirSync, renameSync, rmdirSync, rmSync, statfsSync, unlinkSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { ChatStoreError, createChatStore, mergeMessageDelta, realIo, syncDirectory, validChatId } from './chat-store.mjs';
import { createSqlChats, digest, readEnvelope, schema, transaction } from './chat-sql.mjs';
import { makePrivateDir } from './private-file.mjs';
import { setAside, untilWritable } from './atomic-file.mjs';
import { isDamaged } from './agent/request-receipts.mjs';
import { visible } from './chat-search.mjs';

const guard = 'This Strata profile uses versioned chat storage. Use the supported rollback tool.\n';
const versionName = /^(.+)\.(rev\d+|rejected-\d+-\d+)\.json$/;
/** The streaming checkpoint of a chat (#7435) lies beside it as <id>.delta.json. It is a part of that chat, never a chat called "<id>.delta". */
const DELTA = '.delta.json';
const chatIdOf = name => (name.endsWith('.json') && !name.endsWith(DELTA) && validChatId(name.slice(0, -5)) ? name.slice(0, -5) : null);
const legacyCopyMarker = paths => join(paths.home, 'legacy-copy');
const legacyBackup = paths => paths.legacy + '.migration-backup';
const unsafe = () => new ChatStoreError('The chat storage layout changed unexpectedly. Keep the profile intact for recovery.', 409, 'storage-layout');
function file(path) {
  const stat = lstatSync(path);
  if (!stat.isFile()) throw unsafe();
  return stat;
}
function files(dir) {
  if (!existsSync(dir)) return [];
  if (!lstatSync(dir).isDirectory()) throw unsafe();
  return readdirSync(dir);
}
function marker(path) {
  if (!existsSync(path)) return '';
  if (file(path).size > 64) throw unsafe();
  const value = readFileSync(path, 'utf8').trim();
  if (!['sqlite', 'rollback'].includes(value)) throw unsafe();
  return value;
}
async function publish(path, text, tmp = path + '.new') {
  rmSync(tmp, { force: true });
  await realIo.writeFile(tmp, text);
  renameSync(tmp, path);
  await syncDirectory(dirname(path));
}
function freshFile(path) {
  closeSync(openSync(path, 'wx', 0o600));
}

export function lockProfile(home) {
  const path = join(home, 'owner.sqlite');
  try { freshFile(path); } catch (e) { if (e.code !== 'EEXIST') throw e; file(path); }
  untilWritable(path);
  const owner = new DatabaseSync(path);
  try { owner.exec('BEGIN EXCLUSIVE'); }
  catch (e) {
    owner.close();
    if ([5, 6].includes(e.errcode & 255)) {
      throw new ChatStoreError('Another Strata host is using this profile.', 409, 'chat-busy');
    }
    throw e;
  }
  return owner;
}

export function openDatabase(path, fresh = false) {
  if (fresh) freshFile(path);
  else if (!existsSync(path) || !file(path).size) throw unsafe();
  untilWritable(path);
  const db = new DatabaseSync(path);
  try {
    if (!fresh && (db.prepare('PRAGMA application_id').get().application_id !== 1398035009 ||
        db.prepare('PRAGMA user_version').get().user_version !== 1)) {
      throw new ChatStoreError('This library requires a different version of Strata.', 409, 'newer-format');
    }
    db.exec('PRAGMA foreign_keys=ON; PRAGMA synchronous=FULL; PRAGMA secure_delete=ON; PRAGMA trusted_schema=OFF;');
    if (fresh) db.exec(schema);
    else db.exec('PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=1000; PRAGMA journal_size_limit=8388608; PRAGMA wal_checkpoint(TRUNCATE);');
    return db;
  } catch (e) { db.close(); throw e; }
}

/** Row after row by its number, because one damaged page ends every longer read. Such a page takes the numbers of its rows with it. */
function copyRows(from, to, table) {
  let read, insert;
  try { read = from.prepare(`SELECT rowid AS n,* FROM ${table} NOT INDEXED WHERE rowid>? ORDER BY rowid LIMIT 1`); } catch { return; }
  for (let at = 0, failed = 0; failed < 100_000;) {
    let found;
    try { found = read.get(at); } catch { at++; failed++; continue; }
    if (!found) return;
    const { n, ...row } = found, values = Object.values(row);
    (insert ??= to.prepare(`INSERT OR IGNORE INTO ${table} VALUES(${values.map(() => '?')})`)).run(...values);
    at = Math.max(at + 1, n); failed = 0;
  }
}
const mendedOf = paths => paths.database + '.new';
/** The new library takes the name. The log of the damaged one must not be played into it. */
function takeMended(paths) {
  for (const suffix of ['-wal', '-shm']) rmSync(paths.database + suffix, { force: true });
  renameSync(mendedOf(paths), paths.database);
}
/**
 * One damaged page would keep some chats, or the whole library, closed for ever. What can still be read goes into a new library, and only when that is
 * complete the damaged one is set aside. A chat that lost messages keeps the others; one that lost its row gets a name from its first message.
 * When no chat can be read nothing changes. `old` is closed in any case.
 */
export function mendLibrary(paths, old = new DatabaseSync(paths.database)) {
  let db;
  try {
    ensureSpace(paths.home, file(paths.database).size);
    rmSync(mendedOf(paths), { force: true });
    db = openDatabase(mendedOf(paths), true);
    old.exec('PRAGMA writable_schema=ON');   // else a file that was cut off is refused as a whole
    transaction(db, () => {
      for (const table of ['chats', 'messages', 'filters', 'versions', 'deleted']) copyRows(old, db, table);
      const chats = createSqlChats(db);
      for (const { id } of db.prepare('SELECT id FROM chats UNION SELECT id FROM messages').all()) {
        try { if (readEnvelope(db, id)) continue; } catch { /* a part of it is gone */ }
        const row = db.prepare('SELECT rev,saved,meta FROM chats WHERE id=?').get(id), messages = [];
        for (const { body } of db.prepare('SELECT body FROM messages WHERE id=? ORDER BY seq').all(id)) try { messages.push(JSON.parse(body)); } catch { /* damaged */ }
        db.prepare('DELETE FROM messages WHERE id=?').run(id);
        const now = new Date().toISOString();
        let meta = { title: visible(messages[0]).trim().slice(0, 60), createdAt: messages[0]?.at ?? now, updatedAt: messages.at(-1)?.at ?? now };
        try { meta = JSON.parse(row.meta); } catch { /* its row is gone */ }
        chats.write({ meta: { ...meta, id, messages: [] }, from: 0, messages }, (row?.rev ?? 0) + 1, row?.saved ?? now);   // another revision: a page that still has all of it does not save parts over this
      }
      db.exec('DELETE FROM filters WHERE id NOT IN (SELECT id FROM chats)');
      if (!db.prepare('SELECT 1 FROM chats LIMIT 1').get()) throw Object.assign(new Error('No chat can be read.'), { errcode: 11 });
    });
  } catch (e) { db?.close(); rmSync(mendedOf(paths), { force: true }); throw e; } finally { old.close(); }
  db.close();
  setAside(paths.database, undefined, undefined, undefined, 'part');
  takeMended(paths);
  return openDatabase(paths.database);
}

function capacity(home, bytes) {
  const { bavail, bsize } = statfsSync(home);
  const availableBytes = bavail * bsize;
  const estimatedCopyBytes = Math.ceil(bytes * 1.25) + 8 * 1024 * 1024;
  return { availableBytes, estimatedCopyBytes, enoughSpace: availableBytes >= estimatedCopyBytes };
}

function ensureSpace(home, bytes) {
  if (!capacity(home, bytes).enoughSpace) {
    throw new ChatStoreError('Free space for a verified copy of your chats, then reopen Strata. The original is intact.', 507, 'disk-full');
  }
}

function records(root) {
  const rows = [];
  for (const name of files(root)) {
    const id = chatIdOf(name);
    if (id) rows.push({ name, id, delta: existsSync(join(root, id + DELTA)) ? id + DELTA : null });
  }
  for (const id of files(join(root, '.deleted'))) {
    if (validChatId(id)) rows.push({ name: join('.deleted', id), id, deleted: true });
  }
  for (const name of files(join(root, 'conflicts'))) {
    const parts = versionName.exec(name);
    if (parts && validChatId(parts[1])) rows.push({ name: join('conflicts', name), id: parts[1], token: parts[2] });
  }
  return rows;
}

function parseEnvelope(bytes, id) {
  if (!isUtf8(bytes)) return null;
  let data;
  try { data = JSON.parse(bytes.toString('utf8')); } catch { return null; }
  if (data?.v > 1) return { newer: true };
  if (data?.v !== 1 || data.session?.id !== id || !Array.isArray(data.session.messages) ||
      !Number.isSafeInteger(data.rev ?? 1) || (data.rev ?? 1) < 1) return null;
  return { rev: data.rev ?? 1, savedAt: typeof data.savedAt === 'string' ? data.savedAt : '', session: data.session };
}

export function exceptions(root) {
  const newer = [], damaged = [];
  for (const name of files(root)) {
    const id = chatIdOf(name);
    if (!id) continue;
    const path = join(root, name);
    file(path);
    const data = parseEnvelope(readFileSync(path), id);
    if (data?.newer) newer.push(id);
    else if (!data) damaged.push(id);
    else throw unsafe(); // never silently merge a late write from a different host
  }
  return { newer, damaged };
}

function clearRollback(paths, discardStage = false) {
  // No recursive deletion. These directories are private to the converter,
  // but a stray user file must survive even a failed rollback.
  if (!existsSync(paths.rollback)) return;
  const root = join(paths.rollback, 'chats');
  if (discardStage) {
    for (const { name } of records(root)) {
      const path = join(root, name);
      file(path);
      unlinkSync(path);
    }
  }
  // A checkpoint that belongs to no chat, or cannot be read, goes to the folder where such files stay.
  for (const name of files(root)) if (name.endsWith(DELTA) && !existsSync(join(paths.root, name))) renameSync(join(root, name), join(paths.root, name));
  for (const dir of [join(root, '.deleted'), join(root, 'conflicts'), root, paths.rollback]) {
    if (existsSync(dir)) rmdirSync(dir);
  }
}

function copyIntoSql(paths, root, progress) {
  // The legacy reader handles interrupted renames and divergent temporary
  // snapshots. Do this under the lock, and only if a temp actually exists.
  if (files(root).some(name => /\.json\.tmp-\d+-\d+$/.test(name))) createChatStore({ dir: dirname(root), upgradeIndex: false });   // nothing of it may still be writing when the folder is moved
  const rows = records(root).sort((a, b) => Number(!!b.token) - Number(!!a.token));
  const total = rows.filter(row => !row.deleted && !row.token).length;
  let done = 0;
  progress({ phase: 'copy', done, total });
  ensureSpace(paths.home, rows.reduce((total, row) => total + file(join(root, row.name)).size + (row.delta ? file(join(root, row.delta)).size : 0), rows.length * 4096));
  const db = openDatabase(paths.database, true);
  try {
    const chats = createSqlChats(db);
    const remember = db.prepare('INSERT INTO migrated VALUES(?,?)');
    const remove = db.prepare('INSERT INTO deleted VALUES(?)');
    transaction(db, () => {
      for (const [index, row] of rows.entries()) {
        const { name, id, deleted, token, delta } = row;
        if (index && index % 32 === 0) progress({ phase: 'copy', done, total });
        const bytes = readFileSync(join(root, name));
        if (deleted) {
          if (bytes.length) throw unsafe();
          remove.run(id);
        }
        else if (token) chats.addVersion(id, token, bytes);
        else {
          done++;
          let data = parseEnvelope(bytes, id);
          if (data && !data.newer && delta) {
            // The last words of a reply that was still being written when Strata ended. Both files stay as they are until the library is in use.
            const deltaBytes = readFileSync(join(root, delta));
            const { text, state } = mergeMessageDelta(bytes.toString('utf8'), deltaBytes.toString('utf8'));
            if (state === 'merged') data = parseEnvelope(Buffer.from(text), id) ?? data;
            if (state !== 'unreadable') remember.run(delta, digest(deltaBytes));
          }
          if (!data || data.newer) {
            if (root === join(paths.rollback, 'chats')) throw unsafe();
            continue;
          }
          const { session, rev, savedAt } = data;
          chats.write({ meta: { ...session, messages: [] }, from: 0, messages: session.messages }, rev, savedAt);
          const check = readEnvelope(db, id);
          if (check.rev !== rev || check.savedAt !== savedAt || JSON.stringify(check.session) !== JSON.stringify(session)) throw unsafe();
        }
        remember.run(name, digest(bytes));
        if (!index) progress({ phase: 'copy', done, total });
      }
      // A file that survived a failed legacy unlink remains authoritative.
      db.exec('DELETE FROM deleted WHERE id IN (SELECT id FROM chats)');
      db.exec('DELETE FROM versions WHERE id COLLATE NOCASE IN (SELECT id FROM deleted)');
    });
    if (db.prepare('PRAGMA quick_check').get().quick_check !== 'ok') throw unsafe();
    // The tables were made with auto_vacuum=INCREMENTAL: a database without it could never give space back.
    if (db.prepare('PRAGMA auto_vacuum').get().auto_vacuum !== 2) throw unsafe();
    progress({ phase: 'verified', done, total });
  } finally { db.close(); }
}

function retireSql(paths) {
  for (const suffix of ['-shm', '-wal', '-journal', '']) rmSync(paths.database + suffix, { force: true });
}

async function retireJson(db, root) {
  // Only release copies known to have been verified, including on restart
  // between publication and cleanup. Leave unrecognized files in place.
  for (const { name, digest: expected } of db.prepare('SELECT * FROM migrated').iterate()) {
    if (!/^(?:(?:conflicts|\.deleted)[\\/])?[a-zA-Z0-9][a-zA-Z0-9._-]*$/.test(name)) throw unsafe();
    const path = join(root, name);
    if (!existsSync(path)) continue;
    file(path);
    if (digest(readFileSync(path)) !== expected) throw unsafe();
    unlinkSync(path);
  }
  rmSync(join(root, 'index.json'), { force: true });
  for (const dir of ['.deleted', 'conflicts', '']) if (existsSync(join(root, dir))) await syncDirectory(join(root, dir));
  db.exec('DELETE FROM migrated');
}

/** Only the copy in history may be rebuilt before publication. Afterwards, remove
 * old files one at a time, checking their bytes against that durable copy first. */
async function transferLegacyTree(source, target, retire = false) {
  const names = files(source);
  if (!retire) mkdirSync(target, { recursive: true, mode: 0o700 });
  files(target);    // reject symlinks and junctions before writing any children
  for (const name of names) {
    const from = join(source, name), to = join(target, name);
    if (lstatSync(from).isDirectory()) {
      await transferLegacyTree(from, to, retire);
      continue;
    }
    file(from);
    const bytes = readFileSync(from);
    if (!retire) {
      if (existsSync(to)) { file(to); unlinkSync(to); }
      await realIo.writeFile(to, bytes);
    }
    file(to);
    if (!bytes.equals(readFileSync(to))) throw unsafe();
    if (retire) unlinkSync(from);
  }
  if (retire) {
    rmdirSync(source);
    await syncDirectory(dirname(source));
  } else {
    if (files(target).length !== names.length) throw unsafe();
    await syncDirectory(target);
  }
}

async function finishLegacyCopy(paths) {
  const copyMarker = legacyCopyMarker(paths);
  if (!existsSync(copyMarker)) return;
  const backup = legacyBackup(paths);
  if (existsSync(backup)) await transferLegacyTree(backup, paths.root, true);
  unlinkSync(copyMarker);
  await syncDirectory(paths.home);
}

async function exportJson(db, paths, progress) {
  const root = join(paths.rollback, 'chats');
  const ids = db.prepare('SELECT id FROM chats').all();
  const bytes = db.prepare('SELECT coalesce(sum(bytes),0) AS size FROM chats').get().size +
    db.prepare('SELECT coalesce(sum(length(envelope)),0) AS size FROM versions').get().size;
  ensureSpace(paths.home, bytes + 4096 * ids.length);
  for (const name of ['conflicts', '.deleted']) mkdirSync(join(root, name), { recursive: true, mode: 0o700 });
  async function copy(name, data) {
    const path = join(root, name);
    await realIo.writeFile(path, data);
    if (digest(data) !== digest(readFileSync(path))) throw unsafe();
  }
  for (const [index, { id }] of ids.entries()) {
    if (!validChatId(id)) throw unsafe();
    if (index % 32 === 0) progress({ phase: 'export', done: index, total: ids.length });
    await copy(id + '.json', JSON.stringify(readEnvelope(db, id)));
  }
  for (const { id, token, envelope } of db.prepare('SELECT * FROM versions').iterate()) {
    const name = id + '.' + token + '.json';
    if (!validChatId(id) || versionName.exec(name)?.[2] !== token) throw unsafe();
    await copy(join('conflicts', name), envelope);
  }
  for (const { id } of db.prepare('SELECT id FROM deleted').iterate()) {
    if (!validChatId(id)) throw unsafe();
    await copy(join('.deleted', id), '');
  }
  for (const dir of ['conflicts', '.deleted', '']) await syncDirectory(join(root, dir));
  await syncDirectory(paths.rollback);
  await syncDirectory(paths.home);
  progress({ phase: 'verified', done: ids.length, total: ids.length });
}

export async function activate(paths, target, progress) {
  const pending = join(paths.home, 'copying');
  if (!existsSync(paths.database) && !existsSync(paths.rollback) && existsSync(mendedOf(paths))) takeMended(paths);   // the app ended between the two names
  // The marker says which of two places counts. When no copy was under way only one of them is there, so a damaged marker is written again.
  if (existsSync(paths.mode) && !existsSync(pending) && existsSync(paths.database) !== existsSync(paths.rollback)) try { marker(paths.mode); }
    catch { untilWritable(paths.mode); file(paths.mode); await publish(paths.mode, existsSync(paths.database) ? 'sqlite' : 'rollback'); }
  let active = marker(paths.mode);
  const stage = marker(pending);
  const legacyCopy = marker(legacyCopyMarker(paths));
  const backup = legacyBackup(paths);
  const hasBackup = legacyCopy && existsSync(backup);
  if (legacyCopy && (legacyCopy !== 'sqlite' || stage !== 'sqlite' || active === 'rollback')) throw unsafe();
  if (hasBackup && !lstatSync(backup).isDirectory()) throw unsafe();
  if (target && !['sqlite', 'rollback'].includes(target)) throw unsafe();
  if (active && (!existsSync(paths.root) || !lstatSync(paths.root).isDirectory())) throw unsafe();
  if (active === 'rollback' && !existsSync(join(paths.rollback, 'chats'))) throw unsafe();
  if (!active && !stage && (existsSync(paths.database) || existsSync(paths.root) || existsSync(paths.rollback))) throw unsafe();
  if (!active && stage && (stage !== 'sqlite' || (!existsSync(paths.root) && !existsSync(paths.legacy) && !hasBackup))) throw unsafe();
  if (!active && stage && !existsSync(paths.root) && !hasBackup && !lstatSync(paths.legacy).isDirectory()) throw unsafe();
  if (existsSync(paths.legacy) && !lstatSync(paths.legacy).isDirectory()) {
    if (file(paths.legacy).size !== guard.length || readFileSync(paths.legacy, 'utf8') !== guard) {
      if (!active || stage) throw unsafe();
      await publish(paths.legacy, guard, join(paths.home, 'guard.new'));
    }
  } else if (active || existsSync(paths.legacy) && (existsSync(paths.root) || hasBackup)) throw unsafe();

  if (stage) {
    if (stage === active) {
      // The switch was published. Finish retiring the verified source.
      if (active === 'sqlite') {
        const db = openDatabase(paths.database);
        try {
          await finishLegacyCopy(paths);
          await retireJson(db, existsSync(paths.rollback) ? join(paths.rollback, 'chats') : paths.root);
        }
        finally { db.close(); }
      } else retireSql(paths);
    } else if (stage === 'sqlite') retireSql(paths);
    if (active === 'sqlite') clearRollback(paths, stage === 'rollback');
    await syncDirectory(paths.home);
    if (active) {
      unlinkSync(pending);
      await syncDirectory(paths.home);
    }
  }

  if (!active || active === 'rollback' && target === 'sqlite') {
    if (existsSync(paths.database) || (!active && existsSync(paths.rollback))) throw unsafe();
    const source = active ? join(paths.rollback, 'chats') : hasBackup ? backup : existsSync(paths.root) ? paths.root : paths.legacy;
    mkdirSync(source, { recursive: true, mode: 0o700 });
    makePrivateDir(source);
    await publish(pending, 'sqlite');
    copyIntoSql(paths, source, progress);
    await syncDirectory(paths.home);
    let copyFromBackup = source === backup;
    if (source === paths.legacy) {
      try { renameSync(source, paths.root); }
      catch (error) {
        if (process.platform !== 'win32' || !['EPERM', 'EACCES'].includes(error.code)) throw error;
        if (existsSync(backup)) throw unsafe();
        // Keep the original in its current private parent if Windows refuses a
        // directory move into the protected history folder.
        await publish(legacyCopyMarker(paths), 'sqlite');
        renameSync(source, backup);
        copyFromBackup = true;
      }
      await syncDirectory(paths.home);
      await syncDirectory(dirname(source));
    }
    if (!existsSync(paths.legacy)) await publish(paths.legacy, guard, join(paths.home, 'guard.new'));
    if (copyFromBackup) {
      await transferLegacyTree(backup, paths.root);
      await syncDirectory(paths.home);
    }
    await publish(paths.mode, 'sqlite');
    progress({ phase: 'published', storage: 'sqlite' });
    const db = openDatabase(paths.database);
    try {
      await finishLegacyCopy(paths);
      await retireJson(db, active ? source : paths.root);
    } finally { db.close(); }
    if (active) clearRollback(paths);
    await syncDirectory(paths.home);
    unlinkSync(pending);
    await syncDirectory(paths.home);
    active = 'sqlite';
  }

  if (active === 'sqlite' && target === 'rollback') {
    if (existsSync(paths.rollback)) throw unsafe();
    const db = openDatabase(paths.database);
    try {
      await publish(pending, 'rollback');
      await exportJson(db, paths, progress);
      await publish(paths.mode, 'rollback');
      progress({ phase: 'published', storage: 'rollback' });
    } finally { db.close(); }
    retireSql(paths);
    await syncDirectory(paths.home);
    unlinkSync(pending);
    await syncDirectory(paths.home);
    active = 'rollback';
  }

  if (active === 'rollback') return { legacy: createChatStore({ dir: paths.rollback }) };
  let db;
  try { db = openDatabase(paths.database); } catch (e) { if (!isDamaged(e)) throw e; db = mendLibrary(paths); }
  return { db, sql: createSqlChats(db) };
}

/** Offline diagnostic for the CLI. Never run v1 recovery, publish a marker or
 * emit private chat identifiers, titles or text during inspection. */
export function inspectLibrary(paths) {
  const active = marker(paths.mode);
  const pending = marker(join(paths.home, 'copying'));
  const storage = active || 'legacy';
  if (!active && !existsSync(paths.legacy) && !existsSync(paths.root)) throw unsafe();
  const owner = existsSync(join(paths.home, 'owner.sqlite')) ? lockProfile(paths.home) : null;
  try {
    const report = { storage, pending: pending || null, conversations: 0, messages: 0, versions: 0, deleted: 0, damaged: 0, newer: 0 };
    if (active) {
      if (!existsSync(paths.root)) throw unsafe();
      if (!pending) {
        const excluded = exceptions(paths.root);
        report.damaged += excluded.damaged.length;
        report.newer += excluded.newer.length;
      }
    }
    let bytes = 0;
    if (storage === 'sqlite') {
      report.databaseBytes = file(paths.database).size;
      const db = new DatabaseSync(paths.database, { readOnly: true });
      try {
        if (db.prepare('PRAGMA application_id').get().application_id !== 1398035009 ||
            db.prepare('PRAGMA user_version').get().user_version !== 1) throw unsafe();
        report.quickCheck = db.prepare('PRAGMA quick_check').get().quick_check;
        if (report.quickCheck !== 'ok') throw unsafe();
        report.reusableBytes = db.prepare('PRAGMA page_size').get().page_size * db.prepare('PRAGMA freelist_count').get().freelist_count;
        const row = db.prepare('SELECT count(*) AS conversations, coalesce(sum(count),0) AS messages, coalesce(sum(bytes),0) AS bytes FROM chats').get();
        report.conversations = row.conversations;
        report.messages = row.messages;
        report.versions = db.prepare('SELECT count(*) AS n FROM versions').get().n;
        report.deleted = db.prepare('SELECT count(*) AS n FROM deleted').get().n;
        bytes = row.bytes + 4096 * row.conversations + db.prepare('SELECT coalesce(sum(length(envelope)),0) AS size FROM versions').get().size;
      } finally { db.close(); }
    } else {
      const backup = legacyBackup(paths);
      const root = active ? join(paths.rollback, 'chats') :
        marker(legacyCopyMarker(paths)) === 'sqlite' && existsSync(backup) ? backup : existsSync(paths.root) ? paths.root : paths.legacy;
      if (!existsSync(root)) throw unsafe();
      for (const { id, name, deleted, token } of records(root)) {
        const path = join(root, name);
        bytes += file(path).size + 4096;
        if (deleted) report.deleted++;
        else if (token) report.versions++;
        else {
          const data = parseEnvelope(readFileSync(path), id);
          if (!data) report.damaged++;
          else if (data.newer) report.newer++;
          else { report.conversations++; report.messages += data.session.messages.length; }
        }
      }
    }
    return { ...report, nextStorage: storage === 'sqlite' ? 'rollback' : 'sqlite', ...capacity(dirname(paths.legacy), bytes) };
  } finally { owner?.close(); }
}
