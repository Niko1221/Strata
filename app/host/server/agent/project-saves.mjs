/**
 * Saved versions of a project folder, without git: one SQLite file per folder, never in the project.
 *  - now:   the last look. who changed it last: 'agent' (a file tool), 'command', 'check', 'restore', 'person' (all else). phash = the last text of the person: going back never goes behind it. pat, wat, cmd = `seq` when the person, the goal, a command or check changed it.
 *  - file:  the files of a version. A hash with '?' in front: without bytes, never written or removed.
 *  - seen:  the journal: each text that a look or a file tool saw or a going back took ('back'). maybe = perhaps the person's.
 *  - meta:  op = a going back, stored before the first file moves. undo = the rows of `now` before it. out = folders that are left out.
 * Beside it <file>.keys, only while the app works on something of its own: files with keys as the person left them (holdSecrets).
 */
import { createHash, randomBytes } from 'node:crypto';
import { chmodSync, closeSync, existsSync, fchmodSync, fsyncSync, lstatSync, mkdirSync, openSync, readFileSync, readdirSync, realpathSync, renameSync, rmdirSync, statSync, statfsSync, unlinkSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { basename, dirname, isAbsolute, join, parse, relative, resolve, sep } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import zlib from 'node:zlib';
import { diffText, keyed } from './text-diff.mjs';

// maxFolder to maxFiles: what is not in the store yet. maxSeen: the journal. maxRan: what one look adds to it, no file above BIG of a command
const LIMITS = { maxFile: 20e6, maxFolder: 100e6, maxFolderFiles: 20_000, maxBytes: 2e9, maxFiles: 50_000, reserve: 500e6, patience: 2500, maxSeen: 500e6, maxRan: 100e6 }, BIG = 5e6;
const NEVER = /^(?:\.(?:git|hg|svn|strata|timeskip|pytest_cache|mypy_cache|gradle|m2|terraform|next|nuxt|turbo|cache)|node_modules|bower_components|__pycache__|Pods|DerivedData)$/, VENV = /^\.?venv$/;
const OUTPUT = /(?:^|\/)(?:dist|build|out|bin|obj|target|coverage|logs)\//i;  // too big it is left out as a whole, and in lists it comes last
const pathOrder = (a, b) => OUTPUT.test(a) - OUTPUT.test(b) || (a < b ? -1 : 1);
const OURS = /^\.strata-[0-9a-f]{8}-\d+\.(?:new|old)$/;
const taken = e => ['EPERM', 'EACCES', 'EBUSY'].includes(e.code), gone = e => ['ENOENT', 'ENOTDIR'].includes(e.code);
const BEAT = 3000, YOUNG = 2000;  // two writes in one clock tick have equal stamps
const MAY = { throwIfNoEntry: false }, NEW = { who: 'start', pat: 0, wat: 0, cmd: 0, phash: null };
const sha = b => createHash('sha256').update(b).digest('hex'), mark = (why, s) => `?${why}:${s.size}:${s.mtimeMs}`;
const real = h => !!h && h !== 'dir' && h[0] !== '?', why = h => h.slice(1).split(':')[0];
const sleep = ms => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);
const PLACE = ['folder', 'big', 'many', 'locked', 'name', 'link', 'secret'], gb = n => `${(n / 1e9).toFixed(1)} GB`, most = d => `, most of them in ${d.folders.join(', ')}`;
const WORDS = {
  NO_PROJECT: d => `This folder ${d.why}. Choose the folder of one project.`, FOLDER: d => `The project folder cannot be opened (${d.reason}).`,
  TOO_MANY: d => `This folder has more than ${d.max} files${most(d)}.`, TOO_BIG: d => `This folder has ${gb(d.bytes)} of files${most(d)}.`,
  DISK: d => `The disk is almost full${d.need ? `: ${gb(d.need)} must be free, ${gb(d.free)} are` : ''}.`, DAMAGED: d => `The saved copy of ${d.path ?? 'a file'} is damaged.`,
  NO_VERSION: d => (d.n === -1 ? 'There is nothing to undo.' : `Version ${d.n} is not kept any more.`), BUSY: () => 'A command still runs in this folder.', OPEN: d => `Another program holds ${d.locked.join(', ')}: the last going back is not finished.`,
  NO_TEXT: () => 'This text is not kept any more.', WAY: d => `Something else stands where ${d.path} was.`, UNSAVED: d => `${d.path} as it is now cannot be saved, so it is not replaced.`,
  IN_USE: () => 'Another Strata window works in this folder.', EBUSY: () => 'Another program holds the saved versions of this folder.', CLOSED: () => 'The saved versions of this folder are closed.', INSIDE: () => 'The side folder lies inside the project.', NEWER: () => 'The saved versions of this folder were written by a newer Strata.',
};
export const fail = (code, data = {}) => Object.assign(new Error(WORDS[code]?.(data) ?? code), { code, data });
/** The end of the path may not exist yet. */
const spelled = p => { p = resolve(p); for (let d = p; ; d = dirname(d)) try { return join(realpathSync.native(d), relative(d, p)); } catch { if (d === dirname(d)) return p; } };
const inside = (root, p) => { const r = relative(root, p); return !isAbsolute(r) && r.split(sep)[0] !== '..'; };  // another disk: absolute
function noProject(root, store, home = homedir()) {
  home = spelled(home);
  return root === parse(root).root ? 'is a whole drive' : root === home ? 'is your home folder' : inside(root, home) ? 'holds the home folders of this PC' : inside(root, spelled(dirname(store))) ? 'holds the data of Strata' : null;
}
const wrote = s => Math.max(s.mtimeMs, s.ctimeMs), stamp = s => (s ? `${s.size}:${s.mtimeMs}:${s.ctimeMs}` : '');
const below = (list, path) => list.some(d => d === './' || path.startsWith(d));
const above = p => { const list = []; while ((p = dirname(p)) !== '.') list.push(p); return list; };
/** Not rmSync: Node 24.12 on Windows does nothing for a path outside ASCII. */
const remove = p => { try { unlinkSync(p); } catch (e) { if (!gone(e)) throw e; } };
const OF = 'n IN (SELECT n FROM version) AND path=?';  // with a number the index is used

export function kept(numbers, pinned = [], over = []) {
  const s = numbers.toSorted((a, b) => a - b);
  return new Set([...s.filter(n => n < -1000).slice(0, 5), ...s.filter(n => n >= -1 && n < 2), ...s.filter(n => n > 0 && !over.includes(n)).slice(-3), ...pinned]);
}

export class Saves {
  #q = {};
  constructor(file, root, options = {}) {
    Object.assign(this, LIMITS, { step() {}, added: 0 }, options);
    this.root = realpathSync.native(resolve(root)); this.file = file; this.busy = new Map(); this.links = []; this.owed = new Map(); this.beside = { file: `${file}.keys`, folder: root, text: null };  // busy: open commands, id -> 'command' or 'person' (of his chat)
    const why = noProject(this.root, file, this.home); if (why) throw fail('NO_PROJECT', { why });
    mkdirSync(dirname(file), { recursive: true });
    try { this.#open(file); } catch (e) {
      try { this.db?.close(); } catch { /* not open */ }
      const code = e.errcode & 255; if (code === 5) throw fail('IN_USE');  // SQLITE_BUSY
      if (![11, 26].includes(code)) throw e;  // SQLITE_CORRUPT, SQLITE_NOTADB
      this.setAside = `${file}.damaged-${Date.now()}`; renameSync(file, this.setAside); this.#open(file);
    }
    try {
      this.cut = Number(this.#meta('open'));  // the host died in a command
      this.dirty = Number(this.#meta('alive')); this.#load(); this.torn = this.edits.size > 0; this.#meta('alive', String(Date.now()));
    } catch (e) { this.db.close(); throw e.errcode === 13 ? fail('DISK') : e; }  // left open, it would look like another window
    try { this.resumed = this.resume(); } catch (e) { this.resumed = { ok: false, code: e.code ?? 'ERROR', locked: [] }; }  // giveUp() stays possible
    if (existsSync(this.beside.file)) this.#secretsFound();
  }
  #open(file) {
    this.waited = 0; if (process.platform === 'win32' && existsSync(file)) try { this.#patient(() => closeSync(openSync(file, 'r+'))); } catch { throw fail('EBUSY'); }  // a scanner holds it: SQLite would open it for reading only
    this.db = new DatabaseSync(file, { timeout: 2000 });
    this.db.exec(`PRAGMA auto_vacuum=INCREMENTAL; PRAGMA trusted_schema=OFF; PRAGMA synchronous=FULL; PRAGMA locking_mode=EXCLUSIVE; PRAGMA journal_mode=TRUNCATE; BEGIN EXCLUSIVE; COMMIT;
      CREATE TABLE IF NOT EXISTS version(n INTEGER PRIMARY KEY, at INTEGER NOT NULL, seq INTEGER NOT NULL, note TEXT NOT NULL) STRICT;
      CREATE TABLE IF NOT EXISTS file(n INTEGER NOT NULL, path TEXT NOT NULL, hash TEXT NOT NULL, PRIMARY KEY(n, path)) STRICT, WITHOUT ROWID;
      CREATE TABLE IF NOT EXISTS blob(id INTEGER PRIMARY KEY, hash TEXT NOT NULL UNIQUE, packed INTEGER NOT NULL, bytes BLOB NOT NULL) STRICT;
      CREATE TABLE IF NOT EXISTS now(path TEXT PRIMARY KEY, size REAL, mtime REAL, ctime REAL, young INTEGER, hash TEXT, who TEXT, pat INTEGER, wat INTEGER, cmd INTEGER, phash TEXT) STRICT;
      CREATE TABLE IF NOT EXISTS seen(id INTEGER PRIMARY KEY, path TEXT NOT NULL, hash TEXT NOT NULL, at INTEGER NOT NULL, who TEXT NOT NULL, maybe INTEGER NOT NULL) STRICT;
      CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT) STRICT;`);
    const v = this.#pragma('user_version');
    if (v > 1) throw fail('NEWER');
    if (this.#pragma('quick_check') !== 'ok') throw Object.assign(new Error('damaged'), { errcode: 11 });
    if (!v) this.db.exec('PRAGMA user_version=1');
    for (const t of ['now', 'file']) if (!this.db.prepare(`PRAGMA table_info(${t})`).all().some(c => c.name === 'mode')) this.db.exec(`ALTER TABLE ${t} ADD COLUMN mode INTEGER`);
  }
  #pragma(name) { return this.db.prepare('PRAGMA ' + name).get()[name]; }
  #load() {
    this.now = new Map(); for (const r of this.#sql('SELECT * FROM now').iterate()) { if (this.dirty && r.mtime > this.dirty - 600_000) r.again = true; this.now.set(r.path, r); }  // a power cut can leave stamps without the bytes
    this.seq = this.#sql('SELECT max(m) m FROM (SELECT max(pat, wat, cmd) m FROM now UNION ALL SELECT seq FROM version)').get().m ?? 0;
    this.based = !!this.#sql('SELECT 1 FROM version LIMIT 1').get();
    this.out = new Set(this.#json('out')); this.edits = new Map(this.#json('edits')); this.had = null;
  }
  #sql(text) { return this.#q[text] ??= this.db.prepare(text); }
  #meta(k, v) {
    if (v === undefined) return this.#sql('SELECT v FROM meta WHERE k=?').get(k)?.v ?? null;
    if (v === null) this.#sql('DELETE FROM meta WHERE k=?').run(k); else this.#sql('INSERT OR REPLACE INTO meta VALUES(?,?)').run(k, v);
  }
  #json(k) { return JSON.parse(this.#meta(k) ?? '[]'); }
  #hold(k, x) { const v = x.length === 0 ? null : JSON.stringify(x); if (v !== this.#meta(k)) this.#meta(k, v); }
  #tx(work) {
    this.db.exec('BEGIN IMMEDIATE');
    try { const x = work(); this.step('before commit'); this.db.exec('COMMIT'); this.step('after commit'); return x; } catch (e) {
      if (this.db.isTransaction) this.db.exec('ROLLBACK'); this.#load();
      throw e.errcode === 13 ? fail('DISK') : e;  // SQLITE_FULL
    }
  }
  #full(path) { return this.root + sep + path; }  // join() is slow
  #rel(full) { return relative(this.root, full).split(sep).join('/'); }

  /** A venv is one that can be activated, and not a folder of which files are known. */
  #never(path) { const n = basename(path); return NEVER.test(n) || (VENV.test(n) && !this.#known(path) && ['Scripts', 'bin'].some(d => existsSync(this.#full(`${path}/${d}/activate`)))); }
  /** Every path with its stamps. shut = counts as unchanged. A folder with too much that is new goes to `out`, the deepest first: src/ stays when src/videos/ is too big. There only known files are looked at. `whole` = count anew. */
  #walk(whole) {
    const seen = [], shut = [], miss = (e, path) => !gone(e) && shut.push(path); this.links = []; if (whole) this.out = new Set();
    const leave = (base, at) => {
      for (const d of this.out) if (below([base], d)) this.out.delete(d);
      this.out.add(base); for (const x of seen.splice(at)) if (this.#known(x[0])) seen.push(x);
      return [0, 0];
    };
    const go = (rel, skip, inner) => {  // skip: only known files. inner: below output. Gives bytes and number of new files
      const base = rel && rel + '/', at = seen.length; let bytes = 0, files = 0, list, st;
      try { list = readdirSync(this.#full(rel), { withFileTypes: true }); } catch (e) { if (!rel) throw fail('FOLDER', { reason: e.code }); miss(e, base); return [0, 0]; }
      skip ||= this.out.has(base || './'); if (rel && !list.length) seen.push([base, 'dir']);
      for (const e of list) {
        const path = base + e.name; let is = e; if (skip && !this.#known(path)) continue;
        if (e.isSymbolicLink()) {
          try { is = lstatSync(this.#full(path)); } catch (x) { if (!miss(x, path)) continue; }  // a file of OneDrive looks like a link
          if (is.isSymbolicLink()) { this.links.push(path); continue; }
        }
        if (is.isDirectory()) { if (!this.#never(path)) { const [b, n] = go(path, skip, inner || OUTPUT.test(base)); bytes += b; files += n; } continue; }
        if (!is.isFile() || OURS.test(e.name)) continue;
        try { st = statSync(this.#full(path)); } catch (x) { if (!miss(x, path) && e.name.includes('\ufffd')) seen.push([path, '?name']); continue; }
        seen.push([path, st]); if (!skip && st.size <= this.maxFile && !real(this.now.get(path)?.hash)) { bytes += st.size; files++; }
      }
      return rel && !inner && (bytes > this.maxFolder || files > this.maxFolderFiles) ? leave(base, at) : [bytes, files];
    };
    const [bytes, files] = go(''), big = bytes > this.maxBytes;
    if (big || files > this.maxFiles) {
      if (!this.based) {
        const sum = new Map(); for (const [p, st] of seen) { const d = p.includes('/') ? p.split('/')[0] : '.'; sum.set(d, (sum.get(d) ?? 0) + (big ? st.size ?? 0 : 1)); }
        throw fail(big ? 'TOO_BIG' : 'TOO_MANY', { bytes, max: this.maxFiles, folders: [...sum].sort((a, b) => b[1] - a[1]).slice(0, 3).map(x => x[0]) });
      }
      leave('./', 0);
    }
    return { seen, shut, bytes };
  }
  /** Is it a path of a version, of the last look or of an open file tool, or a folder of one? */
  #known(path) {
    if (!this.had) { this.had = new Set(); for (const p of [...this.#sql('SELECT DISTINCT path FROM file').all().map(r => r.path), ...this.now.keys(), ...this.edits.keys()]) this.#know(p); }
    return this.had.has(path.toLowerCase());
  }
  #know(p) { if (this.had) for (let d = p.toLowerCase().replace(/\/$/, ''); d !== '.' && !this.had.has(d); d = dirname(d)) this.had.add(d); }
  /** null = held now. */
  #hash(path, st, began, last, full) {
    const no = why => ({ hash: mark(why, st) });
    if (keyed(path)) return no('secret');
    if (st.size > this.maxFile) return no('big'); if (full) return no('many');
    try { const bytes = readFileSync(this.#full(path)); return { hash: sha(bytes), bytes, young: wrote(st) > began - YOUNG }; }
    catch (e) { return gone(e) ? { hash: null } : last ? no('locked') : null; }
  }
  #row(r) { this.now.set(r.path, r); this.#know(r.path); this.#sql('INSERT OR REPLACE INTO now VALUES(?,?,?,?,?,?,?,?,?,?,?,?)').run(r.path, r.size, r.mtime, r.ctime, r.young, r.hash, r.who, r.pat, r.wat, r.cmd, r.phash, r.mode); }
  #forget(path) { this.now.delete(path); this.#sql('DELETE FROM now WHERE path=?').run(path); }
  #seen(path, hash, who, maybe) { if (this.#has(hash)) this.#sql('INSERT INTO seen(path,hash,at,who,maybe) VALUES(?,?,?,?,?)').run(path, hash, Date.now(), who, maybe ? 1 : 0); }
  /** Note what a path is now, keep its text, give the change. */
  #set(path, st, found, who, more) {
    const old = this.now.get(path) ?? NEW, from = old.hash ?? null, to = found.hash, ran = who === 'command' || who === 'check', { based } = this;
    const row = { ...old, path, size: st?.size ?? 0, mtime: st?.mtimeMs ?? 0, ctime: st?.ctimeMs ?? 0, young: found.young ? 1 : 0, hash: to, mode: st ? st.mode & 0o777 : old.mode ?? null, again: false };
    const opened = real(to) && /^\?(?:locked|many):/.test(from) && from.endsWith(`:${row.size}:${row.mtime}`), change = from !== to && !opened && based;
    if (found.bytes && (!based || opened || (change && who === 'person') || (found.last && !this.#has(to)) || (this.spare > 0 && change && !(ran && row.size > BIG)))) {
      this.#put(to, found.bytes); if (based) this.#seen(path, to, opened ? row.who : who);
      if (ran || opened || found.few) this.spare -= row.size;
    }
    if (opened) { if (row.phash === from) row.phash = to; this.#sql('UPDATE file SET hash=? WHERE hash=? AND path=? AND n IN (SELECT n FROM version WHERE at+1>?)').run(to, from, path, row.mtime); }  // versions since then get it
    if (from === to && who === 'person' && row.mode !== old.mode) this.#sql(`UPDATE file SET mode=? WHERE ${OF} AND hash=?`).run(row.mode, path, to);  // new rights hold in every version
    if (change) {
      row.who = who; if (who === 'agent' || who === 'command') row.wat = ++this.seq; if (ran) row.cmd = ++this.seq;
      if (who === 'person' && !path.endsWith('/')) { row.pat = ++this.seq; row.phash = to; if (this.secrets) { this.#keep(row); this.#stored(); } }
    }
    Object.assign(row, more);
    if (to === null && !row.pat) this.#forget(path); else this.#row(row);
    return change ? { path, from, to, who } : null;
  }
  #scan(by, whole) {
    const began = Date.now(), was = [...this.out], { seen, shut, bytes } = this.#walk(whole), here = new Set(seen.map(x => x[0])), changed = [], locked = [];
    const came = was.filter(d => !this.out.has(d)); this.#hold('out', [...this.out]);  // come into sight: nobody knows whose their files are
    for (const i of this.#json('op').items ?? []) shut.push(i.path);  // on its way back: he did not delete it
    if (!this.based) this.#room(bytes);
    const one = (path, st, last) => {
      const old = this.now.get(path), from = !old?.hash && below(came, path), e = this.edits.get(path), who = Math.abs(e) + 2 * BEAT > wrote(st) ? (e < 0 ? 'person' : this.torn ? 'command' : 'agent') : from ? 'person' : by;
      if (typeof st === 'string') { if (old?.hash !== st) changed.push(this.#set(path, null, { hash: st }, who)); return; }
      const few = this.based && !real(old?.hash) && (who === 'person' || /^\?many/.test(old?.hash)), full = few && (this.spare <= 0 || this.wide);  // few: of the person, or an earlier look had no room for it
      const like = old?.hash && old.size === st.size && old.mtime === st.mtimeMs, same = like && old.ctime === st.ctimeMs, wait = like && /^\?(locked|many)/.exec(old.hash)?.[1];
      if (same && !old.young && !old.again && (!wait || (wait === 'many' && full))) return;
      const found = this.#hash(path, st, began, last, full), at = wrote(st); if (!found) { locked.push([path, st]); return; }
      if (last && same && real(old.hash) && found.hash?.startsWith('?locked')) return;
      found.few = few; if (from && found.hash) for (const v of this.versions()) if (v.at > Math.min(at, st.birthtimeMs || at)) this.#sql('INSERT OR IGNORE INTO file VALUES(?,?,?,?)').run(v.n, path, v.at > at ? found.hash : mark('many', st), st.mode & 0o777);  // versions of its time get it
      changed.push(this.#set(path, st, found, !from && ((this.cut && at < this.cut + 2 * BEAT) || (like && old.again)) ? 'command' : who, who === 'agent' && { cmd: this.seq + 1 }));  // agent: the tool has not ended, perhaps he wrote
    };
    for (const [path, st] of seen) one(path, st);
    if (locked.length) { sleep(150); for (const [path, st] of locked) one(path, st, true); }
    for (const [path, r] of this.now) if (r.hash !== null && !here.has(path) && !shut.some(s => (path + '/').startsWith(s.replace(/\/?$/, '/')))) changed.push(this.#set(path, null, { hash: null }, this.cut ? 'command' : this.edits.get(path) > 0 ? 'agent' : by));
    if (this.secrets?.links.size) this.#linked(by); return changed.filter(Boolean);
  }
  /** On a full disk only what the person typed is kept. */
  #watch(work) {
    const once = () => this.#tx(() => { const x = work(); if (this.based && this.added > this.maxRan) this.#sweep(); return x; }); this.spare = this.maxRan; this.wide = statSync(this.file).size > this.maxBytes;
    try { return once(); } catch (e) { if (e.code !== 'DISK') throw e; this.spare = 0; return once(); }
  }
  /** Whose is what appears now? Of a command of the goal while one runs. Beside a check it is of a command of a chat, when one runs too: a check writes nothing as a rule. */
  get #whose() { const all = [...this.busy.values()]; return all.includes('command') ? 'command' : all.includes('check') && !all.includes('person') ? 'check' : 'person'; }
  /** What changed since the last look. */
  look(whole) {
    const list = this.#watch(() => { const l = this.#scan(this.#whose, whole); this.beat(true); this.#meta('alive', String(Date.now())); if (this.torn) this.#still(); return l; });
    this.cut = this.dirty = 0; this.torn = false; this.#owedBack(); return list;
  }
  /** Could the first version be saved, and what would be left out? */
  fit() { if (this.based) return this.missing(); const { seen, bytes } = this.#walk(true); this.#room(bytes); return [...this.missing(), ...seen.filter(x => x[1].size > this.maxFile).map(x => ({ path: x[0], why: 'big' }))]; }
  before(id, who = 'command') { const list = this.look(); this.busy.set(id, who); this.beat(); return list; }
  after(id, who = 'command') {
    if (!this.busy.has(id)) return this.look();  // its "before" failed, or it was closed
    this.busy.set(id, who); if (who === 'person' || this.#whose === 'person') who = this.#whose;
    try { const list = this.#watch(() => this.#scan(who)); this.cut = 0; return list; }
    catch (e) { if (who !== 'person') this.cut = Date.now(); throw e; }
    finally { this.busy.delete(id); if (!this.cut) try { this.beat(true); } catch { /* the next look says it */ } }
  }
  /** The Harness is gone: its "after" never comes. */
  closeOpen() { if (!this.busy.size && !this.edits.size) return []; const who = this.#whose, [id] = this.busy.keys(); this.busy = new Map(id ? [[id]] : []); const list = id ? this.after(id, who) : this.look(); this.#still(); return list; }
  #still() { this.edits.clear(); this.#meta('edits', null); }
  beat(end) { if (this.#whose !== 'person') this.#meta('open', String(Date.now())); else if (end) this.#meta('open', null); }
  /** Around a file tool. `done` = it has written. `edits` = the files that tools write now, since when (below zero: a chat of the person). */
  touch(path, done, who = 'agent') {
    const full = spelled(resolve(this.root, path)), rel = this.#rel(full);
    if ([...this.secrets?.links.values() ?? []].some(x => x.full === full)) this.#linked(done ? who : this.#whose);
    if (!rel || !inside(this.root, full)) return null;
    if (this.cut || this.torn) this.look();
    const [st, found] = this.#read(rel), never = above(rel).some(d => this.#never(d)); if ((st && !st.isFile()) || (never && (done || !found.bytes))) return null;
    return this.#watch(() => {
      if (never) { this.#put(found.hash, found.bytes); this.#seen(rel, found.hash, 'start'); return null; }
      this.#know(rel); if (done) this.edits.delete(rel); else this.edits.set(rel, who === 'agent' ? Date.now() : -Date.now()); this.#hold('edits', [...this.edits]);
      const now = this.now.get(rel), by = done ? who : !now?.hash && below([...this.out], rel) ? 'person' : this.#whose;
      found.last = !done && (now?.who !== 'agent' || now.hash !== found.hash);  // the tool may write over it
      return this.#set(rel, st, found, by);
    });
  }

  #has(hash) { return !!this.#sql('SELECT 1 FROM blob WHERE hash=?').get(hash); }
  #put(hash, bytes) {
    if (this.#has(hash)) return;
    let z = zlib.zstdCompressSync(bytes, { params: { [zlib.constants.ZSTD_c_compressionLevel]: 1 } }); if (bytes.length && z.length > bytes.length * 0.9) z = null;  // SQLite turns empty bytes into NULL: pack them
    this.#sql('INSERT INTO blob(hash,packed,bytes) VALUES(?,?,?)').run(hash, z ? 1 : 0, z ?? bytes); this.added += (z ?? bytes).length;
  }
  #get(hash) {
    const r = this.#sql('SELECT packed, bytes FROM blob WHERE hash=?').get(hash); let b = null;
    try { b = r && (r.packed ? zlib.zstdDecompressSync(r.bytes) : Buffer.from(r.bytes)); } catch { /* damaged */ }
    if (!b || sha(b) !== hash) throw fail('DAMAGED', { hash, path: this.#sql('SELECT path FROM file WHERE hash=? LIMIT 1').get(hash)?.path });
    return b;
  }
  #room(bytes, at = dirname(this.file)) { const d = statfsSync(at), free = d.bavail * d.bsize, need = bytes + this.reserve; if (free < need) throw fail('DISK', { need, free }); }

  #once(id) { return id && this.#json('did').find(x => x.id === id)?.value; }
  #note(id, value) { if (id) this.#hold('did', [...this.#json('did').slice(-9), { id, value }]); }
  save(n, { pinned, over, id } = {}) {
    const was = this.#once(id); if (was) return was;
    const open = this.resume(); if (open && !open.ok) throw fail('OPEN', open);
    this.look(true); if (n === -2 && this.secrets) this.#secretsBack(); const keys = n === -2 ? this.keys() : [], r = this.#save(n, pinned, () => this.#note(id, { n, again: true }), over); return keys.length ? { ...r, keys } : r;
  }
  promote(from, n, { pinned, over, id } = {}) {
    const was = this.#once(id); if (was) return was;
    if (!this.#sql('SELECT 1 FROM version WHERE n=?').get(from)) throw fail('NO_VERSION', { n: from });
    return this.#tx(() => {
      this.#cut(n); for (const t of ['file', 'version']) this.#sql(`UPDATE ${t} SET n=? WHERE n=?`).run(n, from);
      this.#note(id, { n, again: true }); this.#prune(pinned, over); return { n };
    });
  }
  #save(n, pinned, also, over) {
    this.seq++;  // no two versions stand at the same change
    const last = Math.max(0, ...this.versions().map(v => v.seq)), made = [...this.now.values()].filter(r => real(r.hash) && ((!r.pat && Math.max(r.wat, r.cmd) > last) || !this.#has(r.hash))).sort((a, b) => a.size - b.size);
    this.#room(made.reduce((n, r) => n + r.size, 0)); let sum = 0, files = 0;
    return this.#tx(() => {
      for (const r of made) {
        const { path, hash } = r; sum += r.size;
        if (sum > this.maxBytes && !r.pat && !this.#sql(`SELECT 1 FROM file WHERE ${OF} AND length(hash)=64 LIMIT 1`).get(path)) this.#row({ ...r, hash: mark('many', { size: r.size, mtimeMs: r.mtime }) });
        else if (!this.#has(hash)) { const [st, found] = this.#read(path); if (found.hash !== hash) this.#set(path, st, found, this.#whose); if (found.bytes) this.#put(found.hash, found.bytes); }
      }
      this.#cut(n); this.#sql('INSERT INTO version VALUES(?,?,?,?)').run(n, Date.now(), this.seq, JSON.stringify([...this.out]));
      const add = this.#sql('INSERT INTO file VALUES(?,?,?,?)');
      for (const r of this.now.values()) if (r.hash !== null) { add.run(n, r.path, r.hash, r.mode); files++; }
      also(); this.based = true; if (n === -2) this.#sweep(); else this.#prune(pinned, over);  // a claim (-2) drops no version
      return { n, files };
    });
  }
  missing() { return [...[...this.out].map(path => ({ path, why: 'folder' })), ...this.links.map(path => ({ path, why: 'link' })), ...[...this.now.values()].filter(r => r.hash?.[0] === '?').map(r => ({ path: r.path, why: why(r.hash) }))].sort((a, b) => PLACE.indexOf(a.why) - PLACE.indexOf(b.why)); }
  #read(path) { try { const st = statSync(this.#full(path)); return [st, st.isFile() ? this.#hash(path, st, Date.now(), true) : { hash: null }]; } catch { return [null, { hash: null }]; } }
  #cut(n) { for (const t of ['file', 'version']) this.#sql(`DELETE FROM ${t} WHERE n=?`).run(n); }
  #prune(pinned, over) { const have = this.versions().map(v => v.n), keep = kept(have, pinned, over); for (const n of have) if (!keep.has(n)) this.#cut(n); this.#sweep(); }
  /** Above `maxSeen` the journal loses its oldest texts: of commands, file tools, what went back, last what he typed. */
  #sweep() {
    const held = `SELECT hash FROM file UNION SELECT ifnull(phash, '') FROM now UNION SELECT ifnull(value->>'to', '') FROM meta, json_each(v, '$.items') WHERE k='op'`;
    this.#sql('DELETE FROM seen WHERE id NOT IN (SELECT max(id) FROM seen GROUP BY path, hash, who, maybe UNION SELECT min(id) FROM seen GROUP BY path, hash)').run();  // the first is its number on the page
    if (this.#pragma('page_count') * this.#pragma('page_size') > this.maxSeen) {
      this.#sql(`DELETE FROM seen WHERE hash IN (SELECT hash FROM (SELECT hash, sum(size) OVER (ORDER BY rank DESC, last DESC) total FROM (SELECT hash, length(bytes) + 300 size, max(instr('agent start back person', who)) rank, max(seen.id) last
        FROM seen JOIN blob USING(hash) WHERE hash NOT IN (${held}) GROUP BY hash)) WHERE total > ?)`).run(this.maxSeen);
    }
    this.#sql(`DELETE FROM blob WHERE id IN (SELECT id FROM blob WHERE hash NOT IN (${held} UNION SELECT hash FROM seen))`).run(); this.added = 0;
    const free = this.#pragma('freelist_count'); if (free > 4000) this.db.exec(`PRAGMA incremental_vacuum(${free - 2000})`);
  }
  versions() { return this.#sql('SELECT n, at, seq FROM version ORDER BY n').all(); }
  /** null = the folder as last seen. */
  #list(n) { return new Map((n === null ? [...this.now.values()].filter(r => r.hash) : this.#sql('SELECT path, hash FROM file WHERE n=?').all(n)).map(r => [r.path, r.hash])); }
  /** who = 'agent' or 'command' when the goal worked on it since `a`, whoever came later. */
  compare(a, b = null) {
    const seq = this.#sql('SELECT seq FROM version WHERE n=?').get(a)?.seq ?? 0, x = this.#list(a), y = this.#list(b);
    return [...new Set([...x.keys(), ...y.keys()])].sort(pathOrder).flatMap(path => {
      const a = x.get(path), b = y.get(path), r = this.now.get(path), o = OUTPUT.exec(path);
      return a === b || path.endsWith('/') ? [] : { path, kind: !a ? 'new' : !b ? 'deleted' : 'changed', who: r?.wat > seq && r.who !== 'agent' ? 'command' : r?.who ?? null, ...(o && { output: path.slice(0, o.index + o[0].length) }) };
    });
  }
  /** Which of these files hold a text of the person, or what they held in version n already? */
  his(n, paths) { this.look(); const then = this.#list(n); return paths.filter(p => { const r = this.now.get(p), h = r?.hash ?? null; return then.get(p) === h || (!!r && r.phash === h); }); }
  /** Without what only the person did. Asked before a going back: afterwards nobody knows it. */
  mine(a, b) { return this.compare(a, b).filter(d => d.who !== 'person').map(d => d.path); }
  /** An iterator: the bytes of one file at a time. */
  diff(a, b, only) {
    only &&= new Set(only);
    let paths;
    if (only && a != null && b != null) {
      // The checkpoint already knows the goal's paths. Look up both hashes by (n, path).
      // A missing side is NULL, so IS NOT also catches additions and deletions.
      const names = [...only].filter(p => typeof p === 'string' && !p.endsWith('/'));
      const changed = this.#sql(`SELECT p.value AS path FROM json_each(?) p
        LEFT JOIN file x ON x.n=? AND x.path=p.value
        LEFT JOIN file y ON y.n=? AND y.path=p.value
        WHERE x.hash IS NOT y.hash`);
      paths = changed.all(JSON.stringify(names), a, b).map(r => r.path).sort(pathOrder).values();
    } else {
      paths = this.compare(a, b).values().filter(d => !only || only.has(d.path)).map(d => d.path);
    }
    return diffText(paths.map(path => ({ path, before: this.bytes(a, path), after: this.bytes(b, path) })).filter(c => c.before || c.after));
  }
  bytes(n, path) { const h = this.#sql('SELECT hash FROM file WHERE n=? AND path=?').get(n, path)?.hash; return real(h) ? this.#get(h) : null; }
  list(n = null) { return [...this.#list(n)].filter(x => real(x[1])); }
  texts(hashes) { return hashes.map(h => [h, this.#get(h).toString('utf8')]); }
  /** The rights in the newest version that has the file, or has it with this text. */
  #mode(path, hash = null) { return this.#sql(`SELECT mode FROM file WHERE ${OF} AND ifnull(hash=?, 1) ORDER BY n DESC LIMIT 1`).get(path, hash)?.mode; }
  lay(side, files) { if (inside(this.root, spelled(side))) throw fail('INSIDE'); for (const [path, h] of files) { const at = join(side, path); mkdirSync(dirname(at), { recursive: true }); writeFileSync(at, this.#get(h), { mode: this.#mode(path, h) | 0o600 }); } }
  /** Size and youngest file of each installed package. */
  packages() {
    const names = d => { try { return readdirSync(this.#full(d)).filter(n => n !== '__pycache__'); } catch { return []; } }, dirs = new Set(['', ...[...this.now.keys()].flatMap(above).map(d => d + '/')]);
    const sum = top => {
      let size = 0, t = 0;
      try { for (const p of statSync(top).isFile() ? [top] : readdirSync(top, { recursive: true, withFileTypes: true }).filter(e => e.isFile() && !e.parentPath.endsWith('__pycache__')).map(e => join(e.parentPath, e.name))) { const s = statSync(p); size += s.size; t = Math.max(t, s.mtimeMs); } } catch { /* gone */ }
      return `${size}:${t}`;
    };
    const python = v => [`${v}/Lib/site-packages`, ...names(`${v}/lib`).filter(n => /^python/.test(n)).map(n => `${v}/lib/${n}/site-packages`)], tops = [...dirs].flatMap(d => [d + 'node_modules', ...['.venv', 'venv', 'env'].flatMap(v => python(d + v))]);
    return tops.flatMap(top => names(top).filter(n => n[0] !== '.').flatMap(n => (n[0] === '@' ? names(`${top}/${n}`).map(m => `${n}/${m}`) : [n])).map(n => [top === 'node_modules' ? n : `${top}/${n}`, sum(this.#full(`${top}/${n}`))]));
  }

  /** An undo (-1) goes back with the old rows. `marks` = only the row changes. */
  plan(n, { but = [] } = {}) {
    const v = this.#sql('SELECT seq, note FROM version WHERE n=?').get(n); if (!v) throw fail('NO_VERSION', { n });
    this.look(true); const want = new Map(this.#sql('SELECT path, hash, mode FROM file WHERE n=?').all(n).map(r => [r.path, r])), undo = new Map(n === -1 ? this.#json('undo').map(u => [u.path, u]) : []), items = [], marks = [];
    const had = JSON.parse(v.note || '[]'), keep = [...this.out].filter(d => !had.includes(d)).map(path => ({ path, why: 'folder' }));
    for (const path of new Set([...want.keys(), ...this.now.keys()])) {
      const r = this.now.get(path) ?? NEW, { pat, phash } = r, from = r.hash ?? null, old = want.get(path)?.hash ?? null, yours = pat > v.seq, to = yours ? phash : old, row = yours ? null : undo.get(path);
      if (but.includes(path)) { if (from !== old) keep.push({ path, why: 'left' }); continue; }
      if (from === to) {  // mixed: he wrote on top of work that goes back
        const his = from !== old, mixed = his && r.wat > v.seq; if (his) keep.push({ path, why: 'yours', ...(mixed && { mixed }) });
        if (r.path && (row || mixed)) marks.push({ path, row: row ?? { wat: 0, cmd: 0 } }); continue;
      }
      const no = [from, to].find(h => h?.[0] === '?'); if (no) { keep.push({ path, why: why(no), ...(to !== null && { [from === null ? 'lost' : 'changed']: true }) }); continue; }
      if (from === 'dir' && r.who === 'person') continue;
      items.push({ path, from, to, mode: want.get(path)?.mode ?? r.mode, maybe: r.cmd > v.seq || (pat > 0 && from === phash), row: row ?? { ...NEW, who: pat && to === phash ? 'person' : 'restore', pat, phash } });
    }
    // First what goes, deepest first: README.md -> Readme.md and file <-> folder work.
    items.sort((a, b) => (a.path < b.path ? -1 : 1)); return { items: [...items.filter(i => i.to === null).reverse(), ...items.filter(i => i.to !== null)], keep, marks };
  }
  /** The act `id` is done, or an older one waits. */
  #ready(id) { const was = this.#once(id); if (was) return was; if (this.busy.size) throw fail('BUSY'); const open = this.resume(); return open && !open.ok ? open : this.#once(id); }
  /** Go back to version n: every file or none. Now becomes version -1. */
  restore(n, { id, pinned = [], but } = {}) {
    const was = this.#ready(id); if (was) return was;
    const { items, keep, marks } = this.plan(n, { but }), bytes = items.reduce((sum, i) => sum + (real(i.to) ? this.#get(i.to).length : 0), 0);  // finds damaged copies
    const locked = this.#held(items); if (locked.length) return { ok: false, code: 'LOCKED', locked, keep }; this.#room(bytes, this.root);
    this.#save(-1, [n, ...pinned], () => {
      const go = items.filter(i => {  // without its bytes in -1 it stays and is named
        if (!real(i.from) || (this.now.has(i.path) && this.#has(i.from))) return true; keep.push({ path: i.path, why: 'many' });
      });
      this.#hold('undo', [...go, ...marks].map(({ path }) => { const { who, pat, wat, cmd, phash } = this.now.get(path) ?? NEW; return { path, who, pat, wat, cmd, phash }; }));
      for (const i of go) this.#seen(i.path, i.from, 'back', i.maybe); for (const { path, row } of marks) this.#row({ ...this.now.get(path), ...row });
      this.#begin(n, id, go, keep);
    });
    return this.resume();
  }
  #begin(n, key, items, keep) { this.#hold('op', { id: randomBytes(4).toString('hex'), key, n, keep, items: items.map((x, i) => ({ ...x, i })) }); }
  /** What a going back took: typed texts, files that exist, what he may have saved, the newest. Of a file that he may have saved also the last three texts of commands and checks. */
  replaced() {
    return this.#sql(`SELECT id, path, at, maybe FROM (SELECT *, max(back AND maybe) OVER (PARTITION BY path) his, row_number() OVER (PARTITION BY path, back ORDER BY last DESC) nth FROM
      (SELECT min(id) id, s.path, max(at) at, max(maybe OR s.who IN ('command', 'check')) maybe, max(s.who='back') back, max(s.who IN ('command', 'check')) ran, max(s.who='person') typed, now.hash NOT NULL there, max(id) last FROM seen s LEFT JOIN now USING(path) WHERE s.hash IS NOT now.hash GROUP BY s.path, s.hash))
      WHERE back OR (ran AND his AND nth < 4) ORDER BY 4 * typed + 2 * there + maybe DESC, last DESC LIMIT 10000`).all().map(r => ({ ...r, maybe: !!r.maybe }));
  }
  #text(id) { const t = id?.path ? this.#sql('SELECT path, hash FROM file WHERE n=? AND path=?').get(id.n, id.path) : this.#sql('SELECT path, hash FROM seen WHERE id=?').get(id); if (!real(t?.hash)) throw fail('NO_TEXT'); return { ...t, bytes: this.#get(t.hash) }; }
  text(id) { return this.#text(id).bytes; }
  /** A text takes the place of its file and is the person's. `id` = a line of the journal, or { n, path }. `key` = the click. */
  bring(id, { key } = {}) {
    const was = this.#ready(key); if (was) return was;
    const { path, hash: to, bytes } = this.#text(id); this.look(); const r = this.now.get(path), [, found] = this.#read(path), from = real(r?.hash) ? r.hash : found.hash;  // also where no look goes
    if (from?.[0] === '?') throw fail('UNSAVED', { path }); const locked = this.#held([{ path, from }]); if (locked.length) return { ok: false, code: 'LOCKED', locked }; this.#room(bytes.length, this.root);
    this.#tx(() => {
      if (found.bytes) this.#put(found.hash, found.bytes);
      this.#seen(path, from, 'back', r?.cmd > 0 || r?.pat > 0); this.#begin(null, key, [{ path, from, to, mode: r?.mode ?? this.#mode(path), row: { who: 'person', pat: ++this.seq, wat: 0, cmd: 0, phash: to } }], []);
    });
    const did = this.resume(); if (did.ok && !did.done.length) throw fail('WAY', { path }); return did;
  }
  /** Renaming a file to itself needs the same right as replacing it. */
  #held(items) {
    this.waited = 0; return items.filter(i => real(i.from)).map(i => i.path).filter(p => { const f = this.#full(p); try { this.#patient(() => renameSync(f, f)); return false; } catch (e) { return taken(e); } });
  }
  #at(path) {
    const full = this.#full(path), s = lstatSync(full, MAY); if (!s) return null;
    return s.isDirectory() ? 'dir' : s.isSymbolicLink() ? '?link' : sha(readFileSync(full));
  }
  /** Waits for a held file. All of one call share the time. */
  #patient(work) { for (let ms = 20; ; ms *= 2) try { return work(); } catch (e) { if (!taken(e) || this.waited >= this.patience) throw e; sleep(ms); this.waited += ms; } }
  /** Files of ours. A held one waits. */
  #drop(...paths) { this.#hold('litter', [...this.#json('litter'), ...paths].filter(p => { try { remove(p); } catch { return true; } })); }
  /** The same name in other case, or a file and a folder of one name. */
  #clash(a, b) { const x = a.split('/'), y = b.split('/'); for (let i = 0; i < x.length && i < y.length; i++) if (x[i] !== y[i]) return x[i].toLowerCase() === y[i].toLowerCase(); return true; }
  #names(op, item) { const full = this.#full(item.path), at = join(dirname(full), `.strata-${op.id}-${item.i}`); return [full, at + '.new', at + '.old']; }
  /** A file is as it was, as it will be, or somebody's (leave it). */
  resume() {
    this.#drop(); this.waited = 0; const op = this.#json('op'), done = [], held = [], { keep } = op; if (!keep) return null;
    for (const item of op.items) {
      const { path, from, to } = item, [full, fresh, aside] = this.#names(op, item);
      if (held.some(h => this.#clash(h.path, path))) { held.push(item); continue; }
      try {
        if (above(path).some(d => lstatSync(this.#full(d), MAY)?.isSymbolicLink())) { keep.push({ path, why: 'link' }); continue; }
        let st = lstatSync(full, MAY), at = this.#patient(() => this.#at(path)); const was = stamp(st), still = () => { if (stamp(lstatSync(full, MAY)) !== was && this.#at(path) !== from) throw fail('MOVED'); };
        if (at === null && existsSync(aside)) at = from;  // killed between the two renames
        if (to === null && from !== 'dir' && at !== null && at !== from && (at === 'dir' || spelled(full) !== full)) at = null;  // killed later: ours stands there
        if (at !== to) {
          if (at !== from) throw fail('MOVED');
          if (to === null) {
            if (from === 'dir') try { rmdirSync(full); } catch { /* not empty */ } else this.#patient(() => { still(); remove(full); });
            try { for (const d of above(path)) rmdirSync(this.#full(d)); } catch { /* not empty */ }
          } else if (to === 'dir') mkdirSync(full, { recursive: true });
          else this.#write(full, this.#get(to), fresh, aside, still, item.mode);
          st = lstatSync(full, MAY); this.step(`moved ${path}`);  // now: he may save it soon
        }
        this.#drop(aside, fresh); done.push({ ...item, st });
      } catch (e) {
        if (e.code === 'MOVED') { this.#drop(fresh, ...(existsSync(full) ? [aside] : [])); keep.push({ path, why: 'changed meanwhile' }); }
        else if (['EEXIST', 'ENOTDIR', 'EISDIR'].includes(e.code)) keep.push({ path, why: 'in the way' });
        else if (taken(e) || e.code === 'ENOSPC' || e.syscall) { this.#drop(fresh); held.push(item); } else throw e;
      }
    }
    const r = { ok: true, n: op.n, done: [...(op.done ?? []), ...done.map(i => i.path)], keep };
    this.#tx(() => {
      for (const { path, to, row, st } of done) {
        const is = real(to) ? this.#rel(spelled(this.#full(path))) : path; if (is !== path) this.#forget(path);  // his folder has another case
        this.#set(is, st, { hash: to, young: true }, 'restore', row);
      }
      this.#hold('op', held.length ? { ...op, items: held, done: r.done } : []); if (!held.length && (op.n !== null || done.length)) this.#note(op.key, r);
    });
    if (!held.length) return r; if (op.n === null) this.giveUp(); return { ...r, ok: false, code: 'LOCKED', locked: held.map(h => h.path) };
  }
  /** What lies aside comes back. */
  giveUp() {
    const op = this.#json('op'), locked = []; this.waited = 0; if (!op.items) return null;
    for (const item of op.items) {
      const [full, fresh, aside] = this.#names(op, item);
      try { this.#patient(() => { if (existsSync(aside) && !existsSync(full)) renameSync(aside, full); }); this.#drop(fresh, aside); } catch { locked.push(item.path); }
    }
    if (locked.length) return { ok: false, code: 'LOCKED', locked, keep: op.keep };
    const r = { ok: true, n: op.n, done: op.done ?? [], keep: [...op.keep, ...op.items.map(i => ({ path: i.path, why: 'held' }))] };
    this.#tx(() => { this.#meta('op', null); if (op.n !== null) this.#note(op.key, r); }); return r;  // one text: he clicks again
  }
  /** `still` = he can save it meanwhile. `had` = its rights in the version. Where a file stands nobody gets more than now, but a program starts again. */
  #write(full, bytes, fresh, aside, still, had) {
    mkdirSync(dirname(full), { recursive: true }); const old = statSync(full, MAY), mode = had != null ? had & (old ? old.mode | 0o111 : 0o777) : old ? old.mode & 0o777 : bytes[0] === 35 && bytes[1] === 33 ? 0o755 : 0o644;
    remove(fresh); const fd = openSync(fresh, 'w', 0o600); try { writeFileSync(fd, bytes); if (process.platform !== 'win32') fchmodSync(fd, mode); fsyncSync(fd); } finally { closeSync(fd); }
    this.step('written, not renamed');
    try { still(); renameSync(fresh, full); } catch (e) {  // read-only, or open in a program that allows deleting
      if (!taken(e)) throw e;
      this.#patient(() => { still(); if (existsSync(full)) renameSync(full, aside); });
      try { this.step('old one aside'); this.#patient(() => { if (existsSync(full)) throw fail('MOVED'); renameSync(fresh, full); }); } catch (x) { if (taken(x) && !existsSync(full)) try { renameSync(aside, full); } catch { /* the next try finds it aside */ } throw x; }
    }
    if (!(mode & 0o200)) chmodSync(full, mode);
  }
  /**
   * Keys and passwords are in no version. While the app works on something of its own (`id`), the small ones are held here as the person left them last. Each claim (-2) begins with them. null = a goal of the person: what it writes stays.
   * They stand in <file>.keys too, before anything may touch them and until they are back: a kill of the app, or a program that holds one of them, costs nobody his keys.
   */
  holdSecrets(id) {
    if (id === (this.secrets?.id ?? null)) return; this.#owe(); this.secrets = null; this.#owedBack(); this.secrets = id && { id, files: new Map(), links: new Map() };
    if (id) {
      for (const r of this.now.values()) this.#keep(r); for (const p of this.links) this.#keepLink(p);
      for (const [path, { left, ...x }] of this.owed) this.secrets[x.full ? 'links' : 'files'].set(path, x); this.owed.clear();  // what stands there is not his
    }
    try { this.#store(); } catch (e) { if (!id) return; this.secrets = null; throw e.code === 'ENOSPC' ? fail('DISK') : e; }  // without that file nothing begins
  }
  #spare() { return Math.min(1e6, [...this.secrets.files.values(), ...this.secrets.links.values()].reduce((n, f) => n - f.bytes.length, 5e6)); }
  #keep(r) {
    const { files } = this.secrets; files.delete(r.path); if (!r.hash?.startsWith('?secret') || r.size > this.#spare()) return;
    try { files.set(r.path, { row: { ...r }, bytes: readFileSync(this.#full(r.path)) }); } catch { /* held or gone */ }
  }
  /** A link that leads out of the folder. Inside, the file behind it is held or saved itself. */
  #keepLink(path) {
    this.secrets.links.delete(path); if (!keyed(path)) return;
    try { const full = realpathSync.native(this.#full(path)), st = statSync(full); if (!inside(this.root, full) && st.isFile() && st.size <= this.#spare()) this.secrets.links.set(path, { full, at: stamp(st), mode: st.mode & 0o777, bytes: readFileSync(full), changed: false }); } catch { /* it leads nowhere, or is held */ }
  }
  /** The files behind them have no row: whose change it is gets asked here, as in #scan. */
  #linked(who) {
    let news = false;
    for (const [path, x] of this.secrets.links) {
      let st; try { st = statSync(x.full, MAY); } catch { continue; }
      const at = stamp(st); if (at === x.at) continue; news = true;
      if (who !== 'person' || (st && this.cut && wrote(st) < this.cut + 2 * BEAT)) Object.assign(x, { at, changed: true }); else if (st) this.#keepLink(path); else this.secrets.links.delete(path);
    }
    if (news) this.#stored();
  }
  /** Whole or not at all, for this user only. Gone with the last of them. */
  #store() {
    const { file, folder } = this.beside, list = [...this.secrets?.files ?? [], ...this.secrets?.links ?? [], ...this.owed].map(([path, { bytes, ...x }]) => ({ path, ...x, bytes: bytes.toString('base64') })), text = list.length ? JSON.stringify({ folder, files: list }) : null;
    if (text === this.beside.text) return; this.waited = 0;
    if (text) { const temp = `${file}.new`, fd = openSync(temp, 'w', 0o600); try { writeFileSync(fd, text); fsyncSync(fd); } finally { closeSync(fd); } this.#patient(() => renameSync(temp, file)); } else this.#patient(() => remove(file));
    this.beside.text = text; this.step('keys on disk');
  }
  #stored() { try { this.#store(); } catch { /* the memory has them */ } }
  /** The app was killed while it held them, or one could not be written then. What the person changed since is his. */
  #secretsFound() {
    let list; try { list = JSON.parse(readFileSync(this.beside.file, 'utf8')).files.map(x => ({ ...x, bytes: Buffer.from(x.bytes, 'base64') })); } catch (e) { if (e instanceof SyntaxError || e instanceof TypeError) try { renameSync(this.beside.file, `${this.beside.file}.damaged-${Date.now()}`); } catch { /* the next start */ } return; }
    this.beside.text = ''; this.secrets = { id: 'before the kill', files: new Map(), links: new Map() };
    for (const { path, ...x } of list) ('left' in x ? this.owed : x.full ? this.secrets.links : this.secrets.files).set(path, x);
    try { this.look(); this.#secretsBack(); this.#owe(); this.secrets = null; this.#owedBack(); this.#store(); } catch { /* they stay held, and in the file */ }
  }
  /** Files with keys that were written back, until somebody has told the person: he may have saved one of them while a command ran. */
  keys(told) { const list = this.#json('keys'); if (told) this.#hold('keys', list.filter(p => !told.includes(p))); return list; }
  /** What was changed or deleted since is as before, also its row: nothing has changed. What cannot be written is named (plan). */
  #secretsBack() {
    this.waited = 0; const { files, links } = this.secrets;
    for (const [path, x] of files) if (this.now.get(path)?.hash !== x.row.hash) this.#back(path, x);
    for (const [path, x] of links) if (x.changed) this.#back(path, x);
  }
  #back(path, x) {
    if (!x.full && above(path).some(d => lstatSync(this.#full(d), MAY)?.isSymbolicLink())) return false;
    const full = x.full ?? this.#full(path), at = join(dirname(full), `.strata-${randomBytes(4).toString('hex')}-0`), fresh = at + '.new', aside = at + '.old'; let done = false;
    try {
      this.#write(full, x.bytes, fresh, aside, () => {}, x.row?.mode ?? x.mode); const st = statSync(full); done = true;
      this.#tx(() => { if (x.row) this.#row({ ...x.row, size: st.size, mtime: st.mtimeMs, ctime: st.ctimeMs, young: 0, again: false }); this.#hold('keys', [...new Set([...this.#json('keys'), path])]); });
      if (!x.row) Object.assign(x, { at: stamp(st), changed: false });
    } catch { /* it is named */ } this.#drop(fresh, aside); return done;
  }
  /** Another program held them to the end: asked again at each look, as long as nobody has changed them since. */
  #owe() {
    for (const [path, x] of this.secrets?.files ?? []) { const left = this.now.get(path)?.hash ?? null; if (left !== x.row.hash) this.owed.set(path, { ...x, left }); }
    for (const [path, x] of this.secrets?.links ?? []) if (x.changed) this.owed.set(path, { ...x, left: x.at });
  }
  #owedBack() {
    if (!this.owed.size || this.secrets || this.busy.size) return; this.waited = this.patience;  // without waiting: a look comes often
    const here = (path, x) => { try { return x.full ? stamp(statSync(x.full, MAY)) : this.now.get(path)?.hash ?? null; } catch { return x.left; } }, { size } = this.owed;
    for (const [path, x] of this.owed) if (here(path, x) !== x.left || this.#back(path, x)) this.owed.delete(path);
    if (this.owed.size < size) this.#stored();
  }
  /** What the app did to files with keys goes back first: nobody holds them behind a long pause or the end of the app. */
  close() {
    if (this.secrets || this.owed.size) try { this.look(); if (this.secrets) { this.#secretsBack(); this.#owe(); this.secrets = null; } this.#store(); } catch { /* they stay as they are, and in the file: the next start has them */ }
    try { this.#meta('alive', null); } catch { /* damaged or closed */ } this.db.close();
  }
}

const METHODS = Object.getOwnPropertyNames(Saves.prototype).filter(m => m !== 'constructor');
/** The same as promises, in a thread. */
export function openSaves(file, root, options) {
  const worker = new Worker(new URL(import.meta.url), { workerData: { saves: { file, root, options } } }), waiting = new Map(); let id = 0, dead = null;
  const call = (name, args) => new Promise((ok, no) => { if (dead) return no(dead); waiting.set(++id, { ok, no }); worker.postMessage({ id, name, args }); });
  worker.on('message', m => { const w = waiting.get(m.id); waiting.delete(m.id); if (m.error) w.no(Object.assign(new Error(m.error.message), m.error)); else w.ok(m.value); });
  const end = e => { dead ??= e; for (const w of waiting.values()) w.no(dead); waiting.clear(); };
  worker.on('error', end); worker.on('exit', () => end(fail('CLOSED')));
  const run = (name, ...args) => { worker.ref(); return call(name, args).finally(() => { if (!waiting.size) worker.unref(); }); };
  const ready = run('ready'); ready.catch(() => {});
  return Object.assign(Object.fromEntries(METHODS.map(m => [m, (...args) => run(m, ...args)])), { ready });
}
if (!isMainThread && workerData?.saves) {
  const { file, root, options } = workerData.saves; let saves = null;
  setInterval(() => { try { saves?.beat(); } catch { /* the next look says it */ } }, BEAT).unref();
  parentPort.on('message', ({ id, name, args }) => {
    try {
      if (name !== 'close') saves ??= new Saves(file, root, options);
      const value = name === 'ready' ? { setAside: saves.setAside } : saves?.[name](...args);  // close: perhaps it was never opened
      parentPort.postMessage({ id, value }); if (name === 'close') parentPort.close();
    } catch (e) { parentPort.postMessage({ id, error: { message: e.message, code: e.code ?? 'ERROR', data: e.data ?? null } }); }
  });
}
