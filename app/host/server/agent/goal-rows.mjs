/**
 * The durable rows of goal runs: one SQLite file, one host. What stands here is the truth after a kill; every change is one transaction.
 * Opening never throws: a damaged file is set aside with its date, a newer or a locked one is left alone. `failed` then says why nothing can run.
 * Damage costs only what it hit: one row is replaced (mend), and what can still be read of a broken file goes into a new one beside it (rescue). Only
 * when that one is finished the two change places, so a full disk or a kill in between costs nothing: it is done again.
 * `point` is a test hook. It is called at every place where the power can go.
 */
import { closeSync, existsSync, mkdirSync, openSync, readFileSync, readdirSync, rmSync, statSync } from 'node:fs';
import { basename, join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { LOCKED, renameRetry, retryLocked, setAside as putAside } from '../atomic-file.mjs';

const VERSION = 1, CHANGES = 20e6, DAMAGED = [11, 26], damaged = () => Object.assign(new Error('damaged'), { errcode: 11 });   // SQLITE_CORRUPT, SQLITE_NOTADB
const SAFE = 'PRAGMA synchronous=FULL; PRAGMA secure_delete=ON;';
const TABLES = `
  CREATE TABLE run(id TEXT PRIMARY KEY, chat TEXT NOT NULL, folder TEXT NOT NULL, open INTEGER NOT NULL, data TEXT NOT NULL) STRICT;
  CREATE UNIQUE INDEX one_open ON run(folder) WHERE open=1;
  CREATE TABLE goal(id TEXT PRIMARY KEY, run TEXT NOT NULL REFERENCES run(id) ON DELETE CASCADE, folder TEXT NOT NULL, seq INTEGER NOT NULL, n INTEGER, data TEXT NOT NULL, UNIQUE(run,seq), UNIQUE(folder,n)) STRICT;
  CREATE TABLE diff(goal TEXT NOT NULL REFERENCES goal(id) ON DELETE CASCADE, try INTEGER NOT NULL, n INTEGER, text TEXT NOT NULL, PRIMARY KEY(goal,try)) STRICT;
  CREATE TABLE ask(id TEXT PRIMARY KEY, run TEXT NOT NULL REFERENCES run(id) ON DELETE CASCADE, goal TEXT, data TEXT NOT NULL) STRICT;`, PICTURES = 'CREATE TABLE IF NOT EXISTS picture(id TEXT PRIMARY KEY, run TEXT NOT NULL REFERENCES run(id) ON DELETE CASCADE, data TEXT NOT NULL) STRICT;';

/** What the text of a damaged row still shows. JSON inside a word of the person has its quotes escaped, so it is not found. */
const shows = pair => `instr(data,'${pair}')>0`, BAD = 'NOT json_valid(data)', MUTE = "iif(json_valid(data), json_type(data,'$.text') IS NOT 'text', 1)";      // a goal without its words is no goal
/** A damaged goal keeps its place, its number and its old text ("lost"). Questions come again. */
const MEND = `UPDATE goal SET data=json_object('id',id,'run',run,'seq',seq,'n',n,'text','(the words of this goal were damaged)','state',iif(${shows('"state":"reached"')},'reached','parked'),'label',iif(${shows('"state":"reached"')},'look',NULL),
    'why','Its saved row was damaged','tries',json('[{}]'),'part',1,'steps',0,'used',0,'files',json('[]'),'startedAt',0,'endedAt',1,'lost',data) WHERE ${MUTE};
  DELETE FROM ask WHERE ${BAD};`;

export function openRows(root, { point = () => {}, log = () => {} } = {}) {
  const file = join(root, 'runs.sqlite'), fresh = `${file}.new`; let db = null, failed = null, setAside = null;
  const open = timeout => {
    mkdirSync(root, { recursive: true, mode: 0o700 });
    if (!existsSync(file) && existsSync(fresh)) { rmSync(`${file}-journal`, { force: true }); renameRetry(fresh, file, timeout && 1000); }      // the second half of a rescue. The old journal belongs to the damaged file
    if (process.platform === 'win32' && existsSync(file)) retryLocked(() => closeSync(openSync(file, 'r+')), timeout && 2000);      // a virus scanner holds it: SQLite would open it for reading only
    const s = statSync(file, { throwIfNoEntry: false }); if (s?.isFile() && !s.size) throw damaged();       // nothing in it: the goals of before are gone, and that is said
    db = new DatabaseSync(file, { timeout });
    db.exec(SAFE + 'PRAGMA locking_mode=EXCLUSIVE; PRAGMA journal_mode=TRUNCATE; BEGIN EXCLUSIVE; COMMIT;');
    const v = db.prepare('PRAGMA user_version').get().user_version;
    if (v > VERSION) throw new Error('A newer Strata wrote them. Goals are off in this one.');
    if (!v && !all("SELECT 1 FROM sqlite_master WHERE name='run'").length) db.exec(`BEGIN IMMEDIATE; ${TABLES} PRAGMA user_version=${VERSION}; COMMIT;`);
    if (db.prepare('PRAGMA quick_check(1)').get().quick_check !== 'ok') throw damaged();
    db.exec(PICTURES); mend();
    db.exec(`PRAGMA user_version=${VERSION}`);       // one write: a file that may only be read opens without a word, and a lost number is there again
  };
  /** A run that lost something stops with words. Its goal in work is the one without an end, whatever is left of the run. */
  function mend() {
    let n = 0; if ([['goal', MUTE], ['ask', BAD]].some(([t, bad]) => all(`SELECT 1 FROM ${t} WHERE ${bad} LIMIT 1`).length)) { n++; db.exec(`BEGIN IMMEDIATE; ${MEND} COMMIT;`); }
    for (const { data, open: on, ...own } of all('SELECT * FROM run')) {
      let r; try { r = JSON.parse(data); if (!on) continue; } catch { r = { endedAt: on ? null : 1 }; }
      const holes = ['list', 'checks', 'rules', 'news'].filter(k => !Array.isArray(r[k])), list = holes.includes('list') ? [] : r.list.filter(x => typeof x?.text === 'string');
      const hurt = holes.length || list.length < r.list.length || !['working', 'waiting', 'paused', 'done', 'resting'].includes(r.state) || r.goal === undefined, seq = Math.max(r.seq || 0, all('SELECT max(seq) m FROM goal WHERE run=?', own.id)[0].m);
      const g = all("SELECT id, json_extract(data,'$.from') base FROM goal WHERE run=? AND (? OR id=?) AND json_extract(data,'$.endedAt') IS NULL ORDER BY seq DESC LIMIT 1", own.id, hurt ? 1 : 0, r.goal ?? null)[0];
      const why = hurt ? `The saved list of goals was damaged. Goals, rules and checks of it may be missing. ${g || list.length ? '/goal resume goes on with what is left. Write the rest again' : 'Write the goals and the rules again'}` : r.goal && !g ? 'The saved goal in work was damaged. Its changes are still in your files. Write it again' : null;
      if (!why && r.seq === seq) continue; n++;      // a wrong number alone is only counted again
      put('UPDATE run SET data=? WHERE id=?', JSON.stringify({ ...r, ...own, ...Object.fromEntries(holes.map(k => [k, []])), list, seq, goal: g?.id ?? null, base: r.base ?? g?.base ?? undefined, at: r.at ?? all('SELECT max(n) m FROM goal WHERE run=?', own.id)[0].m ?? undefined, ...(hurt && { lost: data }), ...(why && { state: 'paused', why, since: Date.now(), hurt: true }) }), own.id);
    }
    if (n) log('goals · damaged rows were replaced, the others go on');
  }
  /** One table of a damaged file, as far as it can be read. From both ends: a lost page stops the reading there. */
  function* left(old, table) { for (const way of ['ASC', 'DESC']) try { return yield* old.prepare(`SELECT rowid, * FROM ${table} ORDER BY rowid ${way}`).iterate(); } catch { /* the lost page */ } }
  /** Writes the new file. When that fails, nothing has changed and the next try starts again. -> how many open runs go on, undefined = nothing could be read */
  function rescue() {
    let old, n = 0;
    try {
      rmSync(fresh, { force: true }); db = new DatabaseSync(fresh); db.exec(`${SAFE} PRAGMA journal_mode=MEMORY; BEGIN IMMEDIATE; ${TABLES} ${PICTURES} PRAGMA user_version=${VERSION};`);
      try { old = new DatabaseSync(file, { readOnly: true }); old.enableDefensive?.(false); old.exec('PRAGMA writable_schema=ON'); } catch { /* no database at all */ }      // the pragma: SQLite reads a file whose end is missing only with it, and ignores it in the defensive mode (on by default since Node 24.14)
      for (const t of ['run', 'goal', 'diff', 'ask', 'picture']) { let add; for (const x of left(old, t)) { const k = Object.keys(x); add ??= db.prepare(`INSERT INTO ${t}(${k}) VALUES(${k.map(() => '?')})`); try { n += Number(add.run(...Object.values(x)).changes); } catch (e) { if ((e.errcode & 255) !== 19) throw e; /* else it is there already, or its run or its goal is lost */ } } }
      db.exec(`${MEND} COMMIT;`); mend(); log(`goals · ${n} rows of the damaged file go on`); return n ? all('SELECT count(*) n FROM run WHERE open=1')[0].n : undefined;
    } catch (e) { shut(); rmSync(fresh, { force: true }); throw e; } finally { shut(); old?.close(); }
  }
  /** Takes a chat out of a damaged copy. Where that is not possible the copy goes: what could be read of it, also of other chats, stands in the new file (rescue). */
  function purge(copy, chat) {
    const holds = () => readFileSync(copy).includes(`"chat":${JSON.stringify(chat)}`); if (!holds()) return; let old;
    try { old = new DatabaseSync(copy); old.exec('PRAGMA secure_delete=ON; PRAGMA foreign_keys=ON; PRAGMA journal_mode=MEMORY'); old.prepare('DELETE FROM run WHERE chat=?').run(chat); old.exec('VACUUM'); } catch { /* it cannot be written any more */ } finally { old?.close(); }
    if (holds()) rmSync(copy, { force: true });
  }
  const shut = () => { try { db?.close(); } catch { /* not open */ } db = null; };
  function start(timeout) {
    failed = null;
    try {
      try { open(timeout); } catch (e) {
        shut(); if (!DAMAGED.includes(e.errcode & 255) || !existsSync(file)) throw e;      // SQLite has used up its journal before it sees the damage
        const runs = rescue(); setAside = basename(putAside(file, log, timeout && 1000, runs)); open(timeout);      // the page tells it once
      }
    } catch (e) { shut(); failed = (e.errcode & 255) === 5 ? 'Another Strata window works with the goals. Close it.' : LOCKED.has(e.code) ? 'Another program holds the file of the goals. They go on by themselves as soon as it is free.' : `The goals could not be opened: ${e.message}`; }
    return !failed;
  }
  const all = (sql, ...a) => (db ? db.prepare(sql).all(...a) : []);
  const put = (sql, ...a) => db.prepare(sql).run(...a);
  /** Everything of one step, all or nothing. Calls inside are not nested transactions. */
  let deep = 0;
  function tx(work) {
    if (!db) throw new Error(failed ?? 'The goals are closed.');
    if (deep) return work();
    db.exec('BEGIN IMMEDIATE'); deep = 1;
    try { const out = work(); point('before commit'); db.exec('COMMIT'); point('after commit'); return out; }
    catch (e) { try { db.exec('ROLLBACK'); } catch { /* SQLite did it already. The first error says more */ } throw e; } finally { deep = 0; }
  }
  const RUN = 'SELECT id, chat, folder, data FROM run', GOAL = 'SELECT id, run, seq, data FROM goal';
  const read = x => { if (!x) return null; const { data, ...own } = x; return { ...JSON.parse(data), ...own }; };
  const api = {
    get failed() { return failed; }, get setAside() { return setAside; }, tx,
    /** The other window may be closed now, the disk may be back. True = the rows are there: read them anew. Never waits. */
    retry: () => !failed || start(0),
    runs: (open = true) => all(`${RUN} ${open ? 'WHERE open=1' : ''} ORDER BY rowid`).map(read),
    putRun: r => tx(() => put('INSERT INTO run VALUES(?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET open=excluded.open, data=excluded.data', r.id, r.chat, r.folder, r.endedAt ? 0 : 1, JSON.stringify(r))),
    /** Whole goals: 2,000 of them take 50 ms. For the start, never for a step. */
    goals: run => all(`${GOAL} WHERE run=? ORDER BY seq`, run).map(read),
    putGoal: g => tx(() => put('INSERT INTO goal VALUES(?,?,(SELECT folder FROM run WHERE id=?),?,?,?) ON CONFLICT(id) DO UPDATE SET n=excluded.n, data=excluded.data', g.id, g.run, g.run, g.seq, g.n ?? null, JSON.stringify(g))),
    dropGoal: id => tx(() => put('DELETE FROM goal WHERE id=?', id)),
    goal: id => read(all(`${GOAL} WHERE id=?`, id)[0]),
    run: id => read(all(`${RUN} WHERE id=?`, id)[0]),
    /** Numbers of versions belong to the folder: the highest ever given. */
    top: folder => all('SELECT max(n) m FROM goal WHERE folder=?', folder)[0]?.m ?? 0,
    /** The one step of a checkpoint: run, goal, the text of its change. All or nothing. */
    commit: (run, goal = null, diff = null) => tx(() => {
      api.putRun(run); if (goal) api.putGoal(goal);
      if (diff) {      // the newest changes of a run stay, up to 20 MB (at least the last 100 goals): a list without end does not fill the disk
        put('INSERT OR REPLACE INTO diff VALUES(?,?,?,?)', diff.goal, diff.try, diff.n ?? null, diff.text);
        put('DELETE FROM diff WHERE rowid IN (SELECT id FROM (SELECT d.rowid id, sum(octet_length(text)) OVER (ORDER BY g.seq DESC, try DESC) size FROM diff d JOIN goal g ON g.id=d.goal WHERE run=?) WHERE size>?)', run.id, CHANGES);
      }
    }),
    diff: (goal, nth) => all('SELECT try, n, text FROM diff WHERE goal=? AND try=?', goal, nth)[0] ?? null,
    diffs: () => all('SELECT goal, try, n, text FROM diff ORDER BY goal, try'),
    asks: run => all('SELECT data FROM ask WHERE run=? ORDER BY rowid', run).map(read),
    putAsk: a => tx(() => put('INSERT INTO ask VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET data=excluded.data', a.id, a.run, a.goal ?? null, JSON.stringify(a))),
    /** Pictures that came with goals ({ url, name }). They are big, so they are read only when a session starts. */
    putPictures: (run, ids, images) => tx(() => ids.forEach((id, i) => put('INSERT INTO picture VALUES(?,?,?)', id, run, JSON.stringify(images[i])))),
    pictures: ids => ids.flatMap(id => all('SELECT data FROM picture WHERE id=?', id)).map(x => JSON.parse(x.data)),
    dropPictures: (run, keep = []) => tx(() => { for (const { id } of all('SELECT id FROM picture WHERE run=?', run)) if (!keep.includes(id)) put('DELETE FROM picture WHERE id=?', id); }),
    /** The chat was deleted: its runs, goals, changes and questions go, also out of damaged copies. */
    forget(chat) { tx(() => put('DELETE FROM run WHERE chat=?', chat)); for (const f of readdirSync(root)) if (f.startsWith(basename(file) + '.damaged-') && !f.endsWith('-journal')) purge(join(root, f), chat); },
    close: shut,
  };
  if (!start(1000)) log(`goals · ${failed}`);
  return api;
}
