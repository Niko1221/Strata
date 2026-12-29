// A person and goals at work in one folder, at random: he types in quiet moments and while a command runs, goals write, fail and are reached, looks end without a goal,
// he clicks on versions, undoes, brings texts back, and the app is killed in the middle of any of these. What must hold is written at each check.
// SEEDS=0-200 node --test tests/goal-saves-random.test.mjs goes through more than the twenty of a normal run. A red seed prints what was done.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { Saves } from '../server/agent/project-saves.mjs';
import { createCheckpoints } from '../server/agent/goal-checkpoint.mjs';
import { openRows } from './goal-checkpoint-life.mjs';
function wipe(p) { const s = fs.lstatSync(p, { throwIfNoEntry: false }); if (!s) return; if (s.isDirectory()) { for (const n of fs.readdirSync(p)) wipe(join(p, n)); fs.rmdirSync(p); } else fs.unlinkSync(p); }
// Nothing here waits for the disk: the app is killed, not the PC.
const { exec } = DatabaseSync.prototype; DatabaseSync.prototype.exec = function (q) { return exec.call(this, q.replaceAll('synchronous=FULL', 'synchronous=OFF').replaceAll('journal_mode=TRUNCATE', 'journal_mode=MEMORY')); }; fs.fsyncSync = () => {}; syncBuiltinESMExports();
// A program that holds a file: it can be read, nothing takes its place.
let held = null; const { renameSync, unlinkSync } = fs, free = p => { if (held && String(p).replaceAll('\\', '/').endsWith('/Projekt ü/' + held)) throw Object.assign(Error('held'), { code: 'EBUSY', syscall: 'rename' }); }; fs.renameSync = (a, b) => { free(a); free(b); renameSync(a, b); }; fs.unlinkSync = p => { free(p); unlinkSync(p); }; syncBuiltinESMExports();
const undo = (s, run) => JSON.stringify([s.versions().find(v => v.n === -1), run.before]);      // another one after each going back
const OUT = 'bin/e.ps1', FILES = ['a.txt', 'b.txt', 'sub/c.txt', 'new.js', '.gitignore', 'app.csproj', OUT], sha = t => createHash('sha256').update(t).digest('hex');

async function play(seed, steps = 40) {
  let r = seed * 7919 + 1; const rnd = k => ((r = Math.imul(r, 1103515245) + 12345 & 0x7fffffff) >> 16) % k, log = [];
  const base = fs.mkdtempSync(join(tmpdir(), 'r-')), root = join(base, 'Projekt ü'); fs.mkdirSync(root);
  const get = f => (fs.existsSync(join(root, f)) ? fs.readFileSync(join(root, f), 'utf8') : null), put = (f, x) => { if (x === null) wipe(join(root, f)); else { fs.mkdirSync(dirname(join(root, f)), { recursive: true }); fs.writeFileSync(join(root, f), x); } }, disk = () => Object.fromEntries(FILES.map(f => [f, get(f)]));
  let s, rows, C, run, kill = 0, dead = false, mid = null; const step = name => { if (mid && !--mid.n) { const { t } = mid, f = FILES.find(x => name === 'moved ' + x) ?? mid.f; mid = null; if (f !== held) { Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 20); put(f, t); typed[f] = { text: t, clock: ++clock }; log.push(`  he saves ${f} at ${name}`); } } if (dead ||= !!kill && !--kill) throw Object.assign(Error('killed at ' + name), { killed: name }); };      // a dead app writes nothing more, also not in a catch
  const open = () => { dead = false; rows = openRows(join(base, 'runs.sqlite'), step); s = new Saves(join(base, 'x.db'), root, { reserve: 0, patience: 20, step }); C = createCheckpoints({ rows, saves: () => s, step }); run = rows.run('r1') ?? { id: 'r1', folder: root }; }, close = () => { kill = 0; rows.close(); try { s.db.close(); } catch { /* closed */ } };
  /** The rows of the last look, without the stamps of the files. */
  const book = () => Object.fromEntries([...s.now].filter(([p]) => !p.endsWith('/')).map(([p, { hash, who, pat, wat, cmd, phash }]) => [p, { hash, who, pat, wat, cmd, phash }]).sort((a, b) => (a[0] < b[0] ? -1 : 1)));
  // Goals write .gitignore and project files that name bin/: that changes nothing for his file there.
  const some = () => FILES[rnd(FILES.length)];
  const texts = new Set(), stood = () => { for (const f of FILES) { const t = get(f); if (t !== null) texts.add(t); } };      // every text that stood on the disk at a look
  const typed = {}, states = new Map(); let clock = 0, back = null, goal = null, n = 0, last = FILES[0];
  /** A version is what stood there, and when. The later words of the person are never undone. */
  const keep = v => states.set(v, { files: disk(), clock }), later = (v, f) => (typed[f]?.clock > states.get(v).clock ? typed[f].text : states.get(v).files[f]);
  const same = (v, why) => { for (const f of FILES) assert.equal(get(f), later(v, f), `${why}: ${f}, version ${v}`); };
  /** What an act took from the disk is offered to the person. */
  const offered = (was, why, c0) => { const l = s.replaced().map(x => x.path + '|' + s.text(x.id)); for (const f of FILES) if (was[f] !== null && was[f] !== get(f) && !(typed[f]?.clock > c0)) assert.ok(l.includes(f + '|' + was[f]), `${why}: '${was[f]}' of ${f} is not offered`); };
  /** He is never so fast that his text has the stamps of what the app has just written. An act, now and then killed in the middle, or a file is held for a time, or the person saves a file while it runs. Then the app starts again and goes on, as the host does. `did` = is it done? */
  const once = async (work, did) => {
    stood(); if (!rnd(3)) kill = 1 + rnd(22); else if (!rnd(4)) { held = FILES[rnd(FILES.length)]; log.push(`  ${held} is held`); } if (!rnd(4)) mid = { n: 1 + rnd(18), f: some(), t: `person, during an act ${seed} ${log.length}` };
    try { const x = await work(); if (!x.ok) assert.deepEqual([x.code, x.locked], ['LOCKED', [held]]); if (x.ok || !held) return; } catch (e) { if (!e.killed) throw e; log.push(e.message); close(); open(); } finally { kill = 0; held = null; }
    assert.equal((await C.carry(run)).ok, true); if (!did()) assert.equal((await work()).ok, true);
  }, act = async (work, did) => {
    await once(work, did); mid = null; if (!rnd(4)) { close(); open(); log.push('  a new start'); }
  };
  try {
    for (const f of FILES.slice(0, 3)) put(f, 'v0 ' + f); open(); keep(0); stood(); await C.start(run);
    for (let i = 0; i < steps; i++) {
      const k = rnd(14), f = rnd(3) ? last : some(); last = f; mid = null; const c0 = clock;
      if (k < 3) { const t = rnd(6) ? `person ${seed} ${i}` : null, was = get(f); put(f, t); s.look(); if (was !== t) typed[f] = { text: t, clock: ++clock }; stood(); log.push(`${i} types ${f}${t ? '' : ' (deletes)'}`); }
      else if (k < 7) {
        if (!goal) { goal = { id: 'g' + ++n, text: 'g' + n, from: run.base, tries: [{}], state: 'working' }; rows.commit(run, goal); }
        const t = f === '.gitignore' && rnd(2) ? '*.txt\nsub/\n' + 'bin/\n' : rnd(7) ? `goal ${n} ${i}` : null, his = !rnd(4) ? some() : null;
        if (rnd(2)) { s.touch(f, false); put(f, t); s.touch(f, true); if (t !== null) texts.add(t); } else { s.before('c'); put(f, t); if (!rnd(9)) put('sub/pyvenv.cfg', 'venv'); if (his) put(his, `person, during a command ${seed} ${i}`); s.after('c'); stood(); } log.push(`${i} g${n} writes ${f}${t ? '' : ' (deletes)'}${his ? `, he saves ${his}` : ''}`);
      } else if (k < 9 && (goal || rnd(2))) {                              // the goal fails, or a look ends without a goal: its work goes back
        s.look(); const g = goal, was = disk(), books = book(), b = run.base, look = !g; if (look) { s.before('c'); put(f, `look ${i}`); s.after('c'); was[f] = get(f); Object.assign(books, book()); }
        await act(() => (look ? C.clear(run) : C.takeBack(run, g, { state: 'parked' })), () => (look ? !!run.before && run.before < -1000 && !run.clicked && s.versions().some(v => v.n === run.before) && !states.has(run.before) : rows.goal(g.id).state === 'parked'));
        const v = run.before; if (v !== b) states.set(v, { files: was, clock: c0 }); log.push(`${i} ${look ? 'look' : 'g' + n} goes back to ${b}, aside ${v}`); same(b, 'a take back'); offered(was, 'a take back', c0); if (!look || (was[f] !== later(b, f) && clock === c0)) assert.ok(v < -1000 && v !== b, 'the undo stands on the state that was set aside'); back = { files: was, book: books, base: v, clock: c0 }; goal = null; if (!look) assert.equal(rows.goal(g.id).state, 'parked');
      } else if (k === 9 && goal) {
        const g = goal; s.look(); s.save(-2); const was = disk(); await act(() => { if (!s.versions().some(v => v.n === -2)) s.save(-2); return C.reach(run, g, { state: 'reached' }); }, () => rows.goal(g.id).state === 'reached'); states.set(run.base, { files: was, clock: c0 }); same(run.base, 'reached'); log.push(`${i} g${n} reached: ${run.base}`); goal = null;
      } else if (k < 12 && k > 9) {
        const have = s.versions().map(v => v.n).filter(v => v >= 0 || v < -1000).filter(v => states.has(v)), v = have[rnd(have.length)], id = 'click ' + i, was = disk(), b = run.base; s.look(); const books = book(), before = undo(s, run);
        await act(() => C.goTo(run, v, { id }), () => run.did?.includes(id)); log.push(`${i} click ${v}`); assert.equal(run.base, v); same(v, 'a click'); offered(was, 'a click', c0);
        if (undo(s, run) !== before) back = { files: was, book: books, base: b, clock: c0 }; else assert.ok(v === b && FILES.every(p => was[p] === later(v, p) || typed[p]?.clock > c0), 'only a click on the version on which the folder stands leaves the undo alone');
      } else if (k === 12 && back) {
        s.look(); const was = disk(), books = book(), b = run.base, id = 'undo ' + i, quiet = !back.touched && Object.values(typed).every(t => t.clock <= back.clock);
        await act(() => C.goTo(run, -1, { id }), () => run.did?.includes(id)); log.push(`${i} undo`); assert.equal(run.base, back.base);
        for (const p of FILES) assert.equal(get(p), typed[p]?.clock > back.clock ? typed[p].text : back.files[p], 'undo: ' + p); offered(was, 'undo', c0); if (quiet && clock === c0) assert.deepEqual(book(), back.book, 'undo gives back the rows too');
        const one = [disk(), book()], first = back; back = { files: was, book: books, base: b, clock: c0 };
        if (rnd(2) && clock === c0) { await C.goTo(run, -1, { id: id + 'b' }); assert.deepEqual([disk(), book(), run.base], [was, books, b], 'undo of the undo'); await C.goTo(run, -1, { id: id + 'c' }); assert.deepEqual([disk(), book(), run.base], [...one, first.base], 'undo three times'); }
      } else if (k === 13) {
        const list = s.replaced(); if (!list.length) continue; const x = list[rnd(list.length)], t = String(s.text(x.id)), id = 'bring ' + i, had = s.versions().map(v => v.n), b = [run.base, run.before]; s.look(); const was = disk();
        const his = () => typed[x.path]?.clock > c0; await act(() => C.bring(run, x.id, { id }).catch(e => { if (e.code !== 'WAY' || !his()) throw e; return { ok: true }; }), () => his() || get(x.path) === t); log.push(`${i} brings ${x.path} back`); offered(was, 'bring', c0); if (!his()) { assert.equal(get(x.path), t); typed[x.path] = { text: t, clock: ++clock }; } assert.deepEqual([s.versions().map(v => v.n), [run.base, run.before]], [had, b], 'versions and undo as they were');
      } else continue;
      if (k >= 3 && k < 7 && back) back.touched = true;                    // work since then: its rows are new ones
      for (const t of texts) assert.ok(s.db.prepare("SELECT 1 FROM blob WHERE hash=?1 AND (hash IN (SELECT hash FROM file) OR hash IN (SELECT hash FROM seen))").get(sha(t)), `'${t}' stood on the disk and is nowhere`);
      assert.equal(run.op ?? null, null); assert.deepEqual(fs.readdirSync(root).filter(x => x.startsWith('.strata')), []);
    }
  } catch (e) { e.message = `seed ${seed}: ${e.message}\n${log.slice(-14).join('\n')}`; console.log(e.message); throw e; } finally { close(); wipe(base); }
}
const [from, to] = (process.env.SEEDS ?? '0-20').split('-').map(Number);
test(`a person and goals at random, seeds ${from} to ${to}`, async () => { for (let seed = from; seed < to; seed++) await play(seed); });

/** The same with names that stand in each other's way: a file that becomes a folder and back, a folder whose name changes only in case. The whole tree is compared. */
const NAMES = ['a', 'a/x.txt', 'Docs/r.txt', 'docs/r.txt', 'docs/s.txt', 'b.txt', 'B.txt', 'sub/c/d.txt', 'sub/c'];
async function clash(seed, steps = 40) {
  let r = seed * 6151 + 3; const rnd = k => ((r = Math.imul(r, 1103515245) + 12345 & 0x7fffffff) >> 16) % k, log = [], base = fs.mkdtempSync(join(tmpdir(), 'r-')), root = join(base, 'p'); fs.mkdirSync(root);
  const tree = () => Object.fromEntries(fs.readdirSync(root, { recursive: true, withFileTypes: true }).filter(e => e.isFile()).map(e => [join(e.parentPath, e.name).slice(root.length + 1).replaceAll('\\', '/'), fs.readFileSync(join(e.parentPath, e.name), 'utf8')]).sort((a, b) => (a[0] < b[0] ? -1 : 1)));
  const put = (f, x) => { const parts = f.split('/'); for (let i = 1; i <= parts.length; i++) { const p = join(root, ...parts.slice(0, i)), s = fs.lstatSync(p, { throwIfNoEntry: false }); if (s && (i < parts.length) !== s.isDirectory()) wipe(p); } if (x === null) return wipe(join(root, f)); fs.mkdirSync(dirname(join(root, f)), { recursive: true }); fs.writeFileSync(join(root, f), x); };
  const change = (who, i) => { const f = NAMES[rnd(NAMES.length)], k = rnd(8), [x, y] = rnd(2) ? ['Docs', 'docs'] : ['docs', 'Docs']; if (k === 1) { if (fs.existsSync(join(root, x))) fs.renameSync(join(root, x), join(root, y)); } else put(f, k ? `${who} ${seed} ${i}` : null); log.push(`${i} ${who} ${k === 1 ? `renames ${x}` : `${k ? 'writes' : 'deletes'} ${f}`}`); };
  let s, rows, C, run, kill = 0, dead = false; const step = n => { if (dead ||= !!kill && !--kill) throw Object.assign(Error('killed at ' + n), { killed: n }); };
  const open = () => { dead = false; rows = openRows(join(base, 'runs.sqlite'), step); s = new Saves(join(base, 'x.db'), root, { reserve: 0, patience: 20, step }); C = createCheckpoints({ rows, saves: () => s, step }); run = rows.run('r1') ?? { id: 'r1', folder: root }; }, close = () => { kill = 0; rows.close(); try { s.db.close(); } catch { /* closed */ } };
  const texts = new Set(), stood = () => { for (const t of Object.values(tree())) texts.add(t); }, states = new Map(); let clock = 0, back = null, goal = null, n = 0, moved = false;
  const act = async (work, did) => { stood(); if (!rnd(3)) kill = 1 + rnd(26); try { const x = await work(); kill = 0; return x; } catch (e) { if (!e.killed) throw e; log.push(e.message); } close(); open(); assert.equal((await C.carry(run)).ok, true); if (!did()) return work(); };
  try {
    put('a', 'v0 a'); put('Docs/r.txt', 'v0 r'); put('b.txt', 'v0 b'); put('sub/c/d.txt', 'v0 d'); open(); await C.start(run); states.set(run.base, { tree: tree(), clock });
    for (let i = 0; i < steps; i++) {
      const k = rnd(12);
      if (k < 2) { change('person', i); s.look(); clock++; moved = true; }
      else if (k < 6) { if (!goal) { goal = { id: 'g' + ++n, text: 'g', from: run.base, tries: [{}], state: 'working' }; rows.commit(run, goal); } s.before('c'); for (let j = 0; j <= rnd(3); j++) change('goal' + n, i); s.after('c'); moved = true; }
      else if (k < 8 && goal) { s.look(); const g = goal, was = tree(), b = run.base; await act(() => C.takeBack(run, g, { state: 'parked' }), () => rows.goal(g.id).state === 'parked'); log.push(`${i} goes back to ${b}`); if (run.before !== b) states.set(run.before, { tree: was, clock }); if (states.get(b).clock === clock) assert.deepEqual(tree(), states.get(b).tree, 'take back to ' + b); back = { tree: was, base: run.before }; moved = false; goal = null; }
      else if (k === 8 && goal) { s.look(); const g = goal, was = tree(); await act(() => { if (!s.versions().some(v => v.n === -2)) s.save(-2); return C.reach(run, g, { state: 'reached' }); }, () => rows.goal(g.id).state === 'reached'); states.set(run.base, { tree: was, clock }); assert.deepEqual(tree(), was); log.push(`${i} reached ${run.base}`); goal = null; }
      else if (k === 9 || k === 10) { s.look(); const have = s.versions().map(v => v.n).filter(v => states.has(v)), v = have[rnd(have.length)], was = tree(), b = run.base, id = 'c' + i, before = undo(s, run); await act(() => C.goTo(run, v, { id }), () => run.did?.includes(id)); log.push(`${i} click ${v}`); if (states.get(v).clock === clock) assert.deepEqual(tree(), states.get(v).tree, 'click ' + v); if (undo(s, run) !== before) { back = { tree: was, base: b }; moved = false; } else assert.deepEqual([v, tree()], [b, was], 'nothing was to do'); }
      else if (k === 11 && back && !moved) { const was = tree(), b = run.base, id = 'u' + i; await act(() => C.goTo(run, -1, { id }), () => run.did?.includes(id)); log.push(`${i} undo`); assert.deepEqual([tree(), run.base], [back.tree, back.base], 'undo'); back = { tree: was, base: b }; }
      else continue;
      stood(); for (const t of texts) assert.ok(s.db.prepare("SELECT 1 FROM blob WHERE hash=?1 AND (hash IN (SELECT hash FROM file) OR hash IN (SELECT hash FROM seen))").get(sha(t)), `'${t}' is nowhere`);
      s.look(); assert.deepEqual(Object.fromEntries(s.list().sort((a, b) => (a[0] < b[0] ? -1 : 1))), Object.fromEntries(Object.entries(tree()).map(([p, t]) => [p, sha(t)])), 'the last look is the disk');
    }
  } catch (e) { e.message = `seed ${seed}: ${e.message}\n${log.slice(-14).join('\n')}`; throw e; } finally { close(); wipe(base); }
}
// Where Docs and docs are two folders the names do not clash. 38, 82 and 135 were red once.
test(`names in each other's way, at random, seeds ${from} to ${to}`, { skip: process.platform === 'win32' ? false : 'only where names in other case are the same' }, async () => { for (const seed of [...Array.from({ length: Math.min(to - from, 1000) }, (_, i) => from + i), ...(process.env.SEEDS ? [] : [38, 82, 135])]) await clash(seed); });
