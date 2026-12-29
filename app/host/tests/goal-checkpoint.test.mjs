// Rows and versions together: a kill at every step, a held file, a going back by the person, a folder that is too big, a store that is gone.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { syncBuiltinESMExports } from 'node:module';
import fs from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { Saves } from '../server/agent/project-saves.mjs';
import { createCheckpoints } from '../server/agent/goal-checkpoint.mjs';
import { createPoints } from '../server/agent/goal-points.mjs';
import { placed } from '../server/agent/goal-view.mjs';
import { live, openRows } from './goal-checkpoint-life.mjs';
const LIFE = join(import.meta.dirname, 'goal-checkpoint-life.mjs');
function wipe(p) { const s = fs.lstatSync(p, { throwIfNoEntry: false }); if (!s) return; if (s.isDirectory()) { for (const n of fs.readdirSync(p)) wipe(join(p, n)); fs.rmdirSync(p); } else fs.unlinkSync(p); }
const process1 = (base, at) => spawnSync(process.execPath, ['--no-warnings', LIFE, base], { env: { ...process.env, KILL_AT: String(at) }, encoding: 'utf8' });
function end(base) {
  const root = join(base, 'Projekt ü'), rows = openRows(join(base, 'runs.sqlite')), s = new Saves(join(base, 'x.db'), root, { reserve: 0 });
  try { const { op, base: at, startVersion, unclean, ...run } = rows.run('r1'); return { files: Object.fromEntries(fs.readdirSync(root).sort().map(f => [f, fs.readFileSync(join(root, f), 'utf8')])), versions: s.versions().map(v => v.n), op, at, startVersion, goals: ['g1', 'g2'].map(id => { const g = rows.goal(id); return [g.state, g.n, g.label, g.tries.length]; }), diffs: rows.diffs().map(d => [d.goal, d.try, d.n, d.text]), clean: s.list().every(([p, h]) => true) }; } finally { rows.close(); s.close(); }
}
const place = (t, first = () => {}) => { const base = fs.mkdtempSync(join(tmpdir(), 'k-')); t.after(() => { first(); wipe(base); }); return base; };

/** The first life is cut at step `at`, every second one is cut again soon after its next start. */
async function sweep(t, part, parts) {
  const free = place(t), total = (await live(free)).steps, want = end(free);
  assert.deepEqual(want.goals, [['reached', 1, 'proved', 1], ['reached', 2, 'proved', 2]]); assert.equal(want.files['mine.txt'], 'typed during goal 2'); assert.deepEqual(want.versions.filter(n => n >= 0), [0, 1, 2]); assert.ok(total > 60, String(total));
  for (let at = 1 + part; at <= total; at += parts) { const base = place(t), { killed } = await live(base, at); assert.ok(killed, String(at)); if (at % 8 < 4) await live(base, 1 + at % 7); await live(base); assert.deepEqual(end(base), want, `ended at step ${at}: ${killed}`); }
}
// Every fourth step takes long enough on a busy PC. SWEEP=full node --test goal-checkpoint.test.mjs goes through all of them, before a release.
for (const part of process.env.SWEEP ? [0, 1, 2, 3] : [0]) test(`ended at many steps, and once more at the next start: always the same end (${part})`, t => sweep(t, part, 4));
test('really killed at a few steps: the same end', t => {
  const free = place(t); assert.equal(process1(free, 0).status, 0); const want = end(free);
  for (const at of [9, 34, 61]) { const base = place(t); assert.notEqual(process1(base, at).status, 0); const r = process1(base, 0); assert.equal(r.status, 0, r.stderr); assert.deepEqual(end(base), want, `killed at ${at}`); }
});
function open(t, o = {}) {
  const base = place(t, () => { rows.close(); s.close(); }), root = join(base, 'Projekt ü'); fs.mkdirSync(root); const rows = openRows(join(base, 'runs.sqlite')), s = new Saves(join(base, 'x.db'), root, { reserve: 0, patience: 200, ...o }); let time = 1e12;
  const run = { id: 'r1', folder: root }, C = createCheckpoints({ rows, saves: () => s, now: () => time });
  const goal = id => { const g = { id, text: id, from: run.base, under: run.at, tries: [{}], state: 'working' }; rows.commit(run, g); return g; }, put = (f, x) => fs.writeFileSync(join(root, f), x), work = (f, x) => { s.before('c'); put(f, x); s.after('c'); s.save(-2, { pinned: [-2, run.base] }); };
  return { root, rows, s, run, C, goal, put, work, get: f => fs.existsSync(join(root, f)) ? fs.readFileSync(join(root, f), 'utf8') : null, later: ms => { time += ms; }, nums: () => s.versions().map(v => v.n),
    back: () => s.replaced().map(r => r.path + (r.maybe ? ' ?' : '')).sort(), bring: (f, text) => { const r = s.replaced().find(r => r.path === f && (!text || String(s.text(r.id)) === text)); return C.bring(run, r.id); } };
}
/** The versions that are not in the folder. */
const taken = (x, run = x.run) => placed(x.rows.goals(run.id), run.at).filter(g => g.gone).map(g => g.n);
const HOUR = 'one hour of the person', tool = (x, f, text) => { x.s.touch(f, false); x.put(f, text); x.s.touch(f, true); };
const reached = { state: 'reached', label: 'proved' };
/** Another program has the file open for itself alone. No other system than Windows knows that: there the file system answers EBUSY for this one file, as it does for a mounted one. */
async function hold(file) {
  if (process.platform === 'win32') {
    const p = spawn('powershell.exe', ['-NoProfile', '-Command', `$f=[IO.File]::Open('${file}','Open','Read','None'); 'held'; Start-Sleep 40`], { windowsHide: true }); await new Promise(r => p.stdout.once('data', r));
    return () => new Promise(r => { p.once('exit', r); p.kill(); });
  }
  const real = { renameSync: fs.renameSync, unlinkSync: fs.unlinkSync };
  for (const [name, f] of Object.entries(real)) fs[name] = (...a) => { if (a.includes(file)) throw Object.assign(Error('EBUSY: ' + file), { code: 'EBUSY', syscall: name.slice(0, -4) }); return f(...a); };
  syncBuiltinESMExports(); return async () => { Object.assign(fs, real); syncBuiltinESMExports(); };
}
test('a file is held: wait, then everything else goes back and the file is named', async t => {
  const x = open(t); x.put('a.txt', 'v0'); x.put('report.txt', 'v0'); await x.C.start(x.run); const g = x.goal('g1'); x.work('a.txt', 'bad'); x.work('report.txt', 'bad');
  const free = await hold(join(x.root, 'report.txt'));
  try {
    let r = await x.C.takeBack(x.run, g, { state: 'parked', why: 'x' }); if (process.env.SHOW) console.log(JSON.stringify(r), x.get('a.txt'), JSON.stringify(x.run.kept)); assert.deepEqual([r.ok, r.locked], [false, ['report.txt']]); assert.equal(x.get('a.txt'), 'bad'); assert.ok(x.run.op);
    x.later(600_000); r = await x.C.carry(x.run); assert.equal(r.ok, true); assert.equal(x.get('a.txt'), 'v0'); assert.ok(x.run.kept.some(k => k.path === 'report.txt')); assert.equal(x.run.op, null); assert.equal(x.rows.goal('g1').state, 'parked');
  } finally { await free(); }
});
test('the person goes back to version 1, the next goal gets a new number, undo brings all back', async t => {
  const x = open(t); x.put('a.txt', 'v0'); await x.C.start(x.run); for (let n = 1; n <= 5; n++) { const g = x.goal('g' + n); x.work('a.txt', 'v' + n); await x.C.reach(x.run, g, reached); }
  assert.deepEqual(x.nums(), [0, 1, 3, 4, 5]); await x.C.goTo(x.run, 3); assert.equal(x.get('a.txt'), 'v3'); assert.equal(x.run.base, 3); assert.deepEqual(taken(x), [4, 5]); await x.C.goTo(x.run, -1); assert.deepEqual(taken(x), [], 'undo brings the goals back too'); assert.equal(x.get('a.txt'), 'v5'); assert.equal(x.run.base, 5);
  await x.C.goTo(x.run, 3); const g = x.goal('g6'); assert.equal(g.from, 3); x.work('a.txt', 'v6'); await x.C.reach(x.run, g, reached); assert.equal(g.id && x.rows.goal('g6').n, 6); assert.deepEqual(x.nums(), [-1, 0, 1, 3, 5, 6], '5 is the base of an undo');
});
test('a second run in the folder keeps its own start and never uses a number twice', async t => {
  const x = open(t); x.put('a.txt', 'v0'); await x.C.start(x.run); const g = x.goal('g1'); x.work('a.txt', 'v1'); await x.C.reach(x.run, g, reached); x.put('a.txt', 'typed between'); x.run.endedAt = 1; x.rows.putRun(x.run); const two = { id: 'r2', folder: x.root }; const r = await x.C.start(two); assert.ok(r.n < -1000); assert.equal((await x.C.start(two)).n, r.n);
  const h = { id: 'h1', text: 'h', from: two.base, tries: [{}], state: 'working' }; x.rows.commit(two, h); x.work('a.txt', 'bad'); await x.C.takeBack(two, h, { state: 'parked' }); assert.equal(x.get('a.txt'), 'typed between'); assert.ok(x.rows.diffs().some(d => d.goal === 'h1' && /-typed between\n\+bad/.test(d.text)));
});
test('a part keeps the number of its goal, a bad part goes back to the part before', async t => {
  const x = open(t); x.put('p.txt', '0'); await x.C.start(x.run); const g = x.goal('g1'); x.work('p.txt', '1'); await x.C.reach(x.run, g, { state: 'working', parts: 1 }); let now = x.rows.goal('g1'); assert.deepEqual([now.n, now.from, x.run.base], [1, 0, 1]);
  x.work('p.txt', '1 and 2'); await x.C.reach(x.run, now, { state: 'working', parts: 2 }); now = x.rows.goal('g1'); assert.equal(now.n, 1); x.work('p.txt', 'broken'); await x.C.takeBack(x.run, now, { state: 'kept', why: 'steps' }); assert.equal(x.get('p.txt'), '1 and 2'); assert.equal(x.run.base, 1);
});
test('a folder that is too big, and a store that is gone', async t => {
  const x = open(t, { maxFiles: 5 }); for (let i = 0; i < 9; i++) x.put(`f${i}.txt`, 'x'); assert.equal((await x.C.start(x.run)).unsaved.code, 'TOO_MANY'); assert.equal(x.run.base, null); assert.equal(await x.C.fits(x.run), true);
  const y = open(t); y.put('a.txt', 'v0'); await y.C.start(y.run); y.run.base = 7; assert.equal(await y.C.fits(y.run), false);
});
test('a click that cannot be done leaves nothing open: a version that is gone, a running command, a damaged copy', async t => {
  const x = open(t); x.put('a.txt', 'v0'); await x.C.start(x.run); for (let n = 1; n <= 5; n++) { const g = x.goal('g' + n); x.work('a.txt', 'v' + n); await x.C.reach(x.run, g, reached); }
  await assert.rejects(x.C.goTo(x.run, 2), /Version 2 is not kept/); assert.equal(x.run.op ?? null, null); await assert.rejects(x.C.goTo(x.run, -1), /nothing to undo/);
  x.s.before('c'); await assert.rejects(x.C.goTo(x.run, 3), /command/); x.s.after('c'); assert.equal(x.rows.run('r1').op, null); assert.equal(x.run.base, 5);
  const h = x.s.list(4)[0][1]; x.s.db.prepare("UPDATE blob SET bytes=x'00', packed=0 WHERE hash=?").run(h); await assert.rejects(x.C.goTo(x.run, 4), /a\.txt is damaged/); assert.equal(x.run.op, null); assert.equal(x.get('a.txt'), 'v5'); assert.deepEqual(taken(x), []); assert.equal((await x.C.goTo(x.run, 3)).ok, true); assert.equal(x.get('a.txt'), 'v3');
});
test('a version that can no longer be read does not hold the run: the row says it, and the person can go elsewhere', async t => {
  const x = open(t); x.put('a.txt', 'v0'); await x.C.start(x.run); const hurt = v => x.s.db.prepare("UPDATE blob SET bytes=x'00', packed=0 WHERE hash=(SELECT hash FROM file WHERE n=? AND path='a.txt')").run(v);
  let g = x.goal('g1'); hurt(0); x.work('a.txt', 'v1'); assert.equal((await x.C.reach(x.run, g, reached)).ok, true); assert.match(x.rows.diffs()[0].text, /damaged/);
  g = x.goal('g2'); hurt(1); x.work('a.txt', 'bad'); await assert.rejects(x.C.takeBack(x.run, g, { state: 'parked' }), /damaged/); assert.equal(x.run.op.do, 'back'); assert.equal(x.get('a.txt'), 'bad');
  g = { id: 'g3', text: 'g3', from: 1, tries: [{}], state: 'working' }; const n = x.run.op.aside; assert.equal((await x.C.goTo(x.run, n)).ok, true); assert.equal(x.rows.goal('g2').state, 'parked'); assert.equal(x.run.base, n); assert.equal(await x.C.fits(x.run), true);
});
test('a held file and a click: the click does not wait, and the act before it is finished first', async t => {
  const x = open(t); x.put('a.txt', 'v0'); x.put('r.txt', 'v0'); await x.C.start(x.run); let g = x.goal('g1'); x.work('a.txt', 'v1'); await x.C.reach(x.run, g, reached); g = x.goal('g2'); x.work('r.txt', 'bad');
  const free = await hold(join(x.root, 'r.txt'));
  try { assert.equal((await x.C.takeBack(x.run, g, { state: 'parked' })).ok, false); const id = x.run.op.id, r = await x.C.takeBack(x.run, x.goal('g9'), { state: 'parked' }); assert.equal(r.ok, false); assert.equal(x.run.op.id, id, 'the open act is not lost'); await x.C.goTo(x.run, 0); }
  finally { await free(); }
  assert.equal((await x.C.carry(x.run)).ok, true); assert.equal(x.get('a.txt') + x.get('r.txt'), 'v0v0'); assert.equal(x.rows.goal('g2').state, 'parked'); assert.equal(x.run.op, null); assert.equal(x.run.base, 0);
});
test('an undo that a held file stopped, clicked again when it is free, is that undo and not one more', async t => {
  const x = open(t); x.put('a.txt', 'v0'); await x.C.start(x.run); await goals(x, 1, 2); await x.C.goTo(x.run, 1); const free = await hold(join(x.root, 'a.txt')); try { assert.equal((await x.C.goTo(x.run, -1)).ok, false); } finally { await free(); }
  assert.equal((await x.C.goTo(x.run, -1)).ok, true); assert.deepEqual(base(x), ['v2', 2, []]);
});
test('a failed goal of a cleared list whose file is held stays open until the file is free; only a click is over at once', async t => {
  const x = open(t); x.put('a.txt', 'v0'); await x.C.start(x.run); const g = x.goal('g1'); x.work('a.txt', 'bad'); const free = await hold(join(x.root, 'a.txt')); try { x.run.endedAt = 1; assert.equal((await x.C.takeBack(x.run, g, { state: 'parked' })).ok, false); assert.equal(x.run.op?.do, 'back'); } finally { await free(); }
  assert.equal((await x.C.carry(x.run)).ok, true); assert.deepEqual([x.get('a.txt'), x.run.op, x.rows.goal('g1').state], ['v0', null, 'parked']);
});
test('two clicks at the same moment, and undo of an undo with its goals', async t => {
  const x = open(t); x.put('a.txt', 'v0'); await x.C.start(x.run); for (let n = 1; n <= 4; n++) { const g = x.goal('g' + n); x.work('a.txt', 'v' + n); await x.C.reach(x.run, g, reached); }
  const [a, b, c] = await Promise.all([x.C.goTo(x.run, 2, { id: 'one' }), x.C.goTo(x.run, 2, { id: 'one' }), x.C.carry(x.run)]); assert.deepEqual([a.ok, b.again, c.ok], [true, true, true]); assert.deepEqual(taken(x), [3, 4]);
  await x.C.goTo(x.run, -1); assert.deepEqual([x.get('a.txt'), x.run.base, taken(x)], ['v4', 4, []]); await x.C.goTo(x.run, -1); assert.deepEqual([x.get('a.txt'), x.run.base, taken(x)], ['v2', 2, [3, 4]]);
});
test('the start of a second run: only its own goals are gone, and its first version is kept', async t => {
  const x = open(t); x.put('a.txt', 'v0'); await x.C.start(x.run); let g = x.goal('g1'); x.work('a.txt', 'v1'); await x.C.reach(x.run, g, reached); x.run.endedAt = 1; x.rows.putRun(x.run);
  const two = { id: 'r2', folder: x.root }; await x.C.start(two); for (let n = 2; n <= 7; n++) { g = { id: 'h' + n, text: 'h', from: two.base, tries: [{}], state: 'working' }; x.rows.commit(two, g); x.s.before('c'); x.put('a.txt', 'v' + n); x.s.after('c'); x.s.save(-2, { pinned: [-2, two.base, two.first] }); await x.C.reach(two, g, reached); }
  assert.deepEqual(x.nums().filter(n => n > 0), [1, 2, 5, 6, 7]); await x.C.goTo(two, two.startVersion); assert.equal(x.get('a.txt'), 'v1'); assert.deepEqual([taken(x, two), taken(x)], [[2, 3, 4, 5, 6, 7], []]);
});
test('files that a command changed are offered after a take back; one that the person brings back is his', async t => {
  const x = open(t); x.put('notes.txt', 'v0'); await x.C.start(x.run); const g = x.goal('g1'); x.s.before('c'); x.put('notes.txt', HOUR); x.put('out.txt', 'made'); x.s.after('c'); await x.C.takeBack(x.run, g, { tries: [{ end: 'steps' }, {}] });
  assert.deepEqual(x.back(), ['notes.txt ?', 'out.txt ?']); const was = [x.run.base, x.run.before, x.nums()]; await x.bring('notes.txt'); assert.deepEqual([x.run.base, x.run.before, x.nums()], was); assert.deepEqual(x.back(), ['notes.txt', 'out.txt ?'], 'what he replaced, not what stands there'); x.work('b.txt', 'try 2'); await x.C.takeBack(x.run, g, { state: 'parked' }); assert.equal(x.get('notes.txt'), HOUR); assert.equal(x.get('b.txt'), null);
});
const goals = async (x, from, to) => { for (let n = from; n <= to; n++) { const g = x.goal('g' + n); x.work('a.txt', 'v' + n); await x.C.reach(x.run, g, { ...reached }); } }, base = x => [x.get('a.txt'), x.run.base, taken(x)];
test('after a click on a version each file can be brought back, one after the other, and what it replaces can come back too', async t => {
  const x = open(t); x.put('a.txt', 'v0'); x.put('b.txt', 'v0'); await x.C.start(x.run); x.work('a.txt', 'text a of the person'); x.work('b.txt', 'text b of the person'); await x.C.goTo(x.run, 0); assert.deepEqual(x.back(), ['a.txt ?', 'b.txt ?']);
  await x.bring('a.txt'); await x.bring('b.txt'); assert.equal(x.get('a.txt') + x.get('b.txt'), 'text a of the persontext b of the person');
  x.work('a.txt', 'second text'); await x.C.goTo(x.run, 0); assert.equal(x.get('a.txt'), 'text a of the person'); x.put('a.txt', 'typed since then'); await x.bring('a.txt', 'second text'); assert.equal(x.get('a.txt'), 'second text'); assert.ok(x.back().includes('a.txt ?')); await x.bring('a.txt', 'typed since then'); assert.equal(x.get('a.txt'), 'typed since then');
});
test('a night of failed goals, and a new run in the morning: the text of the person can still be brought back', async t => {
  const x = open(t); x.put('notes.txt', 'v0'); x.put('w.txt', 'v0'); await x.C.start(x.run); x.s.before('c'); x.put('notes.txt', HOUR); x.s.after('c');
  for (let i = 1; i <= 24; i++) { const g = x.goal('g' + i); if (i % 2) x.work('w.txt', 'try ' + i); else tool(x, 'w.txt', 'try ' + i); await x.C.takeBack(x.run, g, { state: 'parked' }); } assert.equal(x.get('notes.txt'), 'v0'); x.run.endedAt = 1; x.rows.putRun(x.run);
  const two = { id: 'r2', folder: x.root }; await x.C.start(two); for (let i = 1; i <= 5; i++) { const h = { id: 'h' + i, text: 'h', from: two.base, tries: [{}], state: 'working' }; x.rows.commit(two, h); tool(x, 'w.txt', 'run 2, ' + i); await x.C.takeBack(two, h, { state: 'parked' }); }
  assert.equal(x.s.replaced().length, 30); const [id] = x.s.replaced().filter(r => r.path === 'notes.txt').map(r => r.id); assert.equal((await x.C.bring(two, id)).ok, true); assert.equal(x.get('notes.txt'), HOUR);
});
test('what is named in the row: a lost file before one that is only changed; the file of the person before 60 new ones, and how many more there are', async t => {
  const x = open(t, { maxFile: 9 }); x.put('customers.sqlite', 'all the data'); x.put('a.log', '1234567890'); x.put('notes.txt', 'v0'); await x.C.start(x.run); const g = x.goal('g1'); x.s.before('c'); fs.unlinkSync(join(x.root, 'customers.sqlite')); x.put('a.log', '22345678901'); for (let i = 0; i < 60; i++) x.put(`f${i}.js`, 'x' + i); x.put('notes.txt', 'person'); x.s.after('c');
  await x.C.takeBack(x.run, g, { state: 'parked' }); const r = x.rows.run('r1'); assert.deepEqual(r.kept, [{ path: 'customers.sqlite', why: 'big', lost: true }, { path: 'a.log', why: 'big', changed: true }]); x.work('ok.txt', '1'); await x.C.reach(x.run, g, { ...reached }); assert.equal(x.run.kept[0].path, 'customers.sqlite', 'a reached goal does not wipe it'); assert.equal(x.s.replaced().length, 61);
  for (let i = 0; i < 50; i++) x.put(`mine${i}.txt`, 'x'); x.work('bad.txt', 'x'); fs.unlinkSync(join(x.root, 'a.log')); await x.C.takeBack(x.run, x.goal('g2'), { state: 'parked' }); assert.deepEqual([x.run.kept.length, x.run.kept.at(-1)], [41, { why: 'more', more: 12 }]);
});
test('undo turns around the last going back and nothing else: after one file, after a failed goal, after new goals', async t => {
  const j = open(t); j.put('a.txt', 'v0'); j.put('b.txt', 'v0'); await j.C.start(j.run); await goals(j, 1, 3); await j.C.goTo(j.run, 1); await j.bring('a.txt'); assert.equal(j.get('a.txt'), 'v3'); await j.C.goTo(j.run, -1); await j.C.goTo(j.run, -1); await j.C.goTo(j.run, 0); assert.deepEqual(base(j), ['v3', 0, [1, 2, 3]], 'a text that he brought back stays, whatever is clicked');
  const f = open(t); f.put('a.txt', 'v0'); await f.C.start(f.run); await goals(f, 1, 3); await f.C.goTo(f.run, 1); const g = f.goal('bad'); f.work('a.txt', 'failed'); await f.C.takeBack(f.run, g, { state: 'parked' }); await f.C.goTo(f.run, -1); assert.deepEqual(base(f), ['failed', g.aside, [2, 3]], 'the run stands on the state that was set aside');
  const z = open(t); z.put('a.txt', 'v0'); await z.C.start(z.run); await goals(z, 1, 5); await z.C.goTo(z.run, 3); await goals(z, 6, 8); await z.C.goTo(z.run, -1); assert.deepEqual(base(z), ['v5', 5, [6, 7, 8]]); assert.equal(await z.C.fits(z.run), true); const n = z.goal('next'); z.work('a.txt', 'bad'); assert.equal((await z.C.takeBack(z.run, n, { state: 'parked' })).ok, true); assert.equal(z.get('a.txt'), 'v5');
  const s = open(t); s.put('a.txt', 'v0'); await s.C.start(s.run); await goals(s, 1, 2); await s.C.goTo(s.run, 1); await s.C.goTo(s.run, 1); await s.C.goTo(s.run, -1); assert.deepEqual(base(s), ['v2', 2, []], 'a click on the version on which the folder stands does nothing: the undo is still that of the click before');
});
test('the rows cannot be written once: the act stays open in memory too, and the next call ends it', async t => {
  const x = open(t); let bad = null; const rows = { ...x.rows, commit: (run, ...a) => { if (bad?.(run)) { bad = null; throw Object.assign(Error('full'), { code: 'DISK' }); } return x.rows.commit(run, ...a); } }, C = createCheckpoints({ rows, saves: () => x.s });
  x.put('a.txt', 'v0'); await C.start(x.run); const g = x.goal('g1'); x.work('a.txt', 'v1'); bad = r => r.op === null; await assert.rejects(C.reach(x.run, g, { ...reached }), /full/); assert.equal(x.run.op.do, 'reach'); assert.equal(x.run.base, 0); assert.equal((await C.carry(x.run)).ok, true); assert.deepEqual([x.rows.goal('g1').state, x.rows.goal('g1').n, x.rows.run('r1').base], ['reached', 1, 1]);
  bad = r => r.op; await assert.rejects(C.goTo(x.run, 0), /full/); assert.equal(x.run.op, null, 'a click that was refused is not done later'); assert.equal(x.get('a.txt'), 'v1');
});
test('versions that are still needed: the start of the run, the one the person chose, the state before the goal in work', async t => {
  const x = open(t); x.put('a.txt', 'v0'); x.s.save(0); x.put('a.txt', 'start'); await x.C.start(x.run); await goals(x, 1, 1); for (let i = 1; i <= 7; i++) { const g = x.goal('bad' + i); x.work('a.txt', 'bad'); await x.C.takeBack(x.run, g, { state: 'parked' }); } assert.ok(x.nums().includes(x.run.startVersion));
  await goals(x, 2, 5); await x.C.goTo(x.run, 3); await goals(x, 6, 9); assert.ok(x.nums().includes(3), 'chosen: ' + x.nums());
  const y = open(t); y.put('a.txt', 'v0'); await y.C.start(y.run); await goals(y, 1, 5); const g = y.goal('open'); for (const n of [1, 0, 1]) await y.C.goTo(y.run, n); y.work('a.txt', 'open'); await y.C.reach(y.run, g, { ...reached }); assert.match(y.rows.diffs().find(d => d.goal === 'open').text, /-v5\n\+open/);
});
test('an old click is known, and a clock that was set back does not hold a file for ever', async t => {
  let bad = false; const x = open(t, { step: w => { if (bad && w === 'written, not renamed') throw Object.assign(Error('held'), { code: 'EBUSY', syscall: 'rename' }); } }); x.put('a.txt', 'v0'); await x.C.start(x.run); await goals(x, 1, 2); for (const [i, n] of [1, 2, 1].entries()) await x.C.goTo(x.run, n, { id: 'click ' + i }); assert.equal((await x.C.goTo(x.run, 2, { id: 'click 0' })).again, true); assert.equal(x.get('a.txt'), 'v1');
  x.work('a.txt', 'bad'); bad = true; const g = x.goal('g3'); assert.equal((await x.C.takeBack(x.run, g, { state: 'parked' })).ok, false); x.later(-3_600_000); assert.equal((await x.C.carry(x.run)).ok, true); assert.ok(x.run.kept.some(k => k.path === 'a.txt'));
});
test('a look: a file that the person saved in it can be brought back, whatever ends the look; undo is that of the look', async t => {
  for (const found of [false, true]) {
    const x = open(t), test = { path: 'new.test.mjs' }; x.put('notes.txt', 'v0'); await x.C.start(x.run); x.s.before('c'); x.put('notes.txt', HOUR); x.put(test.path, 'red'); x.s.after('c');
    assert.equal((await x.C.clear(x.run, test.path)).ok, true); assert.deepEqual([x.get('notes.txt'), x.get(test.path), x.run.kept, x.back()], ['v0', 'red', [], ['notes.txt ?']]); if (!found) { x.s.before('c'); x.put('notes.txt', 'later'); x.s.after('c'); }
    await x.C.lookEnd(x.run, found ? { id: 'g1', text: 'g', tries: [{}], state: 'working' } : null, { looks: 1 }); assert.equal(x.run.looks, 1);
    if (!found) { assert.equal(x.get(test.path), null); await x.C.goTo(x.run, -1); assert.deepEqual([x.get('notes.txt'), x.get(test.path), x.run.base], ['later', 'red', -1002]); }
    for (let i = 1; i <= 7; i++) { const g = x.goal('f' + i); tool(x, 'w.txt', 'try ' + i); await x.C.takeBack(x.run, g, { state: 'parked' }); } assert.equal(x.get('notes.txt'), found ? 'v0' : 'later'); await x.bring('notes.txt', HOUR); assert.equal(x.get('notes.txt'), HOUR);
  }
});
test('files that no version holds and that a goal wrote over are named before all others, and they stay named', async t => {
  const x = open(t, { maxFile: 9 }); x.put('data.sqlite', 'all customers'); x.put('mine.txt', 'v0'); await x.C.start(x.run); let g = x.goal('g1'); x.put('mine.txt', 'person'); x.s.look(); x.s.before('c'); x.put('data.sqlite', 'empty'); x.put('new.sqlite', 'made by the goal'); x.s.after('c');
  await x.C.takeBack(x.run, g, { state: 'parked' }); assert.deepEqual(x.run.kept, [{ path: 'data.sqlite', why: 'big', changed: true }, { path: 'new.sqlite', why: 'big' }, { path: 'mine.txt', why: 'yours' }]); g = x.goal('g2'); x.work('a.txt', '1'); await x.C.reach(x.run, g, { ...reached }); x.work('a.txt', 'bad'); await x.C.takeBack(x.run, x.goal('g3'), { state: 'parked' }); assert.deepEqual(x.run.kept.map(k => k.path), ['data.sqlite']);
});
test('undo in a new run in which nothing went back: there is nothing to undo', async t => {
  const x = open(t); x.put('a.txt', 'v0'); await x.C.start(x.run); await goals(x, 1, 1); let g = x.goal('bad'); x.work('a.txt', 'failed'); await x.C.takeBack(x.run, g, { state: 'parked' }); x.run.endedAt = 1; x.rows.putRun(x.run);
  const two = { id: 'r2', folder: x.root }; await x.C.start(two); g = { id: 'h1', text: 'h', from: two.base, tries: [{}], state: 'working' }; x.rows.commit(two, g); x.work('a.txt', 'v2'); await x.C.reach(two, g, { ...reached }); await assert.rejects(x.C.goTo(two, -1), /nothing to undo/); assert.deepEqual([x.get('a.txt'), two.base, two.op], ['v2', 2, null]);
});
test('the person undoes a take back: that work stays when the next goals fail, it is still work of a goal, and a later undo is exact', async t => {
  const x = open(t), rows = () => Object.fromEntries([...x.s.now].map(([p, { hash, who, pat, wat, cmd, phash }]) => [p, { hash, who, pat, wat, cmd, phash }])); x.put('a.txt', 'v0'); x.put('w.txt', 'v0'); x.put('m.txt', 'v0'); await x.C.start(x.run); const g = x.goal('g1'); x.work('a.txt', 'work'); x.work('m.txt', 'work'); x.put('m.txt', 'work, one word better'); x.s.look(); const was = rows(); await x.C.takeBack(x.run, g, { state: 'parked' }); const gone = rows(); assert.notDeepEqual(gone, was);
  await x.C.goTo(x.run, -1); assert.deepEqual([rows(), x.get('a.txt'), x.run.base], [was, 'work', x.rows.goal('g1').aside]); assert.deepEqual(x.s.compare(0).map(d => d.who), ['command', 'command'], 'the gate counts it'); await x.C.goTo(x.run, -1); assert.deepEqual([rows(), x.run.base], [gone, 0]); await x.C.goTo(x.run, -1); assert.deepEqual(rows(), was);
  for (let i = 2; i <= 9; i++) { const g = x.goal('g' + i); tool(x, 'w.txt', 'bad ' + i); if (i === 5) tool(x, 'a.txt', 'work, broken'); await x.C.takeBack(x.run, g, { state: 'parked' }); assert.deepEqual([x.get('a.txt'), x.get('w.txt'), x.run.kept], ['work', 'v0', []]); }
  assert.equal(x.nums().filter(n => n < -1001).length, 5, 'five tries are kept: ' + x.nums()); await goals(x, 10, 11); await x.C.goTo(x.run, 1); await x.C.goTo(x.run, -1); assert.equal(x.run.base, 2);
});
test('a held file is free again: the same act ends once, with its names and with its undo; names do not pile up while nothing moves', async t => {
  let bad = true; const x = open(t, { step: w => { if (bad && w === 'written, not renamed') throw Object.assign(Error('held'), { code: 'EBUSY', syscall: 'rename' }); } }); x.put('a.txt', 'v0'); await x.C.start(x.run); let g = x.goal('g1'); x.work('a.txt', HOUR); assert.equal((await x.C.takeBack(x.run, g, { state: 'parked' })).ok, false);
  bad = false; assert.equal((await x.C.carry(x.run)).ok, true); assert.deepEqual(x.back(), ['a.txt ?']); await x.C.goTo(x.run, -1); assert.equal(x.get('a.txt'), HOUR);
  bad = true; g = x.goal('g2'); x.work('a.txt', 'bad'); const { giveUp } = x.s; x.s.giveUp = () => ({ ok: false, code: 'LOCKED', locked: ['a.txt'], keep: [] }); await x.C.takeBack(x.run, g, { state: 'parked' }); x.later(700_000); for (let i = 0; i < 3; i++) await x.C.carry(x.run); assert.deepEqual(x.run.op.but, ['a.txt']); x.s.giveUp = giveUp; assert.equal((await x.C.carry(x.run)).ok, true);
});
test('a take back that cannot be done, then undo: it is the undo of the time before', async t => {
  const x = open(t); x.put('a.txt', 'v0'); await x.C.start(x.run); await goals(x, 1, 3); await x.C.goTo(x.run, 1); x.goal('bad'); x.work('a.txt', 'bad'); x.s.db.prepare("UPDATE blob SET bytes=x'00', packed=0 WHERE hash=(SELECT hash FROM file WHERE n=1 AND path='a.txt')").run();
  await assert.rejects(x.C.takeBack(x.run, x.rows.goal('bad'), { state: 'parked' }), /damaged/); await x.C.goTo(x.run, -1); assert.deepEqual([x.get('a.txt'), x.run.base, taken(x)], ['v3', 3, []]);
});
test('the person typed, a goal or a look wrote over it, take back, undo: his text comes back with the next click, whatever fails in between', async t => {
  for (const look of [false, true]) {
    const x = open(t); x.put('notes.txt', 'v0'); await x.C.start(x.run); let g = x.goal('g1'); x.put('notes.txt', HOUR); x.s.look(); tool(x, 'notes.txt', 'rubbish'); await (look ? x.C.clear(x.run) : x.C.takeBack(x.run, g, { state: 'parked' })); assert.equal(x.get('notes.txt'), HOUR);
    await x.C.goTo(x.run, -1); assert.equal(x.get('notes.txt'), 'rubbish'); for (let i = 2; i < 5; i++) { g = x.goal('g' + i); tool(x, 'w.txt', 'bad ' + i); await x.C.takeBack(x.run, g, { state: 'parked' }); } assert.equal(x.get('notes.txt'), 'rubbish'); await x.C.goTo(x.run, 0); assert.equal(x.get('notes.txt'), HOUR);
  }
});
test('undo of a take back, then a click: the folder is that version, also after a second undo; a goal reached in a later try goes with it', async t => {
  for (const undos of [1, 2]) { const x = open(t); x.put('a.txt', 'v0'); await x.C.start(x.run); await goals(x, 1, 2); const g = x.goal('g3'); tool(x, 'a.txt', 'broken'); tool(x, 'new.js', 'broken'); await x.C.takeBack(x.run, g, { state: 'parked' }); for (let i = 0; i < undos; i++) await x.C.goTo(x.run, -1); await x.C.goTo(x.run, 1); assert.deepEqual([...base(x), x.get('new.js'), x.run.kept], ['v1', 1, [2], null, []]); }
  const y = open(t); y.put('a.txt', 'v0'); await y.C.start(y.run); const g = y.goal('g1'); y.work('a.txt', 'try 1'); await y.C.takeBack(y.run, g, { tries: [{ end: 'steps' }, {}] }); y.work('a.txt', 'try 2'); await y.C.reach(y.run, g, { ...reached }); await y.C.goTo(y.run, -1); assert.deepEqual(base(y), ['try 1', g.aside ?? y.rows.goal('g1').aside, [1]]);
});
test('a click on an older version and its undo while a goal is half done: that work goes back when the goal fails', async t => {
  const x = open(t); x.put('a.txt', 'v0'); x.put('w.txt', 'v0'); await x.C.start(x.run); await goals(x, 1, 2); const g = x.goal('g3'); tool(x, 'w.txt', 'half done'); tool(x, 'junk.js', 'half done'); await x.C.goTo(x.run, 1); await x.C.goTo(x.run, -1); assert.deepEqual([x.get('w.txt'), x.get('junk.js'), x.run.base], ['half done', 'half done', 2]);
  await x.C.takeBack(x.run, g, { state: 'parked' }); assert.deepEqual([x.get('a.txt'), x.get('w.txt'), x.get('junk.js'), x.run.kept], ['v2', 'v0', null, []]);
});
test('a text saved during one command and written over by the next one, or by a file tool, is among the texts of its file', async t => {
  const x = open(t); x.put('notes.txt', 'v0'); await x.C.start(x.run); const g = x.goal('g1'); x.work('notes.txt', HOUR); x.work('notes.txt', 'formatted'); tool(x, 'notes.txt', 'goal'); await x.C.takeBack(x.run, g, { state: 'parked' });
  assert.deepEqual(x.back(), ['notes.txt ?', 'notes.txt ?', 'notes.txt ?']); const l = x.s.db.prepare("SELECT max(id) id FROM seen WHERE path='notes.txt' AND hash IS NOT ? GROUP BY hash ORDER BY id DESC").all(x.s.now.get('notes.txt').hash); assert.deepEqual(l.map(r => String(x.s.text(r.id))), ['goal', 'formatted', HOUR]); await x.C.bring(x.run, l[2].id); assert.equal(x.get('notes.txt'), HOUR);
});
test('a look that only wrote its new test sets nothing aside, so it costs no set-aside try its place', async t => {
  const x = open(t), test = 'new.test.mjs'; x.put('a.txt', 'v0'); await x.C.start(x.run); x.work(test, 'red'); await x.C.clear(x.run, test); assert.deepEqual([x.nums().filter(n => n < -2), x.run.before, x.get(test)], [[], 0, 'red']);
});
test('one text is brought back while an older act waits for a held file: it does not wait, the held file is named', async t => {
  const x = open(t); for (const f of ['a.txt', 'r.txt']) x.put(f, 'v0'); await x.C.start(x.run); x.work('a.txt', 'try 1'); await x.C.takeBack(x.run, x.goal('g1'), { state: 'parked' }); x.work('r.txt', 'bad'); const { renameSync } = fs, on = f => { fs.renameSync = f; syncBuiltinESMExports(); }; t.after(() => on(renameSync));
  on((a, b) => { if (String(a).endsWith('r.txt')) throw Object.assign(Error('held'), { code: 'EBUSY', syscall: 'rename' }); return renameSync(a, b); }); assert.deepEqual((await x.C.takeBack(x.run, x.goal('g2'), { state: 'parked' })).locked, ['r.txt']);
  assert.equal((await x.bring('a.txt')).ok, true); assert.deepEqual([x.get('a.txt'), x.get('r.txt'), x.run.op, x.run.kept.map(k => k.path)], ['try 1', 'bad', null, ['r.txt']]);
});
test('one text is brought back in the moment in which a goal fails: first the one act, then the other', async t => {
  const x = open(t); x.put('a.txt', 'v0'); await x.C.start(x.run); x.work('a.txt', 'try 1'); await x.C.takeBack(x.run, x.goal('g1'), { state: 'parked' }); const [{ id }] = x.s.replaced(), calls = [], s = new Proxy(x.s, { get: (o, k) => (typeof o[k] === 'function' ? (...a) => { calls.push(k); return o[k](...a); } : o[k]) }), C = createCheckpoints({ rows: x.rows, saves: () => s });
  x.work('a.txt', 'try 2'); const [a, b] = await Promise.all([C.takeBack(x.run, x.goal('g2'), { state: 'parked' }), C.bring(x.run, id)]); assert.deepEqual([a.ok, b.ok, calls.at(-1), x.get('a.txt'), x.run.op], [true, true, 'bring', 'try 1', null]); assert.ok(calls.includes('restore'));
});
test('in the app: one list names what no version holds, with the reason; seventy folders on it hide no file that a goal wrote over, and a name hides only itself', async t => {
  let P = null, rows = null; const base = place(t, () => rows?.close()), root = join(base, 'p'), put = (f, b) => { fs.mkdirSync(dirname(join(root, f)), { recursive: true }); fs.writeFileSync(join(root, f), b); };
  put('data.sqlite', 'x'.repeat(2000)); put('.env.local', 'k'); put('web/node_modules/x.js', 'x'); put('web/i.js', 'v0'); for (let i = 10; i < 80; i++) for (let k = 0; k < 6; k++) put(`packages/p${i}/dist/i${k}.js`, 'x');
  rows = openRows(join(base, 'runs.sqlite')); P = createPoints({ root: join(base, 'd'), rows, options: { reserve: 0, maxFile: 1000, maxFolderFiles: 5 } }); const run = { id: 'r1', chat: 'c', folder: root, state: 'going' }, s = P.of(root); rows.putRun(run);
  try {
    await P.start(run); assert.deepEqual([run.left.files.length, run.left.files[0], run.left.more], [20, { path: 'packages/p10/dist/', why: 'folder' }, 52]); assert.deepEqual((await s.missing()).slice(-2), [{ path: 'data.sqlite', why: 'big' }, { path: '.env.local', why: 'secret' }]); const g = { id: 'g1', run: 'r1', seq: 1, text: 'g', from: run.base, tries: [{}], state: 'working' }; rows.commit(run, g);
    await s.before('c'); put('data.sqlite', 'empty'); put('.env', 'key of the goal'); for (let i = 0; i < 9; i++) put(`web/f${i}.js`, 'x'); await s.after('c'); await s.look(); await P.takeBack(run, g, { state: 'parked' });
    const { kept } = await P.list(run); assert.deepEqual(kept, [{ path: 'data.sqlite', why: 'big', changed: true }, { path: 'web/', why: 'folder' }, { path: '.env', why: 'secret' }]); assert.ok((await s.missing()).some(m => m.path === 'web/')); assert.equal(run.left.more, 53);
  } finally { await s.close(); }
});
test('in the app: a folder that is too big only since a later goal is named when it fails, one of the start is not named again; what he makes in a folder that a goal wrote into .gitignore is saved', async t => {
  let P = null, rows = null; const base = place(t, () => rows?.close()), root = join(base, 'p'), put = (f, b) => { fs.mkdirSync(dirname(join(root, f)), { recursive: true }); fs.writeFileSync(join(root, f), b); }, get = f => fs.readFileSync(join(root, f), 'utf8'); const many = (d, n = 6) => { for (let i = 0; i < n; i++) put(`${d}/f${i}`, 'output'); }; put('a.txt', 'v0'); put('.gitignore', 'dist/\n'); many('dist');
  rows = openRows(join(base, 'runs.sqlite')); P = createPoints({ root: join(base, 'd'), rows, options: { reserve: 0, maxFolderFiles: 5 } }); const run = { id: 'r1', chat: 'c', folder: root, state: 'going' }, s = P.of(root); rows.putRun(run); let n = 0;
  const begin = async () => { await P.start(run); const g = { id: 'g' + ++n, run: 'r1', seq: n, text: 'g', from: run.base, tries: [{}], state: 'working' }; rows.commit(run, g); return g; }, cmd = async work => { await s.before('c'); work(); await s.after('c'); }, kept = async () => (await P.list(run)).kept.map(k => k.path);
  try {
    let g = await begin(); assert.deepEqual((await P.list(run)).left.files, [{ path: 'dist/', why: 'folder' }]); await s.touch('.gitignore', false); put('.gitignore', 'dist/\nlogs/\ncoverage/\n'); await s.touch('.gitignore', true); await cmd(() => { put('logs/app.log', 'started'); many('dist', 9); }); await s.save(-2); await P.reach(run, g, { ...reached });
    put('logs/diary.txt', HOUR); await s.look(); g = await begin(); await cmd(() => { put('logs/diary.txt', 'goal wrote over it'); many('coverage'); }); await P.takeBack(run, g, { state: 'parked' }); assert.equal(get('logs/diary.txt'), HOUR); assert.deepEqual(await kept(), ['coverage/']); assert.deepEqual(run.left.files.map(f => f.path), ['coverage/', 'dist/']);
  } finally { await s.close(); }
});
/** The acts and lists of the app (goal-points.mjs) with its worker, without the loop. */
function app(t, o = {}) {
  const base = place(t, () => rows.close()), root = join(base, 'p'), logs = [], put = (f, b) => { fs.mkdirSync(dirname(join(root, f)), { recursive: true }); fs.writeFileSync(join(root, f), b); }, options = { reserve: 0, patience: 200, home: join(base, 'home') }; fs.mkdirSync(root); const rows = openRows(join(base, 'runs.sqlite')), run = { id: 'r1', chat: 'c', folder: root, state: 'going' }; rows.putRun(run); let n = 0;
  const x = { base, root, rows, run, put, logs, options, get: f => (fs.existsSync(join(root, f)) ? fs.readFileSync(join(root, f), 'utf8') : null), P: null, up: () => (x.P = createPoints({ root: join(base, 'd'), rows, options, log: l => logs.push(l), ...o })), down: async () => { await x.P.of(root).close().catch(() => {}); x.P.close(); },
    begin: async () => { await x.P.start(run); const g = { id: 'g' + ++n, run: 'r1', seq: n, text: 'g', from: run.base, tries: [{}], state: 'working' }; rows.commit(run, g); return g; }, cmd: async work => { const s = x.P.of(root); await s.before('c'); work(); await s.after('c'); }, tool: async (f, b) => { const s = x.P.of(root); await s.touch(f, false); put(f, b); await s.touch(f, true); } }; x.up(); return x;
}
test('in the app: a folder that is refused is asked anew, also when it was opened again meanwhile; one that does not close is in the log', async t => {
  const x = app(t), { P } = x, home = x.options.home; try {
    x.options.home = x.root; const first = P.of(x.root); P.again(x.root); x.options.home = home; const next = P.of(x.root); await assert.rejects(first.ready, { code: 'NO_PROJECT' }); await next.ready; await new Promise(r => setTimeout(r, 5)); assert.equal(P.opened(x.root), next);
  } finally { await x.down(); }
  const y = app(t), at = y.options.home; y.options.home = y.root; await assert.rejects(y.P.of(y.root).ready, { code: 'NO_PROJECT' }); y.options.home = at; await new Promise(r => setTimeout(r, 5)); assert.equal(y.P.opened(y.root), null); await y.P.of(y.root).ready; await y.down();
  let time = 1; const z = app(t, { idle: 20, now: () => time }), s = z.P.of(z.root), { close } = s; await s.ready; s.close = async () => { throw Error('it is held'); }; time = 1000; for (let i = 0; i < 200 && !z.logs.length; i++) await new Promise(r => setTimeout(r, 10)); assert.deepEqual(z.logs, ['goals · it is held']); await close(); z.P.close();
});
test('in the app: whose text may have gone back is named by each act that moves files, at most 1,000 names; his own undo names none, and a text that he brings back over another takes the name out', async t => {
  const x = app(t), { P, run, put, cmd } = x, names = () => run.maybe; put('a.txt', 'v0'); put('b.txt', 'v0'); try {
    let g = await x.begin(); await cmd(() => put('a.txt', HOUR)); await P.clear(run); assert.deepEqual(names(), ['a.txt'], 'clear'); await cmd(() => put('b.txt', HOUR)); await P.lookEnd(run, null); assert.deepEqual(names().toSorted(), ['a.txt', 'b.txt'], 'the end of a look');
    put('a.txt', 'typed'); await P.bring(run, (await P.list(run)).replaced.find(r => r.path === 'a.txt').id); assert.deepEqual([x.get('a.txt'), names()], [HOUR, ['b.txt']], 'brought back'); await P.bring(run, (await P.list(run)).replaced.find(r => r.path === 'b.txt').id); assert.deepEqual(names(), []);
    run.tidy = true; await cmd(() => put('c.txt', 'x')); await P.carry(run); assert.deepEqual(names(), ['c.txt'], 'an open act that is carried on'); run.maybe = [];
    put('d.txt', HOUR); g = await x.begin(); await x.tool('d.txt', 'goal'); await P.of(x.root).save(-2); await P.reach(run, g, { ...reached }); await P.goTo(run, run.startVersion); assert.deepEqual([x.get('d.txt'), names()], [HOUR, []]); await P.goTo(run, -1); assert.deepEqual([x.get('d.txt'), names()], ['goal', []], 'his own click');
    g = await x.begin(); await cmd(() => { for (let i = 0; i < 1010; i++) put(`out/${i}`, String(i)); }); await P.takeBack(run, g, { state: 'parked' }); assert.equal(names().length, 1000);
  } finally { await x.down(); }
});
test('in the app: the list begins with what may be of the person, and only such texts are counted when it is cut', async t => {
  const x = app(t); for (let i = 0; i < 45; i++) x.put(`f${i}`, 'v0'); try {
    const g = await x.begin(); for (let i = 0; i < 45; i++) await x.tool(`f${i}`, 'goal'); await x.cmd(() => x.put('letter.txt', HOUR)); await x.P.takeBack(x.run, g, { state: 'parked' }); const { replaced, more } = await x.P.list(x.run); assert.deepEqual([replaced[0].path, replaced.length, more], ['letter.txt', 40, 0]);
  } finally { await x.down(); }
});
test('his text on top of what a look tried out stays marked until his next list, before his other files; behind a goal or a click it is no trial', async t => {
  const mixed = async act => { const x = open(t); x.put('m.txt', 'v0'); x.put('b.txt', 'v0'); await x.C.start(x.run); const g = x.goal('g1'); tool(x, 'w.txt', 'app'); tool(x, 'm.txt', 'app'); x.put('m.txt', 'app\nhis'); await act(x, g); return x; };
  for (const act of [x => x.C.goTo(x.run, 0), (x, g) => x.C.takeBack(x.run, g, { state: 'parked' })]) assert.deepEqual((await mixed(act)).run.kept, [{ path: 'm.txt', why: 'yours', mixed: true }]);
  const x = await mixed(x => x.C.clear(x.run)), m = { path: 'm.txt', why: 'yours', trial: true }; assert.deepEqual(x.run.kept, [{ ...m, mixed: true }]);
  for (let i = 0; i < 2; i++) { const g = x.goal('n' + i); x.put('b.txt', 'his ' + i); x.put('m.txt', 'his ' + i); x.work('w.txt', 'x' + i); await x.C.takeBack(x.run, g, { state: 'parked' }); assert.deepEqual(x.run.kept, [m, { path: 'b.txt', why: 'yours' }], String(i)); }
});
