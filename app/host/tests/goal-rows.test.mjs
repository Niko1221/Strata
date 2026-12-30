import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import fs, { chmodSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import '../server/safe-rm.mjs';      // as in the host: rmSync of Node 24.12 leaves a file whose path has an umlaut
import { openRows } from '../server/agent/goal-rows.mjs';
import { takeFileNotices } from '../server/atomic-file.mjs';
const url = new URL('../server/agent/goal-rows.mjs', import.meta.url).href, child = ['--no-warnings', '--input-type=module', '-e'];
const dir = t => { const d = mkdtempSync(join(tmpdir(), 'rows-ü-')); t.after(() => rmSync(d, { recursive: true, force: true, maxRetries: 5 })); return d; };
const run = (id, folder = 'C:/a', x = {}) => ({ id, chat: 'chat-' + id, folder, state: 'working', list: [], checks: [], rules: [], news: [], goal: null, ...x }), goal = (id, r, seq, x = {}) => ({ id, run: r, seq, text: 'g' + seq, ...x });

test('rows survive, in order, and one folder has one open run', t => {
  const d = dir(t); let r = openRows(d); assert.equal(r.failed, null);
  r.tx(() => { r.putRun(run('1')); r.putGoal(goal('a', '1', 1)); r.putGoal(goal('b', '1', 2)); });
  assert.throws(() => r.putRun(run('2')), /UNIQUE/); r.putRun(run('2', 'C:/b')); r.close();
  r = openRows(d); assert.deepEqual(r.goals('1').map(g => g.id), ['a', 'b']); assert.deepEqual(r.runs().map(x => x.id), ['1', '2']);
  r.putRun(run('1', 'C:/a', { endedAt: 5 })); r.putRun(run('3')); assert.deepEqual(r.runs().map(x => x.id), ['2', '3']); assert.equal(r.runs(false).length, 3);
  r.forget('chat-1'); assert.equal(r.goals('1').length, 0); r.close();
});
test('the pictures of goals stand beside their run: as long as a goal needs them, in a file from before too, and no byte of them stays behind a deleted chat', t => {
  const d = dir(t), f = join(d, 'runs.sqlite'); let r = openRows(d); r.putRun(run('1')); r.close(); const old = new DatabaseSync(f); old.exec('DROP TABLE picture'); old.close();
  r = openRows(d); assert.equal(r.failed, null); r.putPictures('1', ['p', 'q'], [{ url: 'PIXELS-P', name: 'p.png' }, { url: 'PIXELS-Q', name: 'q.png' }]); r.close(); r = openRows(d); assert.deepEqual(r.pictures(['q', 'p', 'none']).map(x => x.name), ['q.png', 'p.png']);
  r.dropPictures('1', ['q']); assert.deepEqual(r.pictures(['p', 'q']).map(x => x.url), ['PIXELS-Q']); r.forget('chat-1'); assert.deepEqual(r.pictures(['q']), []); r.close(); assert.ok(!readFileSync(f).includes('PIXELS'));
});
test('the texts of changes of one run take 20 MB at most: the oldest go first, small ones never, another run keeps its own', t => {
  const r = openRows(dir(t)), text = 'ü'.repeat(100_000); r.putRun(run('2', 'C:/b')); r.commit(run('2', 'C:/b'), goal('z', '2', 1), { goal: 'z', try: 1, text });
  r.tx(() => { r.commit(run('1'), goal('small', '1', 1), { goal: 'small', try: 1, text: 'x' }); for (let i = 2; i <= 130; i++) r.commit(run('1'), goal('g' + i, '1', i), { goal: 'g' + i, try: 1, text }); });
  const left = r.goals('1').filter(g => r.diff(g.id, 1)).map(g => g.seq); assert.deepEqual([left.length, left[0], left.at(-1)], [100, 31, 130]); assert.ok(r.diff('z', 1)); assert.equal(r.goals('1').length, 130, 'every goal keeps its row'); r.close();
  const s = openRows(dir(t)); s.tx(() => { for (let i = 1; i <= 1000; i++) s.commit(run('1'), goal('g' + i, '1', i), { goal: 'g' + i, try: 1, text: 'small ' + i }); }); assert.equal(s.diffs().length, 1000); s.close();
});
test('a version number is given once in a folder, goals without one do not collide', t => {
  const r = openRows(dir(t)); r.putRun(run('1')); r.putGoal(goal('a', '1', 1)); r.putGoal(goal('b', '1', 2)); r.putGoal(goal('a', '1', 1, { n: 1 })); assert.throws(() => r.putGoal(goal('b', '1', 2, { n: 1 })), /UNIQUE/); assert.equal(r.goal('a').n, 1); assert.equal(r.goal('x'), null); r.close();
});
test('the highest version of a folder', t => {
  const r = openRows(dir(t)); r.putRun(run('1')); r.putRun(run('9', 'C:/b')); for (let n = 1; n <= 4; n++) r.putGoal(goal('g' + n, '1', n, { n })); r.putGoal(goal('open', '1', 5)); r.putGoal(goal('other', '9', 1, { n: 7 }));
  assert.equal(r.top('C:/a'), 4); assert.equal(r.top('C:/none'), 0); r.close();
});
test('a step is all or nothing, also when the work throws', t => {
  const r = openRows(dir(t)); assert.throws(() => r.tx(() => { r.putRun(run('1')); throw new Error('x'); }), /x/); assert.equal(r.runs().length, 0); r.putRun(run('1')); assert.equal(r.runs().length, 1);
  const real = DatabaseSync.prototype.exec; let db; DatabaseSync.prototype.exec = function (sql) { db = this; return real.call(this, sql); }; try { assert.throws(() => r.tx(() => { real.call(db, 'ROLLBACK'); throw new Error('the first error'); }), /the first error/, 'SQLite rolled back by itself'); } finally { DatabaseSync.prototype.exec = real; } r.close();
});
test('2,000 goals in one run: what each step and each checkpoint asks takes under 5 ms', t => {
  const r = openRows(dir(t)), names = Array.from({ length: 30 }, (_, i) => `the import keeps row ${i} also when it is empty`), big = i => goal('g' + i, '1', i, { n: i, state: 'reached', label: 'proved', start: { before: { failed: names }, old: names }, files: names, still: names });
  r.putRun(run('1')); r.tx(() => { for (let i = 1; i <= 2000; i++) r.putGoal(big(i)); });
  const best = f => Math.min(...Array.from({ length: 7 }, () => { const a = performance.now(); f(); return performance.now() - a; }));
  for (const [name, f] of Object.entries({ goal: () => r.goal('g1000'), top: () => r.top('C:/a') })) { const ms = best(f); assert.ok(ms < 5, `${name}: ${ms} ms`); } r.close();
});
test('a damaged file is set aside, the person is told, and a new one works', t => {
  const d = dir(t); takeFileNotices(); writeFileSync(join(d, 'runs.sqlite'), 'not a database, '.repeat(400)); const said = [], r = openRows(d, { log: x => said.push(x) });
  assert.equal(r.failed, null); assert.match(r.setAside, /^runs\.sqlite\.damaged-\d+$/); assert.deepEqual(takeFileNotices(), [{ kind: 'damaged', file: 'runs.sqlite', kept: r.setAside }]); assert.ok(readdirSync(d).includes(r.setAside)); assert.match(said.join(), /could not be read/); r.putRun(run('1')); assert.equal(r.runs().length, 1); r.close();
});
/** One wrong letter in the saved text of a row. */
const spoil = (d, ...marks) => { const f = join(d, 'runs.sqlite'), bytes = readFileSync(f); for (const m of marks) { const at = bytes.indexOf(m); assert.ok(at > 0, m); bytes[at] = 0x78; } writeFileSync(f, bytes); };
test('a damaged row costs only itself: the runs of the other chats go on', t => {
  const d = dir(t); let r = openRows(d); for (const id of ['1', '2', '3', '4']) r.putRun(run(id, 'C:/' + id, { goal: 'work-' + id, seq: 9, list: [{ text: 'PRIVATE ' + id }] })); r.putRun(run('5', 'C:/5', { endedAt: 5 }));
  for (const id of ['1', '2', '3', '4']) { r.putGoal(goal('old-' + id, id, 1, { n: 1, state: 'reached' })); r.putGoal(goal('work-' + id, id, 2, { state: 'working', from: 7 })); }
  r.commit(run('1', 'C:/1', { goal: 'work-1' })); r.putAsk({ id: 'q1', run: '1' }); r.putAsk({ id: 'q2', run: '1' }); r.close();
  spoil(d, '{"id":"old-1"', '{"id":"old-4"', '{"id":"work-2"', '{"id":"3"', '{"id":"5"', '{"id":"q1"'); const said = []; r = openRows(d, { log: x => said.push(x) });
  assert.equal(r.failed, null); assert.equal(r.setAside, null); assert.match(said.join(), /damaged rows/); const [one, two, three, four] = r.runs(); assert.equal(r.runs().length, 4); assert.equal(r.runs(false).length, 5);
  assert.deepEqual([one.state, one.goal, one.hurt, four.goal], ['working', 'work-1', undefined, 'work-4'], 'nothing of these was in work'); assert.deepEqual([two.state, two.goal, two.list.length], ['paused', null, 1]); assert.match(two.why, /still in your files\. Write it again$/);
  assert.deepEqual([three.state, three.chat, three.goal, three.seq, three.list, three.checks, three.rules, three.news, three.endedAt, three.base], ['paused', 'chat-3', 'work-3', 2, [], [], [], [], null, 7], 'its own row still shows the goal in work'); assert.match(three.why, /rules .* missing\. \/goal resume goes on with what is left/); assert.match(three.lost, /PRIVATE 3/); assert.equal(r.run('5').endedAt, 1, 'an ended run stays ended');
  assert.deepEqual(r.goals('1').map(g => [g.seq, g.n ?? null, g.state, g.label ?? null]), [[1, 1, 'reached', 'look'], [2, null, 'working', null]]); const old = r.goal('old-1'); assert.deepEqual([old.part, old.steps, old.used, old.files, old.tries, old.endedAt], [1, 0, 0, [], [{}], 1]); assert.match(old.lost, /g1/, 'its old text is kept'); assert.equal(r.goal('work-2').state, 'parked'); assert.equal(r.top('C:/1'), 1); assert.deepEqual([one.at, three.at], [1, 1], 'a run that lost where its folder stands: on its newest version');
  assert.deepEqual(r.asks('1').map(a => a.id), ['q2']); r.putGoal({ ...r.goal('old-1'), seen: false }); r.forget('chat-3'); r.close(); assert.ok(!readFileSync(join(d, 'runs.sqlite')).includes('PRIVATE 3'), 'a deleted chat leaves no word');
  r = openRows(d, { log: x => said.push(x) }); assert.equal(said.length, 1, 'told once'); assert.equal(r.runs().length, 3); r.close();
});
test('a run row that is still JSON but has a wrong letter: the columns name it, and what is missing stops it with words', t => {
  for (const [mark, by, state] of [['"list"', 'x', 'paused'], ['"checks"', 'x', 'paused'], ['"news"', 'x', 'paused'], ['"seq"', 'x', 'working'], ['"rules"', 'x', 'paused'], ['"goal"', 'x', 'paused'], ['"state"', 'x', 'paused'], ['"working"', 'x', 'paused'], ['"1","chat"', '7', 'working'], ['"chat-1"', 'x', 'working']]) {
    const d = dir(t), f = join(d, 'runs.sqlite'); let r = openRows(d); r.putRun(run('1', 'C:/a', { goal: 'g', seq: 1 })); r.putGoal(goal('g', '1', 1)); r.close(); const b = readFileSync(f); b[b.indexOf(mark, b.indexOf('{"id":"1"')) + 1] = by.charCodeAt(0); writeFileSync(f, b);
    r = openRows(d); const [x] = r.runs(); assert.deepEqual([x.id, x.chat, x.state, x.goal, x.list, x.rules, x.seq], ['1', 'chat-1', state, 'g', [], [], 1], mark); r.close();
  }
  const d = dir(t); let r = openRows(d); r.putRun(run('1', 'C:/a', { goal: 'g' })); r.putGoal(goal('g', '1', 1)); r.close(); const f = join(d, 'runs.sqlite'), b = readFileSync(f); b[b.indexOf('{"id":"g"') + 7] = 0x78; writeFileSync(f, b); r = openRows(d); assert.deepEqual(r.goals('1').map(g => g.id), ['g']); assert.equal(r.goal('g').id, 'g'); assert.equal(r.runs()[0].state, 'working'); r.close();
});
test('a goal that lost its words is never given to a model; a run that is over stays over; a wrong number is counted again', t => {
  const d = dir(t), f = join(d, 'runs.sqlite'); let r = openRows(d); r.putRun(run('1', 'C:/1', { goal: 'g1', seq: 9 })); r.putGoal(goal('g0', '1', 8)); r.putGoal(goal('g1', '1', 9)); r.putRun(run('2', 'C:/2', { seq: 0, list: [{ text: 'one' }, { text: 'two' }] })); r.putRun(run('3', 'C:/3', { state: 'done', endedAt: 5 })); r.putRun(run('4', 'C:/4', { goal: 'g4', seq: 9 })); r.putGoal(goal('g4', '4', 9)); r.close();
  const b = readFileSync(f), wrong = (row, key, by = 'x') => { const at = b.indexOf(key, b.indexOf(`{"id":"${row}"`)); b[at + key.length - 3] = by.charCodeAt(0); }; wrong('g1', '"text":'); wrong('2', '"text":'); wrong('3', '"list":'); wrong('4', '"seq":9,"', '1'); writeFileSync(f, b);
  r = openRows(d); const [one, two, four] = r.runs(); assert.deepEqual([one.state, one.goal, r.goal('g1').state, r.goal('g0').text], ['paused', null, 'parked', 'g8']); assert.match(one.why, /goal in work was damaged/); assert.match(r.goal('g1').lost, /"g9"/); assert.deepEqual([two.state, two.list.map(x => x.text)], ['paused', ['two']]); assert.match(two.lost, /"one"/); assert.deepEqual([four.state, four.goal, four.seq], ['working', 'g4', 9]); assert.deepEqual([r.run('3').state, r.run('3').endedAt], ['done', 5]); r.close();
});
/** Three runs with a goal in work, an ended one and its change. `lost` = the words of the page that the disk loses, or how many bytes at the end are gone. `before` = what stands in the way when the file is opened. */
function lose(t, lost, marks = [], before = () => {}) {
  const d = dir(t), f = join(d, 'runs.sqlite'); let r = openRows(d);
  for (const i of [1, 2, 3]) { r.putRun(run('' + i, 'C:/' + i, { goal: 'work-' + i, seq: 2, list: [{ text: 'next' }] })); r.commit(run('' + i, 'C:/' + i, { goal: 'work-' + i, seq: 2, list: [{ text: 'next' }] }), goal('old-' + i, '' + i, 1, { n: 1, endedAt: 5 }), { goal: 'old-' + i, try: 1, n: 1, text: 'x'.repeat(10_000) + 'MIDDLE' + i + 'x'.repeat(10_000) }); r.putGoal(goal('work-' + i, '' + i, 2)); r.putAsk({ id: 'q' + i, run: '' + i }); r.putPictures('' + i, ['p' + i], [{ url: 'u' + i }]); } r.close();
  if (marks.length) spoil(d, ...marks); let bytes = readFileSync(f); if (typeof lost === 'number') bytes = bytes.subarray(0, bytes.length - lost); else { const at = Math.floor(bytes.indexOf(lost) / 4096) * 4096; assert.ok(at > 0); bytes.fill(0, at, at + 4096); } writeFileSync(f, bytes); takeFileNotices(); before(d, f, bytes); const said = [], log = x => said.push(x); r = openRows(d, { log });
  return { r, d, f, bytes, log, said, whole() { assert.equal(r.failed, null); const n = takeFileNotices(); assert.equal(n.length, 1, 'told once'); assert.deepEqual([n[0].kept, n[0].runs], [r.setAside, r.runs().length || undefined], 'undefined: nothing could be read'); assert.deepEqual(readFileSync(join(d, r.setAside)), bytes, 'the damaged file is kept as it was'); assert.ok(!existsSync(f + '.new')); return r; } };
}
const THREE = [['1', 'working', 'work-1', 1], ['2', 'working', 'work-2', 1], ['3', 'working', 'work-3', 1]], brief = r => r.runs().map(x => [x.id, x.state, x.goal, x.list.length]);
test('the disk lost a page: the file is set aside, and everything that can still be read goes on', t => {
  const L = lose(t, 'MIDDLE2', ['{"id":"old-3"']), { d } = L; let r = L.whole(); assert.match(L.said.join(), /rows of the damaged file go on.*goes on with what could still be read/s); assert.deepEqual(brief(r), THREE); for (const i of ['1', '2', '3']) { assert.deepEqual(r.goals(i).map(g => g.id), ['old-' + i, 'work-' + i]); assert.equal(r.asks(i).length, 1); assert.deepEqual(r.pictures(['p' + i]), [{ url: 'u' + i }]); }
  assert.match(r.goal('old-3').text, /were damaged/); assert.deepEqual([1, 2, 3].map(i => !!r.diff('old-' + i, 1)), [true, false, true], 'only this change is gone'); r.close(); r = openRows(d); assert.equal(r.setAside, null); assert.equal(r.runs().length, 3); r.close();
  r = lose(t, '{"id":"work-2"').whole(); assert.deepEqual(r.runs().map(x => [x.state, x.goal, x.list.length, x.seq]), Array(3).fill(['paused', null, 1, 2]), 'the goals are gone, their runs say it'); assert.match(r.runs()[0].why, /goal in work was damaged/); r.close();
  r = lose(t, '{"id":"2"').whole(); assert.deepEqual(r.runs(), []); r.putRun(run('1')); r.close();
});
test('the end of the file is missing: every row that is still in it goes on', t => {
  for (const lost of [100, 4096, 5 * 4096]) { const r = lose(t, lost).whole(); assert.deepEqual(brief(r), THREE, `${lost} bytes`); r.close(); }
});
test('the new file cannot be written now: nothing changes, nothing is told, and the next try brings everything', t => {
  const real = DatabaseSync.prototype.exec; t.after(() => { DatabaseSync.prototype.exec = real; });
  for (const at of [/CREATE TABLE run/, /ask WHERE/, 'rows']) {
    const L = lose(t, 'MIDDLE2', [], () => { DatabaseSync.prototype.exec = function (sql) { if (at !== 'rows' && at.test(sql)) throw Object.assign(new Error('database or disk is full'), { errcode: 13 }); const out = real.call(this, sql); if (at === 'rows' && /CREATE TABLE run/.test(sql)) real.call(this, 'PRAGMA cache_size=1; PRAGMA max_page_count=18'); return out; }; });
    assert.match(L.r.failed, /disk is full/); assert.deepEqual(L.r.runs(), []); assert.deepEqual(readdirSync(L.d).filter(x => !x.endsWith('-journal')), ['runs.sqlite'], 'half a file takes no room'); assert.deepEqual(readFileSync(L.f), L.bytes); assert.deepEqual(takeFileNotices(), []); assert.equal(L.r.setAside, null); assert.equal(L.r.retry(), false);
    DatabaseSync.prototype.exec = real; assert.equal(L.r.retry(), true); assert.deepEqual(brief(L.whole()), THREE); L.r.close();
  }
});
test('the rescue ends at any place: the next start has all rows, and an old journal is not played into them', t => {
  const real = fs.renameSync, put = f => { fs.renameSync = f; syncBuiltinESMExports(); }; t.after(() => put(real));
  for (const last of [1, 2]) {
    let n = 0, hot; const L = lose(t, 'MIDDLE2', [], (d, f, bytes) => { writeFileSync(f + '.new', 'half a file of the time before'); const db = new DatabaseSync(f); db.exec('PRAGMA cache_size=1; BEGIN; UPDATE ask SET data=data||hex(zeroblob(9000))'); hot = readFileSync(f + '-journal'); db.exec('ROLLBACK'); db.close(); writeFileSync(f, bytes); put((...a) => { if (++n >= last) throw new Error('the app ends'); return real(...a); }); });
    assert.match(L.r.failed, /the app ends/); assert.equal(existsSync(L.f), last === 1); L.r.close(); put(real); if (last === 2) { assert.ok(hot.length > 1000 && hot[0]); writeFileSync(L.f + '-journal', hot); } const r = openRows(L.d); assert.equal(r.failed, null); assert.deepEqual(brief(r), THREE); assert.equal(takeFileNotices().length, 1); r.close(); assert.deepEqual(readdirSync(L.d).filter(x => /damaged|new/.test(x)).length, 1);
  }
});
test('asking again does not wait for a damaged file that another program holds', { skip: process.platform !== 'win32' }, t => {
  const real = fs.renameSync, put = f => { fs.renameSync = f; syncBuiltinESMExports(); }; t.after(() => put(real)); let n = 0;
  const L = lose(t, 'MIDDLE2', [], () => put(() => { n++; throw Object.assign(new Error('held'), { code: 'EBUSY' }); })); assert.match(L.r.failed, /^Another program holds the file/); assert.ok(n > 3, 'the start waits a moment'); n = 0; assert.equal(L.r.retry(), false); assert.equal(n, 1); put(real); assert.equal(L.r.retry(), true); assert.deepEqual(brief(L.whole()), THREE); L.r.close();
});
test('an empty file is told like a damaged one; a lost version number costs nothing', t => {
  const d = dir(t), f = join(d, 'runs.sqlite'); let r = openRows(d); r.putRun(run('1')); r.close(); const b = readFileSync(f); b[63] = 0; writeFileSync(f, b); r = openRows(d); assert.equal(r.failed, null); assert.equal(r.runs().length, 1); r.close(); assert.equal(readFileSync(f)[63], 1);
  writeFileSync(f, ''); takeFileNotices(); r = openRows(d); assert.equal(r.failed, null); assert.equal(takeFileNotices().length, 1); r.putRun(run('1')); assert.equal(r.runs().length, 1); r.close();
});
test('an old journal beside a damaged file is not played into the new one', t => {
  const d = dir(t), f = join(d, 'runs.sqlite'); writeFileSync(f, 'not a database, '.repeat(400)); writeFileSync(f + '-journal', 'an old journal'); const r = openRows(d); assert.equal(r.failed, null); r.putRun(run('1')); r.close(); assert.ok(!readFileSync(f + '-journal').includes('old')); const again = openRows(d); assert.equal(again.setAside, null); assert.equal(again.runs().length, 1); again.close();
});
test('the start never throws: a file in place of the folder, a folder in place of the file, a file that may not be written', t => {
  const d = dir(t); writeFileSync(join(d, 'x'), ''); let r = openRows(join(d, 'x')); assert.match(r.failed, /could not be opened/); assert.deepEqual(r.runs(), []); r.close();
  mkdirSync(join(d, 'y', 'runs.sqlite'), { recursive: true }); r = openRows(join(d, 'y')); assert.match(r.failed, /could not be opened|^Another program holds the file/); assert.ok(existsSync(join(d, 'y', 'runs.sqlite'))); r.close();
  r = openRows(join(d, 'z')); r.putRun(run('1')); r.close(); const f = join(d, 'z', 'runs.sqlite'); chmodSync(f, 0o444); r = openRows(join(d, 'z'));
  if (process.getuid?.() !== 0) assert.match(r.failed, /could not be opened|^Another program holds the file/); r.close(); chmodSync(f, 0o644); r = openRows(join(d, 'z')); assert.equal(r.runs().length, 1, 'nothing was set aside'); r.close();
});
test('a full disk: the step fails with words, the rows of before stand, and it goes on when there is room', t => {
  const real = DatabaseSync.prototype.exec; let db; DatabaseSync.prototype.exec = function (sql) { db = this; return real.call(this, sql); }; t.after(() => { DatabaseSync.prototype.exec = real; });
  const d = dir(t), r = openRows(d); r.putRun(run('1')); r.putGoal(goal('a', '1', 1)); const pages = db.prepare('PRAGMA page_count').get().page_count; real.call(db, `PRAGMA max_page_count=${pages}`);
  assert.throws(() => r.commit(run('1', 'C:/a', { state: 'done' }), goal('a', '1', 1, { label: 'proved' }), { goal: 'a', try: 1, n: 1, text: 'x'.repeat(100_000) }), /full/);
  assert.equal(r.runs()[0].state, 'working'); assert.equal(r.goal('a').label, undefined); assert.equal(r.diff('a', 1), null);
  real.call(db, 'PRAGMA max_page_count=100000'); r.commit(run('1', 'C:/a', { state: 'done' })); assert.equal(r.runs()[0].state, 'done'); r.close();
});
test('rows of a newer Strata are left alone, with words, and nothing throws at the open', t => {
  const d = dir(t), f = join(d, 'runs.sqlite'), db = new DatabaseSync(f); db.exec('PRAGMA user_version=9; CREATE TABLE x(a)'); db.close();
  const r = openRows(d); assert.match(r.failed, /could not be opened: A newer Strata/); assert.deepEqual(r.runs(), []); assert.throws(() => r.putRun(run('1')), /newer Strata/); assert.equal(r.retry(), false); r.close(); assert.deepEqual(readdirSync(d), ['runs.sqlite']);
});
test('a second host is told, not broken, and takes over when the first one is gone', t => {
  const d = dir(t), r = openRows(d); r.putRun(run('1'));
  const b = openRows(d); assert.match(b.failed, /Another Strata window/); assert.deepEqual(b.goals('1'), []); const at = performance.now(); assert.equal(b.retry(), false); assert.ok(performance.now() - at < 1000, 'asking again does not hold up the host'); assert.equal(r.runs().length, 1); r.close();
  assert.equal(b.retry(), true); assert.equal(b.failed, null); assert.equal(b.runs().length, 1); assert.equal(b.retry(), true); b.close();
});
test('a virus scanner holds the file while the app starts: it is waited for, and a held file is not a damaged one', { skip: process.platform !== 'win32' }, t => {
  const d = dir(t); let r = openRows(d), n = 0; r.putRun(run('1')); r.close(); const real = fs.openSync, put = f => { fs.openSync = f; syncBuiltinESMExports(); }; t.after(() => put(real));
  put((...a) => { if (n++ < 3) throw Object.assign(new Error('held'), { code: 'EBUSY' }); return real(...a); }); r = openRows(d); assert.equal(n, 4); assert.equal(r.failed, null); assert.equal(r.setAside, null); assert.equal(r.runs().length, 1); r.close();
});
test('asking again never holds up the host, whoever holds the file', { skip: process.platform !== 'win32' }, async t => {
  for (const [bad, share] of [[false, 'None'], [true, 'ReadWrite']]) {
    const d = dir(t), f = join(d, 'runs.sqlite'); let r = openRows(d); r.putRun(run('1')); r.close(); if (bad) writeFileSync(f, 'not a database, '.repeat(400));
    const p = spawn('powershell.exe', ['-NoProfile', '-Command', "$h=[IO.File]::Open($env:HELD,'Open','Read',$env:SHARE); 'held'; Start-Sleep -Seconds 30; $h.Close()"], { env: { ...process.env, HELD: f, SHARE: share }, stdio: ['ignore', 'pipe', 'inherit'] }), gone = new Promise(ok => p.once('exit', ok)); t.after(() => p.kill()); await new Promise(ok => p.stdout.once('data', ok));
    r = openRows(d); assert.match(r.failed, /could not be opened|^Another program holds the file/); const ms = Math.min(...[1, 2, 3].map(() => { const at = performance.now(); assert.equal(r.retry(), false); return performance.now() - at; })); assert.ok(ms < 300, `${ms} ms`);
    p.kill(); await gone; assert.equal(r.retry(), true); assert.equal(r.runs().length, bad ? 0 : 1); r.close();
  }
});
test('a kill before the commit leaves the old row, a kill behind it the new one', t => {
  for (const [where, state] of [['before commit', 'working'], ['after commit', 'done']]) {
    const d = dir(t), r = openRows(d); r.putRun(run('1')); r.close();
    spawnSync(process.execPath, [...child, `const { openRows } = await import(${JSON.stringify(url)}); const r = openRows(${JSON.stringify(d)}, { point: p => { if (p === ${JSON.stringify(where)}) process.kill(process.pid, 'SIGKILL'); } }); r.putRun({ ...r.runs()[0], state: 'done' });`]);
    const b = openRows(d); assert.equal(b.failed, null); assert.equal(b.runs()[0].state, state, where); b.close();
  }
});
test('killed at any moment: run, goal and change always fit together', async t => {
  const d = dir(t), code = `const { openRows } = await import(${JSON.stringify(url)}); const r = openRows(${JSON.stringify(d)}); if (r.failed) throw new Error(r.failed); let i = r.run('1')?.i ?? 0; console.log('go');
    for (;;) { i++; r.commit({ id: '1', chat: 'c', folder: 'C:/a', i }, { id: 'g' + i, run: '1', seq: i, n: i }, { goal: 'g' + i, try: 1, n: i, text: String(i).padEnd(30000, 'x') }); }`;
  let last = 0;
  for (const ms of [3, 11, 37, 64, 90, 151]) {
    const p = spawn(process.execPath, [...child, code], { stdio: ['ignore', 'pipe', 'inherit'] }), gone = new Promise(done => p.once('exit', done)); await new Promise((ok, no) => { p.stdout.once('data', ok); p.once('exit', () => no(new Error('it did not start'))); }); await new Promise(ok => setTimeout(ok, ms)); p.kill('SIGKILL'); await gone;
    const r = openRows(d); assert.equal(r.failed, null); assert.equal(r.setAside, null); const i = r.run('1')?.i ?? 0; assert.ok(i >= last); last = i;
    assert.equal(r.goals('1').length, i); assert.equal(r.diffs().length, i); if (i) assert.match(r.diff('g' + i, 1).text, new RegExp(`^${i}x`)); r.close();
  }
  assert.ok(last > 0);
});
