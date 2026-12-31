// What a second look tries out lies in the files of the person. It goes back whenever the session of the look does not go on: a pause while it waits, Clear, the end of the app right behind them, a held file. The real loop, rows, acts and saves; the sessions are played.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, readdirSync, renameSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { hold, opts, sleep, world } from './helpers/goal-versions-rig.mjs';

const until = async (f, what = 'timeout') => { for (let i = 0; !f(); i++) { assert.ok(i < 2000, what); await sleep(5); } };
const TRIED = ['tried out', 'junk'], BACK = ['one', null];
/** The first look tries things out and then does `then(S, o, L)`: hangs until it is stopped, or breaks. Each later one finds nothing. */
function again(t, { then = (S, o, L) => new Promise(r => { L.free = () => r({ end: 'stopped' }); }), tries = 1, play, ...more } = {}) {
  const L = world(t, async (S, o) => {
    L.order.push(o.look ? 'look' : o.goal.text); if (!o.look) return play ? play(S, o) : (await S.write('a.txt', o.goal.text), S.done());
    L.started.push(o.goal.start ?? null); if (o.goal.start) return then(S, o, L); o.onCall('start', { before: null, old: [], green: [] }); if (L.started.length > tries) return S.fail('nothing', { note: null });
    await S.write('junk.txt', 'junk'); await S.write('a.txt', 'tried out'); L.tried = true; return then(S, o, L);
  }, { files: { 'a.txt': 'v0' }, again: true, stopGoal: async () => { L.free?.(); }, settings: (c, known) => ({ dir: L.dir, opts: known ?? opts }), ...more });
  return Object.assign(L, { order: [], started: [], files: () => [L.get('a.txt'), L.get('junk.txt')], async look(text = 'one') { L.say(text); void (async () => { while (!L.tried) await L.chain.tick(); })(); await until(() => L.tried, 'the look has tried things out'); await sleep(30); }, back: (what, files = BACK) => until(() => String(L.files()) === String(files), what), restart(ms, kill) { if (kill) L.chain.rows.close(); return L.close().then(() => { L.free = null; L.open(); L.chain.start(ms); }); } });
}

test('Pause, or another mode, while a look waits: what it tried out goes back at once, and Resume begins the look anew; a click on a version there keeps its Undo', async t => {
  for (const act of ['pause', 'click', 'mode']) {
    const L = again(t, { tries: 2, then: () => ({ end: 'broken', by: 'app', why: 'gone' }) }); await L.look(); await until(() => L.run().breaks === 2 && !L.chain.working()); assert.deepEqual(L.files(), TRIED);
    if (act === 'pause') { assert.match(L.say('pause'), /^Paused\. Your files still go back/); await L.back(); assert.deepEqual([L.run().state, L.chain.isOpen('c')], ['paused', true]); }
    if (act === 'click') { await L.chain.page('back', { chatId: 'c', n: 0 }); await sleep(100); assert.deepEqual(L.files(), ['v0', null]); assert.equal((await L.list()).undo, true); await L.chain.page('back', { chatId: 'c', n: -1 }); assert.deepEqual(L.files(), BACK); }
    if (act === 'mode') { L.chain.mode('c', 'manual'); await L.back(act); assert.deepEqual([(await L.go()).state, L.order.length], ['done', 3]); continue; }
    L.say('resume'); const run = await L.go(); assert.deepEqual([run.state, L.started.map(x => !x), L.files()], ['done', [true, false, true], BACK], act);
  }
});

test('the model is away in a look: what it tried out does not lie there until it comes back; then the look begins anew, but not when it was the look that broke', async t => {
  for (const by of ['app', 'engine']) {
    let away = false; const L = again(t, { then: () => { away = true; return { end: 'broken', by, why: 'gone' }; }, ready: () => (away ? 'Waiting for the model' : null) }); await L.look(); await L.back(by); await until(() => !L.chain.working()); if (by === 'app') assert.deepEqual([L.run().state, L.run().why, L.chain.isOpen('c')], ['waiting', 'Waiting for the model', true]);
    away = false; assert.equal((await L.go()).state, 'done'); assert.deepEqual([L.started, /found nothing/.test(L.rows()[0].why)], [by === 'app' ? [null, null] : [null], by === 'app']);
  }
});

test('the app ends in a look: at its next start that goes back first, also in a paused run and before the minute of waiting is over; then the look begins anew and asks the earlier checks again', async t => {
  for (const kill of [true, false]) for (const goOn of [true, false]) {
    const L = again(t, { goOn: () => goOn }), name = `${kill} ${goOn}`; await L.look(); await L.restart(60_000, kill); await L.back(name); await sleep(100);
    assert.deepEqual([L.run().state, L.run().why, L.order.length], [...(goOn ? ['waiting', 'Going on in 1 minute'] : ['paused', 'The app was closed']), 2], name); if (goOn) assert.ok(L.run().waitUntil >= L.clock + 60_000, 'the minute holds'); else L.say('resume');
    assert.equal((await L.go()).state, 'done'); assert.deepEqual([L.order, L.started], [['one', 'look', 'look'], [null, null]], name);
  }
});

test('the app is closed in order in a look, also right behind Clear: it goes back before the app is gone, nothing else begins, and the next start begins the look anew', async t => {
  for (const clear of [false, true]) {
    const L = again(t); await L.look('1. one\n2. two'); if (clear) L.say('clear'); await L.chain.home(); assert.deepEqual(L.files(), BACK); await sleep(100); assert.deepEqual(L.order, ['one', 'look']); L.chain.close(); await sleep(150); L.open(); L.chain.start(0); if (clear) { assert.equal(L.run(), null); continue; }
    assert.equal((await L.go()).state, 'done'); assert.deepEqual([L.order, L.run().ends], [['one', 'look', 'look', 'two', 'look'], 0]);
  }
});

test('he writes into a file that a look has changed, while the app is closed: his text stays and is named, and the look that begins anew asks the earlier checks', async t => {
  const L = again(t); await L.look(); L.chain.close(); await sleep(150); L.put('a.txt', 'tried out\nhis line'); L.free = null; L.open(); L.chain.start(60_000); await until(() => L.run().kept?.length); assert.deepEqual(L.run().kept, [{ path: 'a.txt', why: 'yours', mixed: true, trial: true }]);
  await L.go(); assert.deepEqual([L.files(), L.started], [['tried out\nhis line', null], [null, null]]); const named = /Your text stands in these files on top of something that the app had only tried out\. Look through them: a\.txt\.$/m; assert.match(L.say('status'), named); assert.doesNotMatch(L.say('status') + L.rows()[0].why, /found nothing/); assert.equal((await L.list()).kept[0].trial, true);
  L.say('two'); await L.go(); assert.doesNotMatch(L.say('status'), named, 'he has seen it: a new list');
});

test('a look that ends the app twice is over: the list goes on', async t => {
  const L = again(t, { tries: 2 }); await L.look('1. one\n2. two'); await L.restart(0, true); L.tried = false; void L.chain.tick(); await until(() => L.tried, 'it began anew'); await sleep(30); await L.restart(0, true); await L.go(); assert.deepEqual([L.order, L.run().state, L.files()], [['one', 'look', 'look', 'two', 'look'], 'done', ['two', null]]);
});

test('Clear in a look, or in the repair of its find, and the app ends in the same moment: at the next start it goes back', async t => {
  for (const kill of [true, false]) { const L = again(t); await L.look(); assert.equal(L.say('clear'), 'Cleared. What the app had begun by itself goes back.'); assert.deepEqual(L.files(), TRIED); await L.restart(60_000, kill); await L.back(`${kill}`); assert.equal(L.run(), null); }
  const L = again(t, { tries: 0, play: async (S, o) => { await S.write('a.txt', o.goal.text); return S.done(); } }); L.say('one'); await L.go(); const run = L.run();
  L.chain.rows.putRun({ ...run, endedAt: 5, tidy: true }); L.put('note.txt', 'his'); await L.restart(0, true); await until(() => { void L.chain.tick(); return L.chain.rows.runs(false)[0].tidy === false; }, 'nothing to take back is no fault'); assert.deepEqual([L.files(), L.get('note.txt')], [BACK, 'his']);
});

test('Windows, a held file at Clear: it goes back when the file is free, the app need not start again; a new goal waits for it, says why, and begins from the clean files', { skip: process.platform !== 'win32' }, async t => {
  const play = async (S, o) => { if (o.goal.text !== 'two') { await S.write('a.txt', 'one'); return S.done(); } S.L.saw = S.L.files(); await S.write('a.txt', 'rubbish'); return S.fail('idle'); };
  for (const second of [false, true]) {
    const L = again(t, { play }); await L.look(); const free = await hold(join(L.dir, 'a.txt')); L.say('clear'); if (second) L.say('two'); else await until(() => L.chain.rows.runs(false)[0].op?.id); await sleep(600); assert.deepEqual(L.files(), TRIED);
    if (second) { for (let i = 0; i < 40 && L.run().state !== 'waiting'; i++) { await L.chain.tick(); await sleep(50); } assert.equal(L.chain.view('c').why, 'Another program holds a file. Close it, then the goal goes on: a.txt'); }
    await free(); if (second) { await L.go(); assert.deepEqual([L.saw, L.files()], [BACK, BACK]); } else { await L.chain.tick(); await L.back(); } await until(() => !L.chain.rows.runs(false)[0].op, 'the act is over');
  }
});

test('Windows, a look is done, and a file that it changed is held: nobody reads that it found nothing before its trials are back', { skip: process.platform !== 'win32' }, async t => {
  let free; const L = again(t, { then: async (S, o, L) => { free = await hold(join(L.dir, 'a.txt')); return S.fail('nothing', { note: null }); } }); L.say('one'); for (let i = 0; i < 200 && !L.run().held; i++) await L.chain.tick();
  assert.deepEqual([L.run().held, L.files()], [['a.txt'], TRIED]); assert.doesNotMatch(L.say('status'), /found nothing/); assert.doesNotMatch(L.rows()[0].why, /found nothing/); await free(); await L.go(); await L.back(); assert.match(L.say('status'), /a second look found nothing/);
});

test('Windows, a look keeps its test, a file is held, and he clears: the test goes too', { skip: process.platform !== 'win32' }, async t => {
  let free; const L = again(t, { then: async (S, o, L) => { await S.write('t.txt', 'red'); free = await hold(join(L.dir, 'a.txt')); L.held = (await o.onCall('clear', { keep: 't.txt' })).ok; return new Promise(r => { L.free = () => r({ end: 'stopped' }); }); } });
  await L.look(); await until(() => L.held === false); L.say('clear'); await free(); await sleep(300); await L.chain.tick(); await L.back(); await until(() => !L.get('t.txt'));
});

test('words that waited behind goals are not written back by a run that was cleared while it still goes back', { skip: process.platform !== 'win32' }, async t => {
  const L = again(t); await L.look(); const free = await hold(join(L.dir, 'a.txt')); L.chain.queued('c', [{ id: '1', text: 'x', held: true }]); L.say('clear'); await sleep(300); L.say('two'); await free(); await L.go(); assert.deepEqual(L.chain.rows.runs(false).map(r => r.queue.length), [0, 1]);
});

test('the look breaks and the goal of a second chat gets its turn: before that one begins the trials are back, so Pause and a click have nothing to wait for; behind it the look begins anew', async t => {
  const other = () => join(L.base, 'other'), D = () => ({ dir: other(), opts }), seen = []; let free; const L = again(t, { then: () => { L.chain.command('d', 'long', D()); return { end: 'broken', by: 'app', why: 'gone' }; }, settings: (c, known) => ({ dir: c === 'd' ? other() : L.dir, opts: known ?? opts }),
    play: async (S, o) => { if (o.run.chat !== 'd') { await S.write('a.txt', 'one'); return S.done(); } seen.push(L.files()); return new Promise(r => { free = () => r({ end: 'ended', phase: 'complete', label: 'proved', why: 'seen', files: [] }); }); } });
  mkdirSync(other(), { recursive: true }); await L.look(); await until(() => free, 'the second chat works'); assert.deepEqual([L.chain.working(), seen, L.files()], ['d', [BACK], BACK]); L.say('pause'); await L.chain.page('back', { chatId: 'c', n: 0 }); assert.deepEqual([L.files(), L.chain.working()], [['v0', null], 'd']);
  await L.chain.page('back', { chatId: 'c', n: -1 }); free(); L.say('resume'); assert.equal((await L.go()).state, 'done'); assert.deepEqual([L.started, L.files()], [[null, null], BACK]);
});

test('Windows, a held file of a look while the goal of a second chat works: it goes back beside that one', { skip: process.platform !== 'win32' }, async t => {
  const other = () => join(L.base, 'other'); let free, held; const L = again(t, { then: async () => { held = await hold(join(L.dir, 'a.txt')); L.chain.command('d', 'long', { dir: other(), opts }); return { end: 'broken', by: 'app', why: 'gone' }; }, settings: (c, known) => ({ dir: c === 'd' ? other() : L.dir, opts: known ?? opts }),
    play: async (S, o) => { if (o.run.chat !== 'd') { await S.write('a.txt', 'one'); return S.done(); } return new Promise(r => { free = () => r({ end: 'stopped' }); }); } });
  mkdirSync(other(), { recursive: true }); await L.look(); await until(() => free && L.run().held?.length, 'it works, and the file is held'); assert.deepEqual(L.files(), TRIED); await held(); L.clock += 15_000; await L.chain.tick(); await L.back(); assert.equal(L.chain.working(), 'd'); free();
});

test('Clear in the moment in which a look ends with a find: its test goes too, also when the app ends right behind it', async t => {
  for (const [ms, kill] of [[0], [3], [15], [40], [0, true], [8, true]]) {
    let found = false; const L = again(t, { then: async (S, o) => { await S.write('t.txt', 'red'); await o.onCall('clear', { keep: 't.txt' }); o.onCall('end', { label: 'found', found: { goal: 'find', check: 'node t.txt', before: { state: 'failed', key: 'k' }, nameOnly: false } }); found = true; return { end: 'ended', phase: 'complete', ...o.goal.result }; }, play: async (S, o) => { if (o.goal.by === 'look') return new Promise(r => { L.free = () => r({ end: 'stopped' }); }); await S.write('a.txt', 'one'); return S.done(); } });
    L.say('one'); void (async () => { while (!found) { await L.chain.tick(); await sleep(1); } })(); await until(() => found); if (ms) await sleep(ms); assert.equal(L.say('clear'), 'Cleared. What the app had begun by itself goes back.'); if (kill) await L.restart(60_000, true);
    await until(() => !L.get('t.txt') && !L.chain.rows.runs(false)[0].tidy, `${ms} ${kill}`); assert.deepEqual(L.files(), BACK); await sleep(100); assert.equal(L.get('t.txt'), null);
  }
});

test('the app starts before the drive of the project is there, after an end in a look: it says so and waits, then the trials go back and the list goes on; a cleared run waits too', async t => {
  for (const clear of [false, true]) {
    const L = again(t), away = L.dir + ' away'; await L.look('1. one\n2. two'); if (clear) L.chain.rows.putRun({ ...L.run(), endedAt: 5, state: 'paused', why: 'Cleared', tidy: true }); L.chain.rows.close(); await L.close(); renameSync(L.dir, away); L.free = null; L.open(); assert.equal(L.run() === null, clear);
    L.chain.start(60_000); await sleep(200); await L.chain.tick(); if (!clear) assert.deepEqual([L.run().state, L.run().why], ['waiting', 'The project folder is not there']); renameSync(away, L.dir); assert.deepEqual(L.files(), TRIED); L.clock += 15_000; await L.chain.tick(); if (clear) { await L.back(); await until(() => !L.chain.rows.runs(false)[0].tidy, 'it is over'); continue; }
    assert.equal((await L.go()).state, 'done'); assert.deepEqual([L.order, L.files()], [['one', 'look', 'look', 'two', 'look'], ['two', null]]);
  }
});

test('a chat is deleted in a look, and the app ends in that moment: at the next start the trials go back, then nothing of the chat is left', async t => {
  let dead = false; const L = again(t, { dead: () => dead }); await L.look(); dead = true; await L.restart(60_000, true); await L.back(); await until(() => !L.chain.rows.runs(false).length, 'the rows are gone'); assert.deepEqual([L.run(), L.files()], [null, BACK]);
});

test('Windows, Clear in a look with a held file, then a new goal, then the chat is deleted: the deletion waits for the file, also behind a new start of the app', { skip: process.platform !== 'win32' }, async t => {
  for (const start of [false, true]) {
    let dead = false; const L = again(t, { dead: () => dead }); await L.look(); const free = await hold(join(L.dir, 'a.txt')); L.say('clear'); await sleep(300); L.say('two'); await assert.rejects(L.chain.discard('c'), /Another program holds a file.*: a\.txt/); assert.deepEqual(L.files(), TRIED);
    if (start) { dead = true; await L.restart(60_000); assert.equal(L.chain.rows.runs(false).length, 2, 'they wait'); await free(); await L.chain.tick(); await L.back(); await until(() => !L.chain.rows.runs(false).length, 'the rows are gone'); continue; }
    await free(); await L.chain.discard('c'); assert.deepEqual([L.files(), L.chain.rows.runs(false).length], [BACK, 0]);
  }
});

test('the saved versions are damaged when the app ended in a look: /goal resume goes on from the files as they are, as it says', async t => {
  const L = again(t); await L.look('1. one\n2. two'); L.chain.rows.close(); await L.close(); for (const f of readdirSync(join(L.root, 'saves'))) writeFileSync(join(L.root, 'saves', f), 'rubbish '.repeat(2000)); L.free = null; L.open(); L.chain.start(0); await until(() => L.run().state === 'paused'); assert.match(L.run().why, /goes on from the files as they are now$/); L.say('resume'); assert.equal((await L.go()).state, 'done'); assert.equal(L.get('a.txt'), 'two');
});

test('a full disk while a look goes back: one try, then a pause; and what a cleared run left does not go back over later saved versions', async t => {
  const L = again(t); await L.look(); L.chain.rows.close(); await L.close(); L.saves.reserve = 1e18; L.free = null; L.open(); let n = 0; const { lookEnd } = L.points; L.points.lookEnd = (...a) => { n++; return lookEnd(...a); }; L.chain.start(0); await until(() => L.run().waitUntil > L.clock); await sleep(400); assert.equal(n, 1); assert.deepEqual([L.run().state, L.files()], ['waiting', TRIED]);
  L.saves.reserve = 0; await L.close(); L.open(); await L.go(); assert.deepEqual(L.files(), BACK); const old = L.run(); L.say('clear'); await sleep(100); old.tidy = true; L.chain.rows.putRun({ ...L.chain.rows.run(old.id), tidy: true }); L.say('two'); await L.go(); await L.restart(0); await sleep(400); assert.equal(L.get('a.txt'), 'two');
});

test('one saved text is damaged, the store itself is whole: behind /goal resume a goal that is not reached takes nothing of the reached goals out of the files', async t => {
  for (const look of [true, false]) {
    let cut = false; const L = again(t, { play: async (S, o) => { if (o.goal.text !== 'three') { await S.write('a.txt', `text of ${o.goal.text}`); await S.write(`${o.goal.text}.txt`, 'work'); return S.done(); } await S.write('a.txt', 'half'); await S.write('three.txt', 'half'); if (look || cut) return S.fail('blocked'); cut = L.tried = true; await L.points.of(L.dir).save(-2); return new Promise(() => {}); }, ...(!look && { again: false }) });
    await L.look('1. one\n2. two\n3. three'); L.chain.rows.close(); await L.close(); const text = look ? 'text of one' : 'text of two', hash = createHash('sha256').update(text).digest('hex');
    for (const f of readdirSync(join(L.root, 'saves')).filter(f => f.endsWith('.db'))) { const db = new DatabaseSync(join(L.root, 'saves', f), { timeout: 10_000 }); assert.equal(db.prepare('UPDATE blob SET bytes=zeroblob(length(bytes)), packed=0 WHERE hash=?').run(hash).changes, 1); db.close(); }
    L.free = null; L.open(); L.chain.start(0); await until(() => L.run().state === 'paused', 'it says that something is lost'); assert.match(L.run().why, /damaged\. \/goal resume goes on from the files as they are now$/); const now = L.get('a.txt'); L.say('resume'); assert.equal((await L.go()).state, 'done');
    assert.deepEqual([L.get('one.txt'), L.get('two.txt'), L.get('three.txt'), L.rows().map(r => r.word)], ['work', 'work', look ? null : 'half', ['reached', 'reached', 'not reached']], `${look}: the files as they were at the resume`); assert.equal(L.get('a.txt'), look ? 'text of two' : now);
  }
});

test('the app ends between a goal and its version, then he takes it back and undoes that: /goal resume goes on, and what was reached stays', async t => {
  for (const at of [2, 1]) {
    let n = 0, over = false; const L = world(t, async (S, o) => {
      if (o.goal.seq === at) n++; if (at === 2 && o.goal.seq === at && n > 1) { await S.write('g2.txt', 'half'); return S.fail('blocked'); }
      await S.write(`g${o.goal.seq}.txt`, 'work'); const r = await S.done(); if (o.goal.seq !== at || n > 1) return r; over = true; return new Promise(() => {});
    }, { files: { 'a.txt': 'v0' } });
    L.say('1. one\n2. two\n3. three'); void (async () => { while (!over) { await L.chain.tick(); await sleep(1); } })(); await until(() => over); await sleep(50); L.chain.rows.close(); await L.close(); L.open(); L.chain.start(60_000); await sleep(100);
    const v = await L.list(), click = n => L.chain.page('back', { chatId: 'c', n }); await click(at === 1 ? v.start : v.take.to); if (at === 2) await click(-1);
    for (let i = 0; i < 3 && L.run().state !== 'done'; i++) { await L.go(); if (L.run().state === 'paused') L.say('resume'); }
    assert.deepEqual([L.run().state, [1, 2, 3].map(n => L.get(`g${n}.txt`))], ['done', ['work', 'work', 'work']], `${at}`);
  }
});

test('a folder inside the project, in which another chat had looked, is gone for good and its goals are cleared: the goal of this project works, and the app ends at once', async t => {
  let works = false, looks = false; const inner = () => join(L.dir, 'packages', 'a'), L = world(t, async (S, o) => { if (o.run.chat === 'd') { works = true; return S.done({ files: ['d.txt'] }); } if (!o.look) { writeFileSync(join(inner(), 'a.txt'), 'one'); await L.points.of(o.run.folder).save(-2); return S.done({ files: ['a.txt'] }); } o.onCall('start', { before: null, old: [], green: [] }); looks = true; return new Promise(() => {}); }, { again: true, files: { 'packages/a/a.txt': 'v0' }, settings: (c, known) => ({ dir: c === 'd' ? L.dir : inner(), opts: known ?? opts }) });
  L.chain.command('c', 'one', { dir: inner(), opts }); void (async () => { while (!looks) { await L.chain.tick(); await sleep(1); } })(); await until(() => looks); await sleep(50); L.chain.rows.close(); await L.close(); renameSync(inner(), join(L.dir, 'packages', 'b')); L.open(); L.chain.start(0); await until(() => L.run().why === 'The project folder is not there');
  L.chain.command('c', 'clear', { dir: inner(), opts }); await sleep(100); L.chain.command('d', 'long', { dir: L.dir, opts }); for (let i = 0; i < 40 && L.chain.get('d').state !== 'done'; i++) { await L.chain.tick(); L.clock += 15_000; await sleep(15); }
  assert.deepEqual([works, L.chain.get('d').state], [true, 'done']); const at = Date.now(); await L.chain.home(); assert.ok(Date.now() - at < 2000, 'nothing is left to wait for');
});

test('Clear beside the end of the repair of a find: its words are what happens to the files', async t => {
  const find = async (S, o) => { await S.write('t.txt', 'red'); await o.onCall('clear', { keep: 't.txt' }); o.onCall('end', { label: 'found', found: { goal: 'find', check: 'node t.txt', before: { state: 'failed', key: 'k' }, nameOnly: false } }); return { end: 'ended', phase: 'complete', ...o.goal.result }; };
  for (const when of ['before', 'while', 'after a kill']) {
    let ended = false, said; const L = again(t, { then: find, play: async (S, o) => { if (o.goal.by !== 'look') { await S.write('a.txt', 'one'); return S.done(); } await S.write('a.txt', 'mended'); const r = await S.done(); ended = true; return when === 'before' ? new Promise(ok => { L.free = () => ok({ end: 'stopped' }); }) : r; } }), { reach } = L.points;
    L.points.reach = (run, g, set, extra) => { if (g.by !== 'look') return reach(run, g, set, extra); if (when === 'while') { const r = reach(run, g, set, extra); said = L.say('clear'); return r; }
      L.chain.rows.putRun({ ...run, op: { id: 'k', since: L.clock, do: 'reach', goal: g.id, mine: ['a.txt', 't.txt'], n: 2, set, run: { at: 2, ...extra } } }); L.chain.rows.close(); said = 'killed'; return new Promise(() => {}); };      // the act is on the disk, then the power is gone
    L.say('one'); void (async () => { while (!ended) { await L.chain.tick(); await sleep(1); } })(); await until(() => ended); if (when === 'before') { await sleep(30); said = L.say('clear'); } await until(() => said); if (said === 'killed') { await L.close(); L.open(); said = L.say('clear'); }
    await until(() => { const r = L.chain.rows.runs(false)[0]; return !r.op && !r.tidy; }); await sleep(100); assert.deepEqual([said, L.get('a.txt'), L.get('t.txt')], when === 'before' ? ['Cleared. What the app had begun by itself goes back.', 'one', null] : ['Cleared. Your files stay as they are.', 'mended', 'red'], when);
  }
});

test('the drive of the project goes away in the middle of a goal: it waits and says so, then the goal goes on', { skip: process.platform === 'win32' && 'Windows does not move a folder in use' }, async t => {
  let gone = false; const L = world(t, async (S, o) => { if (!gone) { gone = true; await S.write('b.txt', 'half'); renameSync(L.dir, L.dir + ' away'); await assert.rejects(S.link.save(-2), { code: 'FOLDER' }); return { end: 'stopped' }; } await S.write('a.txt', 'one'); return S.done(); }, { files: { 'a.txt': 'v0' } });
  L.say('one'); await until(() => { void L.chain.tick(); return gone && !L.chain.working(); }); assert.deepEqual([L.run().state, L.run().why], ['waiting', 'The project folder is not there']); renameSync(L.dir + ' away', L.dir); assert.equal((await L.go()).state, 'done'); assert.equal(L.get('a.txt'), 'one');
});

test('a chat is deleted in a look, and its folder is gone for good: nobody waits for it, nothing of the chat is left', async t => {
  let dead = false; const L = again(t, { dead: () => dead }); await L.look(); dead = true; L.chain.rows.close(); await L.close(); renameSync(L.dir, L.dir + ' away'); L.free = null; L.open(); L.chain.start(0); await until(() => !L.chain.rows.runs(false).length, 'the rows are gone');
});

test('a text is not brought back into a folder in which the trials of a cleared look still go back', async t => {
  const L = world(t, async (S, o) => { await S.write('a.txt', o.goal.text); return S.done(); }, { files: { 'a.txt': 'v0' } }), run = async (c, text) => { L.chain.command(c, text, { dir: L.dir, opts }); for (let i = 0; i < 2000 && L.chain.get(c).state !== 'done'; i++) { await L.chain.tick(); await sleep(1); } };
  await run('d', 'one'); await run('c', 'two'); const old = L.run(), bring = () => L.chain.page('bring', { chatId: 'd', n: 1, path: 'a.txt', dir: L.dir }); L.say('clear'); await sleep(100);
  L.chain.rows.putRun({ ...L.chain.rows.run(old.id), tidy: true }); await assert.rejects(bring(), /Another chat works in this folder/); assert.equal(L.get('a.txt'), 'two'); L.chain.rows.putRun({ ...L.chain.rows.run(old.id), tidy: false }); await bring(); assert.equal(L.get('a.txt'), 'one');
});
