/**
 * Time-skip with files that are damaged, held, missing or odd:
 *  - the only copy of the person's original files is never deleted because another file is damaged;
 *  - a file of the person is never overwritten, the page hears which files are not back, and no file gets other access rights;
 *  - a run that was cut off says so.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import fs, { copyFileSync, existsSync, linkSync, readFileSync, readdirSync, realpathSync, renameSync, rmSync, statSync, symlinkSync, utimesSync, writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { join } from 'node:path';
import { takeFileNotices } from '../server/atomic-file.mjs';
import { copyProject } from '../server/timeskip-fork.mjs';
import { createAgentTools } from '../server/agent/tools-settings.mjs';
import { NEW, OLD, box, endsAt, hashes, held, instead, locked, long, put, read, same, windows } from './helpers/timeskip-box.mjs';

test('Keep was cut off and the person saved a file since: the others are back, that one stays, and the page hears which it is and where its original lies', t => {
  const x = box(t); x.cutBefore('sub/b.txt');
  writeFileSync(join(x.ws, 'sub/b.txt'), 'my own words');
  const mine = { ...OLD, 'sub/b.txt': 'my own words' }, half = { files: ['sub/b.txt'], folder: x.back };
  // However old it is and however many newer ones there are, the folder with the original stays.
  for (const n of [1, 2, 3, 4]) { const at = Date.now() / 1000; put(join(x.dir, 'n' + n), { 'A/f': 'f', 'rollback/f': 'f', 'run.json': JSON.stringify({ id: 'n' + n, phase: 'completed', decision: 'a', workspace: x.ws, startedAt: at, finishedAt: at }) }); }
  for (let i = 0; i < 2; i++) {
    const old = new Date(Date.now() - 100 * 3600_000); utimesSync(x.back, old, old);
    const { decision, half: said } = x.open().status('run1');
    assert.equal(decision, null); assert.deepEqual(said, half); same(x.ws, mine, 'start ' + i);
    assert.equal(readFileSync(join(x.back, 'sub/b.txt'), 'utf8'), OLD['sub/b.txt']);
  }
  const ts = x.open();
  for (const call of [x.restore, x.keep]) assert.throws(() => ts.apply(call), /refusing to overwrite: sub\/b\.txt changed/);
  assert.deepEqual(ts.status('run1').half, half); same(x.ws, mine, 'refused');
  // The person took the original from that folder.
  writeFileSync(join(x.ws, 'sub/b.txt'), OLD['sub/b.txt']);
  assert.deepEqual(ts.apply(x.restore), { restored: true }); assert.equal(ts.status('run1').half, null); same(x.ws, OLD, 'restored');
  ts.apply(x.keep); same(x.ws, NEW, 'kept');
});

test('the folder of the project is away at the start after a cut Keep: the rollback waits for it', t => {
  const x = box(t, { 'same.txt': 's' }, { 'same.txt': 's', 'n1.txt': '1', 'n2.txt': '2' }, { 'same.txt': 's' });
  x.cutBefore('n2.txt');
  fs.renameSync(x.ws, x.ws + '-away');
  assert.deepEqual(x.open().status('run1').half, { files: ['n1.txt', 'n2.txt'], folder: x.back }); assert.equal(existsSync(x.ws), false);
  fs.renameSync(x.ws + '-away', x.ws);
  assert.equal(x.open().status('run1').half, null); same(x.ws, { 'same.txt': 's' }, 'the drive is back');
});

test('a name of 255 characters and one that ends in .index.json can be kept and put back, a file named .strata-new stays', t => {
  const name = 'x'.repeat(251) + '.txt', files = text => ({ [name]: text, 'es.index.json': text, 'a.txt': text, 'a.txt.strata-new': 'my own file' }), x = box(t, files('old'), files('new'), {}), ts = x.open();
  ts.apply(x.keep); same(x.ws, files('new'), 'kept'); ts.apply(x.restore); same(x.ws, files('old'), 'back');
});

test('Keep and "Put the original back" change nobody\'s right to a file, also of one that the version removed', { skip: windows }, t => {
  const x = box(t, { 'secret.txt': 'old', 'gone.txt': 'goes' }, { 'secret.txt': 'new' }, {}), all = join(x.ws, '*');
  const rights = () => execFileSync('icacls.exe', [all], { encoding: 'utf8', windowsHide: true }).split('\n').filter(l => /S-1-|:.*\((M|F|I|RX?|DE)[,)]/.test(l)).map(l => l.trim());
  execFileSync('icacls.exe', [all, '/inheritance:r', '/grant:r', '*S-1-5-11:(M)'], { windowsHide: true });
  const before = rights(), ts = x.open(); assert.equal(before.length, 2, before.join(' ; ')); assert.match(before[0], /gone\.txt/);
  ts.apply(x.keep); same(x.ws, { 'secret.txt': 'new' }, 'kept'); assert.deepEqual(rights(), before.slice(1));
  ts.apply(x.restore); same(x.ws, { 'secret.txt': 'old', 'gone.txt': 'goes' }, 'back'); assert.deepEqual(rights(), before);
});

test('Keep that fails in the middle leaves the folder as it was, and Keep is not blocked', t => {
  const x = box(t), ts = x.open();
  assert.throws(() => held(join(x.ws, 'sub', 'b.txt'), () => ts.apply(x.keep)), { code: 'EBUSY' });
  same(x.ws, OLD, 'as it was'); assert.equal(ts.status('run1').decision, null); assert.equal(ts.status('run1').half, null);
  assert.equal(ts.apply(x.keep).applied, 'b'); same(x.ws, NEW, 'kept');
});

test('"Put the original back" that fails at one file: the others are back, the page hears which is not, and the button does the rest', t => {
  const x = box(t), ts = x.open(); ts.apply(x.keep);
  assert.throws(() => held(join(x.ws, 'a.txt'), () => ts.apply(x.restore)), { code: 'EBUSY' });
  assert.deepEqual([ts.status('run1').decision, ts.status('run1').half], [null, { files: ['a.txt'], folder: x.back }]);
  same(x.ws, { ...OLD, 'a.txt': NEW['a.txt'] }, 'all but one');
  assert.deepEqual(ts.apply(x.restore), { restored: true }); same(x.ws, OLD, 'all'); assert.equal(ts.status('run1').half, null);
});

test('a run file that another program holds at the start: the run and its files stay for the next start', t => {
  const x = box(t); x.open().apply(x.keep);
  assert.equal(held(x.meta, () => x.open().status('run1'), true), null);
  const ts = x.open(); assert.equal(ts.status('run1').decision, 'b'); ts.apply(x.restore); same(x.ws, OLD, 'back');
});

test('0.2.1 was cut off in the middle of Keep (no list of files yet): the originals come back, an own file of the person stays', t => {
  const x = box(t);
  const half = more => { x.fresh(); put(x.back, { 'a.txt': OLD['a.txt'], 'sub/b.txt': OLD['sub/b.txt'], ...more }); put(x.ws, { 'a.txt': NEW['a.txt'] }); };
  half(); x.open(); same(x.ws, OLD, 'back'); assert.equal(existsSync(x.back), false);
  half({ 'unknown.txt': 'old' }); put(x.ws, { 'sub/b.txt': 'my own words', 'unknown.txt': 'in neither version' });
  const ts = x.open();
  same(x.ws, { ...OLD, 'sub/b.txt': 'my own words', 'unknown.txt': 'in neither version' }, 'the own files stay');
  assert.deepEqual(ts.status('run1').half.files, ['sub/b.txt', 'unknown.txt']); assert.equal(readFileSync(join(x.back, 'sub/b.txt'), 'utf8'), OLD['sub/b.txt']);
});

test('a damaged run file: the original files stay on the disk and can still be put back', t => {
  const x = box(t); x.open().apply(x.keep);
  const text = readFileSync(x.meta, 'utf8');
  writeFileSync(x.meta, text.slice(0, text.length >> 1)); takeFileNotices();
  const ts = x.open();
  assert.deepEqual(takeFileNotices(), [], 'nothing is missing, so nothing is told');
  assert.equal(ts.status('run1').decision, 'b');
  assert.deepEqual(ts.apply(x.restore), { restored: true }); same(x.ws, OLD, 'back');
  assert.equal(x.open().status('run1').prompt, 'improve');
  // Nothing of the person is in there: the run goes, and nobody hears that its file was kept.
  writeFileSync(x.meta, '{"id":"ru'); x.open();
  assert.equal(existsSync(x.run), false); assert.deepEqual(takeFileNotices(), []);
});

test('a damaged run file of an older version: the folder with the original files is kept, however old and however many, and the log names it', t => {
  const x = box(t); takeFileNotices();
  for (let i = 0; i < 5; i++) {
    const run = join(x.dir, 'old' + i);
    put(run, { 'run.json': '{"id":"old', 'rollback/page.html': 'original ' + i, 'rollback/.index.json': '{"created":[]}' });
    const old = new Date(Date.now() - 100 * 3600_000); utimesSync(join(run, 'rollback'), old, old);
  }
  x.open(); x.said.length = 0; x.open();
  for (let i = 0; i < 5; i++) assert.equal(readFileSync(join(x.dir, 'old' + i, 'rollback/page.html'), 'utf8'), 'original ' + i);
  assert.equal(x.said.filter(l => /old\d.rollback/.test(l)).length, 5);
  const told = takeFileNotices(); assert.equal(told.length, 5); assert.ok(readdirSync(x.dir).some(n => existsSync(join(x.dir, n, told[0].kept))));
});

test('a version kept today from a run of last week can still be put back after a start', t => {
  const x = box(t); x.open().apply(x.keep);
  x.save({ ...JSON.parse(readFileSync(x.meta, 'utf8')), startedAt: Date.now() / 1000 - 7 * 86400, finishedAt: Date.now() / 1000 - 7 * 86400 });
  assert.deepEqual(x.open().apply(x.restore), { restored: true }); same(x.ws, OLD, 'back');
});

test('a run that was cut off is still known after the start, as failed with the reason; its copies are gone, and so is the entry after two days', t => {
  const x = box(t); let clock = Date.now() + 5 * 86400_000;   // the app is opened again days later
  const open = () => x.open({ now: () => clock });
  x.fresh({ phase: 'generating', finishedAt: null, a: { state: 'running', step: 2, total: 3 }, b: { state: 'pending', root: 'x' } });
  const run = open().status('run1');
  assert.equal(run.phase, 'failed'); assert.equal(run.error, 'Strata was closed during this run.'); assert.equal(run.a.state, 'stopped'); assert.equal(run.b.state, 'stopped');
  assert.equal(existsSync(join(x.run, 'A')) || existsSync(join(x.run, 'B')), false);
  assert.deepEqual(open().files('run1'), { files: [], applyAttempt: null, more: 0 });
  assert.throws(() => open().apply({ id: 'run1', which: 'a' }), /has not finished/);
  same(x.ws, OLD, 'untouched');
  clock += 3 * 86400_000; open();
  assert.equal(existsSync(x.run), false);
  // A run that failed by itself keeps its own reason.
  x.fresh({ phase: 'failed', error: 'The model is gone.' });
  assert.equal(x.open().status('run1').error, 'The model is gone.');
});

test('after a Put back that left one file over, the other files belong to the person again: the next start and the button only do the rest', t => {
  const files = text => ({ 'report.docx': text, 'plan.md': text, 'draft.md': text }), x = box(t, files('old'), { ...files('new'), 'summary.md': 'by B' }, files('old'));
  let ts = x.open(); ts.apply(x.keep);
  assert.throws(() => held(join(x.ws, 'report.docx'), () => ts.apply(x.restore)), { code: 'EBUSY' });
  // The work of the day: one file deleted, one of B copied by hand, one written.
  const work = () => { rmSync(join(x.ws, 'draft.md'), { force: true }); copyFileSync(join(x.run, 'B/summary.md'), join(x.ws, 'summary.md')); writeFileSync(join(x.ws, 'plan.md'), 'my plan'); };
  work();
  held(join(x.ws, 'report.docx'), () => { ts = x.open(); });
  assert.deepEqual(ts.status('run1').half.files, ['report.docx']); same(x.ws, { 'report.docx': 'new', 'plan.md': 'my plan', 'summary.md': 'by B' }, 'still held');
  ts = x.open();
  assert.equal(ts.status('run1').half, null); same(x.ws, { 'report.docx': 'old', 'plan.md': 'my plan', 'summary.md': 'by B' }, 'the rest is back');
  assert.equal(existsSync(x.back), false);
});

test('the rollback folder is in use when all files are back: the next start does not touch the work done since', t => {
  const x = box(t), ts = x.open(); ts.apply(x.keep);
  assert.deepEqual(instead('renameSync', (real, from, to) => { if (from === x.back) throw Object.assign(new Error('EPERM: in use'), { code: 'EPERM' }); return real(from, to); }, () => ts.apply(x.restore)), { restored: true });
  rmSync(join(x.ws, 'gone.txt')); put(x.ws, { 'a.txt': NEW['a.txt'], 'made/größe.txt': 'made' });
  const mine = read(x.ws), next = x.open();
  same(x.ws, mine, 'the next start'); assert.equal(next.status('run1').half, null); assert.equal(existsSync(x.back), false);
});

test('the person moves the original out of the rollback folder: into the project ends it, to another place does not', t => {
  const x = box(t); let ts;
  const half = rel => { x.fresh(); ts = x.open(); ts.apply(x.keep); assert.throws(() => held(join(x.ws, rel), () => ts.apply(x.restore))); assert.deepEqual(ts.status('run1').half.files, [rel]); };
  for (const again of [() => ts.apply(x.restore), () => { ts = x.open(); }]) {
    half('a.txt'); renameSync(join(x.back, 'a.txt'), join(x.ws, 'a.txt')); again();
    assert.equal(ts.status('run1').half, null); same(x.ws, OLD, 'moved'); ts.apply(x.keep); same(x.ws, NEW, 'Keep again');
  }
  half('a.txt'); renameSync(join(x.back, 'a.txt'), join(x.root, 'elsewhere.txt'));
  assert.throws(() => ts.apply(x.restore), /originals of these files are gone from .*rollback: a\.txt$/); assert.deepEqual(x.open().status('run1').half, { files: ['a.txt'], folder: x.back, lost: ['a.txt'] }); assert.equal(existsSync(x.back), true);
  // The same over a whole version: the others go back, that one is named.
  x.fresh(); ts = x.open(); ts.apply(x.keep); rmSync(join(x.back, 'gone.txt'));
  assert.throws(() => ts.apply(x.restore), /gone from/); assert.deepEqual(ts.status('run1').half.lost, ['gone.txt']);
  const { 'gone.txt': _, ...rest } = OLD; same(x.ws, rest, 'all but one');
  // A start does not end it, the person does: the button (or Keep) once more, now that the page has said it.
  for (const end of [() => assert.deepEqual(ts.apply(x.restore), { restored: true }), () => { ts.apply(x.keep); same(x.ws, NEW, 'Keep'); ts.apply(x.restore); }]) {
    ts = x.open(); assert.deepEqual(ts.status('run1').half.lost, ['gone.txt']); end();
    assert.equal(ts.status('run1').half, null); same(x.ws, rest, 'ended'); assert.equal(existsSync(x.back), false);
    x.fresh(); ts = x.open(); ts.apply(x.keep); rmSync(join(x.back, 'gone.txt')); assert.throws(() => ts.apply(x.restore), /gone from/);
  }
  // Brought back in time, it goes where it was.
  put(x.back, { 'gone.txt': OLD['gone.txt'] }); assert.deepEqual(ts.apply(x.restore), { restored: true }); same(x.ws, OLD, 'brought back');
});

test('files that nobody may write are waited for 3 seconds in all, not one second each', { skip: windows }, t => {
  const files = text => Object.fromEntries(Array.from({ length: 12 }, (_, i) => ['f' + i, text])), x = box(t, files('old'), files('new'), {}), ts = x.open(); ts.apply(x.keep);
  const real = Atomics.wait; let waited = 0; t.after(() => { Atomics.wait = real; });
  Atomics.wait = (...a) => { const at = Date.now(), r = real(...a); waited += Date.now() - at; return r; };
  const no = (open, path, ...rest) => { if (path.startsWith(x.ws) && rest[0] === 'r+') throw Object.assign(new Error('EPERM: denied'), { code: 'EPERM' }); return open(path, ...rest); };
  for (const work of [() => assert.throws(() => ts.apply(x.restore), { code: 'EPERM' }), () => { x.open(); }]) {
    waited = 0; instead('openSync', no, work);
    assert.ok(waited > 0 && waited < 4500, waited + ' ms');
  }
  x.open(); same(x.ws, files('old'), 'allowed again');
});

test('a file that is held for a moment is waited for, and a kept file has the time of the version', { skip: windows }, t => {
  const x = box(t), ts = x.open(), from = join(x.run, 'B/a.txt'), to = join(x.ws, 'a.txt'); let tries = 0;
  utimesSync(from, new Date(1.7e12), new Date(1.7e12));
  instead('openSync', (real, path, ...rest) => { if (path === to && rest[0] !== 'r' && ++tries < 4) throw Object.assign(new Error('EBUSY'), { code: 'EBUSY' }); return real(path, ...rest); }, () => ts.apply(x.keep));
  assert.equal(tries, 4); same(x.ws, NEW, 'kept'); assert.equal(statSync(to).mtimeMs, 1.7e12);
});

test('files that are each held for a moment are waited for together: Keep and Put back do not add up the waits, and all go through', { skip: windows }, t => {
  const files = text => Object.fromEntries(Array.from({ length: 12 }, (_, i) => ['f' + i, text])), x = box(t, { ...files('old'), 'gone.txt': 'goes' }, { ...files('new'), 'made.txt': 'made' }, {}), ts = x.open();
  // Each one from the first time somebody wants to change it, like a scanner that looks at it then.
  const moment = (held, work) => {
    const since = {}, busy = path => path.startsWith(x.ws) && Date.now() - (since[path] ??= Date.now()) < 600;
    const real = Atomics.wait; let waited = 0; Atomics.wait = (...a) => { const at = Date.now(), r = real(...a); waited += Date.now() - at; return r; };
    try { instead('rmSync', (rm, path, ...rest) => { if (busy(path)) throw locked(); return rm(path, ...rest); }, () => instead('openSync', (open, path, flag, ...rest) => { if (flag !== 'r' && busy(path)) throw locked(); return open(path, flag, ...rest); }, work)); } finally { Atomics.wait = real; }
    assert.equal(Object.keys(since).length, held); assert.ok(waited > 300 && waited < 3500, waited + ' ms');
  };
  moment(14, () => ts.apply(x.keep)); same(x.ws, { ...files('new'), 'made.txt': 'made' }, 'kept');
  moment(13, () => ts.apply(x.restore)); same(x.ws, { ...files('old'), 'gone.txt': 'goes' }, 'back');
  // A file with a second name outside is deleted first, and that can be held too.
  linkSync(join(x.ws, 'f0'), join(x.root, 'second')); let tries = 0;
  instead('rmSync', (rm, path, ...rest) => { if (path === join(x.ws, 'f0') && ++tries < 3) throw locked(); return rm(path, ...rest); }, () => ts.apply(x.keep));
  assert.equal(tries, 3); assert.deepEqual([readFileSync(join(x.ws, 'f0'), 'utf8'), readFileSync(join(x.root, 'second'), 'utf8')], ['new', 'old']);
});

test('the copy of a project has no way out: a link inside the project leads to the same place in the copy, behind one that leads out lies a copy', t => {
  const x = box(t, { 'a.txt': 'a', 'real/r.txt': 'old' }, { q: 'q' }), out = join(x.root, 'outside'), copy = join(x.root, 'copy'), to = (target, name) => symlinkSync(target, name, 'junction');
  put(out, { 's.txt': 's', 'hidden/key.txt': 'closed' }); to(out, join(out, 'round')); to(x.ws, join(out, 'back'));
  to(join(x.ws, 'real'), join(x.ws, 'near')); to(out, join(x.ws, 'lib')); to(x.ws, join(x.ws, 'self')); to(x.root, join(x.ws, 'above')); to(join(x.root, 'nowhere'), join(x.ws, 'dead'));
  const tools = createAgentTools({ read: () => ({ blockedFolders: [join(out, 'hidden')] }), write: () => {}, dataDir: join(x.root, 'data') });
  assert.deepEqual(copyProject(x.ws, copy, tools.closedIn), []);
  assert.deepEqual(readdirSync(copy).sort(), ['a.txt', 'lib', 'near', 'real', 'self']); assert.deepEqual(readdirSync(join(copy, 'lib')).sort(), ['back', 's.txt'], 'a blocked folder behind the link stays out');
  const inCopy = realpathSync.native(copy), at = p => realpathSync.native(join(copy, p));
  assert.deepEqual([at('near'), at('self'), at('lib'), at('lib/back')], [join(inCopy, 'real'), inCopy, join(inCopy, 'lib'), inCopy]);
  // The second copy (B) is made of the first.
  const second = join(x.root, 'second'); copyProject(copy, second); assert.equal(realpathSync.native(join(second, 'near')), join(realpathSync.native(second), 'real'));
  put(second, { 'near/r.txt': 'by B', 'near/new.txt': 'by B', 'lib/s.txt': 'by B', 'self/top.txt': 'by B' });
  same(x.ws, { 'a.txt': 'a', 'real/r.txt': 'old' }, 'the project'); same(out, { 's.txt': 's', 'hidden/key.txt': 'closed' }, 'outside'); same(copy, { 'a.txt': 'a', 'real/r.txt': 'old', 'lib/s.txt': 's' }, 'A');
  same(second, { 'a.txt': 'a', 'real/r.txt': 'by B', 'real/new.txt': 'by B', 'lib/s.txt': 'by B', 'top.txt': 'by B' }, 'B');
  // The project itself is opened through a link.
  const door = join(x.root, 'door'), third = join(x.root, 'third'); to(x.ws, door); copyProject(door, third); assert.equal(realpathSync.native(third), join(realpathSync.native(x.root), 'third')); assert.equal(readFileSync(join(third, 'near/r.txt'), 'utf8'), 'old');
});

test('what lies behind a link and cannot be copied does not end the run: the assistant hears that it is missing', async t => {
  const x = box(t, { 'a.txt': 'a' }, { q: 'q' }), out = join(x.root, 'outside'); put(out, { 'one.txt': '1', 'two.txt': '2' }); symlinkSync(out, join(x.ws, 'data'), 'junction');
  let note, files; const agent = { planCommand: async ({ workspacePath }) => { files = readdirSync(workspacePath); }, planState: () => ({ id: 'p', steps: [{ text: 'a' }, { text: 'b' }] }), setPlanBriefing: (_, text) => { note = text; throw new Error('enough'); }, forget() {} }, ts = x.open({ agent });
  const { id } = instead('copyFileSync', (real, from, to) => { if (/two\.txt$/.test(from)) throw locked(); return real(from, to); }, () => ts.start({ prompt: 'x', workspace: x.ws }));
  for (let i = 0; i < 500 && ts.status(id).phase !== 'failed'; i++) await new Promise(r => setTimeout(r, 10));
  assert.equal(ts.status(id).error, 'enough'); assert.deepEqual(files, ['a.txt']); assert.match(note, /Not in this copy, because .* cannot be read: data\.$/);
});

test('Keep when the folder of the project is not there makes no new folder', t => {
  const x = box(t, { 's.txt': 's' }, { 's.txt': 's', 'new.txt': 'new' }, {}), ts = x.open(); renameSync(x.ws, x.ws + '-away');
  assert.throws(() => ts.apply(x.keep), /^Error: The folder .*ws is not there\.$/); assert.equal(existsSync(x.ws), false); assert.equal(ts.status('run1').decision, null);
  renameSync(x.ws + '-away', x.ws); ts.apply(x.keep); same(x.ws, { 's.txt': 's', 'new.txt': 'new' }, 'kept');
});

test('all files are back, but neither can the rollback folder be moved nor that be saved: the person hears it, and the button ends it', t => {
  const x = box(t), ts = x.open(); ts.apply(x.keep); let saves = 0;
  const no = (real, from, to) => { if (from === x.back || (to === x.meta && ++saves > 1)) throw Object.assign(new Error('EPERM'), { code: 'EPERM' }); return real(from, to); };
  assert.throws(() => instead('renameSync', no, () => ts.apply(x.restore)), /^Error: Another program is using the folder .*rollback\. Close it there/);
  same(x.ws, OLD, 'back'); rmSync(join(x.ws, 'gone.txt')); assert.deepEqual(ts.apply(x.restore), { restored: true });
  const { 'gone.txt': _, ...rest } = OLD; x.open(); same(x.ws, rest, 'the next start');
});

test('a file that the person cut short after a cut Keep is no trace of the app', t => {
  const x = box(t, { 'a.txt': 'a', 'long.txt': long('o', 70) }, { 'a.txt': 'new', 'long.txt': long('n', 80) }, {}); x.cutBefore('long.txt');
  const mine = long('o', 70).slice(0, 1000); put(x.ws, { 'long.txt': mine });
  assert.deepEqual(x.open().status('run1').half.files, ['long.txt']); same(x.ws, { 'a.txt': 'a', 'long.txt': mine }, 'stays');
});

test('a removed file comes back as itself, not as a copy, also where the version has a folder', t => {
  const x = box(t, { lib: 'one file', 's.txt': 's' }, { 'lib/one.txt': 'one', 's.txt': 's' }, {}), ts = x.open(), id = () => statSync(join(x.ws, 'lib'), { bigint: true }).ino, before = id();
  ts.apply(x.keep); ts.apply(x.restore); same(x.ws, { lib: 'one file', 's.txt': 's' }, 'back'); assert.equal(id(), before);
});

test('Keep changes nothing outside the folder of the project, also when a folder link leads there', t => { for (const canLink of [true, false]) {
  const x = box(t, { 'a.txt': 'old', 'real/r.txt': 'old' }, { 'a.txt': 'old' }, {}), out = join(x.root, 'outside');
  put(out, { 'shared.txt': 'shared', 'gone.txt': 'shared' }); symlinkSync(out, join(x.ws, 'lib'), 'junction'); symlinkSync(join(x.ws, 'real'), join(x.ws, 'near'), 'junction');
  // On a drive that has no links the copy holds what is behind them, also behind those that stay inside.
  const copy = join(x.run, 'B'), noLink = () => { throw Object.assign(new Error('EPERM'), { code: 'EPERM' }); };
  if (canLink) copyProject(x.ws, copy); else instead('symlinkSync', noLink, () => copyProject(x.ws, copy)); const base = read(copy); assert.equal(base['lib/shared.txt'], 'shared');
  writeFileSync(join(x.run, 'base.json'), JSON.stringify(hashes(base)));
  put(copy, { 'a.txt': 'new' }); const ts = x.open();
  for (const change of [() => put(copy, { 'lib/shared.txt': 'changed' }), () => put(copy, { 'lib/sub/made.txt': 'made' }), () => rmSync(join(copy, 'lib/gone.txt'))]) {
    change(); assert.throws(() => ts.apply(x.keep), /outside your folder, behind a link, so nothing was changed: lib\//);
    assert.equal(readFileSync(join(x.ws, 'a.txt'), 'utf8'), 'old'); assert.deepEqual(read(out), { 'gone.txt': 'shared', 'shared.txt': 'shared' }); assert.equal(existsSync(x.back), false);
    rmSync(join(copy, 'lib'), { recursive: true }); put(copy, { 'lib/shared.txt': 'shared', 'lib/gone.txt': 'shared' });
  }
  // A link that stays inside the project is no reason to refuse, and what the run did not change behind a link is none either.
  put(copy, { 'near/r.txt': 'new', 'real/r.txt': 'new' }); ts.apply(x.keep);
  assert.equal(readFileSync(join(x.ws, 'real/r.txt'), 'utf8'), 'new'); assert.deepEqual(read(out), { 'gone.txt': 'shared', 'shared.txt': 'shared' });
} });

test('a removed file that came back keeps its access rights at the next Keep, although the old rollback folder stayed behind', { skip: windows }, t => {
  const x = box(t, { 'gone.txt': 'goes', 's.txt': 's' }, { 's.txt': 's' }, { 'gone.txt': 'changed by A', 's.txt': 's' }), file = join(x.ws, 'gone.txt'), rights = () => execFileSync('icacls.exe', [file], { encoding: 'utf8', windowsHide: true });
  execFileSync('icacls.exe', [file, '/inheritance:r', '/grant:r', '*S-1-5-11:(M)'], { windowsHide: true });
  const before = rights(), ts = x.open(); ts.apply(x.keep);
  instead('rmSync', (real, path, ...rest) => { if (/rollback-done/.test(path)) throw Object.assign(new Error('EPERM'), { code: 'EPERM' }); return real(path, ...rest); }, () => ts.apply(x.restore));
  assert.equal(statSync(file).nlink, 2);
  ts.apply({ id: 'run1', which: 'a' }); assert.equal(readFileSync(file, 'utf8'), 'changed by A'); assert.equal(rights(), before);
  ts.apply(x.restore); same(x.ws, { 'gone.txt': 'goes', 's.txt': 's' }, 'back'); assert.equal(rights(), before);
});

test('the version writes a file name in another case and changes the text: that is no change of the person', { skip: windows }, t => {
  const x = box(t, { 'Readme.md': 'old' }, { 'README.md': 'new' }, {}), ts = x.open(), text = () => readFileSync(join(x.ws, 'readme.md'), 'utf8');
  assert.equal(ts.apply(x.keep).files, 1); assert.equal(text(), 'new'); ts.apply(x.restore); same(x.ws, { 'Readme.md': 'old' }, 'back');
  put(x.ws, { 'Readme.md': 'mine' }); assert.throws(() => ts.apply(x.keep), /refusing to overwrite: README\.md/); assert.equal(text(), 'mine');
});

test('the version writes a folder name in another case, changes one file in it, removes one and adds one: Keep and Put back, whole and cut off', { skip: windows }, t => {
  const old = { 'Docs/a.txt': 'a old', 'Docs/b.txt': 'b old', 'z.txt': 'z' }, b = { 'docs/a.txt': 'a new', 'docs/c.txt': 'c', 'z.txt': 'z' }, x = box(t, old, b, b);
  for (const which of ['a', 'b']) {
    let ts = x.open(); ts.apply({ id: 'run1', which }); same(x.ws, { 'Docs/a.txt': 'a new', 'Docs/c.txt': 'c', 'z.txt': 'z' }, 'kept');
    ts = x.open(); assert.deepEqual(ts.apply(x.restore), { restored: true }); same(x.ws, old, 'back');
  }
  for (let at = 0; ; at++) {
    x.fresh(); const ended = endsAt(at, () => x.open().apply(x.keep)), ts = x.open(), { decision, half } = ts.status('run1');
    assert.equal(half, null, 'cut at ' + at); if (decision) ts.apply(x.restore); same(x.ws, old, 'cut at ' + at);
    if (!ended) { assert.ok(at > 5, String(at)); break; }
  }
});

test('at a start the originals of the three newest kept runs stay, each for 48 hours; an older one goes with its copies, and a run whose copies are still there stays in the list', t => {
  const x = box(t), HOUR = 3600_000, runs = (list, more = {}) => {
    rmSync(x.dir, { recursive: true, force: true });
    for (const [id, hours] of Object.entries(list)) {
      const run = join(x.dir, id), at = new Date(Date.now() - hours * HOUR);
      put(run, { 'A/f': 'f', 'B/f': 'f', 'rollback/f': 'f', 'run.json': JSON.stringify({ id, phase: 'completed', decision: 'a', workspace: x.ws, startedAt: at / 1000, finishedAt: at / 1000, b: { state: 'done', root: 'B' }, ...more }) });
      utimesSync(join(run, 'rollback'), at, at);
    }
  }, left = () => readdirSync(x.dir).sort().map(id => id + ': ' + readdirSync(join(x.dir, id)).filter(n => n !== 'run.json').join(' ')), ALL = ': A B rollback';
  runs({ n1: 1, n2: 2, n3: 3, n4: 4, n5: 5 }); let ts = x.open();
  assert.deepEqual(left(), ['n1' + ALL, 'n2' + ALL, 'n3' + ALL], 'three'); assert.deepEqual(ts.list().map(r => r.id).sort(), ['n1', 'n2', 'n3']);
  runs({ n1: 47, n2: 49 }); x.open(); assert.deepEqual(left(), ['n1' + ALL], 'for 48 hours');
  // All files are back, but the folder with the originals was in use: only that folder goes. Both versions can still be compared and kept.
  runs({ n1: 49 }, { decision: null, todo: [] });
  ts = instead('renameSync', (real, from, to) => { if (/rollback$/.test(from)) throw Object.assign(new Error('EPERM'), { code: 'EPERM' }); return real(from, to); }, () => x.open());
  assert.deepEqual(left(), ['n1: A B']); assert.equal(ts.status('n1').phase, 'completed');
});
