// The list of files that a turn made, changed or deleted (deliverables.mjs), without the Harness. With it: turn-results.test.mjs.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, renameSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { ActivityGroups, DeliverableTracker, FolderClaims } from '../server/agent/deliverables.mjs';

const wait = ms => new Promise(r => setTimeout(r, ms));
const hourAgo = new Date(Date.now() - 3600_000);
function folder(t, files = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-files-')); t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 3 }));
  const put = (name, text) => { mkdirSync(join(dir, name, '..'), { recursive: true }); writeFileSync(join(dir, name), text); };
  for (const [name, text] of Object.entries(files)) { put(name, text); utimesSync(join(dir, name), hourAgo, hourAgo); }
  return { dir, put, at: name => join(dir, name) };
}
const list = files => files.map(f => `${f.status} ${f.path}`).sort();

test('a file shown before the first change of the turn stays a result: put back, and next to another file', t => {
  const { dir, put } = folder(t, { 'a.md': 'one\n' }), tr = new DeliverableTracker(dir);
  assert.equal(tr.shown('a.md').path, 'a.md');
  tr.snapshot();   // the first changing tool comes now
  assert.deepEqual([...tr.outputs.keys()], ['a.md']);
  put('b.md', 'b\n'); tr.check('b.md', { explicit: true });
  put('a.md', 'two\n'); tr.check('a.md', { explicit: true }); put('a.md', 'one\n'); tr.check('a.md', { explicit: true });
  assert.deepEqual(tr.withdrawn(), []); assert.deepEqual([...tr.outputs.keys()].sort(), ['a.md', 'b.md']);
});

test('one file named by its full path, a short one and in capitals is one file', t => {
  const { dir, put, at } = folder(t, { 'a.md': 'one\ntwo\n' }), out = [], tr = new DeliverableTracker(dir), g = new ActivityGroups({ emit: f => out.push(f), root: dir });
  tr.snapshot();
  const names = [at('a.md'), 'a.md', './a.md', ...(process.platform === 'win32' ? [at('a.md').replaceAll('\\', '/'), 'A.MD'] : [])];
  names.forEach((name, i) => { put('a.md', `one\nline ${i}\n`); g.card({ id: 'e' + i, name: 'edit', state: 'done', args: { file_path: name } }, tr.check(name, { explicit: true })); });
  g.end();
  assert.deepEqual(out.at(-1).counts, { edit: 1 }); assert.deepEqual(out.at(-1).files.map(f => f.path), ['a.md']);
  assert.deepEqual([out.at(-1).added, out.at(-1).removed], [names.length, names.length]);
  assert.deepEqual(list([...tr.outputs.values()]), ['changed a.md']);
  if (process.platform === 'win32') { assert.equal(tr.shown('A.MD').path, 'a.md'); assert.equal(tr.outputs.size, 1); }
});

test('a file written and then changed in one group counts once, with the lines of both steps', t => {
  const { dir, put } = folder(t), out = [], tr = new DeliverableTracker(dir), g = new ActivityGroups({ emit: f => out.push(f), root: dir }), text = Array.from({ length: 100 }, (_, i) => `line ${i}\n`).join('');
  tr.snapshot();
  for (const [id, name, now] of [['1', 'write', text], ['2', 'edit', text.replace('line 50\n', 'fifty\n')]]) { put('x.txt', now); g.card({ id, name, state: 'done', args: { file_path: 'x.txt' } }, tr.check('x.txt', { explicit: true })); }
  g.end(); assert.match(out.at(-1).line, /^Edited a file \+101 .1$/);
});

test('a new file that comes after a command returned is a result; an old file saved then is the person\'s', async t => {
  const { dir, put } = folder(t, { 'notes.txt': 'mine\n' }), tr = new DeliverableTracker(dir); tr.snapshot();
  tr.ran(Date.now() - 5); await wait(100);
  put('built.txt', 'by the program the command started'); put('notes.txt', 'mine, saved by hand\n');
  assert.deepEqual(list(tr.sweep()), ['created built.txt']);
  const quiet = new DeliverableTracker(dir); quiet.snapshot(); quiet.runs = [];   // only write and edit worked: no program can be left
  put('own.txt', 'the person'); assert.deepEqual(quiet.sweep(), []);
});

test('an old file that the turn deleted is named once; a temporary file is not', t => {
  const { dir, put, at } = folder(t, { 'old.txt': 'old\n', 'changed.md': 'one\n', 'sub/deep.txt': 'x\n' }), tr = new DeliverableTracker(dir); tr.snapshot();
  put('temp.txt', 'x'); tr.check('temp.txt', { explicit: true }); put('changed.md', 'two\n'); tr.check('changed.md', { explicit: true });
  for (const name of ['old.txt', 'temp.txt', 'changed.md', 'sub']) rmSync(at(name), { recursive: true });
  assert.deepEqual(tr.withdrawn().map(f => f.path).sort(), ['changed.md', 'temp.txt']);
  assert.deepEqual(list(tr.sweep()), ['deleted changed.md', 'deleted old.txt', 'deleted sub/deep.txt']);
  assert.deepEqual([tr.withdrawn(), tr.sweep()], [[], []]);
  assert.deepEqual(list([...tr.outputs.values()]), ['deleted changed.md', 'deleted old.txt', 'deleted sub/deep.txt']);
  // It comes back: with other text it is a changed file, with the old text nothing happened.
  put('old.txt', 'new\n'); assert.equal(tr.check('old.txt', { explicit: true }).status, 'changed');
  put('sub/deep.txt', 'x\n'); assert.deepEqual(tr.withdrawn().map(f => f.path), ['sub/deep.txt']); assert.deepEqual(tr.sweep(), []);
  const out = [], g = new ActivityGroups({ emit: f => out.push(f) }); g.addFile({ path: 'old.txt', status: 'deleted' }); g.end(); assert.deepEqual(out, []);
});

test('what the person deleted while no tool worked is not named', async t => {
  const { dir, put, at } = folder(t, { 'mine.txt': 'a\n', 'x/agent.txt': 'b\n' }), tr = new DeliverableTracker(dir); tr.snapshot();
  rmSync(at('mine.txt')); await wait(2300);
  const from = Date.now(); rmSync(at('x/agent.txt')); tr.ran(from);
  assert.deepEqual(list(tr.sweep()), ['deleted x/agent.txt']);
  put('later.txt', 'x'); tr.ran(Date.now() - 5);   // the folder changes again: the first look counts
  assert.deepEqual(list(tr.sweep()), ['created later.txt']);
});

test('a moved file and a moved folder: gone here, there now, although the times are old', async t => {
  const { dir, at } = folder(t, { 'a.md': 'a\n', 'src/in/b.js': 'b\n' }), tr = new DeliverableTracker(dir); await wait(2300); tr.snapshot();
  const from = Date.now(); renameSync(at('a.md'), at('z.md')); renameSync(at('src'), at('lib')); tr.ran(from);
  assert.deepEqual(list(tr.sweep()), ['created lib/in/b.js', 'created z.md', 'deleted a.md', 'deleted src/in/b.js']);
});

test('chats that share a folder: nobody is told that he deleted the file of the other', t => {
  const { dir, at } = folder(t, { 'a.md': 'a\n' }), claims = new FolderClaims();
  const a = new DeliverableTracker(dir, { claims, owner: 'a' }); a.snapshot(); claims.begin(dir, 'a', inShared => a.rebase(inShared));
  claims.begin(dir, 'b'); rmSync(at('a.md')); assert.deepEqual(a.sweep(), []); claims.end(dir, 'b');
  assert.deepEqual(a.sweep(), []); claims.end(dir, 'a');
});

test('a chat in a folder inside the other one: what it deletes and makes is not taken for the work of the other', t => {
  const { dir, put, at } = folder(t, { 'sub/shared.md': 'a\n', 'mine.md': 'b\n' }), claims = new FolderClaims();
  const a = new DeliverableTracker(dir, { claims, owner: 'a' }); a.snapshot(); claims.begin(dir, 'a', inShared => a.rebase(inShared));
  assert.equal(claims.busy(dir, 'a'), false); claims.begin(at('sub'), 'b'); assert.equal(claims.busy(dir, 'a'), true);
  rmSync(at('sub/shared.md')); rmSync(at('mine.md')); assert.deepEqual(list(a.sweep()), ['deleted mine.md']);
  claims.end(at('sub'), 'b'); assert.equal(claims.busy(dir, 'a'), false); assert.deepEqual(a.sweep(), []);
  // One after the other: the command that A left running is told what B reported, whichever folder lies in the other.
  const left = new DeliverableTracker(dir), inner = new DeliverableTracker(at('sub')), since = Date.now();
  put('sub/old.md', 'x\n'); put('sub/.git/index', 'x'); left.snapshot(); inner.snapshot();
  put('sub/b.md', 'by B\n'); rmSync(at('sub/old.md')); inner.check('.git/index2'); assert.deepEqual(list(inner.sweep()), ['created b.md', 'deleted old.md']);
  left.learn(inner); put('job.txt', 'by the command'); left.ran(since); assert.deepEqual(list(left.sweep()), ['created job.txt']);
  const outer = new DeliverableTracker(dir), low = new DeliverableTracker(at('sub')); outer.snapshot(); low.snapshot();
  put('top.md', 'x'); put('sub/c.md', 'x'); outer.sweep(); low.learn(outer); low.ran(since); assert.deepEqual(low.sweep(), []);
});

test('what the person deleted while a command waited for his yes is not taken for the work of the command', async t => {
  const { dir, put, at } = folder(t, { 'gone.txt': 'a\n', 'by-agent.txt': 'b\n' }), tr = new DeliverableTracker(dir); tr.snapshot();
  rmSync(at('gone.txt')); await wait(2300);
  tr.noteGone(); const yes = Date.now();   // he says yes now
  put('two.txt', 'x'); rmSync(at('by-agent.txt')); tr.ran(yes);
  assert.deepEqual(list(tr.sweep()), ['created two.txt', 'deleted by-agent.txt']);
});

test('a command of an earlier turn: its files are found later, the files of the turn between are not found again', t => {
  const { dir, put, at } = folder(t, { 'old.txt': 'old\n', 'told.txt': 'x\n' }), one = new DeliverableTracker(dir); one.snapshot();
  rmSync(at('told.txt')); assert.deepEqual(list(one.sweep()), ['deleted told.txt']);   // the turn itself names it, the look that goes on does not
  const left = new DeliverableTracker(dir); left.snapshot(one); const since = Date.now();
  put('job.txt', 'by the command');
  const two = new DeliverableTracker(dir); two.snapshot();
  put('two.txt', 'by the second turn'); two.check('two.txt', { explicit: true }); rmSync(at('old.txt')); assert.deepEqual(list(two.sweep()), ['deleted old.txt']);
  left.learn(two); left.ran(since);
  assert.deepEqual(list(left.sweep()), ['created job.txt']);
});
