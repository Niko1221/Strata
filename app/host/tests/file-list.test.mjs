// Which files stand in the list of a turn: in a very big folder, after another chat worked in the same folder, and when a file is put back.
import test, { mock } from 'node:test';
import assert from 'node:assert/strict';
import fs, { mkdirSync, mkdtempSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DeliverableTracker, FolderClaims } from '../server/agent/deliverables.mjs';

const hourAgo = new Date(Date.now() - 3600_000);
function folder(t, files = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-list-')); t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 3 }));
  const put = (name, text) => { mkdirSync(join(dir, name, '..'), { recursive: true }); writeFileSync(join(dir, name), text); };
  for (const [name, text] of Object.entries(files)) { put(name, text); utimesSync(join(dir, name), hourAgo, hourAgo); }
  return { dir, put };
}
const list = files => files.map(f => `${f.status} ${f.path}`).sort();

test('a folder with more than 4,000 files: what a script writes behind them is listed, and an edited old file is no new one', t => {
  const { dir, put } = folder(t, { 'lib/one.js': 'x\n', 'src/old.js': 'line\n'.repeat(300) });
  // The folder lib seems to hold 4,500 more files. They are not on the disk, so the test takes no time.
  const real = fs.readdirSync, more = Array.from({ length: 4500 }, (_, i) => ({ name: `m${i}.js`, isFile: () => true, isDirectory: () => false }));
  mock.method(fs, 'readdirSync', (path, options) => (path === join(dir, 'lib') ? [...real(path, options), ...more] : real(path, options))); syncBuiltinESMExports();
  t.after(() => { mock.restoreAll(); syncBuiltinESMExports(); });
  const tracker = new DeliverableTracker(dir); tracker.snapshot();
  assert.equal(tracker.snapshotTruncated, true, 'the first look stops before src');
  put('reports/result.html', '<p>2</p>');
  assert.deepEqual(list(tracker.sweep()), ['created reports/result.html']);
  tracker.startedAt += 5000;   // the turn began well after the file was made
  put('src/old.js', 'line\n'.repeat(300) + 'one more\n');
  const file = tracker.check('src/old.js', { explicit: true });
  assert.deepEqual([file.status, file.added, file.removed], ['changed', null, null]);
});

test('after another chat worked for a moment in the folder, the files that scripts of a long turn make are listed again', t => {
  const { dir, put } = folder(t, { 'old.txt': 'old\n' }), claims = new FolderClaims(), long = new DeliverableTracker(dir, { claims, owner: 'long' });
  long.snapshot(); claims.begin(dir, 'long', inShared => long.rebase?.(inShared));
  put('before.txt', 'a\n'); assert.deepEqual(list(long.sweep()), ['created before.txt']);
  claims.begin(dir, 'short'); put('during.txt', 'nobody knows by whom\n'); assert.deepEqual(long.sweep(), []); claims.end(dir, 'short');
  put('late.txt', 'b\n'); assert.deepEqual(list(long.sweep()), ['created late.txt']);
});

test('a file that was changed and then put back is no result, whoever put it back', t => {
  const { dir, put } = folder(t, { 'keep.md': 'one\ntwo\n' }), tracker = new DeliverableTracker(dir);
  for (const byTool of [true, false]) {
    tracker.snapshot();
    put('keep.md', 'one\nTWO\n'); assert.equal(tracker.check('keep.md', { explicit: true }).status, 'changed');
    put('keep.md', 'one\ntwo\n'); if (byTool) tracker.check('keep.md', { explicit: true });
    assert.deepEqual(tracker.withdrawn().map(f => [f.type, f.path]), [['deliverable-removed', 'keep.md']]);
    assert.deepEqual(tracker.sweep(), []); assert.equal(tracker.outputs.size, 0);
  }
});
