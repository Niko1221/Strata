/**
 * Time-skip after the end of the app at any moment: what the host says is in the folder is in the folder, whole, after the next start.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { chmodSync, existsSync, linkSync, mkdirSync, readFileSync, rmSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { A, NEW, OLD, box, endsAt, instead, judge, same } from './helpers/timeskip-box.mjs';

test('the app ends at any moment of "Put the original back" and Keep: what the host says is in the folder, whole, after the next start', t => {
  const x = box(t), other = join(x.root, 'other.txt'); let ts = x.open(), at = 0;
  for (; at < 300; at++) {
    const { decision } = ts.status('run1');
    if (decision === 'b') ts.apply(x.restore);
    if (decision !== 'a') ts.apply({ id: 'run1', which: 'a' });
    // The file has a second name outside the project, and is read-only: that name never changes.
    rmSync(other, { force: true }); linkSync(join(x.ws, 'a.txt'), other); chmodSync(other, 0o444);
    if (!endsAt(at, () => { ts.apply(x.restore); ts.apply(x.keep); })) break;
    assert.deepEqual([readFileSync(other, 'utf8'), statSync(other).mode & 0o200], [A['a.txt'], 0], `cut at change ${at}`);
    ts = judge(x, `cut at change ${at}`);
  }
  same(x.ws, NEW, 'not cut'); assert.ok(at > 30 && at < 300, String(at));
});

test('the app ends again while the start puts a cut version back', t => {
  const x = box(t);
  for (let at = 0; ; at++) {
    x.fresh(); x.open().apply(x.keep); x.save({ ...JSON.parse(readFileSync(x.meta, 'utf8')), decision: null });   // Keep ended before it saved what it did
    const ended = endsAt(at, () => { x.open(); });
    judge(x, `start cut at change ${at}`);
    if (!ended) { assert.ok(at > 8, String(at)); break; }
  }
});

test('Put back leaves its old folder behind when another program reads in it; a version kept after that stays over a start', t => {
  for (const name of ['rmSync', 'renameSync']) {
    const x = box(t), ts = x.open();
    ts.apply(x.keep);
    const held = (real, path, ...rest) => { if (/rollback(-done.*)?$/.test(path)) throw Object.assign(new Error('EPERM: held'), { code: 'EPERM' }); return real(path, ...rest); };
    assert.deepEqual(instead(name, held, () => ts.apply(x.restore)), { restored: true });
    same(x.ws, OLD, name);
    if (name === 'renameSync') assert.throws(() => instead(name, held, () => ts.apply(x.keep)), /Another program is using the folder .*rollback\. Close it there/);
    ts.apply(x.keep);
    assert.equal(judge(x, name).status('run1').decision, 'b');
    // The old folder is still held: the next one has a name of its own.
    if (name === 'rmSync') instead(name, held, () => { const again = x.open(); for (let i = 0; i < 2; i++) { again.apply(x.restore); assert.equal(existsSync(x.back), false, 'done ' + i); again.apply(x.keep); } });
  }
});

test('Keep that cannot save its decision is not done; "Put the original back" that cannot save it does not begin', t => {
  const x = box(t), ts = x.open(), block = join(x.run, 'run.json.new');
  mkdirSync(block); assert.throws(() => ts.apply(x.keep));
  same(x.ws, OLD, 'Keep that cannot save'); assert.equal(ts.status('run1').decision, null);
  rmSync(block, { recursive: true }); let saves = 0;
  assert.throws(() => instead('renameSync', (real, from, to) => { if (to === x.meta && ++saves === 2) throw Object.assign(new Error('ENOSPC'), { code: 'ENOSPC' }); return real(from, to); }, () => ts.apply(x.keep)), { code: 'ENOSPC' });
  same(x.ws, OLD, 'Keep without a saved decision'); assert.equal(ts.status('run1').decision, null);
  mkdirSync(block);
  rmSync(block, { recursive: true }); ts.apply(x.keep);
  mkdirSync(block); assert.throws(() => ts.apply(x.restore));
  same(x.ws, NEW, 'Put back without a saved decision'); assert.equal(ts.status('run1').decision, 'b');
  rmSync(block, { recursive: true }); ts.apply(x.restore); same(x.ws, OLD, 'at last');
});
