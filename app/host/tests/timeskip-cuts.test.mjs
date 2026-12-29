/** Time-skip after the end of the app, the harder places: twice inside one long file, and a file where the version has a folder. See timeskip-crash. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync, renameSync } from 'node:fs';
import { join } from 'node:path';
import { box, endsAt, long, same } from './helpers/timeskip-box.mjs';

test('the app ends inside a long file during Keep, and again inside it during the start: the next start has the original', t => {
  let twice = 0;
  for (const [old, b] of [[200, 140], [140, 200]]) {
    const files = { 'long.bin': long('o', old) }, x = box(t, files, { 'long.bin': long('n', b) }, files);
    for (let first = 0; first < 40; first++) {
      x.fresh();
      if (!endsAt(first, () => x.open().apply(x.keep))) break;
      const cut = readFileSync(join(x.ws, 'long.bin'));
      if (!existsSync(x.back) || cut.equals(Buffer.from(files['long.bin']))) continue;
      for (let second = 0; second < 40; second++) {
        if (second) { x.fresh(); endsAt(first, () => x.open().apply(x.keep)); }
        if (!endsAt(second, () => x.open())) break;
        twice++;
        const { decision, half } = x.open().status('run1');
        assert.deepEqual([decision, half], [null, null], `cut at ${first} and ${second}`); same(x.ws, files, `cut at ${first} and ${second}`);
      }
    }
  }
  assert.ok(twice > 40, String(twice));
});

test('the version has a folder where a file was, and a file where a folder was: Keep, Put back, and the end of the app at any moment', t => {
  const old = { lib: 'one file', 'doc/deep/a.txt': 'a', 'doc/b.txt': 'b' }, b = { 'lib/one.txt': 'one', 'lib/two/c.txt': 'c', doc: 'now a file' }, x = box(t, old, b, old);
  let ts = x.open();
  ts.apply(x.keep); same(x.ws, b, 'kept'); assert.deepEqual(ts.apply(x.restore), { restored: true }); same(x.ws, old, 'back');
  for (let at = 0; ; at++) {
    x.fresh(); ts = x.open();
    const ended = endsAt(at, () => { ts.apply(x.keep); ts.apply(x.restore); });
    const { decision, half } = x.open().status('run1');
    assert.equal(half, null, 'cut at ' + at); same(x.ws, decision ? b : old, 'cut at ' + at);
    if (!ended) { assert.ok(at > 12, String(at)); break; }
  }
  // The person has put a file of their own into the folder: it stays, and so does all the rest.
  x.fresh(); ts = x.open(); const mine = join(x.ws, 'doc/mine.txt'); renameSync(join(x.ws, 'doc/b.txt'), mine);
  assert.throws(() => ts.apply(x.keep), /refusing to overwrite: doc changed/);
  same(x.ws, { lib: 'one file', 'doc/deep/a.txt': 'a', 'doc/mine.txt': 'b' }, 'refused'); assert.equal(ts.status('run1').half, null);
});
