// The proof of the whole engine: a goal that needs more steps than one session has. 104 files, one call each; a new session takes over where the last one ended.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { finish, lab, skip, write } from './helpers/goal-rig.mjs';

test('letters: 104 files are written in three sessions and about 105 requests', { skip, timeout: 600_000 }, async () => {
  const L = await lab();
  try {
    await L.start(); const dir = join(L.root, 'ws-letters'); let n = 1;
    const { P, run, row, asked } = await L.run('letters', 'letters: write l1.txt to l104.txt, one file each\ncheck: node letters.mjs', () => { while (existsSync(join(dir, `l${n}.txt`))) n++; return n > 104 ? finish() : write(`l${n}.txt`, 'letter ' + n); },
      { 'letters.mjs': "import { existsSync } from 'node:fs'; let n = 0; for (let i = 1; i <= 104; i++) if (!existsSync('l' + i + '.txt')) n++; if (n) { console.log('missing ' + n + ' of 104 letters'); process.exit(1); }" }, 500_000);
    assert.equal(run.state, 'done'); assert.deepEqual([row.state, row.part, run.rows.length], ['reached', 3, 1]); assert.equal(P.file('l104.txt'), 'letter 104');
    assert.ok(asked.length >= 105 && asked.length <= 107, `${asked.length} requests`); assert.equal(row.steps, asked.length);
    // no session carries the talk of the one before: the first request of each is short, and the second one knows the files
    const first = asked.filter(x => x.k === 0); assert.equal(first.length, 3); for (const x of first) assert.ok(x.rec.raw.length < 12_500, `first request ${x.rec.raw.length}`);
    assert.match(first[1].rec.raw, /l40\.txt/); assert.equal(P.wakes.length, 3, 'the page was called to each session');
    console.log(`# ${asked.length} requests, ${((asked.at(-1).rec.at - asked[0].rec.at) / 1000).toFixed(1)} s`);
  } finally { await L.close(); }
});
