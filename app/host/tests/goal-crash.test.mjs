// Many goals, an accident in every tenth: the app is killed at any moment, the Harness ends in a command, another program holds a file, the person types.
// At the end the folder is the last version and what the person typed, and rows, versions and files say the same. GOALS=200 SEED=n for the long form.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
const total = Number(process.env.GOALS || 60), life = join(import.meta.dirname, 'goal-crash-life.mjs');

test(`${total} goals with an accident in every tenth`, { timeout: 600_000 }, t => {
  const base = mkdtempSync(join(tmpdir(), 'crash-')); t.after(() => rmSync(base, { recursive: true, force: true, maxRetries: 20, retryDelay: 200 }));
  let r = null, kills = -1; const from = Date.now(); do { r = spawnSync(process.execPath, ['--no-warnings', life, base, String(total)], { encoding: 'utf8' }); kills++; } while (r.status === null || (process.platform === 'win32' && r.status === 1 && !r.stderr && !r.stdout)); assert.equal(r.status, 0, r.stdout + r.stderr);
  const e = JSON.parse(r.stdout), bad = i => i % 5 === 0, last = {}, typed = {}, done = []; assert.ok(kills >= Math.floor(total / 40), `${kills} kills`);
  for (let i = 1; i <= total; i++) { if (!bad(i)) { last[`f${i % 7}.txt`] = last[`sub/new${i % 4}.txt`] = `goal ${i}`; done.push(i); } else if (i % 10 === 0 && [0, 3].includes((i / 10) % 4)) typed[`mine${i % 3}.txt`] = `typed during goal ${i}`; }
  const sorted = o => Object.fromEntries(Object.entries(o).sort(([a], [b]) => (a < b ? -1 : 1))); assert.deepEqual(sorted(e.files), sorted({ ...last, ...typed, 'all.txt': done.map(i => i + '\n').join('') }));
  assert.deepEqual(e.changes.includes('goal-changes') ? e.left : [], []); assert.equal(e.op, null); assert.deepEqual(e.kept.filter(k => k.why !== 'yours'), []);
  assert.deepEqual(e.goals.map(g => g.i), Array.from({ length: total }, (_, i) => i + 1), 'each goal once, in its order'); assert.deepEqual(e.goals.filter(g => !bad(g.i)).map(g => [g.state, g.n]), done.map((_, k) => ['reached', k + 1])); assert.ok(e.goals.filter(g => bad(g.i)).every(g => g.state === 'parked' && g.n === null));
  assert.equal(e.base, done.length); assert.deepEqual(e.back, [1, done.length - 2, done.length - 1, done.length]); console.log(`# ${kills} kills, ${((Date.now() - from) / 1000).toFixed(1)} s`);
});
