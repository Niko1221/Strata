// A run with looks, killed at every step (PART of PARTS), and for every second one killed again at the next start: always the same end.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Saves } from '../server/agent/project-saves.mjs';
import { openRows as open9 } from '../server/agent/goal-rows.mjs';
import { dirname } from 'node:path';
const openRows = (file, step) => { const r = open9(dirname(file), { point: p => step?.('rows ' + p) }), putRun = r.putRun; if (r.failed) throw Error(r.failed); return { ...r, commit: (run, goal, ...more) => r.commit(Object.assign(run, { chat: run.chat ?? 'c-' + run.id }), goal && Object.assign(goal, { run: goal.run ?? run.id, seq: goal.seq ?? (goal.seq = r.goals(run.id).length + 1) }), ...more) }; };
const LIFE = join(import.meta.dirname, 'helpers/goal-look-life.mjs'), part = Number(process.env.PART ?? 0), parts = Number(process.env.PARTS ?? 9);
function wipe(p) { const s = fs.lstatSync(p, { throwIfNoEntry: false }); if (!s) return; if (s.isDirectory()) { for (const n of fs.readdirSync(p)) wipe(join(p, n)); fs.rmdirSync(p); } else fs.unlinkSync(p); }
const live = (base, at) => spawnSync(process.execPath, ['--no-warnings', LIFE, base], { env: { ...process.env, KILL_AT: String(at) }, encoding: 'utf8' });
const files = (root, at = '') => Object.fromEntries(fs.readdirSync(join(root, at), { withFileTypes: true }).flatMap(e => e.isDirectory() ? Object.entries(files(root, at + e.name + '/')) : [[at + e.name, fs.readFileSync(join(root, at, e.name), 'utf8')]]).sort());
function end(base) {
  const root = join(base, 'Projekt ü'), rows = openRows(join(base, 'runs.sqlite')), s = new Saves(join(base, 'x.db'), root, { reserve: 0 });
  try { const { op, base: at, looks, turn } = rows.run('r1'); return { files: files(root), versions: s.versions().map(v => v.n).filter(n => n >= 0), op, at, looks, turn, goals: ['g1', 'g2', 'g3'].map(id => { const g = rows.goal(id); return [g.state, g.n ?? null]; }), diffs: rows.diffs().map(d => [d.goal, d.text]) }; } finally { rows.close(); s.close(); }
}
test('killed at every step of looks and found goals', { timeout: 170_000 }, t => {
  const place = () => { const b = fs.mkdtempSync(join(tmpdir(), 'k-')); t.after(() => wipe(b)); return b; };
  const free = place(); let r = live(free, 0); assert.equal(r.status, 0, r.stderr); const want = end(free), total = Number(/steps (\d+)/.exec(r.stdout)[1]); let kills = 0;
  assert.deepEqual(want.files, { 'a.txt': 'v2\n', 'mine.txt': 'typed during goal 2', 'tests/d.test.txt': 'red\n' }); assert.deepEqual(want.goals, [['reached', 1], ['parked', null], ['reached', 2]]); assert.deepEqual(want.versions, [0, 1, 2]);
  assert.doesNotMatch(want.diffs.find(d => d[0] === 'g3')[1], /d\.test/, 'the change of the goal starts after its test');
  for (let at = 1 + part; at <= total; at += parts) { const base = place(); r = live(base, at); if (r.status !== 0) { kills++; r = live(base, at % 2 ? 2 : 0); if (r.status !== 0) r = live(base, 0); } assert.equal(r.status, 0, `step ${at}: ${r.stderr}`); assert.deepEqual(end(base), want, `killed at step ${at}`); }
  t.diagnostic(`${kills} kills at ${total} steps`);
});
