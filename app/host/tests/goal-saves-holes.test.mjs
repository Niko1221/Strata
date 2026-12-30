// Holes that an earlier form of the saves and of the gate had. BIG=<folder with node_modules> runs the look at real packages too.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { tmpdir } from 'node:os';
import { delimiter, dirname, join, resolve } from 'node:path';
import { Saves, openSaves } from '../server/agent/project-saves.mjs';
import { openGate } from '../server/agent/goal-gate.mjs';
import { runCheck } from '../server/agent/check-runner.mjs';
import { nodeExec } from './helpers/node-exec.mjs';
const windows = process.platform === 'win32';
process.env.PATH = dirname(process.execPath) + delimiter + process.env.PATH;
function wipe(p) { const s = fs.lstatSync(p, { throwIfNoEntry: false }); if (!s) return; if (s.isDirectory()) { for (const n of fs.readdirSync(p)) wipe(join(p, n)); fs.rmdirSync(p); } else { try { fs.chmodSync(p, 0o666); } catch { /* gone */ } fs.unlinkSync(p); } }
function place(t) {
  const base = fs.mkdtempSync(join(tmpdir(), 'h-')), root = join(base, 'Projekt ü'), db = join(base, 'd', 'x.db'), open = []; fs.mkdirSync(root);
  t.after(() => { for (const s of open) try { s.close(); } catch { /* closed */ } wipe(base); });
  return { base, root, db, put: (p, b) => { fs.mkdirSync(dirname(join(root, p)), { recursive: true }); fs.writeFileSync(join(root, p), b); }, get: p => fs.readFileSync(join(root, p), 'utf8'), has: p => fs.existsSync(join(root, p)),
    saves: (o = {}) => { const s = new Saves(db, root, { reserve: 0, patience: 200, ...o }); open.push(s); return s; } };
}
const cmd = (s, work, who) => { s.before('c'); work(); return s.after('c', who); }, nums = s => s.versions().map(v => v.n);

test('1 a set-aside state stays although the caller forgot to pin it', t => {
  const x = place(t), s = x.saves(); x.put('a.txt', '0'); s.save(0); cmd(s, () => x.put('a.txt', 'try 1')); s.save(-2, { pinned: [-2] });
  s.promote(-2, -1001, { pinned: [] }); assert.ok(nums(s).includes(-1001), 'versions ' + nums(s));
});
test('2 a claim does not drop the state the goal is compared with', async t => {
  const x = place(t), s = x.saves(); for (let n = 0; n <= 6; n++) { x.put('a.txt', `v${n}`); s.save(n, { pinned: [2] }); } s.close();
  const saves = openSaves(x.db, x.root, { reserve: 0 }); await saves.ready; await saves.before('c'); x.put('a.txt', 'work'); await saves.after('c');
  const g = openGate({ saves, base: 2, root: x.root, work: join(x.base, 'side'), run: async () => { throw Error('no check'); }, goal: { command: null, person: true } });
  const r = await g.claim(), left = (await saves.versions()).map(v => v.n); await saves.close(); assert.equal(r.ok, true); assert.ok(left.includes(2), 'versions ' + left);
});
test('3 a log of a command is no work, one that a file tool wrote is', async t => {
  const x = place(t); x.put('a.txt', '0'); const saves = openSaves(x.db, x.root, { reserve: 0 }); await saves.ready; await saves.save(0);
  await saves.before('c'); x.put('logs/debug.log', 'x'); await saves.after('c');
  const claim = () => openGate({ saves, base: 0, root: x.root, work: join(x.base, 'side'), run: async () => ({ state: 'passed', tests: null, failed: [], warn: [] }), goal: { command: 'node ok.mjs', person: true, before: { state: 'passed', failed: [] } } }).claim();
  const r = await claim(); assert.deepEqual([r.no, r.data?.files], ['unseen', ['logs/']], JSON.stringify(r).slice(0, 200));
  await saves.touch('logs/plan.md', false); x.put('logs/plan.md', 'the plan'); await saves.touch('logs/plan.md', true); const w = await claim(); await saves.close(); assert.equal(w.ok, true, JSON.stringify(w).slice(0, 200));
});
test('4 what only the check wrote is no work either', async t => {
  const x = place(t); x.put('a.txt', '0'); x.put('ok.mjs', "import { writeFileSync } from 'node:fs'; writeFileSync('report.xml', String(Math.random()));"); const saves = openSaves(x.db, x.root, { reserve: 0 }); await saves.ready; await saves.save(0);
  const run = async (command, root) => { await saves.before('k'); try { return await runCheck({ command, root, exec: nodeExec, repeat: false }); } finally { await saves.after('k', 'check'); } };
  const before = await run('node ok.mjs', x.root), g = openGate({ saves, base: 0, root: x.root, work: join(x.base, 'side'), run, goal: { command: 'node ok.mjs', person: true, before } });
  const r = await g.claim(); await saves.close(); assert.equal(r.no, 'idle', JSON.stringify(r).slice(0, 200));
});
test('5 a check that formats a file of the goal does not take the work away', async t => {
  const x = place(t); x.put('a.txt', '0'); const s = x.saves(); s.save(0); cmd(s, () => x.put('a.txt', 'agent')); cmd(s, () => x.put('a.txt', 'agent, formatted'), 'check');
  assert.equal(s.compare(0).find(d => d.path === 'a.txt').who, 'command');
  s.save(1); cmd(s, () => x.put('a.txt', 'only the check'), 'check'); assert.equal(s.compare(1).find(d => d.path === 'a.txt').who, 'check');
});
test('6 giving up a going back leaves no hole and is not done again', t => {
  const x = place(t); x.put('a.txt', 'v0'); x.put('b.txt', 'v0'); let bad = true, hit = 0; const s = x.saves({ step: w => { if (bad && w === (windows ? 'old one aside' : 'written, not renamed') && !hit++) throw Object.assign(Error('x'), { code: 'EBUSY' }); } }); s.save(0);
  cmd(s, () => { x.put('a.txt', 'agent'); x.put('b.txt', 'agent'); }); fs.chmodSync(join(x.root, 'a.txt'), 0o444);
  const r = s.restore(0, { id: 'back' }); assert.equal(r.ok, false); assert.deepEqual(r.locked, ['a.txt']); s.giveUp(); bad = false;
  assert.ok(x.has('a.txt'), 'a.txt is gone from the folder'); const again = s.restore(0, { id: 'back' }); assert.ok(again.keep.some(k => k.path === 'a.txt' && k.why === 'held'), JSON.stringify(again)); assert.equal(x.get('b.txt'), 'v0'); assert.deepEqual(fs.readdirSync(x.root).sort(), ['a.txt', 'b.txt']);
});
test('7 files left out of a going back are named', t => {
  const x = place(t); x.put('a.txt', 'v0'); x.put('b.txt', 'v0'); const s = x.saves(); s.save(0); cmd(s, () => { x.put('a.txt', 'agent'); x.put('b.txt', 'agent'); });
  const r = s.restore(0, { but: ['a.txt'] }); assert.ok(r.keep.some(k => k.path === 'a.txt'), JSON.stringify(r)); assert.equal(x.get('a.txt'), 'agent');
});
test('8 a full disk in the proof is no answer about the work', async t => {
  const x = place(t); x.put('src/a.mjs', 'export const a = 1;\n'); x.put('package.json', '{"type":"module"}'); const saves = openSaves(x.db, x.root, { reserve: 0 }); await saves.ready; await saves.save(0);
  await saves.before('c'); x.put('src/a.mjs', 'export const a = 2;\n'); x.put('tests/a.test.mjs', "import test from 'node:test'; import assert from 'node:assert/strict'; import { a } from '../src/a.mjs'; test('a is 2', () => assert.equal(a, 2));\n"); await saves.after('c');
  const full = { ...saves, lay: async () => { throw Object.assign(Error('ENOSPC'), { code: 'ENOSPC' }); } }, g = openGate({ saves: full, base: 0, root: x.root, work: join(x.base, 'side'), run: (command, root) => runCheck({ command, root, exec: nodeExec, repeat: false }), goal: { command: null, person: true } });
  let r; try { r = await g.claim(); } catch (e) { r = { threw: e.message }; } await saves.close(); assert.equal(r.ok, true, JSON.stringify(r)); assert.notEqual(r.label, 'own');
});
test('10 a file that the agent has just written and another program holds is not the person\'s', { skip: windows ? false : 'only Windows can hold a file so that nobody else opens it' }, async t => {
  const x = place(t), s = x.saves(); x.put('a.txt', 'v0'); s.save(0); cmd(s, () => x.put('a.txt', 'agent'));
  const { spawn } = await import('node:child_process'), h = spawn('powershell.exe', ['-NoProfile', '-Command', `$f=[IO.File]::Open('${join(x.root, 'a.txt')}','Open','Read','None'); 'held'; Start-Sleep 30`], { windowsHide: true }); await new Promise(r => h.stdout.once('data', r));
  let held; try { s.look(); held = s.restore(0); } finally { const gone = new Promise(r => h.once('exit', r)); h.kill(); await gone; }
  assert.equal(held.code, 'LOCKED', JSON.stringify(held)); assert.equal(s.restore(0).ok, true); assert.equal(x.get('a.txt'), 'v0');
});
test('9 the look at installed packages is cheap on a real folder', { skip: !process.env.BIG }, async t => {
  const x = place(t), big = resolve(process.env.BIG), saves = openSaves(x.db, big, { reserve: 0, skip: undefined }); await saves.ready; let block = 0, last = performance.now(); const beat = setInterval(() => { const n = performance.now(); block = Math.max(block, n - last - 5); last = n; }, 5);
  await new Promise(r => setTimeout(r, 30)); const t0 = performance.now(), n = (await saves.packages()).length, ms = performance.now() - t0; await new Promise(r => setTimeout(r, 30)); clearInterval(beat); await saves.close();
  console.log(`packages ${n}, ${Math.round(ms)} ms, blocked ${Math.round(block)} ms`); assert.ok(n > 0); assert.ok(block < 300, `${Math.round(block)} ms blocked`);
});
