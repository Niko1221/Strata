// A .env that the app changed while it worked on something of its own (a look) comes back, also when the app was killed in it or another program holds the file.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { keysBack, keysLeft } from '../server/agent/goal-points.mjs';
import { Saves } from '../server/agent/project-saves.mjs';

const WINDOWS = process.platform === 'win32', real = 'KEY=real\n', wait = ms => new Promise(r => setTimeout(r, ms));
const until = async (ok, what) => { for (let i = 0; i < 400; i++) { if (await ok()) return; await wait(50); } assert.fail('waited in vain: ' + what); };
function wipe(p) { const s = fs.lstatSync(p, { throwIfNoEntry: false }); if (!s) return; if (s.isDirectory()) { for (const n of fs.readdirSync(p)) wipe(join(p, n)); fs.rmdirSync(p); } else fs.unlinkSync(p); }
/** The versions of a project lie where goal-points.mjs looks for them. */
function place(t, files = { 'a.txt': 'v0', '.env': real }) {
  const base = fs.mkdtempSync(join(fs.realpathSync.native(tmpdir()), 's-keys-')), root = join(base, 'Projekt ü'), goals = join(base, 'data', 'goals'), db = join(goals, 'saves', createHash('sha256').update(root).digest('hex').slice(0, 16) + '.db'), open = []; fs.mkdirSync(root);
  const x = { base, root, goals, db, keys: db + '.keys', put: (p, b) => { fs.mkdirSync(dirname(join(root, p)), { recursive: true }); fs.writeFileSync(join(root, p), b); }, get: p => fs.readFileSync(join(root, p), 'utf8'), has: p => fs.existsSync(join(root, p)),
    saves: (o = {}) => { const s = new Saves(db, root, { reserve: 0, patience: 200, ...o }); open.push(s); return s; }, held: () => fs.existsSync(db + '.keys') };
  t.after(() => { for (const s of open) try { s.close(); } catch { /* closed */ } wipe(base); });
  for (const [p, b] of Object.entries(files)) x.put(p, b); return x;
}
const command = (s, work) => { s.before('c'); work(); s.after('c'); }, look = x => { const s = x.saves(); s.save(0); s.save(-2); s.holdSecrets('look-1'); return s; };
/** As a kill leaves it: nothing is said, nothing is written any more. */
const killed = s => s.db.close();

test('the text of the person is on disk before a look may change it, and gone when the look is over', t => {
  const x = place(t), s = look(x); assert.ok(x.held()); assert.doesNotMatch(fs.readFileSync(x.db, 'latin1'), /KEY=real/, 'no version holds it');
  if (!WINDOWS) assert.equal(fs.statSync(x.keys).mode & 0o777, 0o600);
  command(s, () => x.put('.env', 'KEY=test')); s.save(-2); assert.equal(x.get('.env'), real); assert.ok(x.held(), 'the look goes on'); s.holdSecrets(null); assert.ok(!x.held()); assert.deepEqual(s.keys(), ['.env']);
  const none = place(t, { 'a.txt': 'v0' }), n = look(none); assert.ok(!none.held(), 'a folder without keys has no such file'); n.holdSecrets(null);
});

test('killed behind a command, in one and after a file tool: the next start has it back, at once and also without goals', async t => {
  for (const how of ['behind a command', 'in a command', 'deleted by a command', 'file tool']) {
    const x = place(t), s = look(x), spoil = () => (how.startsWith('deleted') ? fs.unlinkSync(join(x.root, '.env')) : x.put('.env', 'KEY=test'));
    if (how === 'in a command') { s.before('c'); spoil(); } else if (how === 'file tool') { s.touch('.env', false); spoil(); s.touch('.env', true); } else command(s, spoil);
    killed(s); assert.notEqual(x.has('.env') && x.get('.env'), real, how); assert.deepEqual(keysLeft(x.goals), [x.root], how);
    await keysBack(x.goals); assert.equal(x.get('.env'), real, how); assert.ok(!x.held(), how); assert.deepEqual(keysLeft(x.goals), []);
    const again = x.saves(); assert.deepEqual(again.keys(), ['.env'], how + ': it is said'); assert.deepEqual(again.look(), [], how);
  }
});

test('what the person wrote stays: in the look, after the kill, and a file that he deleted', async t => {
  for (const how of ['in the look', 'after the kill', 'deleted after the kill']) {
    const x = place(t), s = look(x); if (how === 'in the look') { x.put('.env', 'KEY=mine'); s.look(); }
    command(s, () => x.put('.env', 'KEY=test')); killed(s); if (how !== 'in the look') { await wait(30); if (how.startsWith('deleted')) fs.unlinkSync(join(x.root, '.env')); else x.put('.env', 'KEY=mine'); }
    await keysBack(x.goals); assert.equal(x.has('.env') ? x.get('.env') : null, how.startsWith('deleted') ? null : 'KEY=mine', how); assert.ok(!x.held(), how);
  }
});

test('a process that is killed in the middle of a look', { timeout: 60_000 }, async t => {
  const x = place(t), code = `import { Saves } from ${JSON.stringify(new URL('../server/agent/project-saves.mjs', import.meta.url).href)}; import { writeFileSync } from 'node:fs';
    const s = new Saves(${JSON.stringify(x.db)}, ${JSON.stringify(x.root)}, { reserve: 0 }); s.save(0); s.save(-2); s.holdSecrets('look'); s.before('c'); writeFileSync(${JSON.stringify(join(x.root, '.env'))}, 'KEY=test'); console.log('spoiled'); setInterval(() => {}, 1000);`;
  const child = spawn(process.execPath, ['--input-type=module', '-e', code], { stdio: ['ignore', 'pipe', 'inherit'], windowsHide: true }), gone = new Promise(r => child.once('exit', r)); t.after(() => child.kill('SIGKILL'));
  await new Promise(r => child.stdout.once('data', r)); assert.equal(x.get('.env'), 'KEY=test'); child.kill('SIGKILL'); await gone;
  await keysBack(x.goals); assert.equal(x.get('.env'), real); assert.ok(!x.held());
});

test('a kill between the two writes leaves the old file or the whole new one, never a half', t => {
  const x = place(t), s = look(x), was = fs.readFileSync(x.keys, 'utf8'); fs.writeFileSync(x.keys + '.new', was.slice(0, 40)); command(s, () => x.put('.env', 'KEY=test')); killed(s);
  assert.deepEqual(keysLeft(x.goals), [x.root]); assert.ok(!fs.existsSync(x.keys + '.new')); const again = x.saves(); assert.equal(x.get('.env'), real); killed(again);
  fs.writeFileSync(x.keys, was.slice(0, 40)); assert.deepEqual(keysLeft(x.goals), []); const s2 = x.saves(); assert.ok(!x.held()); assert.equal(fs.readdirSync(dirname(x.db)).filter(f => /\.keys\.damaged-\d+$/.test(f)).length, 1, 'put aside, not deleted'); s2.look();
});

test('another program holds .env at the end of a look: it is asked again, and what somebody wrote since stays', { skip: !WINDOWS && 'only Windows locks files', timeout: 90_000 }, async t => {
  for (const how of ['let go', 'written since', 'closed before']) {
    const x = place(t), s = look(x), file = join(x.root, '.env'); command(s, () => x.put('.env', 'KEY=test'));
    const holder = spawn('powershell.exe', ['-NoProfile', '-Command', `$f=[IO.File]::Open('${file}','Open','Read','Read'); 'held'; Start-Sleep 60`], { windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] }), gone = new Promise(r => holder.once('exit', r)); t.after(() => holder.kill()); await new Promise(r => holder.stdout.once('data', r));
    s.save(-2); s.holdSecrets(null); assert.equal(x.get('.env'), 'KEY=test', how); assert.ok(x.held(), how + ': it waits on disk'); const began = Date.now(); s.look(); assert.ok(Date.now() - began < 1500, 'a look does not wait for it');
    if (how === 'closed before') { s.close(); assert.ok(x.held()); } holder.kill(); await gone; if (how === 'written since') { await wait(30); x.put('.env', 'KEY=mine'); }
    if (how === 'closed before') await keysBack(x.goals); else s.look();
    assert.equal(x.get('.env'), how === 'written since' ? 'KEY=mine' : real, how); assert.ok(!x.held(), how);
  }
});

test('a held .env is not taken for that of the person by the next look', { skip: !WINDOWS && 'only Windows locks files', timeout: 60_000 }, async t => {
  const x = place(t), s = look(x), file = join(x.root, '.env'); command(s, () => x.put('.env', 'KEY=test'));
  const holder = spawn('powershell.exe', ['-NoProfile', '-Command', `$f=[IO.File]::Open('${file}','Open','Read','Read'); 'held'; Start-Sleep 60`], { windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] }), gone = new Promise(r => holder.once('exit', r)); t.after(() => holder.kill()); await new Promise(r => holder.stdout.once('data', r));
  s.save(-2); s.holdSecrets('look-2'); holder.kill(); await gone; s.save(-2); assert.equal(x.get('.env'), real); s.holdSecrets(null); assert.ok(!x.held());
});

test('a .env that is a link: the file behind it comes back, that of the person stays', async t => {
  for (const how of ['command', 'file tool', 'killed', 'person']) {
    const x = place(t, { 'a.txt': 'v0' }), behind = join(x.base, 'shared', 'keys.txt'); fs.mkdirSync(dirname(behind)); fs.writeFileSync(behind, real);
    try { fs.symlinkSync(behind, join(x.root, '.env'), 'file'); } catch (e) { if (e.code === 'EPERM') return t.skip('this account may not make links'); throw e; }
    const s = look(x); assert.ok(x.held(), how); await wait(20);
    if (how === 'person') { x.put('.env', 'KEY=mine'); s.look(); } else if (how === 'file tool') { s.touch('.env', false); x.put('.env', 'KEY=test'); s.touch('.env', true); } else command(s, () => x.put('.env', 'KEY=test'));
    if (how === 'killed') { killed(s); await keysBack(x.goals); } else { s.save(-2); s.holdSecrets(null); }
    assert.equal(fs.readFileSync(behind, 'utf8'), how === 'person' ? 'KEY=mine' : real, how); assert.ok(fs.lstatSync(join(x.root, '.env')).isSymbolicLink(), how); assert.ok(!x.held(), how);
    assert.deepEqual(fs.readdirSync(dirname(behind)), ['keys.txt'], how + ': nothing of ours is left there');
  }
});

test('without room for that file no look begins', t => {
  const x = place(t), s = x.saves(); s.save(0); s.save(-2); fs.mkdirSync(x.keys + '.new'); assert.throws(() => s.holdSecrets('look-1')); fs.rmdirSync(x.keys + '.new'); s.holdSecrets('look-1'); assert.ok(x.held(), 'asked again it goes'); s.holdSecrets(null);
});

test('after a month a folder that never came back is forgotten', t => {
  const x = place(t), s = look(x); command(s, () => x.put('.env', 'KEY=test')); killed(s); assert.deepEqual(keysLeft(x.goals, Date.now() + 31 * 86_400_000), []); assert.ok(!x.held());
});
