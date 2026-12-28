// One test for each fault that the attacks found in the store of versions.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { dirname, join, parse } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { Saves, openSaves } from '../server/agent/project-saves.mjs';
function wipe(p) { const s = fs.lstatSync(p, { throwIfNoEntry: false }); if (!s) return; if (s.isDirectory()) { for (const n of fs.readdirSync(p)) wipe(join(p, n)); fs.rmdirSync(p); } else fs.unlinkSync(p); }
const swaps = [];
function place(t) {
  const base = fs.mkdtempSync(join(tmpdir(), 's-')), root = join(base, 'Projekt ü'), db = join(base, 'd', 'x.db'), open = []; fs.mkdirSync(root);
  t.after(() => { for (const back of swaps.splice(0)) back(); for (const s of open) try { s.close(); } catch { /* closed */ } wipe(base); });
  return { root, db, put: (p, b) => { fs.mkdirSync(dirname(join(root, p)), { recursive: true }); fs.writeFileSync(join(root, p), b); }, get: p => fs.readFileSync(join(root, p), 'utf8'), has: p => fs.existsSync(join(root, p)), rm: p => wipe(join(root, p)),
    saves: (o = {}) => { const s = new Saves(db, root, { reserve: 0, patience: 200, ...o }); open.push(s); return s; } };
}
const fill = (x, dir, n) => { for (let i = 0; i < n; i++) x.put(`${dir}/f${i}.bin`, randomBytes(10_000)); }, stored = s => s.db.prepare('SELECT sum(length(bytes)) n FROM blob').get().n;
/** Every text of one file but the one that stands there, the newest first. */
const journal = (s, path) => s.db.prepare("SELECT min(id) id, max(maybe OR who IN ('command', 'check')) maybe FROM seen WHERE path=? AND hash IS NOT ? GROUP BY hash ORDER BY max(id) DESC").all(path, s.now.get(path)?.hash ?? null);
const cmd = (s, work, who) => { s.before('c'); work(); return s.after('c', who); }, nums = s => s.versions().map(v => v.n), maybe = s => s.replaced().filter(r => r.maybe).map(r => r.path).sort(), id = (s, path) => s.replaced().find(r => r.path === path).id;

test('a dead Harness: closeOpen ends the call, the later work of the person stays', t => {
  const x = place(t); x.put('a.txt', 'v0'); x.put('mine.txt', 'old'); const s = x.saves(); s.save(0);
  s.before('call-1'); s.before('call-2'); x.put('a.txt', 'agent'); s.closeOpen(); x.put('mine.txt', 'one hour later');
  assert.equal(s.restore(0).ok, true); assert.equal(x.get('a.txt'), 'v0'); assert.equal(x.get('mine.txt'), 'one hour later');
});
test('killed while a file tool writes: its file goes back with the goal, whether the app or only the Harness died; what the person typed meanwhile stays', t => {
  for (const how of ['app', 'app, the same file again', 'Harness', 'app, the file is away', 'Harness, the file is away']) {
    const x = place(t); x.put('a.txt', 'v0'); x.put('mine.txt', 'old'); let s = x.saves(); s.save(0); s.touch('a.txt', false); if (how.endsWith('away')) x.rm('a.txt'); else x.put('a.txt', 'half'); x.put('mine.txt', 'one hour');
    if (how.startsWith('Harness')) s.closeOpen(); else { s.db.close(); s = x.saves(); if (how.endsWith('again')) { s.touch('a.txt', false); x.put('a.txt', 'whole'); s.touch('a.txt', true); } }
    s.look(); x.put('b.txt', 'typed'); s.look(); assert.equal(s.compare(0).find(d => d.path === 'a.txt').who, how.endsWith('away') ? null : how === 'app' ? 'command' : 'agent', how); assert.equal(s.restore(0).ok, true); assert.deepEqual([x.get('a.txt'), x.get('mine.txt'), x.get('b.txt')], ['v0', 'one hour', 'typed'], how);
    x.put('a.txt', 'typed later'); s.look(); s.restore(0); assert.equal(x.get('a.txt'), 'typed later', 'the mark is gone');
    s.touch('b.txt', false); s.look(); x.put('b.txt', 'half again'); assert.equal(s.closeOpen()[0].who, 'agent', 'a look between takes no mark away');
  }
});
test('killed while a file tool writes: what the person writes into that file later is his', t => {
  const x = place(t); x.put('a.txt', 'v0'); let s = x.saves(); s.save(0); s.touch('a.txt', false); x.put('a.txt', 'half'); s.db.close(); x.put('a.txt', 'his text'); const later = Date.now() / 1000 + 3600; fs.utimesSync(join(x.root, 'a.txt'), later, later);
  s = x.saves(); assert.deepEqual(s.look().map(c => c.who), ['person']); assert.deepEqual(s.restore(0).keep, [{ path: 'a.txt', why: 'yours' }]); assert.equal(x.get('a.txt'), 'his text');
  const y = place(t); y.put('a.txt', 'v0'); s = y.saves(); s.save(0); s.touch('a.txt', false); y.put('a.txt', 'half'); s.db.close(); y.put('a.txt', 'his text at once'); s = y.saves(); s.restore(0); assert.equal(y.get('a.txt'), 'v0'); assert.deepEqual(maybe(s), ['a.txt'], 'in the first seconds nobody knows: the text is marked');
});
test('killed while a file tool writes; he saves the file at once, the goal goes on, writes over it and is not reached: his text is in the list of what went back', t => {
  const x = place(t); x.put('a.txt', 'typed 9'); let s = x.saves(); s.save(0); s.touch('a.txt', false); s.db.close(); x.put('a.txt', 'typed 11'); s = x.saves(); s.look();
  s.touch('a.txt', false); x.put('a.txt', 'rubbish'); s.touch('a.txt', true); s.save(-2); assert.equal(s.restore(0).ok, true); assert.equal(x.get('a.txt'), 'typed 9'); const his = s.replaced().find(r => s.text(r.id).toString() === 'typed 11'); assert.equal(his?.maybe, true); s.bring(his.id); assert.equal(x.get('a.txt'), 'typed 11');
});
test('the disk is full while the saves are opened: that is what it says, and the next try does not find another window', t => {
  const x = place(t); x.put('a.txt', 'v0'); let s = x.saves(); s.save(0); s.close(); const { prepare } = DatabaseSync.prototype; let n = 0;
  DatabaseSync.prototype.prepare = function (text) { if (/^INSERT OR REPLACE INTO meta/.test(text) && !n++) throw Object.assign(new Error('database or disk is full'), { errcode: 13 }); return prepare.call(this, text); };
  try { assert.throws(() => x.saves(), { code: 'DISK' }); s = x.saves(); } finally { DatabaseSync.prototype.prepare = prepare; } assert.equal(n > 1, true); assert.equal(s.restore(0).ok, true);
});
test('a look of the goal falls between the writing of the chat\'s file tool and its word that it has written: the file is the person\'s', t => {
  const x = place(t), s = x.saves(); x.put('a.txt', 'v0'); s.save(0); s.before('goal'); x.put('junk.txt', 'goal'); s.touch('letter.txt', false, 'person'); x.put('letter.txt', 'of the chat'); s.after('goal'); s.touch('letter.txt', true, 'person');
  assert.equal(s.restore(0).ok, true); assert.equal(x.get('letter.txt'), 'of the chat'); assert.equal(x.has('junk.txt'), false);
});
test('a command of the person\'s chat beside a goal: what changes is the person\'s as long as no command of a goal runs, and the goal\'s while one does', t => {
  const x = place(t), who = l => l.map(c => c.path + ' ' + c.who); for (const f of ['a.txt', 'b.txt', 'c.txt']) x.put(f, 'v0'); let s = x.saves(); s.save(0);
  s.before('chat', 'person'); x.put('chat.txt', '1'); assert.deepEqual(who(s.before('goal')), ['chat.txt person'], 'the goal looks'); x.put('a.txt', 'goal'); assert.deepEqual(who(s.after('chat', 'person')), ['a.txt command'], 'his command ends in that of the goal'); assert.deepEqual(who(s.after('goal')), []);
  s.before('chat', 'person'); x.put('b.txt', 'chat'); assert.deepEqual(who(s.closeOpen()), ['b.txt person'], 'the Harness died'); s.before('chat', 'person'); s.before('goal'); x.put('a.txt', 'goal 2'); assert.deepEqual(who(s.closeOpen()), ['a.txt command']);
  s.before('chat', 'person'); x.put('c.txt', 'chat'); s.db.close(); s = x.saves(); assert.deepEqual(who(s.look()), ['c.txt person'], 'the app died'); s.restore(0); assert.deepEqual(['a.txt', 'b.txt', 'c.txt', 'chat.txt'].map(x.get), ['v0', 'chat', 'chat', '1']);
});
test('a command of a chat beside a check of a goal: what appears is of the chat, in every order; what a check writes alone goes back', t => {
  const x = place(t), who = l => l.map(c => c.path + ' ' + c.who); x.put('a.txt', 'v0'); let s = x.saves(); s.save(0);
  s.before('check-1', 'check'); s.before('chat', 'person'); x.put('1.txt', 'chat'); assert.deepEqual(who(s.after('check-1', 'check')), ['1.txt person'], 'the check ends first'); assert.deepEqual(who(s.after('chat', 'person')), []);
  s.before('chat', 'person'); s.before('check-2', 'check'); x.put('2.txt', 'chat'); assert.deepEqual(who(s.after('chat', 'person')), ['2.txt person'], 'the command ends first'); assert.deepEqual(who(s.after('check-2', 'check')), []);
  s.before('check-3', 'check'); x.put('3.txt', 'check'); assert.deepEqual(who(s.look()), ['3.txt check'], 'a look in the middle of a check'); s.after('check-3', 'check'); s.before('check-4', 'check'); x.put('4.txt', 'check'); assert.deepEqual(who(s.closeOpen()), ['4.txt check'], 'the Harness died');
  s.before('goal'); s.before('check-5', 'check'); s.before('chat', 'person'); x.put('5.txt', 'goal'); assert.deepEqual(who(s.after('chat', 'person')), ['5.txt command'], 'a command of the goal runs too'); s.after('check-5', 'check'); s.after('goal');
  s.before('check-6', 'check'); x.put('6.txt', 'check'); s.db.close(); s = x.saves(); assert.deepEqual(who(s.look()), ['6.txt command'], 'the app died in a check'); s.restore(0); assert.deepEqual([1, 2, 3, 4, 5, 6].filter(n => x.has(n + '.txt')), [1, 2]);
});
test('the same act twice does nothing the second time: undo, save, promote', t => {
  const x = place(t); x.put('a.txt', 'v1'); const s = x.saves(); s.save(0); cmd(s, () => x.put('a.txt', 'v2')); s.save(1);
  s.restore(0, { id: 'back' }); s.restore(-1, { id: 'undo' }); assert.equal(x.get('a.txt'), 'v2'); s.restore(-1, { id: 'undo' }); assert.equal(x.get('a.txt'), 'v2');
  cmd(s, () => x.put('a.txt', 'checked')); s.save(-2, { pinned: [-2] }); x.put('a.txt', 'typed after the check');
  assert.equal(s.promote(-2, 2, { id: 'p2' }).n, 2); assert.equal(s.promote(-2, 2, { id: 'p2' }).again, true);
  assert.equal(String(s.bytes(2, 'a.txt')), 'checked'); assert.equal(s.restore(2).ok, true); assert.equal(x.get('a.txt'), 'typed after the check');
});
test('an undo that is killed in the middle ends once', t => {
  const x = place(t); x.put('a.txt', 'v1'); x.put('b.txt', 'v1'); let s = x.saves(); s.save(0); cmd(s, () => { x.put('a.txt', 'v2'); x.put('b.txt', 'v2'); }); s.save(1); s.restore(0); s.close();
  s = x.saves({ step: w => { if (w === 'moved a.txt') throw new Error('KILL'); } }); assert.throws(() => s.restore(-1, { id: 'u' }), /KILL/); s.db.close();
  s = x.saves(); s.restore(-1, { id: 'u' }); assert.equal(x.get('a.txt') + x.get('b.txt'), 'v2v2');
});
test('a chosen version stays, the refused ones do not count', t => {
  const x = place(t), s = x.saves(); x.put('a.txt', '0'); s.save(0); for (let n = 1; n <= 8; n++) { cmd(s, () => x.put('a.txt', `v${n}`)); s.save(n); }
  s.restore(6); x.put('a.txt', 'v9'); s.save(9, { pinned: [6], over: [7, 8] }); assert.deepEqual(nums(s), [-1, 0, 1, 6, 9]);
});
test('a file of the person where a folder must come back does not lock the store', t => {
  const x = place(t); x.put('lib/x.js', 'v0'); x.put('z.txt', 'v0'); let s = x.saves(); s.save(0); cmd(s, () => { x.rm('lib'); x.put('z.txt', 'agent'); }); x.put('lib', 'a note'); s.look();
  const r = s.restore(0); assert.equal(r.ok, true); assert.ok(r.keep.some(k => k.why === 'in the way')); assert.equal(x.get('z.txt'), 'v0'); assert.equal(x.get('lib'), 'a note'); s.save(1); s.close(); s = x.saves(); s.save(2);
});
test('a power cut: right stamps, no bytes. The file is read again and comes back', t => {
  const x = place(t); x.put('a.txt', 'good content'); let s = x.saves(); s.save(0); cmd(s, () => x.put('a.txt', 'good content of goal 1')); s.save(1);
  const f = join(x.root, 'a.txt'); s.db.close(); fs.writeFileSync(f, Buffer.alloc(22)); const st = fs.statSync(f), d = new DatabaseSync(x.db); d.prepare('UPDATE now SET mtime=?, ctime=?, young=0 WHERE path=?').run(st.mtimeMs, st.ctimeMs, 'a.txt'); d.close();
  s = x.saves(); assert.deepEqual(s.look().map(c => [c.path, c.who]), [['a.txt', 'command']]); s.restore(1); assert.equal(x.get('a.txt'), 'good content of goal 1');
});
test('too many files in the middle of a goal: the new folder is left out, commands and going back work', t => {
  const x = place(t); x.put('src/a.txt', 'v0'); const s = x.saves({ maxFolderFiles: 300 }); s.save(0);
  cmd(s, () => { x.put('src/a.txt', 'agent'); for (let i = 0; i < 320; i++) x.put(`src/gen/cache/f${i}.txt`, 'x'); });
  assert.deepEqual([...s.out], ['src/gen/cache/']); cmd(s, () => x.put('src/b.txt', 'b')); s.save(-2, { pinned: [-2] }); assert.equal(s.restore(0).ok, true); assert.equal(x.get('src/a.txt'), 'v0'); assert.equal(x.has('src/b.txt'), false); assert.equal(x.has('src/gen/cache/f1.txt'), true);
});
test('too many bytes in the middle of a goal: the same', t => {
  const x = place(t); x.put('a.txt', 'v0'); const s = x.saves({ maxFolder: 100_000 }); s.save(0); cmd(s, () => { x.put('a.txt', 'agent'); for (let i = 0; i < 30; i++) x.put(`big/f${i}.bin`, Buffer.alloc(5000, i)); }); s.save(-2, { pinned: [-2] }); assert.deepEqual([...s.out], ['big/']); assert.equal(s.bytes(-2, 'a.txt').toString(), 'agent'); assert.equal(s.restore(0).ok, true); assert.equal(x.get('a.txt'), 'v0');
});
test('the chat of the person works for the person: its changes stay', t => {
  const x = place(t); x.put('a.txt', 'v0'); x.put('b.txt', 'v0'); const s = x.saves(); s.save(0); s.touch('a.txt', false); x.put('a.txt', 'chat'); s.touch('a.txt', true, 'person'); cmd(s, () => x.put('b.txt', 'chat'), 'person'); s.restore(0); assert.equal(x.get('a.txt') + x.get('b.txt'), 'chatchat');
});
test('one new test file stays when a look is taken back', t => {
  const x = place(t); x.put('a.txt', 'v0'); const s = x.saves(); s.save(0); cmd(s, () => { x.put('a.txt', 'look'); x.put('tests/new.test.mjs', 'red'); x.put('tmp.js', 'x'); }); s.restore(0, { but: ['tests/new.test.mjs'] }); assert.equal(x.get('a.txt'), 'v0'); assert.equal(x.has('tmp.js'), false); assert.equal(x.get('tests/new.test.mjs'), 'red');
});
test('saved is all but packages, caches, a venv that can be activated, and key files; what .gitignore says counts for nothing', t => {
  const x = place(t), out = ['.git/HEAD', '.hg/x', '.svn/x', 'node_modules/a/i.js', 'web/bower_components/j.js', '.venv/Scripts/activate', '.venv/Lib/x.py', 'api/venv/bin/activate', 'api/venv/lib/x.py', 'src/__pycache__/a.pyc', '.pytest_cache/x', '.mypy_cache/x', '.gradle/x', '.m2/x', '.terraform/x', '.next/x', '.nuxt/x', '.turbo/x', '.cache/x', 'ios/Pods/P.m', 'DerivedData/x', '.strata/x', '.timeskip/x'], secret = ['prod.env', '.envrc', 'secrets.json', 'config/secrets.yml', 'appsettings.Production.json', 'service-account.json', '.aws/credentials', '.git-credentials', '.pypirc', 'token.txt', 'credentials.yml', 'firebase-adminsdk.json', 'terraform.tfvars', 'keystore.jks', 'wp-config.php', 'prod.key.json', 'password.txt', 'apikey.txt', '.htpasswd', 'kubeconfig', '.aws/config', '.docker/config.json', 'AuthKey_1.p8', '.netrc', '.npmrc', 'id_rsa', 'keys/id_ed25519.pub', 'Passwords.kdbx', '.kube/config', '.ssh/known_hosts', '.gnupg/x', 'server.pem', 'server.key', 'cert.pfx', 'cert.p12', 'putty.ppk'];
  const yes = ['.gitignore', 'web/.gitignore', 'App/App.csproj', 'App/bin/Debug/app.exe', 'App/obj/app.dll', 'rs/Cargo.toml', 'rs/target/debug/app.exe', 'web/dist/app.js', 'web/coverage/x.html', 'logs/a.log', 'a.log', 'dev.sqlite', 'private/deep/x.md', 'env/settings.json', 'venv/notes.txt', 'k8s/pods/web.yaml', '.idea/a.xml', '.vs/x/index.db', 'src/tokenizer.js', 'src/secret-santa.js', 'src/password.js', 'src/environment.ts', 'docs/tokens.md', '.docker/nginx.conf', 'locales/password.json'];
  for (const f of [...out, ...yes]) x.put(f, 'text'); for (const f of secret) x.put(f, 'sk-secret'); x.put('.gitignore', '[Bb]in/\ndist/\n*.log\ndev.sqlite\nprivate/\nenv/\n.idea\n'); x.put('web/.gitignore', '/dist/*\n!x.js\n'); fs.symlinkSync(join(x.root, 'web'), join(x.root, 'link'), 'junction');
  const s = x.saves(); s.save(0); assert.deepEqual(s.list(0).map(e => e[0]).sort(), yes.toSorted()); assert.deepEqual(s.missing(), [{ path: 'link', why: 'link' }, ...s.missing().slice(1)]); assert.deepEqual(s.missing().slice(1).map(m => `${m.path} ${m.why}`).sort(), secret.map(f => f + ' secret').sort()); s.close(); assert.equal(fs.readFileSync(x.db).includes('sk-secret'), false);
});
test('the same file by the goal and by the person: it is work of the goal, and the words of the person stay', t => {
  const x = place(t); x.put('a.txt', 'v0'); x.put('b.txt', 'v0'); const s = x.saves(); s.save(0); const who = (a, b) => Object.fromEntries(s.compare(a, b).map(d => [d.path, d.who]));
  cmd(s, () => x.put('a.txt', 'agent')); x.put('a.txt', 'agent + person'); x.put('b.txt', 'person'); s.save(-2, { pinned: [-2] }); assert.deepEqual(who(0, -2), { 'a.txt': 'command', 'b.txt': 'person' });
  s.promote(-2, 1); s.look(); assert.deepEqual(who(0), { 'a.txt': 'command', 'b.txt': 'person' }, 'the next part still asks from version 0');
  x.put('a.txt', 'person alone'); s.look(); assert.deepEqual(who(1), { 'a.txt': 'person' }); assert.equal(s.restore(0).ok, true); assert.equal(x.get('a.txt'), 'person alone');
});
test('text of the person that comes back from under the work of the goal is no work of the goal', t => {
  const x = place(t); x.put('a.txt', 'v0'); const s = x.saves(); s.save(0); x.put('a.txt', 'person'); s.look(); cmd(s, () => x.put('a.txt', 'agent')); s.restore(0); assert.equal(x.get('a.txt'), 'person'); assert.deepEqual(s.compare(0).map(d => d.who), ['person']);
});
test('one file that the person brought back is the person\'s: the next take back leaves it, and so does an undo, as it does with all he did since then', t => {
  const x = place(t); x.put('a.txt', 'v0'); x.put('b.txt', 'v0'); let s = x.saves(); s.save(0); cmd(s, () => { x.put('a.txt', 'try 1'); x.put('b.txt', 'try 1'); }); s.save(-2, { pinned: [-2] }); s.promote(-2, -1001); s.restore(0);
  assert.deepEqual(s.bring(id(s, 'a.txt')), { ok: true, n: null, done: ['a.txt'], keep: [] }); assert.equal(x.get('a.txt') + x.get('b.txt'), 'try 1v0'); assert.deepEqual(s.compare(0).map(d => d.who), ['person']); s.close(); s = x.saves();
  cmd(s, () => { x.put('a.txt', 'try 2'); x.put('b.txt', 'try 2'); }); s.restore(0); assert.equal(x.get('a.txt') + x.get('b.txt'), 'try 1v0');
  s.restore(-1); assert.equal(x.get('a.txt') + x.get('b.txt'), 'try 2try 2', 'he had it before that going back'); s.restore(-1); s.bring({ n: -1001, path: 'b.txt' }); s.restore(-1); assert.equal(x.get('a.txt') + x.get('b.txt'), 'try 2try 1');
});
test('a file that was held when the person saved it: its bytes are taken when it opens, and they come back', { skip: process.platform === 'win32' ? false : 'only Windows can hold a file so that nobody else opens it' }, async t => {
  const x = place(t); x.put('a.txt', 'v0'); x.put('late.txt', 'at the start'); const { spawn } = await import('node:child_process');
  const hold = async f => { const h = spawn('powershell.exe', ['-NoProfile', '-Command', `$f=[IO.File]::Open('${join(x.root, f)}','Open','Read','None'); 'held'; Start-Sleep 60`], { windowsHide: true }); await new Promise(r => h.stdout.once('data', r)); return () => new Promise(r => { h.once('exit', r); h.kill(); }); };
  let free = await hold('late.txt'); const s = x.saves(); s.save(0); assert.deepEqual(s.missing(), [{ path: 'late.txt', why: 'locked' }]); await free(); s.look(); cmd(s, () => x.put('late.txt', 'agent')); s.restore(0); assert.equal(x.get('late.txt'), 'at the start');
  x.put('a.txt', 'person'); free = await hold('a.txt'); s.look(); await free(); s.look(); cmd(s, () => x.put('a.txt', 'agent')); s.restore(0); assert.equal(x.get('a.txt'), 'person');
});
test('the person saves a file in the moment it goes back: what was saved stays', t => {
  const x = place(t); x.put('a.txt', 'v0'); x.put('b.txt', 'v0'); let hit = 0; const s = x.saves({ step: w => { if (w === 'written, not renamed' && !hit++) x.put('a.txt', 'saved right now'); } }); s.save(0); cmd(s, () => { x.put('a.txt', 'agent'); x.put('b.txt', 'agent'); });
  const r = s.restore(0); assert.equal(r.ok, true); assert.equal(x.get('a.txt') + x.get('b.txt'), 'saved right nowv0'); assert.deepEqual(r.keep, [{ path: 'a.txt', why: 'changed meanwhile' }]); assert.deepEqual(fs.readdirSync(x.root).sort(), ['a.txt', 'b.txt']);
});
test('a home folder, a folder above it, a drive and the folder of the store are refused before anything is read', t => {
  const x = place(t), no = (root, o = {}) => { try { new Saves(x.db, root, { reserve: 0, ...o }).close(); return null; } catch (e) { return [e.code, e.message]; } };
  for (const r of [no(x.root, { home: x.root }), no(x.root, { home: join(x.root, 'users', 'me') }), no(parse(x.root).root), no(dirname(x.root))]) { assert.equal(r?.[0], 'NO_PROJECT'); assert.match(r[1], /^This folder .* Choose the folder of one project\.$/); }
  assert.equal(fs.existsSync(x.db), false); assert.equal(no(x.root, { home: dirname(x.root) }), null);
});
test('files that a command changed are listed after a going back, because the person may have saved one of them', t => {
  const x = place(t); for (const f of ['a.txt', 'b.txt', 'c.txt']) x.put(f, 'v0'); const s = x.saves(); s.save(0); s.touch('a.txt', false); x.put('a.txt', 'tool'); s.touch('a.txt', true); cmd(s, () => { x.put('b.txt', 'command or person'); x.rm('c.txt'); x.put('n.txt', 'new'); });
  const r = s.restore(0); assert.deepEqual(maybe(s), ['b.txt', 'n.txt']); assert.deepEqual(s.replaced().map(r => r.path).sort(), ['a.txt', 'b.txt', 'n.txt']); assert.deepEqual(r.done.sort(), ['a.txt', 'b.txt', 'c.txt', 'n.txt']);
});
test('every refusal has words, not only a code', t => {
  const x = place(t); x.put('a.txt', '1'); const s = x.saves(), said = f => { try { f(); } catch (e) { return e.message; } }; s.save(0); s.before('c');
  assert.match(said(() => s.restore(0)), /command/); s.after('c'); assert.match(said(() => s.restore(7)), /version 7/i); assert.match(said(() => x.saves()), /Another Strata/); s.reserve = 1e15; x.put('b.txt', '2'); assert.match(said(() => s.save(1)), /disk/i); s.reserve = 0;
  s.db.exec("UPDATE blob SET bytes=x'00', packed=0"); cmd(s, () => x.put('a.txt', '2')); assert.match(said(() => s.restore(0)), /a\.txt.*damaged|damaged.*a\.txt/);
});
test('a look that could not be written down: the work of a command is still the command\'s, the bytes of the person are still there', t => {
  const x = place(t); x.put('a.txt', 'v0'); x.put('b.txt', 'v0'); let s = x.saves(); s.save(0); const full = n => s.db.exec(`PRAGMA max_page_count=${n}`), pages = s.db.prepare('PRAGMA page_count').get().page_count, big = [0, 1, 2].map(() => randomBytes(60_000));
  x.put('b.txt', big[1]); full(pages); assert.throws(() => s.look(), { code: 'DISK' }); full(1e6); s.look(); assert.equal(s.compare(0)[0].who, 'person');
  s.before('c'); x.put('a.txt', 'agent'); x.put('b.txt', big[2]); x.put('new.txt', 'agent'); s.step = w => { if (w === 'before commit') throw Error('no'); }; assert.throws(() => s.after('c'), /no/); s.step = () => {}; s.close(); s = x.saves();
  assert.deepEqual(s.look().map(c => c.path + ' ' + c.who).sort(), ['a.txt command', 'b.txt command', 'new.txt command']); assert.equal(s.restore(0).ok, true); assert.equal(x.get('a.txt'), 'v0'); assert.equal(x.has('new.txt'), false); assert.ok(fs.readFileSync(join(x.root, 'b.txt')).equals(big[1]));
});
test('a person at work while a goal runs: folders and names change, a branch is changed, files are hidden, read-only, far down', t => {
  const x = place(t), far = Array(14).fill('ein-langer-ordnername').join('/') + '/ä.txt';
  // macOS APFS/HFS+ normalizes NFC ("\u00fc.txt") and NFD ("u\u0308.txt") to the same file.
  x.put('u\u0308.txt', 'a'); x.put('\u00fc.txt', 'b'); const nfdDistinct = x.get('u\u0308.txt') === 'a'; x.rm('u\u0308.txt'); if (x.has('\u00fc.txt')) x.rm('\u00fc.txt');
  const files = ['docs/a.txt', 'docs/b.txt', 'notes.txt', 'src/one.js', 'src/two.js', 'hidden.txt', 'ro.txt', far, '\u00fc.txt', ...(nfdDistinct ? ['u\u0308.txt'] : [])], attrib = (...a) => process.platform === 'win32' && spawnSync('attrib', a);
  for (const f of files) x.put(f, 'v0'); const s = x.saves(); s.save(0); assert.ok(join(x.root, far).length > 300);
  cmd(s, () => { for (const f of files) x.put(f, 'goal ' + f); x.put('src/new.js', 'goal'); });
  fs.renameSync(join(x.root, 'docs'), join(x.root, 'Dokumente')); x.put('Dokumente/a.txt', 'person'); fs.renameSync(join(x.root, 'notes.txt'), join(x.root, 'Notes.txt'));          // the person tidies up
  x.put('src/one.js', 'other branch'); x.put('src/branch.js', 'other branch'); x.rm('src/new.js');                                                                          // git checkout
  attrib('+h', join(x.root, 'hidden.txt')); fs.chmodSync(join(x.root, 'ro.txt'), 0o444); x.put(far, 'person far'); x.put('\u00fc.txt', 'person nfc');
  cmd(s, () => { x.put('src/one.js', 'goal again'); x.put(far, 'goal again'); x.put('Dokumente/a.txt', 'goal again'); x.put('Notes.txt', 'goal again'); });
  const r = s.restore(0); assert.equal(r.ok, true); const now = Object.fromEntries(s.list().map(([p]) => [p, x.get(p)]));
  assert.deepEqual(now, { 'Dokumente/a.txt': 'person', 'Dokumente/b.txt': 'goal docs/b.txt', 'Notes.txt': 'goal notes.txt', 'src/one.js': 'other branch', 'src/branch.js': 'other branch', 'src/two.js': 'v0', 'hidden.txt': 'v0', 'ro.txt': 'v0', [far]: 'person far', '\u00fc.txt': 'person nfc', ...(nfdDistinct ? { 'u\u0308.txt': 'v0' } : {}) });
  assert.ok(fs.readdirSync(x.root).includes('Notes.txt')); fs.chmodSync(join(x.root, 'ro.txt'), 0o666); s.restore(-1); assert.equal(x.get('src/one.js'), 'goal again');
});
test('a file system that answers with an unknown error holds one file, not the store', t => {
  const x = place(t); x.put('a.txt', 'v0'); x.put('b.txt', 'v0'); const s = x.saves({ step: w => { if (w === 'written, not renamed') throw Object.assign(Error('cloud'), { code: 'UNKNOWN', syscall: 'rename' }); } }); s.save(0); cmd(s, () => { x.put('a.txt', 'goal'); x.rm('b.txt'); });
  assert.equal(s.restore(0).ok, false); s.giveUp(); s.step = () => {}; assert.equal(s.save(1).files, 1); assert.deepEqual(fs.readdirSync(x.root), ['a.txt']);
});
test('a file of OneDrive looks like a link in the list: it is saved; one that cannot be opened is named and counts as unchanged', t => {
  const x = place(t); for (const f of ['cloud.txt', 'far.txt', 'a.txt']) x.put(f, 'v0'); const { readdirSync, lstatSync } = fs; let shut = false; t.after(() => { Object.assign(fs, { readdirSync, lstatSync }); syncBuiltinESMExports(); });
  fs.readdirSync = (...a) => readdirSync(...a).map(e => (['cloud.txt', 'far.txt'].includes(e.name) ? Object.assign(Object.create(e), { name: e.name, isFile: () => false, isDirectory: () => false, isSymbolicLink: () => true }) : e));
  fs.lstatSync = (p, o) => { if (shut && String(p).endsWith('far.txt')) throw Object.assign(Error('no'), { code: 'EACCES' }); return lstatSync(p, o); }; syncBuiltinESMExports();
  const s = x.saves(), r = s.save(0); assert.deepEqual([r.files, s.missing()], [3, []]); shut = true; assert.deepEqual(s.look(), []); s.save(1); assert.deepEqual(s.missing(), [{ path: 'far.txt', why: 'link' }]); shut = false;
});
test('a word of the person on top of the work of a goal that goes back: the file stays and is named as mixed', t => {
  const x = place(t); for (const f of ['a.mjs', 'b.mjs', 'c.txt']) x.put(f, 'v0'); const s = x.saves(); s.save(0); cmd(s, () => { x.put('a.mjs', 'goal'); x.put('b.mjs', 'goal'); }); x.put('a.mjs', 'goal, one word better'); x.put('c.txt', 'person');
  const r = s.restore(0); assert.deepEqual(r.keep, [{ path: 'a.mjs', why: 'yours', mixed: true }, { path: 'c.txt', why: 'yours' }]); assert.equal(x.get('b.mjs'), 'v0'); assert.equal(s.bring({ n: 0, path: 'a.mjs' }).ok, true); assert.equal(x.get('a.mjs'), 'v0');
});

const busy = () => Object.assign(Error('held'), { code: 'EBUSY', syscall: 'rename' }), locked = (x, f) => fs.chmodSync(join(x.root, f), 0o444);
/** Two files that a goal changed. The step "the old one is aside, the new one comes" fails as long as bad is true. Only Windows puts a read-only file
 *  aside. Another system gives it its new content at once: there the last moment before that fails for b.txt, the second file. */
function stuck(t) { const x = place(t), hold = { bad: true }, s = x.saves({ step: w => { if (hold.bad && (process.platform === 'win32' ? w === 'old one aside' : w === 'written, not renamed' && x.get('a.txt') === 'v0')) throw busy(); } }); for (const f of ['a.txt', 'b.txt']) x.put(f, 'v0'); s.save(0); cmd(s, () => { x.put('a.txt', 'goal a'); x.put('b.txt', 'goal b'); }); return { x, s, hold }; }
test('a new file is held for some seconds: the old one is in its place meanwhile, and the next try brings the right one', t => {
  const { x, s, hold } = stuck(t); locked(x, 'b.txt'); const r = s.restore(0, { id: 'back' }); assert.deepEqual([r.ok, r.done, r.locked], [false, ['a.txt'], ['b.txt']]); assert.equal(x.get('b.txt'), 'goal b', 'not missing while we wait');
  s.look(); hold.bad = false; assert.deepEqual(s.resume().done, ['a.txt', 'b.txt']); assert.equal(x.get('a.txt') + x.get('b.txt'), 'v0v0'); fs.chmodSync(join(x.root, 'b.txt'), 0o666); assert.deepEqual(fs.readdirSync(x.root).sort(), ['a.txt', 'b.txt']); assert.deepEqual(s.compare(0), []);
});
test('killed while the second of two files lies aside: it is found under the same name, and it counts as deleted by nobody', t => {
  const { x, s, hold } = stuck(t); locked(x, 'b.txt'); s.restore(0); const op = JSON.parse(s.db.prepare("SELECT v FROM meta WHERE k='op'").get().v); fs.renameSync(join(x.root, 'b.txt'), join(x.root, `.strata-${op.id}-1.old`));
  assert.deepEqual(s.look(), []); hold.bad = false; assert.equal(s.resume().ok, true); assert.equal(x.get('b.txt'), 'v0'); fs.chmodSync(join(x.root, 'b.txt'), 0o666); assert.deepEqual(fs.readdirSync(x.root).sort(), ['a.txt', 'b.txt']); assert.equal(s.now.get('b.txt').pat, 0);
});
test('giving up with two files aside in one folder: both come back; one that is held aside keeps the act open', { skip: process.platform === 'win32' ? false : 'only Windows can hold a file so that nobody else opens it' }, async t => {
  const { x, s } = stuck(t); for (const f of ['a.txt', 'b.txt']) locked(x, f); s.restore(0); const op = JSON.parse(s.db.prepare("SELECT v FROM meta WHERE k='op'").get().v); for (const [i, f] of ['a.txt', 'b.txt'].entries()) fs.renameSync(join(x.root, f), join(x.root, `.strata-${op.id}-${i}.old`));
  const h = spawn('powershell.exe', ['-NoProfile', '-Command', `$f=[IO.File]::Open('${join(x.root, `.strata-${op.id}-1.old`)}','Open','Read','None'); 'held'; Start-Sleep 40`], { windowsHide: true }); await new Promise(r => h.stdout.once('data', r));
  try { const r = s.giveUp(); assert.deepEqual([r.ok, r.code, r.locked], [false, 'LOCKED', ['b.txt']]); } finally { const gone = new Promise(r => h.once('exit', r)); h.kill(); await gone; }
  assert.deepEqual(s.giveUp().keep, [{ path: 'a.txt', why: 'held' }, { path: 'b.txt', why: 'held' }]); assert.equal(x.get('a.txt') + x.get('b.txt'), 'goal agoal b'); assert.equal(s.giveUp(), null); for (const f of ['a.txt', 'b.txt']) fs.chmodSync(join(x.root, f), 0o666); assert.deepEqual(fs.readdirSync(x.root).sort(), ['a.txt', 'b.txt']);
});
test('a text saved during a command is named also when a file tool of the goal came later', t => {
  const x = place(t); x.put('notes.txt', 'v0'); x.put('tool.txt', 'v0'); const s = x.saves(); s.save(0); cmd(s, () => { x.put('a-new.txt', 'made'); x.put('notes.txt', 'an hour of the person'); });
  for (const f of ['notes.txt', 'tool.txt']) { s.touch(f, false); x.put(f, 'an hour of the person, one line of the goal'); s.touch(f, true); } s.restore(0); assert.deepEqual(maybe(s), ['a-new.txt', 'notes.txt', 'notes.txt']); assert.ok(s.replaced().some(r => r.maybe && String(s.text(r.id)) === 'an hour of the person'), 'what he may have typed while the command ran is in the list'); s.save(1); s.touch('notes.txt', false); x.put('notes.txt', 'tool'); s.touch('notes.txt', true); s.restore(1); assert.equal(journal(s, 'notes.txt')[0].maybe, 0, 'what lies before that version does not count');
  assert.deepEqual(journal(s, 'notes.txt').map(r => String(s.text(r.id))), ['tool', 'an hour of the person, one line of the goal', 'an hour of the person'], 'every text of one file, whoever wrote it');
});
test('of a file that went back the last three texts of commands and checks are in the list, and none when his text is there again or when he alone wrote', t => {
  const x = place(t); for (const f of ['a.txt', 'b.txt']) x.put(f, 'v0'); const s = x.saves(); s.save(0); for (let i = 1; i < 6; i++) cmd(s, () => x.put('a.txt', 'text ' + i), i === 4 ? 'check' : undefined); s.touch('a.txt', false); x.put('a.txt', 'tool'); s.touch('a.txt', true); s.touch('b.txt', false); x.put('b.txt', 'tool'); s.touch('b.txt', true); s.restore(0);
  const list = () => s.replaced().map(r => [r.path, String(s.text(r.id)), r.maybe]); assert.deepEqual(list(), [['a.txt', 'tool', true], ['a.txt', 'text 5', true], ['a.txt', 'text 4', true], ['a.txt', 'text 3', true], ['b.txt', 'tool', false]]);
  s.bring(s.replaced().find(r => String(s.text(r.id)) === 'text 4').id); assert.equal(x.get('a.txt'), 'text 4'); assert.ok(!list().some(r => r[1] === 'text 4'));
  x.put('c.txt', 'v0'); s.save(2); for (const text of ['early 1', 'early 2']) cmd(s, () => x.put('c.txt', text)); s.save(3); s.touch('c.txt', false); x.put('c.txt', 'tool'); s.touch('c.txt', true); s.restore(3); assert.deepEqual(list().filter(r => r[0] === 'c.txt'), [['c.txt', 'tool', false]], 'what a version holds is no text that went back');
});
test('texts that went back are brought back one after the other', t => {
  const x = place(t); x.put('a.txt', 'v0'); x.put('b.txt', 'v0'); const s = x.saves(); s.save(0); s.touch('a.txt', false); x.put('a.txt', 'tool'); s.touch('a.txt', true); s.restore(0); assert.deepEqual([nums(s), s.replaced().map(r => r.maybe)], [[-1, 0], [false]]);
  cmd(s, () => { x.put('a.txt', 'A'); x.put('b.txt', 'B'); }); s.restore(0); const [a, b] = ['a.txt', 'b.txt'].map(f => id(s, f)); s.bring(a); s.bring(b); assert.equal(x.get('a.txt') + x.get('b.txt'), 'AB');
  cmd(s, () => x.put('b.txt', 'a command or he')); s.bring({ n: 0, path: 'b.txt' }); assert.deepEqual(maybe(s), ['b.txt', 'b.txt'], 'B, and what this bring takes away: it can be his too'); s.touch('c.txt', false); x.put('c.txt', 'tool'); s.touch('c.txt', true); s.save(1); s.touch('c.txt', false); x.put('c.txt', 'tool 2'); s.touch('c.txt', true); s.bring({ n: 1, path: 'c.txt' }); assert.deepEqual(maybe(s), ['b.txt', 'b.txt'], 'a file tool alone wrote c.txt');
});
test('a claim drops no version, whatever the Harness pins; bytes that nothing needs any more go', t => {
  const x = place(t), s = x.saves(); for (let n = 0; n <= 3; n++) { x.put('a.txt', 'v' + n); s.save(n); } for (let n = 1; n <= 7; n++) { x.put('a.txt', 'try ' + n); s.save(-2); s.promote(-2, -1000 - n, { pinned: [2, ...nums(s)] }); } const had = nums(s); s.save(-2); assert.deepEqual(nums(s), [...had, -2].sort((a, b) => a - b));
  s.db.exec('DELETE FROM seen'); s.touch('b.bin', false); x.put('b.bin', randomBytes(20_000)); s.touch('b.bin', true); s.save(-2); s.db.exec('DELETE FROM seen'); x.rm('b.bin'); s.save(-2); assert.equal(s.db.prepare('SELECT max(length(bytes)) n FROM blob').get().n < 1000, true);
});
test('new files push a folder over the limit: only the new ones are left out, the old source goes back, and the folder is named', t => {
  const x = place(t), s = x.saves({ maxFolderFiles: 300 }); for (let i = 0; i < 290; i++) x.put(`src/m${i % 10}/f${i}.js`, 'v0'); x.put('src/main.js', 'v0'); x.put('src/gone.js', 'v0'); s.save(0);
  cmd(s, () => { for (let i = 0; i < 310; i++) x.put(`src/new${i}.js`, 'x'); }); assert.deepEqual([...s.out], ['src/']); cmd(s, () => { x.put('src/main.js', 'broken'); x.rm('src/gone.js'); }); s.touch('src/tool.js', false); x.put('src/tool.js', 'tool'); s.touch('src/tool.js', true); cmd(s, () => x.put('src/tool.js', 'tool, formatted'));
  s.save(1); assert.equal(String(s.bytes(1, 'src/main.js')) + s.bytes(1, 'src/tool.js'), 'brokentool, formatted'); const r = s.restore(0); assert.deepEqual(r.keep, [{ path: 'src/', why: 'folder' }]); assert.equal(x.get('src/main.js') + x.get('src/gone.js'), 'v0v0'); assert.equal(x.has('src/tool.js'), false); assert.equal(x.has('src/new1.js'), true);
  s.save(2); assert.deepEqual(s.restore(2).keep, [], 'version 2 knows that it is left out');
});
test('the folder is looked at again when it is small enough, and what comes in then is nobody\'s: it stays and is named', async t => {
  const x = place(t); let s = x.saves({ maxFolderFiles: 60 }); x.put('src/a.txt', 'v0'); s.save(0); await wait(); cmd(s, () => { for (let i = 0; i < 70; i++) x.put(`src/f${i}.txt`, 'x'); }); assert.deepEqual(s.missing(), [{ path: 'src/', why: 'folder' }]); cmd(s, () => { for (let i = 1; i < 70; i++) x.rm(`src/f${i}.txt`); }); s.close(); s = x.saves({ maxFolderFiles: 60 });
  assert.equal(s.save(1).files, 2); assert.deepEqual(s.missing(), []); assert.deepEqual(s.compare(0).map(d => [d.path, d.who]), [['src/f0.txt', 'person']]); s.close(); s = x.saves(); assert.equal(s.out.size, 0); assert.deepEqual(s.restore(0).keep, [{ path: 'src/f0.txt', why: 'yours' }]); assert.equal(x.has('src/f0.txt'), true);
});
test('too many new files directly in the project folder: the goal goes on, the old files go back', t => {
  const x = place(t), s = x.saves({ maxFiles: 60 }); x.put('a.txt', 'v0'); s.save(0); cmd(s, () => { for (let i = 0; i < 70; i++) x.put(`f${i}.txt`, 'x'); x.put('a.txt', 'goal'); }); s.save(-2); assert.deepEqual(s.missing(), [{ path: './', why: 'folder' }]); s.touch('tool.txt', false); x.put('tool.txt', 'goal'); s.touch('tool.txt', true); assert.deepEqual(s.restore(0).keep, [{ path: './', why: 'folder' }]); assert.deepEqual([x.get('a.txt'), x.has('tool.txt'), x.has('f1.txt')], ['v0', false, true]);
});
test('a file of the person that stays over work that went back is no work of the next goal, also when nothing else goes back', t => {
  for (const more of [false, true]) { const x = place(t); x.put('a.mjs', 'v0'); x.put('b.mjs', 'v0'); const s = x.saves(); s.save(0); cmd(s, () => { x.put('a.mjs', 'goal'); if (more) x.put('b.mjs', 'goal'); }); x.put('a.mjs', 'goal, one word better'); assert.equal(s.restore(0).keep[0].mixed, true); s.save(-2); assert.deepEqual(s.compare(0, -2).map(d => d.who), ['person']); s.close(); }
});
test('an "after" whose "before" failed says nothing about a command: the edit of the person stays', t => {
  const x = place(t); let bad = false; const s = x.saves({ step: w => { if (bad && w === 'before commit') { bad = false; throw Error('no'); } } }); x.put('a.txt', 'v0'); s.save(0); x.put('a.txt', 'typed'); bad = true; assert.throws(() => s.before('c'), /no/); assert.deepEqual(s.after('c').map(c => c.who), ['person']); s.restore(0); assert.equal(x.get('a.txt'), 'typed');
});
test('after a crash in a command a file that comes in with an old date is the person\'s', t => {
  const x = place(t); let s = x.saves(); x.put('a.txt', 'v0'); s.save(0); s.before('c'); x.put('a.txt', 'goal'); s.db.exec("UPDATE meta SET v=v-60000 WHERE k='open'"); s.db.close(); x.put('photo.jpg', 'mine'); fs.utimesSync(join(x.root, 'photo.jpg'), 1.6e9, 1.6e9);
  s = x.saves(); assert.equal(s.look().find(c => c.path === 'photo.jpg').who, 'person'); s.restore(0); assert.equal(x.get('photo.jpg'), 'mine');
});
test('room is asked on the disk of the store for a save, on the disk of the project for a going back', t => {
  const x = place(t), s = x.saves(), { statfsSync } = fs, asked = new Set(); t.after(() => { fs.statfsSync = statfsSync; syncBuiltinESMExports(); }); fs.statfsSync = (p, ...a) => { asked.add(p); return statfsSync(p, ...a); }; syncBuiltinESMExports();
  x.put('a.txt', 'v0'); s.save(0); assert.deepEqual([...asked], [dirname(x.db)]); cmd(s, () => x.put('a.txt', 'goal')); asked.clear(); s.restore(0); assert.deepEqual([...asked].sort(), [s.root, dirname(x.db)].sort()); const row = id(s, 'a.txt'); asked.clear(); s.bring(row); assert.deepEqual([...asked], [s.root], 'also for one text');
});
test('a store inside the project is refused also through a link', t => {
  const x = place(t), link = join(dirname(x.root), 'link'); fs.symlinkSync(x.root, link, 'junction'); assert.throws(() => new Saves(join(link, 'data', 'x.db'), x.root, { reserve: 0 }), { code: 'NO_PROJECT' }); assert.deepEqual(fs.readdirSync(x.root), []); fs.unlinkSync(link);
});
test('a store of a newer Strata is left alone, one that is damaged inside is set aside at the opening', t => {
  const x = place(t); x.put('a.txt', 'v0'); let s = x.saves(); s.save(0); const page = s.db.prepare("SELECT rootpage p FROM sqlite_master WHERE name='blob'").get().p, size = s.db.prepare('PRAGMA page_size').get().page_size; s.db.exec('PRAGMA user_version=2'); s.close();
  assert.throws(() => x.saves(), { code: 'NEWER' }); assert.deepEqual(fs.readdirSync(dirname(x.db)), ['x.db']); const d = new DatabaseSync(x.db); d.exec('PRAGMA user_version=1'); d.close();
  const f = fs.openSync(x.db, 'r+'); fs.writeSync(f, Buffer.alloc(size, 255), 0, size, (page - 1) * size); fs.closeSync(f); s = x.saves(); assert.ok(fs.existsSync(s.setAside)); assert.deepEqual(s.versions(), []);
});
test('a folder that became a link before the rest of a going back: nothing behind it is written', t => {
  const x = place(t), other = join(dirname(x.root), 'other'); x.put('a.txt', 'v0'); x.put('sub/x.txt', 'v0'); let s = x.saves({ step: w => { if (w === 'moved a.txt') throw Error('KILL'); } }); s.save(0); cmd(s, () => { x.put('a.txt', 'goal'); x.put('sub/x.txt', 'goal'); }); assert.throws(() => s.restore(0), /KILL/); s.db.close();
  x.rm('sub'); fs.mkdirSync(other); fs.writeFileSync(join(other, 'x.txt'), 'goal'); fs.symlinkSync(other, join(x.root, 'sub'), 'junction'); s = x.saves(); assert.deepEqual(s.resumed.keep, [{ path: 'sub/x.txt', why: 'link' }]); assert.equal(fs.readFileSync(join(other, 'x.txt'), 'utf8'), 'goal'); fs.unlinkSync(join(x.root, 'sub'));
});
test('the store gets smaller again, our own files beside a file are no work, a side folder lies outside, packages are listed', t => {
  const x = place(t); x.put('a.txt', 'v0'); const s = x.saves(); s.save(0); s.before('c'); for (const f of ['1', '2', '3']) x.put(f, randomBytes(7e6)); s.after('c'); assert.ok(fs.statSync(x.db).size < 1e6, 'the journal takes no file above 5 MB from a command'); s.save(-2); const big = fs.statSync(x.db).size; cmd(s, () => { for (const f of ['1', '2', '3']) x.rm(f); }); s.save(-2); assert.ok(big > 20e6 && fs.statSync(x.db).size < 10e6, `${big} ${fs.statSync(x.db).size}`);
  x.put('.strata-0a1b2c3d-0.old', 'x'); assert.deepEqual(s.look(), []); assert.throws(() => s.lay(join(x.root, 'side'), []), { code: 'INSIDE' }); if (process.platform === 'win32') s.lay('Q:\\side', []);       // another disk is outside
  x.put('node_modules/a/i.js', '12345'); x.put('node_modules/@s/b/i.js', '1'); x.put('node_modules/.bin/a', ''); x.put('web/deep/i.js', '1'); x.put('web/node_modules/left-pad/i.js', '123'); s.look(); assert.deepEqual(s.packages().map(([n, v]) => [n, v.split(':')[0]]).sort(), [['@s/b', '1'], ['a', '5'], ['web/node_modules/left-pad', '3']]);
});
test('a long command gives a sign of life: what it wrote shortly before a crash is its own', async t => {
  const x = place(t), url = new URL('../server/agent/project-saves.mjs', import.meta.url).href, file = join(dirname(x.root), 'life.mjs'); x.put('a.txt', 'v0');
  fs.writeFileSync(file, `import fs from 'node:fs'; const { openSaves } = await import(${JSON.stringify(url)}); const [db, root] = process.argv.slice(2), s = openSaves(db, root, { reserve: 0 }); await s.save(0); await s.before('c'); setTimeout(() => { fs.writeFileSync(root + '/late.txt', 'goal'); process.kill(process.pid, 'SIGKILL'); }, 7500);`);
  const p = spawn(process.execPath, ['--no-warnings', file, x.db, x.root], { stdio: 'inherit' }); await new Promise(r => p.once('exit', r)); assert.deepEqual(x.saves().look().map(c => [c.path, c.who]), [['late.txt', 'command']]);
});
/** One function of the file system is replaced until the end of the test (place() takes it back first), or until back() is called. */
function swap(t, name, f) { const old = fs[name], back = () => { fs[name] = old; syncBuiltinESMExports(); }; fs[name] = (...a) => f(old, ...a); syncBuiltinESMExports(); swaps.push(back); return back; }
const is = (p, f) => String(p).endsWith(f), HOUR = 'one hour of the person';
test('the person saves and closes a file while a going back waits for it: his text stays and is named', t => {
  const x = place(t), full = f => join(x.root, f), said = new Set(), once = (k, f) => { if (!said.has(k)) { said.add(k); f?.(); throw busy(); } }; for (const f of ['a.txt', 'c.txt', 'z.txt']) x.put(f, 'v0'); const s = x.saves(); s.save(0); cmd(s, () => { for (const f of ['a.txt', 'c.txt', 'z.txt', 'new.txt']) x.put(f, 'goal'); });
  swap(t, 'renameSync', (old, from, to) => {
    if (is(from, 'a.txt') && is(to, '.old')) once('a', () => fs.writeFileSync(full('a.txt'), HOUR));      // an editor held it, saves, closes
    if (is(from, '.new') && is(to, 'c.txt') && said.has('c')) once('c2', () => fs.writeFileSync(full('c.txt'), HOUR));      // the old one is aside, and the editor writes the file anew
    if (is(from, '.new') && !is(to, 'c.txt')) throw busy(); if (is(from, '.new') && !said.has('c')) once('c'); return old(from, to);
  });
  swap(t, 'unlinkSync', (old, p) => { if (is(p, 'new.txt')) once('new', () => fs.writeFileSync(full('new.txt'), HOUR)); return old(p); });
  const r = s.restore(0); assert.deepEqual([r.locked, r.done], [['z.txt'], []]); assert.deepEqual(r.keep, ['new.txt', 'a.txt', 'c.txt'].map(path => ({ path, why: 'changed meanwhile' }))); for (const f of ['a.txt', 'c.txt', 'new.txt']) assert.equal(x.get(f), HOUR, f); assert.equal(x.get('z.txt'), 'goal');
});
test('what stands on a held file waits with it: the same name in other case, a folder that had become a file', t => {
  const x = place(t), s = x.saves(); let bad = true; x.put('README.md', HOUR); x.put('lib/x.js', 'v0'); s.save(0); cmd(s, () => { fs.renameSync(join(x.root, 'README.md'), join(x.root, 'Readme.md')); x.rm('lib'); x.put('lib', 'goal'); });
  swap(t, 'unlinkSync', (old, p) => { if (bad && (is(p, 'Readme.md') || is(p, 'lib'))) throw busy(); return old(p); }); assert.deepEqual(s.restore(0).locked.sort(), ['README.md', 'Readme.md', 'lib', 'lib/x.js']);
  bad = false; const r = s.resume(); assert.deepEqual([r.ok, r.keep], [true, []]); assert.deepEqual(fs.readdirSync(x.root).sort(), ['README.md', 'lib']); assert.equal(x.get('README.md') + x.get('lib/x.js'), HOUR + 'v0'); assert.deepEqual(s.look(), []);
});
test('more new files than a project may have, in very many folders: only known files are looked at, and the old source goes back', t => {
  const x = place(t), s = x.saves({ maxFiles: 60 }); x.put('src/a.txt', 'v0'); s.save(0); cmd(s, () => { x.put('src/a.txt', 'goal'); for (let d = 0; d < 60; d++) for (let i = 0; i < 4; i++) x.put(`gen${d}/f${i}.txt`, 'x'); });
  assert.ok(s.out.has('./')); s.look(); assert.equal(s.restore(0).ok, true); assert.equal(x.get('src/a.txt'), 'v0');
});
test('a folder that comes in again: files that were there when a version was saved belong to that version, newer ones are nobody\'s and stay', async t => {
  const x = place(t), s = x.saves({ maxFolderFiles: 60 }), rest = () => new Promise(r => setTimeout(r, 40)); x.put('src/a.txt', 'v0'); s.save(0); x.put('b.txt', 'v0'); s.save(0); await rest(); cmd(s, () => { x.put('b.txt', 'goal 1'); x.put('src/proved.js', 'proved'); x.put('src/two.js', 'two'); for (let i = 0; i < 70; i++) x.put(`src/f${i}.o`, 'x'); });
  assert.deepEqual([...s.out], ['src/']); await rest(); s.save(1); await rest(); for (let i = 0; i < 70; i++) x.rm(`src/f${i}.o`); cmd(s, () => x.put('src/late.js', 'goal 2')); s.plan(1); assert.equal(String(s.bytes(1, 'src/proved.js')), 'proved'); const r = s.restore(1); assert.deepEqual([r.done, r.keep], [[], [{ path: 'src/late.js', why: 'yours' }]]); assert.equal(x.get('src/proved.js'), 'proved');
  assert.deepEqual(s.compare(0).map(d => [d.path, d.who]), [['b.txt', 'command'], ['src/late.js', 'person'], ['src/proved.js', 'person'], ['src/two.js', 'person']]); x.put('src/two.js', 'person'); s.look(); assert.deepEqual(s.compare(1).map(d => d.path), ['src/late.js', 'src/two.js']); assert.deepEqual(s.restore(0).keep.map(k => k.path), ['src/late.js', 'src/proved.js', 'src/two.js']); assert.deepEqual(maybe(s), ['b.txt']);
  cmd(s, () => x.put('src/proved.js', 'broken')); s.restore(1); assert.equal(x.get('src/proved.js'), 'proved');
});
test('a look while a file is held: what went back is no edit of the person, and a neighbour that he deletes is seen', t => {
  const x = place(t), s = x.saves(); let bad = true; for (const f of ['a.txt', 'note', 'notes.txt']) x.put(f, 'v0'); s.save(0); cmd(s, () => { x.put('a.txt', 'v1'); x.put('note', 'v1'); }); s.save(1); cmd(s, () => { x.put('a.txt', 'bad'); x.put('note', 'bad'); });
  swap(t, 'renameSync', (old, from, to) => { if (is(from, '.new') && fs.existsSync(to)) throw busy(); if (bad && is(from, 'note')) { if (from === to) return; throw busy(); } return old(from, to); }); swap(t, 'unlinkSync', (old, p) => { if (bad && is(p, '.old') && fs.existsSync(p)) throw busy(); return old(p); });
  assert.deepEqual(s.restore(1).locked, ['note'], 'a.txt is back, only the old one beside it is held'); assert.equal(x.get('a.txt'), 'v1'); x.rm('notes.txt'); assert.deepEqual(s.look().map(c => [c.path, c.to]), [['notes.txt', null]]);
  bad = false; assert.equal(s.resume().ok, true); const r = s.restore(0); assert.deepEqual(r.keep, [{ path: 'notes.txt', why: 'yours' }]); assert.equal(x.get('a.txt') + x.get('note'), 'v0v0');
});
test('killed with the old one aside, then the person writes the file anew: his text stays and nothing of ours lies beside it', t => {
  const x = place(t); x.put('a.txt', 'v0'); const s = x.saves({ step: w => { if (w === 'old one aside') throw Error('KILL'); } }); s.save(0); cmd(s, () => x.put('a.txt', 'goal')); const back = swap(t, 'renameSync', (old, from, to) => { if (is(from, '.new')) throw busy(); return old(from, to); }); assert.throws(() => s.restore(0), /KILL/); s.db.close(); back();
  assert.equal(x.has('a.txt'), false); x.put('a.txt', HOUR); const again = x.saves().resumed; assert.deepEqual(again.keep, [{ path: 'a.txt', why: 'changed meanwhile' }], JSON.stringify(again)); assert.equal(x.get('a.txt'), HOUR); assert.deepEqual(fs.readdirSync(x.root), ['a.txt']);
});
test('a folder that cannot be opened counts as unchanged, and the bytes of a file are on the disk before it takes its place', t => {
  const x = place(t), s = x.saves(), log = []; let shut = true; x.put('sub/a.txt', 'v0'); x.put('b.txt', 'v0'); s.save(0); const back = swap(t, 'readdirSync', (old, p, ...a) => { if (shut && is(p, 'sub')) throw Object.assign(Error('no'), { code: 'EPERM' }); return old(p, ...a); }); assert.deepEqual(s.look(), []); shut = false; assert.deepEqual(s.look(), []); back();
  cmd(s, () => x.put('b.txt', 'goal')); swap(t, 'fsyncSync', (old, fd) => { log.push('bytes'); return old(fd); }); swap(t, 'renameSync', (old, from, to) => { if (is(from, '.new')) log.push('name'); return old(from, to); }); s.restore(0); assert.deepEqual(log.slice(0, 2), ['bytes', 'name'], log.join());
});
test('what lies below a held file\'s folder waits too: a file that had become a folder, a folder whose name changed only in case', t => {
  const x = place(t), s = x.saves(); let bad = true; x.put('config', HOUR); x.put('Docs/a.txt', 'v0'); x.put('Docs/b.txt', 'v0'); s.save(0); cmd(s, () => { x.rm('config'); x.put('config/x.js', 'goal'); fs.renameSync(join(x.root, 'Docs'), join(x.root, 'docs')); });
  swap(t, 'unlinkSync', (old, p) => { if (bad && (is(p, 'x.js') || is(p, 'b.txt'))) throw busy(); return old(p); }); assert.deepEqual([s.restore(0).ok, x.get('config/x.js')], [false, 'goal']);
  bad = false; const r = s.resume(); assert.deepEqual([r.ok, r.keep], [true, []]); assert.equal(x.get('config') + x.get('Docs/a.txt') + x.get('Docs/b.txt'), HOUR + 'v0v0'); assert.deepEqual(fs.readdirSync(x.root).sort(), ['Docs', 'config']); assert.deepEqual(s.look(), []);
});
test('the old file aside is held: the act ends all the same, also when the person wrote the file anew, and what lies there goes at a later call', t => {
  const x = place(t), s = x.saves(), old = () => fs.readdirSync(x.root).filter(f => is(f, '.old')).length; let hold = true, n = 0; for (const f of ['a.txt', 'b.txt']) x.put(f, 'v0'); s.save(0); cmd(s, () => { for (const f of ['a.txt', 'b.txt']) x.put(f, 'goal'); });
  swap(t, 'renameSync', (real, from, to) => { if (is(from, '.new') && fs.existsSync(to)) throw busy(); if (is(from, '.new') && is(to, 'a.txt') && !n++) { x.put('a.txt', HOUR); throw busy(); } return real(from, to); });
  swap(t, 'unlinkSync', (real, p) => { if (hold && is(p, '.old') && fs.existsSync(p)) throw busy(); return real(p); });
  const r = s.restore(0); assert.deepEqual([r.ok, r.done, r.keep], [true, ['b.txt'], [{ path: 'a.txt', why: 'changed meanwhile' }]]); assert.equal(x.get('a.txt') + x.get('b.txt'), HOUR + 'v0'); assert.equal(old(), 2); assert.deepEqual(s.look().map(c => c.path), ['a.txt']);
  s.save(1); assert.equal(old(), 2); hold = false; s.save(2); assert.equal(old(), 0); assert.deepEqual(s.list(2).map(e => e[0]), ['a.txt', 'b.txt']);
});
test('many held files share one time of waiting', t => {
  const x = place(t), s = x.saves(), tries = {}; for (let i = 0; i < 6; i++) x.put(`f${i}.txt`, 'v0'); s.save(0); cmd(s, () => { for (let i = 0; i < 6; i++) x.put(`f${i}.txt`, 'goal'); });
  swap(t, 'renameSync', (old, from, to) => { if (is(from, '.new')) { tries[to.slice(-6)] = (tries[to.slice(-6)] ?? 0) + 1; throw busy(); } return old(from, to); }); assert.equal(s.restore(0).locked.length, 6); assert.ok(tries['f0.txt'] > 3); assert.equal(tries['f5.txt'], 2, 'once in place, once with the old one aside');
});
test('only the date of a file changes while a going back waits for it: it goes back', t => {
  const x = place(t), s = x.saves(); let n = 0; x.put('a.txt', 'v0'); s.save(0); cmd(s, () => x.put('a.txt', 'goal')); swap(t, 'renameSync', (old, from, to) => { if (is(from, '.new') && !n++) { fs.utimesSync(to, 1.6e9, 1.6e9); throw busy(); } return old(from, to); }); assert.deepEqual(s.restore(0).keep, []); assert.equal(x.get('a.txt'), 'v0');
});
test('a folder that comes in again: a file that changed since a version was saved stays and is named, one of before is in every later version', async t => {
  const x = place(t), s = x.saves({ maxFolderFiles: 60 }), rest = () => new Promise(r => setTimeout(r, 40)); x.put('src/a.txt', 'v0'); s.save(0); await rest(); cmd(s, () => { x.put('src/proved.js', 'proved'); x.put('src/same.js', 'same'); for (let i = 0; i < 70; i++) x.put(`src/f${i}.o`, 'x'); }); assert.deepEqual([...s.out], ['src/']); await rest(); s.save(1); s.save(2); await rest();
  for (let i = 0; i < 70; i++) x.rm(`src/f${i}.o`); cmd(s, () => { x.put('src/proved.js', 'proved, formatted'); x.put('src/dated.js', 'goal'); fs.utimesSync(join(x.root, 'src/dated.js'), 1.6e9, 1.6e9); }); const r = s.restore(2);
  assert.deepEqual([r.done, r.keep.sort((a, b) => (a.path < b.path ? -1 : 1))], [[], [{ path: 'src/dated.js', why: 'yours' }, { path: 'src/proved.js', why: 'yours' }]]); assert.equal(x.get('src/proved.js'), 'proved, formatted'); assert.equal(String(s.bytes(1, 'src/same.js')) + s.bytes(2, 'src/same.js'), 'samesame');
  assert.deepEqual(s.restore(0).keep.map(k => k.path).sort(), ['src/dated.js', 'src/proved.js', 'src/same.js']); assert.equal(x.has('src/same.js'), true);
});
// ---- the journal ----
const lines = s => s.db.prepare('SELECT path, who, maybe FROM seen ORDER BY id').all().map(r => `${r.path} ${r.who}${r.maybe ? ' ?' : ''}`), texts = (s, path) => journal(s, path).map(r => String(s.text(r.id)));
test('the journal has every text that a look or a file tool saw, whoever wrote it, and none of a file with keys', t => {
  const x = place(t), s = x.saves(); x.put('a.txt', 'v0'); s.save(0); assert.deepEqual(lines(s), [], 'the first look is version 0'); x.put('a.txt', 'typed'); s.look(); cmd(s, () => { x.put('a.txt', 'command'); x.put('.env', 'KEY=1'); }); cmd(s, () => x.put('a.txt', 'check'), 'check'); x.put('a.txt', 'typed again'); s.touch('a.txt', false); x.put('a.txt', 'tool'); s.touch('a.txt', true); s.look();
  assert.deepEqual(lines(s), ['a.txt person', 'a.txt command', 'a.txt check', 'a.txt person', 'a.txt agent']); s.save(1); s.restore(0); assert.equal(x.get('a.txt'), 'typed again'); assert.deepEqual([lines(s).length, lines(s).at(-1)], [6, 'a.txt back ?']); assert.deepEqual(texts(s, 'a.txt'), ['tool', 'check', 'command', 'typed']); assert.deepEqual(texts(s, '.env'), []); s.restore(-1); assert.equal(lines(s).at(-1), 'a.txt back ?', 'the undo takes the text of the person away');
});
test('the journal is full: first texts of commands go, then those of file tools, then the oldest of the person; what a version, the undo or the last text of the person needs stays', t => {
  const x = place(t), s = x.saves({ maxSeen: 100_000 }), big = c => c + randomBytes(15_000).toString('hex'), has = c => lines(s).length && s.db.prepare('SELECT hash FROM seen JOIN blob USING(hash)').all().some(r => s.texts([r.hash])[0][1][0] === c), all = () => ['P', 'Q', 'T', 'C', 'D'].filter(has).join(''); x.put('a.txt', 'v0'); x.put('b.txt', 'v0'); s.save(0);
  const tool = b => { s.touch('a.txt', false); x.put('a.txt', b); s.touch('a.txt', true); }; x.put('a.txt', big('P')); s.look(); x.put('a.txt', big('Q')); s.look(); tool(big('T')); cmd(s, () => x.put('a.txt', big('C'))); cmd(s, () => x.put('a.txt', big('D'))); tool('small'); assert.equal(all(), 'PQTCD', 'nothing goes before a save');
  s.save(1); assert.equal(all(), 'PQTCD', 'about 85 KB are packed, Q is the last text of the person'); const more = c => { x.put('b.txt', big(c)); s.look(); x.put('b.txt', 'x'); s.look(); s.save(-2); return all(); }; const log = []; for (const c of 'EFGHIJK') log.push(more(c)); assert.deepEqual([...new Set(log)], ['PQTCD', 'PQTD', 'PQT', 'PQ', 'Q'], log.join(' ')); assert.equal(log.at(-1), 'Q');
  assert.ok(fs.statSync(x.db).size < 400_000, String(fs.statSync(x.db).size)); s.restore(0); assert.equal(x.get('a.txt')[0], 'Q'); s.restore(-1); assert.equal(x.get('a.txt'), 'small');
});
test('a text of the person that goes away with an older version is marked; a folder that a command made too big is left out', t => {
  const x = place(t), s = x.saves({ maxFolder: 50_000 }); x.put('a.txt', 'v0'); s.save(0); x.put('a.txt', HOUR); s.save(1); s.touch('a.txt', false); x.put('a.txt', 'tool'); s.touch('a.txt', true); s.save(2); s.restore(1); assert.equal(x.get('a.txt'), HOUR); s.restore(2); assert.deepEqual(s.replaced().map(r => [r.path, r.maybe]), [['a.txt', true]]);
  cmd(s, () => { for (let i = 0; i < 9; i++) x.put(`gen/${i}`, randomBytes(10_000)); }); s.save(3); assert.deepEqual([...s.out], ['gen/']);
});
test('one look keeps a limited amount of what commands wrote, and the store is made smaller without waiting for a save', t => {
  const x = place(t), s = x.saves({ maxRan: 50_000, maxSeen: 60_000 }); x.put('a.txt', 'v0'); s.save(0); cmd(s, () => { for (let i = 0; i < 9; i++) x.put(`b${i}`, randomBytes(10_000)); }); assert.equal(lines(s).length, 5); s.save(1); for (let i = 0; i < 9; i++) assert.equal(s.bytes(1, `b${i}`).length, 10_000);
  for (let i = 0; i < 20; i++) cmd(s, () => x.put('c', randomBytes(30_000))); assert.ok(lines(s).length < 12, 'swept: ' + lines(s).length); const seen = lines(s).length; cmd(s, () => x.put('d', Buffer.alloc(5_000_001))); assert.equal(lines(s).length, seen, 'above 5 MB'); s.save(2); s.restore(0); assert.ok(lines(s).includes('d back ?'), 'but not when it goes away');
});
test('a full disk: a look and a file tool go on without the journal, the person\'s bytes or none', t => {
  const x = place(t), s = x.saves(); x.put('a.txt', 'v0'); s.save(0); s.db.exec(`PRAGMA max_page_count=${s.db.prepare('PRAGMA page_count').get().page_count + 2}`); assert.deepEqual(cmd(s, () => x.put('a.txt', randomBytes(90_000))).map(c => c.who), ['command']); s.touch('b.txt', false); x.put('b.txt', randomBytes(90_000)); assert.equal(s.touch('b.txt', true).who, 'agent'); assert.deepEqual(lines(s), []);
  x.put('b.txt', randomBytes(90_000)); assert.throws(() => s.look(), { code: 'DISK' }); s.db.exec('PRAGMA max_page_count=1000000'); assert.deepEqual(s.look().map(c => [c.path, c.who]), [['b.txt', 'person']]); s.restore(0); assert.equal(x.get('a.txt'), 'v0'); assert.deepEqual(maybe(s), ['a.txt']);
});
test('a text is brought back: the same click twice is one act, a held file is named and nothing stays open, a kill in the middle is finished at the next start', t => {
  const x = place(t); let kill = false, s = x.saves({ step: w => { if (kill && w === 'written, not renamed') throw Error('KILL'); } }); x.put('a.txt', 'v0'); s.save(0); cmd(s, () => x.put('a.txt', HOUR)); s.restore(0); const row = id(s, 'a.txt'), was = [nums(s), String(s.bytes(-1, 'a.txt'))];
  let bad = true; const back = swap(t, 'renameSync', (old, from, to) => { if (bad && from === to) throw busy(); return old(from, to); }); assert.deepEqual(s.bring(row, { key: 'k' }), { ok: false, code: 'LOCKED', locked: ['a.txt'] }); back();
  const off = swap(t, 'renameSync', (old, from, to) => { if (bad && from !== to) throw busy(); return old(from, to); }); assert.deepEqual([s.bring(row, { key: 'k' }).locked, s.resume(), x.get('a.txt')], [['a.txt'], null, 'v0'], 'held at the last moment'); off(); assert.deepEqual(fs.readdirSync(x.root), ['a.txt']);
  kill = true; assert.throws(() => s.bring(row, { key: 'k' }), /KILL/); s.db.close(); s = x.saves(); assert.deepEqual([s.resumed.ok, x.get('a.txt')], [true, HOUR]); x.put('a.txt', 'typed after it'); assert.equal(s.bring(row, { key: 'k' }).ok, true); assert.equal(x.get('a.txt'), 'typed after it', 'the same click');
  assert.deepEqual([nums(s), String(s.bytes(-1, 'a.txt'))], was); s.bring(row); assert.deepEqual([x.get('a.txt'), texts(s, 'a.txt')], [HOUR, ['typed after it', 'v0']]); assert.throws(() => s.bring(999), /not kept any more/); assert.throws(() => s.text({ n: 0, path: 'b.txt' }), { code: 'NO_TEXT' }); s.before('c'); assert.throws(() => s.bring(row), { code: 'BUSY' }); s.after('c');
});
test('a text is brought back over a file that a command made big, over one that is not saved, and where a folder stands', t => {
  const x = place(t), s = x.saves({ maxFile: 7e6 }), five = Buffer.alloc(5_000_001, 'x'); x.put('a.txt', HOUR); s.save(0); cmd(s, () => x.put('a.txt', five)); assert.equal(s.bring({ n: 0, path: 'a.txt' }).ok, true); assert.equal(x.get('a.txt'), HOUR); assert.ok(s.text(id(s, 'a.txt')).equals(five));
  cmd(s, () => x.put('a.txt', Buffer.alloc(7_000_001))); assert.throws(() => s.bring({ n: 0, path: 'a.txt' }), /cannot be saved, so it is not replaced/); assert.equal(fs.statSync(join(x.root, 'a.txt')).size, 7_000_001); cmd(s, () => { x.rm('a.txt'); x.put('a.txt/in.txt', 'goal'); }); const click = () => s.bring({ n: 0, path: 'a.txt' }, { key: 'k' }); assert.throws(click, { code: 'WAY', message: /Something else stands where a\.txt was/ }); assert.equal(x.get('a.txt/in.txt'), 'goal'); assert.equal(s.save(1).files, 1);
  cmd(s, () => x.rm('a.txt')); assert.equal(click().ok, true, 'the same click works when the way is free'); assert.equal(x.get('a.txt'), HOUR); cmd(s, () => { x.rm('a.txt'); fs.mkdirSync(join(x.root, 'up')); x.put('up/a.txt', HOUR); }); s.save(2); cmd(s, () => { x.rm('up'); x.put('up', 'a file'); }); assert.throws(() => s.bring({ n: 2, path: 'up/a.txt' }), { code: 'WAY' }); assert.equal(x.get('up'), 'a file');
});
test('the texts of a going back that waits stay in the store, whatever is swept, and so do those of its undo', t => {
  const x = place(t), s = x.saves({ maxSeen: 1 }); let bad = true; x.put('a.txt', 'v0'); s.save(0); x.put('a.txt', HOUR); s.look(); cmd(s, () => x.put('a.txt', 'goal')); const off = swap(t, 'renameSync', (old, from, to) => { if (bad && from !== to) throw busy(); return old(from, to); }); assert.equal(s.restore(0).ok, false);
  s.maxRan = -1; cmd(s, () => x.put('b.txt', 'b')); bad = false; assert.equal(s.resume().ok, true); assert.equal(x.get('a.txt'), HOUR); off(); s.restore(-1); s.bring({ n: 0, path: 'a.txt' }); s.maxRan = 1e8; s.save(1); s.restore(-1); s.restore(-1); assert.equal(x.get('a.txt'), 'v0'); assert.equal(s.now.get('a.txt').who, 'person');
});
test('the list, a text and bringing it back through the worker of the app, also after a new start', async t => {
  const x = place(t), start = async () => { const s = openSaves(x.db, x.root, { reserve: 0 }); await s.ready; return s; }; let s = await start(); x.put('notes.txt', 'v0'); await s.save(0); await s.before('c'); x.put('notes.txt', HOUR); await s.after('c'); await s.restore(0); await s.close();
  s = await start(); const [r, ...rest] = await s.replaced(); assert.deepEqual([r.path, r.maybe, rest], ['notes.txt', true, []]); assert.equal(Buffer.from(await s.text(r.id)).toString(), HOUR, 'bytes'); assert.equal((await s.bring(r.id)).ok, true); assert.equal(x.get('notes.txt'), HOUR); await assert.rejects(s.text(99), { code: 'NO_TEXT' }); await s.close();
});
test('goals change thirty files at a time: the journal costs a look little', t => {
  const x = place(t), s = x.saves(), words = i => Array.from({ length: 700 }, (_, k) => `const value${k} = compute(${i * k}, "${(i * k * 7919) % 104729}");`).join('\n').slice(0, 20_000); for (let i = 0; i < 30; i++) x.put(`f${i}.js`, words(i)); s.save(0); const time = seen => { s.maxRan = seen ? 1e8 : 0; let best = 1e9; for (let r = 0; r < 5; r++) { s.before('c'); for (let i = 0; i < 30; i++) x.put(`f${i}.js`, words(i + 31 * r + (seen ? 1000 : 5000))); const t = performance.now(); s.after('c'); best = Math.min(best, performance.now() - t); } return best; };
  const without = time(false), withIt = time(true); t.diagnostic(`${without.toFixed(1)} ms without, ${withIt.toFixed(1)} ms with the journal`); assert.equal(lines(s).length, 150); assert.ok(withIt - without < 50, `${without} ${withIt}`);
});
// ---- after the fourth attack ----
const wait = () => new Promise(r => setTimeout(r, 40));
test('a goal writes over a new file of the person: his text comes back; what cannot go back is named', t => {
  const x = place(t), s = x.saves({ maxFile: 5000 }); x.put('data.csv', HOUR); s.save(0); x.put('notes.txt', HOUR); s.look(); cmd(s, () => { x.put('notes.txt', 'log of the goal'); x.put('data.csv', Buffer.alloc(5001)); });
  assert.deepEqual(s.restore(0).keep, [{ path: 'data.csv', why: 'big', changed: true }]); assert.equal(x.get('notes.txt'), HOUR); assert.ok(maybe(s).includes('notes.txt'));
});
test('a new folder is too big: a click leaves them where they are, names the folder, and its undo is whole', t => {
  for (const maxRan of [1e8, 20_000]) { const x = place(t), s = x.saves({ maxFolder: 100_000, maxRan }); x.put('a.js', 'v0'); s.save(0); cmd(s, () => { x.put('a.js', 'half'); for (let i = 0; i < 15; i++) x.put(`img/f${i}.bin`, randomBytes(10_000)); }); const all = () => fs.readdirSync(join(x.root, 'img')).length;
    const r = s.restore(0); assert.deepEqual([r.ok, r.done, r.keep], [true, ['a.js'], [{ path: 'img/', why: 'folder' }]]); assert.equal(all(), 15); s.restore(-1); assert.deepEqual([all(), x.get('a.js')], [15, 'half']); s.close(); }
});
test('the app dies in a command and a file tool is the first call after the start: what the command wrote goes back', t => {
  const x = place(t); let s = x.saves(); x.put('a.js', 'v0'); s.save(0); s.before('c'); x.put('a.js', 'half'); s.db.close(); s = x.saves(); s.touch('a.js', false); x.put('a.js', 'tool'); s.touch('a.js', true); assert.deepEqual(s.restore(0).keep, []); assert.equal(x.get('a.js'), 'v0');
});
test('the list of texts begins with what the person typed, then with files that still exist, however many files a goal made', t => {
  const x = place(t), s = x.saves(); x.put('mine.txt', 'v0'); x.put('two.txt', 'v0'); s.save(0); x.put('two.txt', HOUR); s.look(); s.save(1); s.touch('two.txt', false); x.put('two.txt', 'tool'); s.touch('two.txt', true); s.save(2); s.restore(1); s.restore(-1); x.put('two.txt', HOUR); s.look(); s.bring({ n: 0, path: 'two.txt' }); cmd(s, () => x.put('mine.txt', 'typed during a command')); s.restore(1);
  for (let k = 0; k < 2; k++) { cmd(s, () => { for (let i = 0; i < 25; i++) x.put(`src/f${i}.js`, `goal ${k} ${i}`); }); s.restore(1); } const list = s.replaced(); assert.deepEqual([String(s.text(list[0].id)), list.slice(1, 3).map(r => r.path).sort(), list.length], [HOUR, ['mine.txt', 'two.txt'], 53]);
});
test('killed in a going back after a folder came where a file stood: the file counts as gone, not as deleted by the person', t => {
  const x = place(t); x.put('lib', 'one file'); x.put('m.js', 'v0'); let s = x.saves(); s.save(0); cmd(s, () => { x.rm('lib'); x.put('lib/a.js', 'goal'); x.put('m.js', 'v1'); }); s.save(1); s.restore(0); s.close();
  s = x.saves({ step: w => { if (w === 'moved lib/a.js') throw Error('KILL'); } }); assert.throws(() => s.restore(1), /KILL/); s.db.close(); s = x.saves(); assert.deepEqual([s.resumed.ok, s.resumed.keep, s.look()], [true, [], []]); assert.deepEqual(s.restore(0).keep, []); assert.equal(x.get('lib'), 'one file');
});
test('the person has the folder in other case: a going back and its undo are exact, no look sees a change', { skip: process.platform === 'win32' ? false : 'only where names in other case are the same' }, t => {
  const x = place(t), s = x.saves(); x.put('Docs/r.txt', 'v0'); s.save(0); cmd(s, () => x.rm('Docs')); x.put('docs/s.txt', 'person'); s.look(); cmd(s, () => x.put('docs/r.txt', 'goal')); s.restore(0); assert.equal(x.get('docs/r.txt'), 'v0'); assert.deepEqual(s.look(), []); assert.deepEqual(s.restore(-1).keep, []); assert.equal(x.get('docs/r.txt'), 'goal');
});
test('an empty folder that the person made stays, one of a goal goes', t => {
  const x = place(t), s = x.saves(); x.put('a.txt', 'v0'); s.save(0); fs.mkdirSync(join(x.root, 'mine')); s.look(); cmd(s, () => fs.mkdirSync(join(x.root, 'made'))); s.restore(0); assert.deepEqual([x.has('mine'), x.has('made')], [true, false]);
});
test('one text that goes to and fro for a long time takes two lines for each text in the journal, its first and its last', t => {
  const x = place(t), s = x.saves(); x.put('a.txt', 'v0'); s.save(0); for (let i = 0; i < 30; i++) cmd(s, () => x.put('a.txt', i % 2 ? 'one' : 'two')); s.save(1); assert.deepEqual(lines(s), Array(4).fill('a.txt command')); assert.deepEqual(texts(s, 'a.txt'), ['two']);
});
// ---- after the attack on the journal ----
test('he saves a file that has gone back while others still move, and the app ends before the next look: his text is his', t => {
  let on = false; const x = place(t), both = text => { x.put('a.txt', text); x.put('b.txt', text); }; let s = x.saves({ step: w => { if (on && w === 'moved b.txt') { on = false; x.put('a.txt', HOUR); } } }); both('v0'); s.save(0); cmd(s, () => both('goal')); on = true; s.restore(0); s.db.close();
  s = x.saves(); assert.deepEqual(s.look().map(c => c.path + ' ' + c.who), ['a.txt person']); cmd(s, () => x.put('b.txt', 'goal 2')); assert.deepEqual(s.restore(0).keep, [{ path: 'a.txt', why: 'yours' }]); assert.equal(x.get('a.txt') + x.get('b.txt'), HOUR + 'v0');
});
test('one text is brought back, the app ends in the middle, the file is held at the next start: nothing waits for it, and the same click works later', t => {
  let kill = true; const x = place(t), what = { n: 0, path: 'a.txt' }; let s = x.saves({ step: w => { if (kill && w === 'written, not renamed') throw Error('KILL'); } }); x.put('a.txt', 'v0'); s.save(0); x.put('a.txt', HOUR); assert.throws(() => s.bring(what, { key: 'k' }), /KILL/); s.db.close(); kill = false;
  const off = swap(t, 'renameSync', () => { throw busy(); }); s = x.saves(); assert.deepEqual([s.resumed.code, s.resumed.locked, s.resume(), s.save(1).files], ['LOCKED', ['a.txt'], null, 1]); off(); assert.deepEqual([fs.readdirSync(x.root), x.get('a.txt')], [['a.txt'], HOUR]); assert.equal(s.bring(what, { key: 'k' }).ok, true); assert.equal(x.get('a.txt'), 'v0');
});
test('a text that he may have saved during a command stands before the texts of file tools, also when they are many and newer', t => {
  const x = place(t), s = x.saves(), names = Array.from({ length: 45 }, (_, i) => 'f' + i); for (const f of ['a.txt', ...names]) x.put(f, 'v0'); s.save(0); cmd(s, () => x.put('a.txt', HOUR)); for (const f of names) { s.touch(f, false); x.put(f, 'tool'); s.touch(f, true); } s.restore(0);
  const list = s.replaced(); assert.deepEqual([list[0].path, list[0].maybe, list.length], ['a.txt', true, 46]);
});
test('a text that could not be read when he saved it is in the journal from the look that can read it', t => {
  const x = place(t), s = x.saves(); let bad = true; x.put('a.txt', 'v0'); s.save(0); x.put('a.txt', HOUR); const off = swap(t, 'readFileSync', (old, p, ...a) => { if (bad && String(p).endsWith('a.txt')) throw busy(); return old(p, ...a); }); s.save(2); assert.deepEqual(s.missing(), [{ path: 'a.txt', why: 'locked' }]); bad = false; s.look(); off();
  assert.equal(String(s.bytes(2, 'a.txt')), HOUR); x.put('a.txt', 'later'); for (let n = 3; n <= 7; n++) s.save(n); assert.ok(!nums(s).includes(2)); assert.deepEqual(texts(s, 'a.txt'), [HOUR]);
});
test('the limit of the journal counts what a line costs, not only its text', t => {
  const x = place(t), s = x.saves({ maxSeen: 150_000 }); x.put('a.txt', 'v0'); s.save(0); for (let r = 0; r < 2; r++) cmd(s, () => { for (let i = 0; i < 800; i++) x.put('f' + i, r + ' ' + i); }); assert.equal(lines(s).length, 1600); cmd(s, () => x.rm('f0')); s.save(1); const n = lines(s).length; assert.ok(n > 1000 && n < 1400, String(n));
});
// ---- after the second attack on the journal: folders that are left out later ----
const rest = (ms = 90) => new Promise(r => setTimeout(r, ms)), tool = (x, s, f, b) => { s.touch(f, false); x.put(f, b); s.touch(f, true); };
test('a venv that a goal makes in the folder of the person\'s code: all of it is new work and goes back, his files there stay', t => {
  const x = place(t), s = x.saves(); x.put('backend/main.py', 'v0'); x.put('backend/include/api.h', HOUR); s.save(0); cmd(s, () => { for (const f of ['pyvenv.cfg', 'lib/site-packages/p/x.py', 'Scripts/activate', 'include/x.h']) x.put('backend/' + f, 'venv'); }); tool(x, s, 'backend/main.py', 'work of the goal'); x.put('backend/new.py', HOUR); s.look(); cmd(s, () => x.put('backend/new.py', 'goal'));
  s.restore(0); assert.deepEqual([x.get('backend/main.py'), x.get('backend/new.py'), x.has('backend/pyvenv.cfg'), x.has('backend/lib')], ['v0', HOUR, false, false]); s.restore(-1); assert.equal(x.get('backend/lib/site-packages/p/x.py'), 'venv');
  const y = place(t), q = y.saves(); y.put('venv/own.py', 'v0'); q.save(0); cmd(q, () => { y.put('venv/Scripts/activate', 'x'); y.put('venv/own.py', 'goal'); }); assert.deepEqual(q.look(), []); assert.deepEqual(q.restore(0).keep, []); assert.deepEqual([y.get('venv/own.py'), y.has('venv/Scripts')], ['v0', false], 'a folder venv with his files stays saved');
});
test('output is saved while it is small, goes back with the rest, and comes last in the list of changes', t => {
  const x = place(t), s = x.saves(); x.put('src/a.ts', 'v0'); x.put('dist/a.js', 'v0'); x.put('bin/run.ps1', HOUR); s.save(0); cmd(s, () => { for (const f of ['src/a.ts', 'dist/a.js', 'dist/new.js', 'web/build/x.js', 'zz.txt']) x.put(f, 'goal'); });
  assert.deepEqual(s.compare(0).map(d => `${d.path} ${d.output ?? '-'}`), ['src/a.ts -', 'zz.txt -', 'dist/a.js dist/', 'dist/new.js dist/', 'web/build/x.js web/build/']); assert.ok(s.diff(0, null).indexOf('zz.txt') < s.diff(0, null).indexOf('dist/a.js')); s.restore(0); assert.deepEqual([x.get('dist/a.js'), x.has('dist/new.js'), x.has('web'), x.get('bin/run.ps1')], ['v0', false, false, HOUR]);
});
test('what is too big is left out from the deepest folder on, so that the code beside it stays saved; output is left out as a whole, or half of a build would go back', t => {
  const x = place(t), s = x.saves({ maxFolder: 100_000, maxFolderFiles: 20, maxFile: 60_000 }), names = () => s.missing().map(m => `${m.path} ${m.why}`); x.put('src/main.js', 'v0'); x.put('src/video/list.txt', 'v0'); fill(x, 'src/video/raw', 12); fill(x, 'web/target/debug/deps', 12); x.put('web/target/debug/app.d', 'x'); x.put('web/index.html', 'v0'); for (let i = 0; i < 30; i++) x.put(`parts/p${i}/a.txt`, 'x'); x.put('a.zip', Buffer.alloc(60_001)); x.put('src/node_modules/x.js', 'x');
  assert.deepEqual(s.fit(), [...['parts/', 'src/video/raw/', 'web/target/'].map(path => ({ path, why: 'folder' })), { path: 'a.zip', why: 'big' }]); s.save(0); assert.deepEqual(names(), ['parts/ folder', 'src/video/raw/ folder', 'web/target/ folder', 'a.zip big']); assert.deepEqual(s.list(0).map(f => f[0]).sort(), ['src/main.js', 'src/video/list.txt', 'web/index.html']);
  cmd(s, () => { for (const f of ['src/main.js', 'src/video/list.txt', 'web/index.html', 'src/video/raw/f1.bin']) x.put(f, 'goal'); x.put('b.zip', Buffer.alloc(60_001)); x.put('a.zip', 'small'); }); const { keep } = s.restore(0); assert.deepEqual(keep, [{ path: 'a.zip', why: 'big', changed: true }, { path: 'b.zip', why: 'big' }]); assert.deepEqual(['src/main.js', 'src/video/list.txt', 'web/index.html'].map(x.get), ['v0', 'v0', 'v0']);
  for (let i = 0; i < 6; i++) x.rm(`src/video/raw/f${i}.bin`); s.save(1); assert.deepEqual(names(), ['parts/ folder', 'web/target/ folder', 'b.zip big']); assert.ok(s.bytes(1, 'src/video/raw/f7.bin'));
  cmd(s, () => { for (let i = 0; i < 25; i++) x.put(`web/f${i}.js`, 'x'); }); assert.deepEqual([...s.out].sort(), ['parts/', 'web/'], 'the folder above stands for what lies in it');
});
test('files over the limit of one file are named one by one and do not make their folder too big: what lies beside them is saved', t => {
  const x = place(t), s = x.saves({ maxFolder: 100_000, maxFile: 60_000 }); for (const f of ['one', 'two', 'three']) x.put(`film/${f}.mov`, Buffer.alloc(60_001)); x.put('film/cut.txt', HOUR); s.save(0); assert.deepEqual(s.missing().map(m => `${m.path} ${m.why}`).sort(), ['film/one.mov big', 'film/three.mov big', 'film/two.mov big']);
  cmd(s, () => x.put('film/cut.txt', 'goal')); s.restore(0); assert.equal(x.get('film/cut.txt'), HOUR);
});
test('a file tool writes in a folder that is left out: the text of the person goes back, a new file of the goal goes, also while a command of the goal lives', async t => {
  for (const job of [false, true]) for (const late of [false, true]) {      // late: he made the file after the version, in a quiet moment
    const x = place(t), s = x.saves({ maxFolderFiles: 5 }), f = 'env/Settings.json'; for (let i = 0; i < 9; i++) x.put(`env/x${i}.txt`, 'x'); if (!late) x.put(f, HOUR); s.save(0); assert.deepEqual([...s.out], ['env/']); await rest(); if (late) x.put(f, HOUR); await rest(); s.look();
    if (job) s.before('job'); tool(x, s, f, 'goal'); tool(x, s, 'env/new.json', 'goal'); if (job) s.after('job'); assert.deepEqual(s.look().filter(c => c.to === null), [], 'he deleted nothing'); assert.equal(s.compare(0).find(d => d.path === f).who, 'agent');
    s.restore(0); assert.deepEqual([x.get(f), x.has('env/new.json'), x.get('env/x1.txt')], [HOUR, false, 'x'], `${job} ${late}`); assert.deepEqual(s.replaced().map(r => r.path).sort(), [f, 'env/new.json']);
  }
});
test('a big file that he saves while a command of the goal lives: a file tool that writes over it keeps its text first', t => {
  const x = place(t), s = x.saves(), big = HOUR + 'x'.repeat(5e6); x.put('data.csv', 'v0'); s.save(0); s.before('job'); x.put('data.csv', big); s.look(); assert.deepEqual(lines(s), []); tool(x, s, 'data.csv', 'goal'); s.after('job'); s.restore(0); assert.ok(texts(s, 'data.csv').includes(big)); const n = lines(s).length; s.touch('data.csv', false); assert.equal(lines(s).length, n, 'once');
});
test('a line that the page still shows can be brought back, also when the same text went back again meanwhile', t => {
  const x = place(t), s = x.saves(), again = () => { cmd(s, () => x.put('a.txt', HOUR)); s.restore(0); }; x.put('a.txt', 'v0'); s.save(0); again(); const list = s.replaced(); assert.equal(list.length, 1); for (let i = 0; i < 3; i++) again(); assert.deepEqual(s.replaced().map(r => r.id), [list[0].id]); assert.equal(s.bring(list[0].id).ok, true); assert.equal(x.get('a.txt'), HOUR);
});
test('the journal is full: what the person typed outlives newer output of goals that went back', t => {
  const x = place(t), s = x.saves({ maxSeen: 100_000 }); x.put('a.txt', 'v0'); s.save(0); x.put('a.txt', HOUR); s.look(); x.put('a.txt', 'his next text'); s.look(); for (let i = 0; i < 6; i++) { cmd(s, () => x.put('gen.js', randomBytes(30_000))); s.restore(0); } s.save(1);
  assert.ok(texts(s, 'gen.js').length < 5, 'it was full'); assert.deepEqual(texts(s, 'a.txt'), [HOUR]);
});
test('a file tool that could not be announced: what the person saves next is his', t => {
  let bad = true; const x = place(t), s = x.saves({ step: w => { if (w === 'before commit' && !bad) { bad = true; throw Error('no'); } } }); x.put('a.txt', 'v0'); s.save(0); bad = false; assert.throws(() => s.touch('a.txt', false), /no/); x.put('a.txt', HOUR); assert.equal(s.look()[0].who, 'person'); assert.deepEqual(s.restore(0).keep, [{ path: 'a.txt', why: 'yours' }]);
});
test('killed while a file tool makes a file in a folder that is left out: it goes back with the goal', t => {
  for (const end of ['app', 'Harness']) {
    const x = place(t), f = 'data/x.js'; x.put('a.txt', 'v0'); fill(x, 'data', 9); let s = x.saves({ maxFolderFiles: 5 }); s.save(0); s.touch(f, false); x.put(f, 'half'); if (end === 'app') { s.db.close(); s = x.saves({ maxFolderFiles: 5 }); } else s.closeOpen(); s.look(); s.restore(0); assert.equal(x.has(f), false, end); assert.deepEqual(s.replaced().map(r => r.path), [f]);
  }
});
test('a file tool keeps the text that it writes over, also of a file that is never saved; key files as before', t => {
  const x = place(t), s = x.saves(), big = HOUR + 'x'.repeat(6e6), out = ['node_modules/p/x.js', 'venv/lib/x.py']; x.put('a.txt', 'v0'); x.put('venv/Scripts/activate', 'x'); for (const f of out) x.put(f, HOUR); x.put('m.log', big); x.put('.env', 'KEY=1'); s.save(0);
  for (const f of [...out, 'm.log', '.env']) tool(x, s, f, 'goal'); for (const f of out) assert.ok(texts(s, f).includes(HOUR), f); assert.deepEqual(texts(s, '.env'), []);
  s.restore(0); assert.equal(x.get('m.log'), big); assert.equal(x.get(out[0]), 'goal'); s.bring(journal(s, out[0])[0].id); assert.equal(x.get(out[0]), HOUR);
});
// ---- after the third attack on the journal: how much one look may read ----
test('he puts more into the folder than one look may read: the rest is named and read by the next look; on a full disk the goal goes on', t => {
  for (const how of ['much', 'full disk']) { const x = place(t), s = x.saves({ maxRan: 50_000 }), pages = n => s.db.exec(`PRAGMA max_page_count=${n}`); x.put('a.txt', 'v0'); s.save(0); if (how === 'full disk') pages(s.db.prepare('PRAGMA page_count').get().page_count + 4); fill(x, 'data', 12); s.look();
    const n = stored(s), late = s.missing(); assert.ok(how === 'full disk' ? n < 1000 : n > 40_000 && n < 70_000, `${how} ${n}`); assert.ok(late.length > 5 && late.every(m => m.why === 'many')); if (how === 'full disk') { tool(x, s, 'a.txt', 'goal'); cmd(s, () => x.put('data/f9.bin', 'goal')); assert.ok(s.restore(0).keep.some(k => k.path === 'data/f9.bin')); assert.equal(x.get('a.txt'), 'v0'); pages(1e6); }
    for (let i = 0; i < 3; i++) assert.deepEqual(s.look(), []); assert.deepEqual(s.missing(), []); assert.ok(stored(s) > 100_000); const f9 = x.get('data/f8.bin'); cmd(s, () => x.put('data/f8.bin', 'goal')); s.restore(0); assert.equal(x.get('data/f8.bin'), f9, how); s.close(); }
});
test('what he puts into the folder is read until the store has the size of a project, the rest stays named', t => {
  const x = place(t), s = x.saves({ maxBytes: 300_000, maxRan: 100_000 }), sizes = []; x.put('a.txt', 'v0'); s.save(0); for (let k = 0; k < 3; k++) { fill(x, 'd' + k, 20); for (let i = 0; i < 4; i++) s.look(); sizes.push(stored(s)); } assert.ok(sizes[1] > 250_000 && sizes[2] < 420_000, sizes.join()); assert.ok(s.missing().length > 10 && s.missing().every(m => m.why === 'many'));
});
test('a file tool touches a new file that a living command of the goal has made: it is work of the goal, also beside a link whose name begins it, and in a folder that is left out when a look knows it', t => {
  const x = place(t), s = x.saves({ maxFolderFiles: 3 }); x.put('far/x', 'x'); fs.symlinkSync(join(x.root, 'far'), join(x.root, 'data'), 'junction'); fill(x, 'tmp', 4); s.save(0); tool(x, s, 'tmp/try.js', 'goal'); s.before('job');
  for (const f of ['data_loader.py', 'plain.py', 'tmp/try.js']) { x.put(f, 'half work of the job'); tool(x, s, f, 'half work of the goal'); } s.after('job'); s.restore(0); assert.deepEqual(['data_loader.py', 'plain.py', 'tmp/try.js'].filter(f => x.has(f)), []);
});
test('a full disk while a command of the goal lives: a file tool that cannot keep the text it writes over does not run', t => {
  const x = place(t), s = x.saves(); x.put('a.txt', 'v0'); s.save(0); s.db.exec(`PRAGMA max_page_count=${s.db.prepare('PRAGMA page_count').get().page_count + 1}`); s.before('job'); x.put('a.txt', randomBytes(90_000)); assert.throws(() => s.touch('a.txt', false), { code: 'DISK' }); s.touch('new.txt', false);
});
test('his chat\'s file tool dies while it writes: the file is his', t => {
  const x = place(t); let s = x.saves(); x.put('a.txt', 'v0'); s.save(0); s.touch('a.txt', false, 'person'); x.put('a.txt', HOUR); s.db.close(); s = x.saves(); assert.deepEqual(s.look().map(c => c.who), ['person']); s.restore(0); assert.equal(x.get('a.txt'), HOUR);
});
test('commands made more than a version can hold: the biggest new files are left out and named, the next look reads them', t => {
  const x = place(t), s = x.saves({ maxBytes: 100_000, maxRan: 1 }); x.put('a.txt', 'v0'); s.save(0); for (const d of ['one', 'two', 'three']) cmd(s, () => { fill(x, d, 4); x.put(d + '/big.bin', randomBytes(30_000)); }); x.put('a.txt', HOUR); s.save(1); const late = s.missing(); assert.ok(['one', 'two', 'three'].every(d => late.some(m => m.path === d + '/big.bin')) && late.every(m => m.why === 'many'), JSON.stringify(late)); assert.equal(String(s.bytes(1, 'a.txt')), HOUR); assert.equal(s.bytes(1, 'one/f1.bin').length, 10_000);
});
// ---- after the fourth attack: .gitignore is not read, and what one look had no room for is read later ----
const RULES = 'node_modules/\ndist/\nlogs/\ndata/\nmine.txt\n', person = l => l.map(c => `${c.path} ${c.who} ${c.to?.[0] === '?' ? c.to.split(':')[0] : 'text'}`), over = (x, s, f, n) => { cmd(s, () => x.put(f, 'goal')); s.restore(n); return x.get(f); };
test('a goal writes .gitignore, by a tool or a command, and makes the first file in a folder that it names: what he puts there or changes there is saved, however quiet the moment', t => {
  for (const by of ['tool', 'command']) for (const again of [false, true]) { const x = place(t); let s = x.saves(); x.put('a.txt', 'v0'); s.save(0); const made = () => { x.put('logs/app.log', 'started'); x.put('data/cache.json', '{}'); };
    if (by === 'tool') { tool(x, s, '.gitignore', RULES); cmd(s, made); } else cmd(s, () => { x.put('.gitignore', RULES); made(); }); s.save(1); if (again) { s.close(); s = x.saves(); }
    const mine = ['data/customers.csv', 'logs/app.log', 'logs/diary.txt', 'mine.txt']; for (const f of mine) x.put(f, HOUR); assert.deepEqual(person(s.look()).sort(), mine.map(f => f + ' person text'), by); x.put('.gitignore', RULES + '.env.local\n'); s.look(); assert.deepEqual(mine.map(f => over(x, s, f, 1)), mine.map(() => HOUR), by); s.close(); }
});
test('a server of the goal lives while he makes a folder or renames one of his: what he wrote there is kept, the last text also when he never comes back to it', t => {
  for (const how of ['makes', 'renames', 'leaves']) { const x = place(t), s = x.saves(); x.put('a.txt', 'v0'); x.put('notes/n.txt', 'v0'); s.save(0); tool(x, s, '.gitignore', RULES); s.save(1); s.before('job'); if (how === 'renames') fs.renameSync(join(x.root, 'notes'), join(x.root, 'data')); else x.put('data/n.txt', how === 'leaves' ? HOUR : 'first line'); tool(x, s, 'a.txt', 'work'); s.after('job'); s.save(2);
    if (how !== 'leaves') { x.put('data/n.txt', HOUR); assert.deepEqual(person(s.look()), ['data/n.txt person text']); } assert.equal(over(x, s, 'data/n.txt', 2), HOUR, how); }
});
test('what a look had no room for is read when there is room, on a disk that was full too; a version of before its last change does not get it', async t => {
  const x = place(t), s = x.saves(), pages = n => s.db.exec(`PRAGMA max_page_count=${n}`); x.put('a.txt', 'v0'); s.save(0); pages(s.db.prepare('PRAGMA page_count').get().page_count + 1); x.put('logs/diary.txt', HOUR); x.put('logs/other.bin', randomBytes(90_000)); assert.deepEqual(person(s.look()), ['logs/diary.txt person ?many', 'logs/other.bin person ?many']);
  s.save(2); pages(1e6); assert.deepEqual(s.look(), []); assert.equal(String(s.bytes(2, 'logs/diary.txt')), HOUR, 'the version of that time has it'); assert.equal(over(x, s, 'logs/diary.txt', 2), HOUR);
  const y = place(t), q = y.saves({ maxRan: 30_000, maxFolderFiles: 5 }); y.put('vendor/z.txt', 'old'); fill(y, 'vendor', 7); q.save(0); await wait(); y.put('vendor/z.txt', HOUR); await wait(); q.save(1); for (let i = 5; i < 7; i++) y.rm(`vendor/f${i}.bin`); y.rm('vendor/f4.bin'); q.save(2); assert.equal(q.now.get('vendor/z.txt').hash.split(':')[0], '?many'); q.look(); assert.equal(over(y, q, 'vendor/z.txt', 2), HOUR); assert.deepEqual([q.bytes(0, 'vendor/z.txt'), String(q.bytes(1, 'vendor/z.txt'))], [null, HOUR]);
});
test('a full disk: a goal edits one file again and again, only the text of the person must be kept', t => {
  const x = place(t), s = x.saves(), room = n => s.db.exec(`PRAGMA max_page_count=${s.db.prepare('PRAGMA page_count').get().page_count + n}`); x.put('a.txt', 'v0'); s.save(0); room(1); for (let i = 0; i < 3; i++) tool(x, s, 'a.txt', randomBytes(60_000)); s.before('job'); x.put('a.txt', randomBytes(60_000)); assert.throws(() => s.touch('a.txt', false), { code: 'DISK' }, 'nor what came after the last edit while a command lives'); s.after('job'); cmd(s, () => x.put('a.txt', randomBytes(60_000))); assert.throws(() => s.touch('a.txt', false), { code: 'DISK' }, 'what a command left may be his'); room(1e6); s.restore(0); assert.equal(x.get('a.txt'), 'v0');
});
test('a source folder with more than 5,000 small files is saved with the limits that the app really has', t => {
  const x = place(t), s = x.saves({}); for (let i = 0; i < 5100; i++) x.put(`src/m${i % 51}/f${i}.js`, 'v0'); s.save(0); assert.deepEqual(s.missing(), []); cmd(s, () => x.put('src/m7/f7.js', 'goal')); s.save(-2); s.restore(0); assert.equal(x.get('src/m7/f7.js'), 'v0');
});
// ---- lines that no test had asked for ----
test('a key file that changed stands in no change text, not even by its name', t => {
  const x = place(t), s = x.saves(); x.put('.env', 'KEY=1'); x.put('a.txt', 'v0\n'); s.save(0); cmd(s, () => { x.put('.env', 'KEY=22'); x.put('a.txt', 'v1\n'); }); s.save(1); assert.ok(s.compare(0, 1).some(d => d.path === '.env')); assert.equal(s.diff(0, 1), '=== a.txt\n@@ line 1 @@\n-v0\n+v1');
});
test('the first save was rolled back: the folder still counts as one without a version', t => {
  const x = place(t); let bad = true; const s = x.saves({ maxFiles: 5, step: w => { if (bad && w === 'before commit' && s.based) throw Error('no'); } }); x.put('a.txt', 'v0'); assert.throws(() => s.save(0), /no/); bad = false; for (let i = 0; i < 9; i++) x.put('f' + i, 'x'); assert.throws(() => s.save(0), { code: 'TOO_MANY' });
});
test('a read-only file can be written over in the side folder of a check', t => {
  const x = place(t), s = x.saves(), side = join(dirname(x.root), 'side'); x.put('ro.txt', 'v0'); fs.chmodSync(join(x.root, 'ro.txt'), 0o444); s.save(0); s.lay(side, s.list(0)); assert.ok(fs.statSync(join(side, 'ro.txt')).mode & 0o200); fs.chmodSync(join(x.root, 'ro.txt'), 0o644);
});
test('killed while a file tool writes: the start after the next one knows nothing of it, what he saves then is his', t => {
  const x = place(t); let s = x.saves(); x.put('a.txt', 'v0'); s.save(0); s.touch('a.txt', false); x.put('a.txt', 'half'); s.db.close(); s = x.saves(); assert.deepEqual(s.look().map(c => c.who), ['command']); s.close(); x.put('a.txt', HOUR); s = x.saves(); assert.deepEqual(s.look().map(c => c.who), ['person']);
});
test('a file that a version holds is saved again above the limit of one version', t => {
  const x = place(t), s = x.saves({ maxBytes: 100_000, maxRan: 1 }), next = randomBytes(60_000); x.put('src.bin', randomBytes(60_000)); s.save(0); cmd(s, () => { x.put('new.bin', randomBytes(59_000)); x.put('src.bin', next); }); s.save(1); assert.ok(s.bytes(1, 'src.bin')?.equals(next)); assert.deepEqual(s.missing(), []);
});
test('a look reads a file again that a file tool still has open: that is no change after the version that comes next', t => {
  const x = place(t), s = x.saves(); x.put('a.txt', 'v0'); s.save(0); s.touch('a.txt', false); x.put('a.txt', 'goal'); s.look(); s.look(); s.save(1); s.touch('a.txt', true); tool(x, s, 'a.txt', 'goal again'); assert.deepEqual(s.plan(1).items.map(i => [i.path, i.maybe]), [['a.txt', false]]);
});
test('a folder that another window has: closing it here again is no error and takes nothing from the other', async t => {
  const x = place(t), first = x.saves(), s = openSaves(x.db, x.root, { reserve: 0 }); await assert.rejects(s.ready, { code: 'IN_USE' }); assert.equal(await s.close(), undefined); assert.deepEqual(first.look(), []);
});
