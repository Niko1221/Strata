// Saved versions of a project folder (server/agent/project-saves.mjs): exact bytes, whose change it was, locked files, full disk, kills.
import { test } from 'node:test'; import assert from 'node:assert/strict'; import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs'; import { tmpdir } from 'node:os'; import { dirname, join, relative, sep } from 'node:path'; import { DatabaseSync } from 'node:sqlite'; import { randomBytes } from 'node:crypto';
const MODULE = new URL('../server/agent/project-saves.mjs', import.meta.url).href;
const { Saves, kept, openSaves } = await import(MODULE);
const windows = process.platform === 'win32', off = { reserve: 0, patience: 200 };

/** Not rmSync: it leaves paths with umlauts, see project-saves.mjs. */
function wipe(p) { const s = fs.lstatSync(p, { throwIfNoEntry: false }); if (!s) return; if (s.isDirectory()) { for (const n of fs.readdirSync(p)) wipe(join(p, n)); fs.rmdirSync(p); } else fs.unlinkSync(p); }
function place(t) {
  const base = fs.mkdtempSync(join(tmpdir(), 'saves-')), root = join(base, 'project'), db = join(base, 'data', 'x.db'); fs.mkdirSync(root); const open = [];
  t.after(() => { for (const s of open) try { s.close(); } catch { /* closed */ } wipe(base); });
  const put = (p, b) => { fs.mkdirSync(dirname(join(root, p)), { recursive: true }); fs.writeFileSync(join(root, p), b); };
  return { base, root, db, put, get: p => fs.readFileSync(join(root, p), 'utf8'), has: p => fs.existsSync(join(root, p)), rm: p => wipe(join(root, p)), saves: (o = {}) => { const s = new Saves(db, root, { ...off, ...o }); open.push(s); return s; } };
}
/** Everything in a folder: path -> bytes, empty folders too. */
const tree = root => Object.fromEntries(fs.readdirSync(root, { recursive: true, withFileTypes: true }).flatMap(e => {
  const full = join(e.parentPath, e.name), p = relative(root, full).split(sep).join('/');
  return e.isFile() ? [[p, fs.readFileSync(full).toString('base64').slice(0, 400)]] : e.isDirectory() && !fs.readdirSync(full).length ? [[p + '/', '']] : [];
}).sort((a, b) => a[0] < b[0] ? -1 : 1));
/** Work of the agent through a shell command. */
const command = (s, work) => { s.before('c'); work(); return s.after('c'); };
/** Another program holds a file. Elsewhere an open file stops nobody: there it is only open. */
async function hold(path, share) {
  if (!windows) { const fd = fs.openSync(path, 'r'); return async () => fs.closeSync(fd); }
  const p = spawn('powershell', ['-NoProfile', '-Command', `$f=[IO.File]::Open('${path.replaceAll("'", "''")}','Open','Read','${share}'); [Console]::Out.WriteLine('held'); [void][Console]::In.ReadLine(); $f.Close()`], { stdio: ['pipe', 'pipe', 'inherit'] });
  await new Promise((ok, no) => { p.stdout.once('data', ok); p.once('exit', () => no(new Error('holder ended'))); });
  return () => new Promise(ok => { p.once('exit', ok); p.stdin.end('\n'); });
}

test('the start, the first and the latest three', () => {
  const list = (...a) => [...kept(...a)].sort((x, y) => x - y);
  assert.deepEqual(list([0, 1, 2, 3, 4, 5, 6, -1]), [-1, 0, 1, 4, 5, 6]); assert.deepEqual(list([0, 1, 2, 3, 4, 5, 6], [3]), [0, 1, 3, 4, 5, 6]);
});

test('every kept version comes back byte for byte: CRLF, BOM, UTF-16, umlauts, long paths, empty files and folders', t => {
  const x = place(t), long = Array(12).fill('ein-ziemlich-langer-ordner').join('/') + '/datei-ä.txt'; assert.ok(join(x.root, long).length > 320);
  x.put('crlf.txt', 'a\r\nb\r\n'); x.put('mixed.txt', 'a\r\nb\nc'); x.put('bom.ps1', '\ufeffWrite-Output "café"\r\n'); x.put('utf16.txt', Buffer.from('\ufeffä→', 'utf16le')); x.put('ünï/Größe 数.txt', 'ö'); x.put('u\u0308.txt', 'nfd'); x.put('\u00fc.txt', 'nfc');
  x.put(long, 'deep'); x.put('empty.txt', ''); x.put('bin.dat', Buffer.from(Array.from({ length: 250 }, (_, i) => (i * 7919) % 256))); fs.mkdirSync(join(x.root, 'logs')); x.put('gone/only.txt', 'x');
  // macOS APFS/HFS+ canonically normalizes NFD ("u\u0308.txt") and NFC ("\u00fc.txt") to one file.
  const nfdDistinct = fs.readdirSync(x.root).filter(n => n.normalize('NFC') === '\u00fc.txt').length === 2;
  const s = x.saves(), states = {}; s.save(0); states[0] = tree(x.root); assert.equal(Object.keys(states[0]).length, nfdDistinct ? 12 : 11);
  for (let n = 1; n <= 6; n++) {
    command(s, () => { x.put('crlf.txt', `v${n}\n`); x.put('bom.ps1', `v${n}`); x.put('logs/a.log', 'x'.repeat(n)); x.put(long, `deep ${n}`); if (n === 2) { x.rm('gone'); x.rm('ünï'); x.rm('u\u0308.txt'); } if (n === 3) x.put('neu/ä/b.txt', 'new'); });
    s.save(n); states[n] = tree(x.root);
  }
  assert.deepEqual(s.versions().map(v => v.n), [0, 1, 4, 5, 6]);
  for (const n of [1, 5, 0, 6, 4]) { const r = s.restore(n); assert.equal(r.ok, true); assert.deepEqual(r.keep, []); assert.deepEqual(tree(x.root), states[n], 'version ' + n); }
  assert.throws(() => { const b = new DatabaseSync(x.db, { timeout: 0 }); try { b.prepare('SELECT 1 FROM blob').get(); } finally { b.close(); } }, /locked/);   // one host per folder
});

test('a selected diff reads only the requested paths and keeps the usual order', t => {
  const x = place(t), s = x.saves();
  x.put('gone.txt', 'old'); x.put('src/数.txt', 'before'); x.put('same.txt', 'untouched'); x.put('other.txt', 'one'); s.save(0);
  command(s, () => { x.rm('gone.txt'); x.put('src/数.txt', 'after'); x.put('dist/a.txt', 'new'); x.put('other.txt', 'two'); }); s.save(1);
  // Observe the hashes read by the diff, without timing the machine.
  const read = new Set();
  s.db.function('watch', (path, hash) => { read.add(path); return hash; });
  s.db.exec('CREATE TEMP VIEW file AS SELECT n, path, watch(path, hash) AS hash, mode FROM main.file');
  const only = ['dist/a.txt', 'src/数.txt', 'missing', 'gone.txt', 'same.txt', 'gone.txt'];
  const text = s.diff(0, 1, only);
  assert.deepEqual(text.match(/^=== .+$/gm), ['=== gone.txt (deleted)', '=== src/数.txt', '=== dist/a.txt (new)']);
  assert.ok(!read.has('other.txt'));
  read.clear(); assert.equal(s.diff(0, 1, []), ''); assert.equal(read.size, 0);
  assert.match(s.diff(0, 1), /^=== other\.txt$/m);
});

test('going back can be undone, and undone again', t => {
  const x = place(t); x.put('a.txt', '1'); const s = x.saves(); s.save(0); command(s, () => { x.put('a.txt', '2'); x.put('b.txt', 'b'); }); const two = tree(x.root);
  s.restore(0); assert.deepEqual(Object.keys(tree(x.root)), ['a.txt']); s.restore(-1); assert.deepEqual(tree(x.root), two); s.restore(-1); assert.equal(x.get('a.txt'), '1');
});

test('README.md to Readme.md, a file that becomes a folder, a folder that becomes a file', t => {
  const x = place(t); x.put('Readme.md', 'read'); x.put('thing', 'file'); x.put('box/in.txt', 'in'); const s = x.saves(); s.save(0); const start = tree(x.root);
  command(s, () => { fs.renameSync(join(x.root, 'Readme.md'), join(x.root, 'README.md')); x.rm('thing'); x.put('thing/x.txt', 'x'); x.rm('box'); x.put('box', 'now a file'); }); const later = tree(x.root); s.save(1);
  s.restore(0); assert.deepEqual(tree(x.root), start); s.restore(1); assert.deepEqual(tree(x.root), later);
});

test('what the person typed is never undone: before, between, after and on top of the work of the agent', t => {
  const x = place(t); for (const f of ['before', 'between', 'after', 'ontop', 'agent', 'dead']) x.put(f + '.txt', 'start'); const s = x.saves(); s.save(0);
  x.put('before.txt', 'person'); x.put('mine.txt', 'person'); x.rm('dead.txt'); s.look();
  s.touch('agent.txt', false); x.put('agent.txt', 'agent'); assert.equal(s.touch('agent.txt', true).who, 'agent');
  assert.deepEqual(command(s, () => { x.put('between.txt', 'agent 1'); x.put('ontop.txt', 'agent'); x.put('made.txt', 'agent'); }).map(c => c.who), ['command', 'command', 'command']);
  x.put('between.txt', 'agent 1 + person'); x.put('ontop.txt', 'agent + person');
  command(s, () => x.put('between.txt', 'agent 2')); x.put('after.txt', 'person');
  const r = s.restore(0); assert.equal(r.ok, true);
  assert.deepEqual(['before', 'between', 'after', 'ontop', 'agent', 'mine'].map(f => x.get(f + '.txt')), ['person', 'agent 1 + person', 'person', 'agent + person', 'start', 'person']);
  assert.equal(x.has('made.txt'), false); assert.equal(x.has('dead.txt'), false);
  assert.deepEqual(s.plan(0).keep.map(k => `${k.path} ${k.why}`).sort(), ['after.txt yours', 'before.txt yours', 'between.txt yours', 'dead.txt yours', 'mine.txt yours', 'ontop.txt yours']);
  for (const f of ['before', 'agent']) s.bring({ n: 0, path: f + '.txt' }); assert.equal(x.get('before.txt'), 'start', 'one file of a version'); assert.equal(String(s.text(s.replaced().find(r => r.path === 'before.txt').id)), 'person', 'what stood there can come back');
});

test('a command that a crash cut off: its files are not taken for the work of the person', t => {
  const x = place(t); x.put('a.txt', '1'); x.put('later.txt', '1'); let s = x.saves(); s.save(0); s.before('c'); x.put('a.txt', '2'); s.close();
  x.put('later.txt', 'person'); const hour = Date.now() / 1000 + 3600; fs.utimesSync(join(x.root, 'later.txt'), hour, hour);   // edited an hour after the crash
  s = x.saves(); assert.deepEqual(s.look().map(c => c.path + ' ' + c.who), ['a.txt command', 'later.txt person']); x.put('b.txt', 'person'); assert.deepEqual(s.look().map(c => c.who), ['person']);
  s.close(); s = x.saves(); x.put('c.txt', 'person'); assert.deepEqual(s.look().map(c => c.who), ['person']);
  s.restore(0); assert.equal(x.get('a.txt'), '1'); assert.equal(x.get('b.txt'), 'person');
});

test('changes that the stamps hide: same size at once, and a time that was put back', t => {
  const x = place(t); x.put('quick.txt', 'aaaa'); x.put('back.txt', 'aaaa'); fs.utimesSync(join(x.root, 'back.txt'), 1700000000, 1700000000); const s = x.saves(); s.save(0);
  for (let i = 0; i < 40; i++) { x.put('quick.txt', i % 2 ? 'aaaa' : 'bbbb'); assert.equal(s.look().length, 1, 'round ' + i); }
  x.put('quick.txt', 'cccc'); s.look(); x.put('quick.txt', 'dddd'); const r = s.now.get('quick.txt'), st = fs.statSync(join(x.root, 'quick.txt')); r.mtime = st.mtimeMs; r.ctime = st.ctimeMs; assert.equal(s.look().length, 1, 'both writes in one clock tick');
  s.now.get('back.txt').young = 0; x.put('back.txt', 'cccc'); fs.utimesSync(join(x.root, 'back.txt'), 1700000000, 1700000000); assert.deepEqual(s.look().map(c => c.path), ['back.txt']);
});

test('files with keys are held in memory while the app works on something of its own: bytes and rights come back at each claim, nothing of them stands in the store', t => {
  const x = place(t), s = x.saves(), bytes = randomBytes(300); x.put('.env', bytes); x.put('.aws/credentials', 'aws'); x.put('id_rsa', 'mine'); if (!windows) fs.chmodSync(join(x.root, '.env'), 0o640); s.save(0); s.holdSecrets('a'); command(s, () => { x.rm('.aws'); x.rm('.env'); x.put('.env', 'test'); }); s.holdSecrets('a');
  s.save(-2); assert.deepEqual([fs.readFileSync(join(x.root, '.env')), x.get('.aws/credentials'), fs.readdirSync(x.root).sort()], [bytes, 'aws', ['.aws', '.env', 'id_rsa']]); if (!windows) assert.equal(fs.statSync(join(x.root, '.env')).mode & 0o777, 0o640);
  assert.deepEqual([s.look(), s.look(true), s.compare(0), s.compare(0, -2)], [[], [], [], []], 'also in the claimed version'); s.save(1); assert.equal(fs.readFileSync(x.db).includes(bytes.subarray(0, 40)), false); s.holdSecrets(null); command(s, () => x.put('.env', 'later')); s.save(-2); assert.equal(x.get('.env'), 'later', 'a goal of the person');
  const spoil = () => command(s, () => { x.put('.env', 'test'); x.put('id_rsa', 'test'); }); s.holdSecrets('b'); spoil(); s.save(-2); assert.deepEqual([x.get('.env'), x.get('id_rsa')], ['later', 'mine']); x.put('.env', 'of the person'); x.rm('id_rsa'); s.holdSecrets('b'); command(s, () => x.put('.env', 'test')); s.save(-2); assert.deepEqual([x.get('.env'), x.has('id_rsa')], ['of the person', false], 'the look began again, and he changed them before');
  x.put('new.key', 'new of the person'); s.look(); x.put('.env', 'newer of the person'); s.look(); command(s, () => { x.put('.env', 'test'); x.put('new.key', 'test'); }); command(s, () => x.put('.env', 'test 2')); s.save(-2); assert.deepEqual([x.get('.env'), x.get('new.key')], ['newer of the person', 'new of the person'], 'he saved them while the look went on, and commands came behind it');
});
test('what is held of files with keys has limits; a linked folder is never written through; a file that cannot be written leaves nothing of ours behind', async t => {
  const x = place(t), s = x.saves(), away = place(t), part = i => 'k'.repeat(9e5) + i, all = Array.from({ length: 6 }, (_, i) => `${i}.key`); all.forEach((f, i) => x.put(f, part(i))); s.save(0); s.holdSecrets('a'); command(s, () => all.forEach(f => x.put(f, 'test'))); s.save(-2); assert.equal(all.filter((f, i) => x.get(f) === part(i)).length, 5, 'five megabytes for all together');
  x.put('conf/api.key', 'mine'); away.put('api.key', 'of another project'); s.save(1); s.holdSecrets('b'); command(s, () => { x.rm('conf'); fs.symlinkSync(away.root, join(x.root, 'conf'), 'junction'); }); s.save(-2); assert.equal(away.get('api.key'), 'of another project'); fs.unlinkSync(join(x.root, 'conf'));
  x.put('.env', 'mine'); s.look(); s.holdSecrets('c'); s.patience = 50; let free = () => {}; command(s, () => { if (windows) x.put('.env', 'test'); else { x.rm('.env'); x.put('.env/a.txt', 'a'); } }); if (windows) free = await hold(join(x.root, '.env'), 'None'); s.save(-2); assert.deepEqual(fs.readdirSync(x.root).filter(f => f.startsWith('.strata')), []); await free(); if (windows) { s.save(-2); assert.equal(x.get('.env'), 'mine', 'the next claim tries it again'); }
});
test('files that are not saved are never written and never removed: big, secret, and locked at the start', async t => {
  const x = place(t); x.put('big.bin', 'x'.repeat(2000)); x.put('.env', 'KEY=1'); x.put('.env.example', 'KEY='); x.put('held.db', 'data'); const free = await hold(join(x.root, 'held.db'), 'None');
  const s = x.saves({ maxFile: 1000 }), saved = (s.save(0), s.missing()); await free(); assert.deepEqual(saved.sort((a, b) => a.path < b.path ? -1 : 1), [{ path: '.env', why: 'secret' }, { path: 'big.bin', why: 'big' }, ...(windows ? [{ path: 'held.db', why: 'locked' }] : [])]);
  command(s, () => { x.put('big.bin', 'small now'); x.put('.env', 'KEY=2'); x.put('.env.example', 'KEY=9'); x.put('held.db', 'agent'); });
  const r = s.restore(0); assert.equal(r.ok, true); assert.equal(x.get('big.bin'), 'small now'); assert.equal(x.get('.env'), 'KEY=2'); assert.equal(x.get('held.db'), 'data'); assert.equal(x.get('.env.example'), 'KEY=');
  assert.deepEqual(r.keep.map(k => k.path).sort(), ['.env', 'big.bin']);   // held.db could be read before the command, so version 0 has its bytes after all
  s.close(); assert.equal(fs.readFileSync(x.db).includes('KEY=1'), false);
});

test('left out: dependencies always, build folders never; links are not followed', t => {
  const x = place(t); x.put('node_modules/a/i.js', 'x'); x.put('build/tool.js', 'mine'); x.put('dist/out.js', 'x'); x.put('.gitignore', '# made\r\n/dist/\r\n'); x.put('src/a.js', '1');
  const other = join(x.base, 'other'); fs.mkdirSync(other); fs.writeFileSync(join(other, 'a.js'), 'other');
  fs.symlinkSync(other, join(x.root, 'link'), 'junction'); const s = x.saves(); assert.equal(s.save(0).files, 4);
  command(s, () => { x.rm('src'); fs.symlinkSync(other, join(x.root, 'src'), 'junction'); }); const r = s.restore(0);
  assert.equal(fs.readFileSync(join(other, 'a.js'), 'utf8'), 'other'); assert.deepEqual(r.keep, [{ path: 'src/a.js', why: 'link' }]); x.rm('src'); x.rm('link');
});

test('a held file: nothing is written, it is named, and later it works', { skip: windows ? false : 'only Windows can hold a file so that nobody else opens it' }, async t => {
  for (const share of ['None', 'Read', 'ReadWrite']) {
    const x = place(t); x.put('a.txt', '1'); x.put('b.txt', '1'); const s = x.saves(); s.save(0); command(s, () => { x.put('a.txt', '2'); x.put('b.txt', '2'); });
    s.now.get('b.txt').young = 0; const free = await hold(join(x.root, 'b.txt'), share), r = s.restore(0);
    assert.deepEqual([r.ok, r.code, r.locked], [false, 'LOCKED', ['b.txt']], share); assert.equal(x.get('a.txt'), '2'); await free();
    assert.equal(s.restore(0).ok, true); assert.equal(x.get('a.txt') + x.get('b.txt'), '11'); s.close();
  }
});

test('read-only files and files open in a program that allows deleting are replaced', async t => {
  const x = place(t); x.put('ro.txt', '1'); x.put('open.txt', '1'); const s = x.saves(); s.save(0);
  command(s, () => { x.put('ro.txt', '2'); x.put('open.txt', '2'); x.put('new-ro.txt', '2'); for (const f of ['ro.txt', 'new-ro.txt']) fs.chmodSync(join(x.root, f), 0o444); });
  const free = await hold(join(x.root, 'open.txt'), 'ReadWrite, Delete'), r = s.restore(0); await free();
  assert.equal(r.ok, true); assert.deepEqual(Object.keys(tree(x.root)), ['open.txt', 'ro.txt']); assert.equal(x.get('ro.txt') + x.get('open.txt'), '11'); assert.equal(fs.statSync(join(x.root, 'ro.txt')).mode & 0o200, 0);
});

test('a disk that is nearly full: said before anything is written, and a full store undoes itself', t => {
  const x = place(t); x.put('a.txt', '1'); x.put('b.txt', '1'); let s = x.saves(); s.save(0); command(s, () => x.put('a.txt', '2'));
  s.reserve = 1e15; assert.throws(() => s.save(1), e => e.code === 'DISK' && e.data.need > e.data.free); assert.throws(() => s.restore(0), { code: 'DISK' }); assert.equal(x.get('a.txt'), '2'); s.reserve = 0;
  const pages = s.db.prepare('PRAGMA page_count').get().page_count; s.db.exec(`PRAGMA max_page_count=${pages}`); command(s, () => x.put('big.txt', randomBytes(400_000)));
  assert.throws(() => s.save(1), { code: 'DISK' }); assert.deepEqual(s.versions().map(v => v.n), [0]); s.db.exec('PRAGMA max_page_count=1000000'); s.save(1); assert.deepEqual(s.versions().map(v => v.n), [0, 1]);
  s.close(); s = x.saves(); s.restore(0); assert.deepEqual(Object.keys(tree(x.root)), ['a.txt', 'b.txt']);
});

test('no room while a file is written: the restore stays open and is finished later', t => {
  const x = place(t); x.put('a.txt', '1'); x.put('b.txt', '1'); let hit = false;
  const s = x.saves({ step: n => { if (n === 'written, not renamed' && !hit) { hit = true; throw Object.assign(new Error('full'), { code: 'ENOSPC' }); } } }); s.save(0);
  command(s, () => { x.put('a.txt', '2'); x.put('b.txt', '2'); }); const r = s.restore(0); assert.deepEqual([r.ok, r.locked], [false, ['a.txt']]); assert.equal(x.get('a.txt') + x.get('b.txt'), '21'); assert.equal(fs.readdirSync(x.root).length, 2);
  assert.deepEqual(s.resume().done, ['b.txt', 'a.txt']); assert.equal(x.get('a.txt'), '1'); assert.equal(s.resume(), null);
});

test('a folder that is gone is an error, not a project without files', t => {
  const x = place(t); x.put('a.txt', '1'); const s = x.saves(); s.save(0); fs.renameSync(x.root, x.root + '2'); assert.throws(() => s.look(), { code: 'FOLDER' }); fs.renameSync(x.root + '2', x.root); assert.deepEqual(s.look(), []);
});

test('too many files or bytes are refused, with the folders that hold them', t => {
  const x = place(t); x.put('a.txt', '1'); for (let i = 0; i < 9; i++) x.put(`data/${i}`, 'x'.repeat(100));
  let s = x.saves({ maxFiles: 5 }); assert.throws(() => s.save(0), e => e.code === 'TOO_MANY' && e.data.folders[0] === 'data'); s.close();
  s = x.saves({ maxBytes: 500 }); assert.throws(() => s.save(0), e => e.code === 'TOO_BIG' && e.data.bytes === 901 && e.data.folders[0] === 'data');
});

test('damage: a bad copy stops the restore before the first move, a bad store is set aside', t => {
  const x = place(t); x.put('a.txt', '1'); x.put('b.txt', '1b'); let s = x.saves(); s.save(0); command(s, () => { x.put('a.txt', '2'); x.put('b.txt', '2'); });
  s.db.prepare("UPDATE blob SET bytes=x'00', packed=0 WHERE length(bytes)=2").run(); assert.throws(() => s.restore(0), { code: 'DAMAGED' }); assert.equal(x.get('a.txt') + x.get('b.txt'), '22'); s.close();
  fs.writeFileSync(x.db, 'this is not a database, it is something else'.repeat(200)); s = x.saves(); assert.ok(fs.existsSync(s.setAside)); assert.deepEqual(s.versions(), []); assert.equal(s.save(0).files, 2);
});

test('120 random steps of an agent: every kept version still comes back', t => {
  const x = place(t), s = x.saves(), states = new Map(); let seed = 11, n = 0; const rnd = k => ((seed = Math.imul(seed, 1103515245) + 12345 & 0x7fffffff) >> 16) % k, name = () => ['a', 'b/c', 'b/d', 'e/f/g', 'e/f', 'E', 'ä', 'b'][rnd(8)];
  s.save(0); states.set(0, tree(x.root)); let back = 0;
  for (let i = 0; i < 120; i++) {
    command(s, () => { for (let k = rnd(4); k >= 0; k--) { const p = name(); try { if (rnd(3)) x.put(p, 'v'.repeat(rnd(5)) + i); else x.rm(p); } catch { /* a file is in the way */ } } });
    if (!rnd(4)) { s.save(++n); states.set(n, tree(x.root)); }
    if (!rnd(6)) { const v = s.versions().map(v => v.n).filter(v => v >= 0), k = v[rnd(v.length)], r = s.restore(k); back++; assert.equal(r.ok, true); assert.deepEqual(r.keep, []); assert.deepEqual(tree(x.root), states.get(k), `step ${i}, version ${k}`); }
  }
  assert.ok(n > 15 && back > 10, `${n} saves, ${back} restores`);
});

test('the person and the agent work at random: going back gives the version, but never less than the last edit of the person', t => {
  const x = place(t), s = x.saves(), names = Array.from({ length: 9 }, (_, i) => `${i % 3 ? 'd' + i % 3 + '/' : ''}ü${i}.txt`), at = new Map(), typed = new Map(); let seed = 5, n = 0, clock = 0, checked = 0;
  const rnd = k => ((seed = Math.imul(seed, 1103515245) + 12345 & 0x7fffffff) >> 16) % k, has = p => x.has(p) ? x.get(p) : null, work = who => { for (let k = rnd(3); k >= 0; k--) { const p = names[rnd(9)], old = has(p), b = rnd(4) ? `${who} ${rnd(6)}` : null; if (b === null) x.rm(p); else x.put(p, b); if (who === 'person' && old !== b) typed.set(p, { clock: ++clock, b }); } };
  const save = () => { s.save(n); at.set(n++, { clock, files: new Map(names.map(p => [p, has(p)])) }); }; save();
  for (let i = 0; i < 90; i++) {
    const before = new Map(names.map(p => [p, has(p)])), was = new Map(typed); if (rnd(2)) { work('person'); for (const [p, v] of typed) if (was.get(p) !== v) { if (before.get(p) === has(p)) { if (was.has(p)) typed.set(p, was.get(p)); else typed.delete(p); } else v.b = has(p); } }
    s.before('c'); work('agent'); s.after('c'); if (!rnd(4)) save();
    if (!rnd(5)) { const v = s.versions().map(v => v.n).filter(v => v >= 0), k = v[rnd(v.length)], want = at.get(k); assert.equal(s.restore(k).ok, true); for (const p of names) { const mine = typed.get(p), good = mine && mine.clock > want.clock ? mine.b : want.files.get(p); assert.equal(has(p), good, `step ${i}, version ${k}, ${p}`); checked++; } }
  }
  assert.ok(checked > 80, String(checked));
});

test('one host per folder, and never under a running command', t => {
  const x = place(t); x.put('a.txt', '1'); const s = x.saves(); s.save(0); assert.throws(() => x.saves(), { code: 'IN_USE' }); s.before('c'); assert.throws(() => s.restore(0), { code: 'BUSY' }); s.after('c'); assert.equal(s.restore(0).ok, true);
});

/** One life: save, a command, go back. Its text also runs as a process of its own, which is really killed at one step. */
function life(db, root, step) {
  const s = new Saves(db, root, { reserve: 0, patience: 200, step }), worked = join(dirname(root), 'worked');
  if (!s.versions().length) s.save(0);
  if (!fs.existsSync(worked)) { s.before('c'); for (const f of ['a', 'b', 'sub/c']) fs.writeFileSync(join(root, f + '.txt'), 'agent'); fs.chmodSync(join(root, 'b.txt'), 0o444); if (fs.existsSync(join(root, 'del.txt'))) fs.unlinkSync(join(root, 'del.txt')); fs.mkdirSync(join(root, 'new'), { recursive: true }); fs.writeFileSync(join(root, 'new', 'n.txt'), 'agent'); fs.writeFileSync(worked, ''); s.after('c'); }
  s.look(); if (s.compare(0).length) { const r = s.restore(0); if (!r.ok) throw new Error(JSON.stringify(r)); }
  s.close();
}
test('killed at every step of saving and going back, every fourth twice: the end is always the same', t => {
  const text = `const { Saves } = await import(${JSON.stringify(MODULE)}); import fs from 'node:fs'; import { dirname, join } from 'node:path'; ${life}; let hits = 0; const [db, root, at] = process.argv.slice(1); life(db, root, name => { if (++hits === Number(at)) { process.stderr.write(name); process.kill(process.pid, 'SIGKILL'); } });`;
  const killed = (x, at) => spawnSync(process.execPath, ['--no-warnings', '--input-type=module', '-e', text, x.db, x.root, String(at)], { encoding: 'utf8' });
  const make = () => { const x = place(t); for (const f of ['a', 'b', 'sub/c', 'del', 'person']) x.put(f + '.txt', 'start'); return x; };
  const first = make(), want = tree(first.root), names = new Set(); let total = 0; life(first.db, first.root, () => { total++; }); assert.deepEqual(tree(first.root), want);
  for (let at = 1; at <= total; at++) {
    const x = make(), a = killed(x, at); assert.notEqual(a.status, 0); names.add(a.stderr); if (at % 4 === 1) killed(x, 1 + at % 5); life(x.db, x.root, () => {}); assert.deepEqual(tree(x.root), want, `killed at ${at}: ${a.stderr}`);
    const s = x.saves(); assert.equal(s.restore(-1).ok, true); assert.equal(x.get('a.txt'), 'agent', `undo after ${at} ${a.stderr}`); s.close();
  }
  // Only Windows refuses to replace a read-only file, so only there the old one has to step aside first.
  for (const n of ['written, not renamed', ...(windows ? ['old one aside'] : []), 'before commit', 'after commit', 'moved a.txt']) assert.ok(names.has(n), n); t.diagnostic(`${total} places`);
});

test('an edit of the person after the kill, before the rest is done, stays', t => {
  const x = place(t); for (const f of ['a', 'b']) x.put(f + '.txt', '1'); let s = x.saves({ step: n => { if (n === 'moved a.txt') throw new Error('stop'); } }); s.save(0); command(s, () => { x.put('a.txt', '2'); x.put('b.txt', '2'); });
  assert.throws(() => s.restore(0), /stop/); s.close(); x.put('b.txt', 'person'); s = x.saves(); assert.deepEqual(s.resumed.keep, [{ path: 'b.txt', why: 'changed meanwhile' }]); assert.equal(x.get('a.txt') + x.get('b.txt'), '1person');
});

test('the worker: same answers, errors with their code, and the host stays free', async t => {
  const x = place(t); for (let i = 0; i < 400; i++) x.put(`d${i % 20}/f${i}.txt`, `line ${i}\n`.repeat(400)); const s = openSaves(x.db, x.root, off); assert.deepEqual(await s.ready, { setAside: undefined });
  let worst = 0, last = performance.now(); const tick = setInterval(() => { const n = performance.now(); worst = Math.max(worst, n - last); last = n; }, 5); const [a, b] = await Promise.all([s.save(0), s.look()]); clearInterval(tick);
  assert.equal(a.files, 400); assert.deepEqual(b, []); assert.ok(worst < 400, `host stood still for ${worst} ms`); await assert.rejects(s.restore(7), { code: 'NO_VERSION' });
  assert.equal(Buffer.from(await s.bytes(0, 'd1/f1.txt')).toString().split('\n').length, 401); await s.close(); await assert.rejects(s.look(), { code: 'CLOSED' });
});

test('rights of files: what a goal deleted or made anew comes back with them, nobody gets more, a text that is brought back too', { skip: windows ? 'Windows has no such rights' : false }, t => {
  const x = place(t), was = { 'private.txt': 0o600, tool: 0o755, 'run.sh': 0o700, 'new.txt': 0o600, 'again.sh': 0o755, 'kept.txt': 0o640, 'later.txt': 0o644, 'plain.txt': 0o644 }, mode = f => fs.statSync(join(x.root, f)).mode & 0o777, modes = () => Object.fromEntries(Object.keys(was).map(f => [f, mode(f)]));
  for (const [f, m] of Object.entries(was)) { x.put(f, '#!v0'); fs.chmodSync(join(x.root, f), m); } let s = x.saves(); s.save(0); fs.chmodSync(join(x.root, 'later.txt'), 0o600); was['later.txt'] = 0o600; s.look();      // he closes a file after it was saved
  const spoil = () => command(s, () => { for (const f of Object.keys(was)) if (f !== 'kept.txt') x.rm(f); for (const f of ['new.txt', 'again.sh', 'kept.txt']) x.put(f, 'goal'); for (const f of ['new.txt', 'again.sh']) fs.chmodSync(join(x.root, f), 0o644); });
  spoil(); assert.equal(s.restore(0).ok, true); assert.deepEqual(modes(), was); s.restore(-1); assert.deepEqual([mode('new.txt'), x.has('private.txt')], [0o600, false], 'the undo gives nobody more'); s.restore(-1); assert.deepEqual(modes(), was);
  spoil(); s.close(); s = x.saves(); assert.equal(s.bring({ n: 0, path: 'private.txt' }).ok, true); assert.equal(mode('private.txt'), 0o600); x.put('mine.txt', 'typed'); fs.chmodSync(join(x.root, 'mine.txt'), 0o600); s.look(); command(s, () => x.rm('mine.txt')); s.restore(0); assert.deepEqual([x.get('mine.txt'), mode('mine.txt'), modes()], ['typed', 0o600, was]);
  const side = join(x.base, 'side'); s.lay(side, s.list(0)); assert.deepEqual([fs.statSync(join(side, 'tool')).mode & 0o777, fs.statSync(join(side, 'private.txt')).mode & 0o777], [0o755, 0o600], 'a check that is a program starts there too');
});

test('a read-only file that a goal deleted comes back read-only; a store of before the rights were kept goes on', t => {
  const x = place(t); for (const f of ['ro.txt', 'b.txt']) x.put(f, 'v0'); fs.chmodSync(join(x.root, 'ro.txt'), 0o444); let s = x.saves(); s.save(0); const writes = f => (fs.statSync(join(x.root, f)).mode & 0o200) > 0, gone = () => command(s, () => { fs.chmodSync(join(x.root, 'ro.txt'), 0o666); x.rm('ro.txt'); x.rm('b.txt'); });
  gone(); s.restore(0); assert.deepEqual([x.get('ro.txt'), writes('ro.txt'), writes('b.txt')], ['v0', false, true]); s.close();
  const db = new DatabaseSync(x.db); for (const table of ['now', 'file']) db.exec(`ALTER TABLE ${table} DROP COLUMN mode`); db.close(); s = x.saves(); gone(); s.restore(0); assert.deepEqual([x.get('ro.txt'), x.get('b.txt')], ['v0', 'v0']); s.save(1); if (!writes('ro.txt')) fs.chmodSync(join(x.root, 'ro.txt'), 0o666);
});
