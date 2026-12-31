// Files whose path has a letter outside ASCII are really deleted (server/safe-rm.mjs): in the host, its workers and tool servers, and in the Harness.
import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync, spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { syncBuiltinESMExports } from 'node:module';
import fs, { chmodSync, existsSync, linkSync, lstatSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, rmdirSync, symlinkSync, unlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import '../server/safe-rm.mjs';
import { HarnessProcess, resolveHarness } from '../server/agent/harness-runtime.mjs';
import { buildProfile } from '../server/agent/profile.mjs';
import { createTimeSkip } from '../server/timeskip.mjs';
import { createForkTimeskip } from '../server/timeskip-fork.mjs';

const windows = process.platform === 'win32' ? false : 'the fault is in Node for Windows';
const server = fileURLToPath(new URL('../server/', import.meta.url));
// Not rmSync: the test must be able to clean up while the repair is out.
const wipe = path => { try { return rmdirSync(path); } catch (e) { if (e.code !== 'ENOTEMPTY') return unlinkSync(path); } for (const n of readdirSync(path)) wipe(join(path, n)); rmdirSync(path); };
const scratch = t => { const dir = mkdtempSync(join(tmpdir(), 'strata-names-')); t.after(() => { try { wipe(dir); } catch { /* best effort */ } }); return dir; };
const put = (file, text = 'x') => { mkdirSync(dirname(file), { recursive: true }); writeFileSync(file, text); return file; };
/** The path with the name of its volume in place of the drive letter. */
const byVolume = path => /\\\\\?\\Volume\{[^}]+\}\\/.exec(execFileSync('mountvol', [path.slice(0, 2), '/L'], { encoding: 'utf8', windowsHide: true }))[0] + path.slice(3);
const readOnly = path => !(lstatSync(path).mode & 0o200);
/** Another program works in the folder. Returns the function that ends it. */
const workIn = async (t, dir) => {
  const child = spawn(process.execPath, ['-e', "setTimeout(() => {}, 60000); console.log('in')"], { cwd: dir, stdio: ['ignore', 'pipe', 'ignore'], windowsHide: true });
  const gone = new Promise(r => child.once('exit', r)), end = () => { child.kill(); return gone; };
  t.after(end);
  await new Promise(r => child.stdout.once('data', r));
  return end;
};

test('rmSync deletes a file and a folder with umlauts or Chinese letters, by path, URL and Buffer', t => {
  const dir = scratch(t);
  for (const name of ['größe', '数据', 'plain']) {
    rmSync(put(join(dir, name + '.txt')));
    rmSync(pathToFileURL(put(join(dir, name + '2.txt'))));
    rmSync(Buffer.from(put(join(dir, name + '3.txt'))));
    put(join(dir, name, 'Übung', 'ä.txt'));
    rmSync(join(dir, name), { recursive: true, force: true });
  }
  assert.deepEqual(readdirSync(dir), []);
});

test('the neighbour whose name is the same bytes in the old code page stays', { skip: windows }, t => {
  const dir = scratch(t);
  put(join(dir, 'Jörg', 'a.txt')); put(join(dir, 'JÃ¶rg', 'own.txt'));
  rmSync(join(dir, 'Jörg'), { recursive: true, force: true });
  assert.deepEqual(readdirSync(dir), ['JÃ¶rg']);
});

test('a junction is removed, what it points to stays, also when its target is written with the name of the volume', { skip: windows }, t => {
  const dir = scratch(t), own = put(join(dir, 'Ziel ü', 'own.txt')), target = dirname(own);
  // lstat calls such a link a plain folder.
  for (const to of [target, byVolume(target)]) {
    const folder = join(dir, 'Ordner ü'), link = join(dir, 'Link ü');
    mkdirSync(join(folder, 'tief'), { recursive: true });
    for (const at of [join(folder, 'link'), join(folder, 'tief', 'link'), link]) { symlinkSync(to, at, 'junction'); assert.equal(existsSync(join(at, 'own.txt')), true, 'the link works'); }
    rmSync(folder, { recursive: true, force: true });
    assert.deepEqual([readdirSync(dir).sort(), existsSync(own)], [['Link ü', 'Ziel ü'], true], to);
    rmSync(link + '\\', { recursive: true, force: true });
    assert.deepEqual([readdirSync(dir), existsSync(own)], [['Ziel ü'], true], to);
  }
});

test('a junction that leads nowhere goes too, alone and with its folder: the target was deleted, the mounted drive was taken out', { skip: windows }, t => {
  const dir = scratch(t), folder = join(dir, 'Ordner ü');
  // lstat says ENOENT for the first and ELOOP for the second.
  for (const to of [byVolume(join(dir, 'weg')), '\\\\?\\Volume{00000000-1111-2222-3333-444444444444}\\']) {
    put(join(folder, 'a.txt'));
    for (const at of [join(folder, 'link'), join(dir, 'Link ü')]) { symlinkSync(to, at, 'junction'); rmSync(dirname(at) === dir ? at : folder, { recursive: true }); }
    assert.deepEqual(readdirSync(dir), [], to);
  }
});

test('a link that cannot be removed is not read: what it points to stays', { skip: windows }, t => {
  const dir = scratch(t), own = put(join(dir, 'Ziel ü', 'own.txt')), link = join(dir, 'Ordner ü', 'link'), rmdir = fs.rmdirSync;
  mkdirSync(dirname(link)); symlinkSync(byVolume(dirname(own)), link, 'junction');
  t.mock.method(fs, 'rmdirSync', path => { if (path === link) throw Object.assign(new Error('in use'), { code: 'EBUSY' }); rmdir(path); });
  assert.throws(() => rmSync(dirname(link), { recursive: true, force: true }), { code: 'EPERM' });
  assert.equal(existsSync(own), true);
});

test('what somebody else deletes at the same moment is no error', { skip: windows }, t => {
  const dir = scratch(t), folder = join(dir, 'Übung');
  put(join(folder, 'a.txt')); put(join(folder, 'b', 'c.txt'));
  const unlink = fs.unlinkSync, rmdir = fs.rmdirSync;   // each entry is gone already when its turn comes
  t.mock.method(fs, 'unlinkSync', path => { unlink(path); unlink(path); });
  t.mock.method(fs, 'rmdirSync', path => { rmdir(path); rmdir(path); });
  rmSync(folder, { recursive: true });
  t.mock.restoreAll();
  assert.deepEqual(readdirSync(dir), []);
});

test('what rmSync refuses is the same for a plain name and for one with an umlaut, and nothing is deleted then', t => {
  const dir = scratch(t), said = (path, options) => { try { rmSync(path, options); return 'returns'; } catch (e) { return e.code; } };
  const cases = [
    ['missing', undefined, 'ENOENT'], ['missing', { recursive: true }, 'ENOENT'], ['missing', { force: true }, 'returns'],
    ['folder', undefined, 'ERR_FS_EISDIR'], ['folder', { force: true }, 'ERR_FS_EISDIR'],
    ...windows ? [] : [['link', undefined, 'ERR_FS_EISDIR'], ['link', { force: true }, 'ERR_FS_EISDIR']],
    ['file', null, 'ERR_INVALID_ARG_TYPE'], ['file', { force: 'yes' }, 'ERR_INVALID_ARG_TYPE'], ['file', { recursive: 1 }, 'ERR_INVALID_ARG_TYPE'], ['file', { maxRetries: -1 }, 'ERR_OUT_OF_RANGE'],
  ];
  for (const place of ['plain', 'Größe']) {
    put(join(dir, place, 'folder', 'a.txt')); put(join(dir, place, 'file'));
    if (!windows) symlinkSync(join(dir, place, 'folder'), join(dir, place, 'link'), 'junction');
    for (const [name, options, code] of cases) assert.equal(said(join(dir, place, name), options), code, `${place}/${name} ${JSON.stringify(options)}`);
    assert.deepEqual(readdirSync(join(dir, place), { recursive: true }).sort(), ['file', 'folder', join('folder', 'a.txt'), ...windows ? [] : ['link', join('link', 'a.txt')]]);
  }
});

test('a folder in use: the caller is told at once, as with a plain name, and the host never stands still for it', { skip: windows }, async t => {
  const dir = scratch(t);
  for (const name of ['plain', 'offen ü']) {
    const folder = dirname(put(join(dir, name, 'a.txt'))), end = await workIn(t, folder), wait = t.mock.method(Atomics, 'wait'), start = Date.now();
    assert.throws(() => rmSync(folder, { recursive: true, force: true, maxRetries: 5, retryDelay: 1000 }), { code: 'EPERM' }, name);
    assert.ok(wait.mock.callCount() === 0 && Date.now() - start < 5000, name);
    wait.mock.restore();
    await end();
    rmSync(folder, { recursive: true, force: true });
    assert.equal(existsSync(folder), false, name);
  }
});

test('Stop of a trial whose folder another program still holds: the host goes on, and the folder goes when it is free', { skip: windows }, async t => {
  const dir = join(scratch(t), 'Jörg', 'ts'), id = 'abcdef0123456789', folder = dirname(put(join(dir, id, 'copy', 'a.txt'))), end = await workIn(t, folder);
  const waits = t.mock.method(Atomics, 'wait');
  let beats = 0; const beat = setInterval(() => beats++, 20);
  const stopped = createTimeSkip({ repoRoot: dir, python: 'none', env: { ...process.env, STRATA_TIMESKIP_DIR: dir } }).stop(id);
  await new Promise(r => setTimeout(r, 600));
  assert.equal(existsSync(folder), true, 'it was held');
  await end();
  assert.equal(await stopped, true);
  clearInterval(beat);
  assert.deepEqual([existsSync(join(dir, id)), waits.mock.callCount()], [false, 0]);
  assert.ok(beats > 5, String(beats));
});

test('Stop of a trial whose folder stays held: it is not listed as interrupted, and a later start of the app deletes the copy', { skip: windows }, async t => {
  const dir = join(scratch(t), 'Jörg', 'ts'), id = 'abcdef0123456789', folder = dirname(put(join(dir, id, 'copy', 'a.txt'))), end = await workIn(t, folder);
  put(join(dir, id, 'run.json'), JSON.stringify({ id, state: 'generating', workspace: dir, prompt: 'x' }));
  const start = () => createTimeSkip({ repoRoot: dir, python: 'none', env: { ...process.env, STRATA_TIMESKIP_DIR: dir } });
  const app = start();
  assert.deepEqual(app.list().map(r => r.phase), ['interrupted'], 'a run that nobody stopped is listed');
  assert.equal(await app.stop(id), true);
  for (const at of [app, start()]) assert.deepEqual([existsSync(folder), at.list(), at.status(id).phase], [true, [], 'cancelled']);
  await end();
  assert.deepEqual([start().list(), readdirSync(dir)], [[], []]);
});

test('every entry file and worker of the host that can reach rmSync loads safe-rm.mjs before anything else', () => {
  const files = readdirSync(server, { recursive: true }).filter(f => f.endsWith('.mjs')).map(f => join(server, f));
  const entries = files.filter(f => { const text = readFileSync(f, 'utf8'); return text.startsWith('#!') || /\bparentPort\b/.test(text); });
  assert.ok(entries.length >= 5, 'the entry files were found');
  const reach = (file, seen = new Set()) => {
    if (seen.has(file) || !existsSync(file)) return seen;
    seen.add(file);
    for (const [, to] of readFileSync(file, 'utf8').matchAll(/(?:from|import)\s*\(?\s*'(\.[^']+\.mjs)'/g)) reach(join(dirname(file), to), seen);
    return seen;
  };
  const bare = entries.filter(f => [...reach(f)].some(m => !m.endsWith('safe-rm.mjs') && /\brmSync\(/.test(readFileSync(m, 'utf8')))
    && !/^import '(\.\.?\/)+safe-rm\.mjs';/.test(readFileSync(f, 'utf8').match(/^import .*$/m)?.[0] ?? ''));
  assert.deepEqual(bare.map(f => relative(server, f)), []);
});

test('the browser tool server is started with it too: Playwright deletes its temporary profile with rmSync', () => {
  const tools = { off: new Set(), search: { provider: 'builtin', key: '' }, browserEnabled: true, browserPath: 'C:/x/chrome.exe', browserCli: 'C:/x/cli.js', servers: {}, blockedFolders: [], toolFile: null };
  const { patch } = buildProfile({ local: [{ id: 'x', baseUrl: 'http://127.0.0.1:9/v1', modelId: 'm', context: 32768 }], tools });
  const [, args] = /"serverName": "browser"[\s\S]*?"args": (\[[^\]]*\])/.exec(patch);
  assert.deepEqual(JSON.parse(args).slice(0, 3), ['--import', pathToFileURL(join(server, 'safe-rm.mjs')).href, 'C:/x/cli.js']);
});

test('the Harness starts with it: a deletion in its process works before any plugin is loaded', async t => {
  const dir = scratch(t), file = put(join(dir, 'Jörg', 'größe.txt'));
  const bin = put(join(dir, 'lib', 'bin.js'), `require('node:fs').rmSync(${JSON.stringify(file)}); console.log('http://127.0.0.1:1/?token=abc'); setInterval(() => {}, 1000);`);
  const child = new HarnessProcess({ harness: { dir, bin }, home: join(dir, 'home'), patchFile: join(dir, 'p.yml'), cwd: join(dir, 'run') });
  t.after(() => child.stop());
  await child.start({ timeoutMs: 30_000 });
  await child.stop();
  assert.equal(existsSync(file), false);
});

const real = !process.env.STRATA_HARNESS_DIR || !resolveHarness({ env: process.env }).ok ? 'STRATA_HARNESS_DIR is not set to a built Harness' : false;
test('the real Harness, at home in C:\\...\\Jörg: a plugin deletes a file and a folder with umlauts', { skip: real }, async t => {
  const dir = scratch(t), home = join(dir, 'Jörg'), file = put(join(home, 'größe.txt')), folder = dirname(put(join(home, 'Übung', 'ä.txt'))), done = join(dir, 'done.txt');
  const plugin = put(join(dir, 'probe.mjs'), `import { rmSync, writeFileSync } from 'node:fs';\nexport const name = 'names-probe';\nexport function apply() { rmSync(${JSON.stringify(file)}); rmSync(${JSON.stringify(folder)}, { recursive: true, force: true }); writeFileSync(${JSON.stringify(done)}, 'ran'); }\n`);
  const profile = buildProfile({ local: [{ id: 'x', baseUrl: 'http://127.0.0.1:9/v1', modelId: 'm', context: 8192 }] });
  const patchFile = put(join(home, 'p.patch.yml'), profile.patch.replace(/\]\s*$/, `, ${JSON.stringify({ insert: [{ id: 'names-probe', name: plugin, config: {} }] })}]\n`));
  const child = new HarnessProcess({ harness: resolveHarness({ env: process.env }), home: join(home, 'home'), patchFile, cwd: join(home, 'run'), env: profile.env });
  t.after(() => child.stop());
  await child.start({ timeoutMs: 90_000 });
  for (let i = 0; i < 100 && !existsSync(done); i++) await new Promise(r => setTimeout(r, 100));
  await child.stop();
  assert.deepEqual([existsSync(done), existsSync(file), existsSync(folder)], [true, false, false]);
});

/** A finished run in folders with umlauts: one file changed, one added, one removed. */
function trial(dir) {
  const project = join(dir, 'Übung'), runs = join(dir, 'Jörg', 'ts'), run = join(runs, 'r1');
  const hash = text => createHash('sha256').update(text).digest('hex');
  put(join(project, 'größe.txt'), 'old'); put(join(project, 'weg ü.txt'), 'gone');
  put(join(run, 'A', 'größe.txt'), 'new'); put(join(run, 'A', 'neu ä.txt'), 'added');
  put(join(run, 'base.json'), JSON.stringify({ 'größe.txt': hash('old'), 'weg ü.txt': hash('gone') }));
  put(join(run, 'run.json'), JSON.stringify({ id: 'r1', phase: 'completed', workspace: project, prompt: 'x', startedAt: Date.now() / 1000, finishedAt: Date.now() / 1000, a: { state: 'done', root: join(run, 'A') } }));
  const now = () => Object.fromEntries(readdirSync(project).sort().map(n => [n, readFileSync(join(project, n), 'utf8')]));
  return { project, run, runs, now, ts: createForkTimeskip({ agent: {}, dir: runs }) };
}

test('Time-skip in a folder with umlauts: Keep overwrites, adds and removes, and the original can be put back', t => {
  const { run, now, ts } = trial(scratch(t));
  ts.apply({ id: 'r1', which: 'a' });
  assert.deepEqual(now(), { 'größe.txt': 'new', 'neu ä.txt': 'added' });
  assert.deepEqual(ts.apply({ id: 'r1', restore: true }), { restored: true });
  assert.deepEqual(now(), { 'größe.txt': 'old', 'weg ü.txt': 'gone' });
  assert.equal(existsSync(join(run, 'rollback')), false);
});

test('Keep and "Put the original back" with a file that is read-only, in the project or in the kept version', t => {
  for (const [name, where] of [['project', 'project'], ['kept', 'A']]) {
    const { project, run, ts, now } = trial(join(scratch(t), name));
    const file = join(where === 'project' ? project : join(run, 'A'), 'größe.txt');
    chmodSync(file, 0o444);
    assert.equal(ts.apply({ id: 'r1', which: 'a' }).files, 2, name);
    assert.deepEqual(now(), { 'größe.txt': 'new', 'neu ä.txt': 'added' }, name);
    assert.deepEqual(ts.apply({ id: 'r1', restore: true }), { restored: true }, name);
    assert.deepEqual(now(), { 'größe.txt': 'old', 'weg ü.txt': 'gone' }, name);
    if (where === 'project') assert.equal(readOnly(file), true, 'the original is read-only again');
  }
});

test('Keep over a read-only file: another name of that file outside the folder keeps its text and the flag, and so does the file when it cannot be written', { skip: windows }, t => {
  for (const names of [1, 2]) {
    const dir = scratch(t), { project, now, ts } = trial(dir), file = join(project, 'größe.txt'), other = join(dir, 'other ü.txt'), open = fs.openSync;
    if (names === 2) linkSync(file, other);
    chmodSync(file, 0o444);
    let full = true;
    t.mock.method(fs, 'openSync', (path, ...rest) => { if (path === file && rest[0] !== 'r' && full) { full = false; throw Object.assign(new Error('no space'), { code: 'ENOSPC' }); } return open(path, ...rest); }); syncBuiltinESMExports();
    try { assert.throws(() => ts.apply({ id: 'r1', which: 'a' }), { code: 'ENOSPC' }); } finally { t.mock.restoreAll(); syncBuiltinESMExports(); }
    assert.deepEqual([now(), readOnly(file)], [{ 'größe.txt': 'old', 'weg ü.txt': 'gone' }, true]);
    ts.apply({ id: 'r1', which: 'a' });
    assert.deepEqual(now(), { 'größe.txt': 'new', 'neu ä.txt': 'added' });
    if (names === 2) assert.deepEqual([readFileSync(other, 'utf8'), readOnly(other)], ['old', true]);
  }
});

test('the app ends while Keep replaces such a file: the other name has its text and flag at every moment, and the next start leaves nothing behind', { skip: windows }, t => {
  const dir = scratch(t), { project, runs, now } = trial(dir), file = join(project, 'größe.txt'), other = join(dir, 'other ü.txt');
  linkSync(file, other); chmodSync(file, 0o444);
  const url = name => JSON.stringify(pathToFileURL(join(server, name)).href);
  const child = spawnSync(process.execPath, ['--input-type=module', '-e', `import ${url('safe-rm.mjs')}; import fs from 'node:fs'; import { syncBuiltinESMExports } from 'node:module';
    const { createForkTimeskip } = await import(${url('timeskip-fork.mjs')}), open = fs.openSync;
    fs.openSync = (path, ...rest) => path === process.env.FILE && rest[0] !== 'r' ? process.exit(9) : open(path, ...rest); syncBuiltinESMExports();
    createForkTimeskip({ agent: {}, dir: process.env.RUNS }).apply({ id: 'r1', which: 'a' });`], { env: { ...process.env, RUNS: runs, FILE: file }, encoding: 'utf8', windowsHide: true });
  assert.deepEqual([child.status, existsSync(file), readFileSync(other, 'utf8'), readOnly(other)], [9, false, 'old', true], child.stderr);
  createForkTimeskip({ agent: {}, dir: runs });
  assert.deepEqual([now(), readFileSync(other, 'utf8'), readOnly(other)], [{ 'größe.txt': 'old', 'weg ü.txt': 'gone' }, 'old', true]);
});

test('Keep writes into a file that another program holds open, and says so when it cannot: then the file is as it was, read-only too', { skip: windows }, async t => {
  for (const share of ['ReadWrite', 'Read']) {
    const { project, ts, now } = trial(scratch(t)), file = join(project, 'größe.txt');
    if (share === 'Read') chmodSync(file, 0o444);
    const holder = spawn('powershell.exe', ['-NoProfile', '-Command', `$f=[IO.File]::Open($env:HELD,'Open','Read','${share}'); 'held'; Start-Sleep 50`], { env: { ...process.env, HELD: file }, windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] });
    const gone = new Promise(r => holder.once('exit', r)); t.after(() => holder.kill());
    assert.match(String(await new Promise(r => { holder.stdout.once('data', r); holder.once('exit', r); })), /held/);
    if (share === 'ReadWrite') {
      ts.apply({ id: 'r1', which: 'a' }); assert.deepEqual(now(), { 'größe.txt': 'new', 'neu ä.txt': 'added' });
      ts.apply({ id: 'r1', restore: true });
    } else assert.throws(() => ts.apply({ id: 'r1', which: 'a' }), { code: /^(EPERM|EACCES|EBUSY)$/ });
    assert.deepEqual(now(), { 'größe.txt': 'old', 'weg ü.txt': 'gone' }, share);
    assert.equal(ts.status('r1').decision, null);
    if (share === 'Read') assert.equal(readOnly(file), true);
    holder.kill(); await gone;
  }
});
