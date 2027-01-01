/**
 * The first workspace is never the app's own folder, and any workspace can be renamed (a display name; the path stays).
 * A real host process with a scratch user profile; no STRATA_WORKSPACE, started inside the host folder like the installed app.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, symlinkSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { removeFolder } from './helpers/stop-host.mjs';
import { folderTest, realPath } from '../server/timeskip-fork.mjs';

const HOST_DIR = resolve(import.meta.dirname, '..');
const freePort = () => new Promise(r => { const s = createServer(); s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => r(p)); }); });
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function start(t, { dir, user, home }) {
  const port = await freePort();
  const env = { ...process.env, STRATA_HOME: home, STRATA_PORT: String(port), USERPROFILE: user, HOME: user, STRATA_REAL_ENGINE: '0', STRATA_COMPONENTS_DIR: join(home, 'components') };
  delete env.STRATA_WORKSPACE;
  const child = spawn(process.execPath, [join(HOST_DIR, 'server', 'index.mjs')], { cwd: HOST_DIR, env, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
  let log = ''; child.stdout.on('data', d => { log += d; }); child.stderr.on('data', d => { log += d; });
  t.after(async () => {
    if (child.exitCode !== null) return removeFolder(dir);
    if (process.platform === 'win32') spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true }); else child.kill('SIGTERM');
    await new Promise(r => child.once('exit', r));
    await removeFolder(dir);
  });
  const base = `http://127.0.0.1:${port}`;
  for (let i = 0; i < 250; i++) {   // a held file is waited for up to 10 seconds
    try { if ((await fetch(`${base}/api/workspaces`)).ok) break; } catch { /* not up yet */ }
    if (child.exitCode !== null) throw new Error(`the host exited: ${log.slice(-400)}`);
    await sleep(200);
  }
  const call = async (method, path, body) => { const r = await fetch(base + path, { method, headers: { 'content-type': 'application/json' }, body: body ? JSON.stringify(body) : undefined }); return { status: r.status, body: await r.json().catch(() => null) }; };
  const heard = [], page = new AbortController(); t.after(() => page.abort());
  /** What an open window is told about the list. */
  const listen = async () => { const { body } = await fetch(base + '/api/events', { signal: page.signal }); void (async () => { let text = ''; const read = new TextDecoder(); for await (const part of body) { text += read.decode(part, { stream: true }); const all = text.split('\n\n'); text = all.pop(); for (const e of all) if (/^event: workspaces$/m.test(e)) heard.push(JSON.parse(/^data: (.*)$/m.exec(e)[1]).workspaces.map(w => w.name)); } })().catch(() => {}); return heard; };
  return { call, listen };
}

const scratch = () => { const dir = mkdtempSync(join(tmpdir(), 'strata-ws-')); const user = join(dir, 'user'); const home = join(dir, 'home'); mkdirSync(user, { recursive: true }); mkdirSync(home, { recursive: true }); return { dir, user, home }; };

test('item 6: with nothing chosen the first workspace is Documents\\Strata, never the app folder', async t => {
  const s = scratch();
  const host = await start(t, s);
  const { body } = await host.call('GET', '/api/workspaces');
  const first = body.workspaces[0];
  assert.equal(first.id, 'root');
  assert.equal(resolve(first.path), join(s.user, 'Documents', 'Strata', 'Workspace'));
  assert.equal(first.name, 'Strata');
  assert.ok(existsSync(first.path), 'the folder is created');
  assert.notEqual(resolve(first.path), HOST_DIR);
});

test('item 6: a saved first workspace that is the app folder moves to the default; its chats follow through an alias', async t => {
  const s = scratch();
  mkdirSync(join(s.home, 'data'), { recursive: true });
  writeFileSync(join(s.home, 'data', 'workspaces.json'), JSON.stringify([{ id: 'root', name: 'host', path: HOST_DIR }, { id: 'ws_a', name: 'Mine', path: s.user }]));
  const host = await start(t, s);
  const { body } = await host.call('GET', '/api/workspaces');
  assert.equal(resolve(body.workspaces[0].path), join(s.user, 'Documents', 'Strata', 'Workspace'));
  assert.equal(body.workspaces[0].name, 'Strata');
  assert.deepEqual(body.workspaces[0].aliases, [HOST_DIR]);
  assert.equal(body.workspaces[1].path, s.user, 'a folder the person added is left alone');
});

test('a saved list that another program holds while the host starts is not lost by the next change', { skip: process.platform !== 'win32' && 'only Windows locks files', timeout: 120_000 }, async t => {
  const s = scratch(), file = join(s.home, 'data', 'workspaces.json'), folder = n => { const p = join(s.dir, n); mkdirSync(p); return p; };
  mkdirSync(join(s.home, 'data'));
  writeFileSync(file, JSON.stringify([{ id: 'root', name: 'Home', path: folder('root') }, { id: 'ws_a', name: 'Mine', path: folder('a') }]));
  const holder = spawn('powershell.exe', ['-NoProfile', '-Command', `$f=[IO.File]::Open('${file}','Open','Read','None'); 'held'; Start-Sleep 100`], { windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] });
  const gone = new Promise(r => holder.once('exit', r)); t.after(() => holder.kill());
  await new Promise(r => holder.stdout.once('data', r));
  const host = await start(t, s);
  holder.kill(); await gone;
  assert.equal((await host.call('POST', '/api/workspaces', { path: folder('b') })).status, 200);
  assert.deepEqual(JSON.parse(readFileSync(file, 'utf8')).map(w => w.name), ['Home', 'Mine', 'b']);
});

test('the own folder of the app is known by both of its names: a long and a short one, and through a link', t => {
  const { dir } = scratch(), app = join(dir, 'The program folder'), other = join(dir, 'The program folder 2'); t.after(() => removeFolder(dir)); mkdirSync(join(app, 'server'), { recursive: true }); mkdirSync(other);
  const link = join(dir, 'link'); symlinkSync(app, link, 'junction'); const names = [app, link];
  if (process.platform === 'win32') { const short = spawnSync('powershell.exe', ['-NoProfile', '-Command', `(New-Object -ComObject Scripting.FileSystemObject).GetFolder('${app}').ShortPath`], { encoding: 'utf8', windowsHide: true }).stdout.trim(); if (/~\d/.test(short)) names.push(short); else t.diagnostic('this disk makes no short names'); }
  for (const root of names) { const ours = folderTest(root), real = realPath(app); for (const p of [root, join(root, 'server'), real, join(real, 'server')]) assert.equal(ours(p), true, `${root}: ${p}`); for (const p of [other, dir, join(dir, 'x')]) assert.equal(ours(p), false, `${root}: ${p}`); }
});

test('item 6: renaming changes the display name only; every open window hears of a folder that is added, renamed or removed', async t => {
  const s = scratch();
  const host = await start(t, s), heard = await host.listen();
  const before = (await host.call('GET', '/api/workspaces')).body.workspaces[0];
  const done = await host.call('PATCH', '/api/workspaces/root', { name: '  My projects  ' });
  assert.equal(done.status, 200);
  assert.equal(done.body.name, 'My projects'); assert.equal(done.body.path, before.path);
  assert.equal((await host.call('GET', '/api/workspaces')).body.workspaces[0].name, 'My projects', 'it is saved');
  assert.equal((await host.call('PATCH', '/api/workspaces/root', { name: '   ' })).status, 400);
  assert.equal((await host.call('PATCH', '/api/workspaces/nope', { name: 'x' })).status, 404);
  const { body: added } = await host.call('POST', '/api/workspaces', { path: s.user }); await host.call('PATCH', '/api/workspaces/' + added.id, { name: 'Mine' }); await host.call('DELETE', '/api/workspaces/' + added.id);
  for (let i = 0; i < 100 && heard.length < 4; i++) await sleep(50);
  assert.deepEqual(heard, [['My projects'], ['My projects', 'user'], ['My projects', 'Mine'], ['My projects']]);
});
