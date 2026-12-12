// INCIDENT-0224-owner-data: a host started with only owner\sandbox.cmd's variables (LOCALAPPDATA, APPDATA, STRATA_DATA_DIR, STRATA_COMPONENTS_DIR) read and wrote the
// real ~/.strata and the real Documents\Strata. A relocated start now takes the folders that would be the real ones from the relocated place, or does not start.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir, userInfo } from 'node:os';
import { join } from 'node:path';
import { realProfile, isRelocated, sandboxLayout, applySandboxLayout } from '../server/sandbox-layout.mjs';
import { controlEnvironment } from '../server/control-runtime.mjs';

const win = realProfile({ platform: 'win32', home: 'C:\\Users\\Real', documents: 'C:\\Users\\Real\\OneDrive\\Documents' });
const linux = realProfile({ platform: 'linux', home: '/home/real' });
const sandboxCmd = { LOCALAPPDATA: 'C:\\Work\\sb\\local', APPDATA: 'C:\\Work\\sb\\roaming', STRATA_DATA_DIR: 'C:\\Work\\sb\\data', STRATA_COMPONENTS_DIR: 'C:\\Work\\sb\\comp', USERPROFILE: 'C:\\Users\\Real' };
const winDocs = { documents: () => 'C:\\Users\\Real\\OneDrive\\Documents' };        // what the system says (Windows ignores the environment for it)

test('the real Strata folders are the account\'s own, Documents as the system names it', () => {
  assert.deepEqual(win.folders.map(f => f.toLowerCase()), ['c:\\users\\real\\.strata', 'c:\\users\\real\\appdata\\local\\strata', 'c:\\users\\real\\appdata\\roaming\\strata',
    'c:\\users\\real\\onedrive\\documents\\strata', 'c:\\users\\real\\documents\\strata']);
  assert.ok(linux.folders.includes('/home/real/.strata') && linux.folders.includes('/home/real/Documents/Strata'));
});

test('a normal start is not relocated and nothing changes', () => {
  const env = { LOCALAPPDATA: 'C:\\Users\\Real\\AppData\\Local', APPDATA: 'C:\\Users\\Real\\AppData\\Roaming', USERPROFILE: 'C:\\Users\\Real', STRATA_MODELS_DIR: 'D:\\Models' };
  assert.equal(isRelocated(env, win), false);
  const layout = sandboxLayout(env, win, winDocs);
  assert.deepEqual([layout.relocated, layout.derived, layout.problems], [false, {}, []]);
  assert.equal(isRelocated({ HOME: '/home/real', XDG_DATA_HOME: '/home/real/.local/share' }, linux), false);
  assert.equal(isRelocated({}, linux), false);
});

test('#7768: a Roaming (or Local) AppData that Windows redirects to another drive is the account\'s own, not a sandbox', () => {
  const known = { appData: 'D:\\Redirect\\Roaming', localAppData: 'C:\\Users\\Real\\AppData\\Local' };
  const redirected = realProfile({ platform: 'win32', home: 'C:\\Users\\Real', documents: 'C:\\Users\\Real\\Documents', known });
  const env = { LOCALAPPDATA: 'C:\\Users\\Real\\AppData\\Local', APPDATA: 'D:\\Redirect\\Roaming', USERPROFILE: 'C:\\Users\\Real' };
  assert.equal(isRelocated(env, win), true, 'without asking Windows the redirect looks like a sandbox (the bug)');
  assert.equal(isRelocated(env, redirected), false);
  assert.equal(sandboxLayout(env, redirected, winDocs).relocated, false);
  assert.ok(redirected.folders.map(f => f.toLowerCase()).includes('d:\\redirect\\roaming\\strata'), 'the redirected Strata folder is still a real folder a sandbox must not use');
  // a sandbox still is one: its APPDATA is not the system's answer, and one that points into the real redirected folder is refused
  assert.equal(isRelocated(sandboxCmd, redirected), true);
  const into = sandboxLayout({ ...sandboxCmd, STRATA_COMPONENTS_DIR: 'D:\\Redirect\\Roaming\\Strata\\components' }, redirected, winDocs);
  assert.match(into.problems.join(' '), /inside the real Strata folder/);
});

test('sandbox.cmd\'s variables make a relocated start; the state folder and Documents are derived beside the data folder and exported', () => {
  assert.equal(isRelocated(sandboxCmd, win), true);
  const layout = sandboxLayout(sandboxCmd, win, winDocs);
  assert.equal(layout.relocated, true);
  assert.deepEqual(layout.problems, []);
  assert.deepEqual(layout.derived, { STRATA_HOME: 'C:\\Work\\sb\\data\\host', STRATA_DOCUMENTS_DIR: 'C:\\Work\\sb\\data\\Documents' });
  assert.equal(layout.folders.STRATA_MODELS_DIR, 'C:\\Work\\sb\\data\\Documents\\Strata\\Models', 'the models folder and the workspace follow the derived Documents');
  assert.equal(layout.folders.STRATA_WORKSPACE, 'C:\\Work\\sb\\data\\Documents\\Strata\\Workspace');
  const env = { ...sandboxCmd };
  const applied = applySandboxLayout(env, win, winDocs);
  assert.equal(applied.relocated, true);
  assert.equal(env.STRATA_HOME, 'C:\\Work\\sb\\data\\host');
  assert.equal(env.STRATA_DOCUMENTS_DIR, 'C:\\Work\\sb\\data\\Documents');
});

test('what the person pinned is kept, only what would still be the real profile\'s is derived', () => {
  const env = { ...sandboxCmd, STRATA_HOME: 'C:\\Work\\sb\\home', STRATA_MODELS_DIR: 'C:\\Work\\sb\\models' };
  const layout = sandboxLayout(env, win, winDocs);
  assert.deepEqual(Object.keys(layout.derived), ['STRATA_DOCUMENTS_DIR']);        // the workspace would still go to the real Documents
  assert.deepEqual(layout.problems, []);
  const pinned = { ...env, STRATA_DOCUMENTS_DIR: 'C:\\Work\\sb\\docs' };
  assert.deepEqual(sandboxLayout(pinned, win, winDocs).derived, {});
});

test('a relocated start whose folders are elsewhere already is left alone', () => {
  const env = { HOME: '/tmp/sb/home', XDG_DATA_HOME: '/tmp/sb/xdg-data', XDG_CONFIG_HOME: '/tmp/sb/xdg-config', STRATA_HOME: '/tmp/sb/state' };
  assert.equal(isRelocated(env, linux), true);
  const layout = sandboxLayout(env, linux, { documents: () => '/tmp/sb/home/Documents' });
  assert.deepEqual([layout.derived, layout.problems], [{}, []]);
});

test('a relocated start refuses to use a real Strata folder, and says which variable', () => {
  assert.throws(() => applySandboxLayout({ ...sandboxCmd, STRATA_HOME: 'C:\\Users\\Real\\.strata' }, win, winDocs), /STRATA_HOME=C:\\Users\\Real\\\.strata is inside the real Strata folder/);
  assert.throws(() => applySandboxLayout({ ...sandboxCmd, STRATA_MODELS_DIR: 'C:\\Users\\Real\\OneDrive\\Documents\\Strata\\Models' }, win, winDocs), /STRATA_MODELS_DIR=.*is inside the real Strata folder/);
  assert.throws(() => applySandboxLayout({ ...sandboxCmd, STRATA_WORKSPACE: 'C:\\Users\\Real\\Documents\\Strata\\Workspace' }, win, winDocs), /STRATA_WORKSPACE=/);
  assert.throws(() => applySandboxLayout({ STRATA_SANDBOX: '1', USERPROFILE: 'C:\\Users\\Real' }, win, winDocs), /real Strata folder/);        // asked for, but nothing to derive from
});

test('Linux and macOS: a different HOME or XDG folder is a relocated start; STRATA_SANDBOX=1 is an explicit one', () => {
  assert.equal(isRelocated({ STRATA_SANDBOX: '1', HOME: '/home/real' }, linux), true);
  assert.throws(() => applySandboxLayout({ STRATA_SANDBOX: '1', HOME: '/home/real', STRATA_HOME: '/home/real/.strata' }, linux, { documents: () => '/home/real/Documents' }), /real Strata folder/);
  const env = { STRATA_SANDBOX: '1', HOME: '/home/real', STRATA_DATA_DIR: '/tmp/sb/data' };            // the real HOME, but the data folder is the sandbox's: the state and Documents move there
  const layout = sandboxLayout(env, linux, { documents: () => '/home/real/Documents' });
  assert.deepEqual(layout.derived, { STRATA_HOME: '/tmp/sb/data/host', STRATA_DOCUMENTS_DIR: '/tmp/sb/data/Documents' });
  assert.deepEqual(layout.problems, []);
});

test('the host process: a relocated start never keeps a real folder; a start that would use one exits with the reason', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-sandbox-layout-'));
  try {
    const base = { PATH: process.env.PATH ?? '', SystemRoot: process.env.SystemRoot ?? '' };
    const code = "import('./server/sandbox-start.mjs').then(m=>console.log(JSON.stringify({relocated:m.SANDBOX.relocated,home:process.env.STRATA_HOME,docs:process.env.STRATA_DOCUMENTS_DIR})))";
    const run = env => spawnSync(process.execPath, ['-e', code], { cwd: join(import.meta.dirname, '..'), env: { ...base, ...env }, encoding: 'utf8', timeout: 60000 });
    const real = userInfo().homedir;
    const ok = run({ STRATA_SANDBOX: '1', STRATA_DATA_DIR: join(dir, 'data'), LOCALAPPDATA: join(dir, 'local'), HOME: join(dir, 'home'), USERPROFILE: join(dir, 'home'), APPDATA: join(dir, 'roaming'), XDG_DATA_HOME: join(dir, 'xdg') });
    assert.equal(ok.status, 0, ok.stderr);
    const got = JSON.parse(ok.stdout.split('\n').find(l => l.startsWith('{')));
    assert.equal(got.relocated, true);
    for (const value of [got.home, got.docs]) if (value) assert.ok(value.startsWith(dir), `${value} is inside the sandbox`);
    const refused = run({ STRATA_SANDBOX: '1', STRATA_DATA_DIR: join(dir, 'data'), STRATA_HOME: join(real, '.strata'), LOCALAPPDATA: join(dir, 'local'), HOME: join(dir, 'home') });
    assert.notEqual(refused.status, 0);
    assert.match(refused.stderr, /relocated profile.*did not start.*STRATA_HOME=.*\.strata is inside the real Strata folder/s);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('STRATA_OFFLINE=1 keeps even the explicit steps (model files, picture reader, engine, drafter) from downloading; the packaged host\'s own STRATA_NO_ACQUIRE does not', () => {
  const control = { dir: '/c' };
  for (const v of ['1', 'true', 'YES', 'on']) assert.equal(controlEnvironment(control, { env: { STRATA_OFFLINE: v }, components: '/k', acquire: true }).STRATA_NO_ACQUIRE, '1', v);
  assert.equal(controlEnvironment(control, { env: { STRATA_NO_ACQUIRE: '1' }, components: '/k', acquire: true }).STRATA_NO_ACQUIRE, undefined, 'the packaged host always has STRATA_NO_ACQUIRE=1');
  assert.equal(controlEnvironment(control, { env: {}, components: '/k', acquire: true }).STRATA_NO_ACQUIRE, undefined);
  assert.equal(controlEnvironment(control, { env: { STRATA_OFFLINE: '0' }, components: '/k', acquire: true }).STRATA_NO_ACQUIRE, undefined);
  assert.equal(controlEnvironment(control, { env: {}, components: '/k' }).STRATA_NO_ACQUIRE, '1');
});
