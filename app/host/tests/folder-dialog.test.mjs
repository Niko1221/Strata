import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, execFileSync } from 'node:child_process';
import { mkdtemp, mkdir, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve, isAbsolute } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chooseFolder, cleanChosenPath, typedFolder } from '../server/folder-dialog.mjs';

const HOST_ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const failure = (code) => Object.assign(new Error(`exit ${code}`), { code });
const recorder = () => {
  const seen = [];
  return { seen, run: (outcome) => async (command, args) => { seen.push({ command, args }); if (outcome instanceof Error) throw outcome; return { stdout: outcome }; } };
};

test('macOS keeps the osascript chooser and treats any dismissal as a cancel', async () => {
  const c = recorder();
  assert.deepEqual(await chooseFolder('Pick', { platform: 'darwin', run: c.run('/Users/me/skills/\n') }), { path: '/Users/me/skills' });
  assert.equal(c.seen[0].command, 'osascript');
  assert.equal(c.seen[0].args[1], 'POSIX path of (choose folder with prompt "Pick")');
  assert.deepEqual(await chooseFolder('Pick', { platform: 'darwin', run: c.run(failure(1)) }), { cancelled: true });
});

test('Windows uses the native Win32 IFileOpenDialog shell bridge with zero PowerShell spawns (#12270)', async () => {
  const prompts = [];
  const result = await chooseFolder("Don't panic", {
    platform: 'win32',
    windowsDialog: async prompt => { prompts.push(prompt); return { ok: true, path: 'C:\\Users\\me\\Skills\\' }; },
  });
  assert.deepEqual(result, { path: 'C:\\Users\\me\\Skills' });
  assert.deepEqual(prompts, ["Don't panic"]);
  assert.deepEqual(await chooseFolder('Pick', { platform: 'win32', windowsDialog: async () => ({ ok: true, cancelled: true }) }), { cancelled: true });
  const noBridge = await chooseFolder('Pick', { platform: 'win32', windowsDialog: async () => null });
  assert.equal(noBridge.unavailable, true);
  assert.match(noBridge.reason, /Type the folder path/);
  const failed = await chooseFolder('Pick', { platform: 'win32', windowsDialog: async () => ({ ok: false, error: 'COM init failed' }) });
  assert.equal(failed.unavailable, true);
  assert.equal(failed.failed, true);
  assert.match(failed.reason, /Type the folder path/);
  assert.equal(failed.detail, 'COM init failed');
});

test('Linux tries zenity, falls back to kdialog, then reports that none exists', async () => {
  const order = [];
  const run = async (command) => { order.push(command); if (command === 'zenity') throw failure('ENOENT'); return { stdout: '/home/me/skills/\n' }; };
  assert.deepEqual(await chooseFolder('Pick', { platform: 'linux', portal: async () => null, run }), { path: '/home/me/skills' });
  assert.deepEqual(order, ['zenity', 'kdialog']);
  const none = await chooseFolder('Pick', { platform: 'linux', portal: async () => null, run: async () => { throw failure('ENOENT'); } });   // no real gdbus monitor
  assert.equal(none.unavailable, true);
  assert.match(none.reason, /zenity or kdialog/);
  assert.deepEqual(await chooseFolder('Pick', { platform: 'linux', portal: async () => null, run: async () => { throw failure(1); } }), { cancelled: true });
  assert.deepEqual(await chooseFolder('Pick', { platform: 'linux', portal: async () => null, run: async () => ({ stdout: '' }) }), { cancelled: true });
});

test('chosen paths lose trailing separators but roots survive', () => {
  assert.equal(cleanChosenPath('/a/b/\n'), '/a/b');
  assert.equal(cleanChosenPath('/'), '/');
  assert.equal(cleanChosenPath('C:\\Users\\me\\'), 'C:\\Users\\me');
  assert.equal(cleanChosenPath('C:\\'), 'C:\\');
});

test('a typed path must be an absolute existing directory', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'strata-typed-'));
  try {
    await writeFile(join(dir, 'file.txt'), 'x');
    assert.equal(await typedFolder(dir, { isAbsolute }), dir);
    assert.equal(await typedFolder(undefined, { isAbsolute }), null);
    await assert.rejects(typedFolder('relative/dir', { isAbsolute }), /full path/);
    await assert.rejects(typedFolder(join(dir, 'missing'), { isAbsolute }), /does not exist/);
    await assert.rejects(typedFolder(join(dir, 'file.txt'), { isAbsolute }), /not a file/);
  } finally { await rm(dir, { recursive: true, force: true }); }
});

test('the model page takes a folder or one .gguf file, with or without quotes around the path', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'strata-gguf-typed-'));
  try {
    await writeFile(join(dir, 'model-00001-of-00002.gguf'), 'x');
    await writeFile(join(dir, 'notes.txt'), 'x');
    const only = { isAbsolute, fileType: /\.gguf$/i };
    assert.equal(await typedFolder(dir, only), dir);
    assert.equal(await typedFolder(join(dir, 'model-00001-of-00002.gguf'), only), join(dir, 'model-00001-of-00002.gguf'));
    assert.equal(await typedFolder(`"${join(dir, 'model-00001-of-00002.gguf')}"`, only), join(dir, 'model-00001-of-00002.gguf'));
    assert.equal(await typedFolder(`  "${dir}"  `, only), dir);
    await assert.rejects(typedFolder(join(dir, 'notes.txt'), only), /folder, or a \.gguf file/);
    await assert.rejects(typedFolder(join(dir, 'missing.gguf'), only), /does not exist/);
    // the other pickers still refuse a file
    await assert.rejects(typedFolder(join(dir, 'model-00001-of-00002.gguf'), { isAbsolute }), /not a file/);
  } finally { await rm(dir, { recursive: true, force: true }); }
});

async function startHost() {
  const home = await mkdtemp(join(tmpdir(), 'strata-folder-home-'));
  const net = await import('node:net');
  const probe = net.createServer();
  await new Promise(r => probe.listen(0, '127.0.0.1', r));
  const { port } = probe.address();
  await new Promise(r => probe.close(r));
  const child = spawn(process.execPath, [join(HOST_ROOT, 'server', 'index.mjs'), '--dist', join(HOST_ROOT, 'dist')], {
    cwd: HOST_ROOT, env: { ...process.env, STRATA_HOME: home, STRATA_WORKSPACE: home, STRATA_PORT: String(port), STRATA_REAL_ENGINE: '0' }, stdio: 'ignore',
  });
  const base = `http://127.0.0.1:${port}`;
  for (let i = 0; i < 150; i++) {
    try { if ((await fetch(`${base}/api/health`)).ok) return { child, base, home }; } catch { /* not up yet */ }
    await new Promise(r => setTimeout(r, 100));
  }
  child.kill();
  throw new Error('the host did not become healthy');
}

test('the host accepts a typed folder path for the picker and for adding a skill, on every OS', { timeout: 60000 }, async () => {
  const { child, base, home } = await startHost();
  const skill = await mkdtemp(join(tmpdir(), 'strata-skill-'));
  try {
    const post = (path, body) => fetch(`${base}${path}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
    let r = await post('/api/workspaces/pick', { path: skill });
    assert.deepEqual(await r.json(), { path: skill });
    r = await post('/api/workspaces/pick', { path: join(skill, 'nope') });
    assert.equal(r.status, 400);
    assert.match((await r.json()).error, /does not exist/);
    r = await post('/api/skills/preview', { path: skill });
    assert.equal(r.status, 400);
    assert.match((await r.json()).error, /no SKILL\.md/);
    await writeFile(join(skill, 'SKILL.md'), '---\nname: Typed\n---\nbody\n');
    r = await post('/api/skills/preview', { path: skill });
    assert.equal(r.status, 200);
    const preview = await r.json();
    assert.equal(preview.folder, skill);
    assert.equal(preview.body, 'body');
    r = await post('/api/skills/add', { token: preview.token });
    assert.equal(r.status, 200);
    const result = await r.json();
    assert.ok(result.added);
    assert.equal(result.skills.find(s => s.id === result.id).enabled, false);
  } finally {
    child.kill();
    await rm(skill, { recursive: true, force: true });
    await rm(home, { recursive: true, force: true }).catch(() => {});
  }
});

// Windows dialog exceptions also fall back cleanly to typing the path.
test('Windows: an error from the native folder dialog bridge asks for a typed path', async () => {
  const answer = await chooseFolder('Pick', { platform: 'win32', windowsDialog: async () => { throw new Error('bridge closed'); } });
  assert.equal(answer.unavailable, true);
  assert.equal(answer.failed, true);
  assert.match(answer.reason, /Type the folder path/);
});
