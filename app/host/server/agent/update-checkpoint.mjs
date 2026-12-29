import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { open, rename, mkdir, lstat, readFile, readdir, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { randomUUID } from 'node:crypto';
import { LOCKED } from '../atomic-file.mjs';

const run = promisify(execFile);
async function git(cwd, ...args) {
  const { stdout } = await run('git', ['--no-optional-locks', '-C', cwd, ...args],
    { windowsHide: true, timeout: 15000, maxBuffer: 64 * 1024 * 1024, env: { ...process.env, LC_ALL: 'C' } });
  return stdout;
}

export async function workspaceState(cwd) {
  // The snapshot is a courtesy, nothing reads it back: no git, a folder git does not trust, a slow or a very large diff must never refuse the update.
  try {
    await git(cwd, 'rev-parse', '--show-toplevel');
    const flags = ['--no-ext-diff', '--no-textconv', '--binary'];
    return { cwd, status: await git(cwd, 'status', '--porcelain=v1', '--branch', '--untracked-files=all'),
      staged: await git(cwd, 'diff', '--cached', ...flags), unstaged: await git(cwd, 'diff', ...flags) };
  } catch (error) {
    if (error.stderr?.includes('not a git repository')) return { cwd, repository: false };
    return { cwd, repository: null, error: String(error.code ?? error.message).slice(0, 200) };
  }
}

export async function saveCheckpoint(dir, name, value) {
  await mkdir(dir, { recursive: true, mode: 0o700 });
  const file = join(dir, name + '.json');
  const tmp = file + '.' + randomUUID() + '.tmp';
  const handle = await open(tmp, 'wx', 0o600);
  try { await handle.writeFile(JSON.stringify(value, null, 2)); await handle.sync(); }
  finally { await handle.close(); }
  // A virus scanner holds a new file for a moment.
  for (let left = 20; ; left--) {
    try { await rename(tmp, file); return file; }
    catch (e) { if (!LOCKED.has(e.code) || !left) { await rm(tmp, { force: true }).catch(() => {}); throw e; } await new Promise(r => setTimeout(r, 50)); }
  }
}

/** Only the newest checkpoint is ever reported. Older ones hold source diffs of every used folder. */
export async function removeOldCheckpoints(root, keep) {
  const dir = join(root, 'update-checkpoints');
  for (const entry of await readdir(dir, { withFileTypes: true }).catch(() => [])) {
    if (entry.isDirectory() && /^[a-f0-9-]{36}$/i.test(entry.name) && join(dir, entry.name) !== keep) await rm(join(dir, entry.name), { recursive: true, force: true }).catch(() => {});
  }
}

// An update archive can contain several unrelated chats and shared Git diffs.
// Remove only the deleted chat and its receipts, preserving the rest.
export async function forgetCheckpointChat(root, chatId) {
  const dir = join(root, 'update-checkpoints');
  const folders = await readdir(dir, { withFileTypes: true }).catch(e => {
    if (e.code === 'ENOENT') return [];
    throw e;
  });
  if (!folders.length) return;
  if (!(await lstat(dir)).isDirectory()) throw Error('Invalid update checkpoint folder.');
  for (const entry of folders) {
    if (!entry.isDirectory() || !/^[a-f0-9-]{36}$/i.test(entry.name)) continue;
    const folder = join(dir, entry.name);
    for (const name of ['before', 'ready', 'incomplete']) {
      const path = join(folder, name + '.json');
      const info = await lstat(path).catch(e => {
        if (e.code === 'ENOENT') return null;
        throw e;
      });
      if (!info) continue;
      if (!info.isFile() || info.nlink !== 1) throw Error('Invalid update checkpoint.');
      let snapshot;
      // Nothing can be taken out of a damaged file, and nothing reads it: it goes as a whole.
      try { snapshot = JSON.parse(await readFile(path, 'utf8')); }
      catch (e) { if (!(e instanceof SyntaxError)) throw e; await rm(path); continue; }
      let changed = false;
      for (const field of ['chats', 'receipts']) {
        if (!Array.isArray(snapshot[field])) continue;
        const keep = snapshot[field].filter(row => row?.chatId !== chatId);
        if (keep.length !== snapshot[field].length) changed = true;
        snapshot[field] = keep;
      }
      if (changed) await saveCheckpoint(folder, name, snapshot);
    }
  }
}
