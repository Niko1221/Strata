/**
 * Windows, Node 24.12 (the one the app ships): `fs.rmSync` reads a path with a letter outside ASCII in the old code page. It returns without an
 * error, the file is still there, and a neighbour whose name happens to be those bytes ("JÃ¶rg" beside "Jörg") is deleted instead.
 *
 * Importing this file replaces rmSync for the whole process, also in modules that took it by name before. An entry file of the host that can
 * delete imports it first; the Harness and the browser's tool server get it with `--import`. A worker thread has its own `fs`: it needs its own import.
 * Paths in plain ASCII still go to Node, whatever the names inside the folder are. When Node repairs the fault, this file and its imports can go.
 */
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const NOWHERE = 'C:\\<';   // no file on Windows can have this name

/**
 * A link or junction goes itself, what it points to stays. lstat is not asked: it takes a junction whose target is written with the name of the
 * volume for a plain folder, and fails when that target is gone or a whole drive. rmdir removes only the link. Nothing is read before rmdir said
 * that this is a folder with something in it (ENOENT: a file). What somebody else deleted meanwhile is no error.
 */
function remove(path) {
  try {
    try { return fs.rmdirSync(path); } catch (e) { if (e.code === 'ENOENT') return fs.unlinkSync(path); if (e.code !== 'ENOTEMPTY') throw e; }
    for (const name of fs.readdirSync(path)) remove(join(path, name));
    fs.rmdirSync(path);
  } catch (e) { if (e.code !== 'ENOENT') throw e; }
}

if (process.platform === 'win32') {
  const node = fs.rmSync;
  fs.rmSync = function rmSync(target, options) {
    const path = target instanceof URL ? fileURLToPath(target) : target instanceof Uint8Array ? Buffer.from(target).toString() : target;
    if (typeof path !== 'string' || !/[^\0-\x7f]/.test(resolve(path))) return node(target, options);
    try { node(NOWHERE, options); } catch (e) { if (e.code !== 'ENOENT') throw e; }   // Node's own check of the options
    const { force = false, recursive = false } = options ?? {};   // maxRetries does nothing in Node's rmSync either, and waiting here would hold up every chat
    if (recursive) try { return fs.rmdirSync(path); } catch { /* neither empty nor a link to a folder */ }
    const stat = fs.lstatSync(path, { throwIfNoEntry: !force });
    if (!stat) return;
    if (!recursive && stat.isDirectory()) return node(target, options);   // refuses before it touches anything
    if (!recursive && stat.isSymbolicLink() && fs.statSync(path, { throwIfNoEntry: false })?.isDirectory()) throw Object.assign(new Error(`Path is a directory: ${path}`), { code: 'ERR_FS_EISDIR' });
    try { remove(path); }
    catch (e) { throw e.code === 'EBUSY' ? Object.assign(e, { code: 'EPERM' }) : e; }   // Node's rmSync says EPERM for a file in use
  };
  syncBuiltinESMExports();
}
