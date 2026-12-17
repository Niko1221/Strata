/**
 * Copy a folder tree without fs.cpSync.
 *
 * #8466: with the Node 24.12 that ships in the app, `fs.cpSync(dir, dest, { recursive: true })` ends the whole process with a native fast-fail
 * (exit code 0xC0000409, no message, no JavaScript error) on Windows when the path of the source contains a non-Latin character anywhere
 * (a Chinese folder name, or a Windows user name in Chinese). Adding a workspace skill from such a folder killed the host, and the page said
 * "not connected to the engine". A copy written with readdir / mkdir / copyFile does not touch that code and behaves the same for the callers.
 */
import { copyFileSync, existsSync, lstatSync, mkdirSync, readdirSync, readlinkSync, statSync, symlinkSync } from 'node:fs';
import { dirname, join } from 'node:path';

/**
 * `copyTree(from, to, { force, filter })`: the same arguments the callers gave cpSync. `force` (default true) overwrites a file that is there;
 * `filter(src, dest)` returns false to leave one entry (and what is under it) out. A symbolic link is copied as a link where the system lets
 * it, else as the file or folder it points to.
 */
export function copyTree(from, to, { force = true, filter = null } = {}) {
  if (filter && !filter(from, to)) return;
  const info = lstatSync(from);
  if (info.isSymbolicLink()) {
    try { symlinkSync(readlinkSync(from), to); return; } catch { /* no right to make a link: copy what it points to */ }
    copyTree2(from, to, force, filter);
    return;
  }
  if (info.isDirectory()) {
    mkdirSync(to, { recursive: true });
    for (const name of readdirSync(from)) copyTree(join(from, name), join(to, name), { force, filter });
    return;
  }
  mkdirSync(dirname(to), { recursive: true });
  if (!force && existsSync(to)) return;
  copyFileSync(from, to);
}

function copyTree2(from, to, force, filter) {
  const info = statSync(from);
  if (info.isDirectory()) {
    mkdirSync(to, { recursive: true });
    for (const name of readdirSync(from)) copyTree(join(from, name), join(to, name), { force, filter });
  } else {
    mkdirSync(dirname(to), { recursive: true });
    if (force || !existsSync(to)) copyFileSync(from, to);
  }
}
