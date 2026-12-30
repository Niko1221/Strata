/**
 * Copy a folder tree without fs.cpSync.
 *
 * #8466: with the Node 24.12 that ships in the app, `fs.cpSync(dir, dest, { recursive: true })` ends the whole process with a native fast-fail
 * (exit code 0xC0000409, no message, no JavaScript error) on Windows when the path of the source contains a non-Latin character anywhere
 * (a Chinese folder name, or a Windows user name in Chinese). Adding a workspace skill from such a folder killed the host, and the page said
 * "not connected to the engine". A copy written with readdir / mkdir / copyFile does not touch that code and behaves the same for the callers.
 */
import { copyFileSync, existsSync, lstatSync, mkdirSync, readdirSync, readlinkSync, realpathSync, rmSync, statSync, symlinkSync } from 'node:fs';
import { dirname, join, relative } from 'node:path';
import { isInside } from './chat-files.mjs';

/**
 * `copyTree(from, to, { force, filter })`: the same arguments the callers gave cpSync. `force` (default true) overwrites a file that is there;
 * `filter(src, dest, behind)` returns false to leave one entry (and what is under it) out; `behind` is the real folder of the link it lies behind.
 * A symbolic link is copied as a link where the system lets it, else as the file or folder it points to. A dead link then has nothing to copy.
 *
 * `apart`: nothing done in the copy may reach the original. A link inside the tree leads to the same place in the copy, and of a link that leads
 * out the copy holds the content, up to `room` bytes for each (a small file counts as 50 KB: many of them take long). Returns the links left out.
 */
export function copyTree(from, to, { force = true, filter = null, apart = false, room = 2 ** 30 } = {}) {
  const root = apart && realpathSync.native(from), left = [];
  let used = 0;
  const content = (src, dest, info, way) => {
    if (info.isDirectory()) {
      mkdirSync(dest, { recursive: true });
      for (const name of readdirSync(src)) copy(join(src, name), join(dest, name), way);
      return;
    }
    if (apart && way.length && (used += Math.max(info.size, 50_000)) > room) throw new Error('too big');
    mkdirSync(dirname(dest), { recursive: true });
    if (force || !existsSync(dest)) copyFileSync(src, dest);
  };
  /** `way`: the real folders that are being copied now, when this lies behind a link. */
  const copy = (src, dest, way) => {
    if (filter && !filter(src, dest, way.at(-1))) return;
    let info = lstatSync(src);
    if (!info.isSymbolicLink()) return content(src, dest, info, way);
    if (!apart) try { symlinkSync(readlinkSync(src), dest); return; } catch { /* no right to make a link: copy what it points to */ }
    let real;
    try { real = realpathSync.native(src); info = statSync(src); if (info.isDirectory()) readdirSync(src); } catch { return; }   // it leads nowhere, or to where nobody may look
    if (apart && src === from) return content(src, dest, info, way);
    if (apart && isInside(root, real)) try { symlinkSync(join(to, relative(root, real)), dest, info.isDirectory() ? 'junction' : 'file'); return; } catch { /* as above */ }
    const on = [...way, realpathSync.native(dirname(src))];
    if (on.some(dir => isInside(real, dir))) return;   // a folder that is being copied already, or one above it: this would go round for ever
    if (!apart || way.length) return content(src, dest, info, [...on, real]);
    used = 0;
    try { content(src, dest, info, [...on, real]); } catch { rmSync(dest, { recursive: true, force: true }); left.push(relative(from, src)); }
  };
  copy(from, to, []);
  return left;
}
