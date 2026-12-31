import { lstatSync, realpathSync } from 'node:fs';
import { dirname, isAbsolute, relative, resolve, sep } from 'node:path';
import { mayLook } from './closed-places.mjs';

/** Bind a native file edit to its workspace and the file the user saw. Never
 * read the file or follow a link outside the workspace to make a preview. */
export function approvalVersion(root, tool) {
  if (!root) return null;
  try {
    const base = realpathSync(root);
    const directory = lstatSync(base, { bigint: true });
    if (!directory.isDirectory()) return null;
    const version = [base, directory.dev, directory.ino];
    // A shell command or connected tool can act on many resources. Bind its
    // workspace identity here. The bridge checks its exact arguments separately.
    if (tool.name !== 'edit' && tool.name !== 'write') return version.join('|');
    const file = tool.args?.file_path ?? tool.args?.path ?? tool.args?.filePath;
    if (typeof file !== 'string' || !file) return null;
    const target = resolve(root, file);
    let path = relative(root, target);
    if (isAbsolute(path) || path === '..' || path.startsWith('..' + sep)) {
      path = '';
      if (!mayLook(target, [realpathSync.native(root)])) return null;   // not before the yes
      // One folder can have two names on Windows (ADMINI~1, a link and its real path), on either side. Find it above the file by
      // its identity, never by following a link below it.
      for (let up = dirname(target); directory.ino && up !== dirname(up); up = dirname(up)) {
        const stat = lstatSync(up, { bigint: true, throwIfNoEntry: false });
        if (stat?.isDirectory() && stat.dev === directory.dev && stat.ino === directory.ino) { path = relative(up, target); break; }
      }
    }
    if (!path) return null;
    const parts = path.split(sep);
    let cursor = base;
    for (const [i, part] of parts.entries()) {
      cursor = resolve(cursor, part);
      const stat = lstatSync(cursor, { bigint: true, throwIfNoEntry: false });
      if (!stat) return [...version, 'absent', cursor].join('|');
      if (stat.isSymbolicLink()) return null;
      version.push(stat.dev, stat.ino);
      if (i === parts.length - 1) {
        if (!stat.isFile()) return null;
        version.push(stat.size, stat.mtimeNs, stat.ctimeNs);
      } else if (!stat.isDirectory()) return null;
    }
    return version.join('|');
  } catch { return null; }
}
