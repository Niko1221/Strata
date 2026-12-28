/**
 * Blocked folders (#5737, Settings -> Tools): the folders the assistant may not touch, in any mode, until the person removes them. The
 * approval gate (closed-places.mjs blockedFolderIn) refuses every tool call whose arguments name a path inside one. This module
 * checks what the person enters and works out, once per folder, the spellings that reach the same place, so `D:\Private`,
 * `d:/private/`, `D:\PRIVAT~1`, `%USERPROFILE%\Secret`, `~/Secret` and `/mnt/d/private` are all caught.
 */
import { spawnSync } from 'node:child_process';
import { realpathSync, statSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname } from 'node:path';
import { pathForm } from './closed-places.mjs';

export const MAX_BLOCKED = 50;

/** A folder or drive as the person typed it, cleaned, or an error in plain words. Only full paths: a drive (D:), a folder on one, a
 * network share (\\server\share) or, off Windows, a path from /. */
export function checkFolder(raw, platform = process.platform) {
  let s = String(raw ?? '').trim().replace(/^"(.*)"$/, '$1').trim();
  if (!s || s.length > 1000 || /[\0\r\n]/.test(s)) return { error: 'Enter the full path of a folder or a drive, for example D:\\Private or D:' };
  if (platform === 'win32') {
    if (/["*<>|?]/.test(s)) return { error: 'Enter the full path of a folder or a drive, for example D:\\Private or D:' };
    if (/^[A-Za-z]:$/.test(s)) s += '\\';
    if (!/^[A-Za-z]:[\\/]/.test(s) && !/^\\\\[^\\]+\\[^\\]+/.test(s)) return { error: 'Enter the full path of a folder or a drive, for example D:\\Private or D:' };
    s = s.replace(/\//g, '\\');
    if (s.length > 3) s = s.replace(/\\+$/, '');
    return { folder: s[0].toUpperCase() + s.slice(1) };
  }
  if (!s.startsWith('/')) return { error: 'Enter the full path of a folder, for example /home/you/private' };
  return { folder: s.length > 1 ? s.replace(/\/+$/, '') : s };
}

const shorts = new Map();
/**
 * The Windows short (8.3) name of a folder that exists, or null. Every status of the app asks for the three files with keys, and a cmd.exe holds
 * the whole host for its time (0.05 s, on a busy PC seconds): the answer is kept for as long as the same file or folder stands there.
 */
export function shortName(folder, run = spawnSync) {
  if (/^[\\/]{2}/.test(folder)) return null;   // askShort takes only names on a drive
  try {
    let at = folder, id; while (!(id = statSync(at, { bigint: true, throwIfNoEntry: false })) && dirname(at) !== at) at = dirname(at);
    const key = `${folder}|${at}|${id?.dev}:${id?.ino}`; const name = shorts.get(key) ?? askShort(folder, run); if (name) shorts.set(key, name);
    return name;
  } catch { return askShort(folder, run); }
}
function askShort(folder, run) {
  if (!folder || /["*<>|?\0\r\n]/.test(folder)) return null;
  try {
    const r = run('cmd.exe', ['/d', '/c', 'for %I in ("%STRATA_SHORT_PATH%") do @echo %~sI'], {
      encoding: 'utf8',
      windowsHide: true,
      windowsVerbatimArguments: true,
      timeout: 5000,
      env: { ...process.env, STRATA_SHORT_PATH: folder },
    });
    const out = (r.stdout ?? '').trim().split(/\r?\n/).pop();
    return out && /^[A-Za-z]:\\/.test(out) ? out : null;
  } catch { return null; }
}

/** Every spelling the gate compares (pathForm: lower case, forward slashes, no trailing slash except a drive's). */
export function blockedForms(folders, { platform = process.platform, home = homedir(), realpath = p => realpathSync.native(p), short = shortName } = {}) {
  return (folders ?? []).map(folder => {
    const names = new Set([folder]);
    try { names.add(realpath(folder)); } catch { /* not there (yet): its own name still counts */ }
    if (platform === 'win32') { const s = short(folder); if (s) names.add(s); }
    const forms = new Set();
    for (const name of names) {
      const f = pathForm(name).replace(/(.)\/+$/, '$1');
      const drive = /^([a-z]):(\/.*)?$/.exec(f);
      if (drive && !drive[2]) { forms.add(`${drive[1]}:`); forms.add(`/mnt/${drive[1]}`); continue; }   // a whole drive
      forms.add(f);
      if (drive) { forms.add(`/mnt/${drive[1]}${drive[2]}`); forms.add(`/${drive[1]}${drive[2]}`); }
      const h = pathForm(home).replace(/\/+$/, '');
      if (h && (f === h || f.startsWith(`${h}/`))) {
        const rest = f.slice(h.length);
        for (const prefix of ['~', '%userprofile%', '$env:userprofile', '$home', '${env:userprofile}']) forms.add(prefix + rest);
      }
    }
    return { shown: folder, forms: [...forms].filter(Boolean) };
  });
}
