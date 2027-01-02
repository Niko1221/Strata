/**
 * A host started with a relocated profile (a sandbox, a QA run, a test) must not touch the real one.
 *
 * The packaged host takes its state from STRATA_HOME (default ~/.strata), its models folder and its chat workspace from the user's Documents folder
 * (<Documents>\Strata\Models and \Workspace, Documents as the SYSTEM names it, not as the environment says), and Control's data folder from STRATA_DATA_DIR.
 * A start with only some of these pinned (owner\sandbox.cmd pins LOCALAPPDATA, APPDATA, STRATA_DATA_DIR and STRATA_COMPONENTS_DIR) used to read and write the
 * real ~/.strata and the real Documents\Strata (INCIDENT-0224-owner-data).
 *
 * Rule: when the process runs with a relocated profile (Windows: LOCALAPPDATA, APPDATA or USERPROFILE is not the account's own; elsewhere HOME or an XDG
 * folder is not; or STRATA_SANDBOX=1), a folder the host owns that the person did not pin and that would still be the real profile's (the state folder, the
 * Documents folder the models and the workspace go under) is derived next to Strata's data folder and exported into the environment, so Control, the engine and
 * every module read the same answer; and the start is REFUSED when any folder, pinned or derived, would still be inside the real profile's Strata folders.
 * A normal start (nothing relocated) is not touched, and neither is a relocated one whose folders are already elsewhere.
 */
import { homedir, userInfo } from 'node:os';
import { win32, posix } from 'node:path';
import { execFileSync } from 'node:child_process';
import { documentsFolder } from './model-directory-default.mjs';

function readShellFolderFromReg(valueName, env = process.env) {
  try {
    const out = execFileSync('reg.exe', ['query', 'HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\User Shell Folders', '/v', valueName], { encoding: 'utf8', timeout: 3000, windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] });
    const re = new RegExp(`^\\s*${valueName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\s+REG_(?:EXPAND_)?SZ\\s+(.+?)\\s*$`, 'mi');
    const raw = re.exec(out)?.[1];
    if (!raw) return null;
    const realHome = (() => { try { return userInfo().homedir; } catch { return env.USERPROFILE || ''; } })();
    const expanded = raw.replace(/%([^%]+)%/g, (all, name) => {
      const up = name.toUpperCase();
      if (up === 'USERPROFILE' && realHome) return realHome;
      return env[name] ?? env[up] ?? all;
    });
    return !expanded.includes('%') && win32.isAbsolute(expanded) ? expanded : null;
  } catch { return null; }
}

/** Windows: the Roaming and Local AppData folders as the SYSTEM names them (Tauri SHGetKnownFolderPath env hints or reg.exe, zero PowerShell). */
export function windowsKnownFolders(env = process.env) {
  const fromAppData = String(env?.STRATA_KNOWN_APPDATA ?? '').trim();
  const fromLocal = String(env?.STRATA_KNOWN_LOCALAPPDATA ?? '').trim();
  const appData = win32.isAbsolute(fromAppData) ? fromAppData : readShellFolderFromReg('AppData', env);
  const localAppData = win32.isAbsolute(fromLocal) ? fromLocal : readShellFolderFromReg('Local AppData', env);
  return { appData: appData || null, localAppData: localAppData || null };
}

const TRUE = new Set(['1', 'true', 'yes', 'on']);

/** The account's real home and the Strata folders in it, from the system's own answer (os.userInfo), not from the environment. */
export function realProfile({ platform = process.platform, home = (() => { try { return userInfo().homedir; } catch { return homedir(); } })(), documents, known = null } = {}) {
  const p = platform === 'win32' ? win32 : posix;
  const folders = [p.join(home, '.strata')];
  if (platform === 'win32') {
    folders.push(p.join(home, 'AppData', 'Local', 'Strata'), p.join(home, 'AppData', 'Roaming', 'Strata'));
    if (known?.localAppData) folders.push(p.join(known.localAppData, 'Strata'));      // the account's own folders when Windows redirects them
    if (known?.appData) folders.push(p.join(known.appData, 'Strata'));
  }
  else if (platform === 'darwin') folders.push(p.join(home, 'Library', 'Application Support', 'Strata'));
  else folders.push(p.join(home, '.local', 'share', 'strata'), p.join(home, '.config', 'strata'));
  const standard = p.join(home, 'Documents');
  const docs = documents ?? standard;
  folders.push(p.join(docs, 'Strata'));
  if (docs !== standard) folders.push(p.join(standard, 'Strata'));
  return { platform, home, documents: docs, folders, known };
}

const norm = (platform, value) => {
  const text = (platform === 'win32' ? win32 : posix).resolve(String(value));
  return platform === 'win32' ? text.toLowerCase() : text;
};
const inside = (platform, child, parent) => {
  const s = platform === 'win32' ? '\\' : '/', c = norm(platform, child), q = norm(platform, parent);
  return c === q || c.startsWith(q.endsWith(s) ? q : q + s);
};
const insideReal = (real, value) => real.folders.find(folder => inside(real.platform, value, folder)) ?? null;

/** True when the process runs with a relocated profile: a sandbox, a QA run or a test, or STRATA_SANDBOX=1. */
export function isRelocated(env, real) {
  if (TRUE.has(String(env.STRATA_SANDBOX ?? '').trim().toLowerCase())) return true;
  const p = real.platform === 'win32' ? win32 : posix;
  const differs = (value, expected) => !!value && norm(real.platform, value) !== norm(real.platform, expected);
  if (real.platform === 'win32') {
    return differs(env.LOCALAPPDATA, real.known?.localAppData ?? p.join(real.home, 'AppData', 'Local')) || differs(env.APPDATA, real.known?.appData ?? p.join(real.home, 'AppData', 'Roaming')) || differs(env.USERPROFILE, real.home);
  }
  return differs(env.HOME, real.home) || differs(env.XDG_DATA_HOME, p.join(real.home, '.local', 'share')) || differs(env.XDG_CONFIG_HOME, p.join(real.home, '.config'));
}

/**
 * The layout of a relocated start: what to export into the environment and what is wrong.
 * { relocated, base, derived: {NAME: value}, folders: {NAME: value}, problems: [text] }
 * `documents(env)`: the Documents folder the host would use for these variables (default: model-directory-default's documentsFolder).
 */
export function sandboxLayout(env = process.env, real = realProfile(), { documents = e => documentsFolder({ env: e }) } = {}) {
  if (!isRelocated(env, real)) return { relocated: false, base: null, derived: {}, folders: {}, problems: [] };
  const p = real.platform === 'win32' ? win32 : posix;
  const local = env.LOCALAPPDATA || env.XDG_DATA_HOME || env.HOME;
  const base = env.STRATA_DATA_DIR || (local ? p.join(local, env.LOCALAPPDATA ? 'Strata' : 'strata') : null);
  const derived = {};
  const want = (name, value) => { if (!env[name] && !derived[name] && value) derived[name] = value; };
  const userHome = env.USERPROFILE || env.HOME || real.home;
  // the state folder: STRATA_HOME, else ~/.strata of whatever home the environment names
  if (!env.STRATA_HOME && base && insideReal(real, p.join(userHome, '.strata'))) want('STRATA_HOME', p.join(base, 'host'));
  // Documents, which the models folder and the chat workspace are under: the system's Documents folder, unless STRATA_DOCUMENTS_DIR names one
  let docs;
  try { docs = env.STRATA_DOCUMENTS_DIR || documents(env); } catch { docs = null; }
  if (!env.STRATA_DOCUMENTS_DIR && base && docs && insideReal(real, p.join(docs, 'Strata'))) want('STRATA_DOCUMENTS_DIR', p.join(base, 'Documents'));
  const effectiveDocs = env.STRATA_DOCUMENTS_DIR || derived.STRATA_DOCUMENTS_DIR || docs;
  const folders = {};
  for (const name of ['STRATA_HOME', 'STRATA_DATA_DIR', 'STRATA_COMPONENTS_DIR', 'STRATA_MODELS_DIR', 'STRATA_WORKSPACE']) {
    const value = env[name] || derived[name];
    if (value) folders[name] = value;
  }
  if (!folders.STRATA_HOME) folders.STRATA_HOME = p.join(userHome, '.strata');
  if (!folders.STRATA_MODELS_DIR && effectiveDocs) folders.STRATA_MODELS_DIR = p.join(effectiveDocs, 'Strata', 'Models');
  if (!folders.STRATA_WORKSPACE && effectiveDocs) folders.STRATA_WORKSPACE = p.join(effectiveDocs, 'Strata', 'Workspace');
  const problems = [];
  for (const [name, value] of Object.entries(folders)) {
    const hit = insideReal(real, value);
    if (hit) problems.push(`${name}=${value} is inside the real Strata folder ${hit}`);
  }
  return { relocated: true, base, derived, folders, problems };
}

/**
 * Called once at the start of the host, before anything reads its folders: exports the derived folders into `env` and refuses (throws) when a
 * folder of a relocated start would still be the real profile's. Returns the layout (relocated: false: nothing was changed).
 */
export function applySandboxLayout(env = process.env, real = null, options = {}) {
  if (!real) {                                                   // the real Documents folder (the system's answer, OneDrive redirects included) is only asked for when the start is relocated
    const first = realProfile();
    if (!isRelocated(env, first)) return { relocated: false, base: null, derived: {}, folders: {}, problems: [] };
    /* #7768: APPDATA / LOCALAPPDATA that differ from <home>\AppData\... may be the account's own redirected folders: ask Windows before calling this a sandbox. */
    let known = null;
    if (first.platform === 'win32') {
      try { known = (options.knownFolders ?? windowsKnownFolders)(); } catch { known = null; }
      if (known && !isRelocated(env, realProfile({ home: first.home, known }))) return { relocated: false, base: null, derived: {}, folders: {}, problems: [] };
    }
    let docs; try { docs = (options.realDocuments ?? (() => documentsFolder({ env: {}, home: first.home })))(); } catch { docs = undefined; }   // the account's own home, not the relocated $HOME
    real = realProfile({ documents: docs, known });
  }
  const layout = sandboxLayout(env, real, options);
  if (!layout.relocated) return layout;
  if (layout.problems.length) {
    throw new Error('Strata was started with a relocated profile (a sandbox), but its own folders would still be the real ones, so it did not start: '
      + layout.problems.join('; ') + '. Pin STRATA_HOME and STRATA_DOCUMENTS_DIR (or STRATA_MODELS_DIR and STRATA_WORKSPACE), or STRATA_DATA_DIR, inside the sandbox.');
  }
  for (const [name, value] of Object.entries(layout.derived)) env[name] = value;
  return layout;
}
