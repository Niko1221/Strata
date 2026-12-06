import './sandbox-start.mjs';    // before the state folder is chosen below
import { migrateSetup } from './setup.mjs';
/** Tiny persisted state for the host: one JSON file under STRATA_HOME. */
import { accessSync, constants, mkdirSync, readFileSync, writeFileSync, existsSync, realpathSync, readdirSync, rmSync, statSync, statfsSync, symlinkSync, utimesSync } from 'node:fs';
import { alignModels, isDriveRoot, libraryFolderFromPick, makeFolder, terminalSettingsFile } from './model-folder.mjs';
import { dirname, isAbsolute, join, parse, relative, resolve } from 'node:path';
import { homedir } from 'node:os';
import { defaultModelDirectory } from './model-directory-default.mjs';
import { detectLinkState, importFromStrata, mergeShared, oldLegacyStateFile, oldSharedSettingsFile, readShared, recordLinkChoice, sharedOverlay, sharedPatchFromApp, sharedSettingsFile } from './shared-settings.mjs';

/**
 * Prefer ~/.strata, the way the packaged app stores its data. Sandboxes and
 * locked-down accounts cannot write to the home directory, so fall back to a
 * folder next to the checkout rather than failing to boot.
 */
function resolveHome() {
  const candidates = [process.env.STRATA_HOME, join(homedir(), '.strata'), join(process.cwd(), '.strata')].filter(
    Boolean,
  );
  for (const dir of candidates) {
    try {
      mkdirSync(join(dir, 'models'), { recursive: true });
      mkdirSync(join(dir, 'data'), { recursive: true });
      return dir;
    } catch {
      /* try the next candidate */
    }
  }
  throw new Error('No writable data directory found — set STRATA_HOME to a writable path');
}

export const HOME = resolveHome();
export const DATA_DIR = join(HOME, 'data');
const STATE_FILE = join(DATA_DIR, 'state.json');
const SHARED_FILE = sharedSettingsFile();
const TERMINAL_FILE = terminalSettingsFile();

/**
 * The legacy app state as it was when this process started (content and
 * times), or null when there was none. The deferred `linked` import runs
 * after boot has already re-saved `state.json` (models.init writes it back
 * with defaults and a fresh mtime), which would otherwise make those
 * synthetic defaults win `importExisting`'s recency arbitration over the
 * Terminal's real sections. The linked import is therefore given this
 * snapshot copy instead of the rewritten file; `importExisting` itself is
 * unchanged.
 */
const LEGACY_SNAPSHOT = (() => {
  try {
    const at = statSync(STATE_FILE);
    return { content: readFileSync(STATE_FILE, 'utf8'), atimeMs: at.atimeMs, mtimeMs: at.mtimeMs };
  } catch { return null; }
})();

/**
 * The frozen legacy evidence every later assessment and the deferred import
 * arbitrate against: a private copy of the startup snapshot (or a path that
 * does not exist when there was no legacy state at startup), refreshed on
 * each start. Detection over HTTP therefore stays stable and truthful after
 * boot's re-save of the live `state.json`, which would otherwise count its
 * synthetic defaults as the app's own choices. Falls back to the live file
 * only if the copy cannot be written.
 */
const FROZEN_STATE_FILE = join(DATA_DIR, '.link-legacy-snapshot.json');
let frozenStateFile = STATE_FILE;
try {
  if (LEGACY_SNAPSHOT) {
    writeFileSync(FROZEN_STATE_FILE, LEGACY_SNAPSHOT.content, { mode: 0o600 });
    utimesSync(FROZEN_STATE_FILE, new Date(LEGACY_SNAPSHOT.atimeMs), new Date(LEGACY_SNAPSHOT.mtimeMs));
  } else {
    rmSync(FROZEN_STATE_FILE, { force: true });
  }
  frozenStateFile = FROZEN_STATE_FILE;
} catch { /* fall back to the live state file */ }

function hasLinkCollection(value) {
  if (Array.isArray(value)) return value.length > 0;
  if (value && typeof value === 'object') return Object.keys(value).length > 0;
  return typeof value === 'string' && value.trim().length > 0;
}

/**
 * True when the Terminal file itself carries configuration worth offering the
 * first-setup choice about: a `data_dir` string, a serving/setup section with
 * a real key beyond the `updated_at`/`writer` bookkeeping, or a non-empty
 * profiles/presets/installs collection.
 */
function hasTerminalConfig(terminal) {
  if (!terminal || typeof terminal !== 'object') return false;
  if (typeof terminal.data_dir === 'string' && terminal.data_dir.trim()) return true;
  if (['serving', 'setup'].some(name => {
    const section = terminal[name];
    return section && typeof section === 'object' && !Array.isArray(section)
      && Object.keys(section).some(key => key !== 'updated_at' && key !== 'writer');
  })) return true;
  return ['profiles', 'presets', 'installs'].some(name => hasLinkCollection(terminal[name]));
}

function usableDataFolder(folder) {
  if (typeof folder !== 'string' || !folder.trim()) return false;
  try { return statSync(folder).isDirectory(); } catch { return false; }
}

/**
 * Read-only link assessment shared by the startup gate and the link-state
 * endpoint. The app/terminal files are read live; the legacy side is frozen
 * at startup (see `frozenStateFile`) so boot's re-save cannot pollute it.
 * `hasExisting` is wider than Task 1's `state` alone: a Terminal holding only
 * profiles/presets/installs, or a usable data folder on either side, is
 * configuration worth offering the first-setup choice about even when
 * detection otherwise reads `none`. This only reads files.
 */
function assessLink() {
  const detected = detectLinkState({ appFile: SHARED_FILE, terminalFile: TERMINAL_FILE, stateFile: frozenStateFile });
  const hasExisting = detected.state === 'existing' || detected.state === 'conflict'
    || ['profiles', 'presets', 'installs'].some(name => hasLinkCollection(detected.terminal?.[name]))
    || usableDataFolder(detected.app?.data_dir) || usableDataFolder(detected.terminal?.data_dir);
  return { ...detected, hasExisting };
}

// The Strats NEVER imports the old Strata setup at startup — recorded or not.
// Importing is a one-time, user-chosen copy into OUR file (see
// `chooseSetupLink`); startup only reads (the frozen legacy snapshot above is
// OUR state file's startup evidence). Old Strata files are never written here,
// and a brand-new install creates no shared file until the user acts.

const DEFAULTS = {
  version: 1,
  setup: { complete: false, flowVersion: 2, step: 1, history: [] },
  installed: {}, // id -> { installedAt, bytes }
  current: null,
  loaded: null,
  beginner: {
    priority: 'balanced',
    contextLength: 'recommended',
    readImages: false,
    gpuIdle: 'never',
  },
  expert: {}, // id -> value
  serving: { otherDevices: false, apiKey: null, pauseServing: false },
  // When the assistant summarises an old part of a chat (Settings -> Chat). null = not chosen: the environment and Strata's own default decide.
  agentChat: { thresholdRatio: null, headroomFraction: null, helperLimitMin: null },
};

function read() {
  try {
    if (!existsSync(STATE_FILE)) return sharedOverlay(structuredClone(DEFAULTS), readShared(SHARED_FILE));
    const parsed = JSON.parse(readFileSync(STATE_FILE, 'utf8'));
    return sharedOverlay({ ...structuredClone(DEFAULTS), ...parsed, setup: migrateSetup(parsed.setup) }, readShared(SHARED_FILE));
  } catch {
    return sharedOverlay(structuredClone(DEFAULTS), readShared(SHARED_FILE));
  }
}

let state = read();
const DEFAULT_MODELS_DIRECTORY=defaultModelDirectory();
/**
 * The model folder for a new install: the saved one, an existing library inside STRATA_HOME, else Documents/Strata/Models. A Documents folder
 * that cannot be made (Controlled folder access, a disconnected share, an offline OneDrive known folder) must not stop the host from starting:
 * the models go to STRATA_HOME/models instead, and `notice` says so in plain words.
 */
export function pickModelsDirectory({ saved, home, preferred, fixedByEnv = false }) {
 if (saved) return { directory: saved, notice: '' };
 const fallback = join(home, 'models');
 let legacy = fallback;
 try { legacy = realpathSync(fallback); } catch { /* the folder is made at start; keep the plain path */ }
 function hasWeights(folder,depth=0){try{return readdirSync(folder,{withFileTypes:true}).some(entry=>entry.isFile()&&/\.(?:gguf|strata)(?:\.part|\.partial)?$/i.test(entry.name)||entry.isDirectory()&&depth<4&&hasWeights(join(folder,entry.name),depth+1));}catch{return false;}}
 // Keep an existing library in place. A new install uses Documents/Strata/Models.
 if (!fixedByEnv && hasWeights(legacy)) return { directory: legacy, notice: '' };
 try {
  mkdirSync(preferred, { recursive: true });
  accessSync(preferred, constants.R_OK | constants.W_OK | constants.X_OK);
  return { directory: realpathSync(preferred), notice: '' };
 } catch (error) {
  return { directory: legacy, notice: `Strata could not use ${preferred} for models (${error.code ?? error.message}), so models go to ${legacy}. You can pick another folder in Settings.` };
 }
}
const MODELS_PICK = pickModelsDirectory({ saved: state.modelsDir, home: HOME, preferred: DEFAULT_MODELS_DIRECTORY, fixedByEnv: !!process.env.STRATA_MODELS_DIR });
/** Plain words for the person when the usual model folder could not be used (empty otherwise). */
export const MODELS_DIR_NOTICE = MODELS_PICK.notice;
if (MODELS_DIR_NOTICE) console.warn(`[strata] ${MODELS_DIR_NOTICE}`);
export let MODELS_DIR = MODELS_PICK.directory;

/** The first-setup link view for `GET /api/setup/link-state`. Read-only: it never imports or writes. */
export function linkStateView() {
  const link = assessLink();
  const declared = folder => (typeof folder === 'string' && folder ? folder : null);
  const dataFolder = usableDataFolder(link.terminal?.data_dir) ? link.terminal.data_dir
    : usableDataFolder(link.app?.data_dir) ? link.app.data_dir
    : declared(link.terminal?.data_dir) ?? declared(link.app?.data_dir);
  return {
    state: link.state,
    clean: link.clean,
    hasExisting: link.hasExisting,
    hasTerminalConfig: hasTerminalConfig(link.terminal),
    hasStrataConfig: link.hasStrataConfig === true,
    ...(dataFolder ? { dataFolder } : {}),
    modelsDir: MODELS_DIR,
  };
}

const LINK_MODES = new Set(['import', 'imported', 'linked', 'separate']);

/** Record the choice, or throw when newest-wins refuses it: a choice that was
 *  not actually recorded must never read as success to the caller. */
function recordLinkOrThrow(mode) {
  const result = recordLinkChoice(mode, { appFile: SHARED_FILE, writer: 'gui' });
  if (result.conflict || !result.changed || result.data?.install_sync?.link_mode !== mode) {
    throw new Error(`could not record the setup link choice (${mode})`);
  }
}

/**
 * Apply the first-run choice. Writes go ONLY to our file (`SHARED_FILE`):
 * old Strata files (old shared settings, Terminal settings, old legacy state)
 * are read as import sources and never modified. `separate` records only.
 * `import` (alias `linked`) copies the old setup into our file via
 * `importFromStrata` — no files move; the newest usable `data_dir` pointer is
 * copied, never synced back — and records `link_mode: 'imported'` in the same
 * write. Failures throw and record nothing. Throws on an unknown mode first.
 */
export function chooseSetupLink(mode) {
  if (!LINK_MODES.has(mode)) throw new Error(`link mode must be 'import' or 'separate', got ${JSON.stringify(mode)}`);
  const recorded = readShared(SHARED_FILE)?.install_sync?.link_mode;
  if (recorded === 'imported' || recorded === 'linked') return linkStateView(); // settled: never import twice
  if (recorded === 'separate') throw new Error('a setup choice is already recorded (separate)');
  if (mode === 'separate') {
    recordLinkOrThrow('separate');
    return linkStateView();
  }
  importFromStrata({ appFile: SHARED_FILE, terminalFile: TERMINAL_FILE, oldAppFile: oldSharedSettingsFile(), oldStateFile: oldLegacyStateFile() });
  if (readShared(SHARED_FILE)?.install_sync?.link_mode !== 'imported') {
    throw new Error('could not record the setup import choice');
  }
  state = sharedOverlay(state, readShared(SHARED_FILE));
  return linkStateView();
}

/** Native setup writes weights to data_dir/models. Keep its data root one level up. */
export function nativeDataDirectory(input) {
 if(!input||!existsSync(input))return input;
 if(MODELS_DIR_NOTICE)return input;
 const root=realpathSync(input),legacy=realpathSync(join(HOME,'models'));
 // Retained legacy libraries are model folders too, not native data roots.
 // A named data root satisfies the installer's guard; its alias leaves weights in place.
 if(root===legacy){
  const data=join(HOME,'Strata-data'),nativeModels=join(data,'models');
  mkdirSync(data,{recursive:true});
  // Unlike a fresh default, a retained library must not fall back to an empty folder if linking fails.
  if(!existsSync(nativeModels))symlinkSync(process.platform==='win32'?root:relative(data,root),nativeModels,process.platform==='win32'?'junction':'dir');
  const a=statSync(nativeModels,{bigint:true}),b=statSync(root,{bigint:true});
  if(realpathSync(nativeModels)!==root&&!(a.ino&&a.ino===b.ino&&a.dev===b.dev))throw new Error('The model folder conflicts with another library. Choose a different folder.');
  return data;
 }
 if(process.env.STRATA_MODELS_DIR||!existsSync(DEFAULT_MODELS_DIRECTORY)||root!==realpathSync(DEFAULT_MODELS_DIRECTORY))return input;
 const data=dirname(root);
 // `models` and `Models` are one folder on Windows and macOS; where they are not (Linux) a link makes them one, and where no link can be made (exFAT, a share) models go in `models`.
 alignModels(data,root);
 return data;
}

/** Existing folders only: a mistyped or disconnected drive must never become a new empty library. */
export function validateModelsDirectory(input) {
  if (typeof input !== 'string' || !input.trim() || input.includes('\0')) throw new Error('Enter a model directory.');
  const path = input.trim().replace(/^~(?=$|[\\/])/, homedir());
  if (!isAbsolute(path)) throw new Error('Enter the full path to an existing folder.');
  let directory;
  try {
    directory = realpathSync(path);
    if (!statSync(directory).isDirectory()) throw new Error();
    accessSync(directory, constants.R_OK | constants.W_OK | constants.X_OK);
  } catch { throw new Error('This folder is unavailable or not writable. Check the path and folder permissions.'); }
  // A whole drive (D:\) is not filled with models: D:\Strata\Models is made and used.
  if (isDriveRoot(directory)) directory = realpathSync(makeFolder(libraryFolderFromPick(directory).path));
  const data = realpathSync(DATA_DIR);
  const contains = (parent, child) => { const r = relative(parent, child); return !r || !r.startsWith('..') && !isAbsolute(r); };
  if (directory === parse(directory).root || contains(directory, data) || contains(data, directory)) throw new Error('Choose a separate folder for models, outside Strata’s app data.');
  return resolve(directory);
}

export function changeModelsDirectory(directory) {
  const next = validateModelsDirectory(directory);
  if (next === MODELS_DIR) return false;
  const installedByDirectory = { ...state.installedByDirectory, [MODELS_DIR]: state.installed ?? {} };
  const updated = { ...state, modelsDir: next, installedByDirectory, installed: installedByDirectory[next] ?? {}, current: null, loaded: null };
  // Commit the preference before exposing it; a persistence error leaves the old library active.
  writeFileSync(STATE_FILE, JSON.stringify(updated, null, 2));
  state = updated; MODELS_DIR = next;
  return true;
}

export function get() {
  return state;
}

export function save() {
  try {
    writeFileSync(STATE_FILE, JSON.stringify(state, null, 2));
  } catch (err) {
    console.error('[strata] could not persist state:', err.message);
  }
}

export function update(patch) {
  const shared = sharedPatchFromApp(patch);
  if (Object.keys(shared).length) {
    try { mergeShared(SHARED_FILE, shared, 'gui'); }
    catch (error) { console.warn(`[strata] could not write shared settings: ${error.message}`); }
  }
  state = sharedOverlay({ ...state, ...patch }, readShared(SHARED_FILE));
  save();
  return state;
}

export function diskFreeGb(path = HOME) {
  try {
    const s = statfsSync(path);
    return (s.bavail * s.bsize) / 1024 ** 3;
  } catch {
    return 0;
  }
}

export function diskTotalGb(path = HOME) {
  try {
    const s = statfsSync(path);
    return (s.blocks * s.bsize) / 1024 ** 3;
  } catch {
    return 0;
  }
}
