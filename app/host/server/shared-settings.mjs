/**
 * The settings the desktop app and the Terminal share.
 *
 * `app-settings.json` is the one file both front ends write. It holds only
 * allow-listed sections (`serving`, `setup`, `install_sync`) plus the data
 * folder/install records that already lived there. Chats, agent sessions and
 * attachments are never read or copied by this module.
 *
 * Each section carries `updated_at` and `writer`, so a slow writer cannot
 * replace a choice made later. Writes are read-modify-write, atomic, 0600.
 */
import { chmodSync, copyFileSync, existsSync, mkdirSync, readFileSync, renameSync, statSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { terminalSettingsFile } from './model-folder.mjs';

export const SCHEMA_VERSION = 1;
export const SHARED_SECTIONS = new Set(['serving', 'setup', 'install_sync']);
const ALLOWED_STATE_KEYS = new Set(['serving', 'setup', 'beginner']);

export function sharedSettingsFile(env = process.env, platform = process.platform) {
  if (env.STRATA_SETTINGS_FILE) return env.STRATA_SETTINGS_FILE;
  if (platform === 'win32') {
    const base = env.LOCALAPPDATA || join(homedir(), 'AppData', 'Local');
    return join(base, 'Strata', 'app-settings.json');
  }
  return join(env.XDG_DATA_HOME || join(homedir(), '.local', 'share'), 'strata', 'app-settings.json');
}

export function legacyStateFile(env = process.env, platform = process.platform) {
  const home = env.STRATA_HOME || join(homedir(), platform === 'win32' ? 'AppData' : '.strata');
  return join(home, 'data', 'state.json');
}

/**
 * The OLD Strata app's shared settings file, wherever it lives — ignoring
 * `STRATA_SETTINGS_FILE` (which, in The Strats, names OUR file). Read-only
 * detection/import source only; The Strats never writes here. The
 * `STRATA_OLD_SHARED_SETTINGS_FILE` override exists for tests/scratch runs.
 */
export function oldSharedSettingsFile(env = process.env, platform = process.platform) {
  if (env.STRATA_OLD_SHARED_SETTINGS_FILE) return env.STRATA_OLD_SHARED_SETTINGS_FILE;
  if (platform === 'win32') {
    const base = env.LOCALAPPDATA || join(homedir(), 'AppData', 'Local');
    return join(base, 'Strata', 'app-settings.json');
  }
  return join(env.XDG_DATA_HOME || join(homedir(), '.local', 'share'), 'strata', 'app-settings.json');
}

/** The OLD Strata app's legacy state file (~/.strata/data/state.json), ignoring our `STRATA_HOME`. */
export function oldLegacyStateFile(env = process.env, platform = process.platform) {
  if (env.STRATA_OLD_STATE_FILE) return env.STRATA_OLD_STATE_FILE;
  return join(homedir(), platform === 'win32' ? 'AppData' : '.strata', 'data', 'state.json');
}

function readJson(file) {
  try {
    const parsed = JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

export function readShared(file = sharedSettingsFile(), fallback = {}) {
  const data = readJson(file);
  return Object.keys(data).length ? data : structuredClone(fallback);
}

function sectionTime(section) {
  if (!section || typeof section !== 'object') return 0;
  const value = Number(section.updated_at);
  return Number.isFinite(value) && value > 0 ? value : 0;
}

function writeShared(file, data) {
  mkdirSync(dirname(file), { recursive: true });
  const temp = `${file}.${process.pid}.tmp`;
  writeFileSync(temp, JSON.stringify(data, null, 2) + '\n', { mode: 0o600 });
  try { chmodSync(temp, 0o600); } catch { /* tmp is already 0600 on a normal account */ }
  renameSync(temp, file);
}

/**
 * Merge allow-listed sections into the shared file. A section whose saved
 * `updated_at` is newer than this writer's clock is left alone.
 */
export function mergeShared(file, patch, writer, now = Date.now() / 1000) {
  const current = readJson(file);
  const next = { ...current, schema_version: Number(current.schema_version) || SCHEMA_VERSION };
  let changed = false, conflict = false;
  for (const [name, value] of Object.entries(patch ?? {})) {
    if (!SHARED_SECTIONS.has(name) || !value || typeof value !== 'object' || Array.isArray(value)) continue;
    const existing = current[name] && typeof current[name] === 'object' ? current[name] : {};
    if (sectionTime(existing) > now) { conflict = true; continue; }
    next[name] = { ...existing, ...value, updated_at: now, writer };
    changed = true;
  }
  if (!changed) return { data: current, changed, conflict };
  next.updated_at = Math.max(Number(current.updated_at) || 0, now);
  writeShared(file, next);
  return { data: next, changed, conflict };
}

function camelServing(section) {
  if (!section || typeof section !== 'object') return null;
  const out = {};
  if (typeof section.api_key === 'string' || section.api_key === null) out.apiKey = section.api_key;
  if (typeof section.pause_serving === 'boolean') out.pauseServing = section.pause_serving;
  if (typeof section.other_devices === 'boolean') out.otherDevices = section.other_devices;
  if (Number.isFinite(Number(section.port))) out.port = Number(section.port);
  if (typeof section.last_model === 'string') out.lastModel = section.last_model;
  if (typeof section.last_profile === 'string') out.lastProfile = section.last_profile;
  if (Number.isFinite(Number(section.updated_at))) out.updatedAt = Number(section.updated_at);
  return out;
}

function camelSetup(section) {
  if (!section || typeof section !== 'object') return null;
  const out = {};
  if (typeof section.complete === 'boolean') out.complete = section.complete;
  if (Number.isFinite(Number(section.flow_version))) out.flowVersion = Number(section.flow_version);
  if (Number.isFinite(Number(section.step))) out.step = Number(section.step);
  if (typeof section.priority === 'string') out.priority = section.priority;
  if (typeof section.context_length === 'string') out.contextLength = section.context_length;
  if (typeof section.read_images === 'boolean') out.readImages = section.read_images;
  if (typeof section.gpu_idle === 'string') out.gpuIdle = section.gpu_idle;
  return out;
}

/** The app's state with shared choices laid over its private state. Never mutates `state`. */
export function sharedOverlay(state, shared = readShared()) {
  const out = structuredClone(state ?? {});
  const serving = camelServing(shared?.serving);
  if (serving) out.serving = { ...(out.serving ?? {}), ...serving };
  const setup = camelSetup(shared?.setup);
  if (setup) {
    out.beginner = { ...(out.beginner ?? {}) };
    for (const key of ['priority', 'contextLength', 'readImages', 'gpuIdle']) if (key in setup) out.beginner[key] = setup[key];
    out.setup = { ...(out.setup ?? {}) };
    for (const key of ['complete', 'flowVersion', 'step']) if (key in setup) out.setup[key] = setup[key];
  }
  if (shared?.install_sync) out.installSync = shared.install_sync;
  return out;
}

/** Only the shared half of the app's serving/setup objects, in the file's snake_case. */
export function sharedPatchFromApp(patch) {
  const out = {};
  if (patch?.serving && typeof patch.serving === 'object') {
    const s = {};
    if ('apiKey' in patch.serving) s.api_key = patch.serving.apiKey;
    if ('pauseServing' in patch.serving) s.pause_serving = !!patch.serving.pauseServing;
    if ('otherDevices' in patch.serving) s.other_devices = !!patch.serving.otherDevices;
    if ('lastModel' in patch.serving) s.last_model = patch.serving.lastModel;
    if ('lastProfile' in patch.serving) s.last_profile = patch.serving.lastProfile;
    if ('port' in patch.serving) s.port = Number(patch.serving.port);
    out.serving = s;
  }
  if (patch?.setup || patch?.beginner) {
    const s = {};
    const setup = patch.setup ?? {}, beginner = patch.beginner ?? {};
    for (const key of ['complete', 'step']) if (key in setup) s[key] = setup[key];
    if ('flowVersion' in setup) s.flow_version = setup.flowVersion;
    for (const key of ['priority', 'contextLength', 'readImages', 'gpuIdle']) {
      if (key in beginner) s[{ priority: 'priority', contextLength: 'context_length', readImages: 'read_images', gpuIdle: 'gpu_idle' }[key]] = beginner[key];
    }
    out.setup = s;
  }
  return out;
}

function backupFile(file, now) {
  const stamp = Math.floor(now);
  let out = `${file}.backup-${stamp}.json`;
  for (let n = 1; existsSync(out); n++) out = `${file}.backup-${stamp}-${n}.json`;
  mkdirSync(dirname(file), { recursive: true });
  try { copyFileSync(file, out); chmodSync(out, 0o600); }
  catch { writeFileSync(out, JSON.stringify(readJson(file), null, 2) + '\n', { mode: 0o600 }); }
  return out;
}

function stateSectionTime(file) {
  try { return statSync(file).mtimeMs / 1000; } catch { return 0; }
}

function legacyPatch(state) {
  const serving = {};
  if (state?.serving && typeof state.serving === 'object') {
    if ('apiKey' in state.serving) serving.api_key = state.serving.apiKey;
    if ('pauseServing' in state.serving) serving.pause_serving = !!state.serving.pauseServing;
    if ('otherDevices' in state.serving) serving.other_devices = !!state.serving.otherDevices;
    if ('lastModel' in state.serving) serving.last_model = state.serving.lastModel;
    if ('lastProfile' in state.serving) serving.last_profile = state.serving.lastProfile;
    if ('updated_at' in state.serving) serving.updated_at = state.serving.updated_at;
  }
  const setup = {};
  if (state?.setup && typeof state.setup === 'object') {
    for (const key of ['complete', 'step']) if (key in state.setup) setup[key] = state.setup[key];
    if ('flowVersion' in state.setup) setup.flow_version = state.setup.flowVersion;
    if ('updated_at' in state.setup) setup.updated_at = state.setup.updated_at;
  }
  if (state?.beginner && typeof state.beginner === 'object') {
    for (const key of ['priority', 'contextLength', 'readImages', 'gpuIdle']) {
      if (key in state.beginner) setup[{ priority: 'priority', contextLength: 'context_length', readImages: 'read_images', gpuIdle: 'gpu_idle' }[key]] = state.beginner[key];
    }
  }
  return { serving: Object.keys(serving).length ? serving : null, setup: Object.keys(setup).length ? setup : null };
}

/**
 * One-time, merge-by-recency import of the old app `state.json` and the
 * Terminal's settings into the shared file. Only allow-listed keys are read
 * from `state.json`; chats can never be copied because they are never visited.
 */
export function importExisting({ appFile = sharedSettingsFile(), terminalFile = terminalSettingsFile(), stateFile = legacyStateFile(), now = Date.now() / 1000 } = {}) {
  const app = readJson(appFile);
  if (app.install_sync?.imported_at) return { imported: false, backup: app.install_sync.backup ?? null, conflicts: [] };
  const terminal = readJson(terminalFile);
  const state = readJson(stateFile);
  const legacy = legacyPatch(state);
  const legacyAt = stateSectionTime(stateFile);
  const out = { ...app, schema_version: Number(app.schema_version) || SCHEMA_VERSION };
  const conflicts = [];
  let imported = false;

  for (const name of ['serving', 'setup']) {
    const existing = app[name] && typeof app[name] === 'object' ? app[name] : {};
    const candidates = [];
    if (legacy[name]) {
      // The old app state has no per-section time. Once the shared file has a
      // timestamped section, unrelated later state writes (chats, tasks) must
      // not make that stale block win.
      const when = sectionTime(legacy[name]) || (sectionTime(existing) ? 0 : legacyAt);
      candidates.push({ from: 'gui', at: when, value: legacy[name] });
    }
    if (terminal[name] && typeof terminal[name] === 'object') candidates.push({ from: 'cli', at: sectionTime(terminal[name]), value: terminal[name] });
    if (!candidates.length) continue;
    candidates.sort((a, b) => b.at - a.at);
    const winner = candidates[0];
    if (winner.at > sectionTime(existing)) {
      out[name] = { ...existing, ...winner.value, updated_at: winner.at, writer: winner.from };
      if (sectionTime(existing)) conflicts.push({ section: name, kept: winner.from, replaced_at: sectionTime(existing) });
      imported = true;
    }
  }

  // The Terminal's saved profiles/presets are configuration, not chat. Keep
  // them only when the app has none, so a stale copy never replaces the app's.
  for (const name of ['profiles', 'presets', 'installs']) {
    if (terminal[name] !== undefined && out[name] === undefined) { out[name] = structuredClone(terminal[name]); imported = true; }
  }

  const backup = backupFile(appFile, now);
  out.install_sync = {
    ...(out.install_sync ?? {}),
    imported_from: terminalFile && existsSync(terminalFile) ? 'cli+gui' : 'gui',
    imported_at: now,
    legacy_state_at: legacyAt,
    backup,
  };
  out.updated_at = Math.max(Number(out.updated_at) || 0, now);
  writeShared(appFile, out);
  return { imported, backup, conflicts };
}

/**
 * The Strats one-time import FROM the old Strata setup INTO OUR file only.
 * Sources (all read-only): the old shared settings file, the Terminal settings
 * file, and the old legacy state (allow-listed keys only). serving/setup win
 * by recency; profiles/presets/installs copy only when ours has none; the
 * data_dir pointer becomes the newest USABLE (existing) folder among the old
 * shared/terminal files. Old files are never written. Records
 * `link_mode: 'imported'` in OUR file. Throws on write failure.
 */
export function importFromStrata({ appFile = sharedSettingsFile(), terminalFile = terminalSettingsFile(), oldAppFile = oldSharedSettingsFile(), oldStateFile = oldLegacyStateFile(), now = Date.now() / 1000 } = {}) {
  const ours = readJson(appFile);
  const oldApp = readJson(oldAppFile);
  const terminal = readJson(terminalFile);
  const state = readJson(oldStateFile);
  const legacy = legacyPatch(state);
  const legacyAt = stateSectionTime(oldStateFile);
  const out = { ...ours, schema_version: Number(ours.schema_version) || SCHEMA_VERSION };
  const conflicts = [];

  for (const name of ['serving', 'setup']) {
    const existing = ours[name] && typeof ours[name] === 'object' ? ours[name] : {};
    const candidates = [];
    if (legacy[name]) {
      const when = sectionTime(legacy[name]) || (sectionTime(existing) ? 0 : legacyAt);
      candidates.push({ from: 'gui', at: when, value: legacy[name] });
    }
    if (terminal[name] && typeof terminal[name] === 'object') candidates.push({ from: 'cli', at: sectionTime(terminal[name]), value: terminal[name] });
    if (oldApp[name] && typeof oldApp[name] === 'object') candidates.push({ from: oldApp[name].writer || 'gui', at: sectionTime(oldApp[name]), value: oldApp[name] });
    if (!candidates.length) continue;
    candidates.sort((a, b) => b.at - a.at);
    const winner = candidates[0];
    if (winner.at > sectionTime(existing)) {
      out[name] = { ...existing, ...winner.value, updated_at: winner.at, writer: winner.from };
      if (sectionTime(existing)) conflicts.push({ section: name, kept: winner.from, replaced_at: sectionTime(existing) });
    }
  }

  for (const name of ['profiles', 'presets', 'installs']) {
    if (out[name] !== undefined) continue;
    const source = terminal[name] !== undefined ? terminal[name] : oldApp[name];
    if (source !== undefined) out[name] = structuredClone(source);
  }

  const folderEntry = (data, file) => {
    if (typeof data?.data_dir !== 'string' || !data.data_dir) return null;
    let at = Number(data.data_dir_at);
    if (!Number.isFinite(at) || at <= 0) { try { at = statSync(file).mtimeMs / 1000; } catch { at = 0; } }
    let usable = false;
    try { usable = statSync(data.data_dir).isDirectory(); } catch { usable = false; }
    return { folder: data.data_dir, at, usable };
  };
  const folders = [folderEntry(oldApp, oldAppFile), folderEntry(terminal, terminalFile)].filter(e => e && e.usable);
  folders.sort((a, b) => b.at - a.at);
  if (folders.length) { out.data_dir = folders[0].folder; out.data_dir_at = folders[0].at; }

  const backup = backupFile(appFile, now);
  out.install_sync = {
    ...(out.install_sync ?? {}),
    imported_from: 'strata',
    imported_at: now,
    legacy_state_at: legacyAt,
    backup,
    link_mode: 'imported',
    link_source: 'gui',
    link_recorded_at: now,
  };
  out.updated_at = Math.max(Number(out.updated_at) || 0, now);
  writeShared(appFile, out);
  return { imported: true, backup, conflicts };
}

const LINK_MODES = new Set(['linked', 'imported', 'separate']);

/** The stored mode for a requested one: the old sync-era `linked` now means a one-time `imported`. */
function normalizeLinkMode(mode) {
  if (mode === 'linked' || mode === 'import' || mode === 'imported') return 'imported';
  return mode;
}

/** A side carries a choice of its own when it names a data folder or a serving/setup section with a real key
 *  (a section holding only `updated_at`/`writer` carries no choice). `install_sync` is shared bookkeeping,
 *  not a side's own choice, so it never counts here. */
function hasOwnSettings(data) {
  if (!data || typeof data !== 'object') return false;
  if (typeof data.data_dir === 'string' && data.data_dir.trim()) return true;
  return ['serving', 'setup'].some(name => {
    const section = data[name];
    return section && typeof section === 'object' && !Array.isArray(section) &&
      Object.keys(section).some(key => key !== 'updated_at' && key !== 'writer');
  });
}

function hasLegacyOwn(state) {
  const legacy = legacyPatch(state);
  return Boolean((legacy.serving && Object.keys(legacy.serving).length) || (legacy.setup && Object.keys(legacy.setup).length));
}

function sameDataDir(a, b) {
  return resolve(a).toLowerCase() === resolve(b).toLowerCase();
}

function recordedLinkMode(...datas) {
  for (const data of datas) {
    const mode = data?.install_sync?.link_mode;
    if (LINK_MODES.has(mode)) return normalizeLinkMode(mode);
  }
  return null;
}

function hasCollectionConfig(data) {
  return ['profiles', 'presets', 'installs'].some(name => {
    const value = data?.[name];
    return Array.isArray(value) ? value.length > 0 : value && typeof value === 'object' ? Object.keys(value).length > 0 : typeof value === 'string' && value.trim().length > 0;
  });
}

/**
 * First-setup link state, read-only: this never creates, modifies or backs up
 * any file. `clean` is true when the app/shared side has no choice of its own
 * (no own serving/setup section and no own `data_dir`, in the shared file or
 * the legacy app state), so an existing Terminal setup can be linked to
 * without losing one. A recorded `install_sync.link_mode` already answers the
 * question and wins over every other signal, including differing `data_dir`s.
 */
export function detectLinkState({ appFile = sharedSettingsFile(), terminalFile = terminalSettingsFile(), stateFile = legacyStateFile(), oldAppFile = oldSharedSettingsFile(), oldStateFile = oldLegacyStateFile() } = {}) {
  const app = readJson(appFile);
  const terminal = readJson(terminalFile);
  const state = stateFile ? readJson(stateFile) : {};
  // Our recorded choice lives in OUR file only (never read from the Terminal file).
  const mode = recordedLinkMode(app);
  const appOwn = hasOwnSettings(app) || hasLegacyOwn(state);
  const terminalOwn = hasOwnSettings(terminal);
  // Old Strata config worth offering an import for (read-only): the old shared
  // file's own sections/data_dir/collections, the Terminal file, or the old
  // legacy state's own serving/setup.
  const oldApp = oldAppFile ? readJson(oldAppFile) : {};
  const oldState = oldStateFile ? readJson(oldStateFile) : {};
  const hasStrataConfig = hasOwnSettings(oldApp) || hasCollectionConfig(oldApp)
    || terminalOwn || hasCollectionConfig(terminal) || hasLegacyOwn(oldState);
  let stateName;
  if (mode) stateName = mode;
  else if (typeof app.data_dir === 'string' && app.data_dir && typeof terminal.data_dir === 'string' && terminal.data_dir && !sameDataDir(app.data_dir, terminal.data_dir)) stateName = 'conflict';
  else if (appOwn && terminalOwn) stateName = 'conflict';
  else if (appOwn || terminalOwn) stateName = 'existing';
  else stateName = 'none';
  return { state: stateName, clean: !appOwn, app, terminal, hasStrataConfig };
}

/**
 * Record the first-setup choice. The only writer in this pair: it merges only
 * `install_sync` (`link_mode`, `link_source`, `link_recorded_at`, plus the
 * section `writer`/`updated_at` the merge stamps) through the existing atomic
 * path, so a newer recorded choice still beats a stale writer. No backup.
 */
export function recordLinkChoice(mode, { appFile = sharedSettingsFile(), writer = 'gui', now = Date.now() / 1000 } = {}) {
  const stored = normalizeLinkMode(mode);
  if (!LINK_MODES.has(stored)) throw new Error(`link mode must be 'imported' or 'separate', got ${JSON.stringify(mode)}`);
  return mergeShared(appFile, { install_sync: { link_mode: stored, link_source: writer, link_recorded_at: now } }, writer, now);
}
