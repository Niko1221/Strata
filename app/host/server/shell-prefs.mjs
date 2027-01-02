/**
 * The desktop shell's own choices, kept in <Strata data folder>/shell-prefs.json (#3402, #3477): the shell reads the file when it starts
 * (the port it asks for, whether closing the window keeps Strata in the tray, the language of the tray menu), before any page exists.
 * The page changes them through the host (POST /api/shell/prefs); a change of the port or the tray applies the next time Strata starts.
 *
 *   { "port": 0 | 1024..65535, "tray": false, "language": "en" }
 *
 * Port 0 is the default: the shell asks for 47831 and takes a free port when that one is busy.
 */
import { mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { componentsDirectory } from './control-runtime.mjs';

export const DEFAULT_PORT = 47831;
export const LANGUAGES = ['en', 'zh', 'ja', 'de', 'fr', 'es', 'it', 'sv', 'ru', 'pt', 'ko', 'he', 'ar'];
export const WINDOW_DRAWING_MODES = ['auto', 'gpu', 'cpu'];
export const DEFAULTS = Object.freeze({ port: 0, tray: false, language: 'en', windowDrawing: 'auto' });

export const validPort = value => Number.isInteger(value) && value >= 1024 && value <= 65535;
export const validWindowDrawing = value => typeof value === 'string' && WINDOW_DRAWING_MODES.includes(value);

export function shellPrefsFile({ env = process.env } = {}) {
  // Match shell.rs. An explicit components folder keeps its existing preferences.
  const dir = env.STRATA_COMPONENTS_DIR || !env.STRATA_DESKTOP_DATA_DIR
    ? dirname(componentsDirectory({ env }))
    : env.STRATA_DESKTOP_DATA_DIR;
  return join(dir, 'shell-prefs.json');
}

/** The file's content with every field checked; anything missing or wrong is the default. */
export function cleanPrefs(raw) {
  const value = raw && typeof raw === 'object' ? raw : {};
  return {
    port: validPort(value.port) ? value.port : 0,
    tray: value.tray === true,
    ...(typeof value.minimize === 'boolean' ? { minimize: value.minimize } : {}),
    language: LANGUAGES.includes(value.language) ? value.language : 'en',
    windowDrawing: validWindowDrawing(value.windowDrawing) ? value.windowDrawing : 'auto',
    ...(value.windowDrawingFallback === true ? { windowDrawingFallback: true } : {}),
    ...(typeof value.autoStart === 'boolean' ? { autoStart: value.autoStart } : {}),
    ...(typeof value.startMinimized === 'boolean' ? { startMinimized: value.startMinimized } : {}),
  };
}

export function readShellPrefs(file = shellPrefsFile()) {
  try { return cleanPrefs(JSON.parse(readFileSync(file, 'utf8').replace(/^﻿/, ''))); } catch { return { ...DEFAULTS }; }
}

/** Merge a change into the file. Throws a plain sentence for a port or windowDrawing value that cannot be used. */
export function writeShellPrefs(patch, file = shellPrefsFile()) {
  let hasAutoStart = false;
  let hasStartMinimized = false;
  let hasWindowDrawing = false;
  try {
    const parsed = JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
    hasAutoStart = !!(parsed && typeof parsed === 'object' && 'autoStart' in parsed);
    hasStartMinimized = !!(parsed && typeof parsed === 'object' && 'startMinimized' in parsed);
    hasWindowDrawing = !!(parsed && typeof parsed === 'object' && 'windowDrawing' in parsed);
  } catch { /* first write */ }
  const next = readShellPrefs(file);
  if (patch && 'port' in patch) {
    const wanted = patch.port === null || patch.port === '' || patch.port === 0 ? 0 : Number(patch.port);
    if (wanted !== 0 && !validPort(wanted)) throw new Error('Choose a port between 1024 and 65535, or leave it empty to let Strata choose.');
    next.port = wanted;
  }
  if (patch && 'minimize' in patch) next.minimize = patch.minimize === true;
  if (patch && 'tray' in patch) next.tray = patch.tray === true;
  if (patch && 'language' in patch && LANGUAGES.includes(patch.language)) next.language = patch.language;
  if (patch && 'windowDrawing' in patch) {
    const mode = String(patch.windowDrawing ?? '').trim().toLowerCase();
    if (!validWindowDrawing(mode)) throw new Error('Choose Automatic, Graphics card, or Processor for Window drawing.');
    next.windowDrawing = mode;
    if (patch.windowDrawingFallback !== true) delete next.windowDrawingFallback;
  }
  if (patch && 'windowDrawingFallback' in patch) {
    if (patch.windowDrawingFallback === true) next.windowDrawingFallback = true;
    else delete next.windowDrawingFallback;
  }
  if (patch && 'autoStart' in patch) next.autoStart = patch.autoStart === true;
  if (patch && 'startMinimized' in patch) next.startMinimized = patch.startMinimized === true;
  const keepAutoStart = next.autoStart || ('autoStart' in (patch ?? {})) || hasAutoStart;
  const keepStartMinimized = next.startMinimized || ('startMinimized' in (patch ?? {})) || hasStartMinimized;
  const keepWindowDrawing = next.windowDrawing !== 'auto' || ('windowDrawing' in (patch ?? {})) || hasWindowDrawing;
  const disk = {
    port: next.port,
    tray: next.tray,
    ...(typeof next.minimize === 'boolean' ? { minimize: next.minimize } : {}),
    language: next.language,
    ...(keepWindowDrawing ? { windowDrawing: next.windowDrawing } : {}),
    ...(next.windowDrawingFallback === true ? { windowDrawingFallback: true } : {}),
    ...(keepAutoStart ? { autoStart: next.autoStart === true } : {}),
    ...(keepStartMinimized ? { startMinimized: next.startMinimized === true } : {}),
  };
  mkdirSync(dirname(file), { recursive: true });
  const temporary = `${file}.${process.pid}.tmp`;
  writeFileSync(temporary, JSON.stringify(disk, null, 2) + '\n');
  renameSync(temporary, file);
  return { ...disk, windowDrawing: next.windowDrawing };
}

/**
 * What the shell tells the host about this start: STRATA_PORT_NOTICE is "busy:<wanted>:<used>" when the port it wanted was taken
 * (set by the shell, never by the person). The page turns it into a sentence in the person's language.
 */
export function parsePortNotice(value) {
  // "busy:<wanted>:<used>:terminal": the program on the wanted port is a Strata model server started from the Terminal (#6278).
  // "reserved:<wanted>:<used>": nothing listens on the wanted port, the system keeps it back (WSL mirrored networking, Hyper-V, Docker; #7244).
  const m = /^(busy|reserved):(\d{1,5}):(\d{1,5})(:terminal)?$/.exec(String(value ?? ''));
  if (!m || (m[1] === 'reserved' && m[4])) return null;
  const notice = { wanted: Number(m[2]), used: Number(m[3]) };
  if (m[4]) notice.terminal = true;
  if (m[1] === 'reserved') notice.reserved = true;
  return notice;
}

/** The notification route of the shell's bridge (loopback, token). Null outside the desktop app. */
export function createShellNotifier({ env = process.env, fetcher = fetch } = {}) {
  const base = env.STRATA_SHELL_BRIDGE, token = env.STRATA_SHELL_TOKEN;
  if (!base || !token || !/^http:\/\/127\.0\.0\.1:\d+$/.test(base)) return null;
  return {
    async notify({ title, body }) {
      const query = `title=${encodeURIComponent(String(title ?? '').slice(0, 120))}&body=${encodeURIComponent(String(body ?? '').slice(0, 300))}`;
      const response = await fetcher(`${base}/shell/notify?${query}`, { method: 'POST', headers: { authorization: `Bearer ${token}` }, signal: AbortSignal.timeout(5000) });
      let reply = null;
      try { reply = await response.json(); } catch { /* no body */ }
      return { shown: response.ok && reply?.shown === true };
    },
    async setTitle(title) {
      const clean = String(title ?? '').trim().slice(0, 120);
      if (!clean) return { updated: false };
      const response = await fetcher(`${base}/shell/title?title=${encodeURIComponent(clean)}`, { method: 'POST', headers: { authorization: `Bearer ${token}` }, signal: AbortSignal.timeout(5000) });
      let reply = null;
      try { reply = await response.json(); } catch { /* no body */ }
      return { updated: response.ok && reply?.updated === true };
    },
    async setAutoStart(enabled) {
      const flag = enabled === true ? '1' : '0';
      const response = await fetcher(`${base}/shell/autostart?enabled=${flag}`, { method: 'POST', headers: { authorization: `Bearer ${token}` }, signal: AbortSignal.timeout(5000) });
      let reply = null;
      try { reply = await response.json(); } catch { /* no body */ }
      return {
        updated: response.ok && reply?.updated === true,
        enabled: enabled === true,
        ...(typeof reply?.error === 'string' && reply.error ? { error: reply.error } : {}),
      };
    },
  };
}
