/**
 * The App Host's bridge to Strata Control, the Python part of the product.
 *
 * In the installed app Control ships as a component next to the host (<install>/control): a pinned CPython with
 * hash-locked wheels, strata_control, strata_cli and the API server. The host never uses the user's Python, never runs
 * pip, git or a compiler, and never downloads anything to start a model: it asks Control, and Control starts the engine
 * under its owner runtime (loopback TCP + 256-bit token on Windows, a private socket elsewhere; a Job Object that ends
 * the server with its host; leases that stop a second owner).
 *
 * What lives here: where Control and the engine component folder are, a runner for the CLI (JSON in, JSON out, a
 * timeout, no shell), and the four operations the app needs: which engine this PC would use, which models are
 * installed, start a saved profile, stop it.
 */
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, readFileSync, statSync } from 'node:fs';
import { dirname, join, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { homedir } from 'node:os';
import { stateRoot } from './platform-paths.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const PASSIVE_ENGINE_STATUS_MS = 45_000;
/** Raised timeout fallback for `models list --installed` on PCs with many run configs / AMD packages (#11807). */
export const INSTALLED_MODELS_TIMEOUT_MS = 120_000;

export function bundledPython(dir, platform = process.platform) {
  return platform === 'win32' ? join(dir, 'python', 'python.exe') : join(dir, 'python', 'bin', 'python3');
}

/** The per-user downloads queue file written by Strata Control (`strata_control/download_service.py`). */
export function downloadsQueueFile({ env = process.env, platform = process.platform, home = homedir() } = {}) {
  return join(stateRoot(env, platform, home), 'downloads', 'queue.json');
}

function hasActiveDownload(snapshot) {
  if (!snapshot || typeof snapshot !== 'object') return true;
  if (snapshot.worker === true) return true;
  if (Array.isArray(snapshot.items)) {
    return snapshot.items.some(item => ['queued', 'running', 'verifying'].includes(item?.state));
  }
  return Number(snapshot.active) > 0;
}

function queueFileStamp(file, statImpl) {
  try {
    const st = statImpl(file);
    return `${st.mtimeMs}:${st.size}`;
  } catch (e) {
    if (e?.code === 'ENOENT') return 'missing';
    return null;
  }
}

/** The per-user component folder, the same rule as strata_control/engine_component.py components_dir(). */
export function componentsDirectory({ env = process.env, platform = process.platform, home = homedir() } = {}) {
  if (env.STRATA_COMPONENTS_DIR) return env.STRATA_COMPONENTS_DIR;
  if (platform === 'win32') return join(env.LOCALAPPDATA || join(home, 'AppData', 'Local'), 'Strata', 'components');
  return join(env.XDG_DATA_HOME || join(home, '.local', 'share'), 'strata', 'components');
}

/**
 * A Control that the component updater installed (`strata update` writes `<components>/control/active.json` after the new
 * bundle ran once). Null when there is none.
 */
export function updatedControlDirectory({ env = process.env, platform = process.platform, components = null } = {}) {
  try {
    const base = components ?? componentsDirectory({ env, platform });
    const pointer = JSON.parse(readFileSync(join(base, 'control', 'active.json'), 'utf8').replace(/^﻿/, ''));
    if (typeof pointer?.folder !== 'string' || !/^[\w.+-]+$/.test(pointer.folder)) return null;
    return { dir: join(base, 'control', pointer.folder), version: typeof pointer.version === 'string' ? pointer.version : null };
  } catch { return null; }
}

const versionKey = value => String(value ?? '').split('.').map(part => Number.parseInt(part, 10) || 0);
function newer(a, b) {
  for (let i = 0; i < Math.max(a.length, b.length); i++) if ((a[i] ?? 0) !== (b[i] ?? 0)) return (a[i] ?? 0) > (b[i] ?? 0);
  return false;
}

/**
 * Is there a Control component to use? STRATA_CONTROL_DIR names one (the Tauri shell sets it to the bundled one), the
 * `control` folder beside `host` is the installed app's, and `<components>/control/active.json` is one the component
 * updater installed. Each must be whole; the newest version wins, so an app update that ships a newer Control is never
 * held back by an older updated one, and an updated Control is never lost to an older bundled one. A tie goes to the first
 * in that order. Returns null in a source checkout (the host then keeps its older paths).
 */
export function findControl({ env = process.env, platform = process.platform, exists = existsSync, hostDir = resolve(HERE, '..'), components = null } = {}) {
  const updated = updatedControlDirectory({ env, platform, components });
  const candidates = [{ dir: env.STRATA_CONTROL_DIR }, { dir: join(hostDir, '..', 'control') }, ...(updated ? [updated] : [])]
    .filter(c => c.dir).map(c => ({ ...c, dir: resolve(c.dir) }));
  let best = null;
  for (const candidate of candidates) {
    const python = bundledPython(candidate.dir, platform);
    if (!(exists(python) && exists(join(candidate.dir, 'strata.py')) && exists(join(candidate.dir, 'strata_control')))) continue;
    let bundle = null;
    try { bundle = JSON.parse(readFileSync(join(candidate.dir, 'BUNDLE.json'), 'utf8').replace(/^﻿/, '')); } catch { /* optional */ }
    const found = { dir: candidate.dir, python, cli: join(candidate.dir, 'strata.py'), bundle, key: versionKey(bundle?.version ?? candidate.version) };
    if (!best || newer(found.key, best.key)) best = found;
  }
  if (!best) return null;
  const { key, ...control } = best;
  return control;
}

/**
 * The environment of the server the host starts from a source checkout (#3851): the key travels in the run configuration, so a
 * STRATA_API_KEY the host itself was started with is removed. Setting it to an empty string made serve/server.py stop with
 * "an API key was given but it is empty".
 */
export function sourceServerEnvironment(env = process.env) {
  const next = {
    STRATA_INKLING_SHARED_PREFIX: '1',
    ...env,
    PYTHONUNBUFFERED: '1',
    PYTHONUTF8: '1',
    PYTHONIOENCODING: 'utf-8',
  };
  delete next.STRATA_API_KEY;
  return next;
}

/** Read saved download-source.json beside app-settings.json (supports auto, huggingface, modelscope, hf-mirror and optional custom update_feed). */
export function readDownloadSourceConfig({ env = process.env, components = componentsDirectory({ env }) } = {}) {
  try {
    const settingsFile = env.STRATA_SETTINGS_FILE || (components ? join(dirname(components), 'app-settings.json') : null);
    if (!settingsFile) return { source: 'auto', updateFeed: null };
    const file = join(dirname(settingsFile), 'download-source.json');
    if (!existsSync(file)) return { source: 'auto', updateFeed: null };
    const raw = JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
    const saved = String(raw?.download_source ?? '').trim().toLowerCase();
    const source = ['auto', 'huggingface', 'modelscope', 'hf-mirror'].includes(saved) ? saved : 'auto';
    const feedRaw = typeof raw?.update_feed === 'string' ? raw.update_feed.trim() : '';
    const updateFeed = /^https?:\/\/[^\s\u0000-\u001f]+$/i.test(feedRaw) ? feedRaw : null;
    return { source, updateFeed };
  } catch {
    return { source: 'auto', updateFeed: null };
  }
}

/** The environment Control runs in: nothing from the user's Python, and acquiring forbidden. */
export function controlEnvironment(control, { env = process.env, components = componentsDirectory({ env }), acquire = false } = {}) {
  const next = { ...env };
  for (const key of ['PYTHONHOME', 'PYTHONPATH', 'PYTHONSTARTUP', 'VIRTUAL_ENV', 'STRATA_PYTHON', 'STRATA_NATIVE_PYTHON', 'STRATA_API_KEY']) delete next[key];
  const dlSource = readDownloadSourceConfig({ env, components });
  const result = {
    STRATA_INKLING_SHARED_PREFIX: '1',
    ...next,
    PYTHONNOUSERSITE: '1', PYTHONUTF8: '1', PYTHONUNBUFFERED: '1', PYTHONIOENCODING: 'utf-8',
    // A Python import must not add __pycache__ to the signed macOS app's resources (#10848).
    ...(control?.dir?.endsWith(`.app${sep}${join('Contents', 'Resources', 'control')}`) ? { PYTHONDONTWRITEBYTECODE: '1' } : {}),
    STRATA_NO_ACQUIRE: '1', STRATA_COMPONENTS_DIR: components,
    // The app's own settings file, beside its components: Control and the installer never read or write the file an older
    // command-line Strata keeps in %APPDATA% / ~/.config (its list of Strata folders), so an old install is never adopted.
    ...(components ? { STRATA_SETTINGS_FILE: env.STRATA_SETTINGS_FILE || join(dirname(components), 'app-settings.json') } : {}),
    ...(control?.dir ? { STRATA_CONTROL_DIR: control.dir } : {}),
    ...(!next.STRATA_DOWNLOAD_SOURCE && dlSource.source !== 'auto' ? { STRATA_DOWNLOAD_SOURCE: dlSource.source } : {}),
    ...(!next.HF_ENDPOINT && dlSource.source === 'hf-mirror' ? { HF_ENDPOINT: 'https://hf-mirror.com' } : {}),
    ...(!next.STRATA_UPDATE_FEED && dlSource.updateFeed ? { STRATA_UPDATE_FEED: dlSource.updateFeed } : {}),
  };
  // Only the explicit update step (`strata update`) may acquire; every other Control process keeps the switch on. (The packaged host itself always runs with
  // STRATA_NO_ACQUIRE=1: that means "starting and serving never download", so it cannot also mean "this run may not download at all".) A sandbox or an offline
  // QA run says that with STRATA_OFFLINE=1: then even the explicit steps (engine, model files, picture reader, drafter) refuse, in Control itself.
  const offline = ['1', 'true', 'yes', 'on'].includes(String(env.STRATA_OFFLINE ?? '').trim().toLowerCase());
  if (acquire && !offline) {
    delete result.STRATA_NO_ACQUIRE;
    // What downloads and packs for a long time ends when the host that asked for it ends, even when the host is killed and cannot say so (strata.py watches its parent).
    result.STRATA_EXIT_WITH_PARENT = '1';
  }
  return result;
}

/**
 * The environment of the installer process (tools/strata_mcp.py): Control's, with acquiring still forbidden for the process
 * itself. Only the install job it starts when the user asks to download a model lifts that for its own children.
 */
export function installerEnvironment(control, { env = process.env, installDir, components = componentsDirectory({ env }), modelPort = null, probeDefaultPort = false } = {}) {
  const portEnv = Number.isInteger(modelPort) && modelPort >= 1024 && modelPort <= 65535
    ? { STRATA_MODEL_PORT: String(modelPort) }
    : {};
  const skipDefault = !probeDefaultPort && modelPort !== 8080 ? { STRATA_NO_DEFAULT_PORT: '1' } : {};
  return { ...controlEnvironment(control, { env, components }), STRATA_CONTROL_INSTALL: '1', ...(installDir ? { STRATA_INSTALL_DIR: installDir } : {}), ...portEnv, ...skipDefault };
}

export class ControlError extends Error {
  constructor(message, { code = 'control_failed', exitCode = null, output = null } = {}) {
    super(message);
    this.name = 'ControlError';
    this.code = code;
    this.exitCode = exitCode;
    this.output = output;
  }
}

/**
 * Small Control programs that are a module of strata_control and not a `strata` command. They run on Control's interpreter with Control's folder first on the
 * path (the folder is the working directory), so they work whatever the interpreter does with the script folder.
 */
const BOOT = {
  pictures: 'import os,sys;sys.path.insert(0,os.getcwd());from strata_control import pictures;sys.exit(pictures.main(sys.argv[1:]))',
};

/** Run one CLI command of Control (or, with `boot`, one of its modules). Resolves { code, json, text, stderr }; rejects only if it cannot start or times out. */
export function runCli(control, args, { env = process.env, timeoutMs = 60_000, spawnProcess = spawn, components, acquire = false, onLine = null, signal = null, boot = null, track = null } = {}) {
  return new Promise((resolveRun, reject) => {
    const child = spawnProcess(control.python, boot ? ['-c', BOOT[boot], ...args] : [control.cli, ...args], {
      cwd: control.dir, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'],
      env: controlEnvironment(control, { env, acquire, ...(components ? { components } : {}) }),
    });
    if (track) { try { track(child); } catch { /* a tracker must not break a call */ } }
    if (signal) {
      if (signal.aborted) { try { child.kill(); } catch { /* gone */ } }
      else signal.addEventListener('abort', () => { try { child.kill(); } catch { /* gone */ } }, { once: true });
    }
    let out = '', err = '', done = false, pending = '';
    const finish = (fn, value) => { if (done) return; done = true; clearTimeout(alarm); fn(value); };
    const alarm = setTimeout(() => {
      try { child.kill(); } catch { /* already gone */ }
      finish(reject, new ControlError(`Strata Control did not answer within ${Math.round(timeoutMs / 1000)} s (${args.slice(0, 2).join(' ')}).`, { code: 'control_timeout' }));
    }, timeoutMs);
    child.stdout.on('data', c => {
      out += c; if (out.length > 4_000_000) child.kill();
      if (onLine) {                                       // JSON lines (--output jsonl): each complete line is one event
        pending += c;
        let at;
        while ((at = pending.indexOf('\n')) >= 0) {
          const line = pending.slice(0, at).trim(); pending = pending.slice(at + 1);
          if (!line.startsWith('{')) continue;
          try { onLine(JSON.parse(line)); } catch { /* not an event */ }
        }
      }
    });
    child.stderr.on('data', c => { err += c; if (err.length > 200_000) err = err.slice(-100_000); });
    child.on('error', e => finish(reject, new ControlError(`Strata Control could not start: ${e.message}`, { code: 'control_missing' })));
    child.on('close', code => {
      let json = null;
      const text = out.trim();
      if (onLine) {                                       // the last line is the result record
        const last = text.split(/\r?\n/).filter(line => line.startsWith('{')).pop();
        if (last) { try { json = JSON.parse(last); } catch { /* not JSON */ } }
      } else if (text) { try { json = JSON.parse(text.slice(text.indexOf('{'))); } catch { /* not JSON: caller reads text */ } }
      finish(resolveRun, { code, json, text, stderr: err.trim() });
    });
  });
}

/** The most time the one-time move of a model to the main engine may take (the conversion of the biggest tier on a slow disk): its own limit, never the 300 s an engine start waits. */
export const MOVE_TIMEOUT_MS = 60 * 60_000;
/** Control's exit 7 means two things: an engine is serving, or another update holds the update lock (strata_control/updater.py update_lock). The lock is told by its text. */
export const UPDATE_LOCK_HELD = /another update is already running/i;
const failure = (result, fallback) => {
  const message = result.json?.error?.message ?? result.json?.error ?? result.json?.notice ?? (result.stderr.split(/\r?\n/).filter(Boolean).pop() || fallback);
  return new ControlError(message, { exitCode: result.code, output: result.json, ...(UPDATE_LOCK_HELD.test(String(message)) ? { code: 'update_busy' } : {}) });
};

/**
 * What a call to Control is called in the host log: its first two words and, when there is one, the profile it is about (`runtime stop (profile web-1)`).
 * Nothing else of the command line is written: paths, feed addresses and keys stay out of the log.
 */
export function controlCallName(args) {
  const words = args.slice(0, 2).map(String);
  const at = args.indexOf('--profile');
  const profile = at >= 0 && typeof args[at + 1] === 'string' && /^[\w.-]{1,64}$/.test(args[at + 1]) ? args[at + 1] : null;
  return profile ? `${words.join(' ')} (profile ${profile})` : words.join(' ');
}

/** End one Control program with what it started: Windows takes the tree (taskkill /T), elsewhere it is asked to stop (SIGTERM) and, if it is still there two seconds later, ended (SIGKILL). */
export function endChild(child) {
  try {
    if (process.platform === 'win32' && child.pid) { spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true, timeout: 10_000 }); return; }
    child.kill('SIGTERM');
    const later = setTimeout(() => { try { if (child.exitCode == null && child.signalCode == null) child.kill('SIGKILL'); } catch { /* gone */ } }, 2000);
    later.unref?.();
  } catch { /* already gone */ }
}

/** Operations the app uses. `run` is injectable so the host's tests need no Python; `log` (a line writer) makes every call write its start, its end and how long it took. */
export function createControl({ control = findControl(), env = process.env, run = null, log = null, now = () => Date.now(), sleep = ms => new Promise(r => setTimeout(r, ms)), lockWaitMs = 30_000, lockPollMs = 1_000, stat = statSync, platform = process.platform, home = homedir() } = {}) {
  if (!control) return null;
  const checksInFlight = new Map();
  let lastCheck = Promise.resolve();
  let passiveEngineSnapshot = null;
  let passiveEnginePromise = null;
  let downloadsCache = null;
  let downloadsInFlight = null;
  const invalidateEngineStatus = () => {
    passiveEngineSnapshot = null;
    passiveEnginePromise = null;
  };
  const invalidateDownloads = () => {
    downloadsCache = null;
  };
  /* The Control programs this host started and that still run: a quit ends them (killChildren). A download or a pack that a closed app leaves running keeps writing to the disk. */
  const children = new Set();
  const track = child => { children.add(child); child.once?.('close', () => children.delete(child)); child.once?.('error', () => children.delete(child)); };
  const base = run ?? ((args, options) => runCli(control, args, { env, track, ...options }));
  // A call to Control that never returns (a stuck stop, a start that waits) used to leave nothing in the host log to say which call it was or for how long.
  let numbered = 0;
  const call = !log ? base : async (args, options) => {
    const n = ++numbered, name = controlCallName(args), t0 = now();
    const secs = () => ((now() - t0) / 1000).toFixed(1);
    try { log(`control #${n} begin ${name}`); } catch { /* a log must not break a call */ }
    try {
      const result = await base(args, options);
      try { log(`control #${n} end ${name}: exit ${result?.code ?? '?'} after ${secs()} s`); } catch { /* as above */ }
      return result;
    } catch (error) {
      try { log(`control #${n} failed ${name}: ${error?.code ?? error?.name ?? 'error'} after ${secs()} s`); } catch { /* as above */ }
      throw error;
    }
  };
  /* `--want-engine` (rc1 fix #8) exists in this app's Control and in every newer one. The host takes the newest of the bundled, the app's and the updated Control, so an older one
     should not be run; but if one without the flag ever is (a Control from the feed that predates it), argparse says "unrecognized arguments" and exits 2. That older Control also
     has no "not-used" rule (it installs the Strata engine anyway), so the same call without the flag does what is wanted: retry once without it. */
  const callWantingEngine = async (args, options) => {
    const result = await call(args, options);
    if (args.includes('--want-engine') && result.code === 2 && /unrecognized arguments?:?[^\n]*--want-engine/i.test(`${result.stderr ?? ''}\n${result.text ?? ''}`)) {
      return call(args.filter(a => a !== '--want-engine'), options);
    }
    return result;
  };
  const feedArgs = feed => (feed ? ['--feed', feed] : []);
  return {
    control,
    version: control.bundle?.version ?? null,
    /**
     * Use the newest whole Control there is now (findControl again), after an update installed one: true when it changed. Every later call runs the new one.
     * The caller makes sure nothing of the old one is running (native-control.mjs switchControl).
     */
    /**
     * The app is quitting: end every Control program this host started that still runs (a drafter or picture-reader download and its packing, an update, a folder move),
     * and wait for them to be gone (at most waitMs). Resolves with how many there were. A call that was waiting for one of them rejects as it would for any ended program.
     */
    async killChildren({ waitMs = 5000, end = endChild } = {}) {
      const running = [...children];
      for (const child of running) end(child);
      const gone = child => new Promise(resolve => { if (child.exitCode != null || child.signalCode != null) resolve(); else child.once('close', resolve); });
      let timer;
      await Promise.race([Promise.all(running.map(gone)), new Promise(resolve => { timer = setTimeout(resolve, waitMs); timer.unref?.(); })]);
      clearTimeout(timer);
      return running.length;
    },
    reload({ find = findControl } = {}) {
      const next = find({ env });
      if (!next || resolve(next.dir) === resolve(control.dir)) return false;
      control = next;
      this.control = next;
      this.version = next.bundle?.version ?? null;
      invalidateEngineStatus();
      invalidateDownloads();
      return true;
    },
    /**
     * The explicit update step. These are the only calls that let Control reach the network: `acquire` removes
     * STRATA_NO_ACQUIRE for that one process. Starting, serving, listing and rolling back never do.
     */
    async updateCheck({ feed = env.STRATA_UPDATE_FEED ?? readDownloadSourceConfig({ env }).updateFeed ?? null, appVersion = env.STRATA_APP_VERSION ?? null, wantEngine = false, wantShape = null } = {}) {
      /* One check at a time per question: Control's update lock lets one `update --check` in and refuses the rest ("another update is already running"). Two pages
         (the app window and a browser tab), the first-run card and Settings > About, or a press at the same moment as the first read each started their own
         check, and the one that lost the lock showed "couldn't read its download list" for good (0.2.16 N-A1, about 1 start in 8) or "another update is already
         running" (N-A3). A call that meets a check in flight takes its answer. */
      const shapeArg = typeof wantShape === 'string' && /^[a-z][a-z0-9_]{1,21}[a-z0-9]$/.test(wantShape) ? wantShape : null;
      const key = JSON.stringify([feed, appVersion, !!wantEngine, shapeArg]);
      const running = checksInFlight.get(key);
      if (running) return running;
      const args = ['update', '--check', '--output', 'json', ...feedArgs(feed), ...(wantEngine ? ['--want-engine'] : []), ...(shapeArg ? ['--want-shape', shapeArg] : []), ...(appVersion ? ['--app-version', appVersion] : [])];
      const before = lastCheck;      // a check about another question (the app's version differs) follows the one in flight, so the two never meet at the lock
      const attempt = (async () => {
        await before.catch(() => {});
        /* A check is short, so a lock held by someone else (a Terminal's `strata update`, the end of another check) is waited for, up to lockWaitMs, before it is an answer. */
        for (let tries = 0; ; tries++) {
          try {
            let result = await callWantingEngine(args, { timeoutMs: 90_000, acquire: true });
            if (shapeArg && result.code === 2 && /unrecognized arguments?:?[^\n]*--want-shape/i.test(`${result.stderr ?? ''}\n${result.text ?? ''}`)) {
              const fallbackArgs = args.filter((a, i, arr) => a !== '--want-shape' && arr[i - 1] !== '--want-shape');
              result = await callWantingEngine(fallbackArgs, { timeoutMs: 90_000, acquire: true });
            }
            if (result.json?.ok) return result.json;
            throw failure(result, 'The update check failed.');
          } catch (error) {
            if (error?.code !== 'update_busy' || tries >= Math.ceil(lockWaitMs / lockPollMs)) throw error;
            await sleep(lockPollMs);
          }
        }
      })().finally(() => checksInFlight.delete(key));
      checksInFlight.set(key, attempt);
      lastCheck = attempt;
      return attempt;
    },
    async update({ feed = env.STRATA_UPDATE_FEED ?? readDownloadSourceConfig({ env }).updateFeed ?? null, engine = true, control: withControl = true, appVersion = env.STRATA_APP_VERSION ?? null, force = false, stopModel = false, wantEngine = false, wantShape = null, stageEngine = null, stageControl = null, expectedControl = null, onEvent = null, signal = null } = {}) {
      if (stageControl !== null || expectedControl !== null) {
        const identity = stageControl ?? expectedControl;
        if (engine || !withControl || stageEngine || stopModel || (stageControl !== null && expectedControl !== null) ||
            typeof identity !== 'string' || !/^[a-f0-9]{64}$/.test(identity)) throw new Error('Review the Control offer again.');
      }
      const shapeArg = typeof wantShape === 'string' && /^[a-z][a-z0-9_]{1,21}[a-z0-9]$/.test(wantShape) ? wantShape : null;
      const args = ['update', '--output', 'jsonl', ...feedArgs(feed), ...(engine ? (wantEngine ? ['--want-engine'] : []) : ['--no-engine']), ...(engine && shapeArg ? ['--want-shape', shapeArg] : []), ...(withControl ? [] : ['--no-control']),
        ...(stageControl ? ['--stage-control', stageControl] : []), ...(expectedControl ? ['--expected-control', expectedControl] : []),
        ...(appVersion ? ['--app-version', appVersion] : []), ...(stageEngine ? ['--stage-engine', stageEngine] : []), ...(force ? ['--force'] : []), ...(stopModel ? ['--stop-model'] : [])];
      let result = await callWantingEngine(args, { timeoutMs: 3 * 3600_000, acquire: true, onLine: onEvent ?? (() => {}), signal });
      if (stageEngine && result.code === 2 && /unrecognized arguments?:?[^\n]*--stage-engine/i.test(`${result.stderr ?? ''}\n${result.text ?? ''}`)) {
        const fallbackArgs = args.filter((a, i, arr) => a !== '--stage-engine' && arr[i - 1] !== '--stage-engine');
        if (engine && !shapeArg && !fallbackArgs.includes('--want-engine')) fallbackArgs.push('--want-engine');
        if (!fallbackArgs.includes('--force')) fallbackArgs.push('--force');
        result = await callWantingEngine(fallbackArgs, { timeoutMs: 3 * 3600_000, acquire: true, onLine: onEvent ?? (() => {}), signal });
      }
      if (shapeArg && result.code === 2 && /unrecognized arguments?:?[^\n]*--want-shape/i.test(`${result.stderr ?? ''}\n${result.text ?? ''}`)) {
        const fallbackArgs = args.filter((a, i, arr) => a !== '--want-shape' && arr[i - 1] !== '--want-shape');
        result = await callWantingEngine(fallbackArgs, { timeoutMs: 3 * 3600_000, acquire: true, onLine: onEvent ?? (() => {}), signal });
      }
      if (result.json?.ok) { invalidateEngineStatus(); return result.json; }
      const failed = result.json?.results?.find?.(r => r.status === 'failed');
      if (failed) throw Object.assign(new ControlError(failed.error, { exitCode: failed.exit_code ?? result.code, output: result.json }), { code: result.code === 7 && !UPDATE_LOCK_HELD.test(failed.error ?? '') ? 'engine_serving' : result.code === 7 ? 'update_busy' : 'update_failed' });
      throw failure(result, 'The update failed.');
    },
    /** Install an engine package the person downloaded and chose (the offline path): no network; Control checks the package's own signature. */
    async installEngineFile(path, { onEvent = null, signal = null } = {}) {
      const result = await call(['components', 'install-file', path, '--output', 'jsonl'], { timeoutMs: 3600_000, onLine: onEvent ?? (() => {}), signal });
      if (result.json?.ok) { invalidateEngineStatus(); return { ok: true, results: [result.json] }; }
      throw failure(result, 'This file could not be installed.');
    },
    async rollbackEngine() {
      const result = await call(['components', 'rollback', '--output', 'json'], { timeoutMs: 120_000 });
      if (result.json?.ok) { invalidateEngineStatus(); return result.json; }
      throw failure(result, 'The engine could not be rolled back.');
    },
    /** The engines installed on this computer, by family (`strata components engines`): the one list the Terminal prints too. Reads files only. */
    async engines() {
      const result = await call(['components', 'engines', '--output', 'json'], { timeoutMs: 60_000 });
      if (result.json?.ok) return result.json;
      throw failure(result, 'The installed engines could not be read.');
    },
    /** Switch to an installed engine (`strata components use`): nothing is downloaded. `root` is kept for older callers. */
    async compareEngines({ family, folder, identity, baseline, modelConfig }) {
      const result = await call(['components', 'use', folder, '--family', family, '--expected-id', identity,
        '--compare-with', baseline, '--model-config', modelConfig, '--output', 'json'], { timeoutMs: 3600_000 });
      if (result.json?.ok && result.json.comparison) return result.json;
      throw failure(result, 'The engines could not be compared.');
    },
    async reserveEngine({ family, folder, identity, id }, cancel = false) {
      const result = await call(['components', 'use', folder, '--family', family, '--expected-id', identity,
        cancel ? '--release' : '--reserve', id, '--output', 'json'], { timeoutMs: 60_000 });
      if (result.json?.ok) return result.json;
      throw failure(result, 'The engine switch could not be queued.');
    },
    async useEngine({ family, folder, identity, policy, baseline }) {
      const result = await call(['components', 'use', folder, '--family', family, ...(policy ? ['--' + policy] : []), ...(baseline ? ['--baseline-id', baseline] : []), ...(identity ? ['--expected-id', identity] : []), '--output', 'json'], { timeoutMs: 600_000 });
      if (result.json?.ok) { invalidateEngineStatus(); return result.json; }
      throw failure(result, 'The engine could not be switched.');
    },
    /** Delete an installed engine (`strata components remove`); Control refuses the one in use. */
    async removeEngine({ family, folder, identity }) {
      const result = await call(['components', 'remove', folder, '--family', family, ...(identity ? ['--expected-id', identity] : []), '--output', 'json'], { timeoutMs: 600_000 });
      if (result.json?.ok) { invalidateEngineStatus(); return result.json; }
      throw failure(result, 'The engine could not be deleted.');
    },
    /** A passive Windows poll reuses the usable report. Each CLI process has a separate adapter cache. */
    async engine({ backend = null, passive = false } = {}) {
      const read = async () => {
        const result = await call(['components', 'engine', '--output', 'json', ...(backend ? ['--backend', backend] : [])], { timeoutMs: 30_000 });
        if (result.json) return result.json;                  // exit 5 still carries the report and the notice
        throw failure(result, 'The engine check failed.');
      };
      if (!passive || backend) {
        if (!backend) invalidateEngineStatus();
        return read();
      }
      if (passiveEngineSnapshot && now() - passiveEngineSnapshot.at < PASSIVE_ENGINE_STATUS_MS) {
        return passiveEngineSnapshot.value;
      }
      passiveEngineSnapshot = null;
      if (passiveEnginePromise) return passiveEnginePromise;
      const pending = read().then(value => {
        if (passiveEnginePromise === pending && value.usable) passiveEngineSnapshot = { value, at: now() };
        return value;
      }).finally(() => {
        if (passiveEnginePromise === pending) passiveEnginePromise = null;
      });
      passiveEnginePromise = pending;
      return pending;
    },
    async installedModels({ installDir = null } = {}) {
      const result = await call(['models', 'list', '--installed', ...(installDir ? ['--install-dir', installDir] : []), '--output', 'json'], { timeoutMs: INSTALLED_MODELS_TIMEOUT_MS });
      if (result.code !== 0 || !result.json) throw failure(result, 'The installed models could not be read.');
      return result.json;
    },
    /** What a local GGUF folder or file holds, without touching it: the model it is, and why it cannot be used when it cannot. */
    async importPlan(path) {
      const result = await call(['models', 'import', path, '--plan', '--output', 'json'], { timeoutMs: 120_000 });
      if (result.json && result.code === 0) return result.json.plan ?? result.json;
      // A set that cannot be used is still a checked set: Control answers (exit 5, ok:false) with the plan and the reasons, and the page says them in
      // words ("Strata can't run these files yet"). Only a check that could not run at all is a failure.
      if (result.json?.plan && Array.isArray(result.json.plan.issues)) return result.json.plan;
      throw failure(result, 'The files could not be checked.');
    },
    /**
     * What the model files in a folder or one file are, by content (`strata scan`): the builds, each file's role and whether it is the published file, what is missing
     * with its size and where it would go. Read only: no file is moved, renamed or written. `verify` 'size' | 'sha' | 'none'; `onEvent` gets {event:'verify', name, done_bytes, total_bytes}.
     */
    async scan(path, { verify = 'size', dest = null, pictures = true, draft = true, loop = false, onEvent = null, signal = null } = {}) {
      const args = ['scan', path, '--verify', verify, ...(dest ? ['--dest', dest] : []), ...(pictures ? [] : ['--no-pictures']), ...(draft ? [] : ['--no-draft']), ...(loop ? ['--loop'] : []), '--output', 'jsonl'];
      let result = null;
      const line = value => { if (value?.event === 'result') result = value; else if (value?.event === 'verify') onEvent?.(value); };
      const run = await call(args, { timeoutMs: 6 * 3600_000, onLine: line, signal });
      if (result) return result;
      if (run.json?.event === 'result') return run.json;
      throw failure(run, 'The files could not be checked.');
    },
    /** The background downloads (`strata downloads list`): cached by queue.json mtimeMs+size while idle so polling never spawns Python every 8 s (#6928). */
    async downloadsList() {
      const queuePath = downloadsQueueFile({ env, platform, home });
      const stamp = queueFileStamp(queuePath, stat);
      if (downloadsCache && stamp !== null && downloadsCache.stamp === stamp && !hasActiveDownload(downloadsCache.value)) {
        return downloadsCache.value;
      }
      if (downloadsInFlight) return downloadsInFlight;
      const pending = (async () => {
        const result = await call(['downloads', 'list', '--output', 'json'], { timeoutMs: 30_000 });
        if (!result.json?.ok) throw failure(result, 'The downloads could not be read.');
        const afterStamp = queueFileStamp(queuePath, stat);
        if (afterStamp !== null && !hasActiveDownload(result.json)) {
          downloadsCache = { stamp: afterStamp, value: result.json };
        } else {
          downloadsCache = null;
        }
        return result.json;
      })().finally(() => {
        if (downloadsInFlight === pending) downloadsInFlight = null;
      });
      downloadsInFlight = pending;
      return pending;
    },
    /** Queue the files a scan says are missing (`strata downloads add PATH`): the worker is tied to this host (`--owner-pid`), so they stop when the app is closed and resume next time. */
    async downloadsAdd(path, { dest = null, optional = false, build = 0, ownerPid = process.pid } = {}) {
      invalidateDownloads();
      const args = ['downloads', 'add', path, ...(dest ? ['--dest', dest] : []), ...(optional ? ['--optional'] : []), ...(build ? ['--build', String(build)] : []), ...(ownerPid ? ['--owner-pid', String(ownerPid)] : []), '--output', 'json'];
      const result = await call(args, { timeoutMs: 120_000, acquire: true });
      if (result.json?.ok) return result.json.item;
      throw failure(result, 'The download could not be started.');
    },
    async downloadsAction(action, id, { discard = false, source, ownerPid = process.pid } = {}) {
      if (action === 'source' && !['auto', 'huggingface', 'modelscope'].includes(source)) throw new Error('Choose a download source.');
      if (!['pause', 'resume', 'cancel', 'source'].includes(action) || !/^[\w.-]+$/.test(String(id))) throw new Error('This download action is not known.');
      invalidateDownloads();
      const args = ['downloads', action, id, ...(action === 'source' ? [source] : []), ...(action === 'cancel' && discard ? ['--discard'] : []), ...(action === 'resume' && ownerPid ? ['--owner-pid', String(ownerPid)] : []), '--output', 'json'];
      const result = await call(args, { timeoutMs: 60_000, acquire: action === 'resume' });
      if (result.json?.ok) return result.json.item;
      throw failure(result, 'The download could not be changed.');
    },
    async downloadsLocate(id, index, path, key, confirm) {
      if (!/^[\w][\w.-]*$/.test(id)) throw new Error('This download action is not known.');
      const args = ['downloads', 'locate', id, String(index), path, '--key', key, ...(confirm ? ['--confirm', confirm] : []), '--output', 'json'];
      const result = await call(args, { timeoutMs: confirm ? 6 * 3600_000 : 60_000 });
      if (result.json?.ok && (confirm ? result.json.item : result.json.review)) return result.json;
      throw failure(result, 'The file could not be verified.');
    },
    async downloadsClear() {
      invalidateDownloads();
      const result = await call(['downloads', 'clear', '--output', 'json'], { timeoutMs: 30_000 });
      if (result.json?.ok) return result.json;
      throw failure(result, 'The list could not be cleared.');
    },
    /** What picking `to` as the models folder means (sizes, free space, which choices are possible, why not): nothing is changed. */
    async planModelsMove(from, to) {
      const result = await call(['models', 'move', to, ...(from ? ['--from', from] : []), '--plan', '--output', 'json'], { timeoutMs: 120_000 });
      if (result.json?.plan) return result.json.plan;
      throw failure(result, 'The folder could not be checked.');
    },
    /**
     * Move the model files to `to` (copied, checked, then the old copies removed). `onEvent` gets the progress lines; a file at `cancelFile` stops it
     * safely. Resolves with the summary (done / stopped, what moved, what is left); a failure is a ControlError whose `output` carries the details.
     */
    async moveModels(from, to, { installDir = null, cancelFile = null, onEvent = null } = {}) {
      const args = ['models', 'move', to, ...(from ? ['--from', from] : []), ...(installDir ? ['--install-dir', installDir] : []), ...(cancelFile ? ['--cancel-file', cancelFile] : []), '--output', 'jsonl'];
      const result = await call(args, { timeoutMs: 24 * 3600_000, onLine: onEvent ?? (() => {}) });
      if (result.json?.ok && result.json.event === 'result') return result.json;
      const error = result.json?.error;
      throw Object.assign(new ControlError(error?.message ?? (result.stderr.split(/\r?\n/).filter(Boolean).pop() || 'The models could not be moved.'), { exitCode: result.code, output: result.json }), { code: error?.code ?? 'move_failed', details: error?.details ?? '' });
    },
    /** A move of the models folder that the last run left unfinished (`strata models move --status`): null, or {state, from, to, bytes}. */
    async interruptedModelsMove(dataFolder) {
      const result = await call(['models', 'move', '--status', ...(dataFolder ? ['--from', dataFolder] : []), '--output', 'json'], { timeoutMs: 30_000 });
      if (result.json?.ok) return result.json.interrupted ?? null;
      throw failure(result, 'The models folder could not be checked.');
    },
    /** "Finish it": the same move again, from where it stopped. Same events and result as moveModels. */
    async resumeModelsMove(dataFolder, { installDir = null, cancelFile = null, onEvent = null } = {}) {
      const args = ['models', 'move', '--resume', ...(dataFolder ? ['--from', dataFolder] : []), ...(installDir ? ['--install-dir', installDir] : []), ...(cancelFile ? ['--cancel-file', cancelFile] : []), '--output', 'jsonl'];
      const result = await call(args, { timeoutMs: 24 * 3600_000, onLine: onEvent ?? (() => {}) });
      if (result.json?.ok && result.json.event === 'result') return result.json;
      const error = result.json?.error;
      throw Object.assign(new ControlError(error?.message ?? (result.stderr.split(/\r?\n/).filter(Boolean).pop() || 'The models could not be moved.'), { exitCode: result.code, output: result.json }), { code: error?.code ?? 'move_failed', details: error?.details ?? '' });
    },
    /** "Leave it": keep the old folder, remove the partial copies in the new one. */
    async leaveModelsMove(dataFolder, { installDir = null } = {}) {
      const result = await call(['models', 'move', '--leave', ...(dataFolder ? ['--from', dataFolder] : []), ...(installDir ? ['--install-dir', installDir] : []), '--output', 'json'], { timeoutMs: 24 * 3600_000 });
      if (result.json?.ok) return result.json;
      throw Object.assign(failure(result, 'The partial copies could not be removed.'), { code: result.json?.error?.code ?? 'leave_failed', details: result.json?.error?.details ?? '' });
    },
    /**
     * The drafter for a model's run config and the drafting choice (`strata drafting plan`): { needed, tuned_needed, gb, drafter_gb, tuned, file, line, note, drafter, split, mtp_needed, mtp_gb }. `model` (with `family`) names a model that has no run config yet. Control decides
     * (the table of strata_control/drafting.py and the all-cards split engine's rule, strata_control/split_engine.py: the same answer as the Terminal's); the app never reads
     * it. Nothing is downloaded. `noSplit` asks as if the split engine will not take the start (only after the draft layer for the split could not be downloaded).
     */
    async draftingPlan({ options = false, configPath = null, mode = null, family = null, model = null, dataDir = null, noSplit = false, unloading = false } = {}) {
      const result = await call(['drafting', 'plan', ...(options ? ['--options'] : []), ...(configPath ? ['--config', configPath] : []), ...(mode ? ['--mode', mode] : []), ...(family ? ['--family', family] : []), ...(model && !configPath ? ['--model', model] : []), ...(dataDir ? ['--data-dir', dataDir] : []), ...(noSplit ? ['--no-split'] : []), ...(unloading ? ['--engines-unloading'] : []), '--output', 'json'], { timeoutMs: 30_000 });
      if (result.json?.ok) return result.json;
      throw failure(result, 'The drafter could not be checked.');
    },
    /**
     * Does this model's draft layer hold Qwen's earlier weights (before 2026-12-07) and is a refresh due now (`strata drafting refresh --check`: the draft layer is on, it is Strata's own file, no failed try a short while
     * ago)? Nothing is changed or downloaded. Resolves true or false; an older Control without the command, or any failure, is false (the model loads as it did).
     */
    async draftRefreshNeeded({ configPath } = {}) {
      try {
        const result = await call(['drafting', 'refresh', '--config', configPath, '--check', '--output', 'json'], { timeoutMs: 30_000 });
        return result.json?.ok === true && result.json.refresh === true;
      } catch { return false; }
    },
    /**
     * Make the model's draft layer again from Qwen's new weights (`strata drafting refresh`): only that layer is fetched (a GSQ-RCO file gets its changed 464 MiB, the tiers' sidecar is 375 MB), the earlier one stays in place
     * until the new one is whole, and nothing happens while a model that uses it is loaded. `onEvent` gets {event: 'progress', step, done, total} and {event: 'line', text}. Resolves { refreshed, needed, note }: a refresh that could
     * not be done (no connection, no room, a wrong file) is refreshed false with the reason in `note`, not an error; the earlier draft layer keeps working. An abort (the person's Stop) rejects.
     */
    async draftRefresh({ configPath, onEvent = null, signal = null } = {}) {
      const result = await call(['drafting', 'refresh', '--config', configPath, '--output', 'jsonl'], { timeoutMs: 3 * 3600_000, acquire: true, onLine: onEvent ?? (() => {}), signal });
      if (result.json?.ok) return result.json;
      throw Object.assign(new ControlError(result.json?.error?.message ?? (result.stderr.split(/\r?\n/).filter(Boolean).pop() || 'The draft layer could not be updated.'), { exitCode: result.code, output: result.json }), { code: 'refresh_failed' });
    },
    /**
     * An installed Qwen4-35B-A3B Compact or Balanced that is still the v2 file is offered the v3 file (`strata models update --check`): resolves { name, from, to, old_bytes, new_bytes, converted } or null (nothing to update,
     * an older Control without the command, or any failure: no offer). The v2 file is a valid install; nothing changes or downloads here.
     */
    async modelUpdateAvailable({ configPath } = {}) {
      try {
        const result = await call(['models', 'update', '--config', configPath, '--check', '--output', 'json'], { timeoutMs: 30_000 });
        return result.json?.ok === true ? (result.json.update ?? null) : null;
      } catch { return null; }
    },
    /**
     * The v2 -> v3 update of that model (`strata models update`): the new file is downloaded beside the old one, checked, swapped in, the main-route conversion made again for it, and only then the old file is deleted; any failure
     * leaves the old file running (a result with updated false and the reason in `note`, not an error). `onEvent` gets {event: 'progress', step, done, total} and {event: 'line', text}. An abort (the person's Stop) rejects;
     * the half-way state is put back at the next call. Resolves { updated, needed, failed, rebuilt, route_changed, note }.
     */
    async modelUpdate({ configPath, onEvent = null, signal = null } = {}) {
      const result = await call(['models', 'update', '--config', configPath, '--output', 'jsonl'], { timeoutMs: 3 * 3600_000, acquire: true, onLine: onEvent ?? (() => {}), signal });
      if (result.json?.ok) return result.json;
      throw Object.assign(new ControlError(result.json?.error?.message ?? (result.stderr.split(/\r?\n/).filter(Boolean).pop() || 'The model could not be updated.'), { exitCode: result.code, output: result.json }), { code: 'update_failed' });
    },
    /**
     * The one-time move of an installed Qwen4-35B-A3B .strata model from strata-q4-lite to the main engine (`strata models move-to-main`, owner 2026-12-14: one engine): the model is prepared once from the files that are on this PC
     * (nothing is downloaded: Control forbids it for the whole move), then its run config is written whole. The call has its OWN time limit (MOVE_TIMEOUT_MS), not the engine start's 300 s. `onEvent` gets {event: 'line', text}
     * and {event: 'progress', step, done, total}. Resolves { moved, needed, failed, reason, note, minutes, seconds }: a move that did not happen (short disk, a conversion that failed) is moved false with the reason in `note`,
     * not an error, and the run config is as it was. An abort (the person's Stop) rejects; the half-way work is redone by the next call.
     */
    async moveToMain({ configPath, onEvent = null, signal = null } = {}) {
      const result = await call(['models', 'move-to-main', '--config', configPath, '--output', 'jsonl'], { timeoutMs: MOVE_TIMEOUT_MS, onLine: onEvent ?? (() => {}), signal });
      if (result.json?.ok) return result.json;
      throw Object.assign(new ControlError(result.json?.error?.message ?? (result.stderr.split(/\r?\n/).filter(Boolean).pop() || 'The model could not be prepared for the faster engine.'), { exitCode: result.code, output: result.json }), { code: 'move_failed' });
    },
    /** Fetch and pack the drafter when the choice would use it and it is not here (`strata drafting fetch --if-needed`); `onEvent` gets {step, done, total}. */
    async draftingFetch({ configPath, mode = null, noSplit = false, unloading = false, throttle = false, onEvent = null, signal = null } = {}) {
      const args = ['drafting', 'fetch', '--config', configPath, ...(mode ? ['--mode', mode] : []), ...(noSplit ? ['--no-split'] : []), ...(unloading ? ['--engines-unloading'] : []), '--if-needed', ...(throttle ? ['--throttle'] : []), '--output', 'jsonl'];
      const result = await call(args, { timeoutMs: 3 * 3600_000, acquire: true, onLine: onEvent ?? (() => {}), signal });
      if (result.json?.ok) return result.json;
      throw Object.assign(new ControlError(result.json?.error?.message ?? (result.stderr.split(/\r?\n/).filter(Boolean).pop() || 'The DFlash2 drafter could not be downloaded.'), { exitCode: result.code, output: result.json }), { code: 'drafting_failed' });
    },
    /**
     * The all-cards split engine for the run config the app is about to start (`strata split-engine apply`, the step `strata launch` does itself): Control checks the rule, the
     * engine package and the draft layer on this computer and writes the split engine's run config to `outPath` when the answer is yes. Resolves { split, line, warn, reasons, cards, written };
     * `configPath` is never changed, nothing is downloaded.
     */
    async splitEngine({ configPath, outPath } = {}) {
      const result = await call(['split-engine', 'apply', '--config', configPath, '--out', outPath, '--output', 'json'], { timeoutMs: 60_000 });
      if (result.json?.ok) return result.json;
      throw failure(result, 'The all-cards split engine could not be checked.');
    },
    /**
     * The picture files of an installed model that has none (strata_control/pictures.py): found or downloaded once (about 0.9 GB, shared), and the run
     * config's `vision` section worked out for this engine. Nothing else of the model is touched and nothing is written to its run config: the caller does.
     * Resolves { mmproj, vision, fetched, note, data_dir }; a failure is a ControlError whose `code` is offline | disk | failed | checksum | unsupported | no_reader.
     * `onEvent` gets {step, done, total}. This is an explicit step that may reach the network (`acquire`), only for the Load the person pressed.
     */
    async picturesFetch({ configPath, engineDir, vision = 'yes', dataDir = null, family = null, hardware = null, onEvent = null, signal = null } = {}) {
      const args = ['fetch', '--config', configPath, '--engine-dir', engineDir, '--vision', vision, ...(dataDir ? ['--data-dir', dataDir] : []), ...(family ? ['--family', family] : []),
        ...(hardware?.vram_gb != null ? ['--vram-gb', String(hardware.vram_gb)] : []), ...(hardware?.make ? ['--make', String(hardware.make)] : []), ...(hardware?.arch != null ? ['--arch', String(hardware.arch)] : [])];
      const result = await call(args, { timeoutMs: 3 * 3600_000, acquire: true, boot: 'pictures', onLine: onEvent ?? (() => {}), signal });
      if (result.json?.ok) return result.json;
      throw Object.assign(new ControlError(result.json?.error?.message ?? (result.stderr.split(/\r?\n/).filter(Boolean).pop() || 'The picture files could not be downloaded.'), { exitCode: result.code, output: result.json }), { code: result.json?.error?.code ?? 'failed' });
    },
    async saveProfile(name, configPath) {
      const listed = await call(['profile', 'list', '--output', 'json'], { timeoutMs: 20_000 });
      const known = (listed.json?.profiles ?? []).some(p => p.id === name);
      const result = await call(known
        ? ['profile', 'use-config', name, '--from-config', configPath, '--output', 'json']
        : ['profile', 'create', name, '--from-config', configPath, '--output', 'json'], { timeoutMs: 30_000 });
      if (result.code !== 0) throw failure(result, 'The model profile could not be saved.');
      return result.json;
    },
    // The app owns the engines it starts: `--die-with-pid` makes the owner stop its engine (drained) when this host is
    // gone, however the host ended (a crash, a kill, the shell's death). A Terminal's `runtime start` has no such tie.
    async start(name, { waitSeconds = 300, dieWithPid = process.pid, drainSeconds = 15 } = {}) {
      const result = await call(['runtime', 'start', '--profile', name, '--wait', String(waitSeconds), '--shutdown-timeout', String(drainSeconds), ...(dieWithPid ? ['--die-with-pid', String(dieWithPid)] : []), '--output', 'json'], { timeoutMs: (waitSeconds + 60) * 1000 });
      if (result.code !== 0 || !result.json?.ok) throw failure(result, 'The engine did not start.');
      return result.json;
    },
    /** Give the user back Strata files in their own folders that a run as administrator locked (`strata repair-access`). Never throws. */
    async repairAccess() {
      try {
        const result = await call(['repair-access', '--output', 'json'], { timeoutMs: 60_000 });
        return result.json ?? { ok: false, error: result.stderr };
      } catch (error) {
        return { ok: false, error: String(error?.message ?? error) };
      }
    },
    /** End servers and engines Strata started whose owner is gone (each is re-checked by PID, start time and command line). */
    async cleanup() {
      const result = await call(['runtime', 'cleanup', '--output', 'json'], { timeoutMs: 120_000 });
      return result.json ?? { ok: false, error: result.stderr };
    },
    async requireFreeSlot(name) {
      const current = await this.status(name);
      // Control verifies and reclaims stale owners itself under its lock.
      if (!['stopped', 'stale'].includes(current.state))
        throw new Error('Another Strata session may be using this model slot. Close that session or wait for it to finish.');
    },
    async status(name) {
      const result = await call(['runtime', 'status', '--profile', name, '--output', 'json'], { timeoutMs: 30_000 });
      return result.json ?? { ok: false, state: 'unknown', error: result.stderr };
    },
    async stop(name, { waitSeconds = 120, expectedInstanceId } = {}) {
      const result = await call(['runtime', 'stop', '--profile', name, ...(expectedInstanceId ? ['--if-instance-id', expectedInstanceId] : []), '--wait', String(waitSeconds), '--output', 'json'], { timeoutMs: (waitSeconds + 60) * 1000 });
      // an instance that is not running is already stopped
      if (result.code !== 0 && !/not running|no owner|stopped|absent|no managed/i.test(JSON.stringify(result.json ?? result.stderr))) throw failure(result, 'The engine did not stop.');
      return result.json;
    },
  };
}
