/**
 * Locates and runs the pinned DeepSeek Harness (`dsh`) for the web profile.
 *
 * The Harness is a separate component, not part of the host: it is found through `STRATA_HARNESS_DIR`
 * (or `<components>/harness`), checked for the files a run needs, and started with the Strata profile
 * on a loopback port the OS picks. Nothing here downloads or installs anything.
 *
 * One process, one gateway, many sessions: every chat is a Harness session inside it, and cancelling
 * one chat never touches the process. Stopping the process is a lifecycle act (shutdown, or a model
 * route change while idle), never a way to implement Stop.
 */
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs';
import { isAbsolute, join, resolve } from 'node:path';
import { identifyHarness, verifyComponent } from './strata-runtime.mjs';
import { sameLine } from './plugins/strata-log.mjs';
import { externalEnvironment } from '../external-env.mjs';
import { win32BridgeSync } from '../win32-bridge.mjs';

const URL_PATTERN = /http:\/\/127\.0\.0\.1:(\d+)\/\?token=([A-Za-z0-9_-]+)/;

/** Environment names that carry ambient credentials and must not reach the agent unless named. */
const SECRET_NAME = /(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH)/i;
/**
 * Names the agent and its shell tools need to behave like a normal user process. The proxy names are the person's own door to the
 * internet: without them the agent's web fetch goes direct and fails where direct access is blocked (issue #6358).
 */
const KEEP = /^(PATH|PATHEXT|SYSTEMROOT|WINDIR|COMSPEC|TEMP|TMP|TMPDIR|HOME|USERPROFILE|HOMEDRIVE|HOMEPATH|APPDATA|LOCALAPPDATA|PROGRAMDATA|PROGRAMFILES(\(X86\))?|PROGRAMW6432|COMMONPROGRAMFILES(\(X86\))?|USERNAME|USERDOMAIN|COMPUTERNAME|OS|PROCESSOR_ARCHITECTURE|NUMBER_OF_PROCESSORS|LANG|LC_ALL|TERM|SHELL|USER|LOGNAME|XDG_.*|SYSTEMDRIVE|PSMODULEPATH|HTTP_PROXY|HTTPS_PROXY|NO_PROXY|NODE_USE_ENV_PROXY|PYTHONUTF8|PYTHONIOENCODING|STRATA_WIN32_OEMCP|STRATA_WIN32_ACP)$/i;

/**
 * A proxy address with a user name or password in it (http://user:pass@host:port) is a credential. The agent's shell tools and the model it talks to
 * can read the environment, so such an address stays out of it (the person's proxy without credentials is passed on, see KEEP).
 */
const PROXY_NAME = /^(HTTP_PROXY|HTTPS_PROXY)$/i;
export const proxyHasCredentials = (value) => /^[a-z][a-z0-9+.-]*:\/\/[^/?#]*@/i.test(String(value ?? ''));

/** Folders of the person's own tools: Gradle, cargo, go and others find their parts only by these names. Written in capitals (npm's own settings are not) and holding a path. */
const TOOL_FOLDER = /^(?!DSH_|STRATA_)([A-Z][A-Z0-9_]*_(HOME|ROOT|PREFIX)|GOPATH|GOROOT|GOBIN|VIRTUAL_ENV|NVM_DIR|NVM_SYMLINK|CUDA_PATH\w*|QTDIR|PKG_CONFIG_PATH|CMAKE_PREFIX_PATH)$/;

/** The environment the agent gets: a filtered copy of the host's, plus exactly the names passed in `extra`. */
export function agentEnvironment(base = process.env, extra = {}) {
  const out = {};
  // The shell and tools the assistant runs for the person are the person's own programs: they get the environment the AppImage was
  // started from, never Strata's bundled libraries and GTK/GIO settings (external-env.mjs). Outside an AppImage this is `base`.
  for (const [k, v] of Object.entries(externalEnvironment(base))) {
    if (v === undefined || !(KEEP.test(k) || (TOOL_FOLDER.test(k) && isAbsolute(v))) || SECRET_NAME.test(k)) continue;
    if (PROXY_NAME.test(k) && proxyHasCredentials(v)) continue;
    out[k] = v;
  }
  const keys = Object.keys(out);
  const hasProxy = keys.some(k => PROXY_NAME.test(k) && String(out[k] ?? '').trim() !== '');
  const hasNodeUseEnvProxy = keys.some(k => /^NODE_USE_ENV_PROXY$/i.test(k));
  if (hasProxy && !hasNodeUseEnvProxy) out.NODE_USE_ENV_PROXY = '1';
  // DSH_PERMISSION_MODE is the composition default for a session no chat mode has touched (a child agent, a
  // seeded session): the strictest sandbox, which matches the Manual preset, never the Harness's wider default.
  // Never inject PSExecutionPolicyPreference=Bypass globally (#12270).
  const windows = process.platform === 'win32' ? { PYTHONUTF8: '1' } : {};
  return { ...windows, ...out, DSH_TELEMETRY_DISABLED: '1', DSH_PERMISSION_MODE: 'read-only', NODE_USE_SYSTEM_CA: '1', ...extra };
}

/**
 * Find a usable Harness. Returns `{ ok:true, dir, bin, version }` or `{ ok:false, reason }`; the reason
 * is user-readable because it becomes the capability state shown in the app.
 */
export function resolveHarness({ env = process.env, componentsDir = null, bundledDir = null } = {}) {
  // Order: an explicit folder, the folder the installer ships next to the host, the user's component folder,
  // and (in a source/dev run with no explicit component/harness override) a per-user installed Strata copy.
  const installedDir = componentsDir && !env.STRATA_HARNESS_DIR && !env.STRATA_COMPONENTS_DIR
    ? (process.platform === 'win32' && env.LOCALAPPDATA
      ? join(env.LOCALAPPDATA, 'Programs', 'Strata', 'harness')
      : process.platform === 'darwin'
        ? '/Applications/Strata.app/Contents/Resources/harness'
        : null)
    : null;
  const candidates = [env.STRATA_HARNESS_DIR, bundledDir, componentsDir ? join(componentsDir, 'harness') : null, installedDir].filter(Boolean);
  if (!candidates.length) return { ok: false, reason: 'The agent component (DeepSeek Harness) is not installed.' };
  let firstFailure = null;
  for (const dir of candidates.map(c => resolve(c))) {
    // A source checkout keeps the CLI in apps/cli; the installer's pruned production copy IS the CLI package.
    const nested = join(dir, 'apps', 'cli', 'lib', 'bin.js');
    const bin = existsSync(nested) ? nested : join(dir, 'lib', 'bin.js');
    if (!existsSync(bin)) continue;
    if (!existsSync(join(dir, 'node_modules'))) {
      // Do not fail early if a subsequent candidate (e.g. bundledDir or installedDir) is intact (#12731).
      firstFailure ??= { ok: false, reason: `The agent component at ${dir} has no installed dependencies.` };
      continue;
    }
    let version = null;
    try { version = JSON.parse(readFileSync(existsSync(nested) ? join(dir, 'apps', 'cli', 'package.json') : join(dir, 'package.json'), 'utf8')).version ?? null; } catch { /* version is informational */ }
    try {
      const strata = identifyHarness(dir);
      return { ok: true, dir, bin, version, ...(strata && { strata }) };
    } catch {
      firstFailure ??= { ok: false, reason: 'The agent component is damaged or incompatible. Install the matching Strata Harness.' };
      continue;
    }
  }
  return firstFailure ?? { ok: false, reason: `The agent component was not found at ${candidates.join(' or ')}. Install or repair it.` };
}

// Windows Node 24.12.0 can leave non-ASCII paths behind after rmSync (Strata #7633 / #10121).
// These records are files. A direct unlink tolerates only an already missing record.
export function removeRecordFile(path) {
  try { unlinkSync(path); } catch (error) { if (error?.code !== 'ENOENT') throw error; }
}

export class HarnessProcess {
  #child = null;
  /** @type {{baseUrl:string, token:string, port:number}|null} */
  info = null;
  exited = null;
  #onExit;
  #faults = new Map();   // tool server -> why it cannot be reached now

  constructor({ harness, home, patchFile, cwd, beforeTool = null, goalLink = null, env = {}, nodePath = process.execPath, logFile = null, pidFile = null, onExit = () => {} }) {
    Object.assign(this, { harness, home, patchFile, cwd, beforeTool, goalLink, extraEnv: env, nodePath, logFile, pidFile });
    this.#onExit = onExit;
  }

  get pid() { return this.#child?.pid ?? null; }
  get running() { return this.#child !== null && this.exited === null; }
  toolServerFaults() { return new Map([...this.#faults].map(([name, why]) => [name, redact(why, Object.values(this.extraEnv))])); }

  /** Start the agent and resolve with its loopback URL and launch token. */
  async start({ timeoutMs = 120_000 } = {}) {
    if (this.harness.strata) verifyComponent(this.harness.dir);
    mkdirSync(this.home, { recursive: true });
    mkdirSync(this.cwd, { recursive: true });
    const args = ['--import', new URL('../safe-rm.mjs', import.meta.url).href, this.harness.bin, '--profile', 'web', '--patch', this.patchFile, '--port', '0', '--no-open'];
    const child = spawn(this.nodePath, args, {
      cwd: this.cwd, windowsHide: true, stdio: this.beforeTool || this.goalLink ? ['ignore', 'pipe', 'pipe', 'ipc'] : ['ignore', 'pipe', 'pipe'],
      env: agentEnvironment(process.env, { ...this.extraEnv, DSH_HOME: this.home }),
    });
    this.#child = child;
    if (this.beforeTool) child.on('message', message => {
      if (message?.type !== 'strata/before-tool' || typeof message.sessionId !== 'string' || typeof message.id !== 'string') return;
      try { this.beforeTool(message.sessionId); }
      finally { if (child.connected) child.send({ type: 'strata/tracking-ready', id: message.id }, () => {}); }
    });
    child.on('message', m => { if (m?.type === 'strata/programs') this.programs = m.count; });   // commands and what they left running (plugins/strata-hold.mjs)
    if (this.goalLink) child.on('message', m => this.goalLink.onMessage(m, a => { if (child.connected) child.send(a, () => {}); }));
    let text = '';
    const log = new Map();   // the key of an entry -> its text, the oldest first
    let rest = '', outages = 0;   // a line whose end has not come yet; how often a tool server was lost
    const logText = () => redact([...log.values()].join('') + rest, Object.values(this.extraEnv));
    // Written while the gateway runs, at most once a second: a person asks for the log when something hangs, not after the end.
    let logTimer = null;
    const writeLog = () => {
      clearTimeout(logTimer); logTimer = null;
      if (this.logFile) { try { writeFileSync(this.logFile, logText()); } catch { /* best effort */ } }
    };
    // The log holds 200 entries. A program that cannot start prints the same lines at every try, often with a new time or process number: each stands here
    // once, at its last place, and all programs together have 100 places. A reason why a tool server cannot be reached stands here once for each outage, and
    // one server has 5 places for them, whatever its answers hold. Every other message of the Harness (strata-log.mjs) stays.
    const keep = (text, own = /^\d{4}-\d\d-\d\dT[\d:.]+Z (?:warn|error|info) /.test(text)) => {
      if (!text.trim()) return;
      const [, server, name, what, why] = own && /^\S+ \S+ mcp-client: (mcp-client\((.*?)\)): (connection attempt failed|connection lost|reconnected)(?:: ([^\v\n]*?)(?: \(tried again until|[\v\n]|$))?/.exec(text) || [];
      if (what === 'connection lost') outages++;
      if (what === 'reconnected') this.#faults.delete(name); else if (why) this.#faults.set(name, why);
      const group = !own ? 'program' : what === 'connection attempt failed' ? server : null, key = group ? [group, own && outages, sameLine(text)].join(' ') : Symbol();
      log.delete(key); log.set(key, text.trimEnd().replaceAll('\v', '\n') + '\n');
      const same = group ? [...log.keys()].filter(k => typeof k === 'string' && k.startsWith(group + ' ')) : [];
      if (same.length > (own ? 5 : 100)) log.delete(same[0]);
      if (log.size > 200) log.delete(log.keys().next().value);
      logTimer ??= setTimeout(writeLog, 1000).unref();
    };
    child.on('exit', (code, signal) => {
      this.closed = this.goalLink?.onExit() ?? Promise.resolve();      // no "after" of a command will come any more
      this.exited = { code, signal };
      if (this.pidFile) {
        try {
          if (JSON.parse(readFileSync(this.pidFile, 'utf8')).pid === child.pid) removeRecordFile(this.pidFile);
        } catch { /* No record, or replaced by another process. */ }
      }
      writeLog();
      this.#onExit(this.exited);
    });
    child.stderr.setEncoding('utf8').on('data', chunk => {
      const lines = (rest + chunk).split(/(?<=\n)/), last = lines.at(-1);
      rest = last.endsWith('\n') || last.length > 10_000 ? '' : lines.pop();
      for (const line of lines) keep(line);
      logTimer ??= setTimeout(writeLog, 1000).unref();
    });
    const info = await new Promise((resolveInfo, reject) => {
      const timer = setTimeout(() => reject(new Error(`the agent did not print its address within ${Math.round(timeoutMs / 1000)}s`)), timeoutMs);
      const onData = chunk => {
        keep(chunk.toString(), true);
        text += chunk.toString();
        const m = URL_PATTERN.exec(text);
        if (m) {
          clearTimeout(timer);
          // The address is out: the rest of the agent's life streams its log to stdout, and nothing here reads it. Without
          // this the string and the regex grew with the whole uptime of one long session (the app's memory climbed until WebView2 OOMed).
          child.stdout.removeListener('data', onData);
          child.stdout?.resume?.();
          text = '';
          resolveInfo({ port: Number(m[1]), token: m[2], baseUrl: `http://127.0.0.1:${m[1]}` });
        } else if (text.length > 64 * 1024) {
          text = text.slice(-8 * 1024);   // a stray address can only be near the end of what came so far
        }
      };
      child.stdout.on('data', onData);
      child.on('exit', code => { clearTimeout(timer); reject(new Error(`the agent exited during start (code ${code}): ${logText().slice(-600)}`)); });
      child.on('error', e => { clearTimeout(timer); reject(e); });
    }).catch(async error => { await this.stop(); throw error; });
    this.info = info;
    if (this.pidFile) { try { writeFileSync(this.pidFile, JSON.stringify({ pid: child.pid, at: new Date().toISOString() })); } catch { /* the record is a courtesy */ } }
    return info;
  }

  /** Stop this process and its children. Only ever touches the PID this object started. */
  async stop({ graceMs = 3000 } = {}) {
    const child = this.#child;
    if (!child || this.exited) return;
    let killTimer, deadline;
    const done = new Promise(r => child.once('exit', r));
    if (process.platform === 'win32') {
      // /T takes the shells and PTYs the agent started; /PID is this child only. Without a working taskkill at least the agent itself ends.
      if (taskkillTree(child.pid).status !== 0) child.kill();
    } else {
      child.kill('SIGTERM');
      killTimer = setTimeout(() => { if (!this.exited) child.kill('SIGKILL'); }, graceMs).unref();
    }
    try { await Promise.race([done, new Promise(r => { deadline = setTimeout(r, graceMs + 2000); })]); }
    finally { clearTimeout(killTimer); clearTimeout(deadline); }
  }
}

/** Offline cleanup can run before the first launch after a crash. Never signal
 * a process or clear a record on a permission error or an ambiguous probe. */
export function confirmedOffline(pidFile) {
  if (!existsSync(pidFile)) return true;
  try {
    const record = readFileSync(pidFile, 'utf8');
    const pid = JSON.parse(record).pid;
    if (!Number.isSafeInteger(pid) || pid <= 0) return false;
    try { process.kill(pid, 0); return false; }
    catch (e) { if (e.code !== 'ESRCH') return false; }
    if (readFileSync(pidFile, 'utf8') !== record) return false;
    removeRecordFile(pidFile);
    return true;
  } catch { return false; }
}

/** The command line of a running process, or null. Used only to confirm a recorded PID is still our agent. */
export function commandLineOf(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return null;
  if (process.platform === 'win32') {
    const info = win32BridgeSync(`/shell/win32/process-info?pid=${pid}`);
    const cmd = info?.ok && Array.isArray(info.procs) ? String(info.procs[0]?.command ?? '').trim() : '';
    return cmd || null;
  }
  const r = spawnSync('ps', ['-p', String(pid), '-o', 'args='], { encoding: 'utf8' });
  return r.status === 0 && r.stdout.trim() ? r.stdout.trim() : null;
}

/**
 * A host that died without stopping its agent leaves the agent running, still holding its sessions'
 * writer locks, so the next start could not resume a chat. The agent records its PID; at the next start
 * a recorded PID is stopped only when it is still a `dsh` web launch (never a reused PID).
 */
export function stopStaleAgent(pidFile, { commandLine = commandLineOf } = {}) {
  if (!existsSync(pidFile)) return null;
  let pid = null;
  try { pid = Number(JSON.parse(readFileSync(pidFile, 'utf8')).pid); } catch { /* unreadable record */ }
  removeRecordFile(pidFile);
  const cmd = commandLine(pid);
  if (!cmd || !/lib[\\/]bin\.js/.test(cmd) || !/--profile web/.test(cmd)) return null;
  // Without a working taskkill at least the agent itself ends, as in stop().
  try { if (process.platform !== 'win32' || taskkillTree(pid).status !== 0) process.kill(pid, 'SIGTERM'); } catch { /* already gone */ }
  return pid;
}

/**
 * Before an update: a record that is left from an app that was killed (agent/harness.pid, no running Harness of this host) is cleared the way the next start would
 * (stopStaleAgent: the record goes, a process is ended only when it is still our Harness), and the answer says whether a Harness of ours is really still there after
 * a short wait. `live` true means the update must be refused; a dead PID or one that is some other program's is not a reason (#QA-0229 stale harness.pid).
 * `stop`, `alive` (the command line of a PID, or null) and `waitMs` are injectable for tests.
 */
export async function settleStaleAgent(pidFile, { stop = stopStaleAgent, alive = commandLineOf, waitMs = 4000 } = {}) {
  if (!existsSync(pidFile)) return { live: false, pid: null };
  const pid = stop(pidFile);
  if (!pid) return { live: false, pid: null };
  const ours = cmd => !!cmd && /lib[\\/]bin\.js/.test(cmd) && /--profile web/.test(cmd);
  const end = Date.now() + waitMs;
  while (ours(alive(pid)) && Date.now() < end) await new Promise(resolve => setTimeout(resolve, 100));
  return { live: ours(alive(pid)), pid };
}

/** How long a taskkill may take. spawnSync blocks the host's whole event loop (every timer and every HTTP call) until the program returns, so it must have an end. */
export const TASKKILL_TIMEOUT_MS = 10_000;

/**
 * Windows: end a process and its children (`taskkill /PID <pid> /T /F`, that PID's tree only). Bounded by TASKKILL_TIMEOUT_MS: a taskkill that stalls (a process the
 * system cannot end, a machine out of memory) used to freeze the host for as long as it stalled. `run` is injectable for tests.
 */
export function taskkillTree(pid, run = spawnSync) {
  return run('taskkill', ['/PID', String(pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore', timeout: TASKKILL_TIMEOUT_MS });
}

/** Remove any occurrence of a secret value from text bound for a log. */
export function redact(text, secrets) {
  let out = String(text);
  for (const s of secrets) if (typeof s === 'string' && s.length >= 6) out = out.split(s).join('[redacted]');
  return out.replace(/token=[A-Za-z0-9_-]+/g, 'token=[redacted]');
}
