/**
 * Native-only release qualification: the packaged App Host is started and checked, not assumed.
 *
 * The Host has no lock file. Its single-instance lock is the exclusive loopback listener on
 * STRATA_PORT: a second Host that cannot bind asks /api/health whether the holder is an App Host
 * and attaches to it (exit 0, "already answers on port") instead of starting a second server
 * (app/host/server/index.mjs, #8819). This runs the Host the way the packaged shell does
 * (app/desktop/src-tauri/src/main.rs host_command + apply_runtime_policy) with a private temporary
 * profile, proves the lock from both sides, asks a feature endpoint and stops it through the
 * shell's own route (/api/control/shutdown). Any failure is thrown with the Host's own words;
 * there is no switch that turns a failed start into a pass.
 */
import { spawn } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import net from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const HEALTH_TIMEOUT_MS = 120_000;   // the shell waits 120 s for a cold start (main.rs wait_for_health)
const REFUSAL_TIMEOUT_MS = 120_000;  // a second Host does its normal start-up before it reaches the bound port
const STOP_TIMEOUT_MS = 90_000;      // the Host's own stop deadline is 45 s with Control

const sleep = ms => new Promise(done => setTimeout(done, ms));
const tail = text => String(text ?? '').trim().slice(-1500) || '(no output)';
const describeExit = ({ code, signal, error } = {}) => error ? error.message : signal ? `signal ${signal}` : `exit code ${code}`;

function within(promise, ms, what) {
  let timer;
  return Promise.race([
    promise,
    new Promise((_, reject) => { timer = setTimeout(() => reject(new Error(`timed out after ${ms} ms waiting for ${what}`)), ms); }),
  ]).finally(() => clearTimeout(timer));
}

function freePort() {
  return new Promise((resolvePort, reject) => {
    const server = net.createServer();
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address();
      server.close(() => resolvePort(port));
    });
  });
}

/** True while something (the Host) holds the loopback port: the lock is taken. */
function portHeld(port) {
  return new Promise((resolveHeld, reject) => {
    const server = net.createServer();
    server.once('error', error => (error.code === 'EADDRINUSE' ? resolveHeld(true) : reject(error)));
    server.listen(port, '127.0.0.1', () => server.close(() => resolveHeld(false)));
  });
}

function startHost(node, entry, cwd, env) {
  const child = spawn(node, [entry], { cwd, env, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] });
  const output = { stdout: '', stderr: '' };
  const keep = (field, chunk) => { output[field] = (output[field] + chunk).slice(-8000); };
  child.stdout.setEncoding('utf8').on('data', chunk => keep('stdout', chunk));
  child.stderr.setEncoding('utf8').on('data', chunk => keep('stderr', chunk));
  const state = { exit: null };
  const exited = new Promise(resolveExit => {
    child.once('exit', (code, signal) => { state.exit = { code, signal }; resolveExit(state.exit); });
    child.once('error', error => { state.exit = { code: null, signal: null, error }; resolveExit(state.exit); });
  });
  return { child, exited, output, state };
}

async function request(url, options = {}) {
  const response = await fetch(url, { ...options, signal: AbortSignal.timeout(5000) });
  const text = await response.text();
  let body = null;
  try { body = JSON.parse(text); } catch { /* not JSON */ }
  return { status: response.status, ok: response.ok, body, text };
}

async function waitForHealth(port, host) {
  const until = Date.now() + HEALTH_TIMEOUT_MS;
  let last = 'no answer';
  while (Date.now() < until) {
    if (host.state.exit) throw new Error(`the Host exited (${describeExit(host.state.exit)}) before answering /api/health; stderr: ${tail(host.output.stderr)}`);
    try {
      const answer = await request(`http://127.0.0.1:${port}/api/health`);
      if (answer.ok && answer.body?.ok === true && typeof answer.body.uptimeSec === 'number') return answer.body;
      last = `HTTP ${answer.status}: ${answer.text.slice(0, 200)}`;
    } catch (error) { last = error.message; }
    await sleep(150);
  }
  throw new Error(`the Host did not answer /api/health on 127.0.0.1:${port} within ${HEALTH_TIMEOUT_MS} ms (last: ${last}); stderr: ${tail(host.output.stderr)}`);
}

function alive(pid) {
  try { process.kill(pid, 0); return true; } catch (error) { return error.code === 'EPERM'; }
}

/**
 * Runs the qualification and returns the evidence for the PASS line. `root` is the checkout root,
 * `resources` the staged app/desktop/src-tauri/resources folder.
 */
export async function qualifyPackagedHost({ root, resources }) {
  const node = join(resources, 'node', process.platform === 'win32' ? 'node.exe' : 'node');
  // The packaged layout puts the Host under resources/host; a checkout keeps it in app/host
  // (main.rs host_command resolves it the same way).
  const hostDir = existsSync(join(resources, 'host', 'server', 'index.mjs')) ? join(resources, 'host') : join(root, 'app', 'host');
  const entry = join(hostDir, 'server', 'index.mjs');
  const dist = join(hostDir, 'dist');
  const control = join(resources, 'control');
  for (const [what, path] of [['the Node runtime', node], ['the Host entry', entry], ['the built web app', dist], ['Control', join(control, 'strata.py')]])
    if (!existsSync(path)) throw new Error(`packaged Host qualification cannot start: ${what} is missing at ${path}`);
  const hostVersion = JSON.parse(readFileSync(join(hostDir, 'package.json'), 'utf8')).version;
  const port = await freePort();
  const profile = mkdtempSync(join(tmpdir(), 'strata-host-qualification-'));
  const token = randomBytes(32).toString('hex');
  // The shell's environment with every per-user folder moved into the temporary profile, so the
  // qualification reads and writes nothing of the person's (the Host's own tests isolate the same
  // way). Inherited runtime selectors and Node preloads are dropped, as apply_runtime_policy does.
  const env = { ...process.env };
  for (const key of Object.keys(env)) if (/^(STRATA_|LLAMA_|GGML_|NODE_|PYTHON|HAKUA_)/i.test(key)) delete env[key];
  const home = join(profile, 'home');
  Object.assign(env, {
    HOME: home, USERPROFILE: home,
    LOCALAPPDATA: join(profile, 'Local'), APPDATA: join(profile, 'Roaming'),
    XDG_DATA_HOME: join(profile, 'xdg-data'), XDG_STATE_HOME: join(profile, 'xdg-state'), XDG_CONFIG_HOME: join(profile, 'xdg-config'),
    STRATA_HOME: home, STRATA_MODELS_DIR: join(profile, 'models'), STRATA_WORKSPACE: join(profile, 'workspace'),
    STRATA_DOCUMENTS_DIR: join(profile, 'Documents'),
    STRATA_COMPONENTS_DIR: join(profile, 'components'), STRATA_DATA_DIR: join(profile, 'data'),
    STRATA_SETTINGS_FILE: join(profile, 'app-settings.json'),
    STRATA_PORT: String(port), STRATA_BIND: '127.0.0.1', STRATA_DIST: dist,
    STRATA_PACKAGED: '1', STRATA_REAL_ENGINE: '1', STRATA_NO_ACQUIRE: '1', STRATA_NATIVE_ONLY: '1',
    STRATA_CONTROL_DIR: control, STRATA_SHUTDOWN_TOKEN: token,
    STRATA_EXIT_WITH_STDIN: '1', STRATA_EXIT_WITH_PARENT: '1', STRATA_UI_MODE: 'window',
    NODE_ENV: 'production',
  });
  const first = startHost(node, entry, hostDir, env);
  let second = null;
  try {
    const health = await waitForHealth(port, first);
    if (!(await portHeld(port))) throw new Error(`the Host answered on port ${port} but does not hold it: the single-instance lock was not acquired`);
    second = startHost(node, entry, hostDir, env);
    const refusal = await within(second.exited, REFUSAL_TIMEOUT_MS, 'the second Host launch to be refused by the held port');
    if (refusal.code !== 0) throw new Error(`the second Host launch was not refused by the lock (${describeExit(refusal)}); stderr: ${tail(second.output.stderr)}`);
    if (!/already answers on port/.test(second.output.stderr)) throw new Error(`the second Host launch exited 0 without naming the held port; stderr: ${tail(second.output.stderr)}`);
    if (first.state.exit) throw new Error(`the first Host exited while the second launch was refused (${describeExit(first.state.exit)}); stderr: ${tail(first.output.stderr)}`);
    const feature = await request(`http://127.0.0.1:${port}/api/app/build`);
    if (!feature.ok || feature.body?.host !== hostVersion)
      throw new Error(`/api/app/build did not answer as the packaged Host (HTTP ${feature.status}: ${feature.text.slice(0, 300)}; expected host ${hostVersion})`);
    const stop = await request(`http://127.0.0.1:${port}/api/control/shutdown`, {
      method: 'POST', headers: { 'x-strata-shutdown': token, 'content-type': 'application/json' }, body: '{}',
    });
    if (stop.status !== 202 || stop.body?.stopping !== true) throw new Error(`/api/control/shutdown refused the shell token (HTTP ${stop.status}: ${stop.text.slice(0, 300)})`);
    const stopped = await within(first.exited, STOP_TIMEOUT_MS, 'the Host to stop after /api/control/shutdown');
    if (stopped.code !== 0) throw new Error(`the Host did not stop cleanly (${describeExit(stopped)}); stderr: ${tail(first.output.stderr)}`);
    if (alive(first.child.pid)) throw new Error(`the Host process ${first.child.pid} is still alive after its exit`);
    for (let tries = 0; tries < 50 && await portHeld(port); tries++) await sleep(100);
    if (await portHeld(port)) throw new Error(`port ${port} is still held after the Host exited: an orphan listener is left`);
    return `pid=${first.child.pid} port=${port}, /api/health ok (uptimeSec=${health.uptimeSec}, backend=${health.backend?.kind ?? 'none'}); lock held by the Host, second launch refused (exit 0: "already answers on port"); /api/app/build host=${feature.body.host}; stopped via /api/control/shutdown (exit 0), port released`;
  } finally {
    for (const host of [second, first]) {
      if (!host) continue;
      try { host.child.stdin.end(); } catch { /* already gone */ }
      if (host.child.exitCode === null) { try { host.child.kill(); } catch { /* already gone */ } }
      await Promise.race([host.exited, sleep(5000)]);
    }
    try { rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } catch { /* a locked file is not the qualification's answer */ }
  }
}
