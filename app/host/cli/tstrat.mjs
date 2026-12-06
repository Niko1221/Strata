#!/usr/bin/env node
/**
 * tstrat — The Strats in your terminal.
 *
 * Semi-CLI in the spirit of the opencode harness: type `tstrat` and you get
 * an interactive prompt talking to the SAME host the app uses
 * (http://127.0.0.1:47837), so the GUI and CLI are one entity with one
 * settings file, one model library and one mode. If the app is not running,
 * tstrat opens The Strats.app (or starts the repo host as a fallback) and
 * attaches to it. One-liners work too:
 *
 *   tstrat                      interactive prompt
 *   tstrat status               mode, caps, instances, Qwen4 sidecar
 *   tstrat models               installed models (loaded marked)
 *   tstrat launch qwen4         start the Qwen4 engine sidecar
 *   tstrat launch inkling       load a native model (substring match)
 *   tstrat unload inkling       unload a native instance
 *   tstrat stop                 stop the Qwen4 sidecar
 *   tstrat mode performance     normal | performance | sport
 *   tstrat chat "hello there"   one chat turn
 *
 * Env: STRATS_PORT (default 47837), STRATS_URL (default http://127.0.0.1:PORT).
 * Zero npm dependencies; Node >= 18 (global fetch).
 */
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

const PORT = process.env.STRATS_PORT || '47837';
const BASE = process.env.STRATS_URL || `http://127.0.0.1:${PORT}`;
const HERE = dirname(fileURLToPath(import.meta.url));
const HOST_DIR = join(HERE, '..'); // app/host
const APP_DATA = join(homedir(), 'Library', 'Application Support', 'ai.strats.desktop');

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const display = (id) => String(id ?? '').replace(/^strata-/, '');

async function api(path, { method = 'GET', body, timeout = 15000 } = {}) {
  const res = await fetch(BASE + path, {
    method,
    headers: body ? { 'content-type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(timeout),
  });
  const text = await res.text();
  let json = null;
  try { json = text ? JSON.parse(text) : null; } catch { /* keep text */ }
  if (!res.ok) throw new Error(`${method} ${path} -> ${res.status}: ${json?.error || text.slice(0, 200)}`);
  return json;
}

async function hostAlive() {
  try {
    const r = await fetch(BASE + '/api/machine-guard/state', { signal: AbortSignal.timeout(2000) });
    return r.ok;
  } catch { return false; }
}

/** Same entity, always: open the app (its shell starts the real host), or
 *  fall back to the repo host in dev mode with our own settings paths. */
async function ensureHost() {
  if (await hostAlive()) return;
  process.stderr.write('tstrat: host not running — starting The Strats…\n');
  const candidates = [
    join(HERE, '..', '..', 'desktop', 'src-tauri', 'target', 'release', 'bundle', 'macos', 'The Strats.app'),
    '/Applications/The Strats.app',
  ];
  const bundle = candidates.find((b) => existsSync(b));
  if (bundle) {
    spawn('open', [bundle], { detached: true, stdio: 'ignore' }).unref();
  } else {
    const bundledNode = join(HERE, '..', '..', 'desktop', 'src-tauri', 'target', 'release', 'bundle', 'macos', 'The Strats.app', 'Contents', 'Resources', 'node', 'node');
    const node = existsSync(bundledNode) ? bundledNode : (process.env.STRATA_NODE || 'node');
    spawn(node, [join(HOST_DIR, 'server', 'index.mjs')], {
      cwd: HOST_DIR,
      detached: true,
      stdio: 'ignore',
      env: {
        ...process.env,
        STRATA_STRATS: '1',
        STRATA_PORT: PORT,
        STRATA_BIND: '127.0.0.1',
        STRATA_HOME: join(APP_DATA, 'home'),
        STRATA_SETTINGS_FILE: join(APP_DATA, 'app-settings.json'),
        STRATA_DIST: join(HOST_DIR, 'dist'),
        STRATA_REAL_ENGINE: '1',
      },
    }).unref();
  }
  for (let i = 0; i < 45; i++) {
    await sleep(1000);
    if (await hostAlive()) return;
  }
  throw new Error(`host did not come up on ${BASE} — open The Strats app once, then retry`);
}

async function cmdStatus() {
  const [guard, q4, native] = await Promise.all([
    api('/api/machine-guard/state'),
    api('/api/qwen4/status'),
    api('/api/native'),
  ]);
  console.log(`mode        ${guard.mode}  (cap ${guard.effectiveCapGb} GB${guard.guardOn ? ', back-down on' : ''}, swap ${guard.swapUsedMb ?? '?'} MB)`);
  const inst = native?.instances ?? [];
  console.log(`models      ${inst.length ? inst.map((i) => `${display(i.model || i.id)} [${i.state ?? 'ready'}]`).join(', ') : 'none loaded'}`);
  const run = q4?.running;
  const plan = q4?.arenaPlan;
  console.log(`qwen4       ${run ? `running pid ${run.pid}, ctx ${run.contextMax}` : 'not running'}${plan ? `  (arena ${plan.arenaGb} GB @ ${plan.mode})` : ''}`);
  console.log(`files       pack ${q4?.pack ? 'ok' : 'MISSING'} · engine ${q4?.engine ? 'ok' : 'MISSING'} · profile ${q4?.profile ? 'ok' : 'MISSING'}`);
}

async function cmdModels() {
  const native = await api('/api/native');
  const loaded = new Set((native?.instances ?? []).map((i) => i.model));
  const models = native?.installed?.models ?? [];
  if (!models.length) { console.log('no installed models found'); return; }
  for (const m of models) {
    const mark = loaded.has(m.model) ? '● loaded' : '○';
    console.log(`${mark}  ${display(m.model)}${m.context ? `  ctx ${m.context}` : ''}${m.ready === false ? '  (not ready)' : ''}`);
  }
}

function matchModel(query, models) {
  const q = String(query).toLowerCase();
  return models.find((m) => String(m.model).toLowerCase() === q)
    || models.find((m) => display(m.model).toLowerCase() === q)
    || models.find((m) => String(m.model).toLowerCase().includes(q) || display(m.model).toLowerCase().includes(q));
}

async function pollJob(id) {
  for (let i = 0; i < 90; i++) {
    const native = await api('/api/native');
    const job = (native?.jobs ?? []).find((j) => j.id === id);
    if (!job) return;
    if (job.state !== 'running') {
      console.log(`  job ${job.state}${job.summary ? `: ${job.summary}` : ''}${job.error ? `: ${job.error}` : ''}`);
      return;
    }
    process.stdout.write('.');
    await sleep(2000);
  }
  console.log('\n  still running in the background — check the app or `tstrat status`');
}

async function cmdLaunch(target) {
  if (!target) throw new Error('usage: launch <model name|qwen4>');
  if (target.toLowerCase() === 'qwen4') {
    const r = await api('/api/qwen4/launch', { method: 'POST', body: {} });
    console.log(r.alreadyRunning
      ? `qwen4 already running (pid ${r.pid})`
      : `qwen4 launching (pid ${r.pid}, arena ${r.arenaGb} GB @ ${r.mode}) — ready in ~25 s; watch with: tail -f ${process.env.TMPDIR || '/tmp'}strats-qwen4-serve.log`);
    return;
  }
  const native = await api('/api/native');
  const m = matchModel(target, native?.installed?.models ?? []);
  if (!m) throw new Error(`no installed model matches "${target}" — try \`tstrat models\``);
  console.log(`loading ${display(m.model)}…`);
  const r = await api('/api/native/operations', { method: 'POST', body: { kind: 'load', args: { model: m.model } }, timeout: 60000 });
  const jobId = r?.job?.id || r?.id;
  if (jobId) await pollJob(jobId);
  else console.log('load accepted');
}

async function cmdUnload(target) {
  if (!target) throw new Error('usage: unload <model name>');
  const native = await api('/api/native');
  const q = String(target).toLowerCase();
  const inst = (native?.instances ?? []).find((i) => [i.id, i.model, i.label].some((v) => String(v ?? '').toLowerCase().includes(q) || display(v).toLowerCase().includes(q)));
  if (!inst) throw new Error(`no loaded instance matches "${target}"`);
  await api(`/api/native/instances/${encodeURIComponent(inst.id)}/unload`, { method: 'POST', body: {}, timeout: 60000 });
  console.log(`unloaded ${display(inst.model || inst.id)}`);
}

async function cmdStop() {
  const q4 = await api('/api/qwen4/status');
  if (!q4?.running) { console.log('qwen4 is not running'); return; }
  const r = await api('/api/qwen4/stop', { method: 'POST', body: { pid: q4.running.pid } });
  console.log(`qwen4 stopped (pid ${r.stopped})`);
}

async function cmdMode(mode) {
  if (!['normal', 'performance', 'sport'].includes(mode)) throw new Error('usage: mode <normal|performance|sport>');
  const r = await api('/api/machine-guard/settings', { method: 'POST', body: { mode } });
  const q4 = await api('/api/qwen4/status');
  console.log(`mode ${r.mode} · cap ${r.effectiveCapGb} GB${q4?.arenaPlan ? ` · qwen4 arena ${q4.arenaPlan.arenaGb} GB on next launch` : ''}`);
}

const history = [];
async function cmdChat(text) {
  if (!text) throw new Error('usage: chat <message>');
  const native = await api('/api/native');
  const nativeModelId = native?.defaultId ?? native?.instances?.[0]?.id;
  const res = await fetch(BASE + '/api/chat/stream', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ message: text, history, nativeModelId, thinking: 'Medium' }),
  });
  if (!res.ok || !res.body) throw new Error(`chat -> ${res.status}: ${(await res.text()).slice(0, 200)}`);
  let answer = '';
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let nl;
    while ((nl = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, nl); buf = buf.slice(nl + 1);
      if (!line.trim()) continue;
      let frame;
      try { frame = JSON.parse(line); } catch { continue; }
      if (frame.type === 'delta') { answer += frame.text ?? ''; process.stdout.write(frame.text ?? ''); }
      else if (frame.type === 'reasoning' && frame.text) process.stderr.write(`\x1b[90m${frame.text}\x1b[0m`);
      else if (frame.type === 'error') process.stderr.write(`\n[error] ${frame.message}\n`);
    }
  }
  process.stdout.write('\n');
  history.push({ role: 'user', content: text });
  if (answer) history.push({ role: 'assistant', content: answer });
}

const HELP = `tstrat commands:
  status              mode, caps, loaded models, qwen4 sidecar
  models              installed models (● = loaded)
  launch <model>      load a model by name (or "qwen4" for the engine sidecar)
  unload <model>      unload a loaded native model
  stop                stop the qwen4 sidecar
  mode <m>            normal | performance | sport
  chat <message>      talk to the loaded model (streaming)
  help · exit`;

async function runCommand(line) {
  const [cmd, ...rest] = line.trim().split(/\s+/);
  const arg = rest.join(' ');
  switch (cmd.toLowerCase()) {
    case 'status': await cmdStatus(); break;
    case 'models': await cmdModels(); break;
    case 'launch': await cmdLaunch(arg); break;
    case 'unload': await cmdUnload(arg); break;
    case 'stop': await cmdStop(); break;
    case 'mode': await cmdMode(arg); break;
    case 'chat': await cmdChat(arg); break;
    case 'help': console.log(HELP); break;
    case '': break;
    default: console.log(`unknown command "${cmd}" — try \`help\``);
  }
}

async function main() {
  await ensureHost();
  const args = process.argv.slice(2);
  if (args.length) {
    try { await runCommand(args.join(' ')); }
    catch (err) { console.error(`tstrat: ${err.message}`); process.exitCode = 1; }
    return;
  }
  console.log('The Strats — terminal. Type `help` for commands, `exit` to leave.');
  const rl = createInterface({ input: process.stdin, output: process.stdout, prompt: 'tstrat> ' });
  rl.prompt();
  // Serialize commands: piped/scripted input lines must run one at a time,
  // and prompting after close (EOF racing a running command) must not crash.
  let chain = Promise.resolve();
  let exiting = false;
  rl.on('line', (line) => {
    chain = chain.then(async () => {
      if (exiting) return;
      const cmd = line.trim().split(/\s+/)[0].toLowerCase();
      if (cmd === 'exit' || cmd === 'quit') { exiting = true; rl.close(); return; }
      try { await runCommand(line); }
      catch (err) { console.error(`tstrat: ${err.message}`); }
      if (!exiting && !rl.closed) rl.prompt();
    });
  });
  rl.on('close', async () => { await chain; process.exit(process.exitCode || 0); });
}

main().catch((err) => { console.error(`tstrat: ${err.message}`); process.exitCode = 1; });
