#!/usr/bin/env node
/**
 * tstrat — The Strats in your terminal, opencode-style.
 *
 *   tstrat              full-screen terminal UI: transcript, input box,
 *                       live-streamed answers, slash commands (/launch,
 *                       /mode, /status, /models, /unload, /stop, /help).
 *                       Ctrl-C cancels a generation, Ctrl-D or /exit leaves.
 *   tstrat status|models|launch <x>|unload <x>|stop|mode <m>|chat "<msg>"
 *                       one-liners for scripts and quick jobs.
 *
 * Talks to the SAME host the app uses (http://127.0.0.1:47837): one
 * settings file, one model library, one mode — GUI and CLI are one entity.
 * If the host is down, tstrat opens The Strats.app (or starts the repo
 * host as fallback) and attaches. Zero npm dependencies; Node >= 18.
 * Env: STRATS_PORT (default 47837), STRATS_URL.
 */
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { homedir, tmpdir, totalmem } from 'node:os';
import { dirname, join } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

const PORT = process.env.STRATS_PORT || '47837';
const BASE = process.env.STRATS_URL || `http://127.0.0.1:${PORT}`;
const HERE = dirname(fileURLToPath(import.meta.url));
const HOST_DIR = join(HERE, '..'); // app/host
const APP_DATA = join(homedir(), 'Library', 'Application Support', 'ai.strats.desktop');
const SERVE_LOG = join(tmpdir(), 'strats-qwen4-serve.log');

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const display = (id) => String(id ?? '').replace(/^strata-/, '');

async function api(path, { method = 'GET', body, timeout = 15000, signal } = {}) {
  const res = await fetch(BASE + path, {
    method,
    headers: body ? { 'content-type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
    signal: signal || AbortSignal.timeout(timeout),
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

// ---------------------------------------------------------------- summary

async function fetchSummary() {
  const [guard, q4, native] = await Promise.all([
    api('/api/machine-guard/state'),
    api('/api/qwen4/status'),
    api('/api/native'),
  ]);
  return { guard, q4, native };
}

function summaryLines({ guard, q4, native }) {
  const inst = native?.instances ?? [];
  const run = q4?.running;
  const plan = q4?.arenaPlan;
  return [
    `mode    ${guard.mode}  (cap ${guard.effectiveCapGb} GB${guard.guardOn ? ', back-down on' : ''}, swap ${guard.swapUsedMb ?? '?'} MB)`,
    `models  ${inst.length ? inst.map((i) => `${display(i.model || i.id)} [${i.state ?? 'ready'}]`).join(', ') : 'none loaded'}`,
    `qwen4   ${run ? `running pid ${run.pid}, ctx ${run.contextMax}` : 'not running'}${plan ? `  (arena ${plan.arenaGb} GB @ ${plan.mode})` : ''}`,
    `files   pack ${q4?.pack ? 'ok' : 'MISSING'} · engine ${q4?.engine ? 'ok' : 'MISSING'} · profile ${q4?.profile ? 'ok' : 'MISSING'}`,
  ];
}

async function cmdStatus() {
  console.log(summaryLines(await fetchSummary()).join('\n'));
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

async function waitForJob(id, onTick) {
  for (let i = 0; i < 90; i++) {
    const native = await api('/api/native');
    const job = (native?.jobs ?? []).find((j) => j.id === id);
    if (!job) return null;
    if (job.state !== 'running') return job;
    onTick?.(job);
    await sleep(2000);
  }
  return null;
}

async function startNativeLoad(query) {
  const native = await api('/api/native');
  const m = matchModel(query, native?.installed?.models ?? []);
  if (!m) throw new Error(`no installed model matches "${query}" — try \`tstrat models\``);
  const r = await api('/api/native/operations', { method: 'POST', body: { kind: 'load', args: { model: m.model } }, timeout: 60000 });
  return { model: m.model, jobId: r?.job?.id || r?.id || null };
}

async function findInstance(query) {
  const native = await api('/api/native');
  const q = String(query).toLowerCase();
  return (native?.instances ?? []).find((i) => [i.id, i.model, i.label].some((v) => String(v ?? '').toLowerCase().includes(q) || display(v).toLowerCase().includes(q)));
}

async function cmdLaunch(target) {
  if (!target) throw new Error('usage: launch <model name|qwen4>');
  if (target.toLowerCase() === 'qwen4') {
    const r = await api('/api/qwen4/launch', { method: 'POST', body: {} });
    console.log(r.alreadyRunning
      ? `qwen4 already running (pid ${r.pid})`
      : `qwen4 launching (pid ${r.pid}, arena ${r.arenaGb} GB @ ${r.mode}) — ready in ~25 s; watch with: tail -f ${SERVE_LOG}`);
    return;
  }
  const { model, jobId } = await startNativeLoad(target);
  console.log(`loading ${display(model)}…`);
  if (!jobId) { console.log('load accepted'); return; }
  let dotted = false;
  const job = await waitForJob(jobId, () => { process.stdout.write('.'); dotted = true; });
  if (job) console.log(`${dotted ? ' ' : ''}job ${job.state}${job.summary ? `: ${job.summary}` : ''}${job.error ? `: ${job.error}` : ''}`);
  else console.log('still running in the background — check the app or `tstrat status`');
}

async function cmdUnload(target) {
  if (!target) throw new Error('usage: unload <model name>');
  const inst = await findInstance(target);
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

// -------------------------------------------------------------------- chat

async function streamChat(text, history, { onDelta, onReasoning, onError } = {}, signal) {
  const native = await api('/api/native');
  const nativeModelId = native?.defaultId ?? native?.instances?.[0]?.id;
  const res = await fetch(BASE + '/api/chat/stream', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ message: text, history, nativeModelId, thinking: 'Medium' }),
    signal,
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
      if (frame.type === 'delta') { answer += frame.text ?? ''; onDelta?.(frame.text ?? ''); }
      else if (frame.type === 'reasoning' && frame.text) onReasoning?.(frame.text);
      else if (frame.type === 'error') onError?.(frame.message);
    }
  }
  return answer;
}

const replHistory = [];
async function cmdChat(text) {
  if (!text) throw new Error('usage: chat <message>');
  const answer = await streamChat(text, replHistory, {
    onDelta: (t) => process.stdout.write(t),
    onReasoning: (t) => process.stderr.write(`\x1b[90m${t}\x1b[0m`),
    onError: (m) => process.stderr.write(`\n[error] ${m}\n`),
  });
  process.stdout.write('\n');
  replHistory.push({ role: 'user', content: text });
  if (answer) replHistory.push({ role: 'assistant', content: answer });
}

const HELP = `commands (type /name, or just type to chat):
  /launch <model>   load a model — name substring, or qwen4 for the sidecar
  /unload <model>   unload a loaded native model
  /stop             stop the qwen4 sidecar
  /models           installed models (● = loaded)
  /status           mode, caps, swap, loaded models, qwen4
  /mode <m>         normal | performance | sport
  /clear            clear the transcript
  /help             this text
  /exit             leave (Ctrl-D also works; Ctrl-C cancels a reply)`;

// --------------------------------------------------------------------- TUI

function wrap(text, width) {
  const out = [];
  for (const para of String(text).split('\n')) {
    if (para.length <= width) { out.push(para); continue; }
    let line = '';
    for (const word of para.split(' ')) {
      if (line && line.length + 1 + word.length > width) { out.push(line); line = word; }
      else line = line ? `${line} ${word}` : word;
      while (line.length > width) { out.push(line.slice(0, width)); line = line.slice(width); }
    }
    out.push(line);
  }
  return out.length ? out : [''];
}

async function tui() {
  const state = {
    mode: '…',
    modelName: 'no model loaded',
    ctx: '',
    busy: false,
    statusText: 'connecting…',
    input: '',
    history: [],
    histIdx: -1,
    transcript: [{ role: 'system', text: 'The Strats — terminal. Type a message to chat, or /help for commands.' }],
    abort: null,
  };
  const chatHistory = [];

  async function refreshHeader() {
    try {
      const [guard, native] = await Promise.all([api('/api/machine-guard/state'), api('/api/native')]);
      state.mode = guard.mode;
      const inst = native?.instances?.[0];
      state.modelName = inst ? display(inst.model || inst.label || inst.id) : 'no model loaded';
      const ctx = inst?.metrics?.engine?.max_context ?? inst?.context;
      state.ctx = ctx ? ` · ctx ${ctx}` : '';
      if (!state.busy) state.statusText = inst ? 'ready — type to chat' : 'no model loaded: /launch inkling (native) or /launch qwen4 (sidecar)';
    } catch { /* keep last header */ }
  }

  function render() {
    const rows = Math.max(6, process.stdout.rows || 24);
    const cols = Math.max(20, process.stdout.columns || 80);
    const header = ` The Strats · ${state.modelName} · ${state.mode}${state.ctx}`.slice(0, cols).padEnd(cols);
    const bodyH = rows - 3;
    const lines = [];
    for (const msg of state.transcript) {
      if (msg.role === 'user') lines.push(...wrap(`❯ ${msg.text}`, cols));
      else if (msg.role === 'assistant') {
        if (msg.reasoning) lines.push(...wrap(msg.reasoning, cols).map((l) => `\x1b[90m${l}\x1b[0m`));
        lines.push(...wrap(msg.text || '…', cols));
      } else lines.push(...wrap(msg.text, cols).map((l) => `\x1b[90m${l}\x1b[0m`));
    }
    const body = lines.slice(-bodyH);
    while (body.length < bodyH) body.push('');
    const status = ` ${state.statusText}`.slice(0, cols);
    const tailInput = state.input.length > cols - 3 ? state.input.slice(-(cols - 3)) : state.input;
    let out = '\x1b[H\x1b[7m' + header + '\x1b[0m\r\n';
    out += body.map((l) => `\x1b[2K${l}`).join('\r\n') + '\r\n';
    out += `\x1b[2K\x1b[90m${status}\x1b[0m\r\n`;
    out += `\x1b[2K› ${tailInput}`;
    process.stdout.write(out);
  }

  const sys = (text) => { state.transcript.push({ role: 'system', text }); };
  let spinner = null;
  function spin(label) {
    stopSpin();
    const t0 = Date.now();
    spinner = setInterval(() => {
      state.statusText = `${label}… ${Math.round((Date.now() - t0) / 1000)}s (Ctrl-C to cancel)`;
      render();
    }, 250);
  }
  function stopSpin() { if (spinner) { clearInterval(spinner); spinner = null; } }

  async function withBusy(label, fn) {
    state.busy = true;
    if (label) spin(label);
    try { return await fn(); }
    finally { stopSpin(); state.busy = false; state.abort = null; }
  }

  async function runChat(text) {
    state.transcript.push({ role: 'user', text });
    const msg = { role: 'assistant', text: '', reasoning: '' };
    state.transcript.push(msg);
    state.abort = new AbortController();
    try {
      await withBusy('generating', async () => {
        const answer = await streamChat(text, chatHistory, {
          onDelta: (t) => { msg.text += t; render(); },
          onReasoning: (t) => { msg.reasoning += t; render(); },
          onError: (m) => { msg.text += `\n[error] ${m}`; },
        }, state.abort.signal);
        chatHistory.push({ role: 'user', content: text });
        if (answer) chatHistory.push({ role: 'assistant', content: answer });
      });
    } catch (err) {
      msg.text += err.name === 'AbortError' ? '\n(stopped)' : `\n[error] ${err.message}`;
    }
    await refreshHeader();
    render();
  }

  async function runSlash(line) {
    const [cmdRaw, ...rest] = line.trim().split(/\s+/);
    const cmd = cmdRaw.toLowerCase();
    const arg = rest.join(' ');
    try {
      if (cmd === 'exit' || cmd === 'quit') { exitTui(); return; }
      if (cmd === 'help') sys(HELP);
      else if (cmd === 'clear') state.transcript = [];
      else if (cmd === 'chat') { if (arg) await runChat(arg); else sys('usage: /chat <message>'); }
      else if (cmd === 'status') sys(summaryLines(await fetchSummary()).join('\n'));
      else if (cmd === 'models') {
        const native = await api('/api/native');
        const loaded = new Set((native?.instances ?? []).map((i) => i.model));
        const list = (native?.installed?.models ?? []).map((m) => `${loaded.has(m.model) ? '●' : '○'} ${display(m.model)}`).join('\n');
        sys(list || 'no installed models found');
      } else if (cmd === 'mode') {
        await cmdMode(arg);
        sys(`mode ${arg} set`);
      } else if (cmd === 'launch') {
        if (!arg) sys('usage: /launch <model|qwen4>');
        else if (arg.toLowerCase() === 'qwen4') {
          const r = await api('/api/qwen4/launch', { method: 'POST', body: {} });
          sys(r.alreadyRunning ? `qwen4 already running (pid ${r.pid})` : `qwen4 launching (pid ${r.pid}, arena ${r.arenaGb} GB @ ${r.mode}) — resident in ~25 s. Note: chat talks to native models; the sidecar is managed from the Models card.`);
        } else {
          const { model, jobId } = await withBusy(`loading ${display(arg)}`, async () => {
            const started = await startNativeLoad(arg);
            if (started.jobId) await waitForJob(started.jobId, () => {});
            return started;
          });
          sys(`loaded ${display(model)}`);
        }
      } else if (cmd === 'unload') {
        const inst = await findInstance(arg);
        if (!inst) sys(`no loaded instance matches "${arg}"`);
        else {
          await api(`/api/native/instances/${encodeURIComponent(inst.id)}/unload`, { method: 'POST', body: {}, timeout: 60000 });
          sys(`unloaded ${display(inst.model || inst.id)}`);
        }
      } else if (cmd === 'stop') {
        const q4 = await api('/api/qwen4/status');
        if (!q4?.running) sys('qwen4 is not running');
        else { const r = await api('/api/qwen4/stop', { method: 'POST', body: { pid: q4.running.pid } }); sys(`qwen4 stopped (pid ${r.stopped})`); }
      } else sys(`unknown command /${cmd} — try /help`);
    } catch (err) {
      sys(`[error] ${err.message}`);
    }
    await refreshHeader();
    render();
  }

  function submit() {
    const text = state.input.trim();
    state.input = '';
    if (!text) { render(); return; }
    state.history.unshift(text);
    state.histIdx = -1;
    const lower = text.toLowerCase();
    if (lower === '/exit' || lower === '/quit') { state.abort?.abort(); exitTui(); return; }
    if (state.busy) { sys('busy — Ctrl-C to cancel, or wait for it to finish'); render(); return; }
    if (text.startsWith('/')) void runSlash(text.slice(1));
    else void runChat(text);
    render();
  }

  let cleaned = false;
  function exitTui() {
    if (cleaned) return;
    cleaned = true;
    stopSpin();
    process.stdout.write('\x1b[?1049l');
    process.stdout.write('\x1b[?25h');
    if (process.stdin.isTTY) process.stdin.setRawMode(false);
    process.exit(process.exitCode || 0);
  }

  process.stdout.write('\x1b[?1049h\x1b[H\x1b[2J');
  if (process.stdin.isTTY) process.stdin.setRawMode(true);
  process.stdin.resume();
  process.stdout.on('resize', render);
  process.stdin.on('data', (buf) => {
    const s = buf.toString();
    let i = 0;
    while (i < s.length) {
      const c = s[i];
      if (c === '\x1b') {
        const m = /^\x1b\[([A-D])/.exec(s.slice(i));
        if (m) {
          if (m[1] === 'A' && state.history.length) { state.histIdx = Math.min(state.histIdx + 1, state.history.length - 1); state.input = state.history[state.histIdx]; }
          if (m[1] === 'B' && state.histIdx > 0) { state.histIdx -= 1; state.input = state.history[state.histIdx]; }
          render();
          i += m[0].length;
          continue;
        }
        i++;
        continue;
      }
      if (c === '\x03') { // Ctrl-C
        if (state.abort) state.abort.abort();
        else if (state.input) state.input = '';
        render(); i++; continue;
      }
      if (c === '\x04') { if (!state.input && !state.busy) exitTui(); i++; continue; }
      if (c === '\r' || c === '\n') { submit(); i++; continue; }
      if (c === '\x7f' || c === '\x08') { state.input = state.input.slice(0, -1); render(); i++; continue; }
      if (c >= ' ') { state.input += c; render(); }
      i++;
    }
  });

  render();
  await refreshHeader();
  render();
}

// -------------------------------------------------------------------- main

async function repl() {
  console.log('The Strats — terminal (line mode). Type `help` for commands, `exit` to leave.');
  const rl = createInterface({ input: process.stdin, output: process.stdout, prompt: 'tstrat> ' });
  rl.prompt();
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
    case 'help': console.log(HELP.replaceAll('/', '')); break;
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
  if (process.stdin.isTTY && process.stdout.isTTY) await tui();
  else await repl();
}

main().catch((err) => { console.error(`tstrat: ${err.message}`); process.exitCode = 1; });
