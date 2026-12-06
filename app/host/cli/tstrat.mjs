#!/usr/bin/env node
/**
 * tstrats (alias: tstrat) — The Strats in your terminal, opencode-style.
 *
 *   tstrats              full-screen terminal UI: transcript, composer box,
 *                       live-streamed answers, slash commands (/launch,
 *                       /mode, /status, /models, /unload, /stop, /help).
 *                       Ctrl-C cancels a reply, Ctrl-D or /exit leaves.
 *   tstrats --launch qwen3.8-flash-next | --launch qwen4 | --models |
 *           --status | --unload <x> | --stop | --mode <m> | --chat "<msg>"
 *                       flag one-liners for scripts and quick jobs.
 *   tstrats status|models|launch <x>|unload <x>|stop|mode <m>|chat "<msg>"
 *                       word-form one-liners (same thing, no dashes).
 *   tstrats "<message>"  bare words are sent as a chat message.
 *
 * Talks to the SAME host the app uses (http://127.0.0.1:47837): one
 * settings file, one model library, one mode — GUI and CLI are one entity.
 * If the host is down, tstrat opens The Strats.app (or starts the repo
 * host as fallback) and attaches. Zero npm dependencies; Node >= 18.
 * Env: STRATS_PORT (default 47837), STRATS_URL.
 */
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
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
// Friendly display names: the installed library names the Qwen3.8 Flash
// Next build by its quant folder (q2_0) — never show that to the user.
const FRIENDLY = { q2_0: 'qwen3.8-flash-next' };
const display = (id) => {
  const raw = String(id ?? '').replace(/^strata-/, '');
  return FRIENDLY[raw.toLowerCase()] ?? raw;
};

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
  const [native, q4] = await Promise.all([
    api('/api/native'),
    api('/api/qwen4/status').catch(() => null),
  ]);
  const loaded = new Set((native?.instances ?? []).map((i) => i.model));
  const models = native?.installed?.models ?? [];
  if (!models.length && !q4) { console.log('no installed models found'); return; }
  for (const m of models) {
    const mark = loaded.has(m.model) ? '● loaded' : '○';
    console.log(`${mark}  ${display(m.model)}${m.context ? `  ctx ${m.context}` : ''}${m.ready === false ? '  (not ready)' : ''}`);
  }
  if (q4) {
    if (q4.running) console.log(`● loaded  Qwen4-35B-A3B (qwen4)  ctx ${q4.running.contextMax ?? 32768}  pid ${q4.running.pid}`);
    else if (q4.present) console.log('○  Qwen4-35B-A3B (qwen4)  /launch qwen4');
    else console.log('○  Qwen4-35B-A3B (qwen4)  (files missing)');
  }
}

const MODEL_ALIASES = {
  'qwen3.8': 'qwen3.8-flash-next',
  'qwen38': 'qwen3.8-flash-next',
  'flash-next': 'qwen3.8-flash-next',
  'qwen-3.8-flash-next': 'qwen3.8-flash-next',
  'qwen 3.8 flash next': 'qwen3.8-flash-next',
  'qwen 3.8': 'qwen3.8-flash-next',
};
const normModel = (s) => String(s ?? '').toLowerCase().replace(/[^a-z0-9.]+/g, '');

function matchModel(query, models) {
  const qRaw = String(query).toLowerCase().trim();
  const q = MODEL_ALIASES[qRaw] ?? qRaw;
  const nq = normModel(q);
  return models.find((m) => String(m.model).toLowerCase() === q)
    || models.find((m) => display(m.model).toLowerCase() === q)
    || models.find((m) => normModel(display(m.model)) === nq)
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

async function readFrames(res, onFrame, signal) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = '';
  // Race reads against the abort signal: undici does not reliably reject a
  // pending reader.read() on abort, which would leave Ctrl-C hanging.
  let abortRej = null;
  const abortP = signal ? new Promise((_, rej) => { abortRej = rej; }) : null;
  const onAbort = () => { abortRej?.(Object.assign(new Error('aborted'), { name: 'AbortError' })); reader.cancel().catch(() => {}); };
  if (signal) {
    if (signal.aborted) onAbort();
    else signal.addEventListener('abort', onAbort, { once: true });
  }
  try {
    for (;;) {
      const { done, value } = abortP ? await Promise.race([reader.read(), abortP]) : await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, nl); buf = buf.slice(nl + 1);
        if (!line.trim()) continue;
        try { onFrame(JSON.parse(line)); } catch { /* skip malformed frame */ }
      }
    }
  } finally {
    if (signal) signal.removeEventListener('abort', onAbort);
  }
}

async function streamNativeChat(text, history, { onDelta, onReasoning, onError } = {}, signal, native) {
  const nativeModelId = native?.defaultId ?? native?.instances?.[0]?.id;
  const res = await fetch(BASE + '/api/chat/stream', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ message: text, history, nativeModelId, thinking: 'Medium' }),
    signal,
  });
  if (!res.ok || !res.body) throw new Error(`chat -> ${res.status}: ${(await res.text()).slice(0, 200)}`);
  let answer = '';
  await readFrames(res, (frame) => {
    if (frame.type === 'delta') { answer += frame.text ?? ''; onDelta?.(frame.text ?? ''); }
    else if (frame.type === 'reasoning' && frame.text) onReasoning?.(frame.text);
    else if (frame.type === 'error') onError?.(frame.message);
  }, signal);
  return answer;
}

async function streamQwen4Chat(text, history, { onDelta, onError } = {}, signal) {
  const res = await fetch(BASE + '/api/qwen4/chat', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ message: text, history }),
    signal,
  });
  if (!res.ok || !res.body) throw new Error(`qwen4 chat -> ${res.status}: ${(await res.text()).slice(0, 200)}`);
  let answer = '';
  await readFrames(res, (frame) => {
    if (frame.type === 'delta') { answer += frame.text ?? ''; onDelta?.(frame.text ?? ''); }
    else if (frame.type === 'error') onError?.(frame.message);
    else if (frame.type === 'done' && frame.text && !answer) { answer = frame.text; onDelta?.(frame.text); }
  }, signal);
  return answer;
}

/** Native instance when one is loaded, otherwise the Qwen4 sidecar. */
async function streamChat(text, history, hooks = {}, signal) {
  const native = await api('/api/native');
  if (native?.defaultId || native?.instances?.[0]?.id) return streamNativeChat(text, history, hooks, signal, native);
  return streamQwen4Chat(text, history, hooks, signal);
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

const HELP = `commands (type / and a list pops up — ↑/↓ + Tab/Enter to pick):
  one-liners: tstrats --launch <model|qwen4> · --models · --status · --mode <m> · --chat "<msg>"
  /launch <model>   load a model — name substring, or qwen4 for the sidecar
  /unload <model>   unload a loaded native model
  /stop             stop the qwen4 sidecar
  /models           installed models (● = loaded)
  /status           mode, caps, swap, loaded models, qwen4
  /mode <m>         normal | performance | sport
  /clear            clear the transcript
  /help             this text
  /exit             leave (Ctrl-D also works; Ctrl-C cancels a reply)`;

const COMMANDS = [
  { name: 'launch', desc: 'load a model — /launch inkling | qwen4', arg: true },
  { name: 'unload', desc: 'unload a loaded native model', arg: true },
  { name: 'stop', desc: 'stop the qwen4 sidecar' },
  { name: 'models', desc: 'list installed models (● = loaded)' },
  { name: 'model', desc: 'alias for /models' },
  { name: 'mode', desc: 'normal | performance | sport', arg: true },
  { name: 'status', desc: 'mode, caps, swap, loaded models, qwen4' },
  { name: 'chat', desc: 'send a chat message', arg: true },
  { name: 'clear', desc: 'clear the transcript' },
  { name: 'help', desc: 'show commands' },
  { name: 'exit', desc: 'leave tstrat' },
];

// --------------------------------------------------------------------- TUI

const C = {
  reset: '\x1b[0m',
  bg: '\x1b[48;2;18;18;24m',
  panel: '\x1b[48;2;24;24;32m',
  userBg: '\x1b[48;2;30;30;40m',
  text: '\x1b[38;2;232;232;236m',
  dim: '\x1b[38;2;154;154;165m',
  faint: '\x1b[38;2;98;98;110m',
  border: '\x1b[38;2;44;44;56m',
  accent: '\x1b[38;2;52;211;153m',
  err: '\x1b[38;2;248;113;113m',
  bold: '\x1b[1m',
  boldOff: '\x1b[22m',
};
const SPINNER = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];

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

const stripMd = (t) => String(t).replace(/<think>[\s\S]*?(<\/think>|$)/g, '').replace(/\*\*/g, '').replace(/`/g, '').replace(/^#{1,6}\s+/gm, '').trim();

async function tui() {
  const state = {
    mode: '…',
    modelName: 'no model loaded',
    ctx: '',
    busy: false,
    busyLabel: '',
    busySince: 0,
    statusText: 'connecting…',
    input: '',
    history: [],
    histIdx: -1,
    cmdIdx: 0,
    cmdDismissed: false,
    transcript: [],
    abort: null,
  };
  const chatHistory = [];

  async function refreshHeader() {
    try {
      const [guard, native, q4] = await Promise.all([
        api('/api/machine-guard/state'),
        api('/api/native'),
        api('/api/qwen4/status').catch(() => null),
      ]);
      state.mode = guard.mode;
      const inst = native?.instances?.[0];
      state.modelName = inst ? display(inst.model || inst.label || inst.id) : q4?.running ? 'Qwen4-35B-A3B' : 'no model loaded';
      const ctx = inst ? (inst.metrics?.engine?.max_context ?? inst?.context) : q4?.running?.contextMax;
      state.ctx = ctx ? ` · ctx ${ctx}` : '';
      if (!state.busy) state.statusText = inst ? 'ready' : q4?.running ? 'Qwen4 ready — type to chat' : 'no model loaded — /launch inkling or /launch qwen4';
    } catch { /* keep last header */ }
  }

  function getCmdMatches() {
    if (state.cmdDismissed || !state.input.startsWith('/') || state.input.includes(' ')) return [];
    const q = state.input.slice(1).toLowerCase();
    const out = COMMANDS.filter((c) => c.name.startsWith(q));
    if (state.cmdIdx >= out.length) state.cmdIdx = 0;
    return out;
  }

  function render() {
    const rows = Math.max(8, process.stdout.rows || 24);
    const cols = Math.max(24, process.stdout.columns || 80);
    const W = cols;
    const cmdMatches = getCmdMatches();
    const popupH = cmdMatches.length ? Math.min(cmdMatches.length, 6) : 0;
    const bodyH = rows - 5 - popupH; // header + composer(3) + footer + popup
    const prow = (parts, base) => {
      const vis = parts.reduce((a, p) => a + p.t.length, 0);
      let s = base;
      for (const p of parts) s += (p.s || '') + p.t + (p.s ? C.text : '');
      return s + ' '.repeat(Math.max(0, W - vis)) + C.reset;
    };

    // header
    const right = `${state.modelName}${state.ctx} · ${state.mode}`;
    const leftVis = 1 + 1 + 1 + 'the strats'.length + 2;
    const rightShown = right.length > W - leftVis - 1 ? right.slice(-(W - leftVis - 1)) : right;
    const header = prow([
      { t: ' ' },
      { t: '▌', s: C.accent },
      { t: ' ' },
      { t: 'the strats', s: C.bold },
      { t: '  ' },
      { t: rightShown, s: C.dim },
    ], C.panel + C.text);

    // body
    let bodyLines;
    if (!state.transcript.length) {
      const rowsArt = [
        [' ', '█', ' '],
        ['█', '█', '█'],
        ['█', '█', '█'],
        ['█', '█', '█'],
      ];
      const artW = 5;
      const padL = ' '.repeat(Math.max(0, Math.floor((W - artW) / 2)));
      const artLines = rowsArt.map(([a, b, c], i) => prow([
        { t: padL },
        { t: a, s: i === 0 && a === ' ' ? '' : C.dim },
        { t: ' ' },
        { t: b, s: C.accent },
        { t: ' ' },
        { t: c, s: C.dim },
      ], C.bg + C.text));
      const title = prow([{ t: ' '.repeat(Math.max(0, Math.floor((W - 10) / 2))) }, { t: 'the strats', s: C.bold }], C.bg + C.text);
      const hint = prow([{ t: ' '.repeat(Math.max(0, Math.floor((W - 42) / 2))) }, { t: 'type a message · /launch a model · /help', s: C.faint }], C.bg + C.text);
      const block = [...artLines, prow([{ t: '' }], C.bg), title, hint];
      const topPad = Math.max(0, Math.floor((bodyH - block.length) / 2));
      bodyLines = [
        ...Array.from({ length: topPad }, () => prow([{ t: '' }], C.bg)),
        ...block,
      ];
      while (bodyLines.length < bodyH) bodyLines.push(prow([{ t: '' }], C.bg));
      bodyLines = bodyLines.slice(0, bodyH);
    } else {
      const lines = [];
      for (const msg of state.transcript) {
        if (msg.role === 'user') {
          for (const l of wrap(msg.text, W - 5)) {
            lines.push(prow([{ t: ' ▍ ', s: C.accent }, { t: l }], C.userBg + C.text));
          }
          lines.push(prow([{ t: '' }], C.userBg + C.text));
        } else if (msg.role === 'assistant') {
          let think = msg.reasoning || '';
          let body = msg.text || '';
          const tm = body.match(/<think>([\s\S]*?)(?:<\/think>|$)/);
          if (tm) { think = (think ? think + '\n' : '') + tm[1]; body = body.replace(tm[0], ''); }
          if (think.trim()) {
            wrap(think, W - 4).forEach((l, i) => {
              lines.push(prow([{ t: ` ${(i === 0 ? '∴ ' : '  ') + l}` }], C.bg + C.faint));
            });
          }
          for (const l of wrap(stripMd(body) || '…', W - 2)) {
            lines.push(prow([{ t: ` ${l}` }], C.bg + C.text));
          }
          lines.push(prow([{ t: '' }], C.bg));
        } else {
          for (const l of wrap(msg.text, W - 4)) {
            lines.push(prow([{ t: ` • ${l}` }], C.bg + C.faint));
          }
        }
      }
      bodyLines = lines.slice(-bodyH);
      while (bodyLines.length < bodyH) bodyLines.unshift(prow([{ t: '' }], C.bg));
    }

    // composer box
    const innerW = W - 4;
    const tail = state.input.length > innerW ? state.input.slice(-innerW) : state.input;
    const placeholder = 'Ask The Strats anything...  (/help)';
    const midStyle = state.input ? C.text : C.faint;
    const midPlain = state.input ? tail : placeholder.slice(0, innerW);
    const boxTop = C.border + C.bg + '╭' + '─'.repeat(W - 2) + '╮' + C.reset;
    const boxMid = C.border + C.bg + '│ ' + C.reset + C.bg + midStyle + midPlain + ' '.repeat(Math.max(0, innerW - midPlain.length)) + C.border + C.bg + ' │' + C.reset;
    const boxBot = C.border + C.bg + '╰' + '─'.repeat(W - 2) + '╯' + C.reset;

    // footer
    const spinCh = state.busy ? SPINNER[Math.floor(Date.now() / 90) % SPINNER.length] : '●';
    const elapsed = state.busy ? ` ${Math.round((Date.now() - state.busySince) / 1000)}s` : '';
    const leftTxt = ` ${state.statusText}${elapsed}`;
    const rightTxt = 'enter send · ^c cancel · ^d exit ';
    const gap = Math.max(1, W - leftTxt.length - 1 - rightTxt.length - 1);
    const footer = prow([
      { t: ' ', s: state.busy ? C.accent : C.faint },
      { t: spinCh, s: state.busy ? C.accent : C.faint },
      { t: ' ' + leftTxt.slice(1) },
      { t: ' '.repeat(gap) },
      { t: rightTxt, s: C.faint },
    ], C.bg + C.dim);

    const popupLines = [];
    if (popupH) {
      let start = 0;
      if (cmdMatches.length > 6) {
        start = Math.min(Math.max(0, state.cmdIdx - 2), cmdMatches.length - 6);
        if (state.cmdIdx < start) start = state.cmdIdx;
        if (state.cmdIdx >= start + 6) start = state.cmdIdx - 5;
      }
      cmdMatches.slice(start, start + 6).forEach((cmd, vi) => {
        const sel = start + vi === state.cmdIdx;
        const desc = cmd.desc.slice(0, Math.max(0, W - (6 + cmd.name.length)));
        popupLines.push(prow([
          { t: sel ? ' ▍ ' : '   ', s: sel ? C.accent : '' },
          { t: '/' + cmd.name, s: sel ? C.bold : C.dim },
          { t: '  ' + desc, s: C.faint },
        ], (sel ? C.userBg : C.panel) + C.text));
      });
    }

    const inputRow = 1 + bodyH + popupH + 2; // 1-based: header, body, popup, boxtop, mid
    const cursorCol = 3 + tail.length;
    const frame = [header, ...bodyLines, ...popupLines, boxTop, boxMid, boxBot, footer].join('\r\n');
    process.stdout.write('\x1b[H' + frame + `\x1b[${inputRow};${cursorCol}H`);
  }

  const sys = (text) => { state.transcript.push({ role: 'system', text }); };
  function setBusy(label) {
    state.busy = true;
    state.busyLabel = label;
    state.busySince = Date.now();
    state.statusText = label;
  }
  function clearBusy() {
    state.busy = false;
    state.busyLabel = '';
    state.abort = null;
  }

  // spinner/elapsed ticker
  const ticker = setInterval(() => { if (state.busy) render(); }, 120);

  async function runChat(text) {
    state.transcript.push({ role: 'user', text });
    const msg = { role: 'assistant', text: '', reasoning: '' };
    state.transcript.push(msg);
    state.abort = new AbortController();
    setBusy('generating');
    render();
    const appendNote = (note) => {
      const unclosed = msg.text.lastIndexOf('<think>') > msg.text.lastIndexOf('</think>');
      msg.text += `${unclosed ? '</think>' : ''}\n${note}`;
    };
    try {
      const answer = await streamChat(text, chatHistory, {
        onDelta: (t) => { msg.text += t; render(); },
        onReasoning: (t) => { msg.reasoning += t; render(); },
        onError: (m) => { appendNote(`[error] ${m}`); },
      }, state.abort.signal);
      chatHistory.push({ role: 'user', content: text });
      if (answer) chatHistory.push({ role: 'assistant', content: answer });
    } catch (err) {
      const aborted = err.name === 'AbortError' || /abort|terminated/i.test(err.message ?? '');
      appendNote(aborted ? '(stopped)' : `[error] ${err.message}`);
    }
    clearBusy();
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
      else if (cmd === 'chat') { if (arg) return void runChat(arg); sys('usage: /chat <message>'); }
      else if (cmd === 'status') sys(summaryLines(await fetchSummary()).join('\n'));
      else if (cmd === 'models' || cmd === 'model') {
        const [native, q4] = await Promise.all([
          api('/api/native'),
          api('/api/qwen4/status').catch(() => null),
        ]);
        const loaded = new Set((native?.instances ?? []).map((i) => i.model));
        const lines = (native?.installed?.models ?? []).map((m) => `${loaded.has(m.model) ? '●' : '○'} ${display(m.model)}`);
        if (q4) {
          const qwen = q4.running
            ? `● Qwen4-35B-A3B (qwen4) · ctx ${q4.running.contextMax ?? 32768} · running pid ${q4.running.pid}`
            : q4.present
              ? '○ Qwen4-35B-A3B (qwen4) · /launch qwen4'
              : '○ Qwen4-35B-A3B (qwen4) — files missing';
          lines.push(qwen);
        }
        sys(lines.length ? lines.join('\n') : 'no installed models found');
      } else if (cmd === 'mode') {
        if (!['normal', 'performance', 'sport'].includes(arg)) sys('usage: /mode <normal|performance|sport>');
        else {
          const r = await api('/api/machine-guard/settings', { method: 'POST', body: { mode: arg } });
          sys(`mode → ${r.mode} (cap ${r.effectiveCapGb} GB${arg === 'sport' ? ', thermal guard off' : ''})`);
        }
      } else if (cmd === 'launch') {
        if (!arg) sys('usage: /launch <model|qwen4>');
        else if (arg.toLowerCase() === 'qwen4') {
          const r = await api('/api/qwen4/launch', { method: 'POST', body: {} });
          sys(r.alreadyRunning ? `qwen4 already running (pid ${r.pid}) — just type to chat with it` : `qwen4 launching (pid ${r.pid}, arena ${r.arenaGb} GB @ ${r.mode}) — resident in ~25 s, then just type to chat with it`);
        } else {
          setBusy(`loading ${display(arg)}`);
          render();
          const { model, jobId } = await startNativeLoad(arg);
          if (jobId) await waitForJob(jobId, () => {});
          clearBusy();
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
      clearBusy();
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
    if (state.busy) { sys('busy — ^c to cancel, or wait for it to finish'); render(); return; }
    if (text.startsWith('/')) void runSlash(text.slice(1));
    else void runChat(text);
    render();
  }

  let cleaned = false;
  function exitTui() {
    if (cleaned) return;
    cleaned = true;
    clearInterval(ticker);
    process.stdout.write('\x1b[?1049l\x1b[?25h');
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
          const matches = getCmdMatches();
          if (matches.length && (m[1] === 'A' || m[1] === 'B')) {
            state.cmdIdx = (state.cmdIdx + (m[1] === 'A' ? -1 : 1) + matches.length) % matches.length;
          } else if (m[1] === 'A' && state.history.length) { state.histIdx = Math.min(state.histIdx + 1, state.history.length - 1); state.input = state.history[state.histIdx]; }
          else if (m[1] === 'B' && state.histIdx > 0) { state.histIdx -= 1; state.input = state.history[state.histIdx]; }
          render();
          i += m[0].length;
          continue;
        }
        state.cmdDismissed = true; // lone Esc closes the command popup
        render();
        i++;
        continue;
      }
      if (c === '\x03') { // Ctrl-C
        if (state.abort) state.abort.abort();
        else if (state.input) state.input = '';
        render(); i++; continue;
      }
      if (c === '\x04') { if (!state.input && !state.busy) exitTui(); i++; continue; }
      if (c === '\x15') { state.input = ''; render(); i++; continue; } // Ctrl-U
      if (c === '\x17') { state.input = state.input.replace(/\s*\S+\s*$/, ''); render(); i++; continue; } // Ctrl-W
      if (c === '\t') {
        const matches = getCmdMatches();
        if (matches.length) { const cmd = matches[state.cmdIdx % matches.length]; state.input = '/' + cmd.name + (cmd.arg ? ' ' : ''); state.cmdIdx = 0; }
        else if (!state.input) state.input = '/';
        render(); i++; continue;
      }
      if (c === '\r' || c === '\n') {
        const matches = getCmdMatches();
        if (matches.length && !state.input.includes(' ')) {
          const cmd = matches[state.cmdIdx % matches.length];
          if (cmd.arg) { state.input = '/' + cmd.name + ' '; state.cmdIdx = 0; render(); }
          else { state.input = '/' + cmd.name; submit(); }
        } else submit();
        i++; continue;
      }
      if (c === '\x7f' || c === '\x08') { state.input = state.input.slice(0, -1); state.cmdIdx = 0; state.cmdDismissed = false; render(); i++; continue; }
      if (c >= ' ') { state.cmdIdx = 0; state.cmdDismissed = false; state.input += c; render(); }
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

const KNOWN_COMMANDS = ['status', 'models', 'model', 'launch', 'unload', 'stop', 'mode', 'chat', 'help', 'exit', 'quit'];

// `--launch qwen3.8-flash-next` (or --launch=...) -> `launch qwen3.8-flash-next`
function flagToCommand(args) {
  const first = args[0] ?? '';
  if (!first.startsWith('--')) return null;
  const eq = first.indexOf('=');
  const name = (eq > 0 ? first.slice(2, eq) : first.slice(2)).toLowerCase();
  const val = (eq > 0 ? first.slice(eq + 1) : args.slice(1).join(' ')).trim();
  switch (name) {
    case 'launch': return `launch ${val}`.trim();
    case 'unload': return `unload ${val}`.trim();
    case 'mode': return `mode ${val}`.trim();
    case 'chat': case 'message': return `chat ${val}`.trim();
    case 'stop': return 'stop';
    case 'status': return 'status';
    case 'models': case 'model': return 'models';
    case 'help': return 'help';
    default: return null;
  }
}

async function main() {
  await ensureHost();
  const args = process.argv.slice(2);
  if (args.length) {
    try {
      let line = flagToCommand(args);
      if (!line && args[0].startsWith('--')) {
        console.error(`unknown option "${args[0]}" — try \`tstrats --help\``);
        process.exitCode = 2;
        return;
      }
      if (!line) {
        // Bare words are a chat message (opencode-style), known words run as commands.
        line = KNOWN_COMMANDS.includes(args[0].toLowerCase()) ? args.join(' ') : `chat ${args.join(' ')}`;
      }
      await runCommand(line);
    }
    catch (err) { console.error(`tstrats: ${err.message}`); process.exitCode = 1; }
    return;
  }
  if (process.stdin.isTTY && process.stdout.isTTY) await tui();
  else await repl();
}

main().catch((err) => { console.error(`tstrat: ${err.message}`); process.exitCode = 1; });
