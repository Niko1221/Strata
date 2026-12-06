/**
 * Qwen4-35B-A3B custom-engine status for the GUI.
 *
 * Qwen4 is not a Strata Control family (Control's catalog has no qwen4
 * sizes), so it never appears in the native model library. It runs through
 * the standalone q4_lite Metal engine built in this repo
 * (`engine/build-q4lite/strata`) against a local pack + GGUF shards under
 * ~/Documents/Strata. This module reports that setup honestly — files
 * present or not, engine process running or not — and can stop the exact
 * engine process it matched in `ps` (re-verified by command line before
 * the signal, so a reused/guessed PID can never be killed through here).
 */
import { execFile, spawn, spawnSync } from 'node:child_process';
import { createWriteStream, existsSync, readdirSync } from 'node:fs';
import { homedir, tmpdir, totalmem } from 'node:os';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { promisify } from 'node:util';

const execFileP = promisify(execFile);

export function qwen4Paths(home = homedir()) {
  const docs = join(home, 'Documents', 'Strata');
  return {
    pack: join(docs, 'packs', 'qwen4-q2k'),
    packIndex: join(docs, 'packs', 'qwen4-q2k', 'index.txt'),
    shardsDir: join(docs, 'qwen4-35b-a3b-q2k', 'UD-Q2_K_XL'),
    profile: join(docs, 'qwen4-profile.bin'),
    engine: process.env.STRATA_QWEN4_ENGINE || join(home, 'strata', 'engine', 'build-q4lite', 'strata'),
  };
}

/** Find the custom engine process in `ps` output, or null. Pure, for tests. */
export function parseQwen4Process(psText) {
  for (const line of String(psText || '').split('\n')) {
    if (!line.includes('build-q4lite/strata') || !line.includes('qwen4')) continue;
    const pid = Number(line.trim().split(/\s+/)[0]);
    if (!Number.isInteger(pid) || pid <= 0) continue;
    const ctx = /--max-context\s+(\d+)/.exec(line)?.[1];
    return { pid, contextMax: ctx ? Number(ctx) : null };
  }
  return null;
}

/** Shard 1/2 by their `-00001-`/`-00002-` markers (a bare '00002' search also
 * matches "00001-of-00002", which silently picked the wrong shard). */
function pickShards(shards) {
  return {
    shard1: shards.find((s) => s.includes('-00001-')) ?? '',
    shard2: shards.find((s) => s.includes('-00002-')) ?? '',
  };
}

/**
 * Dynamic per-machine arena budget for the Qwen4 engine. The engine's
 * planned footprint is arena + ~4.9 GB of mapped weights/overhead
 * (measured on a 16 GB M5: 7.0 GB arena -> 11.9 GB planned, the fastest
 * configuration). Modes size the arena from total RAM so any Mac lands
 * on its own sweet spot instead of one machine's constants:
 *   sport       arena = clamp(RAM-8, 5, 12)  (bigger arena, low keep-free)
 *   performance arena = clamp(RAM-9, 4, 9)   (measured sweet spot)
 *   normal      arena = clamp(RAM-13, 3, 6)  (planned fits the ~RAM-8 cap)
 * keep-free is derived so planned stays inside RAM with headroom.
 * Pure (ramGb injectable), for tests.
 */
export function qwen4ArenaPlan(mode = 'performance', ramGb = totalmem() / 1073741824) {
  const m = ['sport', 'performance', 'normal'].includes(mode) ? mode : 'performance';
  const ram = Number.isFinite(ramGb) && ramGb > 0 ? ramGb : totalmem() / 1073741824;
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const r1 = (v) => Math.round(v * 10) / 10;
  const [raw, lo, hi] = m === 'sport' ? [ram - 8, 5, 12] : m === 'normal' ? [ram - 13, 3, 6] : [ram - 9, 4, 9];
  const arenaGb = r1(clamp(raw, lo, hi));
  const keepFreeGb = r1(clamp(ram - (arenaGb + 4.9), 2, Math.max(2, ram - 6)));
  return { mode: m, ramGb: r1(ram), arenaGb, keepFreeGb, plannedGb: r1(arenaGb + 4.9) };
}

export function buildQwen4Command(paths, shards, plan = qwen4ArenaPlan()) {
  const { shard1, shard2 } = pickShards(shards);
  const engineDir = dirname(dirname(paths.engine));
  return `cd ${engineDir} && STRATA_METAL_PREFETCH=10 STRATA_METAL_KEEP_FREE_GB=${Number(plan.keepFreeGb).toFixed(1)} STRATA_METAL_ARENA_GB=${Number(plan.arenaGb).toFixed(1)} ./build-q4lite/strata --pack ${paths.pack} --native ${join(paths.shardsDir, shard1)} --ple-gguf ${join(paths.shardsDir, shard2)} --expert-profile ${paths.profile} --max-context 32768 --mmap-experts --spec 2 --prefill auto --tokens "760,6511,314,9338,369" --max-new 64 --greedy --stats`;
}

/**
 * Exact argv for the GUI launch: the same measured run, in `--serve` mode
 * (stays resident, line protocol on stdin/stdout) instead of one-shot
 * generation. Pure, for tests. Returns null when a shard is missing.
 */
export function buildQwen4ServeArgs(paths, shards) {
  const { shard1, shard2 } = pickShards(shards);
  if (!shard1 || !shard2) return null;
  return [
    '--serve',
    '--pack', paths.pack,
    '--native', join(paths.shardsDir, shard1),
    '--ple-gguf', join(paths.shardsDir, shard2),
    '--expert-profile', paths.profile,
    '--max-context', '32768',
    '--mmap-experts',
    '--spec', '2',
    '--prefill', 'auto',
  ];
}

/** Why a GUI launch cannot run right now, or null when it can. Pure. */
export function qwen4LaunchBlocker(paths, shards, { pack, profile, engine }) {
  if (!engine) return 'The custom q4_lite engine binary is missing.';
  if (!pack) return 'The Qwen4 pack is missing (packs/qwen4-q2k/index.txt).';
  if (!profile) return 'The Qwen4 expert profile is missing (qwen4-profile.bin).';
  if (!buildQwen4ServeArgs(paths, shards)) return 'One of the Qwen4 GGUF shards is missing.';
  return null;
}

async function psText() {
  try {
    const { stdout } = await execFileP('ps', ['-axo', 'pid=,command='], { timeout: 5_000 });
    return stdout;
  } catch {
    return '';
  }
}

export async function qwen4Status({ mode } = {}) {
  const paths = qwen4Paths();
  const plan = qwen4ArenaPlan(mode);
  let shards = [];
  try {
    shards = readdirSync(paths.shardsDir).filter((n) => n.endsWith('.gguf')).sort();
  } catch { /* no shards directory: reported as absent below */ }
  const pack = existsSync(paths.packIndex);
  return {
    present: pack && shards.length > 0,
    pack,
    shards,
    profile: existsSync(paths.profile),
    engine: existsSync(paths.engine),
    enginePath: paths.engine,
    running: parseQwen4Process(await psText()),
    command: buildQwen4Command(paths, shards, plan),
    arenaPlan: plan,
  };
}

export async function stopQwen4Process(pid) {
  const running = parseQwen4Process(await psText());
  if (!running || running.pid !== Number(pid)) {
    throw new Error('No Qwen4 engine process matches that PID.');
  }
  process.kill(running.pid, 'SIGTERM');
  return { stopped: running.pid };
}

// The serve child this host spawned from the GUI, if still alive. Its stdio
// pipes are held open here (stdout/stderr drained to a log file) so the
// engine stays resident while the app runs; when the host exits the pipes
// close and the serve loop drains and stops on EOF.
let serveChild = null;
let serveCollector = null;
let serveBusy = false;
let qwen4GenChain = Promise.resolve();

/**
 * One in-flight serve generation: collects `T <id>` token lines until
 * `DONE` (resolve) or `ERR` (reject). Pure apart from the callback, for
 * tests. onToken fires per generated token id.
 */
export function createQwen4Collector(onToken) {
  const c = {
    ids: [],
    resolve: null,
    reject: null,
    promise: null,
    push(line) {
      if (line.startsWith('T ')) {
        const id = Number(line.slice(2).trim());
        if (Number.isInteger(id)) { c.ids.push(id); onToken?.(id); }
      } else if (line.startsWith('DONE')) c.resolve?.(c.ids);
      else if (line.startsWith('ERR')) c.reject?.(new Error(line.trim()));
    },
  };
  c.promise = new Promise((res, rej) => { c.resolve = res; c.reject = rej; });
  return c;
}

// Long-lived Python tokenizer sidecar (JSON-lines RPC, serialized calls).
let tokenizerProc = null;
let tokenizerBuf = '';
let tokenizerSeq = 0;
let tokenizerChain = Promise.resolve();
const tokenizerWaiters = new Map();

function tokenizerClient() {
  const call = (obj) => new Promise((resolve, reject) => {
    const id = ++tokenizerSeq;
    tokenizerWaiters.set(id, { resolve, reject });
    tokenizerProc.stdin.write(JSON.stringify({ id, ...obj }) + '\n');
  });
  const rpc = (obj) => {
    const p = tokenizerChain.then(() => call(obj));
    tokenizerChain = p.catch(() => {});
    return p;
  };
  return {
    encode: async (text) => (await rpc({ op: 'encode', text })).ids,
    decode: async (ids) => (await rpc({ op: 'decode', ids })).text,
  };
}

let tokenizerPython = null;

/** The tokenizer needs the third-party `regex` module, which not every
 *  python3 on a Mac has (Homebrew's lacks it). Test candidates for real
 *  and cache the first that imports it: env override, bundled control
 *  python, Framework pythons, then PATH fallbacks. */
function pickTokenizerPython() {
  if (tokenizerPython) return tokenizerPython;
  const candidates = [];
  if (process.env.STRATA_PYTHON) candidates.push(process.env.STRATA_PYTHON);
  if (process.env.STRATA_CONTROL_DIR) candidates.push(join(process.env.STRATA_CONTROL_DIR, 'python', 'bin', 'python3'));
  const fw = '/Library/Frameworks/Python.framework/Versions';
  try { for (const v of readdirSync(fw).sort().reverse()) candidates.push(join(fw, v, 'bin', 'python3')); } catch { /* no framework python */ }
  candidates.push('python3', '/opt/homebrew/bin/python3', '/usr/bin/python3');
  for (const p of [...new Set(candidates)]) {
    try {
      if (spawnSync(p, ['-c', 'import regex'], { timeout: 15000 }).status === 0) return (tokenizerPython = p);
    } catch { /* try the next candidate */ }
  }
  return (tokenizerPython = candidates[0] || 'python3');
}

function ensureTokenizer(ggufPath) {
  if (tokenizerProc && tokenizerProc.exitCode !== null) tokenizerProc = null;
  if (!tokenizerProc) {
    const script = join(dirname(fileURLToPath(import.meta.url)), 'qwen4-tokenizer-sidecar.py');
    const python = pickTokenizerPython();
    tokenizerProc = spawn(python, [script, ggufPath], { stdio: ['pipe', 'pipe', 'pipe'] });
    tokenizerBuf = '';
    tokenizerProc.stdout.on('data', (chunk) => {
      tokenizerBuf += chunk.toString();
      let nl;
      while ((nl = tokenizerBuf.indexOf('\n')) >= 0) {
        const line = tokenizerBuf.slice(0, nl); tokenizerBuf = tokenizerBuf.slice(nl + 1);
        if (!line.trim()) continue;
        try {
          const resp = JSON.parse(line);
          const w = tokenizerWaiters.get(resp.id);
          if (w) { tokenizerWaiters.delete(resp.id); if (resp.error) w.reject(new Error(resp.error)); else w.resolve(resp); }
        } catch { /* ignore malformed sidecar output */ }
      }
    });
    let errTail = '';
    tokenizerProc.stderr?.on('data', (c) => { errTail = (errTail + c.toString()).slice(-600); });
    const died = () => {
      tokenizerProc = null;
      const detail = errTail.trim() ? `: ${errTail.trim().slice(-300)}` : '';
      for (const w of tokenizerWaiters.values()) w.reject(new Error(`Qwen4 tokenizer sidecar died${detail}`));
      tokenizerWaiters.clear();
    };
    tokenizerProc.once('exit', died);
    tokenizerProc.once('error', died);
  }
  return tokenizerClient();
}

export async function launchQwen4({ mode } = {}) {
  const plan = qwen4ArenaPlan(mode);
  if (serveChild && !serveChild.killed && serveChild.exitCode === null) {
    return { pid: serveChild.pid, alreadyRunning: true, arenaGb: plan.arenaGb, keepFreeGb: plan.keepFreeGb, mode: plan.mode };
  }
  const running = parseQwen4Process(await psText());
  if (running) return { pid: running.pid, alreadyRunning: true, arenaGb: plan.arenaGb, keepFreeGb: plan.keepFreeGb, mode: plan.mode };

  const paths = qwen4Paths();
  let shards = [];
  try {
    shards = readdirSync(paths.shardsDir).filter((n) => n.endsWith('.gguf')).sort();
  } catch { /* reported by the blocker below */ }
  const blocker = qwen4LaunchBlocker(paths, shards, {
    pack: existsSync(paths.packIndex),
    profile: existsSync(paths.profile),
    engine: existsSync(paths.engine),
  });
  if (blocker) throw new Error(blocker);

  const log = createWriteStream(join(tmpdir(), 'strats-qwen4-serve.log'), { flags: 'a' });
  const child = spawn(paths.engine, buildQwen4ServeArgs(paths, shards), {
    cwd: dirname(dirname(paths.engine)),
    env: {
      ...process.env,
      STRATA_METAL_PREFETCH: '10',
      STRATA_METAL_KEEP_FREE_GB: Number(plan.keepFreeGb).toFixed(1),
      STRATA_METAL_ARENA_GB: Number(plan.arenaGb).toFixed(1),
    },
    stdio: ['pipe', 'pipe', 'pipe'],
  });
  serveChild = child;
  let buf = '';
  child.stdout?.on('data', (chunk) => {
    log.write(chunk);
    buf += chunk.toString();
    let nl;
    while ((nl = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, nl); buf = buf.slice(nl + 1);
      if (serveCollector) serveCollector.push(line);
    }
  });
  child.stderr?.pipe(log, { end: false });
  const forget = () => {
    if (serveChild === child) serveChild = null;
    serveCollector?.reject?.(new Error('Qwen4 engine exited during generation'));
    serveCollector = null;
    serveBusy = false;
    log.end();
  };
  child.once('exit', forget);
  child.once('error', forget);
  return { pid: child.pid, alreadyRunning: false, arenaGb: plan.arenaGb, keepFreeGb: plan.keepFreeGb, mode: plan.mode };
}

/**
 * Chat with the resident Qwen4 serve child: ChatML-tokenizes the history
 * via the Python sidecar, sends GEN on the serve stdin, and streams
 * decoded deltas as tokens land (cumulative decode, �-tail held back).
 * Only the host-launched child can answer — an externally started engine
 * has no pipes here, so stop it and launch from the app/tstrat instead.
 */
async function streamQwen4ChatRun({ messages, maxNew = 1024, onDelta, signal } = {}) {
  if (!serveChild || serveChild.killed || serveChild.exitCode !== null) {
    throw new Error('Qwen4 is not running in this app session — launch it first (/launch qwen4), then just type to chat.');
  }

  const paths = qwen4Paths();
  let shards = [];
  try { shards = readdirSync(paths.shardsDir).filter((n) => n.endsWith('.gguf')).sort(); } catch { /* handled below */ }
  const { shard1 } = pickShards(shards);
  if (!shard1) throw new Error('Qwen4 GGUF shard 1 (tokenizer) is missing.');

  const tok = ensureTokenizer(join(paths.shardsDir, shard1));
  const IM_START = 248045, IM_END = 248046;
  const ids = [];
  for (const m of messages ?? []) {
    const role = ['system', 'user', 'assistant'].includes(m.role) ? m.role : 'user';
    ids.push(IM_START, ...(await tok.encode(`${role}\n${String(m.content ?? '')}`)), IM_END, 198);
  }
  ids.push(IM_START, ...(await tok.encode('assistant\n')));

  serveBusy = true;
  const outIds = [];
  let prevText = '';
  const collector = createQwen4Collector(async (id) => {
    outIds.push(id);
    if (id === IM_END || signal?.aborted) return;
    try {
      const text = await tok.decode(outIds.filter((x) => x !== IM_END));
      if (text.endsWith('\uFFFD')) return; // split UTF-8 piece: wait for the next token
      if (text.length > prevText.length) {
        const d = text.slice(prevText.length);
        prevText = text;
        if (!signal?.aborted) onDelta?.(d);
      }
    } catch { /* streaming decode is best-effort; final decode below is authoritative */ }
  });
  serveCollector = collector;
  try {
    serveChild.stdin.write(`GEN ${Math.max(1, Number(maxNew) || 1024)} temperature=0 ${ids.join(',')}\n`);
    const timeout = new Promise((_, rej) => setTimeout(() => rej(new Error('Qwen4 generation timed out (900 s)')), 900_000));
    const genIds = await Promise.race([collector.promise, timeout]);
    const clean = genIds.filter((x) => x !== IM_END);
    const full = await tok.decode(clean);
    if (full.length > prevText.length && !signal?.aborted) onDelta?.(full.slice(prevText.length));
    return full;
  } finally {
    if (serveCollector === collector) serveCollector = null;
    serveBusy = false;
  }
}

/**
 * Serialized chat entry point. The serve protocol handles one generation
 * at a time: calls queue behind the in-flight one instead of erroring.
 * Client abort (Ctrl-C in tstrat) stops the stream immediately, but the
 * generation keeps draining in the background so token lines never leak
 * into the next reply — the queue releases only at DONE.
 */
export async function streamQwen4Chat({ messages, maxNew = 1024, onDelta, signal } = {}) {
  if (!serveChild || serveChild.killed || serveChild.exitCode !== null) {
    throw new Error('Qwen4 is not running in this app session — launch it first (/launch qwen4), then just type to chat.');
  }
  const run = () => streamQwen4ChatRun({ messages, maxNew, onDelta, signal });
  const p = qwen4GenChain.then(run, run);
  qwen4GenChain = p.catch(() => {});
  if (!signal) return p;
  const aborted = new Promise((_, rej) => {
    const err = Object.assign(new Error('aborted'), { name: 'AbortError' });
    if (signal.aborted) rej(err);
    else signal.addEventListener('abort', () => rej(err), { once: true });
  });
  return Promise.race([p, aborted]);
}
