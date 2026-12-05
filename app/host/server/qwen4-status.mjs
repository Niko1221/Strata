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
import { execFile, spawn } from 'node:child_process';
import { createWriteStream, existsSync, readdirSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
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

export function buildQwen4Command(paths, shards) {
  const { shard1, shard2 } = pickShards(shards);
  const engineDir = dirname(dirname(paths.engine));
  return `cd ${engineDir} && STRATA_METAL_PREFETCH=10 STRATA_METAL_KEEP_FREE_GB=5.2 STRATA_METAL_ARENA_GB=7.0 ./build-q4lite/strata --pack ${paths.pack} --native ${join(paths.shardsDir, shard1)} --ple-gguf ${join(paths.shardsDir, shard2)} --expert-profile ${paths.profile} --max-context 32768 --mmap-experts --spec 2 --prefill auto --tokens "760,6511,314,9338,369" --max-new 64 --greedy --stats`;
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

export async function qwen4Status() {
  const paths = qwen4Paths();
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
    command: buildQwen4Command(paths, shards),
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

export async function launchQwen4() {
  if (serveChild && !serveChild.killed && serveChild.exitCode === null) {
    return { pid: serveChild.pid, alreadyRunning: true };
  }
  const running = parseQwen4Process(await psText());
  if (running) return { pid: running.pid, alreadyRunning: true };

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
      STRATA_METAL_KEEP_FREE_GB: '5.2',
      STRATA_METAL_ARENA_GB: '7.0',
    },
    stdio: ['pipe', 'pipe', 'pipe'],
  });
  serveChild = child;
  child.stdout?.pipe(log, { end: false });
  child.stderr?.pipe(log, { end: false });
  const forget = () => { if (serveChild === child) serveChild = null; log.end(); };
  child.once('exit', forget);
  child.once('error', forget);
  return { pid: child.pid, alreadyRunning: false };
}
