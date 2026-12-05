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
import { execFile } from 'node:child_process';
import { existsSync, readdirSync } from 'node:fs';
import { homedir } from 'node:os';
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

export function buildQwen4Command(paths, shards) {
  const shard1 = shards.find((s) => s.includes('00001')) ?? '';
  const shard2 = shards.find((s) => s.includes('00002')) ?? '';
  const engineDir = dirname(dirname(paths.engine));
  return `cd ${engineDir} && STRATA_METAL_PREFETCH=10 STRATA_METAL_KEEP_FREE_GB=5.2 STRATA_METAL_ARENA_GB=7.0 ./build-q4lite/strata --pack ${paths.pack} --native ${join(paths.shardsDir, shard1)} --ple-gguf ${join(paths.shardsDir, shard2)} --expert-profile ${paths.profile} --max-context 32768 --mmap-experts --spec 2 --prefill auto --tokens "760,6511,314,9338,369" --max-new 64 --greedy --stats`;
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
