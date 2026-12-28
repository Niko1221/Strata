/**
 * Offline PNG card rendering via the bundled `strata-cards` binary.
 * Starts the helper directly with execFile (no shell, no network) and removes the temp directory afterward.
 */
import { execFile } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { benchmarkFilename, sanitizeBenchmarkForCard } from './benchmark.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const execFileAsync = promisify(execFile);

/** Locate `strata-cards` without trusting client input. */
export function findCardsBinary({
  env = process.env,
  platform = process.platform,
  hostDir = resolve(HERE, '..'),
  execPath = process.execPath,
  exists = existsSync,
} = {}) {
  const exe = platform === 'win32' ? 'strata-cards.exe' : 'strata-cards';
  const candidates = [
    env.STRATA_CARDS_BIN,
    join(hostDir, '..', 'cards', exe),
    join(hostDir, '..', exe),
    join(hostDir, '..', 'cards', 'target', 'release', exe),
    join(hostDir, '..', 'desktop', 'src-tauri', 'resources', 'cards', exe),
    ...(execPath ? [join(dirname(execPath), exe), join(dirname(execPath), 'cards', exe)] : []),
  ].filter(p => typeof p === 'string' && p.trim().length > 0);
  for (const candidate of candidates) {
    const resolved = resolve(candidate);
    if (exists(resolved)) return resolved;
  }
  return null;
}

const PNG_MAGIC = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);

/** Render a sanitized benchmark result to a 2400x1260 PNG buffer using `strata-cards`. */
export async function renderBenchmarkCard(
  result,
  {
    style = 'standard',
    showGpu = true,
    showCpu = true,
    showRam = true,
    seed,
    helper,
    signal,
    run = execFileAsync,
  } = {},
) {
  if (style !== 'rank' && style !== 'standard') {
    throw Object.assign(new Error('Card style must be rank or standard.'), { code: 'invalid_style', status: 400 });
  }
  const sanitized = sanitizeBenchmarkForCard(result, { showGpu, showCpu, showRam });
  const hasWriting = ['conv', 'struct', 'prose'].some(k => sanitized.rows[k]?.tps > 0);
  if (!hasWriting) {
    throw Object.assign(new Error('No writing benchmark results available to render.'), { code: 'no_results', status: 400 });
  }

  const bin = helper !== undefined ? helper : findCardsBinary();
  if (!bin || !existsSync(bin)) {
    throw Object.assign(
      new Error('The card image helper (strata-cards) is not available in this installation.'),
      { code: 'renderer_unavailable', status: 503 },
    );
  }

  const usedSeed = Number.isInteger(seed) && seed >= 0
    ? seed
    : Number.isInteger(result?.seed) && result.seed >= 0
      ? result.seed
      : 1;

  const dir = await mkdtemp(join(tmpdir(), 'strata-card-'));
  try {
    const input = join(dir, 'result.json');
    await writeFile(input, JSON.stringify(sanitized), { mode: 0o600 });
    const args = ['render', '--result', input, '--out', dir, '--style', style, '--seed', String(usedSeed)];
    let stdout;
    try {
      ({ stdout } = await run(bin, args, { timeout: 60_000, windowsHide: true, signal }));
    } catch (err) {
      const msg = String(err?.stderr || err?.message || 'Card renderer failed.').trim().split(/\r?\n/).pop();
      throw Object.assign(new Error(msg || 'Card renderer failed.'), { code: 'renderer_failed', status: 500 });
    }
    let parsed;
    try {
      parsed = JSON.parse(String(stdout ?? '').trim());
    } catch {
      throw Object.assign(new Error('Card renderer returned an invalid response.'), { code: 'renderer_failed', status: 500 });
    }
    const outFile = parsed?.files?.[0];
    if (typeof outFile !== 'string' || !resolve(outFile).startsWith(resolve(dir))) {
      throw Object.assign(new Error('Card renderer did not produce an output image.'), { code: 'renderer_failed', status: 500 });
    }
    const buffer = await readFile(outFile);
    if (buffer.length < 24 || !buffer.subarray(0, 8).equals(PNG_MAGIC)) {
      throw Object.assign(new Error('Card renderer produced an invalid PNG.'), { code: 'renderer_failed', status: 500 });
    }
    return {
      buffer,
      dataUrl: 'data:image/png;base64,' + buffer.toString('base64'),
      filename: benchmarkFilename(sanitized),
      width: 2400,
      height: 1260,
      seed: usedSeed,
      style,
    };
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}
