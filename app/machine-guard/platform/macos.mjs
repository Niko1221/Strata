/**
 * PLATFORM (macOS): swap reader via `sysctl vm.swapusage`. No privileges
 * needed. This is the only kind of file a "port" writes — OS calls live
 * here, never in core/. Returns null on any failure (unreported).
 */
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);

/**
 * Parse macOS `sysctl vm.swapusage` output.
 * Example: "total = 2048.00M  used = 1024.50M  encrypted = 1024.50M  flags = 0x0"
 * @param {unknown} text
 * @returns {number|null} swap used, MB
 */
export function parseSwapUsageMb(text) {
  if (typeof text !== 'string') return null;
  const match = /\bused\s*=\s*([\d.]+)\s*([KMGT])?/i.exec(text);
  if (!match) return null;
  const value = Number(match[1]);
  if (!Number.isFinite(value) || value < 0) return null;
  const unit = (match[2] ?? 'M').toUpperCase();
  const factor = { K: 1 / 1024, M: 1, G: 1024, T: 1024 * 1024 }[unit] ?? 1;
  return value * factor;
}

/**
 * Read swap used (MB) via macOS sysctl.
 * Injectable exec for tests: `exec(file, args) => Promise<{stdout}>`.
 * @param {(file: string, args: string[]) => Promise<{stdout: string}>} [exec]
 * @returns {Promise<number|null>}
 */
export async function readSwapUsedMb(exec = defaultExec) {
  try {
    const { stdout } = await exec('/usr/sbin/sysctl', ['vm.swapusage']);
    return parseSwapUsageMb(stdout);
  } catch {
    return null;
  }
}

function defaultExec(file, args) {
  return execFileAsync(file, args, { timeout: 5_000 });
}
