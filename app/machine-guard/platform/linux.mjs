/**
 * PLATFORM (Linux): swap reader from /proc/meminfo contents.
 * Pure text parsing (injectable) — the caller reads the file, or passes
 * null on a non-Linux host. Swap used = SwapTotal − SwapFree.
 */

/**
 * @param {unknown} meminfoText
 * @returns {number|null} swap used, MB (kB → MB)
 */
export function parseLinuxSwapUsedMb(meminfoText) {
  if (typeof meminfoText !== 'string') return null;
  const total = meminfoFieldKb(meminfoText, 'SwapTotal:');
  const free = meminfoFieldKb(meminfoText, 'SwapFree:');
  if (total == null || free == null) return null;
  return Math.max(0, (total - free) / 1024);
}

function meminfoFieldKb(text, field) {
  const match = new RegExp(`^${field}\\s+([\\d.]+)\\s*kB`, 'im').exec(text);
  if (!match) return null;
  const value = Number(match[1]);
  return Number.isFinite(value) ? value : null;
}
