/** Native Save As for a rendered PNG (Monitor snapshot or Benchmark card). The client cannot choose a host path. */
import { writeFile } from 'node:fs/promises';
import { exec } from './util.mjs';
import { win32BridgeRequest } from './win32-bridge.mjs';

export function sanitizeSnapshotFilename(input, fallbackPrefix = 'Strata-Monitor') {
  const date = new Date().toISOString().replace(/[:.]/g, '-');
  const fallback = `${fallbackPrefix}-${date}.png`;
  if (typeof input !== 'string') return fallback;
  const trimmed = input.trim();
  if (!trimmed || /[/\\:\r\n\0]/.test(trimmed) || trimmed.includes('..')) return fallback;
  const clean = trimmed.replace(/[^A-Za-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '');
  if (!clean || clean.length > 120) return fallback;
  return clean.toLowerCase().endsWith('.png') ? clean : `${clean}.png`;
}

function sanitizeDialogTitle(input, fallback = 'Save image') {
  if (typeof input !== 'string') return fallback;
  const clean = input.replace(/[^A-Za-z0-9 _.-]/g, '').trim().slice(0, 64);
  return clean || fallback;
}

export function snapshotBytes(data) {
  if (typeof data !== 'string' || data.length > 24 * 1024 * 1024 || !/^data:image\/png;base64,[A-Za-z0-9+/=]+$/.test(data)) throw new Error('Expected a PNG screenshot smaller than 18 MB.');
  const bytes = Buffer.from(data.slice(data.indexOf(',') + 1), 'base64');
  if (bytes.length < 24 || !bytes.subarray(0, 8).equals(Buffer.from([137,80,78,71,13,10,26,10])) || bytes.toString('ascii', 12, 16) !== 'IHDR') throw new Error('Invalid PNG screenshot.');
  return bytes;
}

export async function saveSnapshot(data, { filename, title, platform = process.platform, run = exec, write = writeFile, windowsDialog = null } = {}) {
  const bytes = snapshotBytes(data);
  const name = sanitizeSnapshotFilename(filename, 'Strata-Monitor');
  const promptTitle = sanitizeDialogTitle(title, name.startsWith('Strata-Benchmark') ? 'Save Benchmark card' : 'Save Monitor screenshot');
  if (platform === 'win32') {
    const res = windowsDialog
      ? await windowsDialog({ title: promptTitle, filename: name })
      : await win32BridgeRequest('/shell/dialog/save', { method: 'POST', body: { title: promptTitle, filename: name }, timeoutMs: 24 * 3600_000 });
    if (!res) return { download: true, name };
    if (res.cancelled) return { cancelled: true };
    if (res.ok === false) throw new Error('The save dialog could not open. Try saving the screenshot again.');
    const path = String(res.path ?? '').trim();
    if (!path) return { cancelled: true };
    await write(path, bytes);
    return { saved: true, name: path.split(/[\\/]/).at(-1) };
  }
  let result;
  try {
    if (platform === 'darwin') result = await run('osascript', ['-e', `POSIX path of (choose file name with prompt "${promptTitle}" default name "${name}")`]);
    else result = await run('zenity', ['--file-selection', '--save', '--confirm-overwrite', `--title=${promptTitle}`, `--filename=${name}`, '--file-filter=PNG images | *.png']);
  } catch (e) {
    if (/User canceled|\(-128\)/i.test(e.stderr ?? '') || (platform === 'linux' && e.code === 1)) return { cancelled: true };
    if (e.code === 'ENOENT') return { download: true, name };
    throw new Error('The save dialog could not open. Try saving the screenshot again.');
  }
  const path = result.stdout.trim();
  if (!path) return { cancelled: true };
  await write(path, bytes);
  return { saved: true, name: path.split(/[\\/]/).at(-1) };
}
