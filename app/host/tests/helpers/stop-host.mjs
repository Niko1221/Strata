/**
 * End a host that a test started, wait until it is gone, then remove its folder. Use it as ONE t.after hook, registered right after the spawn.
 * node:test runs the hooks in the order they were registered and skips the rest after one that throws. On Windows a folder in use cannot be removed: with the
 * removal registered first the hook that stops the host never ran, the host lived on and the test file never ended.
 * fs/promises.rm, not rmSync: rmSync of Node 24.12 fails at once on Windows, whatever maxRetries says.
 */
import { rm } from 'node:fs/promises';
export async function stopHost(child, ms = 8000) {
  if (!child || child.exitCode !== null || child.signalCode !== null) return;
  const gone = new Promise(resolve => child.once('exit', resolve));
  child.kill();
  const hard = setTimeout(() => child.kill('SIGKILL'), ms);
  await gone; clearTimeout(hard);
}
export const removeFolder = dir => rm(dir, { recursive: true, force: true, maxRetries: 20, retryDelay: 200 });
export async function stopAndRemove(child, dir) { await stopHost(child); await removeFolder(dir); }
