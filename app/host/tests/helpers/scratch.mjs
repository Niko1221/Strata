import { rmSync } from 'node:fs';

/**
 * The folder of a test, removed when the test has ended. The host and the agent keep their database open while they run, and Windows does not
 * delete an open file. So everything that uses the folder is stopped first, whatever was set up first in the test.
 */
const plans = new WeakMap();
function planOf(t) {
  let plan = plans.get(t);
  if (!plan) {
    plan = { stops: [], dirs: [] };
    plans.set(t, plan);
    t.after(async () => {
      for (const stop of plan.stops.reverse()) await stop();
      for (const dir of plan.dirs) await removeDir(dir);
    });
  }
  return plan;
}

/** Remove `dir` when the test ends, after everything given to stopFirst. */
export function removeLast(t, dir) { planOf(t).dirs.push(dir); return dir; }

/** Run `stop` when the test ends, before any folder is removed (the last one given runs first). */
export function stopFirst(t, stop) { planOf(t).stops.push(stop); }

/** End a process and wait until it is gone. */
export async function stopChild(child) {
  if (child.exitCode !== null || child.signalCode !== null) return;
  const gone = new Promise(resolve => child.once('exit', resolve));
  child.kill('SIGKILL');
  await gone;
}

/** Remove a folder; a file that a process which has just ended still holds is waited for. */
export async function removeDir(dir) {
  for (let attempt = 0; ; attempt++) {
    try { rmSync(dir, { recursive: true, force: true }); return; }
    catch (e) {
      if (attempt >= 50 || !['EPERM', 'EBUSY', 'ENOTEMPTY', 'EACCES'].includes(e.code)) throw e;
      await new Promise(r => setTimeout(r, 100));
    }
  }
}
