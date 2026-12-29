// Stands in for the Harness in tests of checks: the same answer as harnessExec of check-runner.mjs. And the end of a side folder.
import { spawn, spawnSync } from 'node:child_process';
import { readdirSync, rmdirSync, unlinkSync } from 'node:fs';
import { join } from 'node:path';
import { KEEP, checkEnv, limit, listen } from '../../server/agent/check-runner.mjs';
const WIN = process.platform === 'win32';

/** Outside the Harness. A program that left the tree (its parent ended first) is not found by taskkill; the Harness way has no such gap. */
export function nodeExec({ argv, cwd, env, timeoutMs, quietMs, signal }) {
  return new Promise(done => {
    const r = { exit: null }, out = [], err = [], size = new Map([[out, 0], [err, 0]]);
    let child, over = false, grace;
    const finish = () => { if (over) return; over = true; clearInterval(late); clearTimeout(grace); watch.stop(); signal?.removeEventListener('abort', onAbort); child?.stdout?.destroy(); child?.stderr?.destroy(); done({ ...r, out: String(Buffer.concat(out)), err: String(Buffer.concat(err)) }); };
    const end = why => { if (over || r.timedOut || r.aborted || r.watch) return; r[why] = true; if (!child?.pid) return finish();
      if (WIN) spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore', timeout: 10_000 }); else { try { process.kill(-child.pid, 'SIGKILL'); } catch { /* gone */ } }
      grace = setTimeout(finish, 1000); };
    const onAbort = () => end('aborted'), late = limit(timeoutMs, () => end('timedOut')), watch = listen(() => end('watch'), quietMs);
    const take = list => chunk => { list.push(chunk); let n = size.get(list) + chunk.length; while (n > KEEP && list.length > 1) n -= list.shift().length; size.set(list, n); watch.hear(String(chunk)); };
    signal?.addEventListener('abort', onAbort, { once: true }); if (signal?.aborted) return onAbort();
    try { child = spawn(argv[0], argv.slice(1), { cwd, env: checkEnv(env), windowsHide: true, detached: !WIN, stdio: ['ignore', 'pipe', 'pipe'] }); } catch (e) { r.error = e.message; return finish(); }
    child.stdout.on('data', take(out)); child.stderr.on('data', take(err));
    child.on('error', e => { r.error = e.message; finish(); });
    child.on('exit', code => { r.exit = code; grace ??= setTimeout(() => { r.left = true; finish(); }, 1000); });   // a background program can hold the pipe for ever
    child.on('close', finish);
  });
}
/** Not rmSync: it does nothing for a path with a letter outside ASCII (Node 24.12, Windows). A link is removed, never followed. */
export function dropSide(side) { for (const e of readdirSync(side, { withFileTypes: true })) { const p = join(side, e.name); if (e.isDirectory() && !e.isSymbolicLink()) dropSide(p); else unlinkSync(p); } rmdirSync(side); }
