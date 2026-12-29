// An app that ends in the middle and starts again on the same files, until one life ends by itself. For the plays goal-better-life.mjs and goal-again-life.mjs.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

/** Lives until one ends by itself. `first` = the environment of the first life. */
export function lives(play, looks, env, first = {}) {
  const life = join(import.meta.dirname, play);
  const base = mkdtempSync(join(tmpdir(), 'better-')); let r, kills = -1;
  try { do { r = spawnSync(process.execPath, ['--no-warnings', life, base, String(looks)], { encoding: 'utf8', env: { ...process.env, ...env, ...(kills < 0 && first) } }); kills++; } while (kills < 200 && (r.status === null || (process.platform === 'win32' && r.status === 1 && !r.stderr && !r.stdout))); }
  finally { rmSync(base, { recursive: true, force: true, maxRetries: 20, retryDelay: 200 }); }
  assert.equal(r.status, 0, r.stdout + r.stderr); return { ...JSON.parse(r.stdout), kills };
}
