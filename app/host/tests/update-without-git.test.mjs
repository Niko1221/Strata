// Strata can be updated on a PC without git, with a git that fails, and with a chat whose folder is gone: the look at the folders is a courtesy.
import test from 'node:test';
import assert from 'node:assert/strict';
import { chmodSync, copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { rig, skip } from './helpers/turn-results-rig.mjs';

test('the update is prepared after a finished chat without git, with a broken git and with a missing folder', { skip, timeout: 60_000 }, async t => {
  const r = await rig(t), path = process.env.PATH, bin = join(r.dir, 'bin'), gone = join(r.dir, 'gone'); mkdirSync(bin); mkdirSync(gone);
  t.after(() => { process.env.PATH = path; });
  await r.send('a', 'SCRIPT:echo hello'); await r.send('b', 'SCRIPT:echo hello', undefined, { folder: gone });
  const states = async () => { const { checkpoint } = await r.bridge.prepareForUpdate(); const { workspaces } = JSON.parse(readFileSync(checkpoint, 'utf8')); await r.bridge.resumeAfterUpdate(); return workspaces; };
  process.env.PATH = bin;
  const none = await states(); assert.deepEqual(none.map(w => w.repository), [null, null]);
  // where.exe does not know the words and ends with an error, as a broken git does.
  if (process.platform === 'win32') copyFileSync(join(process.env.SystemRoot, 'System32', 'where.exe'), join(bin, 'git.exe')); else { writeFileSync(join(bin, 'git'), '#!/bin/sh\necho "fatal: detected dubious ownership" >&2\nexit 128\n'); chmodSync(join(bin, 'git'), 0o755); }
  rmSync(gone, { recursive: true });
  assert.deepEqual((await states()).map(w => w.repository), [null, null]);
});
