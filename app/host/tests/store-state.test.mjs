import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, existsSync, readdirSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';

// store.mjs resolves its home from STRATA_HOME at import time: give each case a fresh home so the
// real ~/.strata is never touched.
function freshHome() {
  const home = mkdtempSync(join(tmpdir(), 'strata-state-test-'));
  mkdirSync(join(home, 'data'), { recursive: true });
  return home;
}
async function loadStore(home) {
  // store.mjs resolves its home from STRATA_HOME at import time; a query string busts the ESM
  // cache so every case gets its own module instance reading its own state file
  process.env.STRATA_HOME = home;
  const mod = await import(`../server/store.mjs?home=${encodeURIComponent(home)}`);
  return mod;
}

test('save writes a valid state file and leaves no temp files behind', async () => {
  const home = freshHome();
  const { save, update } = await loadStore(home);
  update({ current: 'model-a' });
  save();
  const file = join(home, 'data', 'state.json');
  const parsed = JSON.parse(readFileSync(file, 'utf8'));
  assert.equal(parsed.current, 'model-a');
  assert.deepEqual(readdirSync(join(home, 'data')).filter((n) => n.includes('.tmp-')), []);
  rmSync(home, { recursive: true, force: true });
});

test('a half-written state.json is kept aside as .corrupt and the host starts from defaults', async () => {
  const home = freshHome();
  const file = join(home, 'data', 'state.json');
  writeFileSync(file, '{"installed": {"m1": {"bytes": 5}, "cur');   // truncated mid-write
  const { get } = await loadStore(home);
  assert.equal(get().current, null);                                 // defaults, not a throw
  assert.ok(existsSync(`${file}.corrupt`), 'the corrupt file is kept for inspection');
  assert.ok(!existsSync(file), 'the corrupt file is out of the way of the next save');
  rmSync(home, { recursive: true, force: true });
});

test('after a corrupt state file, a save starts a fresh valid one', async () => {
  const home = freshHome();
  const file = join(home, 'data', 'state.json');
  writeFileSync(file, '{not json at all');
  const { save, update, get } = await loadStore(home);
  update({ current: 'model-b' });
  assert.equal(JSON.parse(readFileSync(file, 'utf8')).current, 'model-b');
  assert.ok(existsSync(`${file}.corrupt`));
  rmSync(home, { recursive: true, force: true });
});

test('an unreadable-but-valid home does not crash the import (no state file at all)', async () => {
  const home = freshHome();
  const { get } = await loadStore(home);
  assert.deepEqual(get().installed, {});
  rmSync(home, { recursive: true, force: true });
});
