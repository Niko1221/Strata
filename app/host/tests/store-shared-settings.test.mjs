import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const store = fileURLToPath(new URL('../server/store.mjs', import.meta.url));

test('the app store reads shared setup and writes serving back to the shared file', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-store-shared-'));
  const home = join(dir, 'home'), shared = join(dir, 'app-settings.json'), state = join(dir, 'state.json');
  writeFileSync(shared, JSON.stringify({
    schema_version: 1,
    serving: { port: 18500, updated_at: 10, writer: 'cli' },
    setup: { complete: true, step: 4, priority: 'speed', updated_at: 10, writer: 'cli' },
  }));
  writeFileSync(state, JSON.stringify({ setup: { complete: false, step: 1 }, beginner: { priority: 'balanced' }, chats: [{ secret: 'stay-private' }] }));
  const script = `
    const store = await import(${JSON.stringify(store)});
    const before = store.get();
    store.update({ serving: { ...before.serving, apiKey: 'sk-from-app', pauseServing: true } });
    process.stdout.write(JSON.stringify({ before, after: store.get() }));
  `;
  const run = spawnSync(process.execPath, ['--input-type=module', '-e', script], {
    env: { ...process.env, STRATA_HOME: home, STRATA_SETTINGS_FILE: shared },
    encoding: 'utf8',
  });
  assert.equal(run.status, 0, run.stderr);
  const out = JSON.parse(run.stdout);
  assert.equal(out.before.setup.complete, true);
  assert.equal(out.before.beginner.priority, 'speed');
  assert.equal(out.after.serving.apiKey, 'sk-from-app');
  assert.equal(out.after.serving.pauseServing, true);
  const written = JSON.parse(readFileSync(shared, 'utf8'));
  assert.equal(written.serving.api_key, 'sk-from-app');
  assert.equal(written.serving.pause_serving, true);
  assert.equal(written.serving.port, 18500);
  assert.equal(written.setup.priority, 'speed');
  assert.equal(JSON.stringify(written).includes('stay-private'), false);
  assert.equal(existsSync(join(home, 'data', 'state.json')), true);
});
