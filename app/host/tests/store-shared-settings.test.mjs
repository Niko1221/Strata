import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, readFileSync, readdirSync, writeFileSync, existsSync } from 'node:fs';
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

function importStore({ home, shared, terminalFile }) {
  const script = `
    const store = await import(${JSON.stringify(store)});
    process.stdout.write(JSON.stringify({ serving: store.get().serving, setup: store.get().setup }));
  `;
  const run = spawnSync(process.execPath, ['--input-type=module', '-e', script], {
    env: { ...process.env, STRATA_HOME: home, STRATA_MODELS_DIR: join(home, 'models'), STRATA_SETTINGS_FILE: shared, STRATA_TERMINAL_SETTINGS_FILE: terminalFile },
    encoding: 'utf8',
  });
  assert.equal(run.status, 0, run.stderr);
  return JSON.parse(run.stdout);
}

test('first-setup link (store): terminal-only config is not imported at startup before a choice', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-link-store-'));
  const home = join(dir, 'home'), shared = join(dir, 'app-settings.json'), terminalFile = join(dir, 'terminal-settings.json');
  const dataFolder = join(dir, 'terminal-data'); mkdirSync(dataFolder, { recursive: true });
  writeFileSync(terminalFile, JSON.stringify({ data_dir: dataFolder, data_dir_at: 1700000000, serving: { api_key: 'sk-cli', port: 8080, updated_at: 1700000000, writer: 'cli' } }));
  const out = importStore({ home, shared, terminalFile });
  assert.equal(existsSync(shared), false);
  assert.equal(readdirSync(dir).filter(name => name.startsWith('app-settings.json')).length, 0);
  assert.notEqual(out.serving.apiKey, 'sk-cli');
});

test('first-setup link (store): a profiles-only Terminal defers the startup import', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-link-store-'));
  const home = join(dir, 'home'), shared = join(dir, 'app-settings.json'), terminalFile = join(dir, 'terminal-settings.json');
  writeFileSync(terminalFile, JSON.stringify({ profiles: [{ name: 'only-profile' }] }));
  importStore({ home, shared, terminalFile });
  assert.equal(existsSync(shared), false);
});

test('first-setup link (store): a brand-new install creates no shared file at startup', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-link-store-'));
  const home = join(dir, 'home'), shared = join(dir, 'app-settings.json'), terminalFile = join(dir, 'terminal-settings.json');
  importStore({ home, shared, terminalFile });
  assert.equal(existsSync(shared), false);
  assert.equal(readdirSync(dir).filter(name => name.startsWith('app-settings.json')).length, 0);
});

test('first-setup link (store): a recorded separate choice is never auto-imported on startup', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-link-store-'));
  const home = join(dir, 'home'), shared = join(dir, 'app-settings.json'), terminalFile = join(dir, 'terminal-settings.json');
  const appFolder = join(dir, 'app-data'); mkdirSync(appFolder, { recursive: true });
  writeFileSync(shared, JSON.stringify({ schema_version: 1, data_dir: appFolder, install_sync: { link_mode: 'separate', link_source: 'gui', link_recorded_at: 1700000000, updated_at: 1700000000, writer: 'gui' } }));
  writeFileSync(terminalFile, JSON.stringify({ serving: { api_key: 'sk-cli', updated_at: 1700001000, writer: 'cli' } }));
  importStore({ home, shared, terminalFile });
  const written = JSON.parse(readFileSync(shared, 'utf8'));
  assert.equal(written.install_sync.link_mode, 'separate');
  assert.equal(written.install_sync.imported_at, undefined);
  assert.equal(written.serving, undefined);
  assert.equal(written.data_dir, appFolder);
});

test('first-setup link (store): a recorded imported choice never re-imports at startup', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-link-store-'));
  const home = join(dir, 'home'), shared = join(dir, 'app-settings.json'), terminalFile = join(dir, 'terminal-settings.json');
  const seeded = JSON.stringify({ schema_version: 1, install_sync: { link_mode: 'imported', link_source: 'gui', link_recorded_at: 1700000000, updated_at: 1700000000, writer: 'gui' } });
  const terminalText = JSON.stringify({ serving: { api_key: 'sk-cli', port: 8080, updated_at: 1700001000, writer: 'cli' } });
  writeFileSync(shared, seeded);
  writeFileSync(terminalFile, terminalText);
  importStore({ home, shared, terminalFile });
  assert.equal(readFileSync(shared, 'utf8'), seeded, 'startup must never import, even with a recorded choice');
  assert.equal(readFileSync(terminalFile, 'utf8'), terminalText, 'startup must never write the Terminal file');
  const written = JSON.parse(readFileSync(shared, 'utf8'));
  assert.equal(written.install_sync.link_mode, 'imported');
  assert.equal(written.install_sync.imported_at, undefined);
  assert.equal(written.serving, undefined);
});
