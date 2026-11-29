import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, writeFileSync, existsSync, statSync, utimesSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { readShared, mergeShared, sharedOverlay, importExisting, sharedSettingsFile } from '../server/shared-settings.mjs';

const temp = () => mkdtempSync(join(tmpdir(), 'strata-shared-'));
const at = 1_795_789_191.5;

test('merging serving keeps unknown keys and advances only that section', () => {
  const dir = temp(), file = join(dir, 'app-settings.json');
  writeFileSync(file, JSON.stringify({ schema_version: 1, keep: { mine: true }, serving: { port: 8080, updated_at: at - 10, writer: 'cli' }, setup: { complete: true, updated_at: at - 10, writer: 'cli' } }));
  const { data, changed, conflict } = mergeShared(file, { serving: { port: 18500, api_key: 'sk-live' } }, 'gui', at);
  assert.equal(changed, true);
  assert.equal(conflict, false);
  assert.deepEqual(data.keep, { mine: true });
  assert.equal(data.serving.port, 18500);
  assert.equal(data.serving.writer, 'gui');
  assert.equal(data.setup.writer, 'cli');
  assert.equal(JSON.parse(readFileSync(file, 'utf8')).serving.api_key, 'sk-live');
});

test('an older writer cannot overwrite a newer section', () => {
  const dir = temp(), file = join(dir, 'app-settings.json');
  writeFileSync(file, JSON.stringify({ serving: { port: 18500, updated_at: at, writer: 'gui' } }));
  const { changed, conflict, data } = mergeShared(file, { serving: { port: 8080 } }, 'cli', at - 1);
  assert.equal(changed, false);
  assert.equal(conflict, true);
  assert.equal(data.serving.port, 18500);
});

test('the app overlay reads CLI-written serving and setup values without mutating state', () => {
  const state = { serving: { apiKey: 'old', pauseServing: false, otherDevices: false }, beginner: { priority: 'balanced' }, setup: { complete: false, step: 1 } };
  const shared = { serving: { api_key: 'sk-cli', pause_serving: true, port: 8080, last_model: 'q2_0', last_profile: 'performance' }, setup: { complete: true, step: 4, priority: 'speed', context_length: 'recommended', read_images: true, gpu_idle: 'never' } };
  const out = sharedOverlay(state, shared);
  assert.equal(out.serving.apiKey, 'sk-cli');
  assert.equal(out.serving.pauseServing, true);
  assert.equal(out.setup.complete, true);
  assert.equal(out.beginner.priority, 'speed');
  assert.equal(state.serving.apiKey, 'old');
});

test('the app API key and the CLI model port stay distinct', () => {
  const shared = readShared('/nonexistent', {});
  assert.equal(shared.serving, undefined);
  const out = sharedOverlay({ serving: {} }, { serving: { api_key: 'sk-app', port: 8080 } });
  assert.equal(out.serving.apiKey, 'sk-app');
  assert.equal(out.serving.port, 8080);
});

test('import from the CLI backs up and copies no chat keys', () => {
  const dir = temp(), appFile = join(dir, 'app-settings.json'), terminalFile = join(dir, 'settings.json'), stateFile = join(dir, 'state.json');
  writeFileSync(appFile, JSON.stringify({ data_dir: '/models', serving: { port: 18500, updated_at: at - 100, writer: 'gui' } }));
  writeFileSync(terminalFile, JSON.stringify({ data_dir: '/models', installs: ['/installs'], serving: { api_key: 'sk-cli', updated_at: at, writer: 'cli' } }));
  writeFileSync(stateFile, JSON.stringify({ serving: { apiKey: 'sk-app', pauseServing: false }, setup: { complete: true, step: 4 }, chats: [{ secret: 'never' }], agentSessions: [{ secret: 'never' }] }));
  utimesSync(stateFile, at - 200, at - 200);
  const result = importExisting({ appFile, terminalFile, stateFile, now: at + 10 });
  assert.equal(result.imported, true);
  assert.ok(result.backup && existsSync(result.backup));
  const data = JSON.parse(readFileSync(appFile, 'utf8'));
  assert.equal(data.serving.api_key, 'sk-cli');
  assert.equal(data.setup.complete, true);
  assert.equal(JSON.stringify(data).includes('never'), false);
});

test('a second import does not copy again', () => {
  const dir = temp(), appFile = join(dir, 'app-settings.json'), terminalFile = join(dir, 'settings.json'), stateFile = join(dir, 'state.json');
  writeFileSync(appFile, JSON.stringify({ serving: { port: 18500, updated_at: at, writer: 'gui' } }));
  writeFileSync(terminalFile, JSON.stringify({ serving: { api_key: 'sk-cli', updated_at: at + 1, writer: 'cli' } }));
  writeFileSync(stateFile, JSON.stringify({ serving: { apiKey: 'sk-app' } }));
  const first = importExisting({ appFile, terminalFile, stateFile, now: at + 2 });
  const again = importExisting({ appFile, terminalFile, stateFile, now: at + 3 });
  assert.equal(first.imported, true);
  assert.equal(again.imported, false);
});

test('legacy state.json is migrated once and is never written again', () => {
  const dir = temp(), appFile = join(dir, 'app-settings.json'), stateFile = join(dir, 'state.json');
  writeFileSync(stateFile, JSON.stringify({ serving: { apiKey: 'sk-legacy' }, chats: [] }));
  const result = importExisting({ appFile, terminalFile: join(dir, 'missing.json'), stateFile, now: at });
  assert.equal(result.imported, true);
  assert.equal(JSON.parse(readFileSync(appFile, 'utf8')).serving.api_key, 'sk-legacy');
  const again = importExisting({ appFile, terminalFile: join(dir, 'missing.json'), stateFile, now: at + 1 });
  assert.equal(again.imported, false);
});

test('a stale legacy block cannot win over a newer shared section', () => {
  const dir = temp(), appFile = join(dir, 'app-settings.json'), stateFile = join(dir, 'state.json');
  writeFileSync(appFile, JSON.stringify({ serving: { api_key: 'sk-new', updated_at: at, writer: 'cli' } }));
  writeFileSync(stateFile, JSON.stringify({ serving: { apiKey: 'sk-old' } }));
  utimesSync(stateFile, at - 100, at - 100);
  const result = importExisting({ appFile, terminalFile: join(dir, 'missing.json'), stateFile, now: at + 1 });
  assert.equal(result.imported, false);
  assert.equal(JSON.parse(readFileSync(appFile, 'utf8')).serving.api_key, 'sk-new');
});

test('the shared file has the platform path and atomic mode 0600', () => {
  const dir = temp(), file = join(dir, 'app-settings.json');
  assert.match(sharedSettingsFile({ XDG_DATA_HOME: dir }, 'darwin'), /app-settings\.json$/);
  mergeShared(file, { setup: { complete: true } }, 'gui', at);
  assert.equal(statSync(file).mode & 0o777, 0o600);
});
