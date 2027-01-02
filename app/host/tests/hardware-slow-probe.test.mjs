// A Windows native hardware probe that needs longer than its limit (a busy PC, the first start) says nothing about the graphics card.
// It must not be treated as "No compatible GPU detected": the first look schedules a patient second look, and a later slow look keeps the known card/processor.
// Zero powershell.exe processes may ever be spawned (#12270).
import test from 'node:test';
import assert from 'node:assert/strict';
import cp from 'node:child_process';
import { promisify } from 'node:util';
import { syncBuiltinESMExports } from 'node:module';
import { mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const home = mkdtempSync(join(tmpdir(), 'strata-slow-probe-')); mkdirSync(join(home, 'models'));
Object.assign(process.env, {
  STRATA_HOME: home,
  STRATA_DATA_DIR: home,
  STRATA_WORKSPACE: home,
  STRATA_MODELS_DIR: join(home, 'models'),
  STRATA_SHELL_BRIDGE: 'http://127.0.0.1:49152',
  STRATA_SHELL_TOKEN: 'test-bridge-token',
});
delete process.env.STRATA_TEST_HARDWARE;

let mode = 'slow-once'; // 'slow-once' | 'always-slow' | 'fast' | 'cpu-late'
let card = 'AMD Radeon RX 7800 XT';
let processors = [];
let asked = 0;

const real = cp.execFile;
cp.execFile = (...a) => real(...a);
cp.execFile[promisify.custom] = async (cmd) => {
  assert.doesNotMatch(String(cmd), /powershell|pwsh/i, 'Windows hardware detection must never spawn PowerShell (#12270)');
  throw Object.assign(new Error('not here'), { code: 'ENOENT' });
};
syncBuiltinESMExports();

const realFetch = globalThis.fetch;
globalThis.fetch = async (url, init) => {
  if (!String(url).includes('/shell/win32/hardware')) return realFetch(url, init);
  asked++;
  if (mode === 'always-slow') {
    const err = new Error('The operation was aborted');
    err.name = 'AbortError';
    throw err;
  }
  if (mode === 'slow-once' && asked === 1) {
    const err = new Error('The operation was aborted');
    err.name = 'AbortError';
    throw err;
  }
  const body = {
    ok: true,
    cpuTimedOut: mode === 'cpu-late',
    processors: mode === 'cpu-late' ? [] : processors,
    videoControllers: card ? [{ Name: card, PNPDeviceID: 'PCI\\VEN_1002' }] : [],
    dxAdapters: [],
  };
  return { ok: true, status: 200, async json() { return body; } };
};

const hardware = await import('../server/hardware.mjs');
Object.defineProperty(process, 'platform', { value: 'win32' });
test.after(() => {
  globalThis.fetch = realFetch;
  try { rmSync(home, { recursive: true, force: true }); } catch { /* the PC still holds it */ }
});
const names = hw => hw.gpus.map(g => g.name);

test('a native Win32 hardware probe over its time limit gets a second, longer look, and the page is told what that one found', async () => {
  mode = 'slow-once'; asked = 0; card = 'AMD Radeon RX 7800 XT';
  const first = await hardware.detect({ force: true });
  assert.deepEqual(names(first), [], 'the start does not wait for the second look');
  assert.deepEqual(names(await hardware.settled()), [card]);
  assert.deepEqual(names(hardware.cachedHardware()), [card]);
  const route = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8').replaceAll('\r\n', '\n').split("if (path === '/api/hardware') {")[1].split('\n  }\n')[0];
  assert.match(route, /await hardware\.settled\(\)/);
});

test('a later slow look does not take the card away again, not even one that never ends', async () => {
  mode = 'always-slow';
  assert.deepEqual(names(await hardware.detect({ force: true })), [card]);
  assert.deepEqual(names(await hardware.settled()), [card]);
});

test('an answer in time counts as it is, and nothing is asked twice', async () => {
  mode = 'fast'; card = ''; asked = 0;
  assert.deepEqual(names(await hardware.detect({ force: true })), []);
  await hardware.settled();
  assert.equal(asked, 1, 'one native Win32 bridge hardware probe, no duplicate retries');
});

test('when only the processor part is late, the cards that answered count, and the known processor stays', async () => {
  mode = 'fast';
  card = 'AMD Radeon RX 7800 XT';
  processors = [{ id: 'CPU0', socket: '0', model: 'Ryzen 7', cores: 8, threads: 16, ghz: 4.2 }];
  assert.equal((await hardware.detect({ force: true })).cpu.cores, 8);

  mode = 'cpu-late';
  card = 'Intel(R) Arc(TM) A770';
  const now = await hardware.detect({ force: true });
  assert.deepEqual([names(now), now.accelerator.label], [[card], card], 'another card is in the PC now');
  assert.equal(now.cpu.cores, 8, 'known processor topology is preserved while processor probe is late');
  assert.deepEqual(names(await hardware.settled()), [card]);

  mode = 'fast';
  card = '';
  assert.deepEqual(names(await hardware.detect({ force: true })), [], 'the card is unplugged');
  await hardware.settled();
});
