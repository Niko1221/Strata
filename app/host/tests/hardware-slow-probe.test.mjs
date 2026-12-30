// A Windows PowerShell that needs longer than its limit (a busy PC, the first start) says nothing about the graphics card. It was read as
// "No compatible GPU detected", and the page, which asks once, kept that until a reload.
import test from 'node:test';
import assert from 'node:assert/strict';
import cp from 'node:child_process';
import { promisify } from 'node:util';
import { syncBuiltinESMExports } from 'node:module';
import { mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const home = mkdtempSync(join(tmpdir(), 'strata-slow-probe-')); mkdirSync(join(home, 'models'));
Object.assign(process.env, { STRATA_HOME: home, STRATA_DATA_DIR: home, STRATA_WORKSPACE: home, STRATA_MODELS_DIR: join(home, 'models') });
delete process.env.STRATA_TEST_HARDWARE;
let takes = 6000, cpuTakes = 0, cpus = '', card = 'AMD Radeon RX 7800 XT', asked = 0;   // how long PowerShell needs (the processor question, when it differs), and what it finds
const real = cp.execFile;
cp.execFile = (...a) => real(...a);
cp.execFile[promisify.custom] = async (cmd, args, { timeout }) => {
  if (cmd !== 'powershell.exe') throw Object.assign(new Error('not here'), { code: 'ENOENT' });
  asked++; const cpu = args.at(-1).includes('Win32_Processor');
  if ((cpu && cpuTakes || takes) > timeout) throw Object.assign(new Error('Command failed'), { killed: true, signal: 'SIGTERM' });
  if (cpu) return { stdout: cpus };
  return { stdout: args.at(-1).includes('Win32_VideoController') && card ? JSON.stringify({ Name: card, PNPDeviceID: 'PCI\\VEN_1002' }) : '' };
};
syncBuiltinESMExports();
const hardware = await import('../server/hardware.mjs');
Object.defineProperty(process, 'platform', { value: 'win32' });
test.after(() => { try { rmSync(home, { recursive: true, force: true }); } catch { /* the PC still holds it */ } });
const names = hw => hw.gpus.map(g => g.name);

test('a PowerShell over its time limit gets a second, longer look, and the page is told what that one found', async () => {
  const first = await hardware.detect({ force: true });
  assert.deepEqual(names(first), [], 'the start does not wait for the second look');
  assert.deepEqual(names(await hardware.settled()), [card]);
  assert.deepEqual(names(hardware.cachedHardware()), [card]);
  const route = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8').replaceAll('\r\n', '\n').split("if (path === '/api/hardware') {")[1].split('\n  }\n')[0];
  assert.match(route, /await hardware\.settled\(\)/);
});

test('a later slow look does not take the card away again, not even one that never ends', async () => {
  takes = 60_000;
  assert.deepEqual(names(await hardware.detect({ force: true })), [card]);
  assert.deepEqual(names(await hardware.settled()), [card]);
});

test('an answer in time counts as it is, and nothing is asked twice', async () => {
  takes = 100; card = ''; asked = 0;
  assert.deepEqual(names(await hardware.detect({ force: true })), []);
  await hardware.settled();
  assert.equal(asked, 2, 'the processor and the cards, once each');
});

test('when only the processor question is late, the cards that answered count, and the known processor stays', async () => {
  takes = 100; card = 'AMD Radeon RX 7800 XT'; cpus = JSON.stringify({ DeviceID: 'CPU0', Name: 'Ryzen 7', NumberOfCores: 8, NumberOfLogicalProcessors: 16, MaxClockSpeed: 4200 });
  assert.equal((await hardware.detect({ force: true })).cpu.cores, 8);
  cpuTakes = 60_000; card = 'Intel(R) Arc(TM) A770';
  const now = await hardware.detect({ force: true });
  assert.deepEqual([names(now), now.accelerator.label], [[card], card], 'another card is in the PC now');
  assert.equal(now.cpu.cores, 8);
  assert.deepEqual(names(await hardware.settled()), [card]);
  card = ''; assert.deepEqual(names(await hardware.detect({ force: true })), [], 'the card is unplugged');
  await hardware.settled();
});
