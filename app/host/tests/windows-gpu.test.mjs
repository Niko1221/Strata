import test from 'node:test';
import assert from 'node:assert/strict';
import { readGpuTelemetry } from '../server/device-probes.mjs';
import { luidName, parseDxAdapters, windowsOtherGpus, parseGpuCounterLine, createWindowsGpuReader, d3dkmtTemperatureC } from '../server/windows-gpu.mjs';

const dxRaw = JSON.stringify([
  { Description: 'AMD Radeon RX 9070 XT', VendorId: '4098', Luid: '90370', Dedicated: '17094934528', Software: '0' },
  { Description: 'Microsoft Basic Render Driver', VendorId: '5140', Luid: '1', Dedicated: '0', Software: '1' },
]);

test('the LUID is spelled as the performance counters spell it', () => {
  assert.equal(luidName('90370'), 'luid_0x00000000_0x00016102');
  assert.equal(luidName(String(0x12n * 2n ** 32n + 5n)), 'luid_0x00000012_0x00000005');
  assert.equal(luidName('nope'), null);
});

test('an AMD card on Windows gets its real memory size and a LUID, virtual monitors are not cards (#3727, #3836)', () => {
  const dx = parseDxAdapters(dxRaw);
  const cards = windowsOtherGpus([
    { Name: 'AMD Radeon RX 9070 XT', PNPDeviceID: 'PCI-A' },
    { Name: 'Meta Virtual Monitor', PNPDeviceID: 'ROOT-1' },
    { Name: 'Virtual Desktop Monitor', PNPDeviceID: 'ROOT-2' },
  ], dx);
  assert.equal(cards.length, 1);
  assert.equal(cards[0].vendor, 'amd');
  assert.equal(cards[0].vramGb, 15.9);
  assert.equal(cards[0].luid, 'luid_0x00000000_0x00016102');
});

test('without the registry list an AMD card is still listed, with no size', () => {
  const cards = windowsOtherGpus([{ Name: 'AMD Radeon RX 7900 XT', PNPDeviceID: 'PCI-B' }], parseDxAdapters('garbage'));
  assert.deepEqual(cards.map(c => [c.vendor, c.vramGb, c.luid]), [['amd', 0, null]]);
});

test('counter lines are read, and native Win32 bridge readings reach the card by its LUID', async () => {
  assert.equal(parseGpuCounterLine('nonsense'), null);
  const line = parseGpuCounterLine('G luid_0x00000000_0x00016102 37 4294967296');
  assert.equal(line.utilizationPct, 37);
  assert.equal(line.memoryUsedGb, 4);
  let calls = 0;
  const reader = createWindowsGpuReader({
    fetchTelemetry: async () => {
      calls++;
      return { ok: true, gpus: [{ luid: 'luid_0x00000000_0x00016102', utilizationPct: 37, memoryUsedGb: 4, temperatureC: 47 }, { luid: 'luid_0x00000000_0x00000001', utilizationPct: 0, memoryUsedGb: 0, temperatureC: null }] };
    },
    now: () => 5,
  });
  try {
    await reader.refresh();
    assert.equal(reader.read('LUID_0x00000000_0x00016102').utilizationPct, 37);
    assert.equal(reader.read('luid_0x00000000_0x00016102').temperatureC, 47);
    assert.equal(reader.read('luid_0x00000000_0x00099999'), null);
    assert.ok(calls >= 1);
  } finally { reader.stop(); }
});

test('temperature comes in tenths of a degree; no answer, zero and nonsense are not a reading', () => {
  assert.equal(d3dkmtTemperatureC(300), 30);
  assert.equal(d3dkmtTemperatureC(437), 44);
  assert.equal(d3dkmtTemperatureC(-1), null);
  assert.equal(d3dkmtTemperatureC(0), null);
  assert.equal(d3dkmtTemperatureC(4294967295), null);
  assert.equal(d3dkmtTemperatureC(undefined), null);
  assert.equal(d3dkmtTemperatureC('abc'), null);
});

test('a counter line carries the temperature; the older three-field line and a failed query still parse', () => {
  assert.equal(parseGpuCounterLine('G luid_0x00000000_0x00016102 37 4294967296 430').temperatureC, 43);
  assert.equal(parseGpuCounterLine('G luid_0x00000000_0x00016102 37 4294967296 -1').temperatureC, null);
  const old = parseGpuCounterLine('G luid_0x00000000_0x00016102 37 4294967296');
  assert.equal(old.temperatureC, null); assert.equal(old.utilizationPct, 37);
});

test('stale GPU bridge readings expire cleanly', async () => {
  let clock = 5;
  const reader = createWindowsGpuReader({
    fetchTelemetry: async () => ({ ok: true, gpus: [{ luid: 'luid_0x00000000_0x00016102', utilizationPct: 90, memoryUsedGb: 15.8, temperatureC: 47 }] }),
    intervalSec: 4,
    now: () => clock,
  });
  try {
    await reader.refresh();
    const r = reader.read('luid_0x00000000_0x00016102');
    assert.equal(r.temperatureC, 47); assert.equal(r.utilizationPct, 90);
    clock += 30_000;
    assert.equal(reader.read('luid_0x00000000_0x00016102'), null);
  } finally { reader.stop(); }
});

function matchedWindowsCards(rows, entries) {
  const dx = parseDxAdapters(JSON.stringify(entries.map(([Description, Luid, gb]) => ({
    Description, Luid: String(Luid), Dedicated: String(gb * 1024 ** 3), VendorId: '4098', Software: '0',
  }))));
  return windowsOtherGpus(rows.map((Name, i) => ({ Name, PNPDeviceID: `PCI-${i}` })), dx);
}

test('Windows Monitor uses live duplicate adapters while retaining static card sizes', async () => {
  const r9700 = 'AMD Radeon AI PRO R9700', r9070 = 'AMD Radeon RX 9070 XT', igpu = 'AMD Radeon(TM) Graphics';
  const cards = matchedWindowsCards([r9700, r9070, igpu], [
    [igpu, 238158, 2], [r9070, 0, 16], [r9700, 0, 32],
    [igpu, 142964, 2], [r9070, 165562, 16], [r9700, 154076, 0],
  ]);
  assert.deepEqual(cards.map(c => c.vramGb), [32, 16, 2]);
  assert.deepEqual(cards.map(c => c.luid), [154076, 165562, 238158].map(luidName));
  const counters = new Map([
    [154076, 89, 31, 490], [165562, 25, 15, 455], [142964, 3, 1, 390],
  ].map(([id, busy, gb, temp]) => [luidName(id), parseGpuCounterLine(`G ${luidName(id)} ${busy} ${gb * 1024 ** 3} ${temp}`)]));
  const windowsRead = luid => counters.get(luid) ?? null;
  const quiet = await readGpuTelemetry(cards, { windowsRead: () => { throw new Error('polling disabled'); }, windowsPoll: false });
  assert.ok(quiet.every(row => row.utilizationPct === null));
  const before = await readGpuTelemetry(cards, { windowsRead: () => null });
  assert.ok(before.every(row => row.utilizationPct === null));
  const readings = await readGpuTelemetry(cards, { windowsRead });
  assert.deepEqual(readings.map(row => [row.utilizationPct, row.memoryUsedGb, row.temperatureC]), [[89, 31, 49], [25, 15, 46], [3, 1, 39]]);
});

test('Windows Monitor does not reuse a same-name card’s primary or an already recorded alternate', async () => {
  const name = 'AMD Radeon RX 9070 XT';
  const cards = matchedWindowsCards([name, name, name], [[name, 11, 16], [name, 22, 16], [name, 33, 16], [name, 44, 16]]);
  const counters = new Map([[luidName(22), { utilizationPct: 22, memoryUsedGb: 1 }], [luidName(44), { utilizationPct: 44, memoryUsedGb: 2 }]]);
  const readings = await readGpuTelemetry(cards, { windowsRead: luid => counters.get(luid) ?? null });
  assert.deepEqual(readings.map(row => row.utilizationPct), [44, 22, null]);
});
