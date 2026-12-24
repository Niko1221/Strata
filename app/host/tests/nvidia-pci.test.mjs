import test from 'node:test';
import assert from 'node:assert/strict';
import { parseNvidiaDevices, readGpuTelemetry } from '../server/device-probes.mjs';

test('display order and identity follow nvidia-smi with reversed or missing rows', () => {
  const devices = parseNvidiaDevices([
    '3, GPU-b, 00000000:07:00.0, Same GPU, 16311, 610',
    '1, N/A, 00000000:05:00.0, Unknown, N/A, 610',
    '0, GPU-a, 00000000:04:00.0, Same GPU, 10240, 610',
  ].join('\n'));
  assert.deepEqual(devices.map(g => [g.index, g.sensorIndex, g.id]), [[0, 0, 'GPU-a'], [3, 3, 'GPU-b']]);
});

const cards = parseNvidiaDevices('0, GPU-a, 00000000:01:00.0, Same GPU, 12288, 610\n1, GPU-b, 00000000:04:00.0, Same GPU, 12288, 610');
const run = async (_, args) => args[0] === 'dmon' ? '0 12 0\n1 34 0' :
  'GPU-b, 45, 21, 1024, 0000:04:00.0, 0\nGPU-a, 67, 43, 2048, 0000:01:00.0, 1';

test('live PCI and UUID identify a sensor after index reordering', async () => {
  const readings = await readGpuTelemetry(cards, {run});
  assert.deepEqual(readings.map(r=>[r.id,r.temperatureC,r.pcieRxMbs]), [['GPU-a',67,34],['GPU-b',45,12]]);
});

test('PCI domain mismatch cannot lend another GPU its sensors', async () => {
  const [reading] = await readGpuTelemetry([{...cards[0],busId:'0001:01:00.0'}], {run});
  assert.equal(reading.temperatureC,null);
  assert.equal(reading.pcieRxMbs,null);
});

test('a missing sample cannot borrow traffic from a stale index', async () => {
  const [reading] = await readGpuTelemetry(cards, {run: async (_, args) => args[0] === 'dmon' ? '0 99 0' : ''});
  assert.equal(reading.pcieRxMbs,null);
});
