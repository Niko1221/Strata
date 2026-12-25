import test from 'node:test';
import assert from 'node:assert/strict';
import {
  parseCacheSizeKb,
  parseCpuList,
  parseCpuTopology,
  detectAmdX3dTopology,
  isAmdIntegratedGpu,
  detectAmdGpuBackend,
} from '../server/device-probes.mjs';
import { windowsOtherGpus, parseGpuCounterLine } from '../server/windows-gpu.mjs';
import {
  displayVramTier,
  recommendedAmdVramProfile,
  defaultReserves,
  x3dPoolWorkers,
  resourceSettings,
  saferStart,
} from '../server/native-resources.mjs';
import { qwen4VramReserveMib } from '../server/qwen4.mjs';
import { chooseParallel, shouldUseGpuVision } from '../server/native-parallel.mjs';
test('parseCacheSizeKb & parseCpuList parse Linux sysfs L3 formats', () => {
  assert.equal(parseCacheSizeKb('98304K'), 98304);
  assert.equal(parseCacheSizeKb('96M'), 98304);
  assert.equal(parseCacheSizeKb('32768K'), 32768);
  assert.equal(parseCacheSizeKb(''), null);
  assert.deepEqual(parseCpuList('0-3,8-11'), [0, 1, 2, 3, 8, 9, 10, 11]);
  assert.deepEqual(parseCpuList('0,2,4'), [0, 2, 4]);
});
test('detectAmdX3dTopology distinguishes single-CCD 9800X3D, asymmetric dual-CCD 9950X3D, and non-X3D CPUs', () => {
  const lscpu9800 = Array.from({ length: 16 }, (_, i) => `${i},${i % 8},0`).join('\n');
  const [sock9800] = parseCpuTopology(lscpu9800, 'AMD Ryzen 7 9800X3D 8-Core Processor', 'x64', 4.7);
  const topo9800 = detectAmdX3dTopology({
    model: sock9800.model,
    cores: sock9800.cores,
    threads: sock9800.threads,
    logicalToCore: sock9800.logicalToCore,
    l3Domains: [{ id: '0', sizeKb: 98304, logicalIds: Array.from({ length: 16 }, (_, i) => i) }],
  });
  assert.equal(topo9800.x3d, true);
  assert.equal(topo9800.asymmetricCcd, false);
  assert.equal(topo9800.vcacheCores, 8);
  assert.equal(topo9800.vcachePhysicalCpuIds.length, 8);
  const lscpu9950 = Array.from({ length: 32 }, (_, i) => `${i},${i % 16},0`).join('\n');
  const [sock9950] = parseCpuTopology(lscpu9950, 'AMD Ryzen 9 9950X3D 16-Core Processor', 'x64', 4.3);
  const topo9950 = detectAmdX3dTopology({
    model: sock9950.model,
    cores: sock9950.cores,
    threads: sock9950.threads,
    logicalToCore: sock9950.logicalToCore,
    l3Domains: [
      { id: '0', sizeKb: 98304, logicalIds: [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23] },
      { id: '1', sizeKb: 32768, logicalIds: [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31] },
    ],
  });
  assert.equal(topo9950.x3d, true);
  assert.equal(topo9950.asymmetricCcd, true);
  assert.equal(topo9950.vcacheCores, 8);
  assert.equal(topo9950.frequencyCores, 8);
  assert.deepEqual(topo9950.vcachePhysicalCpuIds, [0, 1, 2, 3, 4, 5, 6, 7]);
  const win7950 = detectAmdX3dTopology({ model: 'AMD Ryzen 9 7950X3D 16-Core Processor', cores: 16, threads: 32 });
  assert.equal(win7950.x3d, true);
  assert.equal(win7950.asymmetricCcd, true);
  assert.equal(win7950.vcacheCores, 8);
  assert.equal(win7950.frequencyCores, 8);
  const nonX3d = detectAmdX3dTopology({
    model: 'AMD Ryzen 7 9700X 8-Core Processor',
    cores: 8,
    threads: 16,
    l3Domains: [{ id: '0', sizeKb: 32768, logicalIds: Array.from({ length: 16 }, (_, i) => i) }],
  });
  assert.equal(nonX3d.x3d, false);
  assert.equal(nonX3d.asymmetricCcd, false);
});
test('AMD GPU classification separates RX 9070 XT (HIP) from Ryzen X3D iGPU and parses Windows SharedUsage', () => {
  assert.equal(isAmdIntegratedGpu('AMD Radeon(TM) Graphics', 0.5, true), true);
  assert.equal(isAmdIntegratedGpu('AMD Radeon RX 9070 XT', 16, true), false);
  assert.equal(isAmdIntegratedGpu('AMD Radeon 8060S Graphics', 64, false), false);
  assert.equal(detectAmdGpuBackend('amd', 'AMD Radeon RX 9070 XT', 16, false), 'hip');
  assert.equal(detectAmdGpuBackend('amd', 'AMD Radeon RX 9060 XT', 8, false), 'hip');
  assert.equal(detectAmdGpuBackend('amd', 'AMD Radeon AI PRO R9700', 32, false), 'hip');
  assert.equal(detectAmdGpuBackend('amd', 'AMD Radeon(TM) Graphics', 0.5, true), 'vulkan');
  const winCards = windowsOtherGpus(
    [
      { Name: 'AMD Radeon RX 9070 XT', PNPDeviceID: 'PCI\\VEN_1002&DEV_7550' },
      { Name: 'AMD Radeon(TM) Graphics', PNPDeviceID: 'PCI\\VEN_1002&DEV_164E' },
    ],
    [
      { description: 'AMD Radeon RX 9070 XT', vendorId: 0x1002, luid: 'luid_0x00000000_0x00012345', bytes: 16 * 1024 ** 3, software: false },
      { description: 'AMD Radeon(TM) Graphics', vendorId: 0x1002, luid: 'luid_0x00000000_0x00012346', bytes: 512 * 1024 ** 2, software: false },
    ],
  );
  assert.equal(winCards.length, 2);
  assert.equal(winCards[0].integrated, undefined);
  assert.equal(winCards[1].integrated, true);
  const legacyLine = parseGpuCounterLine('G luid_0x00000000_0x00012345 78 12884901888 640');
  assert.equal(legacyLine?.utilizationPct, 78);
  assert.equal(legacyLine?.temperatureC, 64);
  assert.equal(legacyLine?.sharedUsedGb, undefined);
  const sharedLine = parseGpuCounterLine('G luid_0x00000000_0x00012345 92 15032385536 710 2147483648');
  assert.equal(sharedLine?.temperatureC, 71);
  assert.equal(sharedLine?.sharedUsedGb, 2);
});
test('Multi-tier VRAM reserves optimize 8 GB, 12 GB, 16 GB RX 9070 XT (display & iGPU-offload), 24 GB, 32 GB R9700, and UMA', () => {
  const r8 = defaultReserves({ gpu: 0 }, { gpus: [{ index: 0, vram_gb: 8, drives_display: true }] });
  assert.deepEqual(r8, { work: 1280, performance: 1024 });
  assert.equal(displayVramTier(8).picturesFloor, 1536);
  const r12 = defaultReserves({ gpu: 0 }, { gpus: [{ index: 0, vram_gb: 12, drives_display: true }] });
  assert.deepEqual(r12, { work: 1536, performance: 1280 });
  const r16Display = defaultReserves({ gpu: 0 }, { gpus: [{ index: 0, vram_gb: 16, drives_display: true }] });
  assert.deepEqual(r16Display, { work: 1536, performance: 1536 });
  const r16Compute = defaultReserves({ gpu: 0 }, { gpus: [{ index: 0, vram_gb: 16, drives_display: false }] });
  assert.deepEqual(r16Compute, { work: 512, performance: 512 });
  const r32 = defaultReserves({ gpu: 0 }, { gpus: [{ index: 0, vram_gb: 32, drives_display: true }] });
  assert.deepEqual(r32, { work: 2048, performance: 1024 });
  const r24 = defaultReserves({ gpu: 0 }, { gpus: [{ index: 0, vram_gb: 24, drives_display: true }] });
  assert.deepEqual(r24, { work: 2048, performance: 1024 });
  assert.equal(qwen4VramReserveMib('performance', null, { gpus: [{ index: 0, vram_gb: 8, drives_display: true }] }, { backend: 'hip', gpu: 0 }), 1024);
  assert.equal(qwen4VramReserveMib('performance', null, { gpus: [{ index: 0, vram_gb: 16, drives_display: true }] }, { backend: 'hip', gpu: 0 }), 1536);
  assert.equal(qwen4VramReserveMib('performance', null, { gpus: [{ index: 0, vram_gb: 16, drives_display: false }] }, { backend: 'hip', gpu: 0 }), 0);
  assert.equal(recommendedAmdVramProfile(8).recommendedKv, 'q4_0');
  assert.equal(recommendedAmdVramProfile(16, { drivesDisplay: true }).reserveMib, 1536);
  assert.equal(recommendedAmdVramProfile(16, { drivesDisplay: false }).reserveMib, 512);
  assert.equal(recommendedAmdVramProfile(32).defaultParallel, 4);
  assert.equal(recommendedAmdVramProfile(64, { unified: true }).tier, 'uma');
});
test('x3dPoolWorkers & resourceSettings keep asymmetric dual-CCD X3D work inside V-Cache CCD and keep performance opt-in', () => {
  const cpu9800 = { cores: 8, threads: 16, x3d: true, asymmetricCcd: false, vcacheCores: 8 };
  const cpu9950 = { cores: 16, threads: 32, x3d: true, asymmetricCcd: true, vcacheCores: 8, frequencyCores: 8 };
  assert.equal(x3dPoolWorkers(cpu9800, 'work'), 7);
  assert.equal(x3dPoolWorkers(cpu9800, 'performance'), null);
  assert.equal(x3dPoolWorkers(cpu9950, 'work'), 7); // stays inside 8-core V-Cache CCD, not 13 across Infinity Fabric
  assert.equal(x3dPoolWorkers(cpu9950, 'performance'), null); // default path unchanged unless opt-in
  assert.equal(x3dPoolWorkers(cpu9950, 'performance', { x3dVcacheOnly: true }), 8);
  const res = resourceSettings(
    { args: ['--max-context', '65536'], gpu: 0 },
    { cpu: cpu9950, ram_gb: 64, gpus: [{ index: 0, vram_gb: 16, drives_display: true }] },
    'work',
  );
  const idx = res.args.indexOf('--pool-workers');
  assert.equal(res.args[idx + 1], '7');
  assert.equal(res.vram_reserve_mib, 1536);
});
test('saferStart rescues OOM native-family loads by stepping down context and lowers 8 GB Flash-Next floor to 768 MiB', () => {
  const qwen4Retry = saferStart(
    { family: 'qwen4-35b-a3b', exe: 'strata-q4-lite', args: ['--native', 'qwen4.strata', '--max-context', '131072'] },
    { ram_gb: 32, gpus: [{ index: 0, vram_gb: 16 }] },
    {},
    'Engine stopped: out of memory allocating KV cache',
  );
  assert.ok(qwen4Retry);
  const ctxIdx = qwen4Retry.config.args.indexOf('--max-context');
  assert.equal(qwen4Retry.config.args[ctxIdx + 1], '65536');
  assert.equal(
    saferStart(
      { family: 'qwen4-35b-a3b', exe: 'strata-q4-lite', args: ['--native', 'qwen4.strata', '--max-context', '131072'] },
      { ram_gb: 32, gpus: [{ index: 0, vram_gb: 16 }] },
      {},
      'error while loading shared libraries: libamdhip64.so',
    ),
    null,
  );
  const flash8Retry = saferStart(
    { gpu: 0, args: ['--vram-reserve-mib', '1024', '--max-context', '32768'] },
    { ram_gb: 32, gpus: [{ index: 0, vram_gb: 8 }] },
    {},
    'server_exited: no VRAM is left for the expert cache (about 150 MiB more than this card has free)',
  );
  assert.ok(flash8Retry);
  const resIdx = flash8Retry.config.args.indexOf('--vram-reserve-mib');
  assert.equal(flash8Retry.config.args[resIdx + 1], '768');
});
test('shouldUseGpuVision & chooseParallel adapt properly to 16 GB RX 9070 XT headroom and HIP display reserve', () => {
  assert.equal(shouldUseGpuVision({ vramGb: 16, estimatedModelGb: 9, context: 32768, kv: 'int8', reserveMib: 1536 }), true);
  assert.equal(shouldUseGpuVision({ vramGb: 16, estimatedModelGb: 12.5, context: 131072, kv: 'int8', reserveMib: 1536 }), false);
  assert.equal(shouldUseGpuVision({ vramGb: 8, estimatedModelGb: 4, context: 32768 }), false);
  const p16 = chooseParallel({
    config: { gpu: 0, args: ['--max-context', '65536', '--vram-reserve-mib', '1536', '--mtp'] },
    hardware: { gpus: [{ index: 0, vendor: 'amd', vram_gb: 16, drives_display: true }] },
  });
  assert.equal(p16.slots, 1);
});
