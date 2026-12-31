import test from 'node:test';
import assert from 'node:assert/strict';
import { estimateModelSpeed, gpuBandwidthGbs, parseQuantBits } from '../server/speed-estimate.mjs';

test('gpuBandwidthGbs covers key GPUs and falls back cleanly', () => {
  assert.equal(gpuBandwidthGbs('NVIDIA GeForce RTX 5090', 32, false, 'cuda'), 1792);
  assert.equal(gpuBandwidthGbs('NVIDIA GeForce RTX 5080', 16, false, 'cuda'), 960);
  assert.equal(gpuBandwidthGbs('NVIDIA GeForce RTX 4090', 24, false, 'cuda'), 1008);
  assert.equal(gpuBandwidthGbs('AMD Radeon 8060S', 64, true, 'rocm'), 256);
  assert.equal(gpuBandwidthGbs('Apple M4 Max', 64, true, 'metal'), 546);
  assert.equal(gpuBandwidthGbs('Unknown GPU', 16, false, 'cuda'), 560);
  assert.equal(gpuBandwidthGbs('Unknown CPU', 0, false, 'cpu'), 48);
});

test('parseQuantBits recognizes common GGUF and FP4 quant labels', () => {
  assert.equal(parseQuantBits('IQ2_XXS'), 2.15);
  assert.equal(parseQuantBits('IQ2_XS'), 2.35);
  assert.equal(parseQuantBits('UD35-Q2_K_XL'), 3.1);
  assert.equal(parseQuantBits('IQ3_S'), 3.55);
  assert.equal(parseQuantBits('Q4_K_M'), 4.5);
  assert.equal(parseQuantBits('NVFP4'), 4.5);
  assert.equal(parseQuantBits('Q8_0'), 8.5);
  assert.equal(parseQuantBits('BF16'), 16);
});

test('estimateModelSpeed returns null without valid hardware', () => {
  assert.equal(estimateModelSpeed({ id: 'x' }, null), null);
  assert.equal(estimateModelSpeed({ id: 'x' }, {}), null);
});

test('estimateModelSpeed handles VRAM, PCIe/RAM, SSD spill, and CPU bottlenecks', () => {
  const hw5080 = {
    memory: { totalGb: 64 },
    accelerator: { backend: 'cuda', label: 'CUDA', usableVramGb: 16, unified: false },
    gpus: [{ name: 'NVIDIA GeForce RTX 5080', vramGb: 16, unified: false, backend: 'cuda' }],
  };
  const qwenVram = estimateModelSpeed(
    { id: 'qwen4-35b-a3b-iq2_xs', label: 'Qwen4-35B-A3B', quant: 'IQ2_XS', diskGb: 11, hasDraft: true },
    hw5080,
    { drafter: 'dflash2' },
  );
  assert.equal(qwenVram.bottleneck, 'vram');
  assert.equal(qwenVram.confidence, 'estimated');
  assert.ok(qwenVram.codingTokS >= qwenVram.chatTokS);
  assert.match(qwenVram.summary, /tok\/s · VRAM$/);

  const hybrid = estimateModelSpeed(
    { id: 'nemochonk-95b-a7b', label: 'NemoChonk-Nano-95B-A7B', quant: 'IQ2_XXS', diskGb: 28, hasDraft: true },
    hw5080,
    { drafter: 'mtp' },
  );
  assert.equal(hybrid.bottleneck, 'pcie');
  assert.ok(hybrid.chatTokS < qwenVram.chatTokS);

  const ssdSpill = estimateModelSpeed(
    { id: 'huge', label: 'Huge-120B-A10B', quant: 'Q8_0', diskGb: 120 },
    hw5080,
  );
  assert.equal(ssdSpill.bottleneck, 'ssd');

  const cpuOnly = estimateModelSpeed(
    { id: 'qwen4', label: 'Qwen4-35B-A3B', quant: 'Q4_K_M', diskGb: 20 },
    { memory: { totalGb: 64 }, accelerator: { backend: 'cpu', label: 'CPU', usableVramGb: 0, unified: false }, gpus: [] },
  );
  assert.equal(cpuOnly.bottleneck, 'cpu');
});

test('estimateModelSpeed marks calibratedFactor runs as measured', () => {
  const est = estimateModelSpeed(
    { id: 'glimmer', label: 'Muse-Glimmer-1.5-30B', quant: 'IQ2_XS', glimmer: { dflash: true } },
    { ram_gb: 64, vram_gb: 16, gpuName: 'NVIDIA GeForce RTX 5080' },
    { calibratedFactor: 1.25 },
  );
  assert.equal(est.confidence, 'measured');
  assert.ok(est.chatTokS > 0 && est.prefillTokS > 0);
});

test('estimateModelSpeed treats Qwen3.8 Flash Next native MoE rows as ~3B active', () => {
  const est = estimateModelSpeed(
    { id: 'qwen-iq3_s', sourceFamily: 'qwen', model: 'IQ3_S', experts_gb: 50, fit_gb: 54.8 },
    { ram_gb: 62, vram_gb: 16, gpuName: 'NVIDIA GeForce RTX 5080' },
    { drafter: 'mtp' },
  );
  assert.equal(est.bottleneck, 'pcie');
  assert.ok(est.chatTokS >= 40, `expected realistic MoE estimate >= 40 tok/s, got ${est.chatTokS}`);
});
