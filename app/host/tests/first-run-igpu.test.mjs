// QA0234 GHV-N-10030: the first-run card named a processor's graphics "0 GB" (it reports 128 MiB of its own), and an unsupported Intel graphics built into the processor
// got a raw line for every package of the update list. Now: no memory words under 1 GB, and one plain sentence for that Intel card, with "Continue without an engine" kept.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const built = await build({ entryPoints: [fileURLToPath(new URL('../src/lib/first-run-card.ts', import.meta.url))], bundle: true, write: false, platform: 'node', format: 'esm' });
const { memoryWords, intelProcessorGraphics } = await import(`data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`);
const card = readFileSync(new URL('../src/components/EngineFirstRun.tsx', import.meta.url), 'utf8').replace(/\r\n/g, '\n');

test('memory words: nothing under 1 GB, a rounded figure from 1 GB', () => {
  assert.equal(memoryWords(0.125), '');
  assert.equal(memoryWords(0), '');
  assert.equal(memoryWords(null), '');
  assert.equal(memoryWords(undefined), '');
  assert.equal(memoryWords(1), ', 1 GB');
  assert.equal(memoryWords(11.7), ', 12 GB');
  assert.equal(memoryWords(128), ', 128 GB');
});

test('the card line takes its memory words from memoryWords', () => {
  const line = card.slice(card.indexOf('function gpuLine('), card.indexOf('\n}\n', card.indexOf('function gpuLine(')));
  assert.match(line, /memoryWords\(first\.vramGb\)/);
  assert.ok(!/Math\.round\(first\.vramGb\)/.test(line), 'no inline rounding that can say 0 GB');
});

test('Intel graphics built into the processor is told from a discrete Arc and from other makes', () => {
  assert.equal(intelProcessorGraphics([{ name: 'Intel(R) UHD Graphics 770', vramGb: 0.125 }]), true);
  assert.equal(intelProcessorGraphics([{ name: 'Intel(R) Iris(R) Xe Graphics', vramGb: 0.125 }]), true);
  assert.equal(intelProcessorGraphics([{ name: 'Intel(R) Arc(TM) Graphics', vramGb: 0.125 }]), true);
  assert.equal(intelProcessorGraphics([{ name: 'Intel(R) Arc(TM) Pro B70 Graphics', vramGb: 32 }]), false);
  assert.equal(intelProcessorGraphics([{ name: 'Intel(R) Arc(TM) A750 Graphics', vramGb: 8 }]), false);
  assert.equal(intelProcessorGraphics([{ name: 'AMD Radeon(TM) Graphics', vramGb: 0.5 }]), false);
  assert.equal(intelProcessorGraphics([{ name: 'NVIDIA GeForce RTX 3060', vramGb: 12 }]), false);
  assert.equal(intelProcessorGraphics([]), false);
  // the card the engine is for is the first one by memory: a discrete card beside the processor's graphics decides
  assert.equal(intelProcessorGraphics([{ name: 'Intel(R) UHD Graphics 770', vramGb: 0.125 }, { name: 'NVIDIA GeForce RTX 3060', vramGb: 12 }]), false);
});

test('unsupported Intel graphics get a plain explanation with an API alternative', () => {
  assert.match(card,/if \(intelProcessorGraphics\(info.gpus\)\) return tr\("This Intel graphics/);
  assert.match(card,/!intelProcessorGraphics\(info.gpus\) && info.reasons/);
  assert.match(card,/Connect an API/);
});
