import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import test from 'node:test';
import {
  detectPackageLayout,
  importMemoryBank,
  listMemoryBanks,
  samplePromptsForTask,
  safeConstellationsStatus,
  troubleshootingHint,
} from '../server/safe-constellations.mjs';

test('detectPackageLayout recognizes standalone github layout', () => {
  const root = mkdtempSync(join(tmpdir(), 'sc-'));
  const pkg = join(root, 'src', 'safe_constellations');
  mkdirSync(pkg, { recursive: true });
  writeFileSync(join(pkg, 'gguf_pipeline.py'), '# stub\n');
  writeFileSync(join(pkg, 'gguf_ablation.py'), '# stub\n');
  const layout = detectPackageLayout(root);
  assert.equal(layout?.kind, 'standalone');
  assert.equal(layout?.pipeline, true);
});

test('importMemoryBank rejects empty payload', () => {
  const dataDir = mkdtempSync(join(tmpdir(), 'sc-data-'));
  assert.throws(() => importMemoryBank(dataDir, {}), /calibration file/i);
});

test('samplePromptsForTask matches translation task names', () => {
  const prompts = samplePromptsForTask('translation-en');
  assert.ok(prompts.some(p => /translate/i.test(p)));
});

test('safeConstellationsStatus includes calibration wizard', () => {
  const dataDir = mkdtempSync(join(tmpdir(), 'sc-status-'));
  const status = safeConstellationsStatus(dataDir, { installed: { models: [] } });
  assert.equal(status.wizard?.stepIds?.length, 5);
  assert.ok(status.wizard?.troubleshooting?.length >= 3);
  const hint = troubleshootingHint('Connect a CUDA engine before capture', status.wizard);
  assert.equal(hint?.id, 'engine');
});

test('listMemoryBanks returns imported bank metadata', () => {
  const dataDir = mkdtempSync(join(tmpdir(), 'sc-data-'));
  const id = 'demo-bank';
  const dir = join(dataDir, 'safe-constellations', 'banks', id);
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'samples.npz'), Buffer.from('not a real npz'));
  writeFileSync(join(dir, 'meta.json'), JSON.stringify({ name: 'Demo', tasks: ['translation'] }));
  const banks = listMemoryBanks(dataDir);
  assert.equal(banks.length, 1);
  assert.equal(banks[0].id, id);
  assert.deepEqual(banks[0].tasks, ['translation']);
});