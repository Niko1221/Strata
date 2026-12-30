import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { captureSnapshot, fixture, snapshotCard, renderSnapshot } from './helpers/monitor-snapshot.mjs';

test('the 1600 × 900 export has its own logo and model title, independent of the live Monitor panel', async t => {
  const calls = [];
  const gradient = () => ({ addColorStop() {} });
  const canvas = {
    getContext: () => ({
      drawImage: logo => calls.push(logo.src),
      fillText: (text, x, y) => calls.push({ text, x, y }),
      measureText: () => ({ width: 100 }),
      fillRect() {}, createLinearGradient: gradient, createRadialGradient: gradient,
      arc() {}, beginPath() {}, lineTo() {}, moveTo() {}, stroke() {}, fill() {},
    }),
    toBlob: (done, type) => done(new Blob(['test'], { type })),
  };
  globalThis.document = { createElement: tag => { assert.equal(tag, 'canvas'); return canvas; }, fonts: { ready: Promise.resolve() } };
  globalThis.getComputedStyle = () => ({ getPropertyValue: () => 'system-ui' });
  globalThis.Image = class { naturalWidth = 160; decode() { return Promise.resolve(); } };
  t.after(() => { delete globalThis.document; delete globalThis.getComputedStyle; delete globalThis.Image; });
  const card = snapshotCard(captureSnapshot(fixture()), { model: true });
  const png = await renderSnapshot(card, new AbortController().signal);
  assert.equal(png.type, 'image/png');
  assert.deepEqual([canvas.width, canvas.height], [1600, 900]);
  assert.match(calls[0], /strata-lockup/);
  assert.equal(calls.find(c => c.y === 252).text, 'Qwen3.8-Flash-Next');
  assert.doesNotMatch(JSON.stringify(calls), /secret|4090/);
  const controller = new AbortController(); controller.abort();
  await assert.rejects(renderSnapshot(card, controller.signal), { name: 'AbortError' });
  const screen = await readFile(new URL('../src/screens/Monitor.tsx', import.meta.url), 'utf8');
  assert.match(screen, /title=\{tr\(['"]Monitor['"]\)\}/);
});
