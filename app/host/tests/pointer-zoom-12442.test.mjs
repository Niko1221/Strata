import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { build } from 'esbuild';

const root = resolve(import.meta.dirname, '..');
const built = await build({
  stdin: { contents: "export * from './src/lib/overlay-place'; export * from './src/lib/monitor-chart';", resolveDir: root },
  bundle: true,
  write: false,
  format: 'esm',
  platform: 'node',
});
const { pointerInRectSpace, clientXInRectSpace, resetPointerScaleCache, nearestSample, sampleAxis } = await import(
  `data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`
);

test('#12442: pointerInRectSpace aligns Monitor graph hover at 90..150% zoom on WebKitGTK 2.50.4 and standard Chromium/WebKitGTK 2.52+', () => {
  const axis = sampleAxis(60, []);
  const graphLeftCss = 600;
  const graphWidthCss = 400;
  for (const zoom of [0.9, 1.0, 1.1, 1.25, 1.5]) {
    for (const frac of [0, 0.25, 0.44, 0.68, 0.91, 1.0]) {
      const trueCssX = graphLeftCss + frac * graphWidthCss;
      const clientX = trueCssX * zoom; // visual viewport px reported by mouse/pointer events

      // 1) WebKitGTK 2.50.4 / Chromium < 128: getBoundingClientRect() returns unscaled CSS px (rectScale = 1).
      const webkit250X = pointerInRectSpace(clientX, zoom, 1);
      const webkit250Pct = 100 * (webkit250X - graphLeftCss) / graphWidthCss;
      assert.ok(Math.abs(webkit250Pct - frac * 100) < 1e-6, `WebKitGTK 2.50.4 zoom=${zoom} frac=${frac}`);
      assert.equal(nearestSample(axis.x, webkit250Pct), nearestSample(axis.x, frac * 100));

      // 2) Standard Chromium >= 128 / WebKitGTK >= 2.52.6: getBoundingClientRect() returns visual px (rectScale = zoom).
      const stdX = pointerInRectSpace(clientX, zoom, zoom);
      const stdPct = 100 * (stdX - graphLeftCss * zoom) / (graphWidthCss * zoom);
      assert.ok(Math.abs(stdPct - frac * 100) < 1e-6, `Standard engine zoom=${zoom} frac=${frac}`);
      assert.equal(nearestSample(axis.x, stdPct), nearestSample(axis.x, frac * 100));
    }
  }
});

test('#12442: clientXInRectSpace caches per root zoom level and invalidates when Interface size changes', () => {
  const prevDoc = globalThis.document;
  const prevGcs = globalThis.getComputedStyle;
  let probes = 0;
  let currentZoom = '0.9';
  let rectScale = 1; // simulate WebKitGTK 2.50.4
  const fakeBody = {
    appendChild(node) { node.connected = true; },
  };
  globalThis.document = {
    body: fakeBody,
    documentElement: { style: { getPropertyValue: prop => (prop === 'zoom' ? currentZoom : '') } },
    createElement() {
      return {
        style: { cssText: '' },
        getBoundingClientRect() {
          if (this.style.cssText.includes('width:100px')) { probes++; return { width: 100 * rectScale, height: 1 }; }
          return { width: 1000 / Number(currentZoom || 1), height: 800 / Number(currentZoom || 1) };
        },
        remove() {},
      };
    },
  };
  globalThis.getComputedStyle = () => ({ getPropertyValue: () => currentZoom });
  try {
    resetPointerScaleCache();
    // 90% zoom on WebKitGTK 2.50.4: 867.6 visual px -> 964 CSS px (exact #12442 reproducer)
    assert.ok(Math.abs(clientXInRectSpace(867.6) - 964) < 1e-6);
    assert.ok(Math.abs(clientXInRectSpace(540) - 600) < 1e-6);
    assert.equal(probes, 1, 'measured once and cached across pointermove calls');

    // Switching to 100% skips probing altogether
    currentZoom = '';
    assert.equal(clientXInRectSpace(540), 540);
    assert.equal(probes, 1);

    // Switching to 125% on a standard engine (rectScale = 1.25) gives factor 1
    currentZoom = '1.25';
    rectScale = 1.25;
    assert.equal(clientXInRectSpace(750), 750);
    assert.equal(probes, 2);
  } finally {
    resetPointerScaleCache();
    globalThis.document = prevDoc;
    globalThis.getComputedStyle = prevGcs;
  }
});

test('#12442: charts, ReplySpeedChart, and PreviewResizeHandle all convert clientX via clientXInRectSpace', () => {
  for (const rel of ['src/components/charts.tsx', 'src/components/ReplySpeedChart.tsx', 'src/components/PreviewResizeHandle.tsx']) {
    const src = readFileSync(resolve(root, rel), 'utf8');
    assert.match(src, /clientXInRectSpace\(/, `${rel} uses clientXInRectSpace`);
  }
});
