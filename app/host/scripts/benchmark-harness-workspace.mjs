/**
 * node --expose-gc scripts/benchmark-harness-workspace.mjs [baseline/app/host]
 * Uses only synthetic workspaces. Alternate run order, use the same files,
 * and include external array buffers in the retained memory estimate.
 */
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import assert from 'node:assert/strict';

if (!global.gc) throw Error('Run with node --expose-gc');
const variants = [['candidate', await import('../server/agent/deliverables.mjs')]];
if (process.argv[2]) variants.unshift(['baseline', await import(pathToFileURL(resolve(process.argv[2], 'server/agent/deliverables.mjs')))]);
const memory = () => {
  global.gc();
  const { heapUsed, arrayBuffers } = process.memoryUsage();
  return heapUsed + arrayBuffers;
};
const median = values => +[...values].sort((a, b) => a - b)[Math.floor(values.length / 2)].toFixed(2);
const runs = 7;
const results = { node: process.version, platform: process.platform, arch: process.arch, runs, rows: [] };
const root = mkdtempSync(join(tmpdir(), 'strata-workspace-'));
try {
  for (const [fileCount, width] of [[100,64],[4000,64],[1000,4]]) {
    const dir = join(root, String(fileCount));
    mkdirSync(dir);
    const contents = ('x'.repeat(width - 1) + '\n').repeat(4096 / width);
    for (let i = 0; i < fileCount; i++) writeFileSync(join(dir, i + '.js'), contents);
    const samples = new Map(variants.map(([name]) => [name, { ms: [], memory: [] }]));
    for (let trial = 0; trial <= runs; trial++) {
      for (const [name, { DeliverableTracker }] of variants.reverse()) {
        const before = memory();
        let tracker = new DeliverableTracker(dir);
        const start = performance.now();
        tracker.snapshot();
        const ms = performance.now() - start;
        const retained = (memory() - before) / 1048576;
        assert.equal(tracker.before.size, fileCount);
        assert.equal(tracker.truncated, false);
        assert.deepEqual(tracker.sweep(), []);
        tracker = null;
        if (trial > 0) {
          samples.get(name).ms.push(ms);
          samples.get(name).memory.push(retained);
        }
      }
    }
    for (const [name, s] of samples) results.rows.push({name, fileCount, bytesPerFile: 4096, lineBytes: width,
      medianSnapshotMs: median(s.ms), medianRetainedMiB: median(s.memory)});
  }
} finally {
  rmSync(root, { recursive: true, force: true });
}
console.log(JSON.stringify(results, null, 2));
