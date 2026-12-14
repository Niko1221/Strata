// Intel Arc: the .strata tiers are an OPTION (UD-Q4_K_XL stays the recommendation) and run on the main `strata` since the owner's one-engine decision of 2026-12-14 (no SYCL strata-q4-lite is packaged any more).// Drafting is ON, Loop and Read pictures are OFF as on the main route there (the Intel picture reader is not in the package yet): one table (qwen4_family.STRATA_SYCL_READY), mirrored here and in src/lib/qwen4.ts.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL, fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { QWEN4_STRATA_SYCL_READY, qwen4MtpReady, qwen4VisionReady, qwen4LoopReady } from '../server/qwen4.mjs';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const bundle = async entry => {
  const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: root, loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node' });
  const tmp = mkdtempSync(join(tmpdir(), 'strata-qwen4-intel-'));
  try { writeFileSync(join(tmp, 'mod.mjs'), out.outputFiles[0].text); return await import(pathToFileURL(join(tmp, 'mod.mjs')).href); } finally { rmSync(tmp, { recursive: true, force: true }); }
};
const family = readFileSync(join(root, '..', '..', 'terminal', 'strata_control', 'qwen4_family.py'), 'utf8');

test('the Intel tier table is one table: the Python, the server mirror and the screens say the same (draft layer on, Loop and pictures off: the main route)', async () => {
  const python = /STRATA_SYCL_READY = \{([^}]*)\}/.exec(family)[1];
  const table = Object.fromEntries([...python.matchAll(/"(\w+)":\s*(True|False)/g)].map(m => [m[1], m[2] === 'True']));
  const screen = await bundle('./src/lib/qwen4');
  assert.deepEqual({ ...QWEN4_STRATA_SYCL_READY }, table, 'server/qwen4.mjs mirrors the Python table');
  assert.deepEqual({ ...screen.QWEN4_STRATA_SYCL_READY }, table, 'src/lib/qwen4.ts mirrors it');
  assert.deepEqual(table, { mtp: true, vision: false, loop: false }, 'the main route on Intel: the draft layer, no Loop and no pictures yet');
});

test('on Intel Arc a .strata tier has the draft layer but not pictures or Loop; the UD build and the other backends keep theirs', async () => {
  const screen = await bundle('./src/lib/qwen4');
  for (const b of ['Compact', 'Balanced', 'Ultra']) {
    for (const f of [qwen4MtpReady, screen.qwen4MtpReady]) assert.equal(f(b, undefined, 'sycl'), true, `${b} on Intel`);
    for (const f of [qwen4VisionReady, screen.qwen4VisionReady]) assert.equal(f(b, undefined, 'sycl'), false, `${b} pictures on Intel: the main route has no reader yet`);
    assert.equal(qwen4LoopReady(b, 'sycl'), false, `${b} Loop on Intel: the main route has none`);
    assert.equal(screen.qwen4LoopReady(b, 'sycl'), false);
    assert.equal(qwen4MtpReady(b, undefined, 'cuda'), true, `${b} on NVIDIA keeps the draft layer`);
    assert.equal(qwen4MtpReady(b, undefined, 'metal'), true, `${b} on a Mac keeps it`);
  }
  for (const f of [qwen4MtpReady, qwen4VisionReady, screen.qwen4MtpReady, screen.qwen4VisionReady]) assert.equal(f('UD-Q4_K_XL', undefined, 'sycl'), true, 'the UD build on Intel is unchanged');
});
