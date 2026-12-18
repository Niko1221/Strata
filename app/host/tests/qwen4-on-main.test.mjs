// STRATA_QWEN4_ON_MAIN is retired (0.2.34, owner 2026-12-16: one engine on every backend, AMD too): no switch in the host server or the web UI, and the Control reads it nowhere.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';
import * as server from '../server/qwen4.mjs';

const root = join(import.meta.dirname, '..');
const bundle = async entry => {
  const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: root, loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node' });
  const tmp = mkdtempSync(join(tmpdir(), 'strata-qwen4-on-main-'));
  try { writeFileSync(join(tmp, 'mod.mjs'), out.outputFiles[0].text); return await import(pathToFileURL(join(tmp, 'mod.mjs')).href); } finally { rmSync(tmp, { recursive: true, force: true }); }
};

test('STRATA_QWEN4_ON_MAIN is retired: no switch in the server or the UI, and the Control has no q4-lite backend left', async () => {
  const ui = await bundle('./src/lib/qwen4');
  for (const name of ['QWEN4_ON_MAIN_ENV', 'QWEN4_ON_MAIN_SWITCH', 'qwen4OnMainEnabled', 'qwen4OnMainChoice', 'qwen4OnMainPatch']) {
    assert.equal(server[name], undefined, `server/qwen4.mjs still exports ${name}`);
    assert.equal(ui[name], undefined, `src/lib/qwen4.ts still exports ${name}`);
  }
  const py = readFileSync(join(root, '..', '..', 'terminal', 'strata_control', 'qwen4_family.py'), 'utf8');
  assert.match(py, /^Q4LITE_BACKENDS: tuple = \(\)$/m, 'no backend keeps strata-q4-lite');
  assert.doesNotMatch(py, /def qwen4_on_main_forced/, 'the Control reads the retired switch nowhere');
  const settings = readFileSync(join(root, 'src', 'components', 'NativeSettings.tsx'), 'utf8');
  assert.doesNotMatch(settings, /QWEN4_ON_MAIN/);
  // a saved .strata config that is not moved yet is still recognised as one on the standalone host (its own route until the move)
  assert.equal(server.qwen4StandaloneHost('qwen4-35b-a3b-compact', 'hip'), true);
  assert.equal(server.qwen4StandaloneHost('qwen4-35b-a3b-compact', 'metal'), false);
});
