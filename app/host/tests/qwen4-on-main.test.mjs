// Opt-in STRATA_QWEN4_ON_MAIN switch mirrored across Python Control, host server, and web UI (off by default; default tables unchanged).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';
import {
  QWEN4_ON_MAIN_ENV,
  QWEN4_ON_MAIN_CAPABILITY,
  QWEN4_ON_MAIN_SWITCH,
  qwen4OnMainEnabled,
  qwen4OnMainChoice,
  qwen4OnMainPatch,
  qwen4StandaloneHost,
} from '../server/qwen4.mjs';
import { validateNativeSettings } from '../server/native-settings.mjs';

const root = join(import.meta.dirname, '..');
const bundle = async entry => {
  const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: root, loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node' });
  const tmp = mkdtempSync(join(tmpdir(), 'strata-qwen4-on-main-'));
  try { writeFileSync(join(tmp, 'mod.mjs'), out.outputFiles[0].text); return await import(pathToFileURL(join(tmp, 'mod.mjs')).href); } finally { rmSync(tmp, { recursive: true, force: true }); }
};

test('STRATA_QWEN4_ON_MAIN env & capability flag match Python qwen4_family.py and stay off by default', async () => {
  const py = readFileSync(join(root, '..', '..', 'terminal', 'strata_control', 'qwen4_family.py'), 'utf8');
  assert.equal(/QWEN4_ON_MAIN_ENV = "([^"]+)"/.exec(py)?.[1], QWEN4_ON_MAIN_ENV);
  assert.equal(QWEN4_ON_MAIN_ENV, 'STRATA_QWEN4_ON_MAIN');
  assert.match(py, /"strata_on_main": "strata_on_main"/);
  assert.equal(QWEN4_ON_MAIN_CAPABILITY, 'strata_on_main');

  const ui = await bundle('./src/lib/qwen4');
  assert.equal(ui.QWEN4_ON_MAIN_ENV, QWEN4_ON_MAIN_ENV);
  assert.equal(ui.QWEN4_ON_MAIN_CAPABILITY, QWEN4_ON_MAIN_CAPABILITY);
  assert.equal(ui.QWEN4_ON_MAIN_SWITCH.default, 'off');
  assert.deepEqual(ui.QWEN4_ON_MAIN_SWITCH.env, { STRATA_QWEN4_ON_MAIN: '1' });
  assert.equal(QWEN4_ON_MAIN_SWITCH.default, 'off');

  // Default: off
  assert.equal(qwen4OnMainEnabled({}), false);
  assert.equal(qwen4OnMainEnabled({}, []), false);
  assert.equal(qwen4OnMainChoice({}), false);
  assert.equal(ui.qwen4OnMainChoice({}), false);
  assert.equal(qwen4StandaloneHost('qwen4-35b-a3b-compact', 'cuda'), true);

  // Opt-in via env or capability, and explicit 0 overrides capability
  assert.equal(qwen4OnMainEnabled({ STRATA_QWEN4_ON_MAIN: '1' }), true);
  assert.equal(qwen4OnMainEnabled({ STRATA_QWEN4_ON_MAIN: '0' }, ['strata_on_main']), false);
  assert.equal(qwen4OnMainEnabled({}, ['strata_on_main']), true);
  assert.equal(qwen4StandaloneHost('qwen4-35b-a3b-compact', 'cuda', true), false);

  // Patching env adds STRATA_QWEN4_ON_MAIN=1 and removes it when toggled back off
  const enabledEnv = qwen4OnMainPatch(true, { STRATA_OTHER: '1' });
  assert.deepEqual(enabledEnv, { STRATA_OTHER: '1', STRATA_QWEN4_ON_MAIN: '1' });
  assert.equal(qwen4OnMainChoice({ env: enabledEnv }), true);
  assert.equal(ui.qwen4OnMainChoice(enabledEnv), true);
  assert.deepEqual(validateNativeSettings({ env: enabledEnv }), { env: enabledEnv });
  assert.deepEqual(qwen4OnMainPatch(false, enabledEnv), { STRATA_OTHER: '1' });
  assert.deepEqual(ui.qwen4OnMainPatch(false, enabledEnv), { STRATA_OTHER: '1' });

  // Not on the settings screen yet: the row wrote STRATA_QWEN4_ON_MAIN into the engine's environment, but the Control's
  // setup (which converts the tier and picks the program) never saw it, so the toggle switched nothing. The route stays
  // opt-in through the environment that starts the Control until the app can run the conversion itself.
  const settings = readFileSync(join(root, 'src', 'components', 'NativeSettings.tsx'), 'utf8');
  assert.doesNotMatch(settings, /QWEN4_ON_MAIN_SWITCH/);
});
