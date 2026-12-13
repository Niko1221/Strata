/**
 * W1-14 (owner: "Load just loads"): the Models page's Load model sends the `load` operation for an installed model that is what the page shows, and the install (setup again) only when a choice really changed.
 * The decision is src/lib/load-decision.ts (the condition the page always had, moved out so it can run here).  Control now reports the Qwen4 .strata tier's context (`--max-ctx`), so an unchanged tier
 * is `context === installed.context`; before that its context was empty and EVERY Load of an installed tier ran the whole setup again (and fetched a newer engine).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';

const root = join(import.meta.dirname, '..');
const bundle = async entry => {
  const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: root, loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json' }, logLevel: 'silent' });
  const tmp = mkdtempSync(join(tmpdir(), 'strata-load-decision-'));
  try { writeFileSync(join(tmp, 'mod.mjs'), out.outputFiles[0].text); return await import(pathToFileURL(join(tmp, 'mod.mjs')).href); } finally { rmSync(tmp, { recursive: true, force: true }); }
};
const { loadsAsIs } = await bundle('./src/lib/load-decision');

/** The installed row of a 0.2.29-shaped Compact as the host builds it from Control's list: context_tokens 131072 (Control reads --max-ctx), K/V int8, pictures off (installed with --vision no). */
const installed = (extra = {}) => ({ ready: true, settings_epoch: { stale: false, refresh: false }, context: 131072, images: 'off', kv: 'int8', lowRamMode: 'auto', draftLayer: undefined, q4Loop: 'off', ...extra });
/** What the page shows for it: its own saved values (the page copies them from the row), pictures ON for a model prepared without them (shownVision), packaged app. */
const choices = (extra = {}) => ({ context: 131072, vision: 'yes', kv: 'int8', lowRam: 'auto', lingMtp: 'auto', q4Loop: 'off', imagesOffered: true, picturesByLoad: true, isLingSelected: false, isQ4Selected: true, q4Own: true, ...extra });

test('an installed, unchanged Qwen4 Compact just loads (no setup run, no config rewrite, no engine download)', () => {
  assert.equal(loadsAsIs(installed(), choices()), true);
});

test('with no context from Control (the 0.2.30 reading of a --max-ctx config) the same tier took the install: this is what was fixed', () => {
  assert.equal(loadsAsIs(installed({ context: null }), choices()), false);
  assert.equal(loadsAsIs(installed({ context: 0 }), choices()), false);
});

test('a real change of a choice still prepares again: context, K/V, low RAM, the draft layer, Loop, a stale settings epoch, a model that is not ready', () => {
  assert.equal(loadsAsIs(installed(), choices({ context: 65536 })), false, 'context');
  assert.equal(loadsAsIs(installed(), choices({ kv: 'fp8' })), false, 'K/V');
  assert.equal(loadsAsIs(installed(), choices({ kv: 'fp8', tunedKv: 'fp8' })), true, 'a K/V the tuning chose is not a change');
  assert.equal(loadsAsIs(installed(), choices({ lowRam: 'on' })), false, 'low RAM');
  assert.equal(loadsAsIs(installed({ draftLayer: false }), choices({ lingMtp: 'on' })), false, 'the draft layer asked for and missing');
  assert.equal(loadsAsIs(installed(), choices({ q4Loop: 'on' })), false, 'Loop turned on');
  assert.equal(loadsAsIs(installed({ q4Loop: 'on' }), choices({ q4Loop: 'on' })), true, 'Loop already on');
  assert.equal(loadsAsIs(installed({ settings_epoch: { stale: true, refresh: true } }), choices()), false, 'a config planned by an older Strata is re-planned');
  assert.equal(loadsAsIs(installed({ ready: false }), choices()), false, 'a model with files missing');
  assert.equal(loadsAsIs(undefined, choices()), false, 'not installed');
});

test('pictures: a model without them is loaded as it is when the Load fetches the files itself (packaged), else asking for pictures prepares again', () => {
  assert.equal(loadsAsIs(installed(), choices({ picturesByLoad: false })), false);
  assert.equal(loadsAsIs(installed(), choices({ picturesByLoad: false, vision: 'no' })), true);
  assert.equal(loadsAsIs(installed({ images: 'on' }), choices({ picturesByLoad: false })), true);
  assert.equal(loadsAsIs(installed(), choices({ picturesByLoad: false, imagesOffered: false })), true);
});

test('the page decides with loadsAsIs and the condition is not repeated there; Control reports the context from --max-ctx', () => {
  const page = readFileSync(join(root, 'src/components/NativeModels.tsx'), 'utf8');
  assert.match(page, /import \{ loadsAsIs \} from '\.\.\/lib\/load-decision';/);
  assert.match(page, /if \(installed && loadsAsIs\(installed, \{ context, vision, kv, lowRam, lingMtp, q4Loop, imagesOffered: !!selectedSize\?\.images, picturesByLoad, isLingSelected, isQ4Selected, q4Own, tunedKv: tunedNow\?\.fields\.kv, tunedLowRam: tunedNow\?\.fields\.lowRam \}\)\) \{/);
  assert.doesNotMatch(page, /context === installed\.context/);
  const models = readFileSync(join(root, '../../terminal/strata_control/models.py'), 'utf8');
  assert.match(models, /"qwen4exp_q4_lite"[\s\S]{0,40}return \("--max-ctx", "--max-context", "--ctx"\)/);
});
