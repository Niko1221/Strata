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
const { loadsAsIs, movesToMain, moveNote, movesOnly } = await bundle('./src/lib/load-decision');

/** The installed row of a 0.2.29-shaped Compact as the host builds it from Control's list: context_tokens 131072 (Control reads --max-ctx), K/V int8, pictures on (a vision section / --vision; `images: 'off'` is a config with no picture setting). */
const installed = (extra = {}) => ({ ready: true, settings_epoch: { stale: false, refresh: false }, context: 131072, images: 'gpu', kv: 'int8', lowRamMode: 'auto', draftLayer: undefined, q4Loop: 'off', ...extra });
/** What the page shows for it: its own saved values (the page copies them from the row), pictures ON for a model prepared without them (shownVision), packaged app. */
const choices = (extra = {}) => ({ context: 131072, vision: 'yes', kv: 'int8', lowRam: 'auto', lingMtp: 'auto', q4Loop: 'off', imagesOffered: true, picturesByLoad: true, isLingSelected: false, isQ4Selected: true, q4Own: true, ...extra });

test('an installed, unchanged Qwen4 Compact just loads (no setup run, no config rewrite, no engine download)', () => {
  assert.equal(loadsAsIs(installed(), choices()), true);
  assert.equal(loadsAsIs(installed({ images: 'off' }), choices({ vision: 'no' })), true, 'a tier prepared without pictures, pictures unticked');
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

test('a local launch can enable a prepared picture reader but never acquires one', () => {
  const other = { isQ4Selected: false, q4Own: false };          // a Flash-Next / Hy4 / Ling / Inkling model
  assert.equal(loadsAsIs(installed({ images: 'off' }), choices({ ...other, picturesByLoad: true })), false);
  assert.equal(loadsAsIs(installed({ images: 'off', visionPrepared: true }), choices({ ...other, picturesByLoad: true })), true);
  assert.equal(loadsAsIs(installed({ images: 'on', visionPrepared: false }), choices({ ...other, picturesByLoad: true })), false);
  assert.equal(loadsAsIs(installed({ images: 'off' }), choices({ ...other, picturesByLoad: false })), false);
  assert.equal(loadsAsIs(installed({ images: 'off' }), choices({ ...other, picturesByLoad: false, vision: 'no' })), true);
  assert.equal(loadsAsIs(installed({ images: 'on' }), choices({ ...other, picturesByLoad: false })), true);
  assert.equal(loadsAsIs(installed({ images: 'off' }), choices({ ...other, picturesByLoad: false, imagesOffered: false })), true);
});

test('defect D: a Qwen4 model with no picture setting is not loaded as it is when the page wants pictures: its Load cannot add the reader, so it prepares again with Read pictures on', () => {
  // a. pictures wanted (the page opens ON for a config prepared without them), the config has none -> install, whatever picturesByLoad says
  for (const picturesByLoad of [true, false]) assert.equal(loadsAsIs(installed({ images: 'off' }), choices({ picturesByLoad })), false, `picturesByLoad ${picturesByLoad}`);
  assert.equal(loadsAsIs(installed({ images: null }), choices()), false, 'no picture setting at all');
  // b. the config has a picture setting (a vision section: gpu / cpu; or --vision: on) -> load
  for (const images of ['gpu', 'cpu', 'on']) assert.equal(loadsAsIs(installed({ images }), choices()), true, images);
  // c. the person unticked Read pictures -> load, no pictures (nothing to prepare)
  assert.equal(loadsAsIs(installed({ images: 'off' }), choices({ vision: 'no' })), true);
  // d. an unchanged tier with pictures -> load
  assert.equal(loadsAsIs(installed(), choices()), true);
  // a version that reads no pictures at all never asks for them
  assert.equal(loadsAsIs(installed({ images: 'off' }), choices({ imagesOffered: false })), true);
});

test('the page decides with loadsAsIs and the condition is not repeated there; Control reports the context from --max-ctx', () => {
  const page = readFileSync(join(root, 'src/components/NativeModels.tsx'), 'utf8');
  assert.match(page, /import \{ loadsAsIs, moveNote, movesOnly \} from '\.\.\/lib\/load-decision';/);
  assert.match(page, /const choices = \{ context, vision, kv: values\.kv, lowRam: values\.low_ram, lingMtp, q4Loop, imagesOffered: !!selectedSize\?\.images, picturesByLoad, isLingSelected, isQ4Selected, q4Own, tunedKv: tunedNow\?\.fields\.kv, tunedLowRam: tunedNow\?\.fields\.lowRam, \.\.\.\(q4PleOptions\.length \? \{ q4Ple \} : \{\}\) \};/);
  assert.match(page, /const directLoad = installed && [\s\S]*?readiness\.action === 'load'[\s\S]*?!picturesNeeded && !draftNeeded &&\s*!installed\.missing_files\?\.length && loadsAsIs\(installed, choices\);/);
  assert.match(page, /if \(installed && directLoad\) \{/);
  assert.doesNotMatch(page, /context === installed\.context/);
  const models = readFileSync(join(root, '../../terminal/strata_control/models.py'), 'utf8');
  assert.match(models, /"qwen4exp_q4_lite"[\s\S]{0,40}return \("--max-ctx", "--max-context", "--ctx"\)/);
});

/** The move to the main engine (owner, 2026-12-14: one engine): Control's row says `move` for a Qwen4 .strata model on strata-q4-lite that the route rule now sends to the main engine; `ok` = the disk and the reader allow it now. */
const MOVE_OK = { ok: true, minutes: 3, note: null };
const MOVE_SHORT = { ok: false, minutes: 3, reason: 'disk', note: 'The faster engine needs 9 GB of free disk space once, and 4 GB is free on C:. Nothing was changed; free some space, then press Load again.' };

test('one engine: the FIRST Load of a model that moves to the main engine answers install, not load; the Load after it is a plain load again', () => {
  assert.equal(loadsAsIs(installed({ move: MOVE_OK }), choices()), false, 'the first Load: install (one job with progress, then the model runs)');
  assert.equal(movesToMain(installed({ move: MOVE_OK })), true);
  assert.equal(loadsAsIs(installed({ move: null }), choices()), true, 'after the move the row has none: a plain load');
  assert.equal(loadsAsIs(installed(), choices()), true, 'a model Control does not move (AMD, Intel, a fitting v3, already on the main engine): a plain load as before');
  assert.equal(loadsAsIs(installed({ move: undefined }), choices()), true);
});

test('one engine: the move is the ONLY reason for the install when nothing the person changed asks for a new setup (movesOnly); a changed choice prepares again with setup, which moves it as well', () => {
  assert.equal(movesOnly(installed({ move: MOVE_OK }), choices()), true);
  assert.equal(movesOnly(installed({ move: MOVE_OK }), choices({ context: 65536 })), false, 'a changed context: the whole setup runs');
  assert.equal(movesOnly(installed({ move: MOVE_OK, kv: 'fp16' }), choices()), false, 'a changed K/V');
  assert.equal(movesOnly(installed({ move: MOVE_OK, ready: false }), choices()), false, 'a model with files missing');
  assert.equal(movesOnly(installed({ move: MOVE_OK, settings_epoch: { stale: true, refresh: true } }), choices()), false, 'a config planned by an older Strata');
  assert.equal(movesOnly(installed({ move: null }), choices()), false, 'nothing to move');
  assert.equal(movesOnly(undefined, choices()), false);
});

test('one engine: a short disk (or no picture reader) keeps the decision `load` on strata-q4-lite, starts no job, and the page has one plain line with one next step', () => {
  assert.equal(movesToMain(installed({ move: MOVE_SHORT })), false);
  assert.equal(loadsAsIs(installed({ move: MOVE_SHORT }), choices()), true, 'the model loads as it is');
  assert.equal(movesOnly(installed({ move: MOVE_SHORT }), choices()), false);
  assert.equal(moveNote(installed({ move: MOVE_SHORT })), MOVE_SHORT.note);
  assert.match(moveNote(installed({ move: MOVE_SHORT })), /free some space, then press Load again\.$/);
  assert.equal(moveNote(installed({ move: MOVE_OK })), null, 'no line while the move can start');
  assert.equal(moveNote(installed()), null);
  assert.equal(moveNote(undefined), null);
  assert.equal(moveNote(installed({ move: { ok: false, minutes: 3 } })), null, 'no sentence from Control: no line');
});

test('a word table (PLE) other than the saved one prepares again; the same one, or a build without the choice, just loads', () => {
  assert.equal(loadsAsIs(installed({ q4Ple: 'default' }), choices({ q4Ple: 'bf16' })), false, 'Standard -> Full precision: setup fetches the BF16 table');
  assert.equal(loadsAsIs(installed({ q4Ple: 'bf16' }), choices({ q4Ple: 'default' })), false, 'Full precision -> Standard');
  assert.equal(loadsAsIs(installed({ q4Ple: 'bf16' }), choices({ q4Ple: 'bf16' })), true);
  assert.equal(loadsAsIs(installed(), choices({ q4Ple: 'default' })), true, 'a config without the key is the standard table');
  assert.equal(loadsAsIs(installed({ q4Ple: 'bf16' }), choices()), true, 'a build without the choice sends no q4Ple');
});

test('the current local inspection supersedes stale settings hints, never a changed setting', () => {
  const local = installed({readiness:{action:'load'},settings_epoch:{refresh:true}});
  assert.equal(loadsAsIs(local, choices()),true);
  assert.equal(loadsAsIs(local, choices({context:65536})),false);
  for (const action of ['engine','repair','prepare','locate'])
    assert.equal(loadsAsIs({...local,readiness:{action}},choices()),false);
});
