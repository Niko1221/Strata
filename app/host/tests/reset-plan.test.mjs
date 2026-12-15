// A9 (QA-0229 G4): the Reset dialog says what a reset does in plain words built from Control's structured plan; never Control's own text (written for the Terminal and for an agent) and never an internal key.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const here = p => fileURLToPath(new URL(p, import.meta.url));
// ONE bundle: resetPlanLines and setTranslationLanguage must share the same i18n instance, or the language switch never reaches the dialog's sentences
const built = await build({ stdin: { contents: "export * from './src/lib/reset-plan'; export { setTranslationLanguage, loadCatalog } from './src/lib/i18n';", resolveDir: here('..') }, bundle: true, write: false, platform: 'node', format: 'esm', loader: { '.json': 'json' } });
const { resetPlanLines, setTranslationLanguage, loadCatalog } = await import(`data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`);

// what Control answered for the Compact model in the QA run (strata_mcp.py strata_reset_model, confirm not given)
const plan = {
  model: 'qwen4-35b-a3b-compact', config: 'C:\\x\\strata-qwen4-35b-a3b-compact.json', remove: ['C:\\x\\strata-qwen4-35b-a3b-compact.json', 'C:\\x\\run-qwen4-35b-a3b-compact.bat'], presets: [], calibration: null, profiles_kept: [],
  was: { app_captured: ['ui_resource_baseline', 'ui_resource_profile', 'ui_vision_chosen'], expert_settings: { drafting: 'off', effort: 'high', qwen4_mtp_mode: 'on', thinking: 'on' }, other_keys: ['qwen4_mtp'] },
  kept: 'model files, prepared packs, draft layers, picture readers, engine components, app-wide preferences',
};
const text = lines => [lines.header, ...lines.changes, ...lines.kept].join('\n');
const FORBIDDEN = /confirm=true|call again|ask the user|nothing was done yet|\bui_|qwen4_mtp|state_epoch|--yes|run_/i;

test('the dialog text for a real plan has plain names only: no internal key, no agent instruction', () => {
  const t = text(resetPlanLines(plan));
  assert.doesNotMatch(t, FORBIDDEN);
  assert.match(t, /Choices the app saved for this model/);
  assert.match(t, /Your choices for: Drafting, Reasoning level/);
  assert.match(t, /Settings an older version of Strata added/);
  assert.match(t, /Kept: your model files, prepared files, draft layers, picture readers, the engine and the app's own preferences\./);
  assert.doesNotMatch(t, /strata-qwen4|\.bat|\.json/, 'file names are not shown either');
});

test('every part of a plan is said once, and an empty plan still says what is removed and what stays', () => {
  const full = resetPlanLines({ was: { user_args: ['--x', '1'], env: { A: '1' }, app_captured: ['ui_a'], expert_settings: { parallel: 2, lazy_load: true, idle_unload_s: 30, vram_elastic: 1 }, other_keys: ['k'], engine_path: 'C:\\old\\strata.exe' }, presets: [{}, {}], calibration: 'k', profiles_kept: ['P1', 'P2'] });
  const t = text(full);
  assert.doesNotMatch(t, FORBIDDEN);
  for (const re of [/Extra engine options you added/, /Extra environment settings you added/, /Choices the app saved/, /Your choices for: Requests at once, Unload when idle/, /An engine path from an older install/, /Saved tunings for this model: 2/, /The saved tuning for this PC/, /stay: P1, P2\./]) assert.match(t, re);
  assert.ok(!/vram_elastic/.test(t), 'a key with no plain name is left out');
  for (const empty of [null, undefined, {}, { was: null }]) {
    const lines = resetPlanLines(empty);
    assert.equal(lines.changes.length, 1);
    assert.match(lines.changes[0], /saved start settings/);
    assert.equal(lines.kept.length, 1);
  }
});

test('in another language the dialog text has no internal key or agent line either', async () => {
  await loadCatalog('de');
  setTranslationLanguage('de');
  try {
    const t = text(resetPlanLines(plan));
    assert.doesNotMatch(t, FORBIDDEN);
    assert.doesNotMatch(t, /Choices the app saved for this model/, 'it is translated');
    assert.match(t, /Ihre Auswahl für: .*Denkstufe/);
  } finally { setTranslationLanguage('en'); }
});

test('the dialog renders the plan lines and never Control\'s own summary text', () => {
  const dialog = readFileSync(here('../src/components/NativeReset.tsx'), 'utf8');
  assert.match(dialog, /resetPlanLines\(plan\.plan\)/);
  assert.match(dialog, /\{lines\.changes\.map\(/);
  assert.doesNotMatch(dialog, /summary/, 'no summary text anywhere in the dialog');
  assert.doesNotMatch(dialog, /whiteSpace: 'pre-wrap'/);
});
