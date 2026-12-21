// GUI-0229 (app 0.2.29): pins for the screens that have no DOM test harness here. The behaviour is checked in the sandbox click-through (phaseA-tests/gui0229/shots).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const source = path => readFileSync(new URL(`../${path}`, import.meta.url), 'utf8');

test('A14: a model whose settings an older Strata planned (settings_epoch.refresh) goes through Prepare, not straight to the engine, and the button says so', () => {
  const page = source('src/components/NativeModels.tsx'), types = source('src/lib/native.ts');
  assert.match(types, /settings_epoch\?:\{stale:boolean;refresh:boolean;why:string\|null\}/);
  const decision = source('src/lib/load-decision.ts');          // W1-14: the page's load-or-prepare condition lives here, unchanged
  assert.match(page, /if \(installed && loadsAsIs\(installed, \{ context,/);
  assert.match(decision, /!!installed\?\.ready && !installed\.settings_epoch\?\.refresh && !movesToMain\(installed\) && c\.context === installed\.context/);
  assert.match(page, /installed\.settings_epoch\?\.refresh \? 'Prepare again & load' : 'Load model'/);
  const en = JSON.parse(source('src/locales/gtui-en.json'));
  assert.ok(Object.values(en).includes('Prepare again & load'));
});

test('A20: Settings has a Download source choice that talks to the host route; its words are in the catalogs', () => {
  const settings = source('src/screens/Settings.tsx'), part = source('src/components/DownloadSourceSetting.tsx'), index = source('server/index.mjs');
  assert.match(settings, /label: 'Download source', hint: '[^']+', aliases: '[^']*modelscope[^']*', control: <DownloadSourceSetting \/>/);
  assert.match(part, /api\.get<DownloadSourceState>\('\/api\/native\/download-source'\)/);
  assert.match(part, /api\.post<DownloadSourceState>\('\/api\/native\/download-source', \{ source \}\)/);
  assert.match(index, /path==='\/api\/native\/download-source'&&method==='POST'\)return json\(res,200,native\.saveDownloadSource\(/);
  const en = Object.values(JSON.parse(source('src/locales/gtui-en.json')));
  for (const text of ['Download source', 'Automatic (the faster source)']) assert.ok(en.includes(text), text);
  assert.ok(en.some(t => t.startsWith('Where model files come from when Hugging Face and ModelScope hold the same file.')));
});

test('A9: the Models page offers Reset settings for a prepared model; the dialog reads the plan first and only then starts the reset job', () => {
  const page = source('src/components/NativeModels.tsx'), dialog = source('src/components/NativeReset.tsx'), index = source('server/index.mjs');
  assert.match(page, /installed\?\.ready && !selectedSize\?\.custom \? <Btn variant="ghost"[\s\S]{0,160}setResetting\(selectedSize!\.id\)/);
  assert.match(page, /<NativeResetDialog id=\{resetting\} installValues=\{downloadValues\}/);
  assert.match(dialog, /api\.post<[^>]*>\('\/api\/native\/reset-plan', \{ model: id \}\)/);
  assert.match(dialog, /kind: 'reset', args: \{ model: id, install: installValues \}/);
  assert.match(index, /path==='\/api\/native\/reset-plan'&&method==='POST'\)return json\(res,200,await native\.resetPlan\(/);
  const en = Object.values(JSON.parse(source('src/locales/gtui-en.json')));
  for (const text of ['Reset settings', "Reset this model's settings?", 'Keep my settings', 'Reset and prepare again', 'Checking what a reset changes…', 'Your model files stay on this computer.']) assert.ok(en.includes(text), text);
});

test('A19: a tuning measured on an older engine says so and offers the short check', () => {
  const tune = source('src/components/NativeTune.tsx');
  assert.match(tune, /const olderEngine = !!active && status\?\.state === 'hard' && \(status\.reasons \?\? \[\]\)\.some\(r => \/tuned on an older engine\/i\.test\(r\)\)/);
  assert.match(tune, /olderEngine \? tr\("These settings were tuned on an older engine, so they are not used yet\./);
  assert.match(tune, /\(status\?\.state === 'soft' \|\| olderEngine\) \? <Btn[\s\S]{0,120}start\('recheck'\)/);
  // Control's own words are what the test matches against
  const control = readFileSync(new URL('../../../terminal/strata_control/presets.py', import.meta.url), 'utf8');
  assert.match(control, /OLDER_ENGINE_WORDS = "settings were tuned on an older engine /);
});

test('A21: a PC with no engine yet is told the card shows once the engine is downloaded, not that the card is unsupported', () => {
  const card = source('src/components/PcFitCard.tsx'), page = source('src/components/NativeModels.tsx');
  assert.match(card, /engineMissing \? tr\("The graphics card shows here once this model's engine is downloaded\. It comes with the model\."\) : tr\("No supported graphics card reported by this installation\."\)/);
  // only when the hardware report holds no card at all: a card that is reported but unusable (an old one) keeps the plain "No supported graphics card" line
  assert.match(page, /engineMissing=\{!\(native\?\.hardware\?\.gpus \?\? \[\]\)\.length && engineMissingFor\(native, selectedFamily\?\.family\) && !native\?\.engine\?\.wrongMake\}/);
});
