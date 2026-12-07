// GUI-0229 (app 0.2.29): pins for the screens that have no DOM test harness here. The behaviour is checked in the sandbox click-through (phaseA-tests/gui0229/shots).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const source = path => readFileSync(new URL(`../${path}`, import.meta.url), 'utf8');

test('A14: a model whose settings an older Strata planned (settings_epoch.refresh) goes through Prepare, not straight to the engine, and the button says so', () => {
  const page = source('src/components/NativeModels.tsx'), types = source('src/lib/native.ts');
  assert.match(types, /settings_epoch\?:\{stale:boolean;refresh:boolean;why:string\|null\}/);
  assert.match(page, /if \(installed\?\.ready && !installed\.settings_epoch\?\.refresh && context === installed\.context/);
  assert.match(page, /installed\.settings_epoch\?\.refresh \? 'Prepare again & load' : 'Load model'/);
  const en = JSON.parse(source('src/locales/gtui-en.json'));
  assert.ok(Object.values(en).includes('Prepare again & load'));
});

test('A19: a tuning measured on an older engine says so and offers the short check', () => {
  const tune = source('src/components/NativeTune.tsx');
  assert.match(tune, /const olderEngine = !!active && status\?\.state === 'hard' && \(status\.reasons \?\? \[\]\)\.some\(r => \/tuned on an older engine\/i\.test\(r\)\)/);
  assert.match(tune, /olderEngine \? tr\("These settings were tuned on an older engine, so they are not used yet\./);
  assert.match(tune, /\(status\?\.state === 'soft' \|\| olderEngine\) \? <Btn[^>]*start\('recheck'\)/);
  // Control's own words are what the test matches against
  const control = readFileSync(new URL('../../../terminal/strata_control/presets.py', import.meta.url), 'utf8');
  assert.match(control, /OLDER_ENGINE_WORDS = "settings were tuned on an older engine /);
});

test('A21: a PC with no engine yet is told the card shows once the engine is downloaded, not that the card is unsupported', () => {
  const card = source('src/components/PcFitCard.tsx'), page = source('src/components/NativeModels.tsx');
  assert.match(card, /engineMissing \? tr\("The graphics card shows here once this model's engine is downloaded\. It comes with the model\."\) : tr\("No supported graphics card reported by this installation\."\)/);
  assert.match(page, /engineMissing=\{!pcGpu && engineMissingFor\(native, selectedFamily\?\.family\) && !native\?\.engine\?\.wrongMake\}/);
});
