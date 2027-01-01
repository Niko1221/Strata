import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

const root = resolve(import.meta.dirname, '..');

test('G-31 (#7006): Models discover list offers [All | Downloaded only] filter and sorts running/downloaded first', () => {
  const src = readFileSync(resolve(root, 'src/components/ModelDiscover.tsx'), 'utf8');
  assert.match(src, /label:\s*'Downloaded only'/);
  assert.match(src, /Show all or downloaded models/);
  assert.match(src, /if \(filter === 'downloaded' && aReady !== bReady\)/);
});

test('G-31 (#7006): ModelLibrary, ManagedVersions, VersionPicker, and native-control expose model disk folder path', () => {
  const ctl = readFileSync(resolve(root, 'server/native-control.mjs'), 'utf8');
  const lib = readFileSync(resolve(root, 'src/components/ModelLibrary.tsx'), 'utf8');
  const picker = readFileSync(resolve(root, 'src/components/VersionPicker.tsx'), 'utf8');
  assert.match(ctl, /folderPath:ownGgufDir\?\?nativeBaseDir\?\?runDataFolder\?\?dataFolder/);
  assert.match(lib, /library-detail--path/);
  assert.match(lib, /title=\{diskPath\}/);
  assert.match(picker, /title=\{diskPath \|\| undefined\}/);
});

test('G-31 (#11088): Settings > Models surfaces Auto-load last used model when not embedded', () => {
  const src = readFileSync(resolve(root, 'src/components/SettingsModels.tsx'), 'utf8');
  assert.match(src, /AutoLoadModelSetting/);
  assert.match(src, /!embedded && <section className="settings-section">/);
  assert.match(src, /tr\('Auto-load last used model'\)/);
});
