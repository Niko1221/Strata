// #7014: a picker row opens Models on that version (#/models/<id>), not on whatever the page last had.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const here = p => fileURLToPath(new URL(p, import.meta.url));
const built = await build({ entryPoints: [here('../src/lib/models-param.ts')], bundle: true, write: false, platform: 'node', format: 'esm' });
const { versionForParam } = await import(`data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`);

const families = [{ family: 'qwen', sizes: [{ id: 'iq3_s' }, { id: 'iq3_xxs' }] }, { family: 'qwen4-35b-a3b', sizes: [{ id: 'qwen4-35b-a3b-compact' }, { id: 'qwen4-35b-a3b-ud-q4_k_xl' }] }];

test('a version id names its family and itself; an unknown or empty parameter names nothing', () => {
  assert.deepEqual(versionForParam(families, 'qwen4-35b-a3b-ud-q4_k_xl'), { family: 'qwen4-35b-a3b', id: 'qwen4-35b-a3b-ud-q4_k_xl' });
  assert.deepEqual(versionForParam(families, 'iq3_s'), { family: 'qwen', id: 'iq3_s' });
  for (const none of [null, undefined, '', '  ', 'nope', 'IQ3_S']) assert.equal(versionForParam(families, none), null, String(none));
  assert.equal(versionForParam([], 'iq3_s'), null);
});

test('#10210: a custom version never reaches Control with the base model alone: no installed row stops the Load, and the prepare route names the run id', () => {
  const page = readFileSync(here('../src/components/NativeModels.tsx'), 'utf8');
  // the custom version is in the list but its installed row is not (a refresh in between): nothing starts, the person is told, no official download is planned
  assert.match(page, /await perform\(async \(\) => \{ if \(selectedSize\.custom === true && !installed\)\s*throw new Error\("This custom model is not in the installed list right now/);
  // The fork keeps the selected id, label and folder together. An older import may only have ownGgufDir.
  assert.match(page, /const custom = installed\?\.custom === true \|\| selectedSize\.custom === true;/);
  assert.match(page, /const ownFolder = installed && 'ownGgufDir' in installed && typeof installed\.ownGgufDir === 'string' \? installed\.ownGgufDir : undefined;/);
  assert.match(page, /const source = installed\?\.custom_source \|\| ownFolder;/);
  assert.match(page, /const label = installed\?\.display_name \|\| selectedSize\.displayName;/);
  assert.match(page, /if \(custom && \(!source\?\.trim\(\) \|\| !label\?\.trim\(\)\)\) \{\s*throw new Error\(/);
  assert.match(page, /const prepareValues = custom\s*\? \{ \.\.\.downloadValues, customModelId: selectedSize\.id, custom_label: label, gguf_dir: source \}\s*: downloadValues;/);
  // Both the disk-space preview and the confirmed install must use that same selection.
  assert.match(page, /api\.post(?:<[^()]+>)?\('\/api\/native\/plan', prepareValues\)/);
  assert.match(page, /nativeAction(?:<[^()]+>)?\('operations', \{ kind: 'install', args: prepareValues \}\)/);
  // Other uses still share the original download fields.
  const uses = [...page.matchAll(/downloadValues/g)].length;
  assert.ok(uses >= 4, 'the page still builds its values in one place');
});

test('the picker row passes the model, and the Models page applies it once per link', () => {
  const picker = readFileSync(here('../src/components/ChatModelPicker.tsx'), 'utf8'), page = readFileSync(here('../src/components/NativeModels.tsx'), 'utf8');
  assert.match(picker, /setOpen\(false\); go\('models', m\.model\); \}\s*\}\}><span><strong>\{pickerNativeName\(m\)\}/);
  assert.match(page, /const wanted = location\.route === 'models' \? versionForParam\(families, location\.param\) : null;/);
  assert.match(page, /if \(!wanted \|\| openedFor\.current === wanted\.id\) return;/);
  assert.match(page, /setFamily\(wanted\.family\); setSize\(wanted\.id\);/);
});
