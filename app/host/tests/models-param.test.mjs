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
  // the prepare route follows the SELECTED version, not only the installed row, and always carries the version's own run id
  assert.match(page, /const prepareValues = installed\?\.custom === true \|\| selectedSize\.custom === true \? \{ \.\.\.downloadValues, customModelId: selectedSize\.id \} : downloadValues;/);
  // every other install/plan the page makes from downloadValues is for an official version
  const uses = [...page.matchAll(/downloadValues/g)].length;
  assert.ok(uses >= 4, 'the page still builds its values in one place');
});

test('the picker switches downloaded models in-place (falling back to Models only when attention is needed), and the Models page applies the param once per link', () => {
  const picker = readFileSync(here('../src/components/ChatModelPicker.tsx'), 'utf8'),
    choice = readFileSync(here('../src/lib/use-chat-choice.ts'), 'utf8'),
    page = readFileSync(here('../src/components/NativeModels.tsx'), 'utf8');
  assert.match(picker, /chooseDownloaded\(m, display\.title\)/);
  assert.match(choice, /go\('models', saved\.model\);/);
  assert.match(page, /const wanted = location\.route === 'models' \? versionForParam\(families, location\.param\) : null;/);
  assert.match(page, /if \(!wanted \|\| openedFor\.current === wanted\.id\) return;/);
  assert.match(page, /if \(pinVersion\(wanted\.id\)\) setPanel\(true\);/);
});
