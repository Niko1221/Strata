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

test('the picker row passes the model, and the Models page applies it once per link', () => {
  const picker = readFileSync(here('../src/components/ChatModelPicker.tsx'), 'utf8'), page = readFileSync(here('../src/components/NativeModels.tsx'), 'utf8');
  assert.match(picker, /setOpen\(false\); go\('models', m\.model\); \}\}><span><strong>\{tr\(pickerNativeName\(m\)\)\}/);
  assert.match(page, /const wanted = location\.route === 'models' \? versionForParam\(families, location\.param\) : null;/);
  assert.match(page, /if \(!wanted \|\| openedFor\.current === wanted\.id\) return;/);
  assert.match(page, /setFamily\(wanted\.family\); setSize\(wanted\.id\);/);
});
