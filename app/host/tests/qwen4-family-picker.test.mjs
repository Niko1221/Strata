// Qwen4-35B-A3B must be its own family in the Models family picker.
//
// The Control catalog offers `qwen4exp_q4_lite :: Qwen4-35B-A3B (Uncensored)`. The old
// display-group classifier sent any family whose *title* contained "35B-A3B" into the
// Qwen3.6 group, so the Qwen4 quants were buried inside another family's dropdown (and the
// Models family menu showed no Qwen4 entry at all). This pins the explicit branch.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const src = readFileSync(new URL('../src/lib/native-catalog.ts', import.meta.url), 'utf8');

test('Qwen4 has its own display family before the generic Qwen3.6/3.8 classifier', () => {
  const qwen4 = src.search(/\/qwen4\/i\.test\(/);
  const generic = src.indexOf('if(!target)continue;');
  assert.ok(qwen4 >= 0, 'native-catalog.ts must branch on Qwen4 explicitly');
  assert.ok(generic >= 0, 'the generic classifier must still exist');
  assert.ok(qwen4 < generic, 'the Qwen4 branch must come before the generic classifier drops unknown families');
  assert.match(src, /qwen4[\s\S]{0,400}groups\.push\(/, 'the Qwen4 branch must push its own display group');
});

test('Qwen4 keeps its KV-format choice (it is not treated as a native-strata family)', () => {
  const line = src.split('\n').find(l => l.includes('export const isNativeStrataFamily'));
  assert.ok(line, 'isNativeStrataFamily must exist');
  assert.ok(!/qwen4/i.test(line), 'Qwen4 has qwen4_family.KV_CHOICES: adding it here would hide Context memory');
});