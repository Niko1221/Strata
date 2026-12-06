// Qwen4-35B-A3B is its own Models family after the upstream v0.2.26 intake.
// Upstream handles it through isNativeStrataFamily + orderQwen4Sizes rather than the
// fork's earlier explicit /qwen4/ classifier; pin that contract here.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const src = readFileSync(new URL('../src/lib/native-catalog.ts', import.meta.url), 'utf8');
const qwen4 = readFileSync(new URL('../src/lib/qwen4.ts', import.meta.url), 'utf8');

test('Qwen4 is a native-strata display family with its own size order', () => {
  assert.match(src, /isNativeStrataFamily=\(group\?:string\)=>[^;]*QWEN4_FAMILY/, 'Qwen4 is grouped as a native-strata family');
  assert.match(src, /orderQwen4Sizes\(family\.sizes\)/, 'Qwen4 sizes use their own order');
  assert.match(qwen4, /export function orderQwen4Sizes/, 'the Qwen4 order helper exists');
});

test('Qwen4 keeps its own K/V choice and context menu', () => {
  assert.match(qwen4, /QWEN4_KV_CHOICES/, 'Qwen4 K/V formats are defined');
  assert.match(qwen4, /qwen4Contexts/, 'Qwen4 has its own context menu');
});
