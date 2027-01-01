import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { extractReasoningSteps } from '../src/lib/reasoning.ts';

test('the steps of a very long thought are found in time that grows with its length', () => {
  const word = n => [...String(n)].map(d => 'abcdefghij'[d]).join('');
  const lines = Array.from({ length: 20_000 }, (_, i) => `Check the result of part ${word(i)} before going on`);
  const start = performance.now();
  const progress = extractReasoningSteps(lines.join('\n'));
  const took = performance.now() - start;
  assert.equal(progress.totalSteps, lines.length);
  assert.equal(progress.current, lines.at(-1));
  // About 0.2 s. With a scan of the whole list for each line it takes most of a minute.
  assert.ok(took < 8_000, `took ${Math.round(took)} ms`);
});

test('a line that extends the one before it replaces it, and the shorter line may come back later', () => {
  const steps = text => extractReasoningSteps(text).steps;
  assert.deepEqual(steps('Check the shader\nCheck the shader output\nBuild the island\nCheck the shader'),
    ['Check the shader output', 'Build the island', 'Check the shader']);
  assert.deepEqual(steps('Check the shader\nBuild the island\nCheck the shader'), ['Check the shader', 'Build the island']);
});

test('a finished reply does not look for steps that it never shows', () => {
  const block = readFileSync(new URL('../src/components/ReasoningBlock.tsx', import.meta.url), 'utf8');
  assert.match(block, /extractReasoningSteps\(streaming \? text : ''\)/);
});
