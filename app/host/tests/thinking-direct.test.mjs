import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { effortWord } from '../server/effort-word.mjs';

/* The direct chat path (no agent): the composer's Reasoning effort menu reaches the server as reasoning_effort ("Off" -> "none", which the
   server turns into enable_thinking=false), and the Thinking budget as reasoning_budget_tokens, never when thinking is off. */
const host = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8');
const composer = readFileSync(new URL('../src/components/ComposerControls.tsx', import.meta.url), 'utf8');
const store = readFileSync(new URL('../src/lib/store.ts', import.meta.url), 'utf8');

test('Off is sent as none and Max as high for Qwen (Max as max for Hy4-Flash); the budget only with thinking on', () => {
  const words = instance => ['Off', 'Minimal', 'Low', 'Medium', 'High', 'Max', 'xhigh'].map(level => effortWord(instance, level)).join(' ');
  assert.equal(words({ model: 'iq2_xs' }), 'none minimal low medium high high high');
  for (const hy4 of [{ arch: 'hy4flash' }, { model: 'hy4-flash-sq-20' }, { apiModelId: 'Hy4-Flash-X' }]) assert.equal(words(hy4), 'none high high high high max max');
  for (const inkling of [{ arch: 'inkling2_loop' }, { model: 'inkling-2-mini-sq-20' }]) assert.equal(words(inkling), 'none minimal low medium high max max');
  assert.equal(host.split('reasoning_effort: effortWord(instance, ').length, 3, 'the plain turn and the browser turn');
  assert.match(host, /thinkingBudget > 0 && String\(thinking\)\.toLowerCase\(\) !== 'off' \? \{ reasoning_budget_tokens: thinkingBudget \}/);
});

test('the budget travels from the menu to the request', () => {
  assert.match(composer, /THINKING_BUDGETS/);
  assert.match(composer, /thinkingBudget: value/);
  assert.match(store, /const prefs = source\?\.preferences;[\s\S]+thinkingBudget:prefs\?\.thinkingBudget\?\?0/);
  assert.match(host, /thinkingBudget:Number\.isInteger\(body\.thinkingBudget\)/);
});
