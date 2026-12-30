import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';

const liquid = readFileSync(resolve(import.meta.dirname, '..', 'src/styles/liquid.css'), 'utf8');
const rule = (selector) => {
  const start = liquid.indexOf(`${selector} {`);
  assert.ok(start >= 0, `${selector} exists`);
  return liquid.slice(start, liquid.indexOf('}', start));
};

test('New chat uses a neutral surface and label in both themes', () => {
  const light = rule('.nav .nav-new.st-btn--primary');
  const dark = rule("[data-theme='dark'] .nav .nav-new.st-btn--primary");
  assert.match(light, /background:\s*var\(--st-surface\)/);
  assert.match(dark, /background:\s*var\(--st-accent-surface\)/);
  assert.match(liquid, /\[data-theme='dark'\]\s*\{[^}]*--st-accent-surface:\s*color-mix\(in srgb, var\(--st-ink\) \d+%, var\(--st-surface\)\)/);
  for (const body of [light, dark]) assert.match(body, /color:\s*var\(--st-ink\)/);
});

test('hover keeps the button neutral and distinguishes it from rest', () => {
  const light = rule('.nav .nav-new.st-btn--primary:hover:not(:disabled)');
  const dark = rule("[data-theme='dark'] .nav .nav-new.st-btn--primary:hover:not(:disabled)");
  assert.match(light, /background:\s*color-mix\(in srgb, var\(--st-ink\) \d+%, var\(--st-surface\)\)/);
  assert.match(dark, /background:\s*var\(--st-accent-surface-hover\)/);
  for (const body of [light, dark]) assert.doesNotMatch(body, /var\(--st-accent(?:-text|-tint)?\)/);
});
