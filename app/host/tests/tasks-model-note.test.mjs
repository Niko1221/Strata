// Tasks screen: `canRun` still gates "Run now" to a locally loaded model, while the inline model banner is omitted on Board and Schedule.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const tasks = readFileSync(new URL('../src/screens/Tasks.tsx', import.meta.url), 'utf8').replace(/\r\n/g, '\n');
const LINE = 'Tasks run on a model loaded on this computer. Load one in Models.';

test('canRun still checks for a locally loaded model while omitting the inline banner on Tasks', () => {
  assert.ok(!tasks.includes(LINE), 'inline model warning banner removed from Board and Schedule');
  assert.ok(tasks.includes("const canRun = !!loaded || !!native?.instances.some(i => i.status === 'ready');"), 'canRun is still the local-model question (a task cannot run on an API model)');
});

test('the line exists in all supported languages', () => {
  const en = JSON.parse(readFileSync(new URL('../src/locales/guic-en.json', import.meta.url), 'utf8'));
  const key = Object.keys(en).find(k => en[k] === LINE);
  assert.ok(key, 'the English key');
  for (const l of ['zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he', 'sv']) {
    const text = JSON.parse(readFileSync(new URL(`../src/locales/guic-${l}.json`, import.meta.url), 'utf8'))[key];
    assert.ok(text && text !== LINE, l);
  }
});
