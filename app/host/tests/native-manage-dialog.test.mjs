import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const source = readFileSync(new URL('../src/components/NativeModels.tsx', import.meta.url), 'utf8');
const css = readFileSync(new URL('../src/styles/annotation-fixes.css', import.meta.url), 'utf8');

test('Manage models uses its own wide dialog surface', () => {
  assert.match(source, /<Dialog open=\{manage\}[\s\S]{0,120}className="native-manage-dialog"/);
  assert.doesNotMatch(source, /<Dialog open=\{manage\} compact/);
  assert.match(css, /\.dialog-surface\.native-manage-dialog\s*\{[^}]*width:\s*min\(760px/);
  assert.match(css, /\.native-manage\s*\{[^}]*min-width:\s*0/);
});
