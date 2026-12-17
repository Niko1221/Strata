// The v3 update card of the Models page (owner, 2026-12-10): "Update" and "Later" for a v2 Compact or Balanced, "Later" keeps v2 running and hides the question until the next app start while a small
// "update available" mark stays, the AMD line is shown only when Control sends it, and the texts are in every language. The real card is rendered (react-dom/server) with the page's buttons stubbed.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { build } from 'esbuild';
import { mkdtempSync, rmSync, rmdirSync, writeFileSync } from 'node:fs';

const root = resolve(import.meta.dirname, '..');
const entry = [
  "import React from 'react'; import { renderToStaticMarkup } from 'react-dom/server';",
  "import { V3UpdateCard, updateLater } from './src/components/V3UpdateCard.tsx';",
  "export { updateLater };",
  'export const html = props => renderToStaticMarkup(React.createElement(V3UpdateCard, props));',
].join('\n');
const stubs = {
  './ui': "import React from 'react'; export const Btn = ({ children, disabled, variant }) => React.createElement('button', { 'data-variant': variant, disabled }, children); export const ErrorNotice = ({ message, action }) => React.createElement('div', { className: 'error' }, message, action ? React.createElement('button', null, action) : null);",
};
const bundle = await build({
  stdin: { contents: entry, resolveDir: root, loader: 'ts' },
  bundle: true, write: false, platform: 'node', format: 'esm', jsx: 'automatic', external: ['react', 'react-dom', 'react-dom/server', 'react/jsx-runtime'], loader: { '.json': 'json' },
  plugins: [{ name: 'stub', setup(b) {
    b.onResolve({ filter: /^\.\/ui$/ }, args => ({ path: args.path, namespace: 'test-stub' }));
    b.onLoad({ filter: /.*/, namespace: 'test-stub' }, args => ({ contents: stubs[args.path], loader: 'js' }));
  } }],
});
const dir = mkdtempSync(resolve(root, 'node_modules', '.v3card-'));
const file = resolve(dir, 'bundle.mjs');
writeFileSync(file, bundle.outputFiles[0].text);
const { html, updateLater } = await import(`file://${file.replaceAll('\\', '/')}`);
// The scratch folder lives under node_modules so the bundle's external react imports resolve.
// Remove the one file and then the empty folder: a recursive cleanup there is refused by the test FS guard.
test.after(() => { rmSync(file, { force: true }); rmdirSync(dir); });

const update = { from: 'v2', to: 'v3', oldBytes: 11_489_329_152, newBytes: 15_262_613_504, converted: false };
const props = (extra = {}) => ({ model: 'qwen4-35b-a3b-compact', update, busy: false, onStart() {}, ...extra });

test('the card offers Update and Later, says the current file keeps working and what the download is', () => {
  updateLater.clear();
  const out = html(props());
  assert.match(out, /Update available: v3/);
  assert.match(out, />Update</);
  assert.match(out, />Later</);
  assert.match(out, /Your current file keeps working/);
  assert.match(out, /downloads 15 GB/);                             // (the page's own size words: whole GB above 10)
  assert.match(out, /data-later="false"/);
  assert.doesNotMatch(out, /STRATA_|environment|slower/i);
});

test('Later hides the question and keeps the small mark; the same model asked again in this run stays hidden', () => {
  updateLater.clear();
  updateLater.add('qwen4-35b-a3b-compact');                         // what pressing Later does (this page's memory: it starts empty with the next app start)
  const out = html(props());
  assert.match(out, /Update available: v3/, 'the mark stays');
  assert.match(out, /data-later="true"/);
  assert.doesNotMatch(out, />Update</);
  assert.doesNotMatch(out, />Later</);
  assert.doesNotMatch(out, /Your current file keeps working/);
  assert.match(html(props({ model: 'qwen4-35b-a3b-balanced' })), />Update</, 'another model is not affected');
  updateLater.clear();
  assert.match(html(props()), />Update</, 'a new app start asks again');
});

test('the buttons are off while another operation runs; a running update shows no buttons even after Later', () => {
  updateLater.clear();
  const busy = html(props({ busy: true }));
  assert.equal((busy.match(/disabled=""/g) ?? []).length, 2);
  updateLater.add('qwen4-35b-a3b-compact');
  const running = html(props({ job: { state: 'running', kind: 'update-model' } }));
  assert.match(running, /Your current file keeps working/);
  assert.doesNotMatch(running, />Update</);
  updateLater.clear();
});

test('a failed update shows Control\'s sentence with Try again, and the Update button stays', () => {
  updateLater.clear();
  const out = html(props({ job: { state: 'error', kind: 'update-model', error: 'Not enough free disk space for the update. Nothing was changed.' } }));
  assert.match(out, /Not enough free disk space for the update/);
  assert.match(out, />Try again</);
  assert.match(out, />Update</);
});

test('the AMD line appears only when Control sends it', () => {
  updateLater.clear();
  assert.doesNotMatch(html(props()), /may run slower/);
  assert.match(html(props({ hint: 'v3 may run slower on this PC.' })), /v3 may run slower on this PC\./);
});

test('every text of the card is in all ten languages with the same placeholders', async () => {
  const read = async lang => JSON.parse(await readFile(resolve(root, `src/locales/gtui-${lang}.json`), 'utf8'));
  const en = await read('en');
  const keys = Object.keys(en).filter(k => /^q(478|479|480|481)$/.test(k));
  assert.equal(keys.length, 4);
  for (const lang of ['zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he']) {
    const cat = await read(lang);
    for (const k of keys) {
      assert.ok(cat[k] && cat[k] !== en[k], `${lang} ${k} is translated`);
      assert.deepEqual((cat[k].match(/\{\d+\}/g) ?? []).sort(), (en[k].match(/\{\d+\}/g) ?? []).sort(), `${lang} ${k}`);
    }
  }
});
