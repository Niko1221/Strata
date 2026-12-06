import test from 'node:test';
import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { createRequire } from 'node:module';
import { build } from 'esbuild';

/* "Use model files I have" and the Downloads panel: what the rows say, which buttons a state allows, and that the picker stays plain. The screens are bundled with small
   stand-ins for the shell's own widgets (buttons, icons, the host client); the strings, the numbers and the layout of the rows are the product's. */
const root = resolve(import.meta.dirname, '..');
const virtual = {
  './ui': `const R=require('react');
    exports.Btn=({children,onClick,disabled,icon})=>R.createElement('button',{disabled,'data-icon':icon},children);
    exports.Icon=({name})=>R.createElement('i',{'data-icon':name});
    exports.ErrorNotice=({message})=>R.createElement('div',{role:'alert'},message);
    exports.Dialog=({open,title,children})=>open?R.createElement('section',{'aria-label':title},children):null;`,
  '../lib/native': `exports.nativeAction=async()=>({});exports.useNative=sel=>{const s={jobs:[],visionReader:true,catalog:{recommendation:{context:32768}}};return sel?sel(s):s;};`,
  '../lib/client': `exports.api={get:async()=>({}),post:async()=>({}),patch:async()=>({}),put:async()=>({}),del:async()=>({})};`,
  './client': `exports.api={get:async()=>({items:[],active:0,worker:false}),post:async()=>({}),patch:async()=>({}),put:async()=>({}),del:async()=>({})};`,
  './NativeModels': `exports.NativeProgress=()=>null;`,
};
const stubs = { name: 'stubs', setup(b) {
  b.onResolve({ filter: /^(\.\/ui|\.\.\/lib\/native|\.\.\/lib\/client|\.\/client|\.\/NativeModels)$/ }, a => ({ path: a.path, namespace: 'stub' }));
  b.onLoad({ filter: /.*/, namespace: 'stub' }, a => ({ contents: virtual[a.path], loader: 'js' }));
} };
const bundle = async entry => {
  const out = await build({ entryPoints: [resolve(root, entry)], bundle: true, write: false, platform: 'node', format: 'cjs', jsx: 'automatic', plugins: [stubs], external: ['react', 'react-dom', 'react/jsx-runtime'],
    loader: { '.json': 'json' } });
  const require = createRequire(resolve(root, 'package.json'));
  const mod = { exports: {} };
  new Function('module', 'exports', 'require', out.outputFiles[0].text)(mod, mod.exports, require);
  return { exports: mod.exports, require };
};
const panel = await bundle('src/components/DownloadsPanel.tsx');
const files = await bundle('src/lib/files.ts');
const picker = await bundle('src/components/UseModelFiles.tsx');
const { renderToStaticMarkup } = panel.require('react-dom/server');
const React = panel.require('react');
const { DownloadRow } = panel.exports;
const { bytesLabel, speedLabel, etaMinutes, isActive, ROLE_LABEL, VERIFIED_LABEL } = files.exports;

const item = (over = {}) => ({ id: 'd1', title: 'Qwen4 UD-Q4_K_XL', state: 'running', percent: 62, done_bytes: 15.3e9, total_bytes: 24.7e9, speed_bps: 18e6, eta_s: 540, phase: 'downloading',
  current: 'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf', error: null, files: [], ...over });
const row = (over, onAction = () => {}) => renderToStaticMarkup(React.createElement(DownloadRow, { item: item(over), onAction }));

test('a running download shows the file, a bar, the percent, size, speed and time left, and Pause and Cancel', () => {
  const html = row();
  assert.match(html, /Qwen4 UD-Q4_K_XL/);
  assert.match(html, /UD-Q4_K_XL-00001-of-00002\.gguf/);
  assert.match(html, /role="progressbar"[^>]*aria-valuenow="62"/);
  assert.match(html, /62% · 15 GB \/ 25 GB · 18\.0 MB\/s · About 9 min left/);
  assert.match(html, /Pause/);
  assert.match(html, /Cancel/);
  assert.doesNotMatch(html, /Resume/);
});

test('the checksum is its own phase and the line agrees with itself: all bytes in, only the check has a percent', () => {
  const html = row({ state: 'verifying', phase: 'verifying', verify_percent: 41, speed_bps: 0, percent: 99, done_bytes: 0.9e9, total_bytes: 0.9e9, current: 'mmproj-BF16.gguf' });
  assert.match(html, /0\.9 GB downloaded · verifying 41%/);
  assert.match(html, /aria-valuenow="41"/);
  assert.doesNotMatch(html, /99%/);                                 // never "99% · 0.6 GB / 0.9 GB" next to a check that is at 41%
  assert.doesNotMatch(html, /MB\/s/);
});

test('a download that is still coming never shows 100% before it is whole', () => {
  const html = row({ percent: 99, done_bytes: 24.6e9, total_bytes: 24.7e9 });
  assert.match(html, /99% · 25 GB \/ 25 GB/);
  assert.doesNotMatch(html, /100%/);
});

test('a queued download says Queued and its size, with no percent and no empty number', () => {
  const html = row({ state: 'queued', title: 'Ling-3.2-Air', percent: 0, done_bytes: 0, total_bytes: 86.8e9, speed_bps: 0, eta_s: null, current: null });
  assert.match(html, /Queued · 87 GB/);
  assert.doesNotMatch(html, /0%/);
  assert.doesNotMatch(html, /· \//);
  assert.match(row({ state: 'queued', total_bytes: 0, done_bytes: 0, percent: 0, current: null }), /dl-row__numbers">Queued</);
});

test('a paused download can be resumed or cancelled, a finished one has no buttons, a failed one says why', () => {
  const paused = row({ state: 'paused', speed_bps: 0, eta_s: null });
  assert.match(paused, /Resume/);
  assert.match(paused, /Cancel/);
  assert.doesNotMatch(paused, />Pause</);
  assert.doesNotMatch(row({ state: 'done', percent: 100 }, undefined), /<button/);
  const failed = row({ state: 'failed', error: 'disk full' });
  assert.match(failed, /disk full/);
  assert.match(failed, /Resume/);
  assert.doesNotMatch(row({ state: 'queued', speed_bps: 0, eta_s: null }), /MB\/s/);
});

test('a running download with no speed to go by yet says Estimating, never a time', () => {
  const html = row({ eta_s: null, speed_bps: 4e6 });
  assert.match(html, /62% · 15 GB \/ 25 GB · 4\.0 MB\/s · Estimating…/);
  assert.doesNotMatch(html, /min left|h left/);
});

test('a row that cannot be paused offers Stop and no Pause or Resume', () => {
  const html = renderToStaticMarkup(React.createElement(DownloadRow, { item: item(), onAction() {}, canPause: false, cancelWords: 'Stop' }));
  assert.doesNotMatch(html, /Pause|Resume/);
  assert.match(html, />Stop</);
  assert.doesNotMatch(html, /Cancel/);
  const normal = row();
  assert.match(normal, /Pause/);
  assert.match(normal, /Cancel/);
});

test('the model the Models page is preparing is listed as Stop only, wired to the install job and never to a pause', async () => {
  const { readFileSync } = await import('node:fs');
  const source = readFileSync(resolve(root, 'src/components/DownloadsPanel.tsx'), 'utf8');
  assert.match(source, /<DownloadRow item=\{item\} eta=\{eta\} busy=\{stopping\} canPause=\{false\} cancelWords="Stop"/);
  assert.match(source, /if \(action === 'cancel'\)[^}]*operations\/\${job\.id}\/cancel/);   // only the stop reaches the install job
  assert.doesNotMatch(source.slice(source.indexOf('function PreparingRow'), source.indexOf('export function DownloadsList')), /downloadAction\(/);
});

test('sizes, speeds and times in the words of the Models page', () => {
  assert.equal(bytesLabel(24.7e9), '25 GB');
  assert.equal(bytesLabel(2.5e9), '2.5 GB');
  assert.equal(bytesLabel(9.0e8), '0.9 GB');
  assert.equal(bytesLabel(5e7), '50 MB');
  assert.equal(bytesLabel(0), '');
  assert.equal(speedLabel(18e6), '18.0 MB/s');
  assert.equal(speedLabel(120e6), '120 MB/s');
  assert.equal(speedLabel(0), '');
  assert.equal(etaMinutes(540), 9);
  assert.equal(etaMinutes(10), 1);
  assert.equal(etaMinutes(null), null);
  assert.equal(isActive(item()), true);
  assert.equal(isActive(item({ state: 'paused' })), false);
});

test('every role and every verification word a scan can give has a label', () => {
  for (const role of ['model', 'shard1', 'shard2', 'ple', 'mtp', 'mmproj', 'vision', 'loop', 'other']) assert.ok(ROLE_LABEL[role], role);
  for (const word of ['yes', 'size', 'not_pinned', 'mismatch']) assert.ok(VERIFIED_LABEL[word], word);
  assert.equal(ROLE_LABEL.ple, 'Per-layer embeddings (PLE)');
  // the second file of a UD GGUF and a PLE-*.gguf are per-layer embeddings, never an "n-gram" table
  for (const role of ['shard2', 'ple']) assert.doesNotMatch(ROLE_LABEL[role], /n-?gram/i);
  assert.match(ROLE_LABEL.shard2, /PLE/);
});

test('the picker starts plain: a path field, Choose folder, Check, Back and no explanation', () => {
  const html = renderToStaticMarkup(React.createElement(picker.exports.UseModelFiles, { onBack() {}, onCustom() {} }));
  assert.match(html, /Use model files I have/);
  assert.match(html, /Folder or file/);
  assert.match(html, /Choose folder/);
  assert.match(html, />Check</);
  assert.equal((html.match(/<p\b/g) || []).length, 0, 'no paragraph before something is checked');
  assert.doesNotMatch(html, /Start|Download the missing/);
});

test('a Qwen4 file that differs from the published model goes through custom-file validation', () => {
  const { customStartTarget } = files.exports;
  const path = 'C:\\models\\Balanced-abliterated.strata';
  const scan = { kind: 'folder', files: [{ path, role: 'model', verified: 'mismatch' }],
    use: { family: 'qwen4-35b-a3b', model: 'Balanced', gguf_dir: 'C:\\models', files: { model: path } } };
  assert.equal(customStartTarget(scan), path);
  assert.equal(customStartTarget({ ...scan, files: [{ ...scan.files[0], verified: 'size' }] }), null);
  assert.equal(customStartTarget({ ...scan, use: { ...scan.use, family: 'other' } }), null);
  assert.equal(customStartTarget({ ...scan, use: { ...scan.use, model: 'UD-Q4_K_XL' } }), null);
  assert.equal(customStartTarget({ ...scan, files: [] }), null);
});

test('the strings of the new screens are in the English catalog with a translation in every language', async () => {
  const { readFileSync } = await import('node:fs');
  const dir = resolve(root, 'src/locales');
  const en = JSON.parse(readFileSync(resolve(dir, 'files-en.json'), 'utf8'));
  for (const text of ['Use model files I have', 'Your files are not changed.', 'Download the missing {0}', 'Verifying {0} {1}%', 'Write prepared files next to my files', 'Prepared files go to: {0}', 'Download goes to: {0}', 'Downloads', 'Pause']) {
    assert.ok(Object.values(en).includes(text), text);
  }
  assert.deepEqual(Object.values(en).filter(v => /n-?gram/i.test(v)), []);
  for (const lang of ['zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he']) {
    const tr = JSON.parse(readFileSync(resolve(dir, `files-${lang}.json`), 'utf8'));
    assert.deepEqual(Object.keys(tr), Object.keys(en), lang);
    for (const [id, text] of Object.entries(tr)) {
      assert.ok(String(text).trim(), `${lang} ${id}`);
      assert.doesNotMatch(String(text), /n-?gram/i, `${lang} ${id} says PLE, not n-gram`);
      assert.deepEqual((String(text).match(/\{\d+\}/g) || []).sort(), (en[id].match(/\{\d+\}/g) || []).sort(), `${lang} ${id} keeps its slots`);
    }
  }
});
