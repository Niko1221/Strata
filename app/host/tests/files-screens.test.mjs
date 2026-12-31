import test from 'node:test';
import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { createRequire } from 'node:module';
import { build } from 'esbuild';

/* "Use model files I have" and the Downloads panel: what the rows say, which buttons a state allows, and that the picker stays plain. The screens are bundled with small
   stand-ins for the shell's own widgets (buttons, icons, the host client); the strings, the numbers and the layout of the rows are the product's. */
const root = resolve(import.meta.dirname, '..');
const virtual = {
  '../lib/store': `exports.useStore=selector=>selector({language:'en'});`,
  './ui': `const R=require('react');
    exports.Btn=({children,onClick,disabled,icon,'aria-label':label})=>R.createElement('button',{disabled,'data-icon':icon,'aria-label':label},children);
    exports.Icon=({name})=>R.createElement('i',{'data-icon':name});
    exports.ErrorNotice=({message})=>R.createElement('div',{role:'alert'},message);
    exports.Dialog=({open,title,children})=>open?R.createElement('section',{'aria-label':title},children):null;`,
  '../lib/native': `exports.nativeAction=async()=>({});exports.useNative=sel=>{const s={jobs:[],visionReader:true,catalog:{recommendation:{context:32768}}};return sel?sel(s):s;};`,
  '../lib/client': `exports.api={get:async()=>({}),post:async()=>({}),patch:async()=>({}),put:async()=>({}),del:async()=>({})};`,
  './client': `exports.api={get:async()=>({items:[],active:0,worker:false}),post:async()=>({}),patch:async()=>({}),put:async()=>({}),del:async()=>({})};`,
  './NativeProgress': `exports.NativeProgress=()=>null;`,
};
const stubs = { name: 'stubs', setup(b) {
  b.onResolve({ filter: /^(\.\/ui|\.\.\/lib\/store|\.\.\/lib\/native|\.\.\/lib\/client|\.\/client|\.\/NativeProgress)$/ }, a => ({ path: a.path, namespace: 'stub' }));
  b.onLoad({ filter: /.*/, namespace: 'stub' }, a => ({ contents: virtual[a.path], loader: 'js' }));
} };
const bundle = async entry => {
  const out = await build({ entryPoints: [resolve(root, entry)], bundle: true, write: false, platform: 'node', format: 'cjs', jsx: 'automatic', plugins: [stubs], external: ['react', 'react-dom', 'react/jsx-runtime'],
    loader: { '.json': 'json', '.css': 'empty' } });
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
const { bytesLabel, speedLabel, etaMinutes, isActive, downloadPollDelay, ROLE_LABEL, VERIFIED_LABEL } = files.exports;

const item = (over = {}) => ({ id: 'd1', title: 'Qwen4 UD-Q4_K_XL', state: 'running', percent: 62, done_bytes: 15.3e9, total_bytes: 24.7e9, speed_bps: 18e6, eta_s: 540, phase: 'downloading',
  current: 'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf', error: null, files: [], ...over });
const row = (over, onAction = () => {}) => renderToStaticMarkup(React.createElement(DownloadRow, { item: item(over), onAction }));

test('download polling follows work rather than the Control count that includes paused jobs, and stops when hidden', () => {
  assert.equal(downloadPollDelay({ items: [item({ state: 'paused' })], active: 1 }), 8000);
  assert.equal(downloadPollDelay({ items: [item({ state: 'verifying' })], active: 0 }), 1500);
  assert.equal(downloadPollDelay({ items: [item({ state: 'queued' })], active: 1 }), 1500);
  assert.equal(downloadPollDelay({ items: [item({ state: 'running' })], active: 1 }), 1500);
  assert.equal(downloadPollDelay({ items: [], active: 0 }), 8000);
  assert.equal(downloadPollDelay({ items: [item({ state: 'running' })], active: 1 }, true), null);
  assert.equal(downloadPollDelay({ items: [], active: 0 }, true), null);
});

test('a running download shows progress and named actions, with speed and filename behind File details', () => {
  const html = row();
  assert.match(html, /Qwen4 UD-Q4_K_XL/);
  assert.match(html, /aria-expanded="false" aria-label="File details for Qwen4 UD-Q4_K_XL"/);
  assert.doesNotMatch(html, /UD-Q4_K_XL-00001-of-00002|MB\/s/);
  assert.match(html, /aria-label="Pause Qwen4 UD-Q4_K_XL"/);
  assert.match(html, /aria-label="Cancel download of Qwen4 UD-Q4_K_XL"/);
  assert.match(html, /role="progressbar"[^>]*aria-valuenow="62"/);
  assert.match(html, /62% · 15\.3 GB of 24\.7 GB · About 9 min left/);
  assert.match(html, /Pause/);
  assert.match(html, /Cancel/);
  assert.doesNotMatch(html, /Resume/);
});

test('the checksum is its own phase and the line agrees with itself: all bytes in, only the check has a percent', () => {
  const html = row({ state: 'verifying', phase: 'verifying', verify_percent: 41, speed_bps: 0, percent: 99, done_bytes: 0.9e9, total_bytes: 0.9e9, current: 'mmproj-BF16.gguf' });
  assert.match(html, /41% · 0\.9 GB downloaded/);
  assert.match(html, /aria-valuenow="41"/);
  assert.doesNotMatch(html, /99%/);                                 // never "99% · 0.6 GB / 0.9 GB" next to a check that is at 41%
  assert.doesNotMatch(html, /MB\/s/);
});

test('a download that is still coming never shows 100% before it is whole', () => {
  const html = row({ percent: 99, done_bytes: 24.6e9, total_bytes: 24.7e9 });
  assert.match(html, /99% · 24\.6 GB of 24\.7 GB/);
  assert.doesNotMatch(html, /100%/);
});

test('a queued download says Queued and its size, with no percent and no empty number', () => {
  const html = row({ state: 'queued', title: 'Ling-3.2-Air', percent: 0, done_bytes: 0, total_bytes: 86.8e9, speed_bps: 0, eta_s: null, current: null });
  assert.match(html, /Queued/);
  assert.match(html, /87 GB/);
  assert.doesNotMatch(html, /0%/);
  assert.doesNotMatch(html, /· \//);
  assert.match(row({ state: 'queued', total_bytes: 0, done_bytes: 0, percent: 0, current: null }), />Queued</);
});

test('a paused download can be resumed or cancelled, a finished one has no buttons, a failed one says why', () => {
  const paused = row({ state: 'paused', speed_bps: 0, eta_s: null });
  assert.match(paused, /Resume/);
  assert.match(paused, /Cancel/);
  assert.doesNotMatch(paused, />Pause</);
  assert.doesNotMatch(row({ state: 'done', percent: 100 }), /data-icon="(?:play|pause|x)"|role="progressbar"/);
  const failed = row({ state: 'failed', error: 'disk full' });
  assert.match(failed, /Free up space on this drive, then resume/);
  assert.doesNotMatch(failed, /progressbar/);
  assert.match(failed, /Resume/);
  assert.doesNotMatch(row({ state: 'queued', speed_bps: 0, eta_s: null }), /MB\/s/);
});

test('a running download with no speed to go by yet says Estimating, never a time', () => {
  const html = row({ eta_s: null, speed_bps: 4e6 });
  assert.match(html, /62% · 15\.3 GB of 24\.7 GB · Estimating…/);
  assert.doesNotMatch(html, /min left|h left/);
});

test('a row that cannot be paused offers Stop and no Pause or Resume', () => {
  const html = renderToStaticMarkup(React.createElement(DownloadRow, { item: item(), onAction() {}, canPause: false }));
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
  assert.match(source, /<DownloadRow\s+item=\{item\}[^>]*canPause=\{false\}[^>]*onAction=\{stop\}/);
  assert.match(source, /action !== 'cancel'.*return;[\s\S]*operations\/\$\{encodeURIComponent\(job\.id\)\}\/cancel/);
  assert.doesNotMatch(source.slice(source.indexOf('function PreparingRow'), source.indexOf('function groupDownloads')), /downloadAction\(/);
});

test('phase changes never reuse stale verification percentages or invent missing values', () => {
  const phaseOnly = row({ state: 'running', phase: 'verifying', percent: 100, verify_percent: 34 });
  assert.match(phaseOnly, /Checking files/);
  assert.match(phaseOnly, /aria-valuenow="34"/);
  assert.doesNotMatch(phaseOnly, /100%/);
  const unknown = row({ state: 'verifying', phase: null, percent: 100 });
  assert.match(unknown, /Checking files/);
  assert.doesNotMatch(unknown, /progressbar|0%|min left/);
  for (const state of ['failed', 'paused', 'cancelled', 'done']) {
    assert.doesNotMatch(row({ state, phase:'verifying', verify_percent: 34, percent: 100 }), /Checking files|34%|100%/);
  }
  assert.match(row({ percent: 100, done_bytes: 10, total_bytes: 20 }), /aria-valuenow="99"/);
});

test('stale status disables transfer commands and removes live metrics', () => {
  const html = renderToStaticMarkup(React.createElement(DownloadRow, { item: item(), stale: true, onAction() {} }));
  assert.equal((html.match(/disabled=/g) ?? []).length, 2);
  assert.doesNotMatch(html, /progressbar|min left|62%/);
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

test('the picker starts plain: a path field, Choose folder, Check and file ownership', () => {
  const html = renderToStaticMarkup(React.createElement(picker.exports.UseModelFiles, { onBack() {}, onCustom() {} }));
  assert.match(html, /Use model files I have/);
  assert.match(html, /Folder or file/);
  assert.match(html, /Choose folder/);
  assert.match(html, />Check</);
  assert.match(html, /Use files where they are/);
  assert.doesNotMatch(html, /Start|Download the missing/);
});

test('the strings of the new screens are in the English catalog with a translation in every language', async () => {
  const { readFileSync } = await import('node:fs');
  const dir = resolve(root, 'src/locales');
  const en = JSON.parse(readFileSync(resolve(dir, 'files-en.json'), 'utf8'));
  for (const text of ['Use model files I have', 'Your files are not changed.', 'Download the missing {0}', 'Verifying {0} {1}%', 'Write prepared files next to my files', 'Prepared files go to: {0}', 'Download goes to: {0}', 'Downloads', 'Pause']) {
    assert.ok(Object.values(en).includes(text), text);
  }
  assert.deepEqual(Object.values(en).filter(v => /n-?gram/i.test(v)), []);
  for (const lang of ['zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he', 'sv']) {
    const tr = JSON.parse(readFileSync(resolve(dir, `files-${lang}.json`), 'utf8'));
    assert.deepEqual(Object.keys(tr), Object.keys(en), lang);
    for (const [id, text] of Object.entries(tr)) {
      assert.ok(String(text).trim(), `${lang} ${id}`);
      assert.doesNotMatch(String(text), /n-?gram/i, `${lang} ${id} says PLE, not n-gram`);
      assert.deepEqual((String(text).match(/\{\d+\}/g) || []).sort(), (en[id].match(/\{\d+\}/g) || []).sort(), `${lang} ${id} keeps its slots`);
    }
  }
});
