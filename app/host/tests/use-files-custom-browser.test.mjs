import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { createServer } from 'node:http';
import { resolve } from 'node:path';
import { build } from 'esbuild';
import { chromium } from 'playwright-core';

// Opt in to a real browser on a machine that has one; the host and the scan below are isolated fixtures.
const browserPath = process.env.STRATA_TEST_BROWSER_PATH || (process.platform === 'win32' ? 'C:/Program Files/Google/Chrome/Application/chrome.exe' : '');
const skip = process.env.STRATA_TEST_BROWSER !== '1' || !browserPath || !existsSync(browserPath)
  ? 'set STRATA_TEST_BROWSER=1 and STRATA_TEST_BROWSER_PATH to a local browser' : false;
const host = resolve(import.meta.dirname, '..');
const virtual = {
  './ui': `import React from 'react'; export const Btn=({children,onClick,disabled})=><button onClick={onClick} disabled={disabled}>{children}</button>; export const Icon=()=>null; export const ErrorNotice=({message})=><p role="alert">{message}</p>;`,
  '../lib/native': `export const useNative=()=>({jobs:[],visionReader:false,catalog:{recommendation:{context:32768}}}); export const nativeAction=async(path,body)=>{window.__operations.push({path,body});return {id:'fake-job'}};`,
  '../lib/client': `export const api={get:async()=>({items:[],active:0,worker:false}),post:async(path)=>path.endsWith('/scan')?{path:window.__scan.path,scan:window.__scan}:{},patch:async()=>({}),put:async()=>({}),del:async()=>({})};`,
  './client': `export const api={get:async()=>({items:[],active:0,worker:false}),post:async()=>({})};`,
  './NativeModels': `export const NativeProgress=()=>null;`,
  './DownloadsPanel': `export const DownloadRow=()=>null;`,
};
const stubs = {name: 'stubs', setup(b) {
  b.onResolve({filter: /^(\.\/ui|\.\.\/lib\/native|\.\.\/lib\/client|\.\/client|\.\/NativeModels|\.\/DownloadsPanel)$/}, a => ({path: a.path, namespace: 'stub'}));
  b.onLoad({filter: /.*/, namespace: 'stub'}, a => ({contents: virtual[a.path], loader: 'jsx', resolveDir: host}));
}};
function scan(verified) {
  const name = verified === 'mismatch' ? 'Balanced-abliterated.strata' : 'Balanced.strata';
  const model = {name, path: `C:\\models\\${name}`, bytes: 123, role: 'model', verified, pinned_name: 'Balanced.strata'};
  return {ok: true, path: 'C:\\models', kind: 'folder', folder: 'C:\\models', write_to: 'C:\\models', writes_nothing: true,
    files: [model], problems: [], choices: [], builds: [{family: 'qwen4-35b-a3b', model: 'Balanced', title: 'Balanced', state: 'complete',
      can_start: true, files: [model], missing: [], optional_missing: [], download_gb: 0, prepared: []}],
    use: {family: 'qwen4-35b-a3b', model: 'Balanced', gguf_dir: 'C:\\models', files: {model: model.path}}};
}

test('Start validates a mismatched model as custom, and keeps the official folder path', {skip}, async t => {
  const bundle = await build({stdin: {contents: `import React from 'react'; import {createRoot} from 'react-dom/client'; import {UseModelFiles} from './src/components/UseModelFiles.tsx'; createRoot(document.getElementById('root')).render(React.createElement(UseModelFiles,{initialPath:'C:\\\\models',onBack(){},onCustom(path){window.__custom.push(path)}}));`, resolveDir: host, loader: 'jsx'}, bundle: true, write: false, platform: 'browser', format: 'iife', plugins: [stubs]});
  const server = createServer((req, res) => {
    if (req.url === '/bundle.js') { res.setHeader('Content-Type', 'text/javascript'); res.end(bundle.outputFiles[0].contents); return; }
    const kind = req.url.includes('official') ? 'size' : 'mismatch';
    res.setHeader('Content-Type', 'text/html');
    res.end(`<div id="root"></div><script>window.__scan=${JSON.stringify(scan(kind))};window.__operations=[];window.__custom=[];</script><script src="/bundle.js"></script>`);
  });
  await new Promise(done => server.listen(0, '127.0.0.1', done));
  t.after(() => server.close());
  const browser = await chromium.launch({headless: true, executablePath: browserPath, args: ['--disable-background-networking']});
  t.after(() => browser.close());
  for (const kind of ['custom', 'official']) {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
    await page.route('**/*', route => route.request().url().startsWith('http://127.0.0.1:') ? route.continue() : route.abort());
    await page.goto(`http://127.0.0.1:${server.address().port}/${kind}`);
    await page.getByRole('button', {name: 'Start'}).click();
    await page.waitForFunction(() => window.__custom.length || window.__operations.length);
    const observed = await page.evaluate(() => ({custom: window.__custom, operations: window.__operations}));
    if (kind === 'custom') {
      assert.deepEqual(observed.custom, [scan('mismatch').files[0].path]);
      assert.equal(observed.operations.length, 0);
    } else {
      assert.equal(observed.custom.length, 0);
      assert.equal(observed.operations.length, 1);
      assert.equal(observed.operations[0].body.args.gguf_dir, 'C:\\models');
    }
    assert.deepEqual(errors, []);
    await page.close();
  }
});
