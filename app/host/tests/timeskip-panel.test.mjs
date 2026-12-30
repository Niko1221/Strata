/** The Time-skip panel of a run with two versions: it asks the host what is in the folder, and says which files are not the original ones. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { createRequire } from 'node:module';
import { build } from 'esbuild';

const root = resolve(import.meta.dirname, '..'), require = createRequire(resolve(root, 'package.json')), React = require('react'), { renderToStaticMarkup } = require('react-dom/server');
const effects = [], asked = []; let menuOpen = false;
globalThis.window ??= globalThis; globalThis.localStorage ??= { getItem: () => null, setItem: () => {} };
const virtual = {
  '../lib/store': `exports.timeSkipHalfLine=h=>'NOT BACK: '+h.files.join()+' IN '+h.folder;exports.plainTimeSkipError=x=>x;exports.TS_GONE='IT IS GONE';for(const n of ['keepForkVersion','readForkVersion','replayTimeSkip','setTimeSkipResult','stopTimeSkip'])exports[n]=(...a)=>globalThis.__asked.push([n,...a]);`,
  './ui': `const R=require('react');exports.Btn=({children,disabled})=>R.createElement('button',{disabled},children);exports.Icon=()=>null;exports.Dialog=()=>null;`,
  './TimeSkipWorking': 'exports.TimeSkipWorking=()=>null;', './TimeSkipCompare': 'exports.TimeSkipCompare=()=>null;', './FloatingMenu': 'exports.FloatingMenu=p=>p.children;',
};
globalThis.__asked = asked;
const out = await build({ entryPoints: [resolve(root, 'src/components/TimeSkipPanel.tsx')], bundle: true, write: false, platform: 'node', format: 'cjs', jsx: 'automatic', external: ['react', 'react/jsx-runtime'], loader: { '.json': 'json', '.css': 'empty' },
  plugins: [{ name: 'stubs', setup(b) {
    b.onResolve({ filter: /^(\.\/(ui|TimeSkipWorking|TimeSkipCompare|FloatingMenu)|\.\.\/lib\/store)$/ }, a => ({ path: a.path, namespace: 'stub' }));
    b.onLoad({ filter: /.*/, namespace: 'stub' }, a => ({ contents: virtual[a.path], loader: 'js' }));
  } }] });
const mod = { exports: {} };
new Function('module', 'exports', 'require', out.outputFiles[0].text)(mod, mod.exports, name => name === 'react' ? { ...React, useEffect: fn => effects.push(fn), useState: first => React.useState(menuOpen && first === false ? true : first) } : require(name));
/** The words of the panel, after its effects ran (those that need a browser fail here). */
function show(run, job = {}) {
  effects.length = asked.length = 0;
  const html = renderToStaticMarkup(React.createElement(mod.exports.TimeSkipPanel, { sessionId: 's1', inline: true, expanded: false, onCompare() {}, onClose() {}, onPreview() {},
    run: { id: 'r1', prompt: 'x', startedAt: 1, completedAt: 2, job: { id: 'job1', phase: 'completed', attempts: [], checkpoints: [], a: { state: 'done' }, b: { state: 'done' }, files: [{ path: 'a.md', status: 'changed' }], ...job }, ...run } }));
  for (const fn of effects) try { fn()?.(); } catch { /* no browser */ }
  return html;
}

test('the panel asks the host which version is in the folder, for a finished run with two versions only', () => {
  show(); assert.deepEqual(asked, [['readForkVersion', 's1', 'r1']]);
  show({ completedAt: undefined }, { phase: 'generating' }); assert.deepEqual(asked, []);
  show({}, { a: undefined, b: undefined }); assert.deepEqual(asked, []);
});

test('the panel names the files that are not the original ones and offers to put them back', () => {
  const html = show({ half: { files: ['f9.md'], folder: 'C:/x/rollback' } });
  assert.match(html, /NOT BACK: f9\.md IN C:\/x\/rollback/); assert.match(html, /<button>Put the original back<\/button>/); assert.doesNotMatch(html, /Your files are unchanged|is in your files/);
  assert.match(show(), /Your files are unchanged/); assert.doesNotMatch(show(), /Put the original back/);
  assert.match(show({ retainedVersion: 'updated' }), /Version B is in your files\./);
});

test('a run that the host does not know any more says so and has no buttons', () => {
  for (const [retainedVersion, words] of [['updated', /Version B is in your files\.[^]*IT IS GONE/], [undefined, /IT IS GONE/]]) { const html = show({ gone: true, retainedVersion }); assert.match(html, words); assert.equal(html.split('IT IS GONE').length, 2); assert.doesNotMatch(html, /Keep A|Keep B|Put the original back|Your files are unchanged/); }
});

test('the menu puts the original back in the half state and when a version is kept, else not', t => {
  menuOpen = true; t.after(() => { menuOpen = false; });
  const entry = (run, job) => /<button role="menuitem"[^>]*>Put the original back<\/button>/.exec(show(run, job))[0];
  assert.doesNotMatch(entry({ half: { files: ['f9.md'], folder: 'C:/x' } }), /disabled/); assert.doesNotMatch(entry({ retainedVersion: 'updated' }), /disabled/);
  assert.match(entry(), /disabled/); assert.match(entry({ retainedVersion: 'updated', gone: true }), /disabled/);
});
