import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { build } from 'esbuild';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

const output = await build({
    entryPoints: [resolve(import.meta.dirname, '../src/components/ModelLibrary.tsx')],
    bundle: true, write: false, platform: 'node', format: 'cjs', jsx: 'automatic',
    loader: { '.css': 'empty' }, external: ['react', 'react-dom', 'react/jsx-runtime'],
    plugins: [{ name: 'stub-store', setup(b) {
        b.onResolve({ filter: /\/store$/ }, () => ({ path: 'store', namespace: 'stub' }));
        b.onLoad({ filter: /.*/, namespace: 'stub' }, () => ({ contents: 'module.exports = {}' }));
    } }],
});
const mod = {exports: {}};
new Function('module', 'exports', 'require', output.outputFiles[0].text)(mod, mod.exports, createRequire(import.meta.url));
function render(native, props = {}) {
    return renderToStaticMarkup(React.createElement(mod.exports.ModelLibrary, {
        native: { available: true, installed: { models: [] }, instances: [], jobs: [], ...native },
        families: [], pending: '', onImport: () => {}, ...props,
    }));
}
const installed = count => ({ models: Array.from({length: count}, (_, i) => ({
    model: 'model-' + i, model_name: 'Model ' + i, ready: true,
})) });

test('only a confirmed, idle empty inventory offers Browse and Import', () => {
    const html = render({});
    assert.match(html, /No models downloaded yet/);
    assert.match(html, /Browse models/);
    assert.match(html, /Import model/);
    for (const native of [{checking: true}, {installed: null}, {available: false}, {error: 'Offline'}, {jobs:[{state:'running'}]}])
        assert.doesNotMatch(render(native), /No models downloaded yet|Browse models/);
});

test('the library search is reserved for larger inventories and the initial batch is bounded', () => {
    assert.doesNotMatch(render({installed: installed(7)}), /type="search"/);
    assert.match(render({installed: installed(8)}), /type="search"/);
    const html = render({installed: installed(200)});
    assert.equal(html.match(/data-model=/g)?.length, 24);
    assert.match(html, /200 \/ 200/);
    assert.match(html, /Show 24 more/);
    assert.match(render({installed: installed(25)}), /Show 1 more/);
});

test('a submitted load stays visible during its host job and prevents a second submission', () => {
    const models = installed(2);
    for (const html of [
        render({installed: models}, {pending:'model-1'}),
        render({installed: models, jobs:[{state:'running', kind:'load', model:'model-1'}]}),
    ]) {
        assert.match(html, /aria-busy="true"[^>]+aria-label="Loading… · Model 1/);
        assert.match(html, /aria-label="Load Model 0 [^"]+"[^>]*disabled/);
    }
});

test('default and unload feedback identify the targeted instance when two copies run', () => {
    const instances = ['first','second'].map(id => ({id, model:'model-0', label:'One', status:'ready', gpus:[]}));
    for (const [action, message] of [['default','Working…'], ['unload','Unloading…']]) {
        const html = render({instances, defaultId:'first'}, {pending:action+':second'});
        assert.equal(html.match(/aria-busy="true"/g)?.length, 1);
        assert.match(html.split('</li>')[1], new RegExp(message));
    }
});

test('a model whose engine is held says so, and not that it reconnects', () => {
    const held = { id: 'one', model: 'model-0', label: 'One', status: 'ready', phase: 'unavailable', gpus: [], error: 'The engine stopped 3 times in 10 minutes. CUDA error: out of memory' };
    assert.match(render({instances: [{...held, held: true}]}), /The engine stopped several times, so it is not started again for now\./);
    assert.doesNotMatch(render({instances: [{...held, held: true}]}), /reconnect/);
    assert.match(render({instances: [held]}), /Waiting for the local model to reconnect/);
});

test('a running model names what it lacks: pictures, and choices that could not be saved', () => {
    const one = { id: 'one', model: 'model-0', label: 'One', status: 'ready', phase: 'idle', gpus: [], picturesNote: 'No pictures.', unsavedNote: 'Not saved.' };
    assert.match(render({instances: [one]}), /<span class="library-detail">No pictures\.<\/span><span class="library-detail">Not saved\.<\/span>/);
    assert.doesNotMatch(render({instances: [{...one, picturesNote: undefined, unsavedNote: undefined}]}), /undefined|No pictures|Not saved/);
});
