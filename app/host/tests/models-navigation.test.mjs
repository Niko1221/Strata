import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { build } from 'esbuild';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

const output = await build({
    stdin: {
        contents: `
            export * from './lib/model-search';
            export * from './components/ModelLibrary';
            export * from './components/ModelDiscover';
            export * from './components/VersionPicker';
        `,
        resolveDir: resolve(import.meta.dirname, '../src'),
    },
    bundle: true, write: false, platform: 'node', format: 'cjs', jsx: 'automatic',
    loader: { '.css': 'empty' }, external: ['react', 'react-dom', 'react/jsx-runtime'],
    plugins: [{ name: 'stub-store', setup(b) {
        b.onResolve({ filter: /\/store$/ }, () => ({ path: 'store', namespace: 'stub' }));
        b.onLoad({ filter: /.*/, namespace: 'stub' }, () => ({ contents: 'module.exports = {}' }));
    } }],
});
const mod = {exports: {}};
new Function('module', 'exports', 'require', output.outputFiles[0].text)(mod, mod.exports, createRequire(import.meta.url));
const { ModelLibrary, ModelDiscover, ManagedVersions, VersionPicker, familyKey, versionKey, libraryKey,
    modelTerms, matchesModel, duplicateCustomIds } = mod.exports;

const version = { id: 'm', sourceFamily: 'qwen4-35b-a3b', model: 'UD-Q4_K_M', download_gb: 16, fit_gb: 14 };
const family = { family: 'qwen4-35b-a3b', title: 'Qwen4-35B-A3B', sizes: [version] };
function render(component, native = {}, families = [family]) {
    return renderToStaticMarkup(React.createElement(component, {
        native: { available: true, catalog: {families}, installed: { models: [] }, instances: [], jobs: [], ...native },
        families, pending: '', onImport: () => {},
    }));
}

test('library, manager and discovery match typed quant names, display names and sources', () => {
    const saved = {model: 'm', display_name: 'Local pack'};
    const discover = familyKey(family) + ' ' + versionKey(version, 'Q4');
    const library = libraryKey({id: 'm', family, version, saved, instance: { label: 'Coding model' }}, 'Q4');
    for (const q of ['q4km', 'Q4_K_M', 'q4-k-m', 'qwen 4 q4 KM', 'Unsloth q4km', 'Ｑ４ＫＭ']) {
        for (const index of [discover, library]) assert.equal(matchesModel(index, modelTerms(q)), true, q);
    }
    assert.ok(matchesModel(library, modelTerms('coding local pack')));
    assert.ok(!matchesModel(discover, modelTerms('Q4_K_M IQ2')));
    assert.ok(matchesModel(versionKey({...version, model: 'SQ-20'}, ''), modelTerms('sq20')));
});

test('same-named imported builds keep distinct identities in lists, menus and actions', () => {
    const ids = ['custom-01', 'custom-02'];
    const models = ids.map(model => ({ model, display_name: 'My build', custom: true, ready: true }));
    const versions = ids.map(id => ({ ...version, id, displayName: 'My build', custom: true }));
    const families = [{...family, sizes: versions}];
    assert.deepEqual([...duplicateCustomIds(models)], ids);
    assert.deepEqual([...duplicateCustomIds(versions)], ids);
    for (const component of [ModelLibrary, ManagedVersions]) {
        const html = render(component, {installed:{models}}, families);
        for (const id of ids) assert.match(html, new RegExp('aria-label="[^"]+My build · ' + id + '"'));
    }
    const picker = renderToStaticMarkup(React.createElement(VersionPicker, {
        versions: versions.slice(1), selectedId: ids[1], duplicateIds: duplicateCustomIds(models), familyTitle: family.title,
    }));
    assert.match(picker, /aria-label="Model version · Qwen4-35B-A3B · My build · custom-02"/);
});

test('a known empty catalog offers an explicit retry and import, without sending people to empty Discover', () => {
    for (const component of [ModelLibrary, ModelDiscover]) {
        const html = render(component, {}, []);
        assert.match(html, /Retry/);
        assert.match(html, /Import model/);
        assert.doesNotMatch(html, /Browse models/);
        // NativeModels owns the single retry in the shared catalog error banner.
        assert.doesNotMatch(render(component, {catalog:{error:'Timeout',families:[]}}, []), /Retry|Browse models/);
    }
});

test('integrated Radeon graphics are eligible and share RAM, with no duplicated VRAM label', () => {
    for (const name of ['AMD Radeon 880M', 'AMD Radeon 890M']) {
        const hardware = { engine_vendor:'amd', ram_gb:16, gpus:[{index:0, vram_gb:16, vendor:'amd', name, usable:true}] };
        const discover = render(ModelDiscover, {hardware});
        assert.ok(discover.includes(name));
        assert.match(discover, /Shared memory/);
        assert.doesNotMatch(discover, /graphics memory|CPU only/i);
        assert.match(discover, /Download ·/);
        const running = render(ModelLibrary, {hardware,instances:[{id:'one',model:'m',status:'ready',gpus:[0]}]});
        assert.match(running, /Shared memory/);
    }
});

test('losing a GPU blocks local downloads and loads while a running instance still exposes Unload', () => {
    const native = {hardware:{ram_gb:128,gpus:[]}, installed:{models:[{model:'m',ready:true}]}};
    for (const component of [ModelLibrary, ModelDiscover]) {
        const html = render(component, native);
        assert.doesNotMatch(html, /Likely to fit|aria-label="Load |Download ·/);
        assert.match(html, component === ModelLibrary ? /Model settings/ : /GPU/);
        const running = render(component, {...native,instances:[{id:'one',model:'m',status:'ready',gpus:[0]}]});
        assert.match(running, /Unload/);
    }
});
