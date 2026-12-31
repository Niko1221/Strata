// #6048: retired models still occupy space. Keep the host's line, size and confirmation.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { build } from 'esbuild';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

const output = await build({
    entryPoints: [resolve(import.meta.dirname, '../src/components/SettingsStorage.tsx')],
    bundle: true, write: false, platform: 'node', format: 'cjs', jsx: 'automatic',
    loader: { '.css': 'empty' }, external: ['react', 'react-dom', 'react/jsx-runtime'],
    plugins: [{ name: 'stub-storage', setup(b) {
        b.onResolve({ filter: /\/(store|native|files)$/ }, args => ({ path: args.path.split('/').pop(), namespace: 'stub' }));
        b.onLoad({ filter: /.*/, namespace: 'stub' }, () => ({ contents:
            'module.exports = { useStore: fn => fn(fixture), useLifecycle: () => ({allowed:true}), useNative: () => fixture.native, installedListPending: () => false, useDownloads: () => ({items:[]}), isActive: () => false };'
        }));
    } }],
});
const mod = {exports: {}}, fixture = {};
new Function('module', 'exports', 'require', 'fixture', output.outputFiles[0].text)(mod, mod.exports, createRequire(import.meta.url), fixture);
function render(models, extra = {}) {
    fixture.native = { available: true, installed: { models }, instances: [], jobs: [], ...extra };
    return renderToStaticMarkup(React.createElement(mod.exports.SettingsStorage));
}
const retired = { model: 'deepseek', model_name: 'DeepSeek', diskGb: 138, retired: {line: 'Older files in /home/my-models'} };

test('a retired-only inventory shows Control’s line and Delete files, and never invents a size', () => {
    const html = render([retired]);
    assert.match(html, /Older files in \/home\/my-models/);
    assert.match(html, /138 GB/);
    assert.match(html, /aria-label="Delete files… DeepSeek"/);
    assert.doesNotMatch(html, /No downloaded models/);
    assert.doesNotMatch(render([{...retired, diskGb: undefined}]), /0\.0 GB|138 GB/);
});

test('only one row per model, and a local build has a distinct removal label', () => {
    const custom = {model:'mine', custom:true, display_name:'Personal build', ready:true, diskGb:3.2};
    const normal = {model:'q2_0', model_name:'Q2_0', ready:true, diskGb:5};
    const html = render([retired, custom, normal, {model:'missing', diskGb:0, ready:false}],
        {catalog: {families:[{family:'qwen', title:'Qwen3.8-Flash-Next', sizes:[{id:'q2_0', model:'Q2_0'}]}]}});
    assert.equal(html.match(/<li class="storage-model"/g)?.length, 3);
    assert.match(html, /Remove from library… Personal build/);
    assert.match(html, /Delete files… Qwen3.8-Flash-Next · Q2_0/);
    assert.doesNotMatch(html, /Delete files… Personal build/);
});

test('shared files are counted once and stale native rows cannot delete', () => {
    const model = {model:'my-model',ready:true,model_name:'Example',diskGb:6,removableGb:0,sharedBytes:6e9};
    const html = render([model], {installed:{models:[model], usage:{total_gb:6,shared_bytes:6e9}}});
    assert.match(html, /Shared files/);
    assert.match(html, /Remove from library… Example/);
    assert.doesNotMatch(html, /12 GB/);
    assert.match(render([retired], {error:'Connection lost'}), /aria-label="Delete files… DeepSeek"[^>]+disabled/);
});

test('matching display names remain distinguishable in the accessible action and file location', () => {
    const build = {custom:true, display_name:'Personal build', ready:true, diskGb:3.2};
    const html = render([{...build, model:'mine-a', dataFolder:'/models/a'}, {...build, model:'mine-b', dataFolder:'/models/b'}]);
    for (const suffix of ['a','b']) {
        assert.ok(html.includes('aria-label="Remove from library… Personal build · mine-' + suffix + '"'));
        assert.ok(html.includes('<code>/models/' + suffix + '</code>'));
    }
});
