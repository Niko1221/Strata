import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { build } from 'esbuild';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';

const built = await build({ entryPoints: ['src/lib/first-chat-model.ts'], platform: 'node',
    format: 'esm', bundle: true, write: false, external: ['./catalog-*'] });
const bundle = 'data:text/javascript;base64,' + Buffer.from(built.outputFiles[0].text).toString('base64');
const { firstChatModels, captureChatOwner, chatModelWork, rememberChatJob, rememberChatDownload, moveChatJob } = await import(bundle);

const card = { index: 0, name: 'RTX 4090', vendor: 'nvidia', usable: true, vram_gb: 24 };
const size = { id: 'swift-iq2_xs', model: 'IQ2_XS', download_gb: 68, fit_gb: 42 };
const saved = { model: size.id, ready: true, context: 32768, config: 'saved.json' };
const other = { ...saved, model: 'iq2_xs' };
const state = (models = [], version = size) => ({
    available: true, installed: { models }, hardware: { ram_gb: 32, gpus: [card] }, jobs: [], instances: [],
    catalog: { families: [
        { family: 'qwen', sizes: [{ ...size, id: other.model }] },
        { family: 'swift', sizes: [version] }
    ], recommendation: { family: 'swift', model: size.model } }
});
const none = native => {
    const result = firstChatModels(native);
    assert.deepEqual(result.local, []);
    assert.equal(result.offer, null);
    assert.equal(result.action, null);
};

test('a fresh installation offers only the exact engine pick with a known size and fit', () => {
    const { offer, action } = firstChatModels(state());
    assert.equal(action, 'download');
    assert.equal(offer.id, size.id);
    assert.equal(offer.family.title, 'Qwen3.8-Flash-Next');
    assert.equal(offer.version.sourceFamily, 'swift');
    const native = state();
    none({ ...native, catalog: { ...native.catalog, recommendation: null } });
    none({ ...native, catalog: { ...native.catalog, error: 'Offline' } });
    for (const change of [{ installed: true }, { fit_gb: undefined }, { fit_gb: 68 }, { download_gb: NaN },
        { needsNewerEngine: true }, { offered: false }, { ling32: { feasible: false } },
        { gpu_vendor: 'amd' }, { qwen4: { mode: 'short' } }, { nemochonk: { shipped: false } }]) {
        none(state([], { ...size, ...change }));
    }
});

test('local choices take priority, with the exact installed pick first and saved settings intact', () => {
    const { local, action, offer } = firstChatModels(state([other, saved]));
    assert.deepEqual(local.map(entry => entry.saved), [saved, other]);
    assert.equal(action, null);
    assert.equal(offer, null);
    assert.equal(firstChatModels(state([other])).local[0].id, other.model);
    assert.equal(firstChatModels({ ...state([saved]), catalog: null }).local[0].saved, saved);
    const custom = { ...saved, model: 'swift-custom-demo', custom: true, base_model: size.model, base_family: 'swift' };
    assert.equal(firstChatModels(state([custom])).local[0].id, custom.model);
});

test('partial files and incomplete saves can be reviewed and never launch a direct load', () => {
    for (const [native, expected] of [
        [state([], { ...size, files_on_disk: true, remaining_download_gb: 8 }), 'resume'],
        [state([], { ...size, files_on_disk: true, remaining_download_gb: 0 }), 'prepare'],
        [state([{ ...saved, missing_files: ['shard'] }]), 'repair'],
        [state([{ ...saved, settings_epoch: { refresh: true } }]), 'prepare'],
        [state([{ ...saved, move: { ok: true } }]), 'convert'],
    ]) {
        const { local, action, offer } = firstChatModels(native);
        assert.deepEqual(local, []);
        assert.equal(action, expected);
        assert.equal(offer.id, size.id);
    }
    none(state([{ ...saved, retired: {} }]));
    none(state([{ ...saved, gpu: 42 }]));
    none(state([{ ...saved, gpuNone: true }]));
});

test('a usable integrated GPU counts, and its shared memory counts once', () => {
    for (const name of ['Radeon 880M', 'Radeon 890M']) {
        const gpus = [{ ...card, name, vendor: 'amd', vram_gb: 32 }];
        const hardware = { ram_gb: 32, gpus };
        none({ ...state(), hardware });
        assert.equal(firstChatModels({ ...state(), hardware: { ...hardware, ram_gb: 48 } }).action, 'download');
        assert.equal(firstChatModels({ ...state([saved]), hardware }).local[0].id, saved.model);
    }
    for (const gpus of [[], [{ ...card, vendor: 'cpu' }], [{ ...card, usable: false }]]) {
        const native = { ...state([saved]), hardware: { ram_gb: 96, gpus } };
        none(native);
        assert.match(firstChatModels(native).reason, /GPU/);
    }
});

test('no actionable choice during detection, a failed read, a pending operation or an existing launch', () => {
    none(null);
    for (const change of [{ available: false }, { checking: true }, { error: 'stale' }, { installed: null },
        { hardware: null }, { engine: { usable: false } }, { instances: [{ status: 'loading' }] },
        { instances: [{ status: 'ready' }] }, { jobs: [{ state: 'running' }] }]) {
        none({ ...state([saved]), ...change });
        none({ ...state(), ...change });
    }
    assert.equal(firstChatModels({ ...state([saved]), instances: [{ status: 'error' }] }).local[0].id, saved.model);
});

test('blocked Windows Intel pick is never substituted, a supported pack has its own identity and needs explicit review', () => {
    const native = state();
    native.hardware = {ram_gb:24,engine_vendor:'intel',gpus:[{index:0,vendor:'intel',usable:true,name:'Intel Arc Pro B70',vram_gb:32}]};
    native.catalog.recommendation = {family:'qwen', model:'IQ3_XXS'};
    native.catalog.families[0].sizes.push({id:'iq3_xxs', model:'IQ3_XXS', fit_gb:47, download_gb:75.8, offered:false});
    native.catalog.families[1].sizes[0] = {...size, offered:false};
    const result = firstChatModels(native);
    assert.equal(result.offer, null);
    assert.equal(result.action, null);
    assert.equal(result.alternative.id, 'iq2_xs');
    assert.equal(result.alternative.version.sourceFamily, 'qwen');
    assert.match(result.reason, /unavailable/);
    native.engine = {usable:false};
    assert.equal(firstChatModels(native).alternative, null);
});

test('an oversized Strix Point suggestion does not spend shared memory twice, even if the engine does', () => {
    const hardware = {ram_gb:24,gpus:[{index:0,vendor:'amd',name:'Radeon 890M',vram_gb:12.5,dedicated_gb:.5,usable:true}]};
    const families = [
        {family:'coder',sizes:[{id:'coder-iq1_m',model:'IQ1_M',download_gb:58.4,fit_gb:29.6}]},
        {family:'inkling-2-mini',sizes:[{id:'inkling-sq-10',model:'SQ-10',download_gb:12,fit_gb:11,inkling:{mode:'ram_vram_zero_ssd'}}]},
    ];
    const native = {...state(),hardware,catalog:{families,recommendation:{family:'coder',model:'IQ1_M'}}};
    const result = firstChatModels(native);
    assert.equal(result.offer, null);
    assert.equal(result.action, null);
    assert.match(result.reason, /memory/);
    assert.equal(result.alternative.id,'inkling-sq-10');
    assert.equal(firstChatModels({...native,engine:{usable:false,shapes:[{shape:'inkling2',usable:true}]}}).alternative.id,'inkling-sq-10');
    families[1].sizes[0].inkling.mode = 'cross_tier_ssd';
    assert.equal(firstChatModels(native).alternative, null);
});

test('a chat preference wins only among compatible, installed versions', () => {
    const both = state([saved, other]);
    assert.equal(firstChatModels(both, other.model).local[0].id, other.model);
    for (const patch of [{ retired: {} }, { missing_files: ['model'] }, { gpu: 15 }, { settings_epoch: {refresh: true} }]) {
        const { local, action } = firstChatModels(state([saved, { ...other, ...patch }]), other.model);
        assert.deepEqual(local.map(v => v.id), [saved.model]);
        assert.equal(action, null);
    }
});

test('free space, version identity, cache and expert spill constrain suggested transfers', () => {
    const insufficient = { ...state(), downloadFreeBytes: 67e9 };
    const blocked = firstChatModels(insufficient);
    assert.equal(blocked.offer, null);
    assert.equal(blocked.alternative, null);
    assert.equal(blocked.storage.id, size.id);
    const rest = { ...size, files_on_disk: true, remaining_download_gb: 3 };
    assert.equal(firstChatModels({ ...state([], rest), downloadFreeBytes: 3e9 }).action, 'resume');
    assert.equal(firstChatModels({ ...state([], rest), downloadFreeBytes: 2e9 }).storage.id, size.id);
    assert.equal(firstChatModels({ ...insufficient, installed: { models: [saved] }, downloadFreeBytes: 0 }).local[0].id, saved.model);
    const duplicated = state();
    duplicated.catalog.families[1].sizes.push({ ...size, id: 'other-build' });
    none(duplicated);
    const spilling = state([], { ...size, experts_gb: 41 });
    spilling.catalog.families.shift();
    // The total weight estimate fits the raw total, but this context plus
    // expert allocation would force SSD reads. Do not promote it in Chat.
    none(spilling);
    assert.equal(firstChatModels({ ...spilling, hardware: { ram_gb: 96, gpus: [card] } }).action, 'download');
});

test('an unrelated paused transfer, failed transfer or native install is never claimed', () => {
    const job = { id: 'external', state: 'running', kind: 'install', family: 'swift', model: size.model };
    const native = { ...state(), jobs: [job] };
    const items = ['paused', 'running', 'queued', 'failed'].map(state => ({ id: state, title: size.model, state }));
    assert.deepEqual(chatModelWork('draft-new', native, items), {});
    assert.deepEqual(chatModelWork('draft-new', native, items, size.id), {});
});

test('an owned job stays bound to its chat, ID, family and destination across reload and draft promotion', async t => {
    const old = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
    const storage = new Map();
    Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: {
        getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value),
    } });
    t.after(() => { if (old) Object.defineProperty(globalThis, 'localStorage', old); else delete globalThis.localStorage; });
    const job = { id: 'right', kind: 'install', family: 'swift', model: size.model, state: 'running', startedAt: '2026-01-02' };
    const native = state(), entry = firstChatModels(native).offer;
    rememberChatJob('new.A', job, entry, '/a');
    native.jobs = [{...job, id: 'wrong'}, job];
    assert.deepEqual(chatModelWork('new.B', native, []), {});
    assert.equal(chatModelWork('new.A', native, []).job, job);
    moveChatJob('new.A', 'id-A');
    assert.deepEqual(chatModelWork('new.A', native, []), {});
    const restored = await import(bundle + '#reload');
    assert.equal(restored.chatModelWork('id-A', native, []).job, job);
    for (const state of ['error','cancelled']) {
        const stopped = { ...job, state, summary: 'Interrupted operation' };
        assert.deepEqual(restored.chatModelWork('id-A', { ...native, jobs:[stopped] }, []),
            { job:stopped, modelId:size.id, folder:'/a' });
    }
    assert.deepEqual(chatModelWork('id-A', native, [], other.model), {});
    for (const patch of [{ model: 'IQ3_S' }, { family: 'qwen' }, { kind: 'load' }, { startedAt: '2026-01-01' },
        { result: {install: {run_id: other.model}} }, {result: {install: {data_folder: '/b'}}}]) {
        assert.deepEqual(chatModelWork('id-A', { ...native, jobs: [{ ...job, ...patch }] }, []), {});
    }
    // The host prunes its history. A remembered ID alone never licenses an action.
    assert.deepEqual(chatModelWork('id-A', state(), []), { modelId: size.id });
});

test('a failed download retries from the picked folder before setup creates its Strata subfolder', async t => {
    const f = nativeFixture({ statfsImpl: () => ({ bsize:1e9, bavail:100, blocks:250 }) });
    t.after(f.cleanup);
    const picked = join(f.repo, 'New SSD');
    mkdirSync(picked);
    const args = { family:'qwen', model:'Q2_0', chatDownload:true, data_dir:picked };
    const { review } = await f.control.plan(args);
    assert.equal(review.directory, join(picked, 'Strata'));
    const entry = { id:'q2_0', version:{sourceFamily:args.family, model:args.model} };
    const job = {id:'failed-install', kind:'install', state:'error', model:args.model, family:args.family};
    rememberChatJob('draft-retry', job, entry, review.directory, picked);
    for (const data_folder of [undefined, review.directory, picked]) {
        const stopped = { ...job, result:{install:{data_folder}} };
        const work = chatModelWork('draft-retry', {jobs:[stopped]}, []);
        if (data_folder === picked) {
            assert.deepEqual(work, {}, 'only the normalized destination identifies this job');
            continue;
        }
        assert.equal(work.folder, picked);
        const retry = await f.control.plan({...args, data_dir:work.folder});
        assert.equal(retry.review.directory, review.directory);
        assert.equal(existsSync(review.directory), false);
    }
});

test('assigning a draft a chat ID before a slow POST returns cannot leak work to the next draft', () => {
    const entry = firstChatModels(state()).offer;
    const job = {id:'post-1', kind:'install', state:'running', family:'swift', model:size.model};
    const owner = captureChatOwner('new.pending');
    moveChatJob('new.pending', 'chat-after-attachment');
    const next = captureChatOwner('new.pending');
    rememberChatJob(owner(), job, entry, '/new');
    const native = { ...state(), jobs:[job] };
    assert.equal(chatModelWork('chat-after-attachment', native, []).job, job);
    assert.deepEqual(chatModelWork(next(), native, []), {});
});

test('missing-file recovery uses the queue item returned to this chat and its exact file targets', () => {
    const entry = firstChatModels(state()).offer;
    const item = { id:'same', state:'paused', files:[{to:'/a/file.gguf'}], title:'Same name' };
    const unrelated = {...item, id:'other'};
    rememberChatDownload('draft-A', item, entry, '/a');
    const native = { ...state(), jobs: [{ id:'same', kind:'install', state:'running' }] };
    assert.deepEqual(chatModelWork('draft-B', native, [item]), {});
    assert.deepEqual(chatModelWork('draft-A', native, [unrelated, item]), { queued:item, modelId:size.id });
    for (const candidates of [[unrelated], [item,item], [{...item, files:[{to:'/b/file.gguf'}]}],
        [{...item, state:'done'}], [{...item, state:'cancelled'}]]) {
        assert.deepEqual(chatModelWork('draft-A', native, candidates), {});
    }
});

test('a Chat load cannot displace a model started by another window before submission', async t => {
    const f = nativeFixture();
    t.after(f.cleanup);
    await f.control.refresh(true);
    const run = async args => finishJob(f.control, (await f.control.operation('load', args)).id);
    const first = await run({model:'iq3_s', multiple:false, confirmedUnloads:[]});
    assert.equal(first.state, 'done');
    const active = f.control.state().instances[0];
    const changed = await run({model:'iq2_xs', multiple:false, confirmedUnloads:[]});
    assert.equal(changed.state, 'error');
    assert.match(changed.error, /running models changed/);
    assert.deepEqual(f.control.state().instances.map(i => i.id), [active.id]);
});
