import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';

const compiled = await build({ entryPoints: ['src/lib/discover-actions.ts'], platform: 'node', format: 'esm', bundle: true, write: false });
const { discoverAction, downloadRequest, transferGb, plannedGb, planMatches, planFolder, planStorage } =
    await import('data:text/javascript;base64,' + Buffer.from(compiled.outputFiles[0].text).toString('base64'));

const swift = { id: 'swift-iq2_xs', sourceFamily: 'swift', model: 'IQ2_XS', download_gb: 68, images: true };
const source = v => ({ family: v.sourceFamily, title: 'Qwen3.8-Flash-Next', images: v.images, sizes: [v] });
const native = {
    available: true,
    installed: { models: [{ model: 'iq2_xs', ready: true }] },
    catalog: {
        contexts: [32768, 131072, 262144],
        families: [{ family: 'qwen', sizes: [{ id: 'iq2_xs', model: 'IQ2_XS' }] }, source(swift)],
    },
};

test('Discover uses the exact source even when the same quant is installed from another family', () => {
    assert.equal(discoverAction({ id: swift.id, version: swift }, native), 'download');
    assert.deepEqual(downloadRequest(native, swift), {
        family: 'swift', model: 'IQ2_XS', context: 131072, vision: 'yes',
        kv: 'int8', low_ram: 'auto', multiple: false, loadAfter: false,
    });
    for (const change of [{ sourceFamily: 'qwen' }, { id: 'unknown' }, { model: 'IQ3_S' }, { custom: true }]) {
        assert.equal(downloadRequest(native, { ...swift, ...change }), null);
    }
});

test('a Qwen4 download uses the selected build’s offered context and cache defaults', () => {
    const version = { id: 'qwen4-35b-a3b-compact', sourceFamily: 'qwen4-35b-a3b', model: 'Compact',
        images: false, qwen4: { contexts: [32768, 65536], kv: 'k8v4', kv_choices: ['k8v4', 'q4_0'] } };
    const request = downloadRequest({ ...native, catalog: { ...native.catalog, families: [source(version)] } }, version);
    assert.equal(request.context, 65536);
    assert.equal(request.kv, 'k8v4');
    assert.equal(request.vision, 'no');
    assert.equal(request.loadAfter, false);
});

test('Glimmer and DeepSeek downloads respect the version context and use the matching family', () => {
    for (const [family, fit, kv] of [['glimmer', 'glimmer', 'auto'], ['deepseek41', 'dsv41', 'int8']]) {
        const version = { id: family + '-gsq-rco-iq2_xxs', sourceFamily: family, model: 'GSQ-RCO-IQ2_XXS',
            images: true, [fit]: { contexts: [32768, 65536], feasible: true } };
        const state = { ...native, catalog: { ...native.catalog, families: [source(version)] } };
        const request = downloadRequest(state, version);
        assert.equal(request.family, family);
        assert.equal(request.kv, kv);
        assert.equal(request.context, 65536);
        assert.equal(request.vision, 'yes');
        version[fit].shipped = false;
        assert.equal(downloadRequest(state, version), null);
    }
});

test('partial files resume with only the transfer remaining, saved and running versions use their own actions', () => {
    const partial = { ...swift, files_on_disk: true, remaining_download_gb: 2.5 };
    const entry = { id: swift.id, version: partial };
    assert.equal(transferGb(swift), 68);
    assert.equal(transferGb(partial), 2.5);
    assert.equal(discoverAction(entry, native), 'resume');
    assert.equal(downloadRequest(native, partial).loadAfter, false);
    const complete = { ...partial, remaining_download_gb: 0 };
    assert.equal(transferGb(complete), null);
    assert.equal(discoverAction({ ...entry, version: complete }, native), 'prepare');
    const saved = { model: swift.id, ready: true };
    assert.equal(discoverAction({ ...entry, saved }, native), 'load');
    assert.equal(discoverAction({ ...entry, saved, instance: { id: 'one', model: swift.id } }, native), 'unload');
    assert.equal(discoverAction({ ...entry, version: swift, saved: { ...saved, missing_files: ['shard'] } }, native), 'repair');
    for (const ready of [true, false]) {
        assert.equal(downloadRequest({ ...native, installed: { models: [{ ...saved, ready }] } }, partial), null);
    }
});

test('no download can start with an unavailable version or missing inventory', () => {
    for (const change of [{ checking: true }, { available: false }, { installed: null }, { catalog: null },
        { catalog: { families: [{ ...source(swift), available: false }] } }]) {
        assert.equal(downloadRequest({ ...native, ...change }, swift), null);
    }
    for (const change of [{ offered: false }, { needsNewerEngine: true }, { engine_has_program: false }]) {
        const version = { ...swift, ...change, files_on_disk: true, remaining_download_gb: 1 };
        assert.equal(downloadRequest(native, version), null);
        assert.equal(discoverAction({ id: version.id, version }, native), 'unsupported');
    }
});

test('the download plan uses bytes left before the full pack and counts only a required draft', () => {
    const plan = { download_left_gb: 3.5, download_gb: 68 };
    const drafting = { needed: true, gb: 1.25 };
    assert.equal(plannedGb({ plan, drafting }, 70), 4.75);
    assert.equal(plannedGb({ plan, drafting: { ...drafting, needed: false } }, 70), 3.5);
    assert.equal(plannedGb({ plan: { ...plan, files_complete: true }, drafting }, 70), 1.25);
    for (const files_complete of ['false', 'true', 1, {}]) {
        assert.equal(plannedGb({ plan: { ...plan, files_complete }, drafting }, null), 4.75);
        assert.equal(plannedGb({ plan: { files_complete } }, null), null);
    }
    assert.equal(plannedGb({ plan: { ...plan, download_left_gb: 0 } }, 70), 0);
    assert.equal(plannedGb({ plan: { download_gb: 68 } }, 70), 68);
    assert.equal(plannedGb({ plan: { download_left_gb: -1 } }, 70), 70);
    assert.equal(plannedGb({ plan: {} }, null), null);
});

test('Run settings, Chat and Discover share one remaining amount, including extra transfers and unknown files', () => {
    const remaining = (plan, gb) => plannedGb({plan, drafting:{needed:gb > 0, gb}}, null);
    assert.equal(remaining({files_complete:true,download_gb:82},0),0);
    assert.equal(remaining({download_left_gb:2.1},0),2.1);
    assert.equal(remaining({download_left_gb:3},1),4);
    assert.equal(remaining({files_complete:true},0.89),0.89);
    assert.equal(remaining({download_left_gb:0.87},0),0.87);
    assert.equal(remaining({},0),null);
});

test('Qwen4 uses the selected files over the legacy presence probe, with no second PLE charge', () => {
    const plan = { family:'qwen4-35b-a3b', model:'Balanced', download_gb:47.9, download_left_gb:37.3,
        install_names:['Balanced.strata', 'Qwen4-35B-A3B-PLE-Q8_0.gguf', 'Vision.strata', 'MTP.strata'] };
    for (const files_complete of [true,false,null]) {
        assert.equal(plannedGb({plan:{...plan,files_complete}},null),47.9);
    }
    assert.equal(planStorage({plan},47.9).ple,'Q8');
    const gguf = {...plan,model:'GSQ-RCO-Q4_K_S',install_names:null,ple:'bf16',download_gb:19.2};
    assert.equal(plannedGb({plan:gguf},null),19.2);
    assert.equal(plannedGb({plan:{...gguf,download_gb:0}},null),0);
    assert.equal(plannedGb({plan:{...gguf,download_gb:undefined}},37.3),null);
    for (const install_names of [[],[null],['  '],['a','a'],['../malformed'],'bad']) {
        assert.equal(plannedGb({plan:{...plan,install_names}},null),null);
    }
});

test('preflight accounts for staging space and the extra drafter once, on the right volume', () => {
    const plan = {data_folder:'/other',disk_needed_gb:56,download_left_gb:47.9};
    const drafting = {needed:true,gb:2};
    const storage = (delta, review) => planStorage({plan:{...plan,...delta},drafting,review},49.9,'/default',200e9);
    assert.match(storage({}).issue,/free space/);
    assert.equal(storage({disk_free_gb:57}).short,1);
    assert.equal(storage({disk_required_gb:58,disk_free_gb:57}).short,3);
    assert.equal(storage({disk_required_gb:54,disk_free_gb:57}).required,58);
    assert.equal(storage({disk_free_gb:58}).issue,'');
    assert.equal(storage({disk_short:'No space',disk_free_gb:200}).issue,'No space');
    assert.equal(storage({disk_free_gb:200},{key:'new',freeBytes:40e9}).short,18);
    assert.equal(storage({data_folder:'/default'}).free,200);
    assert.match(storage({data_folder:'/default',model_folder:'/redirected'}).issue,/free space/);
    assert.equal(storage({}, {key:'new',directory:'/old library',freeBytes:100e9}).redirected,true);
    assert.equal(storage({}, {key:'new',directory:'/other',freeBytes:100e9}).redirected,false);
    assert.match(storage({data_folder:'/default'},{key:'new',freeBytes:null}).issue,/free space/);
    assert.ok(storage({disk_free_gb:100,disk_needed_gb:-1}).issue);
    assert.equal(planFolder({model_folder:'/x\n/y'}),undefined);
});

test('equal-size substitutions and folder or table changes need fresh approval while ordinary free-space fluctuations do not', () => {
    const plan = {family:'qwen4-35b-a3b',data_folder:'/models',install_names:['one'],disk_needed_gb:58,disk_free_gb:100};
    const key = (delta,reviewKey='same') => planStorage({plan:{...plan,...delta},review:{key:reviewKey}},47.9).key;
    for (const delta of [{install_names:['two']},{data_folder:'/new'},{ple:'bf16'},{context:32768},
        {disk_needed_gb:59},{qwen4_backend:'hip'}]) assert.notEqual(key(delta),key({}));
    assert.notEqual(key({},'changed'),key({}));
    assert.equal(key({disk_free_gb:99}),key({}));
});

test('a background download leaves all instances alone even when the roster changes and a chat starts', async () => {
    const f = nativeFixture();
    try {
        f.catalog.families.push(source(swift));
        await f.control.refresh(true);
        const run = async (kind, args) => finishJob(f.control, (await f.control.operation(kind, args)).id);
        const ids = () => f.control.state().instances.map(i => i.id);
        const starts = () => f.rpcCalls.filter(c => c.name === 'strata_install' && c.arguments.confirm === true);
        const first = await run('load', { model: 'iq2_xs', gpus: [0] });
        assert.equal(first.state, 'done', first.error);
        const args = downloadRequest(f.control.state(), swift);
        assert.equal(args.loadAfter, false);
        const confirmedAtPlan = ids();
        await f.control.plan(args);
        assert.deepEqual(ids(), confirmedAtPlan);
        // Another window loads a second model after the plan was displayed.
        const second = await run('load', { model: 'iq3_s', gpus: [1], multiple: true });
        assert.equal(second.state, 'done', second.error);
        const both = ids();
        assert.equal(both.length, 2);
        for (const [extra, expected] of [
            [{catalogId:'wrong-version'}, /version changed/i],
            [{catalogId:swift.id, gpu:42, loadAfter:true}, /detected graphics cards/i],
            [{gguf_dir:f.repo + '/missing-file.gguf', loadAfter:true}, /selected files changed/i],
        ]) {
            const refused = await run('install', {...args, confirmedUnloadIds:both, ...extra});
            assert.equal(refused.state, 'error');
            assert.match(refused.error, expected);
            assert.deepEqual(ids(), both);
            assert.equal(starts().length, 0);
        }
        f.requests.push({ instanceId: both[1], state: 'generating' });
        const approved = await run('install', { ...args, catalogId:swift.id, confirmedUnloadIds: [], confirmedUnloads:[] });
        assert.equal(approved.state, 'done', approved.error);
        assert.equal(starts().length, 1);
        assert.equal(starts()[0].arguments.family, 'swift');
        assert.equal(starts()[0].arguments.model, 'IQ2_XS');
        assert.deepEqual(ids(), both);
    } finally { await f.cleanup(); }
});

test('unknown draft sizes and changes to edition or destination never masquerade as zero bytes', () => {
    const plan = {files_complete:true, family:'swift', model:'IQ2_XS', model_folder:'/new/Models', data_folder:'/new'};
    for (const gb of [undefined, null, NaN, -1, 0, '0', Infinity]) {
        assert.equal(plannedGb({plan,drafting:{needed:true,gb}},68),null);
    }
    assert.equal(planFolder(plan, '/old'), '/new/Models');
    assert.equal(planFolder({data_folder:'/new'}, '/old'), '/new');
    assert.equal(planFolder({}, '/current'), '/current');
    assert.equal(planFolder({}), undefined);
    assert.equal(planFolder({model_folder:{path:'/other'}}, '/old'), undefined);
    assert.equal(planFolder({model_folder:'   '}, '/old'), undefined);
    assert.equal(planMatches(plan,swift),true);
    assert.equal(planMatches({...plan,family:'qwen'},swift),false);
    assert.equal(planMatches({...plan,run_id:'custom'},swift),false);
});

test('model-specific context advice survives a catalog that offers larger sizes', () => {
    const pack = {...swift,id:'inkling-sq-10',sourceFamily:'inkling-2-mini',model:'SQ-10',inkling:{context:32768}};
    assert.equal(downloadRequest({...native,catalog:{...native.catalog,families:[source(pack)]}},pack).context,32768);
});
