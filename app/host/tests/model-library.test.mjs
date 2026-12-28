import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { build } from 'esbuild';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';

const built = await build({ entryPoints:['src/lib/model-library.ts'], platform:'node', format:'esm', bundle:true, write:false });
const { libraryEntries, libraryAction, savedLoad } = await import('data:text/javascript;base64,' + Buffer.from(built.outputFiles[0].text).toString('base64'));

test('a saved load passes through native control with no setup RPC or context migration', async () => {
    const f = nativeFixture();
    try {
        await f.control.refresh(true);
        const snapshot = f.control.state();
        const entries = libraryEntries(snapshot, snapshot.catalog.families);
        const entry = entries.downloaded.find(row => row.id === 'iq2_xs');
        assert.equal(entry.saved.context, 32768);
        assert.equal(entry.saved.contextChosen, false);
        const request = savedLoad(entry, snapshot, false);
        assert.equal(request.kind, 'load');
        const started = f.control.operation(request.kind, request.args);
        const finished = await finishJob(f.control, started.id);
        assert.equal(finished.state, 'done', finished.error);
        assert.equal(f.control.state().instances[0].model, entry.id);
        const config = JSON.parse(readFileSync(join(f.repo, entry.saved.config), 'utf8'));
        assert.deepEqual(config.args.slice(0, 2), ['--max-context','32768']);
        assert.deepEqual(config.unknown_native_key, {preserve:true});
        assert.equal(f.rpcCalls.some(call => call.name === 'strata_install'), false);
    } finally { await f.cleanup(); }
});

test('a saved load rejects a stale roster and keeps reviewed parallel instances', async t => {
    const f = nativeFixture();
    t.after(f.cleanup);
    await f.control.refresh(true);
    const snapshot = f.control.state();
    const { downloaded } = libraryEntries(snapshot, snapshot.catalog.families);
    const entry = downloaded.find(row => row.id === 'iq2_xs');
    const stale = savedLoad(entry, snapshot, false);
    const run = request => finishJob(f.control, f.control.operation(request.kind, request.args).id);
    const first = await run(savedLoad(downloaded.find(row => row.id === 'iq3_s'), snapshot, false));
    assert.equal(first.state, 'done', first.error);
    const live = f.control.state();
    const {id, model, loadedAt} = live.instances[0];
    const changed = await run(stale);
    assert.equal(changed.state, 'error');
    assert.match(changed.error, /running models changed/);
    assert.deepEqual(f.control.state().instances.map(i => i.id), [id]);
    const parallel = savedLoad(entry, live, true);
    assert.deepEqual(parallel.args.confirmedUnloads, [{id, model, loadedAt}]);
    const second = await run(parallel);
    assert.equal(second.state, 'done', second.error);
    assert.deepEqual(f.control.state().instances.map(i => i.model).sort(), ['iq2_xs', 'iq3_s']);
});

test('inventory survives catalog outages and preserves parallel instances without duplicate Load actions', () => {
    const native = {
        installed:{models:[{model:'a',ready:true},{model:'b',ready:true},{model:'old',retired:{}}]},
        instances:[{id:'one',model:'a',status:'ready',loadedAt:'first'},{id:'two',model:'a',status:'ready',loadedAt:'second'},{id:'failed',model:'b',status:'error'}],
    };
    const {running,downloaded}=libraryEntries(native,[]);
    assert.deepEqual(running.map(r=>r.instance.id),['one','two']);
    assert.deepEqual(downloaded.map(r=>r.id),['b']);
    assert.equal(savedLoad(running[0],native,true),null);
    assert.deepEqual(savedLoad(downloaded[0],native,true),{kind:'load',args:{model:'b',multiple:true,localOnly:true,
        confirmedUnloads:[{id:'one',model:'a',loadedAt:'first'},{id:'two',model:'a',loadedAt:'second'}]}});
});

test('catalog claims, incomplete downloads, obsolete settings and engine constraints never get a direct load', () => {
    const native = {installed:{models:[]},instances:[]};
    const version = {id:'v',model:'SQ-96',installed:true,sourceFamily:'a'};
    const saved = {ready:true,model:'v'};
    const rows = libraryEntries(native,[{sizes:[version,{...version,id:'b',files_on_disk:true,remaining_download_gb:1.6}]}]);
    assert.deepEqual(rows.downloaded.map(r=>r.id),['b']);
    for(const [entry, action] of [
        [rows.downloaded[0],'resume'],
        [{version:{...version,files_on_disk:true}},'prepare'],
        [{version,saved:{...saved,ready:false}},'repair'],
        [{version,saved:{...saved,missing_files:['shard']}},'repair'],
        [{version,saved:{...saved,settings_epoch:{refresh:true}}},'prepare'],
        [{version,saved:{...saved,move:{ok:true}}},'convert'],
        [{version:{...version,needsNewerEngine:true},saved},'unsupported'],
        [{version:{...version,ling32:{engine_exists:false}},saved},'unsupported'],
    ]) {
        assert.equal(libraryAction(entry,native),action);
        assert.equal(savedLoad(entry,native,false),null);
    }
});

test('a direct load does not enable missing optional readers or override custom flags', () => {
    const entry={id:'mine',saved:{model:'mine',ready:true,custom:true,visionPrepared:false,resourceProfile:'performance'},
        version:{id:'mine',custom:true,sourceFamily:'qwen',imagesCapable:true,images:false}};
    assert.deepEqual(savedLoad(entry,{instances:[]},false),{kind:'load',args:{model:'mine',multiple:false,localOnly:true,confirmedUnloads:[],resourceProfile:'performance',visionUnavailable:true}});
});

test('a saved Qwen4 load requires the right engine and model ID but can opt into drive reads', () => {
    const id = 'qwen4-35b-a3b-compact';
    const saved = {model:id,ready:true};
    const version = {id,sourceFamily:'qwen4-35b-a3b',model:'Compact',
        qwen4:{build:'Compact',mode:'drive',backend:'cuda',engine_exists:true,main_route:true}};
    const native = {installed:{models:[saved]},engine:{usable:true},
        hardware:{ram_gb:16,gpus:[{name:'RTX',vendor:'nvidia',index:0,vram_gb:12,usable:true}]}};
    assert.equal(libraryAction({id,saved,version},native),'load');
    assert.equal(savedLoad({id:'sibling-id',saved,version},native,false),null);
    assert.equal(savedLoad({id,saved:{...saved,retired:{}},version},native,false),null);
    version.qwen4.mode = 'short';
    assert.equal(libraryAction({id,saved,version},native),'unsupported');
    version.qwen4.mode = 'resident';
    native.engine = {usable:false,shapes:[{shape:'inkling2',usable:true}]};
    assert.equal(libraryAction({id,saved,version},native),'unsupported');
    native.engine = {usable:false,shapes:[{shape:'q4_lite',usable:true,backend:'cuda'}]};
    assert.equal(libraryAction({id,saved,version},native),'load');
    version.qwen4.main_route = false;
    assert.equal(libraryAction({id,saved,version},native),'load');
});

test('readiness gates all saved loads and binds approval to the inspected revision', () => {
    const saved = {model:'mine',ready:true, settings_epoch:{refresh:true}};
    const entry = {id:saved.model,saved};
    const native = {instances:[],installed:{models:[saved]}};
    for (const action of ['engine', 'locate', 'prepare', 'repair']) {
        saved.readiness = {action,revision:'abc'};
        assert.equal(libraryAction(entry,native), action);
        assert.equal(savedLoad(entry,native,false), null);
    }
    saved.readiness = {action:'repair',missing:'vision',revision:'abc'};
    assert.equal(libraryAction(entry,native), 'missing');
    assert.equal(savedLoad(entry,native,false), null);
    saved.readiness = {action:'load',optional:['vision','drafting'],revision:'xyz'};
    assert.deepEqual(savedLoad(entry,native,false), {
        kind:'load',args:{model:'mine',multiple:false,localOnly:true,expectedRevision:'xyz',confirmedUnloads:[]},
    });
});
