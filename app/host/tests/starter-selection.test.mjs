import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { resolve } from 'node:path';

const api = await build({stdin:{resolveDir:resolve('src/lib'),contents:`
    export * from './starter'; export * from './first-chat-model'; export * from './discover-actions';
    export * from './native-catalog'; export * from './quant-recommendations';`}, external:['./catalog-*'],
    platform:'node', format:'esm', bundle:true, write:false});
const { firstChatModels, profileMemory, profileTable, profileLabel, starterPle, starterSelection, transferGb, downloadRequest,
    quantRecommendations, quantFit, nativeCatalogModels, SMALL_GSQ, FULL_GSQ } =
    await import('data:text/javascript;base64,' + Buffer.from(api.outputFiles[0].contents).toString('base64'));

const family = 'qwen4-35b-a3b';
const id = build => family+'-'+build.toLowerCase();
function machine(ram=128, free=250) {
    const row=(model, cost, gpu, host, mode='resident')=>({
        id:id(model), model, download_gb:cost, offered:true, fit_gb:gpu,
        qwen4:{build:model, backend:'cuda', engine_exists:true, mode:host>ram?'drive':mode, ple:'Q8', kv:'int8',
            context:131072, vram_need_gib:gpu, ram_need_gib:host,
            ple_options:model===FULL_GSQ?[{id:'bf16',kind:'BF16',ram_extra_gb:ram>=45?19.2:0,
              download_extra_gb:19.2,note:ram>=45?null:'The table needs disk reads.'}]:[]}
    });
    return {available:true, engine:{usable:true}, installed:{models:[]}, jobs:[], instances:[], downloadFreeBytes:free*1e9,
        hardware:{ram_gb:ram, gpus:[{name:'RTX 4090',vendor:'nvidia',vram_gb:24,usable:true,index:0}]},
        catalog:{recommendation:{family:'qwen', model:'Q2_0'}, contexts:[131072],
            families:[
                {family:'qwen', title:'Flash-Next', sizes:[{id:'q2_0',model:'Q2_0',fit_gb:35,download_gb:66.4}]},
                {family, title:'Qwen4-35B-A3B', images:true, sizes:[
                    row('Compact',ram<=16?28.1:38.3,18.32,13),row('Balanced',47.9,27.27,18.77,'hybrid'),
                    row(SMALL_GSQ,38.2,18.04,26.27),row(FULL_GSQ,43.6,23.05,26.27)]},
                {family:'inkling-2-mini',title:'Inkling-2-Mini',sizes:[
                    {id:'inkling-sq-10',model:'SQ-10',download_gb:11.7,fit_gb:10.5,inkling:{mode:'ram_vram_zero_ssd',
                        context:131072,placement:{ram_gb:5,vram_gb:11,ssd_gb:0}}}]},
            ]}};
}
const versions = n => nativeCatalogModels(n.catalog.families).flatMap(f=>f.sizes);
const systems = n => nativeCatalogModels(n.catalog.families).flatMap(f =>
    [...quantRecommendations(f.sizes,n)].filter(([,g])=>g==='system').map(([key])=>key));

test('Chat, Discover and Run settings choose the RAM-matched build ahead of Compact and the legacy tier, with or without a global pick',()=>{
    for (const flip of [true,false]) {
        const n=machine();
        if (flip) { n.catalog.recommendation=null; n.catalog.families.reverse(); n.catalog.families[1].sizes.reverse(); }
        const original=structuredClone(n), chat=firstChatModels(n);
        assert.equal(chat.offer.id,id(FULL_GSQ));
        assert.deepEqual(systems(n),[chat.offer.id]);
        assert.equal(downloadRequest(n,chat.offer.version).ple,'bf16');
        assert.equal(profileLabel(chat.offer.version,'bf16',false),'Q4_K_S');
        assert.equal(profileLabel(chat.offer.version,'bf16'),'Q4_K_S · BF16 PLE');
        assert.equal(chat.choices[0].id,chat.offer.id);
        const compact=firstChatModels(n,undefined,id('Compact')).alternative;
        assert.equal(compact.id,id('Compact'));
        assert.equal(downloadRequest(n,compact.version).ple,undefined);
        assert.equal(chat.choices.filter(o=>o.id===id('Compact')).length,1);
        assert.deepEqual(n,original);
    }
});

test('RAM boundary selects the exact ISTA quant and PLE, including the updated BF16 cost and drive warning',()=>{
    for(const ram of [8,12,15.9,16,16.1,24,32,48,128]){
        const n=machine(ram);
        const build=ram<=16?SMALL_GSQ:FULL_GSQ;
        const chat=firstChatModels(n);
        const choice=chat.offer;
        assert.equal(chat.action,'download');
        assert.equal(chat.recommendedId,choice.id);
        assert.equal(chat.choices[0].id,choice.id);
        assert.equal(choice.id,id(build),String(ram));
        const req=downloadRequest(n,choice.version);
        assert.equal(req.ple,ram<=16?'default':'bf16');
        assert.equal(profileTable(choice.version,req.ple),ram<=16?'Q8 PLE':'BF16 PLE');
        assert.equal(transferGb(choice.version,n),ram<=16?38.2:62.8);
        assert.equal(quantFit(choice.version,n),ram>=45?'fits':'ssd');
        assert.equal(profileLabel(choice.version,req.ple,false),ram<=16?'IQ3_XXS':'Q4_K_S');
        assert.deepEqual(systems(n),[choice.id]);
        const cache={context:131072,kv:'int8',ple:req.ple,pleModel:choice.id};
        assert.equal(quantRecommendations(versions(n),n,cache).get(choice.id),'system');
        if(ram>16) assert.equal(quantRecommendations(versions(n),n,{...cache,ple:'default'}).has(choice.id),false);
        assert.equal(quantRecommendations(versions(n),n,{...cache,context:524288}).has(choice.id),false);
        if (ram>=45) assert.equal(quantFit(choice.version,n,{context:131072,ple:'default'}),'fits');
    }
});

test('preparation space gates the direct picks including drive mode, with smaller fallbacks',()=>{
    for(const [ram,free] of [[128,48],[128,20],[12,60]]){
        const n=machine(ram,free);
        assert.equal(firstChatModels(n).offer.id,'inkling-sq-10');
        assert.deepEqual(systems(n),['inkling-sq-10']);
    }
    for(const [ram,required] of [[16,61],[32,92],[128,92]]) {
        const profile=id(ram<=16?SMALL_GSQ:FULL_GSQ);
        const enough=machine(ram,required);
        assert.equal(firstChatModels(enough).offer.id,profile);
        const tight=machine(ram,required-.1);
        assert.equal(firstChatModels(tight).offer.id,id('Compact'));
        assert.deepEqual(systems(tight),[id('Compact')]);
    }
    const n=machine(128,49);
    assert.equal(firstChatModels(n).offer.id,id('Compact'));
    n.downloadFreeBytes=10e9;
    assert.equal(firstChatModels(n).storage.id,id(FULL_GSQ));
    assert.equal(systems(n).length,0);
    n.downloadFreeBytes=null;
    assert.equal(firstChatModels(n).offer,null);
    assert.equal(firstChatModels(n).alternative.id,id(FULL_GSQ));
    assert.equal(systems(n).length,0);
});

test('existing installs, partial files and manual table choices keep their identity',()=>{
    const n=machine(), target=versions(n).find(v=>v.model===FULL_GSQ);
    n.installed.models=[{model:target.id,ready:true,context:131072,q4Ple:'default'}];
    assert.equal(firstChatModels(n).local[0].id,target.id);
    assert.equal(starterPle(target,n),undefined);
    assert.equal(downloadRequest(n,target),null);
    n.installed.models=[];
    const row=n.catalog.families[1].sizes.find(v=>v.id===target.id);
    Object.assign(row,{files_on_disk:true,remaining_download_gb:2});
    const resumed=firstChatModels(n);
    assert.equal(resumed.action,'resume');
    assert.equal(transferGb(resumed.offer.version,n),2);
    assert.equal(downloadRequest(n,resumed.offer.version).ple,undefined);
});

test('never substitute an unrelated quant, stale fit or missing PLE option',()=>{
    for(const patch of [{ple_options:[]},{engine_exists:false},{backend:'hip'},{mode:'other'},{build:'Compact'},
        {ple_options:[{id:'bf16',kind:'BF16',ram_extra_gb:19.2,download_extra_gb:NaN}]}]){
        const n=machine();
        Object.assign(n.catalog.families[1].sizes[3].qwen4,patch);
        assert.equal(starterSelection(n).pick.model,'Compact');
    }
    const n=machine();
    n.catalog.families[1].sizes[3].model='UkisAI-'+FULL_GSQ;
    assert.equal(starterSelection(n).pick.model,'Compact');
    n.hardware.gpus=[];
    assert.equal(firstChatModels(n).offer,null);
    assert.deepEqual(systems(n),[]);
});

test('the Run settings memory budget uses the Qwen4 plan and converts the BF16 table delta once',()=>{
    const v=versions(machine()).find(v=>v.model===FULL_GSQ);
    assert.deepEqual(profileMemory(v,'default'),{gpu:23.05,ram:26.27});
    assert.equal(profileMemory(v,'bf16').ram.toFixed(1),'44.2');
    delete v.qwen4.ple_options[0].ram_extra_gb;
    assert.equal(profileMemory(v,'bf16'),null);
    delete v.qwen4.vram_need_gib;
    assert.equal(profileMemory(v),null);
});

test('Arc uses Compact when verified and retains the SYCL-specific GGUF fallback',()=>{
    const n=machine();
    n.hardware.engine_vendor='intel';
    n.hardware.gpus[0]={name:'Intel Arc Pro B70',index:0,vendor:'intel',vram_gb:32,usable:true};
    const sizes=n.catalog.families[1].sizes;
    const compact=sizes[0];
    compact.qwen4.backend='sycl';
    const model='UD-Q4_K_XL';
    const arc={...compact,id:id(model),model,download_gb:45,qwen4:{...compact.qwen4,build:model}};
    sizes.unshift(arc);
    assert.equal(firstChatModels(n).offer.id,compact.id);
    assert.deepEqual(systems(n),[compact.id]);
    compact.qwen4.engine_exists=false;
    assert.equal(firstChatModels(n).offer.id,arc.id);
    assert.deepEqual(systems(n),[arc.id]);
});

test('an explicit SSD plan can be recommended but a short or unknown placement cannot',()=>{
    for (const ram of [16,32]) {
        const n=machine(ram), preset=n.catalog.families[1].sizes[ram===16?2:3];
        assert.equal(starterSelection(n).pick.id,preset.id);
        for (const patch of [{mode:'short'},{feasible:false},{mode:'other'},{engine_exists:false},{vram_need_gib:0},{backend:'hip'}]) {
            const changed=structuredClone(n);
            Object.assign(changed.catalog.families[1].sizes.find(v=>v.id===preset.id).qwen4,patch);
            assert.equal(firstChatModels(changed).offer.id,id('Compact'));
        }
        assert.equal(quantRecommendations(versions(n),n,null,{ram_gb:ram,vram_gb:8}).has(preset.id),false);
        n.catalog.families[1].sizes.push(structuredClone(preset));
        assert.equal(firstChatModels(n).offer.id,id('Compact'));
    }
    const n=machine(32);
    n.catalog.families[1].sizes[3].qwen4.ple_options[0].note=null;
    n.catalog.families[1].sizes[3].qwen4.ple_options[0].ram_extra_gb=19.2;
    assert.equal(firstChatModels(n).offer.id,id('Compact'),'do not assume streaming from a RAM shortfall');
});
