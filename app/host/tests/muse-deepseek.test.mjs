import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { dirname, join, resolve } from 'node:path';
import { PassThrough } from 'node:stream';
import test from 'node:test';
import { benchmark, busy, deepSeekPackInfo, dsv41, modelArgs, presets } from '../server/muse-bench.mjs';
import { chat, start, stop } from '../server/muse-chat.mjs';
import { DSV41, DSV41_LABEL, museVariant } from '../src/lib/muse-variant.ts';
import { sidebarModel } from '../src/lib/composer-model.ts';

const local = {
  STRATA_MUSE_PYTHON:resolve('python.exe'),
  STRATA_MUSE_SCRIPT:resolve('strata_cli','muse_bench.py'),
  STRATA_MUSE_ENGINE:resolve('strata.exe'),
  STRATA_MUSE_MOE4:resolve('Muse-Glimmer.gguf'),
  STRATA_MUSE_DSV41_1214:resolve('モデル','DeepSeek 1214','pack'),
  STRATA_MUSE_VRAM_ONLY:'1', STRATA_MUSE_RAM_BUDGET_MIB:'512',
  STRATA_MUSE_NVME_DIR:resolve('cache'), STRATA_MUSE_VRAM_BUDGET_MIB:'8192',
  STRATA_MUSE_QSA_INDEX:resolve('muse.qsa'), STRATA_MUSE_JULIETTA_LAYER0:resolve('muse.mgjt'),
  STRATA_MUSE_JULIETTA_DRAFT:resolve('muse.draft'), STRATA_MUSE_GPUS:'0000:04:00.0,0000:07:00.0',
};
const chosen = local.STRATA_MUSE_GPUS.split(',').map((bus,index)=>({index,bus,name:'CUDA '+index}));
function assertRoute(args,options) {
  assert.equal(args[args.indexOf('--engine')+1],local.STRATA_MUSE_ENGINE);
  assert.equal(args[args.indexOf('--model-path')+1],local.STRATA_MUSE_DSV41_1214);
  assert.ok(!args.some(s=>/^--(?:qsa|julietta|nvme|ram|vram|expert-overlay)/.test(s)));
  assert.ok(!Object.keys(options.env).some(s=>/^STRATA_MUSE_(QSA|JULIETTA|NVME|RAM|VRAM)_/.test(s)));
}

test('1214 is opt-in and separate from the Muse-only sidecars and proposal state',()=>{
  assert.equal(DSV41,dsv41);
  for (const value of [undefined,'relative','',local.STRATA_MUSE_MOE4]) {
    assert.ok(!presets({...local,STRATA_MUSE_DSV41_1214:value}).includes(DSV41));
  }
  assert.deepEqual(modelArgs(DSV41,local),['--model-path',local.STRATA_MUSE_DSV41_1214]);
  assert.throws(()=>modelArgs(DSV41+'-draft',local));
  const variant=museVariant(presets(local),DSV41,true);
  assert.equal(variant.key,DSV41);
  assert.equal(variant.draft,false);
  assert.equal(variant.available,false);
  assert.ok(modelArgs('moe4',local).includes(local.STRATA_MUSE_QSA_INDEX));
});

test('file report returns counts only and refuses inconsistent or negative results',async()=>{
  const result=await deepSeekPackInfo(local,async(cmd,args,opts)=>{
    assert.equal(cmd,local.STRATA_MUSE_PYTHON);
    assert.deepEqual(args.slice(0,4),['-I','-B',join(dirname(local.STRATA_MUSE_SCRIPT),'muse_chat.py'),'info']);
    assertRoute(args,opts);
    assert.equal(busy(),true);
    await assert.rejects(benchmark(DSV41,'',local),/already running/);
    return {stdout:JSON.stringify({loadable:false,missing:1,short:2,privatePath:local.STRATA_MUSE_DSV41_1214})};
  });
  assert.deepEqual(result,{loadable:false,missing:1,short:2});
  for(const value of [{loadable:true,missing:1,short:0},{loadable:false,missing:0,short:-1},{loadable:'yes',missing:0,short:0}]) {
    await assert.rejects(deepSeekPackInfo(local,async()=>({stdout:JSON.stringify(value)})));
    assert.equal(busy(),false);
  }
});

test('DeepSeek benchmark keeps physical GPU order and the user prompt out of argv',async()=>{
  const prompt='この文章を要約してください。';
  const output=await benchmark(DSV41,prompt,local,async(cmd,args,opts)=>{
    assertRoute(args,opts);
    assert.equal(args[args.indexOf('--gpus')+1],local.STRATA_MUSE_GPUS);
    assert.equal(opts.env.STRATA_MUSE_INPUT,prompt);
    assert.ok(!args.includes(prompt));
    return {stdout:'{"tokens":[1,3,5,1]}'};
  },true);
  assert.equal(output.tokens.length,4);
  assert.equal(local.STRATA_MUSE_VRAM_ONLY,'1');
});

test('the resident session, chat and sidebar identify the DeepSeek model',async()=>{
  const child=Object.assign(new EventEmitter(),{stdin:new PassThrough(),stdout:new PassThrough(),stderr:new PassThrough()});
  start(DSV41,{local,chosen,qsa:true},(_,args,opts)=>{
    assertRoute(args,opts);
    assert.equal(args[args.indexOf('--gpus')+1],local.STRATA_MUSE_GPUS);
    return child;
  });
  try {
    child.stdout.write(JSON.stringify({type:'ready',pid:42,cards:chosen})+'\n');
    const frames=[];
    const done=chat(42,[{role:'user',content:'hello'}],f=>frames.push(f),new AbortController().signal);
    child.stdout.write(JSON.stringify({type:'done',turns:1,tokensIn:7,tokensOut:3,prefillTps:12})+'\n');
    await done;
    assert.equal(frames[0].model,DSV41_LABEL);
    assert.equal(frames[1].contextTokens,10);
    const chip=sidebarModel({},false,{deepseek:true,label:DSV41_LABEL,cards:chosen,phase:'ready',phaseLabel:'Ready'});
    assert.equal(chip.modelName,DSV41_LABEL);
  } finally {
    stop();
    child.emit('close');
  }
});
