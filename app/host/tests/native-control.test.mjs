import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync,readdirSync,mkdirSync,writeFileSync} from 'node:fs';
import {createServer} from 'node:net';
import {join} from 'node:path';
import {nativeFixture,finishJob} from './helpers/native-fixture.mjs';
test('native instances isolate devices, ports, IDs and private keys; default loading switches one model',async()=>{
 const f=nativeFixture();try{
  await f.control.refresh(true);const load=async args=>{const job=f.control.operation('load',args);const done=await finishJob(f.control,job.id);assert.equal(done.state,'done',done.error);return f.control.resolveInstance(done.result.instanceId);};
  const a=await load({model:'iq2_xs',gpus:[0]}),b=await load({model:'iq3_s',gpus:[1],multiple:true});assert.equal(f.control.state().instances.length,2);assert.notEqual(a.port,b.port);assert.notEqual(a.key,b.key);assert.deepEqual(b.gpus,[1]);assert.throws(()=>f.control.resolveInstance('chat'),/more than one/);assert.throws(()=>f.control.resolveInstance(),/Choose/);
  assert.equal(JSON.stringify(f.control.state()).includes(a.key),false);
  const failed=await finishJob(f.control,f.control.operation('load',{model:'iq3_s',gpus:[99]}).id);assert.equal(failed.state,'error');assert.equal(f.control.state().instances.length,2);
  f.requests.push({instanceId:a.id,state:'generating'});await assert.rejects(f.control.unload(a.id),/Finish/);f.requests.length=0;
  await f.control.unload(b.id);const c=await load({model:'iq2_xs',gpus:[1],multiple:true});assert.equal(c.apiModelId,'iq2_xs--2');const same=await load({model:'iq2_xs',gpus:[1],multiple:true});assert.equal(same.id,c.id);const beforeCount=f.control.state().instances.length;const reloaded=await load({model:'iq2_xs',gpus:[1],multiple:true,values:{parallel:2}});assert.equal(reloaded.id,c.id);assert.equal(reloaded.apiModelId,c.apiModelId);assert.equal(f.control.state().instances.length,beforeCount);assert.deepEqual(f.control.resolveInstance(a.apiModelId).gpus,[0]);
  await load({model:'iq3_s',gpus:[0]});assert.equal(f.control.state().instances.length,1);assert.equal(readdirSync(join(f.directory,'native-instances')).length,1);
 }finally{await f.cleanup();}
});
test('the same model loaded again keeps its id, port and key; a new port in Settings wins; a port of another program is refused before the unload',async()=>{
 const f=nativeFixture(),taken=createServer();try{
  await f.control.refresh(true);const load=async args=>{const job=await finishJob(f.control,f.control.operation('load',{model:'iq2_xs',...args}).id);const i=job.state==='done'?f.control.resolveInstance(job.result.instanceId):null;return i?{id:i.id,port:i.port,key:i.key}:job.state;};
  const first=await load({});assert.deepEqual(await load({values:{parallel:2}}),first);assert.deepEqual(await load({values:{parallel:3},port:first.port}),first);
  await new Promise(r=>taken.listen(0,'127.0.0.1',r));assert.equal(await load({values:{parallel:4},port:taken.address().port}),'error');assert.deepEqual(f.control.state().instances.map(i=>[i.id,i.port,i.status]),[[first.id,first.port,'ready']]);
  const free=await new Promise(r=>{const s=createServer();s.listen(0,'127.0.0.1',()=>{const {port}=s.address();s.close(()=>r(port));});});f.control.saveModelPort(free);assert.deepEqual(await load({values:{parallel:1}}),{...first,port:free});
 }finally{taken.close();await f.cleanup();}
});
test('native save preserves unknown fields, credentials and a backup; null restores native defaults',async()=>{
 const f=nativeFixture();try{await f.control.refresh();const original=f.control.settings('iq2_xs');assert.equal(original.values.env.STRATA_TOKEN,'••••••••');f.control.save('iq2_xs',{values:{...original.values,parallel:2,reasoning_budget_tokens:null},mcp:{files:{command:'node',args:['file-server.mjs'],env:{TOKEN:'secret'}}}});
 const saved=JSON.parse(readFileSync(join(f.repo,'strata-iq2_xs.json')));assert.deepEqual(saved.unknown_native_key,{preserve:true});assert.equal(saved.env.PATH,'/native/bin');assert.equal(saved.env.STRATA_TOKEN,'private');assert.equal(saved.parallel,2);assert.equal('reasoning_budget_tokens' in saved,false);assert.ok(readFileSync(join(f.repo,'strata-iq2_xs.json.bak')));
 assert.equal(f.control.settings('iq2_xs').mcp.files.env.TOKEN,'••••••••');
 }finally{await f.cleanup();}
});
test('benchmarks retain reported rates and cancellation aborts measurement',async()=>{
 const f=nativeFixture();try{await f.control.refresh();const loaded=await finishJob(f.control,f.control.operation('load',{model:'iq2_xs'}).id);assert.equal(loaded.state,'done');const measured=await finishJob(f.control,f.control.operation('benchmark',{instanceId:loaded.result.instanceId}).id);assert.equal(measured.result.outputTps,41);assert.equal(measured.result.promptTps,1000);assert.equal(f.control.benchmarkReport().source,'engine');
 f.setBenchmarkWait(true);const job=f.control.operation('benchmark',{instanceId:loaded.result.instanceId});await new Promise(r=>setTimeout(r,10));await f.control.cancel(job.id);assert.equal(f.control.state().jobs.find(j=>j.id===job.id).state,'cancelled');assert.equal(f.control.benchmarkReport().outputTps,41);
 }finally{await f.cleanup();}
});
test('native update refuses local edits; calibration targets the chosen installed configuration',async()=>{
 const f=nativeFixture();try{await f.control.refresh();const update=await finishJob(f.control,f.control.operation('update-strata').id);assert.equal(update.state,'error');assert.match(update.error,/local edits/);assert.equal(f.calls.some(c=>c.command==='git'&&c.args[0]==='pull'),false);
 const calibrated=await finishJob(f.control,f.control.operation('calibrate',{model:'iq3_s'}).id);assert.equal(calibrated.state,'done',calibrated.error);assert.ok(f.calls.find(c=>c.args[0]==='-c'&&c.args[2].endsWith('strata-iq3_s.json')));
 f.setExternal([{port:8080,model:'other'}]);await f.control.refresh(true);const load=await finishJob(f.control,f.control.operation('load',{model:'iq2_xs'}).id);assert.equal(load.state,'error');assert.match(load.error,/outside this UI/);
 }finally{await f.cleanup();}
});

test('cancelling a native load before dispatch preserves the running instance',async()=>{const f=nativeFixture();try{await f.control.refresh();const first=await finishJob(f.control,f.control.operation('load',{model:'iq2_xs',gpus:[0]}).id);const job=f.control.operation('load',{model:'iq3_s',gpus:[1]});await f.control.cancel(job.id);await new Promise(r=>setTimeout(r,20));assert.equal(f.control.state().instances.length,1);assert.equal(f.control.state().instances[0].id,first.result.instanceId);assert.equal(f.control.state().jobs.find(j=>j.id===job.id).state,'cancelled');}finally{await f.cleanup();}});

test('retuning or repairing an installed native model reuses its original data folder',async()=>{const f=nativeFixture();try{await f.control.refresh();await f.control.plan({family:'qwen',model:'IQ2_XS',context:131072});const call=f.rpcCalls.find(c=>c.name==='strata_install');assert.equal(call.arguments.data_dir,f.installed.data_folder);assert.equal(call.arguments.confirm,false);}finally{await f.cleanup();}});

test('a model the person pointed at their own GGUF folder keeps that folder for the next load: setup is not asked to download it again (#3199)',async()=>{const f=nativeFixture();try{
 const own=join(f.directory,'my-ggufs');mkdirSync(own,{recursive:true});const shard=join(own,'Qwen3.8-Flash-Next-IQ2_XS-00001-of-00002.gguf');writeFileSync(shard,'x');
 const path=join(f.repo,'strata-iq2_xs.json'),config=JSON.parse(readFileSync(path));config.args=['--native',shard,'--max-context','32768'];writeFileSync(path,JSON.stringify(config));
 await f.control.refresh(true);await f.control.plan({family:'qwen',model:'IQ2_XS',context:131072});
 const call=f.rpcCalls.filter(c=>c.name==='strata_install').pop();assert.equal(call.arguments.gguf_dir,own);assert.equal(call.arguments.data_dir,undefined,'the person\'s folder is not the data folder');
 await f.control.plan({family:'qwen',model:'IQ3_S',context:131072});const other=f.rpcCalls.filter(c=>c.name==='strata_install').pop();assert.equal(other.arguments.gguf_dir,undefined,'a model Strata downloaded itself keeps its normal folders');
}finally{await f.cleanup();}});

function addCustomQwen(f,model,source,{label='Qwen4 Custom Compact',family='qwen4-35b-a3b',
  baseModel='Compact',context=32768,...options}={}){
 const config=`strata-${model}.json`,path=join(f.repo,config);
 f.installed.models.push({model,config,model_name:label,context,images:'off',ready:true,kv:'int8',
  custom:true,base_family:family,base_model:baseModel,display_name:label});
 writeFileSync(path,JSON.stringify({model,model_name:label,custom:true,display_name:label,
  base_family:family,base_model:baseModel,custom_source:source,args:['--max-context',String(context)],...options}));
 return path;
}

test('re-preparing a custom model keeps the selected file and run id when labels match',async()=>{
 const f=nativeFixture();try{
  const firstDir=join(f.directory,'first model'),selectedDir=join(f.directory,'second model');
  mkdirSync(firstDir,{recursive:true});mkdirSync(selectedDir,{recursive:true});
  const source=join(selectedDir,'qwen4-compact.gguf'),mtp=join(selectedDir,'custom-draft.gguf');
  writeFileSync(join(firstDir,'qwen4-compact.gguf'),'fixture');
  writeFileSync(source,'fixture');writeFileSync(mtp,'fixture');
  const first='qwen4-35b-a3b-custom-qwen4-custom-compact',selected=first+'-2';
  const dataDir=join(f.directory,'Strata-data'),files={mtp};
  const firstConfig=addCustomQwen(f,first,firstDir);
  const selectedConfig=addCustomQwen(f,selected,source,{own_gguf_files:files,
   args:['--max-context','32768','--pack',join(dataDir,'packs',selected)]});
  const args={family:'qwen4-35b-a3b',model:'Compact',customModelId:selected,context:524288,contextChosen:true};
  await f.control.plan(args);
  const preview=f.rpcCalls.find(c=>c.name==='strata_install').arguments;
  assert.equal(preview.gguf_dir,source);
  const job=await finishJob(f.control,f.control.operation('install',args).id);
  assert.equal(job.state,'done',job.error);
  const confirmed=f.rpcCalls.find(c=>c.name==='strata_install'&&c.arguments?.confirm===true).arguments;
  for(const [request,confirm] of [[preview,false],[confirmed,true]]){
   assert.equal(request.confirm,confirm);
   assert.equal(request.gguf_dir,source);
   assert.equal(request.custom_label,'Qwen4 Custom Compact');
   assert.equal(request.context,524288);
   assert.deepEqual(request.gguf_files,files);
   assert.equal(request.data_dir,dataDir);
   assert.equal(request.customModelId,undefined);
  }
  assert.equal(JSON.parse(readFileSync(selectedConfig,'utf8')).ui_context_chosen,true);
  assert.equal(JSON.parse(readFileSync(firstConfig,'utf8')).ui_context_chosen,undefined);
 }finally{await f.cleanup();}
});

test('#10210: a custom build whose run config names its folder only as own_gguf_dir is re-prepared from that folder, never as the official model',async()=>{
 const f=nativeFixture();try{
  const folder=join(f.directory,'D-AI_Models');mkdirSync(folder,{recursive:true});writeFileSync(join(folder,'Qwen4-35B-A3B-Uncensored-00001-of-00002.gguf'),'fixture');
  const id='qwen4-35b-a3b-custom-uncensored';
  const config=addCustomQwen(f,id,undefined,{label:'Qwen4 Uncensored',baseModel:'UD-IQ4_XS',own_gguf_dir:folder});
  const saved=JSON.parse(readFileSync(config,'utf8'));delete saved.custom_source;writeFileSync(config,JSON.stringify(saved));
  await f.control.refresh(true);
  const args={family:'qwen4-35b-a3b',model:'UD-IQ4_XS',customModelId:id,context:131072,contextChosen:true};
  await f.control.plan(args);
  const request=f.rpcCalls.find(c=>c.name==='strata_install').arguments;
  assert.equal(request.gguf_dir,folder,'the person\'s folder reaches Control, so no official shard is planned');
  assert.equal(request.custom_label,'Qwen4 Uncensored');
  const job=await finishJob(f.control,f.control.operation('install',args).id);
  assert.equal(job.state,'done',job.error);
  assert.ok(f.rpcCalls.filter(c=>c.name==='strata_install'&&c.arguments?.confirm===true).every(c=>c.arguments.gguf_dir===folder),'the confirmed install is from the same folder');
 }finally{await f.cleanup();}
});

test('re-preparing a missing custom model leaves the active instance running',async()=>{
 const f=nativeFixture();try{
  const selected='qwen4-35b-a3b-custom-qwen4-custom-compact';
  addCustomQwen(f,selected,join(f.directory,'missing.gguf'));
  await f.control.refresh(true);
  const active=await finishJob(f.control,f.control.operation('load',{model:'iq2_xs',gpus:[0]}).id);
  assert.equal(active.state,'done',active.error);
  const args={family:'qwen4-35b-a3b',model:'Compact',customModelId:selected,context:524288};
  await assert.rejects(f.control.plan(args),/original model files.*unavailable/);
  const failed=await finishJob(f.control,f.control.operation('install',args).id);
  assert.equal(failed.state,'error');
  assert.match(failed.error,/original model files.*unavailable/);
  assert.deepEqual(f.control.state().instances.map(i=>i.id),[active.result.instanceId]);
  await assert.rejects(f.control.plan({...args,customModelId:'iq2_xs'}),/Choose an installed custom model/);
  assert.equal(f.rpcCalls.some(c=>c.name==='strata_install'),false);
 }finally{await f.cleanup();}
});

test('re-preparing custom Qwen3.6 models keeps the local folder, label, and 8192 context (#9830)',async()=>{
 const f=nativeFixture();try{
  const variants=[
   ['qwen36-custom-ud-iq4-xs','Qwen3.6 Custom UD-IQ4_XS','ud-iq4-xs','Qwen3.6-35B-A3B-UD-IQ4_XS.gguf'],
   ['qwen36-custom-ud-q4-k-m','Qwen3.6 Custom UD-Q4_K_M','ud-q4-k-m','Qwen3.6-35B-A3B-UD-Q4_K_M.gguf'],
  ].map(([id,label,dir,file])=>{
   const source=join(f.directory,dir);
   mkdirSync(source,{recursive:true});
   writeFileSync(join(source,file),'fixture');
   addCustomQwen(f,id,source,{label,family:'qwen36',baseModel:'UD-Q4_K_XL',context:131072});
   return {id,label,source};
  });
  await f.control.refresh(true);
  for(const {id,label,source} of variants){
   const args={family:'qwen36',model:'UD-Q4_K_XL',customModelId:id,context:8192};
   const beforePlan=f.rpcCalls.length;
   await f.control.plan(args);
   const preview=f.rpcCalls.slice(beforePlan).find(c=>c.name==='strata_install')?.arguments;
   assert.ok(preview);
   const beforeInstall=f.rpcCalls.length;
   const job=await finishJob(f.control,f.control.operation('install',args).id);
   assert.equal(job.state,'done',job.error);
   const confirmed=f.rpcCalls.slice(beforeInstall).find(c=>c.name==='strata_install'&&c.arguments?.confirm===true)?.arguments;
   assert.ok(confirmed);
   for(const [request,confirm] of [[preview,false],[confirmed,true]]){
    assert.equal(request.confirm,confirm);
    assert.equal(request.gguf_dir,source);
    assert.equal(request.custom_label,label);
    assert.equal(request.family,'qwen36');
    assert.equal(request.model,'UD-Q4_K_XL');
    assert.equal(request.context,8192);
    assert.equal(request.customModelId,undefined);
   }
  }
 }finally{await f.cleanup();}
});

test('configured serving.apiKey and existing cfg.api_key are preserved across native reloads (#5893)', async () => {
 const f = nativeFixture({ apiKey: () => 'sk-strata-fixed' });
 try {
  await f.control.refresh(true);
  const load = async () => {
   const job = f.control.operation('load', { model: 'iq2_xs', gpus: [0] });
   const done = await finishJob(f.control, job.id);
   assert.equal(done.state, 'done', done.error);
   return f.control.resolveInstance(done.result.instanceId);
  };
  const first = await load();
  assert.equal(first.key, 'sk-strata-fixed');
  assert.equal(JSON.parse(readFileSync(first.configPath, 'utf8')).api_key, 'sk-strata-fixed');
  await f.control.unload(first.id);
  const second = await load();
  assert.equal(second.key, 'sk-strata-fixed');
  assert.equal(JSON.parse(readFileSync(second.configPath, 'utf8')).api_key, 'sk-strata-fixed');
 } finally { await f.cleanup(); }

 const fCfg = nativeFixture();
 try {
  const cfgPath = join(fCfg.repo, 'strata-iq2_xs.json');
  const saved = JSON.parse(readFileSync(cfgPath, 'utf8'));
  saved.api_key = 'sk-from-run-config';
  writeFileSync(cfgPath, JSON.stringify(saved));
  await fCfg.control.refresh(true);
  const load = async () => {
   const done = await finishJob(fCfg.control, fCfg.control.operation('load', { model: 'iq2_xs', gpus: [0] }).id);
   assert.equal(done.state, 'done', done.error);
   return fCfg.control.resolveInstance(done.result.instanceId);
  };
  const first = await load();
  assert.equal(first.key, 'sk-from-run-config');
  await fCfg.control.unload(first.id);
  const second = await load();
  assert.equal(second.key, 'sk-from-run-config');
 } finally { await fCfg.cleanup(); }

 const fRand = nativeFixture();
 try {
  await fRand.control.refresh(true);
  const done = await finishJob(fRand.control, fRand.control.operation('load', { model: 'iq2_xs', gpus: [0] }).id);
  assert.equal(done.state, 'done', done.error);
  const inst = fRand.control.resolveInstance(done.result.instanceId);
  assert.match(inst.key, /^[0-9a-f]{64}$/);
 } finally { await fRand.cleanup(); }
});
