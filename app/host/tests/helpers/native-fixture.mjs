import {EventEmitter} from 'node:events';
import {mkdtempSync,mkdirSync,writeFileSync,rmSync,realpathSync} from 'node:fs';
import {join} from 'node:path';
import {tmpdir as osTmpdir} from 'node:os';
// the canonical scratch root: on a Mac the temp folder is /var/folders/..., which resolves to /private/var/...; the paths the host reports are the resolved ones
const tmpdir=()=>realpathSync(osTmpdir());
import {NATIVE_FIELDS} from '../../server/native-settings.mjs';
import {createNativeControl} from '../../server/native-control.mjs';
export function nativeFixture({modelsDirectory,apiKey,tuneHandler,engineStatus,q36CapabilityProbe,refusalCapabilityProbe,resolveInklingScratch,draftingPlan,splitEngine,observationProbe,packagedStartError,packaged=false,genericEngineUsable=true}={}){
 const root=mkdtempSync(join(tmpdir(),'strata-native-test-')),repo=join(root,'repo'),directory=join(root,'data');
 const venvBin=process.platform==='win32'?'.venv/Scripts':'.venv/bin',venvPython=process.platform==='win32'?'.venv/Scripts/python.exe':'.venv/bin/python';
 for(const path of ['tools','serve',venvBin,'engine/.previous'])mkdirSync(join(repo,path),{recursive:true});
 writeFileSync(join(repo,'setup.py'),'# --rollback-engine\n');for(const path of ['tools/strata_mcp.py',venvPython])writeFileSync(join(repo,path),'fixture');
 writeFileSync(join(repo,'serve/server.py'),NATIVE_FIELDS.map(f=>f.id).join('\n')+'\n/v1/responses');
 const catalog={families:[{family:'qwen',title:'Qwen3.8-Flash-Next',about:'Native fixture',images:true,sizes:[{id:'iq2_xs',model:'IQ2_XS',download_gb:68,ram_needed_gb:48,about:'Compact',on_this_pc:'fits',installed:true},{id:'iq3_s',model:'IQ3_S',download_gb:84,ram_needed_gb:62,about:'Quality',on_this_pc:'fits',installed:true}]}],contexts:[32768,131072],recommendation:{family:'qwen',model:'IQ2_XS',context:32768}};
 const installed={models:['iq2_xs','iq3_s'].map(model=>({model,config:`strata-${model}.json`,model_name:`Qwen ${model}`,context:32768,images:'gpu',ready:true,kv:'int8'})),data_folder:join(root,'Strata-data'),engine:{version:'v0.1.40'}};
 for(const model of installed.models)writeFileSync(join(repo,model.config),JSON.stringify({model:model.model,gpu:0,args:['--max-context','32768'],env:{PATH:'/native/bin',STRATA_TOKEN:'private'},vision:{gpu:0},aliases:['chat'],unknown_native_key:{preserve:true}}));
 const calls=[],children=[],requests=[],rpcCalls=[];let programWait=false,hardware={ram_gb:128,gpus:[{index:0,name:'NVIDIA RTX 4090',vram_gb:24},{index:1,name:'NVIDIA RTX 3090',vram_gb:24}]},external=[];
 const spawnProcess=(command,args,options)=>{
  calls.push({command,args,options});const child=new EventEmitter();child.stdout=new EventEmitter();child.stderr=new EventEmitter();child.exitCode=null;child.kill=()=>{child.exitCode=0;queueMicrotask(()=>child.emit('exit',0));return true;};
  // A preset query is a short-lived CLI command, not a serving child.
  if(!tuneHandler && args.some((a,i)=>String(a).endsWith('strata.py') && args[i+1]==='presets' && args[i+2]==='effective')){
   queueMicrotask(()=>{child.stdout.emit('data',Buffer.from(JSON.stringify({ok:true,applied:false})));child.exitCode=0;child.emit('exit',0);child.emit('close',0);});
   return child;
  }
  if(tuneHandler&&args.some(a=>String(a).endsWith('strata.py'))){child.kill=()=>{child.exitCode=0;queueMicrotask(()=>{child.emit('exit',0);child.emit('close',null);});return true;};queueMicrotask(()=>tuneHandler(child,args,options));return child;}children.push(child);
  if(args[0]?.endsWith('strata_mcp.py'))child.stdin={write(line){const message=JSON.parse(line);if(!message.id)return;if(message.method==='tools/call')rpcCalls.push(message.params);let result;
   if(message.method==='initialize')result={protocolVersion:'2024-11-05'};
   else if(message.method==='tools/list')result={tools:['strata_models','strata_status','strata_install'].map(name=>({name}))};
   else if(message.params.name==='strata_models')result={structuredContent:catalog};
   else if(message.params.name==='strata_status')result={structuredContent:{installed,hardware,running:external,summary:'Fixture installation',...(engineStatus?{engine:engineStatus}:{})}};
   else result={structuredContent:{summary:'Ready to prepare',plan:{download_gb:68},install:{running:false,exit_code:0}}};
   queueMicrotask(()=>child.stdout.emit('data',Buffer.from(JSON.stringify({jsonrpc:'2.0',id:message.id,result})+'\n')));
  }};
  else queueMicrotask(()=>{if(command==='git')child.stdout.emit('data',Buffer.from(args[0]==='describe'?'v0.1.40\n':args[0]==='status'?' M local.py\n':'https://github.com/Niko1221/Strata\n'));if(command==='git'||args[0]==='-c'&&!programWait){child.exitCode=0;child.emit('exit',0);}});
  return child;
 };
 let benchmarkWait=false,healthWait=false,releaseHealth=null,healthStatus=200,metricsStatus=200,runtimeStatus={state:'ready'},stopError=null,announcedContext=null;
 const fetcher=async(url,options)=>{
  if(url.endsWith('/health')&&healthWait)await new Promise(resolve=>releaseHealth=resolve);
  if(url.includes('/metrics'))return Response.json({engine:{max_context:32768},live:{state:'idle'},hardware:{cpu:12,ram_used:48*1024**3,ram_total:128*1024**3},requests:[{time:Date.now()/1000,decode_tok_s:41,prompt_tokens:120,reused:20,prompt_ms:100,output_tokens:80,duration_s:2}],history:{tok_s:[40,41]}},{status:metricsStatus});
  if(url.endsWith('/v1/models')&&announcedContext!==null)return Response.json({object:'list',data:[{id:'m',context_length:announcedContext,meta:{n_ctx:announcedContext}}]});
  if(url.endsWith('/mcp'))return Response.json({tools:1,servers:[{name:'files',status:'ready',tools:[{name:'read_file'}]}]});
  if(url.endsWith('/v1/chat/completions')){if(benchmarkWait)await new Promise((resolve,reject)=>options.signal.addEventListener('abort',()=>reject(new DOMException('Stopped','AbortError')),{once:true}));return Response.json({usage:{prompt_tokens:30,completion_tokens:200},timings:{predicted_per_second:41,prompt_per_second:1000}});}
  if(url.endsWith('/health'))return Response.json({status:'fixture'},{status:healthStatus});
  return Response.json({status:'ok'});
 };
 const packagedStarts=[],effects=[],launchConfigs=[];
 const packagedControl=packagedStartError||packaged?{
  control:{dir:repo,python:join(repo,venvPython),cli:join(repo,'strata.py')},version:'0.4.0',
  ...(draftingPlan?{draftingPlan}:{}),...(splitEngine?{splitEngine}:{}),
  async installedModels(){return {install_dir:repo,models:installed.models.map(m=>({id:m.model,name:m.model,source_config:join(repo,m.config),component_status:'present',context_tokens:32768,backend:'cuda'}))};},
  async engine(){return {usable:genericEngineUsable,backend:'cuda',components_dir:join(root,'components'),engine:{version:'0.4.0',platform:'windows-x86_64',backend:'cuda',root:repo,exe:join(repo,'strata.exe')}};},
  async stop(){effects.push('stop');if(stopError)throw stopError;return {};},async status(){return typeof runtimeStatus==='function'?runtimeStatus():runtimeStatus;},async saveProfile(_id,path){effects.push('persist-profile');launchConfigs.push(path);return {};},async start(){effects.push('start');packagedStarts.push(true);const error=typeof packagedStartError==='function'?packagedStartError(packagedStarts.length):packagedStartError;if(error)throw error;return {ok:true,state:'ready'};},
 }:null;
 if(packagedControl){mkdirSync(directory,{recursive:true});writeFileSync(join(directory,'native-host.json'),JSON.stringify({installDir:repo}));}
  const control=createNativeControl({directory,apiKey,defaultRepo:repo,spawnProcess,fetcher,modelsDirectory,observationProbe,beforeLoad:async()=>{effects.push('before-load');},requests:()=>requests,control:packagedControl,q36CapabilityProbe,refusalCapabilityProbe,resolveInklingScratch});
 return {control,repo,directory,catalog,installed,requests,calls,rpcCalls,children,packagedStarts,effects,launchConfigs,setMetricsStatus:value=>metricsStatus=value,setRuntimeStatus:value=>runtimeStatus=value,setStopError:value=>stopError=value,setExternal:value=>external=value,setHardware:value=>hardware=value,setBenchmarkWait:value=>benchmarkWait=value,setProgramWait:value=>programWait=value,setHealthStatus:value=>healthStatus=value,setHealthWait:value=>healthWait=value,setAnnouncedContext:value=>announcedContext=value,hasPendingHealth:()=>!!releaseHealth,releaseHealth:()=>{healthWait=false;releaseHealth?.();releaseHealth=null;},cleanup:async()=>{await control.close();rmSync(root,{recursive:true,force:true});}};
}
export async function finishJob(control,id){
 // The suite runs many files at once: a fixed probe count is a guess about how fast the machine is.
 // The wait is bounded by a deadline, and the error says what the job was doing when it ran out.
 const deadline=Date.now()+60_000;let job;
 while(Date.now()<deadline){
  job=control.state().jobs.find(j=>j.id===id);
  if(job&&job.state!=='running')return job;
  await new Promise(r=>setTimeout(r,10));
 }
 throw new Error(`Fixture operation ${id} did not finish within 60 s (state: ${job?.state??'missing'})`);
}
