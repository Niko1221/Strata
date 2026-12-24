/** Windows release builder. Use <build> 5 --native-only <new-component-dir>
 * in a VS x64 developer shell after configuring the unified cuda-compile preset.
 * STRATA_RELEASE_GEOMETRY selects the expected geometry (default flash_next).
 * The output digest is for review. It never supplies the review pin to the gate.
 */
import {execFileSync,spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {copyFileSync,existsSync,mkdirSync,mkdtempSync,readFileSync,realpathSync,renameSync,rmdirSync,writeFileSync} from 'node:fs';
import {basename,dirname,isAbsolute,join,relative,resolve,sep} from 'node:path';
import {fileURLToPath} from 'node:url';
import {files,ggmlIdentity,nativeSources,sha256,verifyEngine,verifyNativeBuild} from '../app/host/scripts/release-integrity.mjs';
import {auditNative,nativeProfile} from '../app/desktop/scripts/native-only.mjs';
import {checkLane} from '../app/desktop/scripts/windows-engine.mjs';

const self=fileURLToPath(import.meta.url),root=resolve(dirname(self),'..'),engine=join(root,'engine');
const text=file=>readFileSync(file,'utf8');
const slash=name=>name.replaceAll('\\','/');
const inside=(dir,path)=>{
  const name=relative(dir,path);
  return !isAbsolute(name)&&name!=='..'&&!name.startsWith('..'+sep);
};
const output=(exe,args)=>execFileSync(exe,args,{cwd:root,encoding:'utf8',windowsHide:true,timeout:30000,maxBuffer:16*1024*1024}).trim();
const run=(exe,args,env=process.env)=>execFileSync(exe,args,{cwd:root,env,stdio:'inherit',windowsHide:true});
const writeJSON=(file,data)=>writeFileSync(file,JSON.stringify(data,null,2)+'\n');
const forbidden=/ggml|llama|mmq|strata_kq|prismml|turboquant|local-backends|fetchcontent|externalproject|https?:\/\//i;
const flags={
  CMAKE_GENERATOR:'Ninja',CMAKE_BUILD_TYPE:'Release',CMAKE_CUDA_ARCHITECTURES:'86-real;120-real',
  STRATA_PORTABLE:'ON',STRATA_ENABLE_CUDA:'ON',STRATA_NATIVE_EXPERTS:'ON',STRATA_OWN_CPU_QUANT:'ON',
  STRATA_BUILD_TESTS:'OFF',STRATA_BUILD_CONVERSATION_TESTS:'OFF',STRATA_CUDA_RUBIN_DIST:'OFF',
  STRATA_BUILD_HY4_FLASH:'ON',STRATA_ENABLE_Q38:'ON',STRATA_BUILD_DSV41:'ON',
  STRATA_BUILD_MUSE_GLIMMER:'ON',STRATA_BUILD_NEMOCHONK:'ON',STRATA_UNIFIED_FAMILIES:'ON',
  STRATA_BUILD_UNIVERSAL:'ON',STRATA_BUILD_GLM54:'ON'
};

const commonFamilies=['qwen4exp','qwen35moe','hy_v4_flash','qwen35','nemochonk','muse-glimmer',
  'deepseek41','ncx','ling32','hy4','inkling2','ergo','universal','glm54'];
const q4Features=['strata_on_main','strata_q4s_tier','strata_spec_long_ctx'];

export function geometryProfile(geometry){
  if(geometry!=='flash_next'&&geometry!=='q4_lite')throw Error('Unsupported release geometry: '+geometry);
  const isQ4=geometry==='q4_lite';
  return {geometry,isQ4,id:isQ4?'strata-q4-lite':'strata-engine',
    shapeArgs:isQ4?['--shape',geometry]:[],
    families:isQ4?[...commonFamilies,geometry]:[...commonFamilies],
    flags:{...flags,STRATA_GEOMETRY:geometry,...(isQ4?{STRATA_Q4S:'ON'}:{})}};
}

export function checkGeometryManifest(manifest,geometry){
  const profile=geometryProfile(geometry);
  if(manifest.id!==profile.id||manifest.shape!==(profile.isQ4?geometry:undefined))
    throw Error('Incorrect component identity for '+geometry);
  const features=manifest.features??[];
  if(!Array.isArray(features)||q4Features.some(name=>features.includes(name)!==profile.isQ4))
    throw Error('Incorrect Q4 capabilities for '+geometry);
  if(manifest.files?.some(entry=>/^strata-q4-lite(?:\.exe)?$/i.test(entry.path)))
    throw Error('Unexpected standalone Q4 executable');
}

export function checkFamilySet(line,geometry){
  const expected=geometryProfile(geometry).families;
  const reported=line.trim().split(/\s+/);
  if(reported.length!==expected.length||expected.some(family=>!reported.includes(family)))
    throw Error('Wrong unified family set for '+geometry+': '+reported.join(' '));
  return reported;
}

// Probe the packaged entry point as well as the build. These checks need no
// model, no driver service and no command that performs inference.
export function probeUnified(exe,geometry,version,commit){
  const probe=(...args)=>output(exe,args);
  const {isQ4}=geometryProfile(geometry);
  if(probe('--version')!=='strata '+version||probe('--geometry')!==geometry)
    throw Error('Incorrect engine version or compiled geometry: '+geometry);
  const families=checkFamilySet(probe('--families'),geometry);
  for(const family of families)checkFamilySet(probe('--family',family,'--families'),geometry);
  for(const family of isQ4?['unknown-test']:['unknown-test','q4_lite']){
    const rejected=spawnSync(exe,['--family',family,'--families'],{cwd:root,encoding:'utf8',timeout:15000,windowsHide:true});
    if(rejected.status!==2||!rejected.stderr?.includes('not compiled in this engine'))
      throw Error('Unexpected dispatch response for '+family);
  }
  if(probe('--family',isQ4?'q4_lite':'qwen4exp','--geometry')!==geometry)
    throw Error('Selector does not reach '+geometry);
  const runners={ling32:'ling32',hy4:'hy4',inkling2:'inkling',ergo:'ergo','muse-glimmer':'muse-glimmer'};
  for(const [family,prefix] of Object.entries(runners)){
    if(probe('--family',family,'--version')!=='strata-'+prefix+' '+version)
      throw Error('Wrong unified entry point or version: '+family);
  }
  if(probe('--family','nemochonk','--version')!=='strata '+version||
     probe('--family','ncx','--version')!=='strata-nemochonk '+version+' (ncx runtime, NemoChonk .strata v3.1, CUDA)')
    throw Error('Missing or stale NemoChonk GGUF/NCX runner');
  if(!probe('--family','qwen35','--version').startsWith('strata-q38 '+version+' (own-native CUDA, headers cudart=13050 cublas='))
    throw Error('Missing or stale dense Q38 runner');
  for(const family of ['universal','glm54']){
    const banner=probe('--family',family,'--version');
    if(!banner.startsWith('strata-universal '+version+' (cpu-isa=')||!banner.endsWith(', cuda=13.5)'))
      throw Error('Missing or stale CUDA runner: '+family);
  }
  const deepseek='strata-dsv41 '+version+' build '+commit;
  if(probe('--dsv41','--version')!==deepseek||probe('--family','deepseek41','--version')!==deepseek)
    throw Error('Wrong DeepSeek source identity');
  return families;
}

export function checkGeometryGraph(commands,geometry){
  const {isQ4}=geometryProfile(geometry);
  for(const file of ['q4s_expert.cu','loop_adapter.cu']){
    if(slash(commands).includes('/src/kernels/cuda/'+file)!==isQ4)
      throw Error('Incorrect geometry-specific CUDA input: '+file);
  }
}

export function checkNativeConfig(get,commit,geometry='flash_next'){
  const profile=geometryProfile(geometry);
  if(!/^[a-f0-9]{40}$/.test(commit)||get('STRATA_BUILD_ID')!==commit)
    throw Error('STRATA_BUILD_ID must be the complete source commit');
  for(const [key,value] of Object.entries(profile.flags))if(get(key)!==value)throw Error('Native build requires '+key+'='+value);
  for(const key of ['STRATA_GGML_DIR','STRATA_ORACLE_GGML_DIR','STRATA_GEOMETRY_FILE','CMAKE_TOOLCHAIN_FILE',
    'CMAKE_C_COMPILER_LAUNCHER','CMAKE_CXX_COMPILER_LAUNCHER','CMAKE_CUDA_COMPILER_LAUNCHER'])
    if(get(key))throw Error('Unexpected native build override: '+key);
  for(const key of ['CMAKE_EXE_LINKER_FLAGS','CMAKE_CXX_FLAGS','CMAKE_C_FLAGS','CMAKE_CUDA_FLAGS']){
    for(const suffix of ['','_RELEASE']){
      const value=get(key+suffix)??'';
      if(forbidden.test(value)||/(?:^|\s)[/-](?:defaultlib|libpath|wholearchive|FI|DSTRATA_)|@/i.test(value))
        throw Error('Unreviewed native flags: '+key+suffix);
    }
  }
  for(const key of ['STRATA_MMQ','STRATA_ENABLE_HIP','STRATA_ENABLE_SYCL','STRATA_HIP_GFX906','BUILD_SHARED_LIBS'])
    if(get(key)&&get(key)!=='OFF')throw Error('Unexpected native build switch: '+key);
  if((get('CMAKE_CUDA_RUNTIME_LIBRARY')??'Shared')!=='Shared')throw Error('Expected shared CUDA runtime');
  return get('CMAKE_CUDA_ARCHITECTURES').split(';').map(x=>x.replace(/-real$/,''));
}

// nativeSources is the exact map verified by the desktop gate. The unified
// engine also compiles two sibling trees and embeds a binary profile.
function sourceIdentity(get){
  const git=(...args)=>output('git',args);
  const commit=git('rev-parse','HEAD');
  if((process.env.GITHUB_SHA&&process.env.GITHUB_SHA!==commit)||commit!==get('STRATA_BUILD_ID')||
      git('status','--porcelain','--untracked-files=all','--','engine','terminal/data/spin8/reference.profile','tools/build_hakua_engine.mjs'))
    throw Error('Native sources must match the requested clean commit');
  const extra=['engine/dsv41','engine/q38','engine/third_party/zstd-dec','engine/third_party/ggml','engine/third_party/stb'].flatMap(dir=>files(join(root,dir)));
  extra.push(join(root,'terminal/data/spin8/reference.profile'));
  return {sourceCommit:commit,engineTree:git('rev-parse','HEAD:engine'),
    supplementalSources:Object.fromEntries(extra.map(path=>[slash(relative(root,path)),sha256(path)]))};
}

// Only examine commands reachable from the requested executable. The project
// has optional downloads for tests that are not part of the release graph.
function commandDigest(build,get,geometry){
  const commands=output(get('CMAKE_MAKE_PROGRAM'),['-C',build,'-t','commands','strata.exe']);
  if(!commands||/https?:\/\/|fetchcontent|externalproject|[\\/]_deps[\\/]|[\\/]strata-ggml[\\/]|\b(?:git(?:\.exe)?\s+clone|curl|wget|invoke-webrequest)\b/i.test(commands))
    throw Error('Unexpected dependency in the active Ninja graph');
  checkGeometryGraph(commands,geometry);
  return createHash('sha256').update(commands).digest('hex');
}

// Ninja reports what CMake asked the final linker to read. MSVC's LINKREPRO
// captures the bytes it actually read, including implicit CRT and SDK inputs.
const cudaLib=/^(?:cuda(?:_driver)?|nvcuda|cudart|cublas(?:lt)?|cudadevrt)\.lib$/i;
export function linkPlan(build,toolkit,graph){
  const inputs=new Map();
  // Ninja's double-pipe rows are ordering constraints, not linker inputs.
  for(const m of graph.matchAll(/^[ \t]+(?:\|[ \t]+)?([^|\s].*?\.(?:lib|obj))[ \t]*\r?$/gim)){
    const path=realpathSync(resolve(build,m[1])),name=basename(path).toLowerCase();
    if(forbidden.test(path))throw Error('Disallowed link input: '+path);
    if(inputs.has(name)&&inputs.get(name).path!==path)throw Error('Ambiguous link input: '+name);
    if(inside(build,path)&&/^(?:(?:strata_\w+|q38_spin8)\.lib|generate\.cpp\.obj)$/.test(name))
      inputs.set(name,{path,name:'build/'+slash(relative(build,path))});
    else if(inside(toolkit,path)&&cudaLib.test(name))
      inputs.set(name,{path,name:'cuda/'+slash(relative(toolkit,path))});
    else throw Error('Unapproved Ninja link input: '+path);
  }
  for(const name of ['generate.cpp.obj','strata_engine.lib','strata_quant.lib','strata_pf_own.lib','strata_hy4_flash.lib',
    'strata_dsv41.lib','strata_q38.lib','strata_muse_glimmer.lib','strata_nemochonk.lib',
    'strata_ncx.lib','strata_ncx_cuda.lib','strata_ncx_cpuexp.lib',
    'strata_ling32.lib','strata_hy4.lib','strata_inkling.lib','strata_inkling_core.lib','strata_inkling_cuda.lib',
    'strata_inkling_ep_cuda.lib','strata_inkling_cuda_sm120.lib','strata_ergo.lib','strata_ergo_cuda.lib','strata_zstd_dec.lib',
    'strata_glm54.lib','strata_universal.lib','strata_universal_cuda.lib','strata_universal_c.lib',
    'cudart.lib','cublas.lib'])
    if(!inputs.has(name))throw Error('Missing unified link input: '+name);
  return inputs;
}

export function linkEvidence(repro,plan,systemDirs,toolkit){
  const captured=files(repro,()=>false);
  const responses=captured.filter(path=>/\.rsp$/i.test(path));
  if(!responses.length)throw Error('Missing MSVC link reproduction response file');
  let target=false;
  for(const file of responses){
    const bytes=readFileSync(file);
    const args=bytes.toString(bytes.includes(0)?'utf16le':'utf8');
    if(/\bstrata\.exe\b/i.test(args))target=true;
    if(forbidden.test(args))throw Error('Disallowed linker argument in MSVC response');
  }
  if(!target)throw Error('MSVC link response is not for strata.exe');
  const inputs=[],seen=new Set();
  for(const file of captured){
    const name=basename(file),key=name.toLowerCase();
    if(forbidden.test(name))throw Error('Disallowed MSVC link input: '+name);
    if(!/\.(?:obj|lib|res|manifest|def|exp|o|a)$/i.test(name))continue;
    const sha=sha256(file);
    const expected=plan.get(key);
    if(expected){
      if(sha!==sha256(expected.path))throw Error('Changed link input: '+name);
      seen.add(key);
      inputs.push({name:expected.name,sha256:sha});
    }else if(toolkit&&cudaLib.test(name)&&['lib/x64','lib'].some(dir=>{
      const path=join(toolkit,dir,name);
      return existsSync(path)&&sha256(path)===sha;
    })){
      inputs.push({name:'cuda/'+name,sha256:sha});
    }else if(/\.lib$/i.test(name)&&systemDirs.some(dir=>existsSync(join(dir,name))&&sha256(join(dir,name))===sha)){
      inputs.push({name:'msvc-sdk/'+name,sha256:sha});
    }else if(/\.(res|manifest)$/i.test(name)){
      inputs.push({name:'resource/'+name,sha256:sha});
    }else throw Error('Unexpected MSVC link input: '+name);
  }
  for(const name of plan.keys())if(!seen.has(name))throw Error('MSVC did not capture '+name);
  if(!seen.size||!inputs.some(x=>x.name.startsWith('msvc-sdk/')))throw Error('Incomplete MSVC link reproduction');
  return {method:'MSVC /LINKREPRO',complete:true,ggml:false,llamaCpp:false,mmq:false,
    responseSHA256:responses.map(sha256),inputs:inputs.sort((a,b)=>a.name.localeCompare(b.name))};
}

function prepareNative(build,component,get){
  nativeProfile(['--native-only']);
  if(existsSync(component)||inside(root,realpathSync(dirname(component))))
    throw Error('Use a new component directory outside this checkout');
  const history=join(build,'.ninja_log');
  if(existsSync(join(build,'strata.exe'))||existsSync(join(build,'strata_engine.lib'))||
    (existsSync(history)&&/\.(?:obj|lib|exe)\t/i.test(text(history))))
    throw Error('Native provenance requires a freshly configured Ninja build');
  const profile=geometryProfile(process.env.STRATA_RELEASE_GEOMETRY??'flash_next');
  const source=sourceIdentity(get),archs=checkNativeConfig(get,source.sourceCommit,profile.geometry);
  for(const name of ['LINK','_LINK_','CL','_CL_','NVCC_PREPEND_FLAGS','NVCC_APPEND_FLAGS'])
    if(process.env[name])throw Error('Unexpected compiler or linker environment: '+name);
  const toolkit=realpathSync(get('CUDAToolkit_ROOT'));
  const nvcc=realpathSync(get('CMAKE_CUDA_COMPILER'));
  if(!inside(toolkit,nvcc)||!/^nvcc\.exe$/i.test(basename(nvcc))||
    !/^cl\.exe$/i.test(basename(get('CMAKE_CXX_COMPILER')))||!/^link\.exe$/i.test(basename(get('CMAKE_LINKER'))))
    throw Error('Expected MSVC and the selected CUDA toolkit');
  const compiler=/release 13\.5,\s+V(13\.5\.\d+)/.exec(output(nvcc,['--version']))?.[1];
  if(!compiler)throw Error('Expected CUDA 13.5 nvcc');
  const systemRoots=['VCToolsInstallDir','WindowsSdkDir','UniversalCRTSdkDir'].map(key=>process.env[key]).filter(Boolean).map(p=>realpathSync(p));
  const systemDirs=(process.env.LIB??'').split(';').filter(dir=>dir&&existsSync(dir))
    .map(dir=>realpathSync(dir)).filter(dir=>systemRoots.some(parent=>inside(parent,dir)));
  if(!systemDirs.length)throw Error('Run under the x64 MSVC developer shell');
  const repro=join(build,'hakua-link');
  mkdirSync(repro);
  return {source,archs,toolkit,repro,systemDirs,compiler,profile,commandsSHA256:commandDigest(build,get,profile.geometry)};
}

export function stageNativeNotices(payload,toolkit){
  mkdirSync(join(payload,'licenses'),{recursive:true});
  const licenses={
    'Strata-MIT.txt':'LICENSE',
    'quantization-layouts-MIT.txt':'engine/third_party/ggml/LICENSE',
    'q38-formats.txt':'engine/q38/src/LICENSE-formats.txt',
    'turbo-dialects.txt':'engine/q38/src/tqcodec/DIALECT_LICENSE.txt',
    'sha256.txt':'engine/q38/src/spin8/third_party/sha256/LICENSE',
    'rotate-bits.md':'engine/q38/src/spin8/third_party/sha256/rotate-bits/LICENSE.md',
    'libstrix-NOTICE.md':'engine/third_party/libstrix/NOTICE.md'
  };
  for(const [name,path] of Object.entries(licenses))copyFileSync(join(root,path),join(payload,'licenses',name));
  // The toolkit overlay can replace a component's original LICENSE. Prefer
  // the notices retained from the exact redistributed component archives.
  const notices=join(toolkit,'release-licenses');
  if(existsSync(notices)){
    for(const path of files(notices,()=>false)){
      const name=basename(path);
      if(/^(?:cuda_cudart|libcublas)-(?:EULA|LICENSE)[\w.-]*\.(?:txt|md)$/i.test(name))
        copyFileSync(path,join(payload,'licenses','NVIDIA-'+name));
    }
  }
  for(const name of ['EULA.txt','LICENSE.txt','LICENSE']){
    const path=join(toolkit,name),dest=join(payload,'licenses','NVIDIA-'+name.replace(/\.txt$/i,'')+'.txt');
    if(existsSync(path)&&!existsSync(dest))copyFileSync(path,dest);
  }
}

function stageNative(build,component,record,native){
  const {toolkit,archs,profile}=native;
  const payload=join(build,'hakua-payload');
  mkdirSync(payload);
  copyFileSync(join(build,'strata.exe'),join(payload,'strata.exe'));
  writeJSON(join(payload,'native-build.json'),record);
  stageNativeNotices(payload,toolkit);
  const search=[join(toolkit,'bin','x64'),join(toolkit,'bin')];
  if(process.env.VCToolsRedistDir)search.push(join(process.env.VCToolsRedistDir,'x64','Microsoft.VC143.CRT'));
  const staging=mkdtempSync(join(dirname(component),'.hakua-'));
  run('python',['-B','tools/packaging/package_engine.py','--src',payload,'--tree','--out',staging,'--version',record.version,
    '--platform','windows-x86_64','--backend','cuda','--variant','cuda13','--build-id',record.sourceCommit,
    '--min-driver','nvidia=580.65',...profile.shapeArgs,...archs.flatMap(a=>['--arch','sm_'+a]),...search.flatMap(dir=>['--search',dir])]);
  const folder=join(staging,record.version+'-windows-x86_64-cuda-cuda13');
  run('python',['-B','tools/packaging/package_engine.py','--verify',folder]);
  const manifest=verifyEngine(folder,record.version,profile.id);
  checkGeometryManifest(manifest,profile.geometry);
  verifyNativeBuild(folder,engine,manifest);
  checkLane(manifest,record.recipe,'cuda13');
  if(process.env.STRATA_NATIVE_MANIFEST_SHA256)
    auditNative(folder,manifest,record,process.env.STRATA_NATIVE_MANIFEST_SHA256);
  if(manifest.build_id!==record.sourceCommit||sha256(join(folder,'native-build.json'))!==sha256(join(payload,'native-build.json')))
    throw Error('Staged proof does not match the build');
  probeUnified(join(folder,'strata.exe'),profile.geometry,record.version,record.sourceCommit);
  renameSync(folder,component);
  rmdirSync(staging);
  console.log(JSON.stringify({folder:component,id:manifest.id,geometry:profile.geometry,version:record.version,sourceCommit:record.sourceCommit,
    engineSHA256:record.sha256,manifestSHA256:sha256(join(component,'engine-component.json'))}));
}

function main(args){
  const [dir,jobs='2',mode,target]=args;
  const nativeOnly=mode==='--native-only';
  if(!dir||(!nativeOnly&&process.env.STRATA_NATIVE_ONLY==='1')||(args.length>2&&(!nativeOnly||!target||args.length!==4)))
    throw Error('Usage: node tools/build_hakua_engine.mjs <configured-build-directory> [parallelism [--native-only <new-component-directory>]]');
  const build=realpathSync(dir),parallel=Number(jobs);
  if(!Number.isSafeInteger(parallel)||parallel<1||parallel>16)throw Error('Invalid parallelism');
  const cachePath=join(build,'CMakeCache.txt'),cache=text(cachePath);
  const get=key=>new RegExp('^'+key+':[^=]+=(.*)$','m').exec(cache)?.[1]?.trim();
  if(process.platform!=='win32'||get('STRATA_PORTABLE')!=='ON'||get('STRATA_ENABLE_CUDA')!=='ON')throw Error('Configure a Windows portable CUDA build first');
  if(realpathSync(get('CMAKE_HOME_DIRECTORY')??'')!==realpathSync(engine))throw Error('The build belongs to a different source checkout');
  const before=nativeSources(engine),cacheHash=sha256(cachePath),dependency=get('STRATA_GGML_DIR');
  const component=nativeOnly&&resolve(target);
  const native=nativeOnly&&prepareNative(build,component,get);
  const ggml=!nativeOnly&&ggmlIdentity(root,dependency);
  const inputs=nativeOnly&&[join(build,'build.ninja'),join(build,'CMakeFiles','rules.ninja')];
  const planHash=nativeOnly&&inputs.map(sha256);
  run('cmake',['--build',build,'--config','Release','--parallel',String(parallel),...(nativeOnly?['--target','strata']:[])],
    nativeOnly?{...process.env,LINK:'/LINKREPRO:"'+native.repro+'" /LINKREPROTARGET:strata.exe'}:process.env);
  if(JSON.stringify(before)!==JSON.stringify(nativeSources(engine))||cacheHash!==sha256(cachePath)||
    (nativeOnly?(JSON.stringify(native.source)!==JSON.stringify(sourceIdentity(get))||
       JSON.stringify(planHash)!==JSON.stringify(inputs.map(sha256))):
       JSON.stringify(ggml)!==JSON.stringify(ggmlIdentity(root,dependency))))
    throw Error('Build inputs changed while compiling; rebuild');
  const folder=nativeOnly?build:join(build,'Release'),exe=join(folder,'strata.exe');
  if(!existsSync(exe))throw Error('The fresh engine executable is missing');
  const version=/project\(strata VERSION ([\d.]+)/.exec(text(join(engine,'CMakeLists.txt')))?.[1];
  const probe=spawnSync(exe,['--version'],{encoding:'utf8',windowsHide:true,timeout:15000});
  if(probe.status!==0||!new RegExp('(^|\\s)'+version.replaceAll('.','\\.')+'(\\s|$)').test(probe.stdout??''))throw Error('Built executable reports the wrong version');
  let cudaSpillBaseline;
  const baseline=get('STRATA_CUDA_SPILL_BASELINE');
  if(baseline) {
   const path=resolve(baseline),name=relative(nativeOnly?engine:root,path).replaceAll('\\','/');
   if(name.startsWith('../')||name==='..'||name.includes(':'))throw new Error('CUDA resource baseline must be inside the source checkout');
   const listed=spawnSync('ctest',['--test-dir',build,'-C','Release','-R','^cuda_spill_guard$','--show-only=json-v1'],{encoding:'utf8',windowsHide:true});
   if(listed.status!==0)throw new Error('Cannot identify the CUDA resource test');
   const tests=JSON.parse(listed.stdout).tests;
   if(tests?.length!==1||tests[0].name!=='cuda_spill_guard')throw new Error('The CUDA resource guard is missing');
   const command=tests[0].command;
   if(!Array.isArray(command)||resolve(command[1]??'')!==join(root,'tools','check_cuda_spills.py')||!command.includes('--baseline')||resolve(command[command.indexOf('--baseline')+1]??'')!==path)throw new Error('Unexpected CUDA resource guard command');
   const checked=spawnSync(command[0],command.slice(1),{cwd:root,stdio:'inherit',windowsHide:true});
   if(checked.error)throw checked.error;
   if(checked.status!==0)throw new Error('CUDA resource qualification failed or was skipped');
   cudaSpillBaseline={path:name,sha256:sha256(path)};
  }
  const record={schema:1,version,entrypoint:relative(folder,exe),sha256:sha256(exe),sources:before};
  if(nativeOnly){
    const families=probeUnified(exe,native.profile.geometry,version,native.source.sourceCommit);
    const graph=output(get('CMAKE_MAKE_PROGRAM'),['-C',build,'-t','query','strata.exe']);
    const plan=linkPlan(build,native.toolkit,graph);
    record.linkProvenance=linkEvidence(native.repro,plan,native.systemDirs,native.toolkit);
    for(const check of ['check_no_ggml.py','check_no_mmq.py'])run('python',['-B',join('tools',check),exe]);
    Object.assign(record,native.source,{recipe:{nativeOnly:true,autoAcquire:false,externalDependencies:false,
      portable:true,cudaArchs:native.archs.join(';'),cudaToolkit:'13.5',nvcc:native.compiler,flags:native.profile.flags,
      jobs:parallel,families,cacheSHA256:cacheHash,ninjaSHA256:planHash,commandsSHA256:native.commandsSHA256,...(cudaSpillBaseline?{cudaSpillBaseline}:{})}});
    stageNative(build,component,record,native);
  }else{
    record.recipe={portable:true,cudaArchs:get('CMAKE_CUDA_ARCHITECTURES'),spin8:get('STRATA_ENABLE_SPIN8'),
      ggmlCommit:ggml.commit,ggml,...(cudaSpillBaseline?{cudaSpillBaseline}:{})};
    writeJSON(join(folder,'native-build.json'),record);
    console.log('Native build identity recorded: '+version+' '+record.sha256);
  }
}
if(process.argv[1]&&resolve(process.argv[1])===self)main(process.argv.slice(2));
