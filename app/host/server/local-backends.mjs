/** Explicit, self-contained llama-server runtimes. Each fork keeps its own libraries. */
import {createHash} from 'node:crypto';
import {readFileSync,existsSync,realpathSync,createReadStream,readdirSync} from 'node:fs';
import {dirname,join,resolve,relative,isAbsolute} from 'node:path';
import {fileURLToPath} from 'node:url';

import { BASINKV_BACKEND } from './basinkv.mjs';

const BASINKV = Object.freeze({
  manifestSHA256: '2af4461cd242de11e5ca0e008630f46ba3508d0f329590f955c696bc82940756',
  commit: 'ca123ba76311290ec6ab041dd2058fed8d9f03d2',
  basinCommit: '267036b8d1c9a1f5ba5521027b339f34114b0c03',
  patchFiles: Object.freeze([
    Object.freeze({path:'source/llamacpp_wiring.patch',sha256:'d2bd5265c937207bab7fab3d450e9ba53232edd0a98897146cb5e0b4c677f00a'}),
    Object.freeze({path:'source/oasiskv_ggml.h',sha256:'9514ce0ba43ff1c6e57930825cfe0e4698b83ac70ac5e21d99df21648b883cc4'}),
    Object.freeze({path:'source/oasiskv_ggml_cuda.cu',sha256:'78dd9b05537ef79ce60ebc0a37409a7aaac667070ec5d58223c985736f39fee1'}),
    Object.freeze({path:'source/oasiskv_gpu_compat.cuh',sha256:'7b9648908080a5118e37fd56c05efde76f7bba0de1a1fa634de65c6eb8e1eff2'}),
  ]),
});
const PRISM_BASE='73bfe6cc485554822f80c473a3c0c4f25e80f41b';
const PRISM_PATCH='a291a22cd8915edee441e39b08b1c948e5ecc18b41060529c120701bfcf26ddd';
const PRISM_041=Object.freeze({
 commit:'1965755ceee6738b9a04ceaf5d30e6305d6ccd00',baseCommit:PRISM_BASE,tree:'ae33fd73e8811fd0def3f13488c6942848ac5138',
 manifestSHA256:'9c729c73eb050dc466203fe149a27acd5be48763a33ea2c5d2b89f78e4ddcbaa',
 sourcePatchSHA256:'f95abdc644fe6f4de7e3ea20ff5dea8aa2cfe998fb88cd0fac11ff8f95c66bf8',
 patches:Object.freeze([
  Object.freeze({path:'qwen35_absent_mtp.patch',id:'qwen35-absent-mtp-v1',sha256:'d40d21c784c411a316dd33ea01665bcbb56511a3641073088c128edba83ddbe9'}),
  Object.freeze({path:'spin8_backend_sm120.patch',id:'prism-standard-sm120-v1',sha256:PRISM_PATCH}),
 ]),
});
// The Windows companion keeps the reviewed source but has different binaries.
export const PRISM_DUAL_SHA256='1d8ceda5e6085d2898e66a0926d1ce6fdc984e1d921cb85cd2ed2e0757c2ada4';
const PRISM_DUAL=Object.freeze({...PRISM_041,manifestSHA256:PRISM_DUAL_SHA256});
const nativeOnly = process.env.STRATA_NATIVE_ONLY === '1';
const compatibleBackends=Object.freeze({
 PrismML:Object.freeze({id:'prism',packageVersion:'0.4.1',repository:'https://github.com/PrismML-Eng/llama.cpp.git',commit:PRISM_041.commit,
  versions:Object.freeze({'0.4.0':Object.freeze({commit:PRISM_BASE,patchSHA256:PRISM_PATCH}),'0.4.1':PRISM_041})}),
 TurboQuant:Object.freeze({id:'turboquant',packageVersion:'0.4.0',repository:'https://github.com/TheTom/llama-cpp-turboquant.git',commit:'643956891dfdf51aecdbd05ca508dd21e21e8195',
  versions:Object.freeze({'0.4.0':Object.freeze({commit:'643956891dfdf51aecdbd05ca508dd21e21e8195',patchSHA256:'41301159b543700425038d569926ed68b131d5f0692d89ab8e1efd1488399144'})})}),
 [BASINKV_BACKEND]:Object.freeze({id:'basinkv',packageVersion:'0.1.1',repository:'https://github.com/ggml-org/llama.cpp.git',
  commit:BASINKV.commit,versions:Object.freeze({'0.1.1':BASINKV})}),
});

export const LOCAL_BACKENDS = nativeOnly ? Object.freeze({}) : compatibleBackends;
export const isLocalBackend = choice => Object.hasOwn(LOCAL_BACKENDS, choice);

function requireExternalRuntime(choice) {
 if(nativeOnly)throw new Error(`External llama-server backend ${choice} is unsupported in the native-only profile.`);
}

/** Version-specific provenance. Integrity approval is not general model/release qualification. */
export function verifyLocalBackendSource(manifest,choice) {
 requireExternalRuntime(choice);
 const expected=Object.hasOwn(LOCAL_BACKENDS,choice)?LOCAL_BACKENDS[choice]:null,source=manifest?.source;
 const approved=expected&&typeof manifest?.version==='string'&&Object.hasOwn(expected.versions,manifest.version)?expected.versions[manifest.version]:null;
 if(!approved)throw new Error('The selected local runtime version is not approved.');
 if(manifest.schema!==1||manifest.backend!==expected.id||source?.repository!==expected.repository||source.commit!==approved.commit)throw new Error('The selected local runtime has an unknown source identity.');
 const patches=source.patches??[];
 if(!Array.isArray(patches))throw new Error('The local runtime has unreviewed source changes.');
 if (choice === BASINKV_BACKEND) {
  if (source.dirty !== true || source.basinCommit !== approved.basinCommit ||
      manifest.target !== 'windows-x86_64-cuda-sm120a' || manifest.releaseQualified !== false ||
      patches.length !== approved.patchFiles.length ||
      patches.some((patch, i) => patch?.path !== approved.patchFiles[i].path || patch?.sha256 !== approved.patchFiles[i].sha256)) {
   throw new Error('The selected BasinKV runtime does not match the reviewed Windows build.');
  }
  return {approved,patchFiles:approved.patchFiles};
 }
 if(approved.manifestSHA256) {
  // Only the old private artifact needed the four raw-byte overrides.
  const dual=approved===PRISM_041 && manifest.id==='prism-0.4.1-1965755c-cuda135-sm86-sm120';
  const proof=source.byteVerification;
  if(dual && (manifest.target!=='windows-x86_64-cuda13-sm86-sm120' ||
      manifest.build?.cudaToolkit!=='13.5' || manifest.build.device!=='cuda' ||
      JSON.stringify(manifest.build.cudaCubins)!=='["sm_86","sm_120"]')) {
    throw new Error('The PrismML CUDA target differs from the reviewed build.');
  }
  if(source.dirty!==false||source.baseCommit!==approved.baseCommit||source.tree!==approved.tree||source.gitStatusReportedDirty!==(!dual)||
     proof?.verified!==true||proof.sourceCommit!==approved.commit||proof.sourceTree!==approved.tree||proof.trackedFiles!==3590||proof.exactRawOverrides!==(dual?0:4)||
     source.sourcePatchSHA256!==approved.sourcePatchSHA256||patches.length!==approved.patches.length||
     patches.some((patch,i)=>!patch||patch.path!==approved.patches[i].path||patch.id!==approved.patches[i].id||patch.sha256!==approved.patches[i].sha256))throw new Error('The local runtime has unreviewed version-specific source changes.');
  if(manifest.privateCandidate!==(!dual)||manifest.releaseQualified!==false)throw new Error('The runtime qualification record changed.');
  return {approved:dual?PRISM_DUAL:approved,patchFiles:[...approved.patches,{path:'source-patch.diff',sha256:approved.sourcePatchSHA256}]};
 }
 const patched=source.dirty===true&&patches.length===1&&patches[0]?.id===expected.id+'-standard-sm120-v1'&&patches[0].sha256===approved.patchSHA256;
 if(!(source.dirty===false&&patches.length===0)&&!patched)throw new Error('The local runtime has unreviewed source changes.');
 return {approved,patchFiles:patched?[{path:'source-patch.diff',sha256:approved.patchSHA256}]:[]};
}
export function localBackendChoice(expert=[]) {
 const selected=expert.find(item=>item.id==='runtime.backend')?.value??'Automatic';
 if(selected!=='Automatic'&&!Object.hasOwn(compatibleBackends,selected))throw new Error('Unknown local llama-server backend: '+selected);
 // Automatic lets the import route persist PrismML. Keep this policy marker
 // out of the saved settings and let native previews check actual support.
 return nativeOnly ? 'NativeOnly' : selected;
}
/** Installed signed engine components may carry the separate llama-server runtimes. */
function componentBackendRoots(componentsDir,definition,platform) {
 if(!componentsDir)return [];
 const engine=join(componentsDir,'engine');let entries,pinned;
 try {entries=readdirSync(engine,{withFileTypes:true});}catch{return [];}
 try {const value=JSON.parse(readFileSync(join(componentsDir,'.updates','state.json'),'utf8').replace(/^\uFEFF/,'')).engine?.pinned;pinned=typeof value==='string'&&value&&!/[\\/]/.test(value)?value:null;}catch{}
 const prefix=platform==='win32'?'windows-':platform==='darwin'?'macos-':'linux-';
 const roots=[];
 for(const entry of entries) {
  if(!entry.isDirectory()||entry.isSymbolicLink()||entry.name.startsWith('.')||(pinned&&entry.name!==pinned))continue;
  try {
   const component=join(engine,entry.name),bytes=readFileSync(join(component,'engine-component.json')),manifest=JSON.parse(bytes.toString('utf8'));
   if(manifest.id!=='strata-engine'||!/^\d+\.\d+\.\d+$/.test(manifest.version??'')||!manifest.platform?.startsWith(prefix)||!Array.isArray(manifest.files))continue;
   const name=manifest.version+'-'+manifest.platform+'-'+manifest.backend+(manifest.variant?'-'+manifest.variant:'');
   // Control adds the signed manifest digest when reinstalling an existing folder.
   if(name!==entry.name&&name+'-'+createHash('sha256').update(bytes).digest('hex').slice(0,8)!==entry.name)continue;
   const runtime='local-backends/'+definition.id+'/runtime.json',declared=manifest.files.find(file=>file.path===runtime);
   if(!/^[a-f0-9]{64}$/.test(declared?.sha256??''))continue;
   const dir=join(component,'local-backends',definition.id),rel=relative(realpathSync(component),realpathSync(dir));
   if(isAbsolute(rel)||rel==='..'||rel.startsWith('..'+(process.platform==='win32'?'\\':'/')))continue;
   roots.push({dir,componentRuntimeSha256:declared.sha256,componentVersion:manifest.version});
  }catch{ /* A missing, linked or incomplete component is not a runtime. */ }
 }
 return roots.sort((a,b)=>b.componentVersion.localeCompare(a.componentVersion,undefined,{numeric:true}));
}
export function findLocalBackend(choice,{componentsDir,installRoot=resolve(dirname(fileURLToPath(import.meta.url)),'../..'),platform=process.platform}={}) {
 requireExternalRuntime(choice);
 const definition=Object.hasOwn(LOCAL_BACKENDS,choice)?LOCAL_BACKENDS[choice]:null;
 if(!definition)throw new Error('Choose a supported local llama-server adapter explicitly.');
 if(choice===BASINKV_BACKEND&&platform!=='win32')return null;
 // A separately installed dual-SM companion takes precedence only for an
 // explicit PrismML selection. A damaged copy must fail verification in place.
 if(choice==='PrismML' && platform==='win32' && componentsDir) {
  const dir=join(componentsDir,'local-backends','prism-sm86-sm120');
  if(existsSync(dir))return {
   path:join(dir,'llama-server.exe'),manifestPath:join(dir,'runtime.json'),
   source:choice,backend:definition.id,version:'0.4.1',componentRuntimeSha256:PRISM_DUAL_SHA256,
  };
 }
 const roots=[{dir:join(installRoot,'local-backends',definition.id)},...(componentsDir?[{dir:join(componentsDir,'local-backends',definition.id)}]:[]),...componentBackendRoots(componentsDir,definition,platform)];
 const candidates=[];
 for(const {dir:root,componentRuntimeSha256} of roots) {
  const binary=join(root,platform==='win32'?'llama-server.exe':'llama-server');
  if(existsSync(binary)&&existsSync(join(root,'runtime.json'))) {
   try {const version=JSON.parse(readFileSync(join(root,'runtime.json'),'utf8')).version;
     if(Object.hasOwn(definition.versions,version))candidates.push({path:binary,source:choice,manifestPath:join(root,'runtime.json'),backend:definition.id,version,...(componentRuntimeSha256?{componentRuntimeSha256}:{})});
   } catch { /* an incomplete package is not usable */ }
  }
 }
 candidates.sort((a,b)=>{const left=a.version.split('.').map(Number),right=b.version.split('.').map(Number);for(let i=0;i<3;i++)if(left[i]!==right[i])return right[i]-left[i];return 0;});
 return candidates[0]??null;
}
async function hash(path) {
 // Bound memory while reducing per-read scheduling overhead for large runtime payloads.
 const digest=createHash('sha256');
 for await(const chunk of createReadStream(path,{highWaterMark:1024*1024}))digest.update(chunk);
 return digest.digest('hex');
}
export async function verifyLocalBackend(binary,choice) {
 requireExternalRuntime(choice);
 const expected=Object.hasOwn(LOCAL_BACKENDS,choice)?LOCAL_BACKENDS[choice]:null;
 if(!expected||!binary?.manifestPath)throw new Error('A verified local '+choice+' runtime is required.');
 const root=dirname(resolve(binary.manifestPath));
 const bytes=readFileSync(binary.manifestPath),digest=createHash('sha256').update(bytes).digest('hex');
 if(binary.componentRuntimeSha256&&digest!==binary.componentRuntimeSha256)throw new Error('Local runtime component manifest changed. Reinstall the engine package.');
 const manifest=JSON.parse(bytes.toString('utf8'));
 const {approved,patchFiles}=verifyLocalBackendSource(manifest,choice);
 if(approved.manifestSHA256&&digest!==approved.manifestSHA256)throw new Error('The local runtime manifest differs from the exact approved package.');
 if(!Array.isArray(manifest.files)||!manifest.files.length||!Array.isArray(manifest.cacheTypes))throw new Error('The local runtime manifest is incomplete.');
 let entry=false;const seen=new Set();
 for(const file of manifest.files) {
  if(typeof file?.path!=='string'||isAbsolute(file.path)||file.path.split(/[\\/]/).some(part=>!part||part==='.'||part==='..'))throw new Error('Unsafe local runtime payload path');
  const target=resolve(root,file.path),rel=relative(root,realpathSync(target));
  if(isAbsolute(rel)||rel==='..'||rel.startsWith('..'+(process.platform==='win32'?'\\':'/'))||seen.has(file.path.toLowerCase()))throw new Error('Invalid local runtime payload membership');
  seen.add(file.path.toLowerCase());
  if(await hash(target)!==file.sha256)throw new Error('Local runtime payload changed: '+file.path);
  if(target===resolve(binary.path))entry=true;
 }
 if(!entry)throw new Error('The selected llama-server is not in its runtime manifest.');
  for(const patch of patchFiles)if(!manifest.files.some(file=>file.path===patch.path&&file.sha256===patch.sha256))throw new Error('The approved runtime source patch is missing or changed.');
 const inventory=(folder,prefix='')=>readdirSync(folder,{withFileTypes:true}).flatMap(item=>{
  if(item.isSymbolicLink())throw new Error('Linked local runtime payload');
  const name=prefix+item.name;return item.isDirectory()?inventory(join(folder,item.name),name+'/'):[name];
 });
 const actual=inventory(root).filter(name=>name!=='runtime.json').sort();
 if(JSON.stringify(actual)!==JSON.stringify(manifest.files.map(item=>item.path).sort()))throw new Error('Unexpected local runtime package membership');
 return manifest;
}
export function requireRuntimeKv(manifest,{k,v}) {
 for(const [side,type] of [['K',k],['V',v]])if(!(manifest['cacheTypes'+side]??manifest.cacheTypes).includes(type))throw new Error('This '+manifest.backend+' runtime cannot use '+type+' '+side+' cache. Choose a supported precision or another backend.');
}
