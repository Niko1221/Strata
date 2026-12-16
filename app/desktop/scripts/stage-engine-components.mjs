import {nativeProfile,auditNative} from './native-only.mjs';
/** Assemble the separate GPU component from verified bytes; integrity is not release qualification. */
import {readFileSync,writeFileSync,existsSync,mkdirSync,copyFileSync,statSync} from 'node:fs';
import {resolve,join,dirname,relative,isAbsolute} from 'node:path';
import {fileURLToPath} from 'node:url';
import {files,sha256,verifyEngine,verifyNativeBuild} from '../../host/scripts/release-integrity.mjs';
import {LOCAL_BACKENDS,findLocalBackend,verifyLocalBackend} from '../../host/server/local-backends.mjs';

const root=resolve(dirname(fileURLToPath(import.meta.url)),'../../..');
import {aliases,checkLane} from './windows-engine.mjs';
const engine=join(root,'engine');
const resources=join(root,'app/desktop/src-tauri/resources');
const args=process.argv.slice(2),output=args[0]&&resolve(args[0]);
const nativeOnly=nativeProfile(args);
let legacyComposite=false,nativeInput=null,privateCandidate=false;
for(let i=1;i<args.length;i++) {
 if(args[i]==='--native-component'&&args[i+1])nativeInput=resolve(args[++i]);
 else if(args[i]==='--native-only')continue;
 else if(args[i]==='--legacy-composite')legacyComposite=true;
 else if(args[i]==='--v100-component')throw Error('Windows V100: external OSS route only, not a bundled component');
 else if(args[i]==='--private-candidate')privateCandidate=true;
 else throw new Error('Unknown component staging option');
}
if(nativeOnly&&!nativeInput)throw Error('native-only requires explicit --native-component');
if(!output||existsSync(output))throw new Error('Pass a fresh output directory outside the source checkout');
const inside=relative(root,output);
if(!isAbsolute(inside)&&inside!=='..'&&!inside.startsWith('..'+(process.platform==='win32'?'\\':'/')))throw new Error('Release component output must stay outside the checkout');
const version=/project\(strata VERSION ([\d.]+)/.exec(readFileSync(join(engine,'CMakeLists.txt'),'utf8'))?.[1];
if(!version)throw Error('Missing engine version');
const manifests=nativeInput?[join(nativeInput,'engine-component.json')]:files(join(resources,'engine-bundle')).filter(path=>path.endsWith('engine-component.json'));
if(manifests.length!==1)throw new Error('Stage exactly one native engine');
const native=dirname(manifests[0]);
if(!legacyComposite){
 const lane='cuda13';
 const id=JSON.parse(readFileSync(manifests[0],'utf8')).id;
 const m=verifyEngine(native,version,id);
 if(nativeOnly)auditNative(native,m,JSON.parse(readFileSync(join(native,'native-build.json'),'utf8')),process.env.STRATA_NATIVE_MANIFEST_SHA256);
 verifyNativeBuild(native,engine,m);
 const {recipe}=JSON.parse(readFileSync(join(native,'native-build.json'),'utf8'));
 checkLane(m,recipe,lane);
 if(!/^\d+\.\d+$/.test(m.min_driver?.nvidia))throw Error('Missing NVIDIA driver floor');
 const report={version,id,cudaToolkit:'13.5',archs:m.archs,privateCandidate:true,releaseQualified:false,components:{},entrypoint:'windows-engine.mjs'};
 mkdirSync(output);
 const dest=join(output,lane),mapping=nativeOnly?{}:aliases(m,recipe);
 const entries=m.files.filter(f=>!Object.hasOwn(mapping,f.path));
 for(const f of entries)copy(join(native,f.path),join(dest,f.path));
 const staged={...m,signature:null,privateCandidate:true,releaseQualified:false,aliases:mapping,files:entries};
 if(nativeOnly){
  copy(manifests[0],join(dest,'engine-component.json'));
  report.profile='native-only';
  report.environment={STRATA_NATIVE_ONLY:'1',STRATA_NO_ACQUIRE:'1'};
 } else writeFileSync(join(dest,'engine-component.json'),JSON.stringify(staged,null,2)+'\n');
 verifyNativeBuild(dest,engine,verifyEngine(dest,version,id));
 report.components[lane]=sha256(join(dest,'engine-component.json'));
 copy(join(root,'app/host/scripts/release-integrity.mjs'),join(output,'release-integrity.mjs'));
 copy(join(root,'app/desktop/scripts/windows-engine.mjs'),join(output,report.entrypoint));
 writeFileSync(join(output,'STAGED.json'),JSON.stringify(report,null,2)+'\n');
 console.log(JSON.stringify(report));
 process.exit(0);
}
// Historical composite builds remain explicitly selectable, never a fallback.
const base=verifyEngine(native,version);verifyNativeBuild(native,engine,base);
if((base.variant&&base.variant!=='cuda13')||base.platform!=='windows-x86_64'||base.backend!=='cuda'||!base.archs?.includes('sm_120'))throw new Error('This release recipe is Windows CUDA sm_120 only');
const runtimes=[];
for(const choice of Object.keys(LOCAL_BACKENDS)){
 const binary=findLocalBackend(choice,{installRoot:resources});
 const manifest=await verifyLocalBackend(binary,choice);
 if(manifest.version!==LOCAL_BACKENDS[choice].packageVersion)throw new Error('Stale local runtime: '+choice);
 runtimes.push({choice,root:dirname(binary.manifestPath),id:manifest.backend,manifest});
}
const notices=join(resources,'notices'),noticeRecord=JSON.parse(readFileSync(join(notices,'NOTICES.json'),'utf8'));
const noticeFiles=files(notices).filter(path=>relative(notices,path)!=='.gitignore');
if(JSON.stringify(noticeFiles.map(path=>relative(notices,path).replaceAll('\\','/')).filter(name=>name!=='NOTICES.json').sort())!==JSON.stringify(Object.keys(noticeRecord.files).sort()))throw new Error('Notice membership changed');
for(const [name,hash] of Object.entries(noticeRecord.files))if(sha256(join(notices,name))!==hash)throw new Error('Notice changed: '+name);
mkdirSync(output,{recursive:true});
const folder=join(output,version+'-windows-x86_64-cuda-cuda13');mkdirSync(folder);
function copy(source,target){mkdirSync(dirname(target),{recursive:true});copyFileSync(source,target);if(sha256(source)!==sha256(target))throw new Error('Component copy changed: '+target);}
// Reusing a verified composite must not retain obsolete runtime/notice members.
for(const entry of base.files)if(!entry.path.startsWith('local-backends/')&&!entry.path.startsWith('notices/'))copy(join(native,entry.path),join(folder,entry.path));
for(const runtime of runtimes)for(const path of files(runtime.root))copy(path,join(folder,'local-backends',runtime.id,relative(runtime.root,path)));
for(const path of noticeFiles)copy(path,join(folder,'notices',relative(notices,path)));
const manifest={...base,variant:'cuda13',build_id:base.build_id.replace(/-hakua-runtimes-v1$/,'')+'-hakua-runtimes-v1',signature:null,
 ...(privateCandidate?{privateCandidate:true,releaseQualified:false,composition:{nativeManifestSHA256:sha256(manifests[0]),runtimeManifestSHA256:Object.fromEntries(runtimes.map(runtime=>[runtime.id,sha256(join(runtime.root,'runtime.json'))]))}}:{}),
 files:files(folder).map(path=>({path:relative(folder,path).replaceAll('\\','/'),bytes:statSync(path).size,sha256:sha256(path)}))};
writeFileSync(join(folder,'engine-component.json'),JSON.stringify(manifest,null,2)+'\n');
verifyEngine(folder,version);verifyNativeBuild(folder,engine,manifest);
for(const choice of Object.keys(LOCAL_BACKENDS))await verifyLocalBackend(findLocalBackend(choice,{installRoot:folder}),choice);
const report={ok:true,folder,version,variant:manifest.variant,files:manifest.files.length,installedBytes:manifest.files.reduce((sum,file)=>sum+file.bytes,0),nativeSHA256:sha256(join(folder,manifest.entrypoint)),manifestSHA256:sha256(join(folder,'engine-component.json')),...(privateCandidate?{privateCandidate:true,releaseQualified:false}:{}),backends:runtimes.map(runtime=>({name:runtime.choice,version:runtime.manifest.version,source:runtime.manifest.source,entrypointSHA256:sha256(join(folder,'local-backends',runtime.id,'llama-server.exe'))})),notices:Object.keys(noticeRecord.files).length};
writeFileSync(join(output,'STAGED.json'),JSON.stringify(report,null,2)+'\n');
console.log(JSON.stringify(report));