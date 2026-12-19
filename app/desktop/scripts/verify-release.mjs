import {qualifyPackagedHost} from './host-qualification.mjs';
import {nativeProfile,auditNative} from './native-only.mjs';
/** Refuse to package a current shell around stale GUI, Control or engine payloads. */
import {createHash} from 'node:crypto';
import {existsSync,lstatSync,readFileSync,readdirSync,realpathSync} from 'node:fs';
import {spawnSync} from 'node:child_process';
import {dirname,resolve,join,relative} from 'node:path';
import {files,sha256,verifyHost,verifyTree,verifyEngine,verifyNativeBuild,verifyControlData} from '../../host/scripts/release-integrity.mjs';
import {HARNESS_BUDGET_PATCH} from './harness-budget.mjs';
import {HARNESS_SEARCH_PATCH} from './harness-search-partial.mjs';
import {HARNESS_MCP_SESSION_PATCH} from './harness-mcp-session.mjs';
import {missingHarnessImports} from './harness-prune.mjs';
import {LOCAL_BACKENDS,PRISM_DUAL_SHA256,findLocalBackend,verifyLocalBackend} from '../../host/server/local-backends.mjs';
import {SPEECH_SHA256} from '../../host/server/speech.mjs';
import {verifyIrodori} from './stage-irodori.mjs';
import {RUSTXNG_VERSION,RUSTXNG_SHA256} from '../../host/server/rustxng-runtime.mjs';
const root=resolve(import.meta.dirname,'../../..');
const resources=join(root,'app/desktop/src-tauri/resources');
const control=join(resources,'control');
const read=path=>readFileSync(path,'utf8').replace(/^\uFEFF/,'');
const json=path=>JSON.parse(read(path));
const product=read(join(root,'VERSION')).trim();
// The shipped engine component is 0.6.3; engine/CMakeLists.txt now carries the
// independent upstream engine version (0.1.62), so read the component's own
// manifest version instead of the CMake project version.
const args=process.argv.slice(2);
if(args.some(x=>x!=='--native-only'))throw Error('Unknown verification profile');
const nativeOnly=nativeProfile(args);
const candidate=process.env.STRATA_NATIVE_COMPONENT_DIR;
if(nativeOnly){
 if(!candidate||process.platform!=='win32'||process.env.STRATA_Q38_PREVIEW_COMPONENT_DIR)throw Error('native-only requires explicit Windows STRATA_NATIVE_COMPONENT_DIR without previews');
 const manifest=json(join(candidate,'engine-component.json'));
 const version=/project\(strata VERSION ([\d.]+)/.exec(read(join(root,'engine/CMakeLists.txt')))?.[1];
 verifyEngine(candidate,version,manifest.id);
 auditNative(candidate,manifest,json(join(candidate,'native-build.json')),process.env.STRATA_NATIVE_MANIFEST_SHA256);
 verifyNativeBuild(candidate,join(root,'engine'),manifest);
}
const denseComponent=process.env.STRATA_Q38_DENSE_COMPONENT_DIR;
const engine=denseComponent ? 'Q38 Dense '+json(join(denseComponent,'engine-component.json')).version : json(engineManifestPath()).version;
function engineManifestPath(){
 if(nativeOnly)return join(candidate,'engine-component.json');
 const dir=join(root,'app/desktop/src-tauri/resources/engine-bundle');
 const folder=readdirSync(dir).filter(n=>existsSync(join(dir,n,'engine-component.json')));
 if(folder.length!==1)throw new Error('Stage exactly one Windows engine package');
 return join(dir,folder[0],'engine-component.json');
}
const controlVersion=read(join(root,'CONTROL_VERSION')).trim();
if(!/^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$/.test(controlVersion))throw new Error('Invalid Control release version');
verifyHost(join(root,'app/host'));
const uiBuild=json(join(root,'app/host/dist/release-build.json'));
if(uiBuild.recipe?.nodeVersion!=='24.22.3'||uiBuild.recipe?.publicPackage!==true||uiBuild.recipe?.publicAssetCommit!=='03f11e2d6adc319ea21e9a1d5820a99cd3767257')throw new Error('Rebuild with the public-package assets and system-font policy');
if(Object.keys(uiBuild.assets).some(name=>/gtwalsheim/i.test(name)))throw new Error('Unqualified supplied font in the release UI');
for(const name of ['icon.png','icon.ico'])if(sha256(join(root,'app/desktop/src-tauri/icons',name))!==uiBuild.recipe.publicAssets?.[name])throw new Error('Stage the approved public shell icon before bundling');
const nsis=json(join(root,'app/desktop/src-tauri/tauri.conf.json')).bundle?.windows?.nsis;
if(nsis?.headerImage||nsis?.sidebarImage)throw new Error('Unqualified supplied installer artwork');
const shellConfig=json(join(root,'app/desktop/src-tauri/tauri.conf.json'));
function verifySeparateWindowsRuntimes(release){
 // Two fork contracts are valid: the manual unsigned release the tag workflow
 // publishes (setup + portable + SHA256SUMS) and the older separate-runtimes set.
 const manual=[`Strata-${product}-windows-x64-setup.exe`, `Strata-${product}-windows-x64-portable.zip`, 'SHA256SUMS'];
 const separate=[`Strata-v${product}-windows-x64-setup.exe`, `Strata-Dense-v${product}-windows-x64-cuda13.zip`,
               `Strata-Q4-Lite-v${product}-windows-x64-cuda13.zip`,
               `Strata-SafeConstellations-v${product}.zip`,'SHA256SUMS'];
 const declared=JSON.stringify(release.assets);
 if(release.product_version!==product||release.terminal_version!==product||release.control_version!==controlVersion||
    release.tag!=='v'+product||(declared!==JSON.stringify(manual)&&declared!==JSON.stringify(separate)))
  throw new Error('Unexpected Windows release assets');
 const mappings={'../../host/dist':'host/dist','../../host/server':'host/server',
  '../../host/package.json':'host/package.json','../../host/hakua-chatbot.enabled':'host/hakua-chatbot.enabled',
  'resources/node':'node','resources/control':'control','resources/harness':'harness','resources/notices':'notices'};
 const bundled=shellConfig.bundle.resources;
 if(shellConfig.bundle.externalBin?.length||Object.keys(bundled).length!==Object.keys(mappings).length)
  throw new Error('Unexpected Windows payload or sidecar');
 const binaries=[];
 for(const [src,dst] of Object.entries(mappings)){
  if(bundled[src]!==dst)throw new Error('Missing or changed Windows resource mapping: '+src);
  const dir=resolve(resources,'..',src),entry=lstatSync(dir);
  if(entry.isSymbolicLink())throw new Error('Linked Windows resource: '+src);
  if(src==='../../host/package.json'||src==='../../host/hakua-chatbot.enabled'){
   if(!entry.isFile())throw new Error('Missing Windows resource file: '+src);
   continue;
  }
  for(const file of files(dir,()=>false)){
   const name=dst+'/'+relative(dir,file).replaceAll('\\','/');
   if(/(^|\/)(engine-bundle|local-backends)(\/|$)/i.test(name))throw new Error('Embedded Windows runtime: '+name);
   if(/\.(exe|dll|pyd|node|msi|so|lib|dylib|7z|zip|rar|gguf|ggml|bin|wasm|tgz|gz|sys|com|scr)$/i.test(name))
    binaries.push(name+' '+sha256(file));
  }
 }
 // SHA-256 of LF-joined, sorted "resource/path digest" records from the verified
 // v0.12.7 payload. Its 194 binaries and archives contain no inference runtime.
 // Reviewed 2026-12-19 against the 193-member record 8290fd6a…: Control restaged
 // from the current Terminal sources, speech.cpp upgraded 0.18.1 -> 0.19.0,
 // rustxng.exe and corresponding-source.tar.gz restaged 2026-12-18, and one added
 // member, harness/speech/speech.lib (a static import library, not a runtime binary).
 const digest=createHash('sha256').update(binaries.sort().join('\n')).digest('hex');
 if(binaries.length!==194||digest!=='1fb36b732218c21236624e96849ce96b3dbcc20da60f21adeae01b1234b1c27c')
  throw new Error('The Windows binary and archive inventory changed');
 console.log('Verified Windows resource mappings and all 194 binary and archive digests');
}
if(process.platform==='win32')for(const name of ['engine-bundle','local-backends'])if(shellConfig.bundle?.resources?.['resources/'+name])throw new Error('The Windows app must distribute GPU runtimes as a separate engine component');
if(JSON.stringify(shellConfig.plugins?.updater?.endpoints)!==JSON.stringify(['https://github.com/zapabob/Strata/releases/latest/download/latest.json']))throw new Error('The Hakua shell must use the fork update endpoint');
for(const name of ['app/host/package.json','app/desktop/package.json']) if(json(join(root,name)).version!==product) throw new Error(`Product version mismatch: ${name}`);
const terminal=join(root,'terminal');  // new layout: the Terminal lives under terminal/, staged Control mirrors its top level
const appPath=(...parts)=>[terminal,join(root,'engine'),root].map(base=>join(base,...parts)).find(p=>existsSync(p))??join(root,...parts);
for(const name of ['strata_cli','strata_control','serve']) verifyTree(join(terminal,name),join(control,name));
for(const name of ['strata.py','requirements.txt','requirements-monitor.txt','setup.py']) if(sha256(join(terminal,name))!==sha256(join(control,name))) throw new Error(`Stale Control: ${name}`);
for(const path of files(join(control,'tools')).filter(path=>path.endsWith('.py'))) {
 const name=relative(control,path).replaceAll('\\','/');
 const source=appPath(name);
 if(!existsSync(source) || sha256(source)!==sha256(path)) throw new Error(`Stale Control tool: ${name}`);
}
for(const name of ['hakua_hermes_memory_stack.py','strata_memory_mcp.py']) if(!existsSync(join(control,'tools',name))) throw new Error(`Missing Hakua tool: ${name}`);
const vectorProvenance=verifyControlData(terminal,control),qwenLicenseHash=vectorProvenance.license.sha256;
const notices=join(resources,'notices'),noticeRecord=json(join(notices,'NOTICES.json'));
if(noticeRecord.schema!==1||!noticeRecord.files||!Object.keys(noticeRecord.files).length)throw new Error('Stage the third-party notices');
for(const name of ['Strata-MIT.txt','ggml-MIT.txt','NVIDIA-EULA.txt','NVIDIA-LICENSE.txt','Node-LICENSE.txt','Microsoft-VisualStudio-Community-2022.docx','Microsoft-Build-Tools-2022.docx','Microsoft-Visual-C-Runtime-2015-2022.docx','Qwen-Community-License-1.0.txt'])if(!noticeRecord.files[name])throw new Error('Missing third-party notice: '+name);
const noticeNames=files(notices).map(path=>relative(notices,path).replaceAll('\\','/')).filter(name=>name!=='NOTICES.json' && name!=='.gitignore').sort();
if(JSON.stringify(noticeNames)!==JSON.stringify(Object.keys(noticeRecord.files).sort()))throw new Error('Third-party notice membership changed');
for(const name of noticeNames)if(sha256(join(notices,name))!==noticeRecord.files[name])throw new Error('Third-party notice changed: '+name);
const libstrixNotice=join(root,'engine/third_party/libstrix/NOTICE.md');
if(existsSync(libstrixNotice)&&noticeRecord.files['libstrix-NOTICE.md']!==sha256(libstrixNotice))throw new Error('Missing or stale upstream libstrix attribution');
if(JSON.stringify(noticeRecord.microsoftSources)!==JSON.stringify(json(join(root,'tools/packaging/microsoft-2022-notice-sources.json'))))throw new Error('Pinned Microsoft notice provenance changed');
if(JSON.stringify(noticeRecord.qwenSource)!==JSON.stringify(vectorProvenance.license)||sha256(join(notices,'Qwen-Community-License-1.0.txt'))!==qwenLicenseHash)throw new Error('Missing or changed Qwen notice');
if(sha256(join(notices,'README.md'))!==sha256(join(root,'tools/packaging/hakua-third-party-notices.md')))throw new Error('Stale third-party notice index');
const bundle=json(join(control,'BUNDLE.json'));
if(bundle.version!==controlVersion || read(join(control,'VERSION')).trim()!==controlVersion) throw new Error('Stale Control package version');
if(bundle.installed?.['hakua-memory']!=='0.5.1') throw new Error('Missing locked Hakua-memory runtime');
const py=process.platform==='win32'?join(control,'python/python.exe'):join(control,'python/bin/python3');
const probe=spawnSync(py,['-I','-B','-c',[
  'from importlib.metadata import version',
  'from importlib.resources import files',
  'from hakua_memory.composite import CompositeMemory',
  'from hakua_memory.ebbinghaus.store import EbbinghausMemoryStore',
  "assert version('hakua-memory') == '0.5.1'",
  'assert callable(EbbinghausMemoryStore.remember) and callable(CompositeMemory.for_identity)',
  "assert files('hakua_memory').joinpath('data', 'memory45_scopes.json').is_file()",
].join('\n')],{encoding:'utf8',timeout:30000,windowsHide:true});
if(probe.error || probe.status!==0) throw new Error(`Hakua runtime probe failed: ${probe.error??probe.stderr}`);
if(!existsSync(join(root,'app/host/hakua-chatbot.enabled'))) throw new Error('Missing Hakua enable marker');
const harness=join(resources,'harness'),harnessBundle=json(join(harness,'BUNDLE.json'));
// Reviewed integration revision, documented in docs/work/IMPLEMENTATION_STATUS.md.
if(harnessBundle.commit!=='571902028a75c64c1d767f4ae5fd099485f0ddf0')throw new Error('Stage the reviewed Harness source revision');
const patch=harnessBundle.patches?.find(item=>item.id===HARNESS_BUDGET_PATCH.id);
if(!patch || patch.beforeSha256!==HARNESS_BUDGET_PATCH.beforeSha256 || patch.afterSha256!==sha256(join(harness,HARNESS_BUDGET_PATCH.file)))throw new Error('Stale Harness output-budget patch');
for(const specification of [HARNESS_SEARCH_PATCH,HARNESS_MCP_SESSION_PATCH]) {
 const recorded=harnessBundle.patches?.find(item=>item.id===specification.id);
 if(!recorded || Object.entries(specification).some(([key,value])=>recorded[key]!==value) || recorded.afterSha256!==sha256(join(harness,specification.file)))throw new Error('Stale Harness patch: '+specification.id);
}
if(missingHarnessImports(harness).length)throw new Error('Missing Harness runtime dependencies');
if(process.platform==='win32') {
 verifyIrodori(join(harness,'irodori-cpu'));
 const speech=join(harness,'speech'),source=json(join(import.meta.dirname,'speech-source.json'));
 if(source.sha256!==SPEECH_SHA256 || sha256(join(speech,'speech.exe'))!==SPEECH_SHA256 ||
    JSON.stringify(json(join(speech,'SOURCE.json')))!==JSON.stringify(source) ||
    !read(join(control,'strata_cli/tts.py')).includes(SPEECH_SHA256))throw new Error('Stage the verified speech.cpp bundle');
 for(const [name,hash] of Object.entries(source.licenses))
   if(sha256(join(speech,name.replaceAll('/','-')+'.txt'))!==hash)throw new Error('Speech attribution changed: '+name);
 const speechVersion=spawnSync(join(speech,'speech.exe'),['--version'],{encoding:'utf8',timeout:15000,windowsHide:true,env:{...process.env,PATH:join(process.env.SystemRoot??'C:/Windows','System32')}});
 if(speechVersion.status!==0 || !(speechVersion.stdout+speechVersion.stderr).includes('speech.cpp '+source.version))throw new Error('Speech version check failed');
 const search=join(harness,'rustxng'),searchSource=json(join(search,'SOURCE.json'));
 if(searchSource.version!==RUSTXNG_VERSION || searchSource.profile!=='full' || searchSource.sourceCommit!=='883a3c6e7d8c4286de65f249738b3e821ff3d5fb' || sha256(join(search,'rustxng.exe'))!==RUSTXNG_SHA256)throw new Error('Stage the pinned RustXNG Full distribution');
 for(const name of ['LICENSE','NOTICE','corresponding-source.tar.gz'])if(!searchSource.files?.[name] || sha256(join(search,name))!==searchSource.files[name].sha256)throw new Error('RustXNG source or attribution changed: '+name);
 const node=join(resources,'node/node.exe');
 if(sha256(join(resources,'node/LICENSE'))!=='ed34dd8e3f0a78dbaf00d0444ce8e285b015b765379c2e17880455f70370f8e9')throw new Error('Stage the official Node 24.22.3 licence');
 // nodejs.org/dist/v24.22.3/SHASUMS256.txt: win-x64/node.exe.
 if(sha256(node)!=='86fc4785327db5f5c7558dc6156c543b433c313e813a222e088086222ab4afa6')throw new Error('Stage the verified Node 24.22.3 Windows runtime');
 const nodeProbe=spawnSync(node,['--version'],{encoding:'utf8',timeout:15000,windowsHide:true});
 if(nodeProbe.status!==0||nodeProbe.stdout.trim()!=='v24.22.3')throw new Error('Bundled Node runtime version mismatch');
 const release=json(join(root,'docs/data/release.json'));
 if(nativeOnly||product==='0.11.19'||release.assets?.some(name=>name.startsWith('Strata-Dense-'))){
  verifySeparateWindowsRuntimes(release);
 } else {
 const runtimes=Object.keys(LOCAL_BACKENDS).map(choice=>({choice}));
 const dualRoot=process.env.STRATA_PRISM_DUAL_ROOT;
 if(dualRoot)runtimes.push({choice:'PrismML',componentsDir:dualRoot});
 for(const {choice,componentsDir} of runtimes) {
  const staged=findLocalBackend(choice,{installRoot:resources,componentsDir});
  if(componentsDir&&staged?.componentRuntimeSha256!==PRISM_DUAL_SHA256)throw new Error('Missing the dual-SM PrismML companion');
  // The Windows installer omits these archives. Staging may point at a
  // previously verified archive root; resolve only that root before hashing.
  const directory=staged&&realpathSync(dirname(staged.path));
  const binary=directory?{...staged,path:join(directory,'llama-server.exe'),manifestPath:join(directory,'runtime.json')}:null;
  const manifest=await verifyLocalBackend(binary,choice);
  if(manifest.version!==LOCAL_BACKENDS[choice].packageVersion)throw new Error(`Stale ${choice} runtime version`);
  if(choice==='TurboQuant' && (JSON.stringify(manifest.cacheTypesK)!==JSON.stringify(['f16','bf16','q8_0','q4_0']) || JSON.stringify(manifest.cacheTypesV)!==JSON.stringify(['f16','bf16','q8_0','q4_0','turbo2','turbo3','turbo4'])))throw new Error('Stage the TurboQuant runtime with independently qualified K/V capabilities');
  const probe=spawnSync(binary.path,['--version'],{encoding:'utf8',timeout:30000,windowsHide:true,env:{...process.env,PATH:join(process.env.SystemRoot??'C:/Windows','System32')}});
  if(probe.error||probe.status!==0||!((probe.stdout+probe.stderr).match(/\b[0-9a-f]{7,40}\b/gi)??[]).some(value=>manifest.source.commit.startsWith(value.toLowerCase())))throw new Error(`Bundled ${choice} executable does not match its source revision`);
 }
 }
  // The Windows installer does not bundle the GPU engine. For the reviewed
  // portable Q38 preview, verify the exact companion payload.
  // SIGNATURE VERIFICATION REMOVED by user decision 2026-11-22: this fork ships
  // rebuilt/unsigned engines (0.6.4, 9B, Inkling-2) and there is no signing key.
  // The bundled public-key signature check is replaced by the manifest-pinned
  // SHA-256 digest below plus e.verify(full=True) file-by-file digests.
  const preview=process.env.STRATA_Q38_PREVIEW_COMPONENT_DIR;
  if(denseComponent && preview)throw new Error('Choose one GPU companion');
  if(denseComponent) {
   // This release ships only the signed Q38 component, independently of the ordinary engine.
   const folder=realpathSync(resolve(denseComponent));
   // An independently versioned signed companion can be reused. Verify every
   // input against its frozen source tree using this checkout’s verifier.
   const denseSources=realpathSync(resolve(process.env.STRATA_Q38_DENSE_SOURCE_ROOT || root));
   const verify=[
    'import sys, pathlib, json, runpy',
    'sys.path.insert(0,sys.argv[1])',
    'from strata_control import engine_component as ec, shape_engine as se',
    'folder=pathlib.Path(sys.argv[2])',
    'c=ec.read_manifest_any(folder)',
    'assert c.shape=="qwen38_dense" and c.entrypoint=="strata-q38.exe" and c.backend=="cuda"',
    'assert ec.verify_signature(c)=="verified"',
    'ec.verify(c,full=True)',
    'assert se._test_start(c.exe,shape=c.shape)[0]',
    'record=json.loads((folder/"q38-build.json").read_text(encoding="utf-8"))',
    'assert record["releaseQualified"] is False and record["sha256"]==ec._sha256(c.exe)',
    'assert record["sources"]==runpy.run_path(sys.argv[3])["sources"](pathlib.Path(sys.argv[4]))',
   ].join('\n');
   const checked=spawnSync(py,['-I','-B','-c',verify,control,folder,join(root,'tools/packaging/package_q38_dense.py'),denseSources],{encoding:'utf8',timeout:180000,windowsHide:true});
   if(checked.error||checked.status!==0)throw new Error('Failed Q38 package signature, source or launch check: '+(checked.error??checked.stderr));
   console.log('Verified signed Q38 Dense component, compiled inputs, CUDA runtime and geometry');
  } else if(preview) {
   const folder=resolve(preview), manifestPath=join(folder,'engine-component.json');
   const verify="import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); from strata_control import engine_component as e; c=e.read_manifest_any(Path(sys.argv[2])); e.verify(c,full=True); print(len(c.files))";
   const checked=spawnSync(py,['-I','-B','-c',verify,control,folder],{encoding:'utf8',timeout:900000,windowsHide:true});
   if(checked.error||checked.status!==0||checked.stdout.trim()!=='155')throw new Error(`Q38 preview payload verification failed: ${checked.error??checked.stderr}`);
   const run=spawnSync(join(folder,'strata-q38.exe'),['--version'],{encoding:'utf8',timeout:15000,windowsHide:true});
   if(run.error||run.status!==0||!run.stdout.includes('SM120 cudart=13050 cublas=131000'))throw new Error('Q38 preview version probe failed');
   console.log('Verified the Q38 preview companion payload (155 files, digest-based)');
  } else {
  // The staging recipe may link this one package root; payload members remain strict and digest-bound below.
  const folder=realpathSync(resolve(engineManifestPath(),'..'));
 const manifest=verifyEngine(folder,engine,nativeOnly?json(engineManifestPath()).id:undefined);
 const nativeSource=verifyNativeBuild(folder,join(root,'engine'),manifest,nativeOnly?{}:{
  sourceRoot:process.env.STRATA_NATIVE_SOURCE_ROOT,
  sourceCommit:process.env.STRATA_NATIVE_SOURCE_COMMIT,
  manifestSHA256:process.env.STRATA_NATIVE_MANIFEST_SHA256,
 });
 if(nativeSource.sourceCommit) {
  // SIGNATURE VERIFICATION REMOVED by user decision 2026-11-22 (no signing key;
  // unsigned rebuilt engines). verifyNativeBuild above still checks the pinned
  // source commit and file digests, which remain the integrity check.
  console.log('Verified separate native source (digest-based): '+JSON.stringify(nativeSource));
 }
 const run=spawnSync(join(folder,manifest.entrypoint),['--version'],{encoding:'utf8',timeout:15000,windowsHide:true});
  if(run.error || run.status!==0 || !run.stdout.includes(engine)) throw new Error('Bundled executable version does not match engine manifest');
  }
}
// The component launcher does not start the Tauri Host, so a native-only release starts the
// packaged Host itself (host-qualification.mjs) and reports what it observed: the startup lock
// taken, a second launch refused, a feature endpoint answered, a clean stop. Never inherited.
if(nativeOnly)console.log(`PASS native-only packaged Host: ${await qualifyPackagedHost({root,resources})}`);
else console.log(`Release payload verified: Hakua ${product}, engine ${engine}, Control ${controlVersion}`);