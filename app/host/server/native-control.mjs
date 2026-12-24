import {vectorIdentity} from './control-vector.mjs';
import {createRunObservation,requestedFromNativeConfig,observationEnabled} from './lifecycle-observation.mjs';
import {applyProjection,projectionRequested,PROJECTION_KEY} from './refusal-projection.mjs';
import {resolveAuto} from './auto-steering.mjs';
import {admitSteering,steeringArgs,steeringDefault} from './activation-steering.mjs';
import { createServingSettings, storedServingValues } from './native-serving-settings.mjs';
import {admitQ36LegacyPhysical} from './q36-run-contract.mjs';
import {bindQ36Launch,followQ36,projectQ36Launch} from './native-q36-launch.mjs';
import { nativeServingPolicy, applyOrdinaryKv, persistOrdinaryKv } from './native-serving-policy.mjs';
import {deepseekRuntime} from './deepseek-runtime.mjs';
import { dsEngineArgs, dsUserArgs } from './native-ds-args.mjs';
import { recordSuccess, forgetSuccess } from './serve-lifecycle.mjs';
import { configureDesktopMemory } from './hakua-desktop.mjs';
import { openLoopbackUrl } from './open-loopback.mjs';
/** Native Strata control plane. All user actions are explicit; opening the UI only reads state. */
import {missingFilesError,missingNames} from './missing-files.mjs';
import { createJobStore } from './native-job-store.mjs';
import { isHy4, isHy4Family, isHy4Gguf, isHy4GgufModel, hy4VisionShard, withoutHy4Vision, withoutHy4GgufDrafting } from './hy4.mjs';
import { INKLING_ARCH, isInkling, isInklingFamily, inklingVisionShard, withoutInklingVision, resolveInklingExpertCacheDir, sc117RunContext, withInklingContext } from './inkling.mjs';
import { configContextLimit } from './dsv41-context.mjs';
import { ling32ReserveArgs, isLing32, isLing32Family, ling32VisionShard, LING32_ARCH, LING32_MTP_KEY, LING32_MTP_FILE, LING32_MTP_MODE_KEY, ling32MtpChoice, ling32MtpPatch, ling32SkipChoice, ling32WithSkip, withoutLing32Skip, LING32_SKIP_FLAG, LING32_SKIP_MEDIUM, LING32_SKIP_CHOICES, LING32_READY_S, LING32_DRAIN_S } from './ling32.mjs';
import { nemochonkRamKeepGib, nemochonkOwnRamKeep, nemochonkVisionSync, nemochonkNormalized, nemochonkPictureArgs, nemochonkVisionDevice, nemochonkDraftingOn, nemochonkVisionPatch, nemochonkPicturesCard, isNemochonk, isNemochonkFamily, nemochonkMtpChoice, nemochonkMtpPatch, nemochonkVisionShard, NEMOCHONK_ARCH, NEMOCHONK_DMTP5_KEY, NEMOCHONK_DMTP5_FILE, NEMOCHONK_READY_S, NEMOCHONK_DRAIN_S, nemochonkEffortChoice, nemochonkEffortPatch } from './nemochonk.mjs';
import { isGlimmer, GLIMMER_ARCH, GLIMMER_DRAFT_KEY, GLIMMER_DFLASH_FILE, GLIMMER_VISION_KEY, GLIMMER_VISION_DEVICE_KEY, GLIMMER_ENGRAM_CORR_KEY, GLIMMER_DSV41_SHARD3_KEY, GLIMMER_QSA_INDEX_KEY, glimmerVisionDevice, glimmerPicturesCard, glimmerVisionPatch, glimmerPictureArgs, glimmerMtpChoice, glimmerMtpPatch, glimmerEffortChoice, glimmerEffortPatch } from './glimmer.mjs';
import { isDsv41, DSV41_ARCH, DSV41_DSPARK_KEY, DSV41_DSPARK_FILE, DSV41_VISION_KEY, DSV41_VISION_DEVICE_KEY, dsv41VisionDevice, dsv41PicturesCard, dsv41VisionPatch, dsv41PictureArgs, dsv41MtpChoice, dsv41MtpPatch, dsv41EffortChoice, dsv41EffortPatch } from './dsv41.mjs';
import { isQwen4, isQwen4Family, QWEN4_ARCH, QWEN4_MTP_KEY, QWEN4_MTP_FILE, QWEN4_MTP_MODE_KEY, qwen4MtpChoice, qwen4MtpPatch, qwen4EffortChoice, qwen4EffortPatch, qwen4LoopChoice, qwen4LoopPath, qwen4WithLoop, qwen4WithoutStaleLoop, QWEN4_LOOP_CHOICES, qwen4LoopReadyFor, qwen4ParallelFor, qwen4MtpReadyFor, qwen4VisionReadyFor, withoutQwen4Vision, QWEN4_LOOP_MISSING, QWEN4_READY_S, QWEN4_DRAIN_S, qwen4RamReserveArgs, qwen4VramReserveArgs } from './qwen4.mjs';
import {denseConfig,denseRunConfig} from './q38-dense-contract.mjs';
import { isNativeStrata, isNativeStrataFamily, nativeStrataVisionShard, withoutNativeStrataVision } from './native-strata.mjs';
import { metricsPowerW, noteEnginePower } from './energy-meter.mjs';
import { spawn } from 'node:child_process';
import {chooseParallel,applyParallel,withoutParallel,FALLBACK_NOTE} from './native-parallel.mjs';
import { randomBytes, randomUUID, createHash } from 'node:crypto';
import { existsSync, readdirSync, readFileSync, writeFileSync, mkdirSync, realpathSync, copyFileSync, renameSync, rmSync, statfsSync, unlinkSync, chmodSync, statSync, accessSync, constants } from 'node:fs';
import { join, resolve, dirname, basename, sep, relative, isAbsolute } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer } from 'node:net';
import { draftingHint, NATIVE_FIELDS, APP_OWNED_FIELDS, withoutDraftLayer, withPromptCacheSpread, withoutPromptCacheSpread, resolveDrafter, validateNativeSettings, validateMcpServers, publicMcpServers, publicNativeEnv, restoreNativeEnv, mergeEnvChanges, speedSwitchRows } from './native-settings.mjs';
import { validModelPort } from './ports.mjs';
import { resourceSettings, saferStart, reserveChoice, validRamReserve, withRamReserve, launchBudgetArgs, engineVersionOfExe } from './native-resources.mjs';
import { USER_KEY, capture as captureUserArgs, flagValue, merge as mergeUserArgs, setFlag as setUserFlag, stamped as stampedUserArgs } from './native-user-args.mjs';
import { resolvePython, venvPython } from './python-resolver.mjs';
import os from 'node:os';
import { markPictures, runtimeVision, qwen4ReadsWithASection } from './native-vision.mjs';
import { componentsDirectory, installerEnvironment, controlEnvironment, sourceServerEnvironment, UPDATE_LOCK_HELD } from './control-runtime.mjs';
import { createEngineStep } from './engine-step.mjs';
import { dataFolderFromPick, isDriveRoot, makeFolder, rememberDataFolder, syncDataFolder, terminalSettingsFile } from './model-folder.mjs';
import { createAutoTune, withTuneConfig } from './native-autotune.mjs';
import { plainError, PHASE_TEXT, UPDATE_WAITING_FOR_LOCK, APP_UPDATER_NOT_READY, APP_CHECK_FAILED, CONTROL_UPDATED } from './update-messages.mjs';
import { checkAndParseRunConfig, checkRunConfig, describeIssues } from './run-config-check.mjs';
import { openTextFile } from './open-text-file.mjs';
import { customLabel } from './local-models.mjs';
import { notFinishedText, readShellFailure, removeShellFailure } from './app-update-failure.mjs';
import { markEngine, engineRefusal } from './engine-version.mjs';
import { friendlyModelName } from './model-names.mjs';
import { parseSaved as parseRoles, mirror as mirrorRoles } from './gpu-roles.mjs';
import { slotCacheMib } from './slot-cache-policy.mjs';
import { announcedContext, effectiveContext, announcedContextNote } from './announced-context.mjs';

const ROOT=resolve(dirname(fileURLToPath(import.meta.url)),'..');

/* A Qwen4 drafter install also rewrites its run config. Use the existing context instead of asking Setup for its default. */
/** #9852: the folder of the model's own files for the installer's --gguf-dir when the app fetches the MTP layer. The person's own folder (`own_gguf_dir`) when
 *  setup remembered it; for a Qwen4 .strata tier that Strata converted (<family folder>/main/<tier>/<Tier>.gguf, or metal/<tier>/ on a Mac) the family folder
 *  that holds the tier file, not the conversion's own folder: setup adds main/<tier> or metal/<tier> to the folder it is given, and with the conversion folder
 *  it looked for the tier in metal/compact/metal/compact (and a Mac model was "missing" after every restart). Otherwise the folder of --native, as before. */
export function mtpSourceDir(config,native){
 if(typeof config?.own_gguf_dir==='string'&&config.own_gguf_dir&&existsSync(config.own_gguf_dir))return config.own_gguf_dir;
 if(!native)return undefined;
 const conversion=basename(dirname(dirname(native))).toLowerCase();
 return conversion==='main'||conversion==='metal'?dirname(dirname(dirname(native))):dirname(native);
}
function qwen4DrafterContext(args,config){
 const words=mergeUserArgs(config.args,captureUserArgs(config));
 // Match the context flag order in terminal/strata_control/models.py.
 for(const value of [args.context,flagValue(words,'--max-ctx'),flagValue(words,'--max-context'),flagValue(words,'--ctx')]){
  if(!/^\d+$/.test(String(value??'')))continue;
  const context=Number(value);
  if(Number.isSafeInteger(context)&&context>0)return context;
 }
}
/** The owner-approved words (11-15) when the draft layer cannot be downloaded offline and no other drafter runs: the Terminal's strata_control/drafting.py MTP_OFFLINE_NOTE. */
export function assertUpdateOrigin(remote){
 if(typeof remote!=='string'||!/^https:\/\/github\.com\/zapabob\/Strata(?:\.git)?(?:\r?\n)?$/.test(remote))throw new Error('The native installation must use https://github.com/zapabob/Strata to update here.');
}
export const MTP_OFFLINE_NOTE="There is no internet connection, so the draft layer can't be downloaded now. The model starts without it.";
/** FIX-APP A3: while the drafter (DFlash2, about 1.2 GB) is fetched during the first "Tune & start chatting" (or any load that fetches it), the step says so in plain words, with the size
 *  in `details` as soon as Control's plan names it and the running figures after that. Control's own words for the other steps (checking, packing) stay. */
export const DRAFTER_DOWNLOAD_SUMMARY='Downloading a small helper that makes answers faster. This happens once.';
export function drafterDownloadStart(job,drafts){
 job.summary=DRAFTER_DOWNLOAD_SUMMARY;
 const gb=Number(drafts?.gb);job.details=Number.isFinite(gb)&&gb>0?`${gb.toFixed(1)} GB`:undefined;
}
export function drafterProgress(job,emit){
 return event=>{if(event.event==='progress'&&job.state==='running'){
  job.summary=/^downloading/i.test(String(event.step??''))?DRAFTER_DOWNLOAD_SUMMARY:event.step;
  job.details=event.total>1&&event.done<event.total?`${(event.done/1e9).toFixed(2)} of ${(event.total/1e9).toFixed(2)} GB`:undefined;emit();}};
}
/** `args` without `--vision` and the picture word that follows it (the Qwen engine's --vision stands alone; an older config may carry a value). */
const PICTURE_WORDS = new Set(['on', 'off', 'yes', 'no', 'gpu', 'cpu', 'none']);
function withoutVisionFlag(args) {
  const list = (Array.isArray(args) ? args : []).map(String), out = [];
  for (let i = 0; i < list.length; i++) {
    if (list[i] === '--vision') { if (i + 1 < list.length && PICTURE_WORDS.has(list[i + 1].toLowerCase())) i++; continue; }
    out.push(list[i]);
  }
  return out;
}
/* What the load says when the server had to start the normal layer split because the all-cards split engine would not come up (the engine's own reason stays in its log). */
const SPLIT_FELL_BACK='The all-cards split engine could not start, so the normal layer split runs.';
const safeId=value=>typeof value==='string'&&/^[a-z0-9](?:[a-z0-9_-]|\.(?!\.)){0,79}$/i.test(value);   /* a dot inside the name: deepseek-v4.1-flash-ist-das-2.00bpw */
const busy=requests=>requests.some(r=>['queued','generating'].includes(r.state));
function readJson(path,fallback={}){try{return JSON.parse(readFileSync(path,'utf8').replace(/^\uFEFF/,''));}catch{return fallback;}}

/* Saved combined KV for the ordinary Flash-Next families, not an observed engine precision. */
function savedKv(config,model,catalog){
 const family=catalog?.families?.find(f=>(f.sizes??[]).some(s=>s.id===model))?.family;
 if(!['qwen','swift','coder','unsloth','gyro'].includes(family)||(config.arch&&config.arch!=='qwen4exp'))return undefined;
 for(const args of [config.args,config[USER_KEY]])if(args!==undefined&&(!Array.isArray(args)||args.some(a=>typeof a!=='string')))return undefined;
 /* Match buildConfig's captured user options over args; generate.cpp takes the last repeated --kv. */
 const args=mergeUserArgs(config.args,captureUserArgs(config)),at=args.lastIndexOf('--kv'),value=at<0?undefined:args[at+1];
 return ['fp16','int8','q4_0','k8v4'].includes(value)?value:undefined;
}

const INKLING_FAMILY='inkling-2-mini';
const INKLING_DISK_PINS={
 'SQ-20':[['Inkling-2-Mini-SQv2-20.strata',19374768128],['Inkling-2-Mini-SQ-20.strata',19346685952]],
 'SQ-15':[['Inkling-2-Mini-SQ-15.strata',14348316672]],
 'SQ-10':[['Inkling-2-Mini-SQ-10.strata',10471526400]],
 'GSQ-RCO-IQ3_S':[['Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf',11425259648]],
 'UD-Q4_K_XL':[['Inkling-2-Mini-UD-Q4_K_XL.gguf',17629760736],['Inkling-2-Mini-UD-Q4_K_XL.gguf',17629759456]],
};
const INKLING_VISION_PINS=[['Inkling-2-Mini-Vision-v2.strata',636551168],['Inkling-2-Mini-Vision.strata',636526592]];
const INKLING_DFLASH2_PINS=[551600700,989975616];
function hasExactFile(dir,name,size){try{const st=statSync(join(dir,name));return st.isFile()&&st.size===size&&!existsSync(join(dir,name+'.part'));}catch{return false;}}
export function markLocalFilesOnDisk(catalog,folder){
 if(!catalog?.families||!folder)return catalog;
 const dirs=[join(folder,INKLING_FAMILY),join(folder,'models',INKLING_FAMILY),join(folder,'Models',INKLING_FAMILY)];
 const inkDir=dirs.find(d=>{try{return statSync(d).isDirectory();}catch{return false;}});
 if(!inkDir)return catalog;
 const hasVision=INKLING_VISION_PINS.some(([n,sz])=>hasExactFile(inkDir,n,sz));
 const hasDflash2=INKLING_DFLASH2_PINS.some(sz=>hasExactFile(inkDir,'dflash2.safetensors',sz));
 return {...catalog,families:catalog.families.map(f=>f.family!==INKLING_FAMILY?f:{...f,sizes:(f.sizes??[]).map(s=>{
  if(s.installed||s.files_on_disk!==undefined)return s;
  const pins=INKLING_DISK_PINS[s.model];
  const hit=pins?.find(([n,sz])=>hasExactFile(inkDir,n,sz));
  if(!hit)return s;
  const remBytes=(hasVision?0:636551168)+(hasDflash2?0:551600700);
  return {...s,files_on_disk:true,local_files_path:join(inkDir,hit[0]),remaining_download_gb:Math.round((remBytes/1e9)*10)/10};
 })})};
}

/** The plain words for "no usable engine": the model still downloads, but loading needs the engine (owner decision 2026-10-18). */
export const ENGINE_NOT_RECOGNISED='Strata didn’t recognise an engine for this computer. The model is downloaded, but it can’t run until the right engine is installed. Open Settings → About.';
/** Normalize a run-config api_key (string, comma list, or array) to distinct non-empty strings. */
export function nativeApiKeyList(value){
  if(value==null||value==='')return [];
  if(Array.isArray(value))return [...new Set(value.map(v=>String(v).trim()).filter(Boolean))];
  return [...new Set(String(value).split(',').map(s=>s.trim()).filter(Boolean))];
}

/**
 * Choose the Host instance key and the api_key list written into the run config.
 * Default path: one fresh Host key (previous behaviour).
 * When hakua_harness.enabled is true: keep each principal key from its key_env,
 * keep any other configured keys, and add a distinct Host key that is never a
 * memory principal. The returned key is always the Host-only key.
 */
export function applyNativeApiKeys(cfg,env=process.env){
  const fresh=()=>randomBytes(32).toString('hex');
  const harness=cfg?.hakua_harness;
  if(!(harness&&harness.enabled===true)){
    const key=fresh();
    cfg.api_key=key;
    return key;
  }
  if(typeof harness!=='object'||Array.isArray(harness)||!Array.isArray(harness.users)){
    throw new Error('hakua_harness requires enabled and users only');
  }
  const principalKeys=[],seen=new Set();
  for(const user of harness.users){
    if(!user||typeof user!=='object'||typeof user.key_env!=='string'||!user.key_env){
      throw new Error('hakua_harness users require principal, key_env, root and optional persona_sha256/persona_max_bytes');
    }
    const value=env[user.key_env]??'';
    if(!value||![...value].every(c=>c.charCodeAt(0)<128)){
      throw new Error('hakua_harness requires a distinct ASCII existing key for every principal');
    }
    if(seen.has(value)){
      throw new Error('hakua_harness requires a distinct ASCII existing key for every principal');
    }
    seen.add(value);
    principalKeys.push(value);
  }
  if(!principalKeys.length)throw new Error('hakua_harness requires users');
  let key=fresh();
  while(seen.has(key))key=fresh();
  const preserved=nativeApiKeyList(cfg.api_key).filter(k=>k!==key);
  cfg.api_key=[...new Set([...principalKeys,...preserved,key])];
  return key;
}

export function createNativeControl({directory,engineLogPollMs,observationProbe,q36CapabilityProbe,refusalCapabilityProbe,requests=()=>[],changed=()=>{},spawnProcess=spawn,fetcher=fetch,modelsDirectory,nativeDataDirectory=value=>value,providersFile=null,beforeUpdate=async()=>{},afterUpdate=async()=>{},beforeLoad=async()=>{},hardwareProbe=()=>[],control=null,ready=null,appUpdater=null,apiKey=()=>null,lockWaitMs=60000,lockPollMs=2000,connectWaitMs=8000,mcpIdleMs=Number(process.env.STRATA_MCP_IDLE_MS??60000),statfsImpl=statfsSync,defaultRepo=process.env.STRATA_NATIVE_REPO??resolve(ROOT,'../../Strata'),resolveInklingScratch=resolveInklingExpertCacheDir}={}){
 mkdirSync(directory,{recursive:true});
 const settingsPath=join(directory,'native-host.json');
 let preferences=readJson(settingsPath,{repo:defaultRepo});
 /* SC117 contexts chosen in the app, kept across Host restarts: a run-only context must not rewrite the model's run config, so it is remembered here. */
 const sc117ContextsPath=join(directory,'native-sc117-contexts.json');
 let sc117Contexts=Object.fromEntries(Object.entries(readJson(sc117ContextsPath)).flatMap(([model,context])=>{
  try{return sc117RunContext(model,INKLING_ARCH,context)===undefined?[]:[[model,context]];}catch{return [];}
 }));
 function ramReserve(){
  const value=preferences.ramReserveGiB;
  return {gib:validRamReserve(value)?value:null};
 }
 function saveRamReserve(gib){
  if(gib!==null&&!validRamReserve(gib))throw new Error('Enter a whole number of GiB above zero, or choose Automatic.');
  const next={...preferences,ramReserveGiB:gib};
  const temp=settingsPath+'.ram-reserve-tmp';
  writeFileSync(temp,JSON.stringify(next,null,2),{mode:0o600});
  renameSync(temp,settingsPath);
  preferences=next;
  return ramReserve();
 }
 /* Preferred model server port (#6475): defaults to automatic (18500+ range) and suppresses fallback probing of port 8080 so Strata does not collide with Spring Boot or other local services. */
 function modelPort(){
  const value=preferences.modelPort;
  return {port:validModelPort(value)?value:null,defaultPort:18500,activePorts:[...instances.values()].map(i=>i.port).filter(p=>Number.isInteger(p))};
 }
 function saveModelPort(port){
  if(port!==null&&!validModelPort(port))throw new Error('Choose a port between 1024 and 65535, or leave it empty for automatic.');
  const next={...preferences,modelPort:port};
  const temp=settingsPath+'.model-port-tmp';
  writeFileSync(temp,JSON.stringify(next,null,2),{mode:0o600});
  renameSync(temp,settingsPath);
  preferences=next;
  disconnect();
  return modelPort();
 }
 /* "Download source" (A20): where a file comes from when Hugging Face and ModelScope hold the same pinned bytes. Control reads download-source.json beside the settings file it is given
    (setup.py source_home(); tools/download_source.py is the one place that knows the format): {"download_source": "auto" | "huggingface" | "modelscope"}; nothing saved = auto. */
 const DOWNLOAD_SOURCES=['auto','huggingface','modelscope'];
 const downloadSourceFile=()=>join(dirname(controlSettingsFile()),'download-source.json');
 function downloadSource(){const saved=String(readJson(downloadSourceFile(),{}).download_source??'').trim().toLowerCase();return {source:DOWNLOAD_SOURCES.includes(saved)?saved:'auto',choices:[...DOWNLOAD_SOURCES]};}
 function saveDownloadSource(value){const word={hf:'huggingface',ms:'modelscope'}[String(value??'').trim().toLowerCase()]??String(value??'').trim().toLowerCase();if(!DOWNLOAD_SOURCES.includes(word))throw new Error('Choose Automatic, Hugging Face or ModelScope.');const file=downloadSourceFile(),temp=file+'.tmp';mkdirSync(dirname(file),{recursive:true});writeFileSync(temp,JSON.stringify({download_source:word}),{mode:0o600});renameSync(temp,file);return downloadSource();}
 /* --prompt-cache-spread (#6469): keeps checkpoints geometrically spaced back through long agent chats so compaction resumes near the cut instead of re-reading from the system prompt. On by default in the packaged desktop app for Flash-Next/Gyro models. */
 function promptCacheSpread(){
  const custom=typeof preferences.promptCacheSpread==='boolean';
  return {enabled:custom?preferences.promptCacheSpread:packaged,customized:custom};
 }
 function savePromptCacheSpread(enabled){
  if(enabled!==null&&typeof enabled!=='boolean')throw new Error('Choose on, off, or default.');
  const next={...preferences};
  if(enabled===null)delete next.promptCacheSpread;
  else next.promptCacheSpread=enabled;
  const temp=settingsPath+'.prompt-cache-spread-tmp';
  writeFileSync(temp,JSON.stringify(next,null,2),{mode:0o600});
  renameSync(temp,settingsPath);
  preferences=next;
  return promptCacheSpread();
 }
 let autoLoadTriggered=false,updateResumeTriggered=false;
 const resumePath=join(directory,'update-resume.json');
 const RESUME_MAX_AGE_MS=2*60*60*1000;
 function normalizeLoadArgs(args,port){
  if(!args?.model)return null;
  return {
   model:String(args.model),
   ...(args.context!==undefined?{context:args.context}:{}),
   ...(args.kv!==undefined?{kv:args.kv}:{}),
   ...(args.lowRam!==undefined?{lowRam:args.lowRam}:{}),
   ...(Array.isArray(args.gpus)?{gpus:[...args.gpus]}:{}),
   ...(args.gpusFromRecommendation!==undefined?{gpusFromRecommendation:args.gpusFromRecommendation}:{}),
   ...(args.gpuRoles&&typeof args.gpuRoles==='object'?{gpuRoles:structuredClone(args.gpuRoles)}:{}),
   ...(Array.isArray(args.layerSplit)?{layerSplit:[...args.layerSplit]}:{}),
   ...(args.vision!==undefined?{vision:args.vision}:{}),
   ...(args.resourceProfile!==undefined?{resourceProfile:args.resourceProfile}:{}),
   ...(args.values&&typeof args.values==='object'?{values:structuredClone(args.values)}:{}),
   ...(Number.isInteger(port)?{port}:{}),
  };
 }
 function captureResumeSnapshot(){
  const live=[...instances.values()].filter(i=>i.status==='ready'||i.status==='loading');
  if(!live.length)return null;
  const list=live.map(i=>i.loadArgs??normalizeLoadArgs({model:i.model,resourceProfile:i.resourceProfile??undefined,vision:i.vision?'yes':'no',gpus:i.gpus?.length?i.gpus:undefined},i.port)).filter(Boolean);
  if(!list.length)return null;
  return {version:1,createdAt:new Date().toISOString(),defaultModel:instances.get(defaultId)?.model??list[0].model,instances:list};
 }
 function writeUpdateResume(){
  const snap=captureResumeSnapshot();
  if(!snap){try{rmSync(resumePath,{force:true});}catch{}return null;}
  try{const temp=resumePath+'.tmp';writeFileSync(temp,JSON.stringify(snap,null,2),{mode:0o600});renameSync(temp,resumePath);return snap;}catch{return snap;}
 }
 function consumeUpdateResume(){
  if(!existsSync(resumePath))return null;
  const snap=readJson(resumePath,null);
  try{rmSync(resumePath,{force:true});}catch{}
  if(!snap||!Array.isArray(snap.instances)||!snap.instances.length)return null;
  const age=Date.now()-Date.parse(String(snap.createdAt??''));
  if(!Number.isFinite(age)||age<0||age>RESUME_MAX_AGE_MS)return null;
  return snap;
 }
 async function reloadFromResumeSnapshot(snap){
  if(!snap?.instances?.length)return;
  for(let idx=0;idx<snap.instances.length;idx++){
   const entry=snap.instances[idx];
   if(!entry?.model||closing)break;
   const installed=snapshot.installed?.models?.find(m=>m.model===entry.model&&m.ready);
   if(!installed||engineRefusal(snapshot.catalog,entry.model,snapshot.engineInfo))continue;
   try{
    const job=operation('load',{...entry,multiple:idx>0});
    const deadline=Date.now()+600000;
    while(Date.now()<deadline&&!closing){
     const cur=jobs.get(job.id);
     if(!cur||cur.state!=='running')break;
     await new Promise(r=>setTimeout(r,400));
    }
   }catch(error){updateLog(`post-update model resume skipped ${entry.model}: ${String(error?.message??error).slice(0,200)}`);}
  }
  if(snap.defaultModel){
   const match=[...instances.values()].find(i=>i.model===snap.defaultModel&&i.status==='ready');
   if(match){defaultId=match.id;emit();}
  }
 }
 /* Opt-in auto-load of the last ready model at startup (default off). */
 function autoLoad(){
  return {enabled:preferences.autoLoadLastModel===true,lastLoaded:preferences.lastLoaded??null};
 }
 function saveAutoLoad(enabled){
  if(typeof enabled!=='boolean')throw new Error('Choose on or off.');
  const next={...preferences,autoLoadLastModel:enabled};
  const temp=settingsPath+'.auto-load-tmp';
  writeFileSync(temp,JSON.stringify(next,null,2),{mode:0o600});
  renameSync(temp,settingsPath);
  preferences=next;
  return autoLoad();
 }
 function forgetServed(model){
  const next={...preferences,served:forgetSuccess(preferences.served,model),forgotten:[...new Set([...(preferences.forgotten??[]),model])]};
  if(next.lastLoaded?.model===model)next.lastLoaded=null;
  const temp=settingsPath+'.forget-tmp';
  writeFileSync(temp,JSON.stringify(next,null,2),{mode:0o600});
  renameSync(temp,settingsPath);
  preferences=next;
  emit();
  return state();
 }
 function noteLastLoaded(args){
  if(!args?.model)return;
  const lastLoaded={model:String(args.model),...(args.resourceProfile?{resourceProfile:String(args.resourceProfile)}:{}),...(args.vision?{vision:String(args.vision)}:{})};
  const next={...preferences,lastLoaded,served:recordSuccess(preferences.served,lastLoaded.model),forgotten:(preferences.forgotten??[]).filter(id=>id!==lastLoaded.model)};
  try{const temp=settingsPath+'.last-loaded-tmp';writeFileSync(temp,JSON.stringify(next,null,2),{mode:0o600});renameSync(temp,settingsPath);preferences=next;}catch{}
 }
 let child=null,seq=0,buffer='',pending=new Map(),definitions=[],refreshing=null,lastRead=0,connecting=null,installStart=null;
 /* QAGUI 0213: until Control has answered once, the state says it is still being asked (`checking`), not that nothing is installed. A failed read during Control's start is read again after a few seconds instead of standing for 45 s; after READ_TRIES failures the answer is final and the error shows. */
 let everRead=false,failedReads=0;const READ_TRIES=4,RETRY_MS=3000;
 let snapshot={available:false,repo:preferences.repo,summary:'Connect a local Strata installation.',catalog:null,installed:null,hardware:null,error:null};
 const instances=new Map(),processes=new Map(),jobs=new Map(),logs=[];
 const savedJobs=readJson(join(directory,'native-jobs.json'),[]);/* An app update ends the app on purpose: the installer replaces it and starts it again. The job that asked for it was saved as running together with the app version it started from (appUpdateFrom); a start that finds a different version knows the update finished, instead of calling it an interrupted operation. */
 const thisAppVersion=()=>process.env.STRATA_APP_VERSION||null;
 /* The job that started an app update is still 'running' when the app ends for the installer; an older host's close() saved it as 'cancelled' (the app update ends the host the normal way on Linux): with appUpdateFrom set, that is the same record (APP-LIN 0.2.14). */
 const closedForAppUpdate=j=>j.state==='running'||j.state==='cancelled'&&typeof j.appUpdateFrom==='string';
 // File timestamps can change independently of installation. Require the recorded target on restart.
 const settledByAppUpdate=j=>closedForAppUpdate(j)&&j.kind==='update-strata'&&
  typeof j.appUpdateFrom==='string'&&!!j.appUpdateFrom&&!!thisAppVersion()&&
  thisAppVersion()!==j.appUpdateFrom&&thisAppVersion()===j.appUpdateTo;
 const neverFinishedAppUpdate=j=>closedForAppUpdate(j)&&j.kind==='update-strata'&&typeof j.appUpdateFrom==='string'&&!!thisAppVersion()&&thisAppVersion()===j.appUpdateFrom;
 for(const j of (Array.isArray(savedJobs)?savedJobs:[]).slice(-12))jobs.set(j.id,{...j,...(settledByAppUpdate(j)?{state:'done',error:null,summary:`Strata is updated to ${thisAppVersion()}.`,finishedAt:new Date().toISOString()}:neverFinishedAppUpdate(j)?{state:'error',error:notFinishedText(j,readShellFailure(process.env.STRATA_APP_UPDATE_FAILURE_FILE,{from:j.appUpdateFrom,to:j.appUpdateTo})),summary:'The app update did not finish',finishedAt:new Date().toISOString()}:j.kind==='load'&&j.state==='cancelling'?{state:'cancelled',summary:'Stopped.',finishedAt:new Date().toISOString()}:j.state==='running'?{state:'error',error:'The host restarted before completion. Check diagnostics, then retry; completed files are kept.',summary:'Interrupted operation'}:{})});removeShellFailure(process.env.STRATA_APP_UPDATE_FAILURE_FILE);/* #10194: the shell's reason was said in the job above; it is said once */
 /* Packaged mode: the app ships Strata Control (control-runtime.mjs). Models are run configs in an install folder, the engine
    comes from the component folder, and a start is `strata runtime start` under the owner runtime. Nothing is installed,
    updated or fetched from here. Without `control` (a source checkout) every path below is the original one. */
 const packaged=!!control;
 /* The auto-tuner and the saved tunings are Strata Control's (`strata tune auto`, `strata presets`): the app runs them and follows their status file. */
 const autotuner=createAutoTune({spawnProcess,workDir:join(directory,'native-tune'),launcher:()=>{if(packaged)return {command:control.control.python,prefix:[control.control.cli],cwd:control.control.dir,env:controlEnvironment(control.control)};const py=python();return {command:py.command,prefix:[...py.args,join(repo(),'strata.py')],cwd:repo(),env:{...process.env,PYTHONUNBUFFERED:'1',PYTHONUTF8:'1',PYTHONIOENCODING:'utf-8'}};}});
 /* In the packaged app the model catalog, the GPU probe and the install job are Control's bundled tools/strata_mcp.py and
    setup.py, run on Control's own Python in the installer's mode (STRATA_CONTROL_INSTALL: no pip, no engine, no compiler).
    The install only runs when the user clicks Download; starting and serving (control.start) keep STRATA_NO_ACQUIRE. */
 const defaultInstall=()=>process.env.STRATA_INSTALL_DIR?resolve(process.env.STRATA_INSTALL_DIR):join(dirname(componentsDirectory()),'install');
 let packagedInstall=null;
 /* The component updates and the rollback go through Control, not through the native snapshot, so they work in the first seconds after the app starts and on a PC that has no engine yet. */
 const COMPONENT_KINDS=['update-engine','update-strata','rollback','install-engine-file'];
 const updateLog=line=>{try{console.log(`update · ${line}`);}catch{/* no console */}};
 const NO_INSTALL='Installing, updating, tuning with calibration or rolling back model files and engines happens from the Terminal (strata install), never while the app runs.';
 let defaultId=null,timer=null,closing=false,polling=false;
 /* Models the engine update stopped (with the person's yes): kept so the app can offer to start them again with the same settings. */
 let stoppedForUpdate=null;
 const jobStore=createJobStore(join(directory,'native-jobs.json'));
 const emit=()=>{const value=state();jobStore.save(value.jobs);changed(value);};
 const append=(instanceId,line)=>{logs.push({at:new Date().toISOString(),instanceId,line:String(line).slice(0,2000)});if(logs.length>400)logs.shift();};
 const diskSpaceCache=new Map();
 const DISK_SPACE_TTL_MS=30000;
 function invalidateDiskSpace(){diskSpaceCache.clear();}
 function diskSpace(path){if(!path)return null;const now=Date.now(),hit=diskSpaceCache.get(path);if(hit&&now-hit.at<DISK_SPACE_TTL_MS)return hit.value;try{const s=statfsImpl(path);const value={free:Number(s.bavail)*Number(s.bsize),total:Number(s.blocks)*Number(s.bsize)};diskSpaceCache.set(path,{at:now,value});if(diskSpaceCache.size>16)diskSpaceCache.delete(diskSpaceCache.keys().next().value);return value;}catch{return null;}}
 /* Does the engine in this release serve DFlash2? Control knows (strata_control/drafting.py); asked once, false until it answers. The Models screen offers the choice only when true. */
 let dflash2Served=null,dflash2Support=null,dflash2Selq4=false,dflash2Split=false;
 /* Hakua fork chat (the Sidebar's memory chat): the host folder's marker file enables it,
    STRATA_HAKUA_CHATBOT overrides, no marker means off.  The marker says so itself. */
 const desktopMemoryAccess=new WeakMap();
 const hakuaChatbot=process.env.STRATA_HAKUA_CHATBOT
     ?/^(1|true|yes|on)$/i.test(process.env.STRATA_HAKUA_CHATBOT)
     :existsSync(join(ROOT,'hakua-chatbot.enabled'));
 function probeDrafting(){if(!packaged||dflash2Served!==null||typeof control.draftingPlan!=='function')return;dflash2Served=false;control.draftingPlan({mode:'auto'}).then(p=>{dflash2Served=p.serves===true;dflash2Support=p.serves===true&&p.support&&p.support_line?{level:p.support,line:p.support_line}:null;dflash2Selq4=p.serves===true&&p.selq4===true;dflash2Split=p.split===true;emit();}).catch(()=>{});}
 let sourceCache={path:'',time:-1,fields:null,responses:false};
 function computeFields(source){return NATIVE_FIELDS.map(field=>({...field,supported:['output_language','dense_kv'].includes(field.id)||APP_OWNED_FIELDS.includes(field.id)||field.id.startsWith('vision_')||field.id.startsWith('mcp_')||field.id==='vram_reserve_mib'||field.id==='prompt_cache_spread'||source.includes(field.id)}));}
 function sourceMeta(){try{const path=join(packaged?control.control.dir:repo(),'serve/server.py'),time=statSync(path).mtimeMs;if(sourceCache.path===path&&sourceCache.time===time&&sourceCache.fields)return sourceCache;const text=readFileSync(path,'utf8');sourceCache={path,time,fields:computeFields(text),responses:text.includes('/v1/responses')};return sourceCache;}catch{return {path:'',time:-1,fields:computeFields(''),responses:false};}}
 function nativeFields(){return sourceMeta().fields.map(f=>({...f}));}
 let genericRunner=null;
 const denseRunners=new Map();
 function steeringContext(model,policy,selected){
  if(selected!==undefined)denseRunners.set(model,selected);
  const family=snapshot.catalog?.families?.find(f=>f.sizes?.some(size=>size.id===model))?.family;
  return {policy,family,exe:policy.id==='q38dense'?denseRunners.get(model):genericRunner,probe:refusalCapabilityProbe,adapter:control?.control};
 }
 const {projectionContext,settingsKv,saveChecked:commitSettings,checkedCandidate,checkRequest,inspectServing}=createServingSettings({record,nativeFields,catalog:()=>snapshot.catalog,control,repo,save:saveValidated,steeringContext,probe:q36CapabilityProbe});
 async function saveChecked(model,input){
  const saved=await commitSettings(model,input);
  // The Ling card reads the installed snapshot, not the settings response. A cached read is stale after a save.
  if(saved.values.ling_mtp!=null&&(Object.hasOwn(input.values??{},'ling_mtp')||Object.hasOwn(input.values??{},'ling_skip')))await refresh(true);
  return (input.values?.activation_steering || Object.hasOwn(input.values??{},PROJECTION_KEY) || Object.hasOwn(input.values??{},'refusal_projection')) ? {...saved,...await settingsKv(model)} : saved;
 }
 const observations=new Map(),observedInstances=new WeakMap();
 const q36Watches=new Map();
 function stopQ36Watch(id){q36Watches.get(id)?.stop();q36Watches.delete(id);}
 const runObservations=()=>[...observations.values()].map(({capture})=>capture.snapshot());
 function beginObservation(instance,job,cfg,identity={}){
  const {id}=instance;
  const capture=createRunObservation({backend:'native',requested:requestedFromNativeConfig(cfg),requestedSource:'native_config',gpuProbe:observationProbe});
  // An update restart reuses the public instance id, but is a different run.
  const previous=observations.get(id);
  if(previous){observations.delete(id);observations.set(`history:${previous.capture.snapshot().runId}`,previous);}
  const row={capture,job:job.id};
  observedInstances.set(instance,row);
  observations.set(id,row);
  while(observations.size>12)observations.delete(observations.keys().next().value);
  const nativeArgs=Array.isArray(cfg.args)?cfg.args:[],modelIndex=nativeArgs.findIndex(a=>a==='--native'||a==='--pack'||a==='--model');
  const modelPath=modelIndex>=0?resolve(cfg.cwd??repo(),nativeArgs[modelIndex+1]??''):undefined;
  void capture.identify({...identity,modelPath});void capture.sampleGpu();return capture;
 }
 function state(){const checking=!everRead&&failedReads<READ_TRIES;const folder=preferences.downloadDirectory??(modelsDirectory?modelsDirectory():snapshot.installed?.data_folder),space=folder?diskSpace(folder):null;const meta=sourceMeta();return {...snapshot,sc117Contexts:{...sc117Contexts},served:preferences.served??[],forgotten:preferences.forgotten??[],checking,downloadDirectory:folder,downloadFreeBytes:space?.free??null,downloadTotalBytes:space?.total??null,fields:meta.fields.map(f=>({...f})),instances:[...instances.values(),...providerMetrics.values()].map(({key,configPath,fingerprint,mcpServers,loadArgs,lastFullRequestsTotal,lastMcp,pollTicks,...i})=>structuredClone(i)),defaultId,stoppedForUpdate:stoppedForUpdate?{updated:stoppedForUpdate.updated,at:stoppedForUpdate.at,models:stoppedForUpdate.instances.map(i=>({id:i.id,label:i.label}))}:null,jobs:[...jobs.values()].slice(-12).map(({process,abort,engineAbort,rawResult,...j})=>j),capabilities:{hakuaChatbot,responses:meta.responses,updates:!!snapshot.available,rollback:previousEngine(),componentUpdates:packaged&&typeof control.update==='function',calibration:packaged?false:snapshot.hardware?.gpus?.some(g=>/nvidia/i.test(g.name??''))??false,dflash2:dflash2Served===true,dflash2Support,dflash2Selq4,dflash2Split}};}
 /* Control's word on pictures for a model: the catalog row's `images` (setup/strata_mcp: the installed engine has the reader; the page's own Read pictures box reads the same row). undefined = the catalog has no such row (the frozen table stands). A .strata tier on the standalone host reads pictures with the engine that has the reader (qwen4.mjs QWEN4_STRATA_VISION_BACKENDS says where that is measured). */
 const controlPictures=id=>{const row=(snapshot.catalog?.families??[]).flatMap(f=>f.sizes??[]).find(x=>x.id===id);return row===undefined?undefined:row.images===true;};
 const modelArena=id=>({arenaGb:(snapshot.catalog?.families??[]).flatMap(f=>f.sizes??[]).find(s=>s.id===id)?.experts_gb,engineVersion:snapshot.engine?.version??snapshot.installed?.engine?.version??null});
 /* A start that ends with `server_exited` carries the engine's last log line with it; the app turns the code into words and
    keeps this text under "Details" (src/lib/plain-errors.ts). */
 function exitCodeText(code){const n=Number(code);if(!Number.isFinite(n)||n===0)return '';const u=n<0?n+2**32:n;return u>=0x80000000?`exit code 0x${u.toString(16).toUpperCase().padStart(8,'0')}`:`exit code ${u}`;}
 function humanStartError(error){const text=String(error?.message??error),tail=error?.output?.log_tail,code=exitCodeText(error?.output?.engine_exit_code);const head=code&&!text.includes(code)?`${text} (${code})`:text;return tail&&!head.includes(tail)?`${head}: ${tail}`:head;}
 /* A run config the app's install job wrote names files inside the app's own Control folder (`cwd`, `--expert-profile`). When the
    app is reinstalled to another folder, or an update moves Control, those absolute paths point at nothing and every installed
    model breaks. At every read of the installed models, a path that ends up inside a folder called `control` that no longer
    exists is pointed at the Control this app has now, when the file is there. The config is saved (with a .bak) only then. */
 function repairControlPaths(dir){if(!packaged||!dir||!existsSync(dir))return;let names=[];try{names=readdirSync(dir).filter(n=>/^strata-[a-z0-9_.-]+\.json$/i.test(n));}catch{return;}
  const here=control.control.dir,inside=/^(.+?[\/]control)(?=[\/]|$)(.*)$/i;
  const fix=value=>{if(typeof value!=='string')return value;const m=value.match(inside);if(!m||existsSync(value)||resolve(m[1]).toLowerCase()===resolve(here).toLowerCase())return value;const candidate=join(here,m[2]);return existsSync(candidate)?candidate:value;};
  for(const name of names){const path=join(dir,name),config=readJson(path,null);if(!config||typeof config!=='object')continue;
   const next={...config,...(config.cwd!==undefined?{cwd:fix(config.cwd)}:{}),...(Array.isArray(config.args)?{args:config.args.map(fix)}:{})};
   if(JSON.stringify(next)!==JSON.stringify(config)){try{writeModelConfig(path,next);}catch{/* read-only folder: the load reports it */}}}}
 /* Every folder that holds run configs. Also run before a component job (the engine update test-starts an installed model with its run config) and before a load:
    an AppImage's Control lives in /tmp/.mount_<random>, a new name at every start, so a path setup wrote there is gone after the app restarts (QAGUI-LIN 0213). */
 function repairAllControlPaths(){try{for(const dir of [preferences.installDir,packagedInstall,installRoot()])repairControlPaths(dir);}catch{/* the read that follows reports a bad folder */}}
function deepSeekPictures(cfg){
 if(cfg?.arch!=='deepseek41'||!Array.isArray(cfg.args))return false;
 const i=cfg.args.indexOf('--pack');
 if(i<0||typeof cfg.args[i+1]!=='string')return false;
 try{
  const file=join(cfg.args[i+1],'ds4.txt');
  if(!statSync(file).isFile()||statSync(file).size>1024*1024)return false;
  const metadata=readFileSync(file,'utf8');
  return /image_token_id/.test(metadata)&&/vision\.num_hidden_layers/.test(metadata);
 }catch{return false;}
}
 function dedicatedRuntime(config,path,entry,catalog=snapshot.catalog){
  const family=catalog?.families?.find(f=>f.sizes?.some(s=>s.id===entry.model))?.family;
  return deepseekRuntime(config,path,{family,missing:entry.missing??[]});
 }
 function requireRuntime(config,path,entry){
  const runtime=dedicatedRuntime(config,path,entry);
  if(runtime&&!runtime.available)throw new Error(runtime.reason);
  return runtime;
 }
 function installedInfo(info,catalog){if(!info)return info;return {...info,models:(info.models??[]).map(entry=>{const cfg=/^strata-[a-z0-9_.-]+\.json$/i.test(entry.config??'')?readJson(entry.configPath??join(repo(),entry.config)):{};const runtime=dedicatedRuntime(cfg,entry.configPath??join(repo(),entry.config??''),entry,catalog);const at=cfg.args?.indexOf('--native')??-1,nativeFile=at>=0?cfg.args[at+1]:null;const dataFolder=typeof nativeFile==='string'&&basename(dirname(dirname(nativeFile)))==='models'?dirname(dirname(dirname(nativeFile))):info.data_folder;/* The folder this model's own run config keeps its prepared data in: the one that holds its packs/<tag> (or mtp/rt). It is the real data folder of the model, wherever the app's models folder is; a model in the person's own GGUF folder has its pack and draft layer here, not in the app's folder. A layout that only looks like <data>/models/<tag> says nothing: no pack, no folder. */const flagValue=flag=>{const i=cfg.args?.indexOf(flag)??-1;return i>=0&&typeof cfg.args[i+1]==='string'?cfg.args[i+1]:undefined;};const holder=(path,child,name)=>{if(!path||basename(dirname(path)).toLowerCase()!==child||(name&&basename(path).toLowerCase()!==name))return undefined;return dirname(dirname(path));};const runDataFolder=holder(flagValue('--pack'),'packs')??holder(flagValue('--mtp'),'mtp','rt');/* A model the person pointed at their own GGUF folder (not <data>/models/<tag>): remembered, so a later load runs setup with that folder again instead of downloading the files (#3199). A Qwen4 .strata tier converted for the main route (<models>/qwen4-35b-a3b/main/<tier>/<Tier>.gguf) or on a Mac (metal/<tier>) is Strata's own conversion, not the person's GGUF folder: taken for one, the next Load asked the installer for the tier file inside it and stopped with "main/compact/...strata is missing". *//* Setup remembers the person's folder (`own_gguf_dir`, and `own_gguf_files` for files under names of their own): the model view for the engine is in Strata's own folder, not beside their files. */const ownGgufDir=typeof cfg.own_gguf_dir==='string'&&cfg.own_gguf_dir&&existsSync(cfg.own_gguf_dir)?cfg.own_gguf_dir:typeof nativeFile==='string'&&basename(dirname(dirname(nativeFile)))!=='models'&&basename(dirname(dirname(nativeFile)))!=='prepared'&&!['main','metal'].includes(basename(dirname(dirname(nativeFile))).toLowerCase())&&existsSync(nativeFile)?dirname(nativeFile):undefined;const ownGgufFiles=cfg.own_gguf_files&&typeof cfg.own_gguf_files==='object'&&!Array.isArray(cfg.own_gguf_files)?cfg.own_gguf_files:undefined;const hy4Vis=deepSeekPictures(cfg)||!!hy4VisionShard(cfg)||!!inklingVisionShard(cfg)||!!ling32VisionShard(cfg)||!!nemochonkVisionShard(cfg)||(isQwen4(cfg)&&!qwen4ReadsWithASection(cfg)&&(()=>{const v=flagValue('--vision');return typeof v==='string'&&!v.startsWith('--')&&existsSync(v);})());/* a Qwen4 .strata tier on strata-q4-lite reads pictures with the picture file its args name (--vision <Vision.strata>), not with a vision section: that is a picture setting too, so its Load is a plain load (and the first one after Control's move to the main engine is the move, not a whole setup) *//* The run config of a custom build says what it is; a row that did not carry it (an older Control, a list that left the fields out) is completed from the config. */const fromConfig=entry.custom!==true&&cfg.custom===true&&typeof cfg.base_family==='string'&&cfg.base_family?{custom:true,display_name:typeof cfg.display_name==='string'?cfg.display_name:undefined,base_family:cfg.base_family,base_model:typeof cfg.base_model==='string'?cfg.base_model:undefined,custom_bytes:Number.isFinite(cfg.custom_bytes)?cfg.custom_bytes:undefined,...(typeof cfg.custom_source==='string'?{custom_source:cfg.custom_source}:{})}:{};return {...entry,...fromConfig,...(cfg.custom===true&&typeof cfg.custom_source==='string'?{custom_source:cfg.custom_source}:{}),...(cfg.custom===true&&typeof cfg.display_name==='string'?{display_name:cfg.display_name}:{}),contextMax:configContextLimit(cfg)??undefined,...(packaged?{kv:denseConfig(cfg)?cfg.dense_kv:savedKv(cfg,entry.model,catalog)}:{}),ownGgufDir,ownGgufFiles,runDataFolder,diskGb:entry.diskGb??entry.disk_gb??(entry.custom===true&&Number.isFinite(entry.custom_bytes)?entry.custom_bytes/1024**3:undefined),diskBytes:entry.diskBytes??entry.disk_bytes??(entry.custom===true&&Number.isFinite(entry.custom_bytes)?entry.custom_bytes:undefined),sharedBytes:entry.sharedBytes??entry.shared_bytes,removableGb:entry.removableGb??entry.removable_gb,dataFolder,contextChosen:cfg.ui_context_chosen===true,visionPrepared:(!!cfg.vision||hy4Vis)&&entry.picturesMissing!==true,/* The picture files are prepared when the run config has a vision section (or Hy4-Flash's --vision shard): the Models screen then loads straight away instead of running setup again (it used to read 'off' for every model, which sent every load of a picture-capable model through "Apply settings and load", and setup writes the arguments, the draft layer and the reader back each time). */images:((!!cfg.vision||hy4Vis)&&entry.picturesMissing!==true)?'yes':'off',draftLayer:isNemochonk(cfg)?nemochonkDraftingOn(cfg):isLing32(cfg)?(cfg.mtp===true||(cfg.mtp!==false&&!!cfg[LING32_MTP_KEY])):isQwen4(cfg)?(cfg.mtp===true||(cfg.mtp!==false&&!!cfg[QWEN4_MTP_KEY])):cfg.mtp!==false,lingMtp:isLing32(cfg)?ling32MtpChoice(cfg):isNemochonk(cfg)?nemochonkMtpChoice(cfg):isQwen4(cfg)?qwen4MtpChoice(cfg):undefined,lingSkip:isLing32(cfg)?ling32SkipChoice(cfg):undefined,q4Loop:isQwen4(cfg)?qwen4LoopChoice(cfg):undefined,q4Ple:isQwen4(cfg)&&cfg.qwen4_ple==='bf16'?'bf16':isQwen4(cfg)&&cfg.qwen4_ple==='default'?'default':undefined,drafting:cfg.drafting??'auto',gpuRoles:cfg.gpu_roles&&typeof cfg.gpu_roles==='object'&&!Array.isArray(cfg.gpu_roles)?{...cfg.gpu_roles}:undefined,/* Picture reading is ON unless the person turned it off: no saved choice and not loaded is undefined, not false (owner rule: pictures on by default). */...(runtime?{runtime}:{}),visionChosen:cfg.ui_vision_chosen===true,visionEnabled:cfg.ui_vision_enabled??(()=>{const running=[...instances.values()].find(i=>i.model===entry.model&&i.status==='ready');return running?!!running.vision:undefined;})(),visionDevice:cfg.ui_vision_device,resourceProfile:cfg.ui_resource_profile,lowRamMode:cfg.args?.includes('--resident-experts')?'resident':cfg.args?.includes('--mmap-experts')?'mmap':'auto'};})};}
 function installRoot(){const found=[preferences.installDir].find(d=>d&&existsSync(d));if(found)return realpathSync(found);mkdirSync(defaultInstall(),{recursive:true});return realpathSync(defaultInstall());}
 /* The settings file Strata Control and the installer read (control-runtime.mjs sets STRATA_SETTINGS_FILE to it): the app's data folder is written there. */
 function controlSettingsFile(){return process.env.STRATA_SETTINGS_FILE||join(dirname(componentsDirectory()),'app-settings.json');}
 /* One models folder for the app and the Terminal: the one changed last wins and the other settings file is updated (nothing is moved). */
 function shareDataFolder(){if(!packaged)return;try{let at=0;if(preferences.downloadDirectory)try{at=statSync(settingsPath).mtimeMs/1000;}catch{/* no file yet */}const found=syncDataFolder({appFile:controlSettingsFile(),terminalFile:terminalSettingsFile(),app:preferences.downloadDirectory?{folder:preferences.downloadDirectory,at}:null});if(found.from==='terminal'&&found.folder&&found.folder!==preferences.downloadDirectory){preferences={...preferences,downloadDirectory:found.folder};writeFileSync(settingsPath,JSON.stringify(preferences,null,2),{mode:0o600});}}catch{/* the shared setting is a convenience: never stop the app */}}
 function repo(){if(packaged)return installRoot();let path=realpathSync(preferences.repo);if(existsSync(join(path,'terminal','setup.py')))path=join(path,'terminal');if(!existsSync(join(path,'setup.py'))||!existsSync(join(path,'tools/strata_mcp.py'))||!existsSync(join(path,'serve/server.py')))throw new Error('Choose the Strata repository folder containing setup.py and tools/strata_mcp.py.');return path;}
 function python(){return resolvePython({repo:preferences.repo});}
 let mcpIdleTimer=null;
 function clearMcpIdle(){if(mcpIdleTimer){clearTimeout(mcpIdleTimer);mcpIdleTimer=null;}}
 function touchMcpIdle(){clearMcpIdle();if(!child||closing||!(mcpIdleMs>0))return;mcpIdleTimer=setTimeout(()=>{mcpIdleTimer=null;const installRunning=!!installStart||[...jobs.values()].some(j=>j.kind==='install'&&j.state==='running');if(pending.size===0&&!connecting&&!installRunning)disconnect();else if(child&&!closing)touchMcpIdle();},mcpIdleMs);mcpIdleTimer.unref?.();}
 function send(method,params,timeout=30000){clearMcpIdle();return new Promise((resolve,reject)=>{const id=++seq;const alarm=setTimeout(()=>{pending.delete(id);touchMcpIdle();reject(new Error('The native engine did not respond in time. Check engine logs.'));},timeout);alarm.unref?.();pending.set(id,{resolve,reject,alarm});child.stdin.write(JSON.stringify({jsonrpc:'2.0',id,method,params})+'\n');});}
 function disconnect(){clearMcpIdle();child?.kill();child=null;definitions=[];for(const p of pending.values()){clearTimeout(p.alarm);p.reject(new Error('Native control connection closed.'));}pending.clear();}
 async function connect(){if(closing)throw new Error("The host is shutting down.");if(child&&definitions.length){touchMcpIdle();return;}if(!connecting)connecting=startClient().finally(()=>{connecting=null;});return connecting;}
 async function startClient(){
  const folder=repo();
  buffer='';const py0=packaged?{command:control.control.python,args:[]}:python();
  const script=packaged?join(control.control.dir,'tools/strata_mcp.py'):join(folder,'tools/strata_mcp.py');
  const configuredPort=modelPort().port;
  const portEnv={...(configuredPort?{STRATA_MODEL_PORT:String(configuredPort)}:{}),...(configuredPort!==8080?{STRATA_NO_DEFAULT_PORT:'1'}:{})};
  const modelsDir=currentModelsFolder();
  const modelsEnv=modelsDir?{STRATA_MODELS_DIR:modelsDir}:{};
  const baseEnv=packaged?installerEnvironment(control.control,{installDir:folder,modelPort:configuredPort}):{...process.env,PYTHONUNBUFFERED:'1',PYTHONUTF8:'1',PYTHONIOENCODING:'utf-8',...portEnv};
  const client=child=spawnProcess(py0.command,[...py0.args,script,...(packaged?['--root',folder,'--src',control.control.dir]:[])],{cwd:packaged?control.control.dir:folder,windowsHide:true,stdio:['pipe','pipe','pipe'],env:{...baseEnv,...modelsEnv}});
  client.stdout.on('data',chunk=>{if(child!==client)return;buffer+=chunk.toString();let end;while((end=buffer.indexOf('\n'))>=0){const line=buffer.slice(0,end);buffer=buffer.slice(end+1);let message;try{message=JSON.parse(line);}catch{continue;}const p=pending.get(message.id);if(p){clearTimeout(p.alarm);pending.delete(message.id);if(pending.size===0)touchMcpIdle();message.error?p.reject(new Error(message.error.message)):p.resolve(message.result);}}});
  child.stderr.on('data',chunk=>append('control',chunk.toString()));
  client.on('error',error=>{if(child===client){snapshot.error=error.message;disconnect();}});
  client.on('exit',()=>{if(child===client){clearMcpIdle();child=null;for(const p of pending.values()){clearTimeout(p.alarm);p.reject(new Error('Strata control stopped. Python 3.10 or newer is required.'));}pending.clear();}});
  await send('initialize',{protocolVersion:'2024-11-05',capabilities:{},clientInfo:{name:'Strata UI',version:'0.1.0'}});
  child.stdin.write(JSON.stringify({jsonrpc:'2.0',method:'notifications/initialized'})+'\n');
  definitions=(await send('tools/list',{})).tools??[];
  touchMcpIdle();
 }
 async function controlTool(name){
  if(name==='strata_status'){
   repairAllControlPaths();
   // Always the app's own install folder (or the one the person chose in Settings): Control is told explicitly, so it never falls
   // back to an older command-line Strata's folder remembered in %APPDATA% (tester report 2026-10-17: logs landed in T:\Strata).
   const list=await control.installedModels({installDir:installRoot()});
   packagedInstall=list.install_dir;
   const engine=await control.engine();
   genericRunner=engine.usable?engine.engine?.exe:null;
   const installer=await mcpCall('strata_status',{hardware:true}).catch(error=>({error:error.message}));
   const disk=Object.fromEntries((installer.installed?.models??[]).map(m=>[m.model,{diskGb:m.disk_gb,diskBytes:m.disk_bytes,sharedBytes:m.shared_bytes,removableGb:m.removable_gb,partsMissing:m.parts_missing??0,missingFiles:m.missing_files,/* Control: a Qwen4-35B-A3B Compact / Balanced that is still the v2 file is offered the v3 file (strata_control/qwen4_update.py); the v2 file is a whole, runnable install */...(m.update&&typeof m.update==='object'?{update:{from:String(m.update.from??'v2'),to:String(m.update.to??'v3'),oldBytes:Number(m.update.old_bytes)||0,newBytes:Number(m.update.new_bytes)||0,converted:m.update.converted===true,/* W1-13: the Update installs the newer Qwen4 engine first (Control: update.engine, null when the engine here is good enough); its download is part of the size */engineBytes:Number(m.update.engine?.bytes)||0,engine:m.update.engine?{from:m.update.engine.from??null,to:m.update.engine.to??null}:null}}:{}),/* Control: a Qwen4 .strata model on strata-q4-lite that the route rule now sends to the main engine (strata_control/qwen4_move.py); `ok` = the disk and the picture reader allow the one-time move now, `note` = why not */...(m.move&&typeof m.move==='object'?{move:{build:String(m.move.build??''),minutes:Number(m.move.minutes)||0,pictures:m.move.pictures===true,need_gb:Number(m.move.need_gb)||0,free_gb:Number.isFinite(m.move.free_gb)?m.move.free_gb:null,ok:m.move.ok===true,reason:typeof m.move.reason==='string'?m.move.reason:null,note:typeof m.move.note==='string'?m.move.note:null,converted:m.move.converted===true}}:{}),/* Control: were this model's saved options planned by an older Strata (strata_control/state_epoch.py)? The Models page offers "Prepare again" for refresh (A14). Only a real answer is carried. */...(m.settings_epoch&&typeof m.settings_epoch==='object'?{settings_epoch:{stale:m.settings_epoch.stale===true,refresh:m.settings_epoch.refresh===true,why:typeof m.settings_epoch.why==='string'?m.settings_epoch.why:null}}:{})}]));
   const onlyPictures=m=>m.component_status==='missing_or_invalid'&&Array.isArray(m.missing)&&m.missing.length>0&&m.missing.every(p=>p?.part==='vision/mmproj')&&Array.isArray(m.issue_codes)&&m.issue_codes.length===m.missing.length&&m.issue_codes.every(c=>/^COMPONENT_(MISSING|INVALID)$/.test(c));
   const models=(list.models??[]).filter(m=>m.component_status!=='invalid'&&m.source_config).map(m=>({...(disk[m.id]??{}),model:m.id,config:basename(m.source_config),configPath:m.source_config,model_name:m.name,/* A custom build (the person's own files): Control's row says so (custom, display_name, base_family, base_model, custom_bytes). Without these the Models page cannot list it as a version of its parent model (#7483, #8205). */...(m.custom===true?{custom:true,display_name:typeof m.display_name==='string'?m.display_name:undefined,base_family:typeof m.base_family==='string'?m.base_family:undefined,base_model:typeof m.base_model==='string'?m.base_model:undefined,custom_bytes:Number.isFinite(m.custom_bytes)?m.custom_bytes:undefined}:{}),context:m.context_tokens??0,backend:m.backend,ready:(m.component_status==='present'||onlyPictures(m))&&!(disk[m.id]?.partsMissing),/* Only the picture file is gone (run config has the picture section, the file does not exist): the model is not "missing files". It loads, and the Load fetches the picture file again. */picturesMissing:m.component_status!=='present'&&onlyPictures(m),missing:missingNames(m.missing,disk[m.id]?.missingFiles),images:'off',port:undefined,last_used:null,...(m.component_status==='retired'?{retired:{line:m.retired_line,refusal:m.refusal}}:{})}));
   const cores=os.cpus().length;
   return {summary:engine.usable?`Strata Control is ready; engine ${engine.engine.version} (${engine.engine.platform}-${engine.engine.backend}).`:(engine.notice??'No engine for this PC was found.'),
    installDir:list.install_dir,engine:{usable:engine.usable,notice:engine.notice,wrongMake:engine.wrongMake===true,version:engine.engine?.version??null,backend:engine.backend,componentsDir:engine.components_dir,previous:engine.previous??null,pinned:engine.pinned??null,updateNotice:engine.update_notice??null,updateAvailable:engine.update_available??null,shapes:Array.isArray(engine.shapes)?engine.shapes.map(s=>({shape:s.shape,component:s.component,usable:s.usable===true,version:s.engine?.version??null,backend:s.engine?.backend??null,notice:s.notice??null})):[]},
    installed:{strata_folder:list.install_dir,data_folder:null,engine:engine.engine?{version:engine.engine.version,backend:engine.engine.backend,folder:engine.engine.root}:{folder:null,version:null},models,usage:installer.installed?.usage??null},
    hardware:installer.hardware?{...installer.hardware,cpu:{...(installer.hardware.cpu??{}),cores:installer.hardware.cpu?.cores??cores},gpus:installer.hardware.gpus??[]}:{cpu:{cores},ram_gb:Math.round(os.totalmem()/1024**3),gpus:[]},
    recommendation:installer.recommendation??null,installerError:installer.error??null,install:installer.install??null,running:null};
  }
  throw new Error(`Strata Control has no ${name}.`);
 }
 const INSTALL_POLL_MS=Number(process.env.STRATA_INSTALL_POLL_MS)>0?Number(process.env.STRATA_INSTALL_POLL_MS):1500;
 async function tool(name,args={}){if(packaged&&name==='strata_status')return controlTool(name,args);return mcpCall(name,args);}
 async function mcpCall(name,args={}){await connect();if(!definitions.some(d=>d.name===name))throw new Error(`This Strata installation does not support ${name}. Update the installation first.`);const result=await send('tools/call',{name,arguments:args},120000);let value=result.structuredContent;if(!value){const text=result.content?.find(c=>c.type==='text')?.text;try{value=JSON.parse(text);}catch{value={summary:text};}}if(result.isError)throw new Error(value?.error??value?.summary??'Native operation failed.');return value;}
 async function refresh(force=false){
  if(ready)await ready.catch(()=>{});
  if(closing)return state();
  const maybeResumeAfterUpdate=()=>{
   if(updateResumeTriggered||!existsSync(resumePath))return false;
   if(!snapshot.available||instances.size||externalRunning().length||[...jobs.values()].some(j=>j.state==='running'))return false;
   updateResumeTriggered=true;
   const snap=consumeUpdateResume();
   if(!snap)return false;
   updateLog(`resuming ${snap.instances.length} model(s) after update`);
   void reloadFromResumeSnapshot(snap);
   return true;
  };
  const maybeAutoLoadLastModel=()=>{
   if(maybeResumeAfterUpdate())return true;
   if(autoLoadTriggered||preferences.autoLoadLastModel!==true)return false;
   const last=preferences.lastLoaded;
   if(!last?.model||!snapshot.available||instances.size||externalRunning().length||[...jobs.values()].some(j=>j.state==='running'))return false;
   /* A model whose last load ended in error is not restored: it would fail the
      same way and hold the machine while the person loads something else. */
   const lastJob=[...jobs.values()].filter(j=>j.kind==='load'&&j.model===last.model).sort((a,b)=>String(a.id).localeCompare(String(b.id))).pop();
   if(lastJob?.state==='error')return false;
   const installed=snapshot.installed?.models?.find(m=>m.model===last.model&&m.ready);
   if(!installed||engineRefusal(snapshot.catalog,last.model,snapshot.engineInfo))return false;
   autoLoadTriggered=true;
   try{operation('load',{model:last.model,...(last.resourceProfile?{resourceProfile:last.resourceProfile}:{}),...(last.vision?{vision:last.vision}:{})});return true;}catch{return false;}
  };
  /* A read that is not forced never makes the window wait for the (slow) status of Control: it gets the last state at once, and a stale one
     is refreshed in the background. Only the first read, and a forced one after an operation, waits. */
  if(refreshing)return !force&&snapshot.available?state():force?refreshing.then(()=>refresh(true)):refreshing;      /* a forced read that meets one already running (started before an engine update finished) waits for it and reads again, so it never settles on the old answer */if(!force&&Date.now()-lastRead<45000)return state();
  probeDrafting();
  refreshing=(async()=>{try{const [catalog,status]=packaged?await (async()=>{const s=await tool('strata_status',{hardware:true});const c=await tool('strata_models').catch(error=>({families:[],contexts:[],recommendation:{family:null,model:null},context_note:'',error:error.message}));return [c,s];})():await Promise.all([tool('strata_models'),tool('strata_status',{hardware:true})]);let visionReader=false;if(packaged){try{const e=await control.engine();const root=e?.engine?.root??(e?.engine?.exe?dirname(e.engine.exe):'');visionReader=!!root&&['strata-vision','strata-vision.exe'].some(n=>existsSync(join(root,n)));}catch{visionReader=snapshot.visionReader===true;}}const markImages=c=>markPictures(c,visionReader);const enrichedCatalog=markLocalFilesOnDisk(markEngine(packaged?markImages(catalog):catalog,status.engine),currentModelsFolder());snapshot={available:true,repo:packaged?status.installDir:repo(),version:packaged?(control.version??null):await execute('git',['describe','--tags','--always'],repo()).then(s=>s.trim()).catch(()=>null),summary:status.summary,catalog:enrichedCatalog,engineInfo:{version:status.engine?.version??null,source:status.engine?.source??null},visionReader:packaged?visionReader:true,installed:installedInfo(status.installed,catalog),hardware:status.hardware,error:null,install:status.install,external:status.running??null,...(packaged?{packaged:true,installDir:status.installDir,engine:status.engine,installerError:status.installerError}:{})};lastRead=Date.now();everRead=true;failedReads=0;if(status.install?.running&&![...jobs.values()].some(j=>j.state==='running'))begin('install',j=>watchInstall(j,status.install));maybeAutoLoadLastModel();}catch(error){failedReads++;snapshot={...snapshot,available:false,error:error.message};lastRead=!everRead&&failedReads<READ_TRIES?Date.now()-45000+RETRY_MS:Date.now();}emit();return state();})().finally(()=>{refreshing=null;});const run=refreshing;if(!force&&snapshot.available){run.catch(()=>{});return state();}return run;
 }
 function configure({repository}){if(packaged){if(instances.size||[...jobs.values()].some(j=>j.state==='running'))throw new Error('Unload models and finish operations before changing the installation.');const next=realpathSync(String(repository));if(!statSync(next).isDirectory())throw new Error('Choose the folder that holds your Strata model configurations.');preferences={...preferences,installDir:next};packagedInstall=null;invalidateDiskSpace();disconnect();writeFileSync(settingsPath,JSON.stringify(preferences,null,2),{mode:0o600});lastRead=0;return refresh(true);}if(instances.size||[...jobs.values()].some(j=>j.state==='running'))throw new Error('Unload models and finish operations before changing the installation.');const next=realpathSync(String(repository));const old=preferences;preferences={...preferences,repo:next};try{repo();}catch(e){preferences=old;throw e;}invalidateDiskSpace();disconnect();writeFileSync(settingsPath,JSON.stringify(preferences,null,2),{mode:0o600});lastRead=0;return refresh(true);}
 function setDownloadDirectory(input,{insideJob=false}={}){if(!insideJob&&[...jobs.values()].some(j=>j.state==='running'))throw new Error('Finish the current operation before changing the folder.');if(typeof input!=='string'||!input.trim()||/[\r\n\0]/.test(input))throw new Error('Choose a model folder.');let path;try{path=realpathSync(input.trim());}catch{throw new Error('That folder does not exist. Check the path, or that the drive is connected.');}if(!statSync(path).isDirectory())throw new Error('Choose a folder, not a file.');/* A whole drive (D:\) is not filled with models: D:\Strata is made and used. */if(isDriveRoot(path)){const own=dataFolderFromPick(path).path;makeFolder(own);path=realpathSync(own);}try{accessSync(path,constants.R_OK|constants.W_OK);}catch{throw new Error('Strata cannot write in that folder. Choose a folder you can save files in.');}preferences={...preferences,downloadDirectory:path};/* the same choice for the installer and the Terminal: the Control settings file */if(packaged)rememberDataFolder(controlSettingsFile(),path,Date.now()/1000,true);writeFileSync(settingsPath,JSON.stringify(preferences,null,2),{mode:0o600});shareDataFolder();invalidateDiskSpace();disconnect();lastRead=0;emit();void refresh(true);return state();}
 function recordFile(model){if(!safeId(model))throw new Error('Choose an installed model.');const entry=snapshot.installed?.models?.find(i=>i.model===model);if(!entry)throw new Error('This model is not installed. Download and prepare it first.');const path=realpathSync(entry.configPath??join(repo(),entry.config));if(dirname(path)!==repo()||!/^strata-[a-z0-9_.-]+\.json$/i.test(basename(path)))throw new Error('The model configuration is outside the Strata installation.');return {entry,path};}
 function record(model){const {entry,path}=recordFile(model);return {entry,path,config:readJson(path)};}
 /* The text file a power user edits by hand: where it is and what is wrong in it (run-config-check.mjs). */
 function settingsFile(model){const {path}=recordFile(model);return {model,path,name:basename(path),...checkRunConfig(readFileSync(path,'utf8')),note:'Changes you make in the file apply the next time the model starts.'};}
 async function openSettingsFile(model,options={}){const info=settingsFile(model);await openTextFile(info.path,options);return info;}
 /* A mistake in the file holds the start back with the line, instead of an engine that dies on it. Warnings (an unknown key) never do. */
 function checkedSettingsConfig(text){const check=checkAndParseRunConfig(text);if(!check.ok)throw new Error(`The settings file for this model has a mistake, so the model was not started. ${describeIssues(check.issues,'error').join(' ')}`);return check.config;}
 function settings(model){const {entry,config}=record(model);const values={...Object.fromEntries(NATIVE_FIELDS.map(f=>[f.id,config[f.id]??null])),...storedServingValues(config)};if(typeof values.aliases==='string')values.aliases=values.aliases.split(',').map(v=>v.trim()).filter(Boolean);if(isNemochonk(config)){values.ling_mtp=nemochonkMtpChoice(config);values.mtp=null;values.nemo_effort=nemochonkEffortChoice(config);}if(isGlimmer(config)){values.ling_mtp=glimmerMtpChoice(config);values.mtp=null;values.glimmer_effort=glimmerEffortChoice(config);}if(isDsv41(config)){values.ling_mtp=dsv41MtpChoice(config);values.mtp=null;values.dsv41_effort=dsv41EffortChoice(config);}if(isLing32(config)){values.ling_mtp=ling32MtpChoice(config);values.ling_skip=ling32SkipChoice(config);values.mtp=null;values.thinking=config.thinking??'off';}if(isQwen4(config)){values.q4_mtp=qwen4MtpChoice(config);values.mtp=null;values.effort=qwen4EffortChoice(config);values.q4_loop=qwen4LoopChoice(config);}/* Ling-3.2-Air: the switch shows what the saved model does (its sidecar named and not switched off), and thinking is off unless the file says on */values[PROJECTION_KEY]=projectionRequested(config,control?.control?.dir??repo());values.activation_steering=config.activation_steering??steeringDefault;values.sampling=config.sampling??{};values.args=config.args??[];values.env=publicNativeEnv(config.env??{});return {model,values,mcp:publicMcpServers(config.mcp_servers??config.mcpServers??{}),restartNeeded:true,speedSwitches:speedSwitchRows(config.env??{},{deepseek:isDsv41(config),arch:config.arch??null,vision:!!config.vision,backend:config.backend??entry?.backend??snapshot.installed?.engine?.backend??null,gpus:snapshot.hardware?.gpus??[]})};}
 /* The Drafting hint of this model's settings: the size of the drafter DFlash2 would fetch for it (Control's plan with the choice DFlash2); the generic hint when Control does not say. */
 async function settingsHints(model){try{const {path,config}=record(model);if(isHy4(config))return {drafting:'DFly2 is Hy4-Flash’s built-in speculative drafter (on by default). Off disables speculative drafting.'};if(isNemochonk(config))return {ling_mtp:'DMTP5 is NemoChonk-Nano-95B-A7B’s drafter: a 1.00 GB file (NemoChonk-Nano-95B-A7B-DMTP5.strata) that setup downloads beside the model and the engine loads at the start. Auto and On draft with it, Off never loads it.',vram_reserve_mib:'The model gets the card’s memory less this number, for other apps. Empty (the default) gives it all of the card.'};if(isInkling(config))return {drafting:'DFlash 2 is Inkling-2-Mini’s drafter: a 0.55 GB file (dflash2.safetensors) that setup downloads beside the model. Without the file the model runs with no drafter. Off disables speculative drafting.'};if(!packaged||typeof control.draftingPlan!=='function')return {};const d=await control.draftingPlan({configPath:path,mode:'dflash2'});return Number(d?.drafter_gb)>0?{drafting:draftingHint(d.drafter_gb)}:{};}catch{return {};}}
 function save(model,input){return saveValidated(model,input);}
 function saveValidated(model,{values,mcp,base},policy){if([...jobs.values()].some(j=>j.state==='running'))throw new Error('Finish the current operation before saving native settings.');const {path,config}=record(model);if(busy(requests().filter(r=>instances.get(r.instanceId)?.model===model)))throw new Error('Finish this model’s requests before saving its settings.');const patch=validateNativeSettings(values??{});let next={...config},lingSkip,q4Loop;/* #6772: the panel sends the values it loaded as `base`: only what the person changed in it is written, and an entry added to the file by hand since (an env flag, an argument) stays. Without a base the whole form is written, as before. */let baseValues=null;try{if(base&&typeof base==='object'&&!Array.isArray(base))baseValues=validateNativeSettings(base);}catch{baseValues=null;}const changed=key=>!baseValues||!(key in baseValues)||JSON.stringify(patch[key])!==JSON.stringify(baseValues[key]);for(const field of nativeFields())if(!['cache_type_k','cache_type_v','q36_memory','ds_experts','spin8_mode','spin8_native_config','spin8_native_sha256'].includes(field.id)&&field.supported===false&&patch[field.id]!=null&&JSON.stringify(patch[field.id])!==JSON.stringify(config[field.id]))throw new Error(`${field.label} needs a newer native Strata installation. Update it in Settings → About.`);for(const [key,value] of Object.entries(patch)){if(!changed(key))continue;if(key==='env')next.env=restoreNativeEnv(baseValues?mergeEnvChanges(value,baseValues.env??{},config.env??{}):value,config.env??{});else if(key==='ling_skip'){lingSkip=value??'off';}else if(key==='q4_loop'){q4Loop=value??'off';}else if(key==='nemo_effort'){if(isNemochonk(next)){for(const [k,v] of Object.entries(nemochonkEffortPatch(value??'high'))){if(v===null)delete next[k];else next[k]=v;}}}else if(key==='glimmer_effort'){if(isGlimmer(next)){for(const [k,v] of Object.entries(glimmerEffortPatch(value??'xhigh'))){if(v===null)delete next[k];else next[k]=v;}}}else if(key==='dsv41_effort'){if(isDsv41(next)){for(const [k,v] of Object.entries(dsv41EffortPatch(value??'high'))){if(v===null)delete next[k];else next[k]=v;}}}else if(key==='ling_mtp'){for(const [k,v] of Object.entries(isGlimmer(next)?glimmerMtpPatch(value):isNemochonk(next)?nemochonkMtpPatch(value):ling32MtpPatch(value))){if(v===null)delete next[k];else next[k]=v;}}else if(key==='effort'&&isQwen4(next)){for(const [k,v] of Object.entries(qwen4EffortPatch(value))){if(v===null)delete next[k];else next[k]=v;}}else if(key==='q4_mtp'){if(isQwen4(next)){for(const [k,v] of Object.entries(qwen4MtpPatch(value??'auto'))){if(v===null)delete next[k];else next[k]=v;}if((value??'auto')!=='dflash2'&&next.drafting==='dflash2')next.drafting='off';}}else if(value===null)delete next[key];else next[key]=value;}if('vram_reserve_mib' in patch&&changed('vram_reserve_mib')&&!isNemochonk(next)){const base=captureUserArgs(next);const mine=setUserFlag(base,'--vram-reserve-mib',patch.vram_reserve_mib);if(mine.length)next[USER_KEY]=mine;else delete next[USER_KEY];next.args=mine.length&&patch.vram_reserve_mib!==null?mergeUserArgs(next.args??[],mine):setUserFlag(next.args??[],'--vram-reserve-mib',null);delete next.ui_reserve_applied;if(Array.isArray(next.args_written))next.args_written=[...next.args];}if(q4Loop!==undefined&&isQwen4(next)&&QWEN4_LOOP_CHOICES.includes(q4Loop)){const path=qwen4LoopPath(next,repo());if(q4Loop==='on'&&!path)throw new Error(QWEN4_LOOP_MISSING);next=qwen4WithLoop(next,q4Loop,path);}if(lingSkip!==undefined&&isLing32(next))next=ling32WithSkip(next,lingSkip);/* Expert skip: the pair `--skip-tau 0.05` in the args and in user_args (ling32.mjs), nothing at all for Off */if(mcp!==undefined){next.mcp_servers=validateMcpServers(mcp,config.mcp_servers??config.mcpServers??{});delete next.mcpServers;}
 next=checkedCandidate(model,next,Object.fromEntries(Object.entries(patch).filter(([key])=>changed(key)&&['cache_type_k','cache_type_v','q36_memory','spin8_mode','spin8_native_config','spin8_native_sha256'].includes(key))),policy);
 if(denseConfig(config))next=denseRunConfig(next);
 else if(next.output_language!=null||next.dense_kv!=null)throw new Error('Only Q38 Dense accepts the dense KV and language settings.');
 if(isNemochonk(next))next=nemochonkNormalized(next);copyFileSync(path,path+'.bak');chmodSync(path+'.bak',0o600);const temp=path+'.ui-tmp';writeFileSync(temp,JSON.stringify(next,null,2)+'\n',{mode:0o600});renameSync(temp,path);return settings(model);}
 function previousEngine(){if(packaged)return !!snapshot.engine?.previous;try{const data=snapshot.installed?.data_dir??snapshot.installed?.data_folder;return [join(repo(),'engine/.previous'),data&&join(data,'engine/.previous')].filter(Boolean).some(existsSync)&&readFileSync(join(repo(),'setup.py'),'utf8').includes('--rollback-engine');}catch{return false;}}
 // The installer takes a catalog size, while Load and Reset use the run id.
 // Resolve only a unique exact id. Keep canonical sizes and let Control reject unknown input.
 function installSelection(args){
  if(typeof args.model!=='string'||!args.model||args.custom_label)return args;
  const families=(snapshot.catalog?.families??[]).filter(f=>args.family===undefined||f.family===args.family);
  if(families.some(f=>f.sizes.some(s=>s.model===args.model)))return args;
  const matches=families.flatMap(f=>f.sizes.filter(s=>s.id===args.model).map(s=>({family:f.family,size:s})));
  if(matches.length!==1)return args;
  const {family,size}=matches[0];
  return size.custom||size.offered===false||!size.model?args:{...args,family,model:size.model};
 }
 function checkPreparedKv(args){
  const selection=installSelection(args);
  const family=snapshot.catalog?.families?.find(f=>f.family===selection.family);
  const size=family?.sizes?.find(s=>s.model===selection.model);
  if(!size||!snapshot.installed?.models?.some(m=>m.model===size.id))return;
  const {config}=record(size.id);
  const policy=nativeServingPolicy(config,family.family);
  if(policy.id!=='q38')return;
  checkRequest(size.id,args.values,config);
  if(args.kv!==undefined)applyOrdinaryKv(config,args.kv,policy);
 }
 /* Re-prepare the selected custom build from its original file or folder. The source path is part of Control's run id. */
 function customModelArgs(args){
  if(args.customModelId===undefined)return args;
  const {entry,config}=record(args.customModelId);
  const family=config?.base_family,model=config?.base_model,source=config?.custom_source||config?.own_gguf_dir/* an import that did not record custom_source still names its folder (own_gguf_dir): the person's files are found, the official model is never planned (#10210) */,label=customLabel(config?.display_name);
  if(config?.custom!==true||typeof family!=='string'||!family.trim()||typeof model!=='string'||!model.trim()||!label)throw new Error('Choose an installed custom model.');
  if(typeof source!=='string'||!isAbsolute(source)||!existsSync(source))throw new Error(`The original model files for "${label}" are unavailable.`);
  const files=config.own_gguf_files;
  return {...args,family,model,custom_label:label,gguf_dir:source,
    gguf_files:files&&typeof files==='object'&&!Array.isArray(files)?files:undefined,
    data_dir:entry.runDataFolder??args.data_dir};
 }
 async function plan(args){await refresh();if(!snapshot.available)throw new Error(snapshot.error);checkPreparedKv(args);args=await controlDrafter(customModelArgs(args));const result=await tool('strata_install',installArgs(args,false));
  if(args.customModelId&&result.plan?.run_id&&result.plan.run_id!==args.customModelId)throw new Error('The saved model files no longer match the selected custom model.');
  /* A chosen drafter that is not on this computer yet is part of the download: its size is listed beside the model's (Control decides; nothing is fetched here). */
  const choice=args.drafting??(dflash2Served===true?'auto':undefined);if(packaged&&!isLing32Family(args.family)&&!isNemochonkFamily(args.family)&&(!isQwen4Family(args.family)||args.drafting==='dflash2')&&typeof choice==='string'&&typeof control.draftingPlan==='function'){try{const size=snapshot.catalog?.families?.find(f=>f.family===args.family)?.sizes.find(s=>s.model===args.model),here=snapshot.installed?.models?.find(m=>m.model===size?.id);const d=await control.draftingPlan({mode:choice,family:args.family??null,model:args.model??null,dataDir:here?.runDataFolder??snapshot.installed?.data_folder??null,...(unloadsRunning(args)?{unloading:true}:{})});if(d.needed||d.mtp_needed)return {...result,drafting:{needed:true,drafter:d.needed?'dflash2':'mtp',gb:d.needed?d.gb:d.mtp_gb,line:d.line,...(d.needed&&d.tuned===true?{tuned:true}:{})}};}catch{/* the model plan still stands */}}
  return result;}
 /* Which drafter the install prepares: Control's plan decides, as at the load (strata_control/drafting.py, the per-card Auto). The host's own rule said DFlash2 wherever it is
    served, so a card where Auto means the MTP (a 12 GB CUDA card streaming IQ3_S, an RX 9070) was set up without the MTP layer and its first load ran undrafted (QAGUI 0213).
    No plan (an older Control, an error): the old rule (installArgs). A drafter named by the caller (the MTP layer fetch) is kept. */
 async function controlDrafter(args){
  args=installSelection(args);
  if(!packaged||args.drafter!==undefined||typeof control.draftingPlan!=='function'||isNemochonkFamily(args.family)||isLing32Family(args.family)||isQwen4Family(args.family)||(args.family==='hy4-flash'&&isHy4GgufModel(args.model)))return args;   /* a Hy4-Flash GGUF has no DFlash 2 or Qwen draft pack to plan */
  const choice=args.drafting??(dflash2Served===true?'auto':undefined);if(typeof choice!=='string')return args;
  try{const size=snapshot.catalog?.families?.find(f=>f.family===args.family)?.sizes.find(s=>s.model===args.model),here=snapshot.installed?.models?.find(m=>m.model===size?.id);
   const d=await control.draftingPlan({mode:choice,family:args.family??null,model:args.model??null,dataDir:here?.runDataFolder??snapshot.installed?.data_folder??null});
   if(d?.choice==='mtp'||d?.choice==='dflash2')return {...args,drafter:d.choice};}catch{/* the old rule below */}
  return args;
 }
 /* The folder the person picked in the first-run chooser can be the one that holds their GGUF files (or a folder inside it). It is theirs, not a Strata data folder: packs are never made in it, and a Strata folder around it (<Strata>/models/<tag>) is used instead (#3507, #3424). */
 function ownFilesDataFolder(candidate,args){if(!candidate||args.data_dir!==undefined||!args.gguf_dir)return candidate;const same=(a,b)=>{const x=resolve(a),y=resolve(b);return process.platform==='win32'?x.toLowerCase()===y.toLowerCase():x===y;};const inside=(a,b)=>{const rel=relative(resolve(b),resolve(a));return rel===''||(!!rel&&!rel.startsWith('..')&&!isAbsolute(rel));};if(!same(candidate,args.gguf_dir)&&!inside(candidate,args.gguf_dir))return candidate;const models=dirname(resolve(args.gguf_dir)),top=dirname(models);return basename(models).toLowerCase()==='models'&&/strata/i.test(basename(top))?top:undefined;}
 function installArgs(args,confirm){const allowed=['family','model','context','vision','kv','gpu','gpus','backend','low_ram','port','gguf_dir','gguf_files','prepared_beside','drafter','mtp','tier'];/* The word table (PLE) of a Qwen4 kquants build or GSQ-RCO-IQ3_S: default or bf16 (Control's setup --ple; any other word is dropped here). */if(isQwen4Family(args.family)&&['default','bf16'].includes(String(args.ple??'')))allowed.push('ple');/* A custom build (the person's own fine-tune or quantization, named by them): the name is cleaned to a short printable string, never a path, and the build is never matched to the official install of the same size (its own run config is written). */const custom=customLabel(args.custom_label);args={...args,custom_label:custom};if(custom)allowed.push('custom_label');if(isQwen4Family(args.family)&&args.loop==='on'&&!custom)allowed.push('loop');/* A Hy4-Flash GGUF build (AngelSlim's, NVIDIA only): its drafter is the built-in MTP, so the only choice that reaches setup is Off; and a context the person did not pick is left to the engine's own fit (128K, or the largest step the card holds). */const hy4Gguf=args.family==='hy4-flash'&&isHy4GgufModel(args.model);if(hy4Gguf){const off=[args.drafting,args.drafter,args.mtp].some(v=>String(v??'').toLowerCase()==='off');args={...args,drafting:undefined,drafter:off?'off':undefined,mtp:off?'off':undefined,...(args.contextChosen===true?{}:{context:undefined})};}/* One drafter per run: when the choice means DFlash2 the installer does not fetch the MTP layer's ~5 GB (the drafter is fetched by the load); choosing the MTP later fetches the layer once. *//* Ling-3.2-Air: no Qwen draft pack or DFlash 2; its draft layer is the MTP sidecar, and the only choice that reaches setup is `--mtp on|off` (nothing = the family default: on, except on a card of 12 GB or less); a context the person did not pick is the family's 128K. */const ling=isLing32Family(args.family)||isNemochonkFamily(args.family)||isQwen4Family(args.family);if(ling){const word=[args.mtp,args.drafting,args.drafter].map(v=>String(v??'').toLowerCase()).find(v=>v==='on'||v==='off'||v==='mtp');args={...args,drafting:undefined,drafter:undefined,mtp:word==='off'?'off':word?'on':undefined};}if(!hy4Gguf&&!ling&&(args.drafter===undefined&&args.drafting!==undefined||args.drafter===undefined&&dflash2Served===true)){const d=resolveDrafter(args.drafting,args.family,dflash2Served,dflash2Split);if(d==='dflash2')args={...args,drafter:'dflash2'};else if(d==='off'&&args.mtp===undefined)args={...args,mtp:'off'};}/* Drafting Off: setup is told `--mtp off`, so it fetches no draft layer (the Mac's setup step too: the Terminal's 1821f298d) */const size=snapshot.catalog?.families?.find(f=>f.family===args.family)?.sizes.find(s=>s.model===args.model);const existing=custom?undefined:snapshot.installed?.models?.find(m=>m.model===size?.id);/* A model adopted from the person's own GGUF folder reports that folder's parent as its data folder: it is theirs, not Strata's, so a second preparation never uses it for the packs. */if(args.gguf_dir===undefined&&existing?.ownGgufDir)args={...args,gguf_dir:existing.ownGgufDir,...(args.gguf_files===undefined&&existing.ownGgufFiles?{gguf_files:existing.ownGgufFiles}:{})};if(args.gguf_dir===undefined&&!existing?.ready&&size?.local_files_path&&existsSync(size.local_files_path))args={...args,gguf_dir:size.local_files_path};/* A model that is installed keeps working in the data folder its own run config names (where its pack and draft layer are), whether its files are under it or in the person's own folder: that is never changed or written to the settings from here. Only a folder taken from the app's models folder is the person's choice, and the one the installer is told about. */const own=args.data_dir===undefined?existing?.runDataFolder:undefined;const data=own??nativeDataDirectory(ownFilesDataFolder(args.data_dir??(args.gguf_dir?undefined:existing?.dataFolder)??preferences.downloadDirectory??modelsDirectory?.(),args));if(data&&packaged&&!args.data_dir&&!own)rememberDataFolder(controlSettingsFile(),data);return {...(data?{data_dir:data}:{}),...Object.fromEntries(allowed.filter(k=>args[k]!==undefined).map(k=>[k,args[k]])),/* One card is "gpu", never "gpus" (the installer wants two or more there: "Gpus='0' is not valid", #3203). */...(/^\d{1,2}$/.test(String(args.gpus??''))?{gpu:Number(args.gpus),gpus:undefined}:{}),/* Picture reading is only downloaded when it was asked for (Read pictures); the default stays the smaller download (Hy4-Flash and Inkling-2-Mini default pictures on). */...(packaged&&args.vision===undefined&&!isNativeStrataFamily(args.family)?{vision:'no'}:{}),confirm};}

 function begin(kind,run,metadata={}){if([...jobs.values()].some(j=>j.state==='running'))throw new Error('Finish or cancel the current engine operation first.');const job={id:randomUUID(),kind,state:'running',startedAt:new Date().toISOString(),summary:'Starting…',result:null,error:null,...metadata};for(const [id,old] of jobs)if(jobs.size>=12&&old.state!=='running')jobs.delete(id);jobs.set(job.id,job);emit();void run(job).then(result=>{if(job.state==='running'){Object.assign(job,{state:'done',summary:result?.summary??'Complete',result,finishedAt:new Date().toISOString()});}}).catch(error=>{if(job.state==='running')Object.assign(job,{state:'error',error:error.message,summary:error.message,...(error.details?{details:error.details}:{}),finishedAt:new Date().toISOString()});}).finally(()=>{if(['install','remove','models-move','pictures','update-engine','update-strata','rollback','install-engine-file'].includes(job.kind))invalidateDiskSpace();if(job.kind.startsWith('update')||job.kind==='rollback')disconnect();lastRead=0;emit();void refresh(true);});return state().jobs.find(j=>j.id===job.id);}
 async function watchInstall(job,current){job.summary=current.step??'Resuming preparation status…';job.result={install:current};while(job.state==='running'){await new Promise(r=>setTimeout(r,1500));const result=await tool('strata_install');job.summary=result.summary;job.result=result;emit();if(!result.install?.running){if(result.install?.exit_code!==0)throw new Error(result.install?.error??'Preparation did not finish. Retry to reuse completed files.');return {summary:'Model preparation complete. Load it from Models.'};}}}
 function externalRunning(){return Array.isArray(snapshot.external)?snapshot.external.filter(s=>![...instances.values()].some(i=>i.port===s.port)):[];}
 async function install(job,args){
  if(ready)await ready.catch(()=>{});
  if(job.state!=='running')return;
  if(args.customModelId!==undefined){
   await refresh();
   if(job.state!=='running')return;
   args=customModelArgs(args);
  }
  if(args.family==='qwen38_dense'){
   if(!control?.importDense)throw new Error('Install the Strata Control runtime to register a Q38 Dense model.');
   const registered=await control.importDense(args.gguf_dir,{installDir:installRoot(),context:args.context,kv:args.kv,outputLanguage:args.values?.output_language});
   if(job.state!=='running')return;
   await refresh(true);
   if(args.loadAfter)return loadEngine(job,{model:registered.model,values:args.values});
   return {summary:'Q38 Dense model registered.',result:registered};
  }
  if(externalRunning().length)throw new Error('Stop the native server running outside this UI before preparing files.');
  if(busy(requests().filter(r=>instances.has(r.instanceId))))throw new Error('Finish or cancel requests before preparing model files.');
  if(args.drafterOnly!==true)for(const id of [...instances.keys()])await unload(id);   /* #7918: the draft layer's own download never stops a running model */
  if(job.state!=='running')return;
  /* One engine (owner, 2026-12-14): the first Load of a model that Control moves to the main engine is this install job with ONE step, the move (nothing is downloaded, no setup run, no draft layer fetch), then the model loads. */
  if(args.moveOnly===true)return moveToMain(job,args);
  args=await controlDrafter(args);if(job.state!=='running')return;
  /* The engine comes with the model: the same job makes sure this PC has a usable engine (none installed, or a newer compatible
     one in the signed feed) through Control's component updater, and shows it in the job's own progress (install.engine, install.parts,
     one combined download total). A failed engine download keeps the model files and ends with a retry message. */
  job.engineAbort=new AbortController();
  const engineStep=args.drafterOnly!==true&&!isNemochonkFamily(args.family)&&(!isHy4Family(args.family)||isHy4GgufModel(args.model))&&!isInklingFamily(args.family)&&!isLing32Family(args.family)&&!isQwen4Family(args.family)&&packaged&&typeof control.update==='function'?createEngineStep({control,signal:job.engineAbort.signal,onChange:()=>{if(job.rawResult)publish(job.rawResult);else emit();}}):null;
  const publish=r=>{job.rawResult=r;job.summary=r.summary;job.result=engineStep&&r.install?{...r,install:engineStep.merge(r.install)}:r;emit();};
  /* No usable engine on this PC yet (a first run): the engine comes first, then setup. Setup reads the picture reader and the model families
     from the engine folder (step 4); while the engine was still coming it set pictures off, and Qwen3.6 came up text-only (0.2.15 release
     test). An engine that is there already is checked for a newer one beside the download, as before. */
  let engineTask=null;
  const usableEngine=engineStep&&await control.engine().then(e=>!!e?.usable).catch(()=>false);
  if(job.state!=='running'||job.engineAbort.signal.aborted)return;
  if(engineStep&&!usableEngine){
   publish({summary:job.summary,install:{running:true,parts:[{kind:'model',name:'Model files',state:'waiting',done_gb:0,total_gb:0}]}});
   engineTask=engineStep.run();
   await engineTask;
   if(job.state!=='running')return;
  }
  /* the start call is remembered while it is on its way: a quit meets it (stopInstallForQuit) */
  let result;installStart=tool('strata_install',installArgs(args,true));try{result=await installStart;}finally{installStart=null;}
  publish(result);
  if(engineStep&&!engineTask)engineTask=engineStep.run();
  try{
   let stalled=0,lastStep=null;
   let noInstall=0;
   for(;;){
  if(job.state!=='running')return;
    await new Promise(resolve=>setTimeout(resolve,INSTALL_POLL_MS));
    result=await tool('strata_install');
    /* The Control has no install job (its state was not there, the job never began): the poll used to fall through to a default PLAN (no `install` key) and this loop waited for ever (QA: "Plan: install Qwen3.8-Flash-Next IQ3_S ... Nothing was done yet" for 10+ minutes). Three such answers in a row end the job with a plain error the person can retry. */
    if(!result?.install){if(++noInstall>=3)throw new Error('The preparation did not start. Press Download & load again.');continue;}
    noInstall=0;
    publish(result);
    /* An install that stays "running" on the same step is a stall, not progress: the
       job ends with the step named instead of waiting forever (the GUI's load hung
       after "the last install installed" until it was cancelled by hand). */
    if(result.install?.running){const step=result.install.step??result.summary??'';
     if(step===lastStep){if(++stalled>800)throw new Error('The model preparation stopped making progress at: '+step);}
     else{stalled=0;lastStep=step;}}
    /* A finished install is not always running=false: the MCP keeps "running" for an
       install whose step has already reached its end ("the last install installed"),
       which hung the load before the start. A terminal marker counts as done too. */
    const installDone=result.install&&(!result.install.running||result.install.exit_code!==undefined
      ||/^(installed|done|complete[d]?)$/i.test(String(result.install.step??''))
      ||/the last install installed/i.test(String(result.summary??'')));
    if(installDone){
     if(result.install.exit_code!==undefined&&result.install.exit_code!==0)throw new Error(result.install.error??result.summary);
     if(engineTask){job.summary='Model files are ready. Finishing the engine for this PC…';emit();await engineTask;publish(result);}
     await refresh(true);
     /* Re-preparing already has an exact model id. A first import may need the installed label when Control omits run_id. */
     const runId=typeof result.install.run_id==='string'&&result.install.run_id?result.install.run_id:undefined;
     if(args.customModelId&&runId&&runId!==args.customModelId)throw new Error('The prepared files do not match the selected custom model.');
     const customName=customLabel(args.custom_label);
     const customRow=!args.customModelId&&customName&&!runId?(snapshot.installed?.models??[]).find(m=>m.custom&&m.display_name===customName):undefined;
     const customId=args.customModelId??(customName?(runId??customRow?.model):undefined);
     const note=engineStep?.summaryNote();
     const finalResult=engineStep?job.result:result;
     if(note)return {...finalResult,summary:note};
     /* A context the person picked is kept with a marker (ui_context_chosen), so only an old saved 32K, which has no marker, is read as the old default. */
     const family=result.install.family??args.family??'qwen';
     const size=snapshot.catalog?.families?.find(f=>f.family===family)?.sizes.find(s=>s.model===args.model);
     const model=customId??size?.id??(family==='qwen'?String(args.model).toLowerCase():`${family}-${String(args.model).toLowerCase()}`);
     if(args.contextChosen===true){try{rememberSetting(record(model).path,'ui_context_chosen',true);}catch{/* the install itself is done */}}
     if(args.loadAfter)return loadAfterInstall(job,args,model);
     return finalResult;
    }
   }
  }catch(error){/* A failed model install lets the engine download it started run to its end, so a retry finds the engine (DL99: Qwen3.6's setup stopped
     at step 4 while the engine was still coming, and cancelling it here made every retry fail the same way). Stop still cancels both (cancel()). */
   if(engineTask&&job.state==='running')await engineTask;else job.engineAbort?.abort();
   throw error;}
 }
 /* The load an install job ends with (args.loadAfter): the page's choices (cards, roles, pictures, drafting) go to the Load as they were asked. `model` is the installed run config's id. */
 function loadAfterInstall(job,args,model){const gpusArr=Array.isArray(args.gpus)?args.gpus:typeof args.gpus==='string'?args.gpus.split(',').map(Number).filter(Number.isInteger):args.gpu!==undefined&&Number.isInteger(Number(args.gpu))?[Number(args.gpu)]:undefined;return loadEngine(job,{model,firstLoad:true,/* 0.2.33 (QA 0232, 5070): Drafting = DFlash2 chosen before "Download & load" fetches its drafter in this same job (prepareDrafter), instead of the first Load falling back to the MTP; 0.2.34 owner decision "fetch at install": the load that belongs to an INSTALL fetches the drafter its plan picks (Auto included); a plain Load of an installed model still never does (#7918) */downloadDrafter:true,multiple:!!args.multiple,resourceProfile:args.resourceProfile,vision:args.loadVision,...(args.visionUnavailable===true?{visionUnavailable:true}:{}),...(args.gpuRoles!==undefined?{gpuRoles:args.gpuRoles}:gpusArr?.length?{gpus:gpusArr}:{}),...(typeof args.drafting==='string'||(isLing32Family(args.family)&&LING32_SKIP_CHOICES.includes(args.ling_skip))?{values:{...(typeof args.drafting==='string'?{drafting:args.drafting}:{}),...(isLing32Family(args.family)&&LING32_SKIP_CHOICES.includes(args.ling_skip)?{ling_skip:args.ling_skip}:{})}}:{})});}
 /* One engine (owner, 2026-12-14): the first Load of an installed Qwen4 .strata model that Control moves from strata-q4-lite to the main engine (its row's `move`, strata_control/qwen4_move.py). One install job with real
    progress: the one-time conversion from the files that are on this PC (Control: `strata models move-to-main`, nothing is downloaded), under its own time limit (MOVE_TIMEOUT_MS, not the engine start's 300 s), then the model
    loads on the main engine. The run config is written only after the conversion worked, so a Stop or a failure leaves the model as it was (still on strata-q4-lite) and the next Load tries again. The page says the same
    words while it runs: "Preparing the model for the faster engine (one time, about N min)". */
 async function moveToMain(job,args){
  const id=args.moveModel;
  if(!safeId(id))throw new Error('Choose an installed model.');
  if(!packaged||typeof control.moveToMain!=='function')throw new Error('The faster engine needs the installed Strata app.');
  await refresh(true);if(job.state!=='running')return;
  const row=(snapshot.installed?.models??[]).find(m=>m.model===id);
  if(!row?.configPath||!row.move)throw new Error('This model needs no move to the faster engine.');
  if(!row.move.ok)throw new Error(row.move.note||'The model cannot be prepared for the faster engine now. Nothing was changed.');
  const words=`Preparing the model for the faster engine (one time, about ${row.move.minutes} min)`;
  job.summary=words;job.details=undefined;job.result={install:{running:true,label:words}};emit();
  const abort=new AbortController();job.abort=abort;
  let got;
  try{got=await control.moveToMain({configPath:row.configPath,signal:abort.signal,onEvent:event=>{if(job.state!=='running')return;if(event?.event==='line'){const text=String(event.text??'').trim();if(text&&!/^Preparing the model for the faster engine/i.test(text)){job.details=text;emit();}}}});}
  finally{job.abort=undefined;}
  await refresh(true);
  if(job.state!=='running')return;
  if(got?.moved!==true)throw new Error(got?.note||'The model could not be prepared for the faster engine. Nothing was changed, and the next Load tries again.');
  job.details=undefined;
  if(args.loadAfter)return loadAfterInstall(job,args,id);
  return {summary:'The model is ready on the faster engine. Load it from Models.'};}
 function terminate(proc,signal='SIGTERM'){if(!proc)return;if(process.platform!=='win32'&&proc.pid){try{process.kill(-proc.pid,signal);return;}catch{}}proc.kill(signal);}
 async function stopProcess(proc){if(!proc||proc.exitCode!=null)return;await new Promise(resolve=>{const timeout=setTimeout(()=>{terminate(proc,'SIGKILL');resolve();},8000);proc.once('exit',()=>{clearTimeout(timeout);resolve();});terminate(proc);});}
 async function unload(id,force=false){const instance=instances.get(id);if(!instance)throw new Error('This model is no longer loaded.');if(!force&&[...jobs.values()].some(j=>j.kind==='benchmark'&&j.state==='running'&&j.instanceId===id))throw new Error('Stop the benchmark before unloading this model.');if(!force&&busy(requests().filter(r=>r.instanceId===id)))throw new Error('Finish or cancel this model’s requests first.');if(!force&&instance.status==='unloading')throw new Error('The model is already unloading.');
  const observed=observedInstances.get(instance);
  if(jobs.get(observed?.job)?.state==='cancelled')observed?.capture.finish('cancelled');
  instance.status='unloading';emit();if(instance.profile){try{
    const result=await control.stop(instance.profile);
    if(result?.ok===false && !['stopped','absent'].includes(result.state))throw new Error('Control could not confirm that the model stopped.');
  }catch(error){observed?.capture.failure(error);if(!force){instance.status='error';instance.error=error.message;emit();throw error;}}}else await stopProcess(processes.get(id));observed?.capture.finish('stopped');stopQ36Watch(id);processes.delete(id);instances.delete(id);if(![...instances.values()].some(i=>i.status==='ready')&&timer){clearInterval(timer);timer=null;}try{unlinkSync(instance.configPath);}catch{}if(defaultId===id)defaultId=instances.keys().next().value??null;emit();return state();}
 /* Delete a downloaded model: stop it first, then the installer removes the model's own files and its run config and keeps
    whatever another installed model still uses (shared MTP draft, shared PLE shard). */
 /* "Reset this model's settings" (A9): Control's strata_reset_model puts the run config back to the current defaults and keeps the files. The plan text (what goes, what stays)
    is shown by the page before anything is done; the reset job unloads the model, resets it and then prepares it again with the page's own choices (args.install), so the
    model comes back with settings planned by this version. */
 async function resetPlan(args){if(!safeId(args?.model))throw new Error('Choose an installed model.');await refresh();const result=await tool('strata_reset_model',{model:args.model});return {model:args.model,summary:String(result?.summary??''),plan:result?.plan??null};}
 async function resetModel(job,args){if(!safeId(args.model))throw new Error('Choose an installed model.');
  if(externalRunning().length)throw new Error('Stop the native server running outside this UI before resetting a model.');
  if(!args.install||typeof args.install!=='object')throw new Error('Choose how to prepare the model after the reset.');
  for(const instance of [...instances.values()].filter(i=>i.model===args.model)){if(busy(requests().filter(r=>r.instanceId===instance.id)))throw new Error('Finish or cancel requests before resetting this model.');await unload(instance.id);}
  job.summary='Resetting this model’s settings…';emit();
  await tool('strata_reset_model',{model:args.model,confirm:true});
  await refresh(true);if(job.state!=='running')return;
  return install(job,{...args.install,model:args.install.model??args.model});}
 /* The v2 -> v3 update of an installed Qwen4-35B-A3B Compact / Balanced (Control: strata models update). The v2 file stays a valid install and runs until the person asks: the model is unloaded for the swap, the new file is
    downloaded beside the old one, checked, swapped in and its main-route conversion made again; any failure leaves v2 as it was (the job ends with Control's plain sentence), and a Stop keeps the checked download. */
 async function updateModelFile(job,args){if(!safeId(args.model))throw new Error('Choose an installed model.');
  if(!packaged||typeof control.modelUpdate!=='function')throw new Error('The update needs the installed Strata app.');
  const row=(snapshot.installed?.models??[]).find(m=>m.model===args.model);
  if(!row?.configPath||!row.update)throw new Error('This model has no update to install.');
  if(externalRunning().length)throw new Error('Stop the native server running outside this UI before updating a model.');
  for(const instance of [...instances.values()].filter(i=>i.model===args.model)){if(busy(requests().filter(r=>r.instanceId===instance.id)))throw new Error('Finish or cancel requests before updating this model.');await unload(instance.id);}
  if(job.state!=='running')return;
  const abort=new AbortController();job.abort=abort;
  job.summary='Updating to the v3 file…';job.details=undefined;emit();
  let got;
  try{got=await control.modelUpdate({configPath:row.configPath,signal:abort.signal,onEvent:event=>{if(job.state!=='running')return;if(event?.event==='progress'){job.summary='Updating to the v3 file…';job.details=event.total>1&&event.done<event.total?`${(event.done/1e9).toFixed(2)} of ${(event.total/1e9).toFixed(2)} GB`:undefined;emit();}else if(event?.event==='line'&&/Preparing the model/i.test(String(event.text??''))){job.summary='Preparing the model for the new file…';job.details=undefined;emit();}}});}
  finally{job.abort=undefined;}
  await refresh(true);
  if(job.state!=='running')return;
  if(got?.updated!==true)throw new Error(got?.note||'The update did not finish. Nothing was changed.');
  return {summary:'Updated to the v3 file. Load the model from Models.'};}
 async function removeModel(job,args){if(!safeId(args.model))throw new Error('Choose an installed model.');
  if(externalRunning().length)throw new Error('Stop the native server running outside this UI before deleting a model.');
  for(const instance of [...instances.values()].filter(i=>i.model===args.model)){if(busy(requests().filter(r=>r.instanceId===instance.id)))throw new Error('Finish or cancel requests before deleting this model.');await unload(instance.id);}
  /* A custom build is a reference to the person's own files: only Strata's run config is removed (Control does it), the model files stay where they are. */
  const customRow=(snapshot.installed?.models??[]).find(m=>m.model===args.model&&m.custom===true);
  job.summary=customRow?'Removing from Strata…':'Deleting downloaded files…';emit();
  const result=await tool('strata_remove',{model:args.model,confirm:true});
  if(result.failed?.length)throw new Error(`Some files could not be removed: ${result.failed.slice(0,3).join('; ')}`);
  await refresh(true);
  /* Verify it is really gone: the model must no longer be listed as installed, and the files the plan named must not exist. */
  const still=(result.plan?.remove??[]).map(i=>i.path).filter(p=>{try{return existsSync(p);}catch{return false;}});
  if(still.length)throw new Error(`Some files could not be removed: ${still.slice(0,3).map(p=>basename(p)).join('; ')}`);
return {summary:result.summary??(customRow?'Removed from Strata. Your model files were left in place.':'Deleted'),removed:result.plan?.gb??null};}
 /* The configuration a load starts the engine with (before its port and key): the saved model config, the user's choices and the resource profile. The tuner measures exactly this, so a saved tuning belongs to the same choices a load makes. */
 /* DeepSeek-V4.1-Flash-1214 is active and supported (0.2.39+): never treated as retired. */
 /* Control's ceiling for one start wait, read from the Control this app actually found rather than guessed from its version. The
    app starts a model with `strata runtime start --wait`, and that wait is checked three times before the engine is reached: by
    management.runtime_action, by the operation record written before the start (journal), and by runtime.start itself. 27cbbfe6
    raised only the runtime's, so a longer wait died with `start wait must be finite seconds in 0..600` and then with
    `direct runtime intent has an invalid timeout`. The app therefore asks for the longer wait only when a Control's own sources
    say all three agree, and keeps today's 600 s whenever one of them still names a ceiling of its own. Reading the installed
    Control to learn what it supports is what the field list and the /v1/responses capability already do. */
 const START_WAIT_CEILING=600;
 let ceilingCache={dir:'',time:0,value:START_WAIT_CEILING};
 function followsRuntimeCeiling(text,marker){
  /* The marker picks the one line that bounds the wait (`"wait_s": (` in the record's range table, `"start wait"` in the CLI
     validator), because both files name those keys elsewhere. A line that still spells out 600 is a ceiling of its own. */
  const line=(String(text).split(/\r?\n/).find(l=>l.includes(marker))??'');
  return /runtime\.MAX_START_WAIT|start_wait_max/.test(line)&&!/\b600\b/.test(line);
 }
 function startWaitCeiling(){
  const dir=control?.control?.dir??'';if(!dir)return START_WAIT_CEILING;
  const files=['management.py','journal.py','runtime.py'].map(name=>join(dir,'strata_control',name));
  let time=0;
  try{time=Math.max(...files.map(f=>statSync(f).mtimeMs));}catch{return START_WAIT_CEILING;}
  if(ceilingCache.dir===dir&&ceilingCache.time===time)return ceilingCache.value;
  let value=START_WAIT_CEILING;
  try{
   const [management,journal]=files.slice(0,2).map(f=>readFileSync(f,'utf8'));
   // both gates must hand the ceiling to the runtime, or the wait would be refused on the way to it
   if(followsRuntimeCeiling(management,'"start wait"')&&followsRuntimeCeiling(journal,'"wait_s": (')){
    const declared=Number(readFileSync(files[2],'utf8').match(/^MAX_START_WAIT\s*=\s*(\d+)/m)?.[1]);
    if(Number.isFinite(declared)&&declared>value)value=declared;
   }
  }catch{value=START_WAIT_CEILING;}
  ceilingCache={dir,time,value};return value;
 }
 /* How long a start waits for this model, in the same shape as `strata launch`'s figure (#3949 #3459 #4191): ten minutes, about eight
    more seconds per GB above 40 GB, never more than this Control accepts. A model nobody can size keeps the 300 s it always had.
    The run config's engine_ready_s is the floor, not the ceiling: the server reads that number and ends the engine when it runs out,
    so the start must never give up before the server does. */
 function startWaitFor(config,entry,model){
  const ceiling=startWaitCeiling(),ready=Number(config?.engine_ready_s)||0;
  const known=Number(entry?.diskGb),fromDisk=Number.isFinite(known)&&known>0?known:0;
  const gb=fromDisk||Number((snapshot.catalog?.families??[]).flatMap(f=>f.sizes??[]).find(s=>s.id===model)?.download_gb)||0;
  const sized=gb>40?Math.max(300,600+(gb-40)*8):300;
  /* Ling-3.2-Air: a tiered start fills its expert store (the card's hot experts, the pinned RAM) before READY: up to 30 minutes, as serve's own window (serve/ling32_kind.py ready_window). */
  const floor=isNemochonk(config)?NEMOCHONK_READY_S:isLing32(config)?LING32_READY_S:isQwen4(config)?QWEN4_READY_S:300;
  return Math.trunc(Math.max(300,Math.min(ceiling,Math.max(ready,sized,floor))));
 }
 function buildConfig(args,config,drafter=null){
  if(denseConfig(config))return {cfg:denseRunConfig(config,args),resources:null,visionPreferences:{},parallelChoice:{explicit:true},parallelNote:null};
  /* `visionUnavailable`: this engine has no picture reader, so the run goes without pictures but nothing is saved: the model's own setting stays what the person had (it used to save "off", and the model stayed off after the engine got the reader). */
  const noReader=args.visionUnavailable===true;
  const family=snapshot.catalog?.families?.find(f=>f.sizes?.some(s=>s.id===args.model))?.family;
  const policy=nativeServingPolicy(config,family);
  if(policy.id==='q38'&&args.kv!==undefined)config=applyOrdinaryKv(config,args.kv,policy);
  const deepSeek=policy.id==='deepseek41';
  const isQ36=policy.id==='q36';
  // DeepSeek owns its picture tower and consumes a --vision on/off pair, not the Qwen reader.
  const vision=deepSeek?undefined:runtimeVision(config,noReader?'no':args.vision);
  const visionPreferences=args.vision!==undefined&&!noReader?{ui_vision_enabled:args.vision!=='no',ui_vision_device:args.vision==='no'?config.ui_vision_device??'yes':args.vision,ui_vision_chosen:true}:{};/* ui_vision_chosen: this choice was made with a reader present (0.2.14); an older off without it may be the one 0.2.9 saved when the engine had no reader */
  /* The engine options the person set by hand (user_args, and what they wrote into "args" since the last write) go over everything the app generates, and an
     explicit GPU-memory reserve (the Expert setting, user_args, a value they wrote) is never replaced by the safety default (#3215 #3270 #3216). */
  const values0=args.values??{},cleared='vram_reserve_mib' in values0&&(values0.vram_reserve_mib===null||values0.vram_reserve_mib===''),base0=cleared?{...config,vram_reserve_mib:undefined,[USER_KEY]:setUserFlag(config[USER_KEY],'--vram-reserve-mib',null)}:config;
  let mine=captureUserArgs(base0);const asked=cleared?null:reserveChoice({...base0,[USER_KEY]:mine},snapshot.hardware,values0).asked;
  if(asked!==null)mine=setUserFlag(mine,'--vram-reserve-mib',asked);
  const resources=args.resourceProfile?resourceSettings({...base0,[USER_KEY]:mine,vision},snapshot.hardware,args.resourceProfile,modelArena(args.model),values0):null;
  const cfg={...config,...visionPreferences,...(args.contextChosen===true?{ui_context_chosen:true}:{}),...(resources?{...resources,ui_resource_profile:args.resourceProfile}:{}),host:'127.0.0.1',open_browser:false,...validateNativeSettings(args.values??{}),vision};
  if(!cfg.arch&&(policy.id==='q38'||deepSeek))cfg.arch=policy.runtimeArch;
  /* The app's suggested cards only fill a gap: a model whose settings file already names its GPUs ("gpu": [1, 0], with "gpu_order": "as_given") keeps them (#3256). A card the person picked in the screen always wins, and a card setup named for itself is not a choice. */
  const namedInFile=((Array.isArray(config.gpu)?config.gpu.length>0:config.gpu!==undefined&&config.gpu!==null&&config.gpu!=='')||!!config.gpu_roles)&&!setupPickedOneCard(config,snapshot.hardware);
  /* Roles chosen in the screen (Main / Helper / Off per card, gpu-roles.mjs): the card list is the roles' mirror - Helpers first, the Main card LAST, Off cards left out - with "gpu_roles" beside it. Every card Off is allowed: the server says plainly what the engine can do. */
  const nativeEp=isNativeStrata(cfg);
  if(args.gpuRoles!==undefined){const make=snapshot.hardware?.engine_vendor,cards=(snapshot.hardware?.gpus??[]).filter(g=>!make||!g.vendor||g.vendor===make),named=parseRoles(args.gpuRoles);if(!named)throw new Error('Choose Main, Helper or Off for each graphics card, with one Main.');const known=new Set(cards.map(g=>g.index));if(Object.keys(named).some(k=>!known.has(Number(k))))throw new Error('Choose detected graphics cards.');const roles=Object.fromEntries(cards.map(g=>[g.index,named[g.index]??'off'])),m=mirrorRoles(roles,cards);for(const k of ['gpu','gpu_order','gpu_none','gpu_roles','gpu_cards','hip_ordinal'])delete cfg[k];Object.assign(cfg,m);const count=Array.isArray(m.gpu)?m.gpu.length:m.gpu_none?0:1;if(nativeEp){delete cfg.layer_split;}else{cfg.layer_split=count>1?validateNativeSettings({layer_split:args.layerSplit??'auto'}).layer_split:'auto';if(cfg.layer_split!=='auto'&&cfg.layer_split.split(',').length!==count-1)throw new Error('Choose one layer split point between each pair of GPUs.');}}
  else   if(args.gpus!==undefined&&!(args.gpusFromRecommendation&&namedInFile)){const detected=new Set((snapshot.hardware?.gpus??[]).map(g=>g.index));if(!Array.isArray(args.gpus)||!args.gpus.length||new Set(args.gpus).size!==args.gpus.length||args.gpus.some(g=>!Number.isInteger(g)||!detected.has(g)))throw new Error('Choose distinct detected GPUs. CPU-only text inference is not supported by this native adapter.');cfg.gpu=args.gpus.length===1?args.gpus[0]:args.gpus;for(const k of ['gpu_roles','gpu_cards','gpu_none'])delete cfg[k];delete cfg.hip_ordinal;if(nativeEp){delete cfg.layer_split;}else{cfg.layer_split=args.gpus.length>1?validateNativeSettings({layer_split:args.layerSplit??'auto'}).layer_split:'auto';if(cfg.layer_split!=='auto'&&cfg.layer_split.split(',').length!==args.gpus.length-1)throw new Error('Choose one layer split point between each pair of GPUs.');}}
  if(!isNativeStrata(cfg)&&cfg.vram_reserve_mib!==undefined&&cfg.vram_reserve_mib!==null){cfg.args=[...(cfg.args??[])];const at=cfg.args.indexOf('--vram-reserve-mib');if(at>=0)cfg.args.splice(at,2);cfg.args.push('--vram-reserve-mib',String(cfg.vram_reserve_mib));}
  /* Ling-3.2-Air's Expert skip (a Load's values, the Models page): Medium = `--skip-tau 0.05` as the person's option (it survives setup and every later Load), Off = no pair anywhere; no choice in the Load leaves the saved config as it is (the default start is unchanged). */
  if(isLing32(cfg)&&cfg.ling_skip!==undefined){if(LING32_SKIP_CHOICES.includes(cfg.ling_skip)){mine=setUserFlag(mine,LING32_SKIP_FLAG,cfg.ling_skip==='medium'?LING32_SKIP_MEDIUM:null);cfg.args=withoutLing32Skip(cfg.args);}delete cfg.ling_skip;}else if(!isLing32(cfg))delete cfg.ling_skip;
  if(mine.length){cfg.args=mergeUserArgs(cfg.args??[],mine);cfg[USER_KEY]=mine;}else delete cfg[USER_KEY];
  /* Inkling's Expert scratch folder: a drive with too little room is redirected (USB or fixed) from the directories the config's env names, and the redirected folder is kept in the person's own args too. */
  if(isInkling(cfg)&&Array.isArray(cfg.args)&&cfg.args.includes('--expert-cache-dir')){
   const scratchEnv=cfg.env&&typeof cfg.env==='object'?{...process.env,...cfg.env}:process.env;
   const scratch=resolveInklingScratch(cfg.args,cfg,args.model,{env:scratchEnv});
   cfg.args=scratch.args;
   if(scratch.redirectedTo&&Array.isArray(cfg[USER_KEY])&&cfg[USER_KEY].includes('--expert-cache-dir')){
    cfg[USER_KEY]=setUserFlag(cfg[USER_KEY],'--expert-cache-dir',scratch.redirectedTo);
   }
  }
    const inklingContext=sc117RunContext(args.model,cfg.arch,args.context);
 if(inklingContext!==undefined){
  cfg.args=withInklingContext(cfg.args,inklingContext);
  if(cfg[USER_KEY])cfg[USER_KEY]=setUserFlag(setUserFlag(cfg[USER_KEY],'--ctx',null),'--max-context',null);
 }
  if(cfg.vision){if(cfg.vision_tokens!=null)cfg.vision={...cfg.vision,max_tokens:cfg.vision_tokens};if(cfg.vision_min_tokens!=null)cfg.vision={...cfg.vision,min_tokens:cfg.vision_min_tokens};}cfg.mcp={...(cfg.mcp??{}),...(cfg.mcp_timeout_s!=null?{timeout_s:cfg.mcp_timeout_s}:{}),...(cfg.mcp_max_rounds!=null?{max_rounds:cfg.mcp_max_rounds}:{}),...(cfg.mcp_max_result_chars!=null?{max_result_chars:cfg.mcp_max_result_chars}:{})};
  /* The model's own choices win over what setup wrote into the arguments: "Draft layer (MTP)" off leaves --mtp out of every start, and a picture reading that is off leaves --vision out (setup writes both again whenever it runs; the saved settings are applied here, on every load). */
  if((cfg.mtp===false||cfg.drafting==='off')&&Array.isArray(cfg.args))cfg.args=withoutDraftLayer(cfg.args);
  if((cfg.mtp===false||cfg.drafting==='off')&&isHy4Gguf(cfg)&&Array.isArray(cfg.args))cfg.args=withoutHy4GgufDrafting(cfg.args);   /* a Hy4-Flash GGUF also drafts with --draft-tokens N (or Dfly): all of it goes */
  /* The Qwen engine's --vision stands alone, so it goes (with a picture word after it, if an older file has one); Hy4-Flash & Inkling-2-Mini pass --vision <shard.strata> directly in args and keep it unless pictures are turned off. */
  const deepSeekPack = deepSeek && cfg.args?.includes('--pack');
  if(isNativeStrata(cfg) && !deepSeekPack){if((noReader||args.vision==='no'||(args.vision===undefined&&config.ui_vision_enabled===false))&&Array.isArray(cfg.args))cfg.args=withoutNativeStrataVision(cfg,cfg.args);}
  else if(deepSeek){
   const off=noReader||args.vision==='no'||(args.vision===undefined&&config.ui_vision_enabled===false);
   const mode=off?'off':args.vision&&deepSeekPictures(cfg)?'on':null;
   if(mode){
    const list=[...(cfg.args??[])],at=list.indexOf('--vision');
    if(at<0)list.push('--vision',mode);
    else if(['off','on'].includes(list[at+1]))list[at+1]=mode;
    else throw new Error('DeepSeek --vision requires on or off.');
    cfg.args=list;
   }
  }
  else if(!cfg.vision&&Array.isArray(cfg.args))cfg.args=withoutVisionFlag(cfg.args);
  /* NemoChonk: the picture reader runs on the processor below a 24 GB card and on the card from 24 GB (unified memory counts as 24 GB or more); the Load's word (cpu / gpu / yes = Automatic / no) goes into the run config's nemochonk_vision_device, no takes the shard out of this start */
  if(isNemochonk(cfg)&&(noReader||args.vision!==undefined)){for(const [k,v] of Object.entries(nemochonkVisionPatch(noReader?'no':args.vision,nemochonkPicturesCard(snapshot.hardware)))){if(v===null)delete cfg[k];else cfg[k]=v;}}
  if(isGlimmer(cfg)&&(noReader||args.vision!==undefined)){for(const [k,v] of Object.entries(glimmerVisionPatch(noReader?'no':args.vision,glimmerPicturesCard(snapshot.hardware)))){if(v===null)delete cfg[k];else cfg[k]=v;}}
  if(isGlimmer(cfg)&&!noReader&&args.vision!=='no'&&!(args.vision===undefined&&config.ui_vision_enabled===false)&&Array.isArray(cfg.args)){const dev=cfg[GLIMMER_VISION_DEVICE_KEY]||glimmerVisionDevice(glimmerPicturesCard(snapshot.hardware),null);const at=cfg.args.indexOf('--vision-mode');if(at>=0&&at+1<cfg.args.length)cfg.args[at+1]=dev;else if(cfg.args.includes('--mmproj'))cfg.args=[...cfg.args,'--vision-mode',dev];}
  if(!deepSeekPack&&isDsv41(cfg)&&(noReader||args.vision!==undefined)){for(const [k,v] of Object.entries(dsv41VisionPatch(noReader?'no':args.vision,dsv41PicturesCard(snapshot.hardware)))){if(v===null)delete cfg[k];else cfg[k]=v;}}
  if(!deepSeekPack&&isDsv41(cfg)&&!noReader&&args.vision!=='no'&&!(args.vision===undefined&&config.ui_vision_enabled===false)&&Array.isArray(cfg.args)){const dev=cfg[DSV41_VISION_DEVICE_KEY]||dsv41VisionDevice(dsv41PicturesCard(snapshot.hardware),null);const at=cfg.args.indexOf('--vision-mode');if(at>=0&&at+1<cfg.args.length)cfg.args[at+1]=dev;else if(cfg.args.includes('--mmproj'))cfg.args=[...cfg.args,'--vision-mode',dev];}
  if(isNemochonk(cfg)&&!noReader&&args.vision!=='no'&&!(args.vision===undefined&&config.ui_vision_enabled===false)){Object.assign(cfg,nemochonkVisionSync(cfg,nemochonkPicturesCard(snapshot.hardware)));}   /* a pack reads --vision FILE --vision-mode cpu|gpu, a GGUF --mmproj; the keys say the same (serve rebuilds from them) */
  if(isNemochonk(cfg))Object.assign(cfg,nemochonkNormalized(cfg));   /* reasoning_effort is written max, never xhigh */
  /* Ling-3.2-Air: its draft layer is the MTP sidecar named by "ling32_mtp" in the run config (serve turns it into the engine's flags). The "Draft layer (MTP)" switch off leaves the key out of this start (the saved file keeps it); on, with no key saved, takes the sidecar the installer put beside the model. "drafting": "off" in a Ling file only says there is no Qwen draft pack. */
  if(isQwen4(cfg)&&cfg.q4_loop!==undefined){const choice=cfg.q4_loop;delete cfg.q4_loop;if(QWEN4_LOOP_CHOICES.includes(choice)){const path=qwen4LoopPath(cfg,repo());if(choice==='on'&&qwen4LoopReadyFor(cfg)&&!path)throw new Error(QWEN4_LOOP_MISSING);const done=qwen4WithLoop(cfg,choice,path);for(const k of Object.keys(cfg))if(!(k in done))delete cfg[k];Object.assign(cfg,done);}}else if(!isQwen4(cfg))delete cfg.q4_loop;   /* Loop (2 steps), off unless chosen: the key and the two flags, or neither */
  if(isQwen4(cfg)){const clean=qwen4WithoutStaleLoop(cfg);if(clean!==cfg){for(const k of Object.keys(cfg))if(!(k in clean))delete cfg[k];Object.assign(cfg,clean);}}   /* Loop Off: no Loop flag of either spelling in this start's args or user_args */
  if(isQwen4(cfg)&&!qwen4MtpReadyFor(cfg)){delete cfg.q4_mtp;delete cfg[QWEN4_MTP_KEY];delete cfg[QWEN4_MTP_MODE_KEY];}   /* a .strata build: the engine takes no MTP yet (qwen4_family.STRATA_BUILD_FLAG_READY): no key, no flag */
  else if(isQwen4(cfg)&&cfg.q4_mtp!==undefined){if(cfg.q4_mtp!==null){for(const [k,v] of Object.entries(qwen4MtpPatch(cfg.q4_mtp))){if(v===null)delete cfg[k];else cfg[k]=v;}if(cfg.q4_mtp!=='dflash2'&&cfg.drafting==='dflash2')cfg.drafting='off';}delete cfg.q4_mtp;}else if(!isQwen4(cfg))delete cfg.q4_mtp;
  if(isQwen4(cfg)&&!qwen4VisionReadyFor(cfg,undefined,controlPictures(args.model))&&Array.isArray(cfg.args))cfg.args=withoutQwen4Vision(cfg.args);   /* ... and no --vision either */
     /* Qwen4-35B-A3B: the same Draft layer menu, its own key (qwen4_mtp is the sidecar's path) */
  if(isNemochonk(cfg)&&cfg.ling_mtp!==undefined){if(cfg.ling_mtp!==null)for(const [k,v] of Object.entries(nemochonkMtpPatch(cfg.ling_mtp))){if(v===null)delete cfg[k];else cfg[k]=v;}delete cfg.ling_mtp;}   /* NemoChonk-Nano-95B-A7B: the same Draft layer menu (off / on / auto) over its DMTP5 shard */
  if(isNemochonk(cfg)){if(cfg.mtp===false)delete cfg[NEMOCHONK_DMTP5_KEY];else if(cfg.mtp===true&&!cfg[NEMOCHONK_DMTP5_KEY]){const at=(cfg.args??[]).indexOf('--model'),model=at>=0?cfg.args[at+1]:null,side=model?join(dirname(resolve(repo(),model)),NEMOCHONK_DMTP5_FILE):null;if(side&&existsSync(side))cfg[NEMOCHONK_DMTP5_KEY]=side;}}   /* off leaves the shard out of this start (the saved file keeps it); on, with no key saved, takes the shard the installer put beside the model */
  if(isGlimmer(cfg)&&cfg.ling_mtp!==undefined){if(cfg.ling_mtp!==null)for(const [k,v] of Object.entries(glimmerMtpPatch(cfg.ling_mtp))){if(v===null)delete cfg[k];else cfg[k]=v;}delete cfg.ling_mtp;}
  if(isGlimmer(cfg)){if(cfg.mtp===false){delete cfg[GLIMMER_DRAFT_KEY];if(Array.isArray(cfg.args)){const a=[];for(let i=0;i<cfg.args.length;i++){if(cfg.args[i]==='--draft'){if(i+1<cfg.args.length&&!String(cfg.args[i+1]).startsWith('--'))i++;continue;}a.push(cfg.args[i]);}cfg.args=a;}}else if(cfg.mtp===true&&!cfg[GLIMMER_DRAFT_KEY]){const at=(cfg.args??[]).indexOf('--model'),model=at>=0?cfg.args[at+1]:null,side=model?join(dirname(resolve(repo(),model)),GLIMMER_DFLASH_FILE):null;if(side&&existsSync(side)){cfg[GLIMMER_DRAFT_KEY]=side;if(Array.isArray(cfg.args)&&!cfg.args.includes('--draft'))cfg.args=[...cfg.args,'--draft',side];}}if(Array.isArray(cfg.args)){const ec=cfg[GLIMMER_ENGRAM_CORR_KEY]||process.env.STRATA_MUSE_ENGRAM_CORR_FILE;if(typeof ec==='string'&&ec.trim()&&!cfg.args.includes('--engram-corr')){cfg.args=[...cfg.args,'--engram-corr',ec.trim()];const s3=cfg[GLIMMER_DSV41_SHARD3_KEY]||process.env.STRATA_MUSE_DSV41_SHARD3;if(typeof s3==='string'&&s3.trim()&&!cfg.args.includes('--dsv41-shard3'))cfg.args=[...cfg.args,'--dsv41-shard3',s3.trim()];}const qsa=cfg[GLIMMER_QSA_INDEX_KEY]||process.env.STRATA_MUSE_QSA_INDEX;if(typeof qsa==='string'&&qsa.trim()&&!cfg.args.includes('--qsa-index'))cfg.args=[...cfg.args,'--qsa-index',qsa.trim()];}}
  if(isDsv41(cfg)&&cfg.ling_mtp!==undefined){if(cfg.ling_mtp!==null)for(const [k,v] of Object.entries(dsv41MtpPatch(cfg.ling_mtp))){if(v===null)delete cfg[k];else cfg[k]=v;}delete cfg.ling_mtp;}
  if(isDsv41(cfg)){if(cfg.mtp===false){delete cfg[DSV41_DSPARK_KEY];if(Array.isArray(cfg.args)){const a=[];for(let i=0;i<cfg.args.length;i++){if(cfg.args[i]==='--dspark-gguf'||cfg.args[i]==='--dspark'){if(i+1<cfg.args.length&&!String(cfg.args[i+1]).startsWith('--'))i++;continue;}a.push(cfg.args[i]);}cfg.args=[...a,'--dspark','off'];}}else if(cfg.mtp===true&&!cfg[DSV41_DSPARK_KEY]){const at=(cfg.args??[]).indexOf('--model'),model=at>=0?cfg.args[at+1]:null,side=model?join(dirname(resolve(repo(),model)),DSV41_DSPARK_FILE):null;if(side&&existsSync(side)){cfg[DSV41_DSPARK_KEY]=side;if(Array.isArray(cfg.args)&&!cfg.args.includes('--dspark-gguf'))cfg.args=[...cfg.args,'--dspark-gguf',side];}}}
  if(isLing32(cfg)&&cfg.ling_mtp!==undefined){if(cfg.ling_mtp!==null)for(const [k,v] of Object.entries(ling32MtpPatch(cfg.ling_mtp))){if(v===null)delete cfg[k];else cfg[k]=v;}delete cfg.ling_mtp;}   /* the Draft layer menu of the Models page (a Load's values) or the settings: off / on / auto */
  if(isQwen4(cfg)){if(cfg.mtp===false)delete cfg[QWEN4_MTP_KEY];else if(cfg.mtp===true&&!cfg[QWEN4_MTP_KEY]){const at=(cfg.args??[]).findIndex(a=>a==='--native'||a==='--model'),model=at>=0?cfg.args[at+1]:null,side=model?join(dirname(resolve(repo(),model)),QWEN4_MTP_FILE):null;if(side&&existsSync(side))cfg[QWEN4_MTP_KEY]=side;}}
  if(isLing32(cfg)){if(cfg.mtp===false)delete cfg[LING32_MTP_KEY];else if(cfg.mtp===true&&!cfg[LING32_MTP_KEY]){const at=(cfg.args??[]).indexOf('--model'),model=at>=0?cfg.args[at+1]:null,side=model?join(dirname(resolve(repo(),model)),LING32_MTP_FILE):null;if(side&&existsSync(side))cfg[LING32_MTP_KEY]=side;}}
  for(const arg of cfg.args??[])if(arg.endsWith('.gguf')&&!existsSync(resolve(repo(),arg)))throw new Error('An engine argument names a missing GGUF. Restore the saved arguments or repair the files.');
  for(const arg of cfg.args??[])if(isNativeStrata(cfg)&&arg.endsWith('.strata')&&!existsSync(resolve(repo(),arg)))throw new Error(isInkling(cfg)?'An Inkling-2-Mini file is missing. Restore the saved arguments or download the model again.':isLing32(cfg)?'A Ling-3.2-Air file is missing. Restore the saved arguments or download the model again.':isNemochonk(cfg)?'A NemoChonk-Nano-95B-A7B file is missing. Restore the saved arguments or download the model again.':isQwen4(cfg)?'A Qwen4-35B-A3B file is missing. Restore the saved arguments or download the model again.':'A Hy4-Flash file is missing. Restore the saved arguments or download the model again.');
  /* The app's own choice of request slots (4, fewer where the card has no room) is part of the configuration, so a tune measures the engine a load will start: slots take VRAM from the expert cache. */
  const parallelChoice=packaged&&!deepSeek&&!isQ36&&!isNemochonk(cfg)&&!isHy4(cfg)&&!isLing32(cfg)&&!isQwen4(cfg)?chooseParallel({config:cfg,values:args.values??{},drafter,hardware:snapshot.hardware?.gpus?.length?snapshot.hardware:{gpus:hardwareProbe()??[]}}):null;
  let parallelNote=null;
  /* The agent asks for long answers (a thinking model can use most of the window): let the engine clamp the output to what is left of the context instead of refusing the request. */
  if(packaged&&!deepSeek&&!isQ36&&cfg.fit_max_tokens===undefined)cfg.fit_max_tokens=true;
  /* Keep reasoning-effort overrides at the trailing turn (#458 / #7241) so switching thinking effort mid-chat never flushes the cached conversation prefix, and pin Inkling's shared system prefix across sessions. */
  if(cfg.effort_position===undefined)cfg.effort_position='end';
  if(isInkling(cfg)&&cfg.env?.STRATA_INKLING_SHARED_PREFIX===undefined)cfg.env={...(cfg.env??{}),STRATA_INKLING_SHARED_PREFIX:'1'};
  if(isQwen4(cfg)&&cfg.parallel!==undefined){const slots=qwen4ParallelFor(cfg);if(slots===undefined)delete cfg.parallel;else cfg.parallel=slots;}   /* Qwen4 .strata: Concurrent requests only where the engine takes --parallel (off until it does) and never with Loop on (one request at a time) */
  if(parallelChoice){const applied=applyParallel(cfg,parallelChoice);for(const k of Object.keys(cfg))if(!(k in applied.cfg))delete cfg[k];Object.assign(cfg,applied.cfg);parallelNote=applied.note;}
  /* One slot: the engine parks the chat in host RAM before a helper request would overwrite it (#7620; slot-cache-policy.mjs). Serve passes it to an engine that has the option. */
  if(isInkling(cfg)){const mib=slotCacheMib({parallel:cfg.parallel,ramGb:snapshot.hardware?.ram_gb,configured:cfg.slot_cache_mib});if(mib>0)cfg.slot_cache_mib=mib;}
  // Do not persist a generated Q38 reserve as a user-requested Q36 flag on the next load.
  if(isQ36&&resources&&asked===null){
   delete resources.vram_reserve_mib;
   if(Array.isArray(resources.args))resources.args=setUserFlag(resources.args,'--vram-reserve-mib',null);
  }
  /* NemoChonk: the Computer use choice keeps 2 GiB of RAM free (Full performance, the default) or 20 % (Leave room for my work, 5 to 8 GiB), the person's own RAM reserve over both, as the env STRATA_RAM_KEEP_GIB (the key Qwen4 uses); no video-memory flag: the card is the experts' (nemochonk.mjs). Their own --ram-keep-gib / env stays. */
  const launch=withRamReserve(cfg,ramReserve().gib);
  if(isNemochonk(cfg)&&!nemochonkOwnRamKeep(cfg))Object.assign(launch,withRamReserve(cfg,nemochonkRamKeepGib(args.resourceProfile,snapshot.hardware?.ram_gb,ramReserve().gib)));
  if(isNemochonk(launch)&&args.resourceProfile==='work'&&!(Number(launch.vram_reserve_mib)>0)){const nemoVram=nemochonkVramReserveMib(args.resourceProfile,null,snapshot.hardware,launch);if(nemoVram>0){launch.vram_reserve_mib=nemoVram;delete launch.ui_reserve_applied;}}
  /* Qwen4 (owner rule, 0.2.26): the RAM the system keeps by the Computer use choice (2 GiB / 20 %), the person's own reserve over both; strata-q4-lite's flag only, and only when its engine takes it (qwen4.mjs). */
  if(isQwen4(launch)&&Array.isArray(launch.args))launch.args=qwen4RamReserveArgs(launch,args.resourceProfile,snapshot.hardware?.ram_gb,ramReserve().gib);
  /* Display-aware VRAM reserve for Qwen4 (#10666 / #10791) and Ling's budgets. */
  if(isQwen4(launch)&&Array.isArray(launch.args))launch.args=qwen4VramReserveArgs(launch,args.resourceProfile,launch.vram_reserve_mib,snapshot.hardware);
  if(isLing32(launch)&&Array.isArray(launch.args))launch.args=ling32ReserveArgs(launch,args.resourceProfile,snapshot.hardware);
  /* Apply the Work budget only to the launch copy, after the user's shared reserve. */
  if(args.resourceProfile&&Array.isArray(launch.args))launch.args=launchBudgetArgs(launch,args.resourceProfile);
  /* #6469: keep prompt cache checkpoints spaced geometrically back through long agent chats on Flash-Next/Gyro models so compaction resumes near the cut. */
  if(deepSeek){
   /* DeepSeek's Speed choice: the engine decides by itself (--experts auto: 5 when the cards total 16 GB or less, else 6), so nothing is passed unless the person chose 5 or 6. */
   const list=[],old=Array.isArray(launch.args)?launch.args:[];
   for(let i=0;i<old.length;i++){if(old[i]==='--experts'){i++;continue;}list.push(old[i]);}
   if(launch.ds_experts==='5'||launch.ds_experts==='6')list.push('--experts',launch.ds_experts);
   launch.args=list;delete launch.ds_experts;
   launch.args=dsEngineArgs(launch.args).args;
   if(Array.isArray(launch[USER_KEY]))launch[USER_KEY]=dsUserArgs(launch[USER_KEY]);
  }
  if(!deepSeek&&!isQ36&&!isNativeStrata(launch)&&Array.isArray(launch.args)){
   const spread=launch.prompt_cache_spread===false?false:launch.prompt_cache_spread===true?true:mine.includes('--prompt-cache-spread')?true:promptCacheSpread().enabled;
   if(spread)launch.args=withPromptCacheSpread(launch.args);
   else if(launch.prompt_cache_spread===false)launch.args=withoutPromptCacheSpread(launch.args);
  }
  return {cfg:launch,resources,visionPreferences,parallelChoice,parallelNote};
 }
 /* One drafter per run. Control (strata_control/drafting.py) says which one this load runs and whether its file is on this computer: the plan of the saved model file with the choice the Load carries. */
 /* The engines this Load is about to unload (the load below unloads every instance unless it adds one beside them): their graphics memory is given back before the new engine starts, so Control must not count it as busy memory when it asks whether the all-cards split engine fits (`--engines-unloading`; the Terminal does the same, Runner.card_probe). A model added beside the others (`multiple`) keeps their memory busy. */
 function unloadsRunning(args){return instances.size>0&&args?.multiple!==true;}
 async function draftPlan(args,configFile,{noSplit=false}={}){
  if(!packaged||typeof control.draftingPlan!=='function')return null;
  try{const c0=readJson(configFile),q4Df2=isQwen4(c0)&&(args?.values?.q4_mtp==='dflash2'||args?.values?.drafting==='dflash2'||(args?.values?.q4_mtp===undefined&&args?.values?.drafting===undefined&&String(c0?.drafting??'').toLowerCase()==='dflash2'));if(isNemochonk(c0))return null;if(isGlimmer(c0))return null;if(denseConfig(c0)||isLing32(c0)||(isQwen4(c0)&&!q4Df2))return null;}catch{/* Ling-3.2-Air: no Qwen draft pack either, its draft layer is the MTP sidecar */}try{if(isHy4Gguf(readJson(configFile)))return null;}catch{/* an unreadable file is the plan's own business */}   /* a Hy4-Flash GGUF drafts with its built-in MTP: no DFlash 2 / Qwen draft pack to fetch or plan */
  const asked=args.values?.drafting!==undefined?args.values.drafting:(args.values?.q4_mtp==='dflash2'?'dflash2':undefined);
  try{return await withPlanFile(args,configFile,planFile=>control.draftingPlan({configPath:planFile,...(asked===undefined?{}:{mode:asked===null?'auto':asked}),...(noSplit?{noSplit:true}:{}),...(unloadsRunning(args)?{unloading:true}:{})}));}catch{return null;}
 }
 /* The plan is for the cards this Load uses: the screen's own card choice goes over the ones the saved settings name (the all-cards split engine needs two or more). `use` gets the file to hand to Control; a temporary one is removed after. */
 async function withPlanFile(args,configFile,use){
  let planFile=configFile,temporary=null;
  if(Array.isArray(args.gpus)&&args.gpus.length&&args.gpus.every(Number.isInteger)){try{const work=join(directory,'native-instances');mkdirSync(work,{recursive:true});temporary=join(work,'drafting-plan-'+randomUUID()+'.json');writeFileSync(temporary,JSON.stringify({...readJson(configFile),gpu:args.gpus.length===1?args.gpus[0]:args.gpus}),{mode:0o600});planFile=temporary;}catch{temporary=null;planFile=configFile;}}
  try{return await use(planFile);}
  finally{if(temporary){try{rmSync(temporary,{force:true});}catch{/* best effort */}}}
 }
 /* Auto and its drafter (the tuned one where the set has one, else the standard DFlash2 drafter: whatever Control's Auto plan says is `needed`), on every path that starts a model: a plain load, a restart of the stopped models and a tuning run fetch it as the Models screen's own Load does (Control: pinned, checked, marked, licence and notice), but they were not asked for it, so
    the 12 hour rule of the Terminal's launch applies (--throttle: a feed that had nothing a short while ago is not asked again, a feed that does not answer is not an error). A choice the person named or saved (MTP, DFlash2, off) wins: this never runs for it. */
 function autoChoice(value){return value==null||String(value).toLowerCase()==='auto';}
 async function fetchAutoDrafter(job,args,configFile,drafts,{noSplit=false,after}={}){
  if(!packaged||typeof control.draftingFetch!=='function'||drafts?.needed!==true||!autoChoice(readJson(configFile).drafting))return false;
  job.engineAbort??=new AbortController();
  try{
   if(job.state==='running'){drafterDownloadStart(job,drafts);emit();}
   const got=await withPlanFile(args,configFile,planFile=>control.draftingFetch({configPath:planFile,mode:'auto',throttle:true,...(noSplit?{noSplit:true}:{}),...(unloadsRunning(args)?{unloading:true}:{}),signal:job.engineAbort.signal,onEvent:drafterProgress(job,emit)}));
   if(job.state==='running'&&after){job.summary=after;job.details=undefined;emit();}
   return got?.pack!=null&&got?.skipped!==true;
  }catch(error){if(job.state==='running'){job.drafterNote=error.message;if(after){job.summary=after;job.details=undefined;}emit();}return false;}
 }
 /* The same for a path that has no Load of its own around it (a restart of stopped models, a tuning run): plan the saved settings file, then fetch. */
 async function autoDrafterFor(job,model,after){
  return false;   /* #7918: a restart or a tuning run never downloads a drafter; the offer on the Models page does */
  try{const {path}=recordFile(model),args={model,multiple:true},drafts=await draftPlan(args,path);return await fetchAutoDrafter(job,args,path,drafts,{after});}catch{return false;}
 }
 /* The choice changed to the MTP and its layer is not here yet: it is fetched once, by the installer (finished steps are skipped), in this Load. Only the Models screen's own Load carries the choice; a restart or a tuning run never fetches. */
 async function installMtpLayer(job,args,config,{keepRunning=false}={}){
  const fam=snapshot.catalog?.families?.find(f=>f.sizes.some(s=>s.id===args.model)),size=fam?.sizes.find(s=>s.id===args.model);
  if(!fam||!size)return;
  job.summary='Downloading the MTP drafter…';emit();
  /* the model's own files folder (the run config's --native): without it the installer, asked for this model by name, would fetch the whole model again next to the layer (an app install adopted from the person's own GGUF folder has its files elsewhere) */const native=(()=>{const a=(config.args??[]).map(String),i=a.indexOf('--native');return i>=0?(a[i+1]??''):'';})();try{await install(job,{family:fam.family,model:size.model,drafter:'mtp',vision:args.vision??(config.vision?'yes':'no'),context:isQwen4Family(fam.family)?qwen4DrafterContext(args,config):undefined,...(mtpSourceDir(config,native)?{gguf_dir:mtpSourceDir(config,native)}:{}),...(keepRunning?{drafterOnly:true}:{})});
   /* offline the installer goes on without the layer (tools/mtp_fetch.py OFFLINE): the same words as the Terminal's (strata_control/drafting.py MTP_OFFLINE_NOTE) */const layer=(()=>{const a=(config.args??[]).map(String),i=a.indexOf('--mtp');return i>=0?(a[i+1]??''):'';})();
   if(layer&&!existsSync(join(layer,'experts.bin'))&&!existsSync(join(dirname(layer),'mtp-q2_0.gguf'))){if(job.state==='running'){job.drafterNote=MTP_OFFLINE_NOTE;emit();}return false;}
   return true;}
  catch{if(job.state==='running'){job.drafterNote='The MTP drafter could not be downloaded.';emit();}return false;}/* one short line, not the installer's own text; Drafting below says what runs instead */
 }
 /* 0.2.32, the owner's "Auto-repair on Load": a Qwen4 .strata tier on the main engine whose draft layer (MTP) is missing while Drafting Auto means the MTP on this card (Control's plan says
    mtp_repair, strata_control/qwen4_mtp_repair.py) is repaired in the Load: the installer runs with Drafting still Auto (no --mtp word, so the choice stays Auto) and fetches only the missing
    layer, checked against its pin, converts it and writes the run config's draft-layer keys (setup install_qwen4_main). It never stops the Load: offline, no room or an error leave the model
    starting without the draft layer, with one plain line; the next Load tries again. */
 const MTP_REPAIR_SUMMARY='The draft layer (MTP) is missing; downloading it once so replies use it again…';
 const MTP_REPAIR_ON='Turning the draft layer (MTP) back on: its file is already on this computer, nothing is downloaded…';
 const MTP_REPAIR_FAILED='The draft layer (MTP) could not be downloaded now, so the model starts without it. It is tried again at the next Load.';
 /* A Load's own drafter word counts as Auto when it is absent, null or 'auto' (any case): the Models screen sends values.drafting 'auto' whenever its Drafting menu shows "Auto (recommended)". */
 const loadSaysAuto=v=>v===undefined||v===null||String(v).trim().toLowerCase()==='auto';
 /* Control's plan for the repair of a Qwen4 model (strata drafting plan, mode auto): mtp_needed / mtp_repair / mtp_gb (strata_control/qwen4_mtp_repair.py). null when it cannot be asked. */
 async function qwen4RepairPlan(args,configFile){
  if(!packaged||typeof control.draftingPlan!=='function')return null;
  try{return await withPlanFile(args,configFile,planFile=>control.draftingPlan({configPath:planFile,mode:'auto',...(unloadsRunning(args)?{unloading:true}:{})}));}catch{return null;}
 }
 async function repairMtpLayer(job,args,config,onDisk=false){
  const fam=snapshot.catalog?.families?.find(f=>f.sizes.some(s=>s.id===args.model)),size=fam?.sizes.find(s=>s.id===args.model);
  if(!fam||!size)return false;
  job.summary=onDisk?MTP_REPAIR_ON:MTP_REPAIR_SUMMARY;job.details=undefined;emit();
  try{await install(job,{family:fam.family,model:size.model,vision:args.vision??(config.vision?'yes':'no'),context:qwen4DrafterContext(args,config),drafterOnly:true});return true;}
  catch{if(job.state==='running'){job.drafterNote=MTP_REPAIR_FAILED;emit();}return false;}
 }
 /* Qwen replaced the draft layer of Qwen4-35B-A3B on 2026-12-07. A model set up before that holds the earlier one (the UD / GSQ-RCO GGUF builds' runtime folder, the tiers' MTP.strata): it still works, but the new one drafts better.
    Control (strata drafting refresh) makes it again, once, fetching only that layer; the earlier one stays in place until the new one is whole. It runs in the Load the person presses (no extra click), for a model whose draft layer
    is on, after the engines this load replaces are stopped (never while that model's engine runs: Control also refuses then). It never stops the load: no connection, no room, a wrong file, an error or the person's Stop leave the earlier
    draft layer, the model loads with it, and one plain line says why. The first Stop in this step skips only the update; Stop again stops the load as always. Nothing is asked of Control again once it said there is nothing to do. */
 const DRAFT_REFRESH_SUMMARY="Updating the draft layer to Qwen's new version…";
 const DRAFT_REFRESH_FAILED='The draft layer could not be updated now, so the model starts with the earlier one. It is tried again at a later load.';
 const DRAFT_REFRESH_SKIPPED='The draft layer update was skipped, so the model starts with the earlier one. It is tried again at a later load.';
 const draftRefreshClear=new Set();
 async function refreshDraftLayer(job,args,configFile,config){
  if(!packaged||typeof control.draftRefresh!=='function'||typeof control.draftRefreshNeeded!=='function'||draftRefreshClear.has(configFile))return;
  try{
   if(!isQwen4(config)||config.mtp===false||!qwen4MtpReadyFor(config))return;
   const asked=args?.values?.q4_mtp,df2=asked==='dflash2'||args?.values?.drafting==='dflash2'||(asked===undefined&&args?.values?.drafting===undefined&&String(config?.drafting??'').toLowerCase()==='dflash2');
   if(df2||asked==='off'||args?.values?.drafting==='off'||(asked===undefined&&qwen4MtpChoice(config)==='off'))return;   /* a draft layer that is off (or not the one that runs) fetches nothing */
  }catch{return;}
  let needed=false;try{needed=await control.draftRefreshNeeded({configPath:configFile})===true;}catch{needed=false;}
  if(!needed){draftRefreshClear.add(configFile);return;}
  if(job.state!=='running')return;
  const abort=new AbortController();job.refreshAbort=abort;
  job.summary=DRAFT_REFRESH_SUMMARY;job.details=undefined;emit();
  let note=null;
  try{
   const got=await control.draftRefresh({configPath:configFile,signal:abort.signal,onEvent:event=>{if(job.state==='running'&&event?.event==='progress'){job.summary=DRAFT_REFRESH_SUMMARY;job.details=event.total>1&&event.done<event.total?`${(event.done/1e9).toFixed(2)} of ${(event.total/1e9).toFixed(2)} GB`:undefined;emit();}}});
   if(got?.refreshed===true)draftRefreshClear.add(configFile);else note=abort.signal.aborted?DRAFT_REFRESH_SKIPPED:DRAFT_REFRESH_FAILED;
  }catch{note=abort.signal.aborted?DRAFT_REFRESH_SKIPPED:DRAFT_REFRESH_FAILED;}
  finally{job.refreshAbort=undefined;}
  if(job.state==='running'){job.summary='Loading the model…';job.details=undefined;if(note)job.drafterNote=job.drafterNote??note;emit();}
 }
 /* The DFlash2 drafter, before a load that uses it: Control says whether the choice needs it (and the file is not here), downloads it pinned and checked, and packs it, with plain progress in the job.
    Never stops the load: a drafter that cannot be had leaves the MTP running if its layer is here, else no drafter, and the job says so. The choice itself is remembered in the model's settings file. */
 async function prepareDrafter(job,args,cfg,configFile,drafts,{noSplit=false}={}){
  let asked=args.values?.drafting;
  if(isQwen4(cfg)&&args.values?.q4_mtp!==undefined){
   const q4Choice=args.values.q4_mtp;
   for(const [k,v] of Object.entries(qwen4MtpPatch(q4Choice??'auto')))rememberSetting(configFile,k,v);
   if(q4Choice!=='dflash2'){try{if(readJson(configFile)?.drafting==='dflash2')rememberSetting(configFile,'drafting','off');}catch{/* best effort */}}
   if(asked===undefined&&q4Choice==='dflash2')asked='dflash2';
  }else if(asked!==undefined){rememberSetting(configFile,'drafting',asked===null||asked==='auto'?null:asked);}
  /* Only the Models screen's own Load passes the choice (its dialog has listed the download): a restart, a tuning run or any other load leaves `asked` undefined and never fetches; the model then starts with the drafter that is on this computer and says why. */
 if(!packaged||typeof control.draftingFetch!=='function'||asked===undefined||drafts?.needed!==true||args.downloadDrafter!==true)return;
  const work=join(directory,'native-instances');mkdirSync(work,{recursive:true});const probe=join(work,'drafting-'+randomUUID()+'.json');
  try{
   writeFileSync(probe,JSON.stringify(cfg),{mode:0o600});
   job.engineAbort??=new AbortController();
   if(job.state==='running'){drafterDownloadStart(job,drafts);emit();}
   await control.draftingFetch({configPath:probe,mode:cfg.drafting??'auto',...(noSplit?{noSplit:true}:{}),...(unloadsRunning(args)?{unloading:true}:{}),signal:job.engineAbort.signal,onEvent:drafterProgress(job,emit)});
   if(job.state==='running'){job.summary='Loading the model…';job.details=undefined;emit();}
  }catch(error){if(job.state==='running'){job.drafterNote=error.message;job.summary=drafts.mtp_here===false?'The DFlash2 drafter could not be downloaded, so the model starts without a drafter. Loading the model…':'The DFlash2 drafter could not be downloaded, so the model starts with the MTP. Loading the model…';emit();}}
  finally{try{rmSync(probe,{force:true});}catch{/* best effort */}}
 }

 /* #7918 (owner): starting a model never downloads a drafter. A Load that finds the draft layer (or the DFlash2 drafter) missing starts without it at once, and the instance carries the offer:
    {kind:'mtp'|'dflash2', gb}. No offer when the person chose Drafting Off, or declined it for this model (ui_drafter_offer, kept until they ask for the drafter themselves: the Drafting choice MTP or
    DFlash2 in a Load, or the download button). Everything else is the person's: the 'drafter' operation downloads (the installer resumes a partial file and checks it; a bad or partial layer never
    starts drafting, the installer's own check), 'drafter-decline' remembers the answer. */
 function drafterOfferOf(drafts,config,args,ignoreDeclined=false){
  if(!drafts)return null;
  const q4Pick=isQwen4(config)?args?.values?.q4_mtp:undefined,asked=args?.values?.drafting!==undefined?args.values.drafting:(q4Pick!==undefined?(q4Pick==='dflash2'?'dflash2':q4Pick==='off'?'off':'mtp'):undefined),mode=String((asked!==undefined?asked:config?.drafting)??'auto').toLowerCase();
  if(mode==='off'||(config?.mtp===false&&q4Pick!=='dflash2'&&q4Pick!=='on'&&q4Pick!=='auto'))return null;
  if(!ignoreDeclined&&config?.ui_drafter_offer==='declined'&&!(asked==='mtp'||asked==='dflash2'))return null;
  if(drafts.needed===true)return {kind:'dflash2',gb:Number(drafts.gb)||null};
  if(drafts.mtp_needed===true)return {kind:'mtp',gb:Number(drafts.mtp_gb)||5.2};
  return null;
 }
 async function drafterDownload(job,args){
  if(!safeId(args.model))throw new Error('Choose an installed model.');
  const {path:configFile}=recordFile(args.model);let config=readJson(configFile);
  rememberSetting(configFile,'ui_drafter_offer',null);   /* a request later always works: the person asked, so the earlier "not now" is gone */
  const own={model:args.model,multiple:true,...(args.vision!==undefined?{vision:args.vision}:{})};
  const drafts=await draftPlan(own,configFile);
  if(!drafts||(drafts.needed!==true&&drafts.mtp_needed!==true))return {summary:'The draft layer is already on this computer.'};
  let got=false;
  if(drafts.mtp_needed===true)got=await installMtpLayer(job,own,config,{keepRunning:true});
  else{config=readJson(configFile);got=await fetchAutoDrafter(job,own,configFile,{...drafts,needed:true},{after:'Downloading the drafter…'})||await (async()=>{try{await prepareDrafter(job,{...own,values:{drafting:config.drafting??null},downloadDrafter:true},config,configFile,drafts);return true;}catch{return false;}})();}
  const after=await draftPlan(own,configFile),ready=!!after&&after.needed!==true&&after.mtp_needed!==true;
  /* 0.2.33 (QA 0232): which drafter came, so a loaded model offers "Reload to use DFlash2" (the running engine keeps the drafter it started with until the next load) */
  const kind=drafts.mtp_needed===true?'mtp':'dflash2';
  for(const instance of instances.values())if(instance.model===args.model){if(ready){instance.drafterOffer=null;instance.drafterMissing=null;instance.drafterReady=true;instance.drafterReadyKind=kind;}}
  emit();
  const what=kind==='dflash2'?'DFlash2 drafter':'Draft layer';
  if(ready){const running=[...instances.values()].some(i=>i.model===args.model&&i.status==='ready');return {summary:running?`${what} ready: used from the next load. Reload the model to use it now.`:`${what} ready: used from the next load.`,...(running?{reload:true}:{})};}
  throw new Error(job.drafterNote??'The draft layer could not be downloaded. It is offered again next time.');
 }
 async function declineDrafter(job,args){
  if(!safeId(args.model))throw new Error('Choose an installed model.');
  const {path:configFile}=recordFile(args.model);
  rememberSetting(configFile,'ui_drafter_offer','declined');
  for(const instance of instances.values())if(instance.model===args.model)instance.drafterOffer=null;
  emit();
  return {summary:'Not now. The Drafting choice keeps the download.'};
 }
 /* One key of a model's settings file, set or removed (the Drafting choice): written like the Settings screen writes it, to be there for the next load. */
 function rememberSetting(configFile,key,value){try{const current=readJson(configFile);if(value===null?!(key in current):current[key]===value)return;const next={...current};if(value===null)delete next[key];else next[key]=value;const temp=configFile+'.ui-tmp';writeFileSync(temp,JSON.stringify(next,null,2)+'\n',{mode:0o600});renameSync(temp,configFile);}catch{/* the load goes on with the choice for this start */}}
 /* Which drafter runs, when it is not the one that was asked for (the engine's own words, "Drafting: MTP (DFlash2 didn't fit)"): under Details of the load. */
 /* What the server really serves (announced-context.mjs): the context the engine sized, when it is less than the Load asked for. The agent's window and the chat's follow it. */
 async function noteContext(job,instance,key){try{const r=await fetcher(`http://127.0.0.1:${instance.port}/v1/models`,{headers:{authorization:`Bearer ${key}`},signal:AbortSignal.timeout(2000)});if(!r.ok)return;const announced=announcedContext(await r.json());const asked=Number(instance.context);const use=effectiveContext(asked,announced);if(announced>0&&asked>0&&use<asked){instance.askedContext=asked;instance.context=use;const note=announcedContextNote(asked,announced);if(note)job.details=[job.details,note].filter(Boolean).join('\n');}}catch{/* a convenience: the asked-for context stays */}}
 async function noteDrafting(job,instance,key){
  const capture=observedInstances.get(instance)?.capture;
  capture?.ready();if(capture)void capture.sampleGpu({ownedPids:processes.get(instance.id)?.pid?[processes.get(instance.id).pid]:[]});
  let note='',fellBack=false;try{const r=await fetcher(`http://127.0.0.1:${instance.port}/metrics`,{headers:{authorization:`Bearer ${key}`},signal:AbortSignal.timeout(2000)});if(r.ok){const engine=(await r.json())?.engine;capture?.observeContext(engine?.max_context);note=String(engine?.drafting_note??'');fellBack=engine?.split_fallback===true;instance.slotCache=Number(engine?.slot_cache_mib)||0;}}catch{/* a convenience */}/* the all-cards split engine: the line of what runs (the server starts the normal layer split by itself when the split engine would not come up) */const lines=[instance.autoSteeringNote,job.drafterNote,fellBack?SPLIT_FELL_BACK:instance.splitNote,note].filter(Boolean);if(lines.length)job.details=[job.details,...lines].filter(Boolean).join('\n');}
 /* ---- The picture files of an installed model that has none (strata_control/pictures.py, run by Control) ----
    Only the Load or the "Download picture-reading files" button the person pressed reaches the network, and only for the picture file (about 0.9 GB, one copy
    shared by the models of a data folder). The model's own files, its pack, its draft layer, the data folder and the settings' data_dir are not touched; the one change
    to the model's run config is the picture section. A restart, a tuning run or any other load that does not ask for pictures never downloads. */
 const PICTURES_WORDS={download:'Downloading the picture files (0.9 GB, once)…',check:'Checking the picture files…',loading:'Loading the model…',
  offline:'No internet connection: the model is loaded without picture reading. Load it again when you are online.',
  disk:'There is not enough free disk space for the picture files, so the model is loaded without picture reading.',
  failed:'The picture files could not be downloaded, so the model is loaded without picture reading. Try again later.',
  gone:'The picture files are missing, so the model is loaded without picture reading.',
  fit:'The model did not start with picture reading on this computer, so it started without it. Pictures stay off until you load it again with more memory free.'};
 const PLAIN_PICTURE_CODES=['offline','disk','failed','checksum','unsupported','no_reader'];
 const askedPictures=value=>['yes','gpu','cpu'].includes(value);
 const pictureFileGone=config=>!config.vision?.mmproj||!existsSync(resolve(repo(),String(config.vision.mmproj)));
 /* The card the picture reader will be chosen for: the cards the model runs on, the one with the most memory (setup's rule is the card's memory: the CPU reader under 24 GB). */
 function pictureCard(config){const make=snapshot.hardware?.engine_vendor,named=Array.isArray(config.gpu)?config.gpu:config.gpu===undefined||config.gpu===null?null:[config.gpu];const cards=(snapshot.hardware?.gpus??[]).filter(g=>g.usable!==false&&(!make||!g.vendor||g.vendor===make)&&(!named||named.includes(g.index)));const best=[...cards].sort((a,b)=>(Number(b.vram_gb)||0)-(Number(a.vram_gb)||0))[0];return best?{vram_gb:Number(best.vram_gb)||0,make:best.vendor??make??null,arch:best.arch??null}:null;}
 async function ensurePictures(job,args,configFile,config,{strict=false,missing=false}={}){
  const keep={config,args,note:null};
  if(!packaged||args.visionUnavailable===true||config.arch==='deepseek41')return keep;
  /* A Qwen4 run on the program `strata` (the UD GGUF builds, a .strata tier on a Mac) reads pictures with the run config's "vision" section, which setup wrote with the install; `--vision <file>` is a bare switch there and a path after it ends the start with "unknown argument" (#7905). Nothing to fetch or write: the section is there and its file is on the disk, or pictures are off for this start. */
  if(qwen4ReadsWithASection(config)){
   if(missing||pictureFileGone(config))return config.vision||askedPictures(args.vision)?{config,args:{...args,vision:'no',visionUnavailable:true},note:PICTURES_WORDS.gone}:keep;
   return keep;
  }
  if(isNativeStrata(config)){
   const pictureFamily=isLing32(config)?'ling-3.2-air':isNemochonk(config)?'nemochonk':isGlimmer(config)?'glimmer':isDsv41(config)?'deepseek41':isQwen4(config)?'qwen4-35b-a3b':isInkling(config)?'inkling-2-mini':'hy4-flash';
   const shard=nativeStrataVisionShard(config),asked=askedPictures(args.vision);
   if(shard&&!missing&&existsSync(resolve(repo(),shard)))return keep;
   /* A Hy4-Flash GGUF: its picture reader (mmproj) came with the download when pictures were on; there is no separate fetch for it, so a missing one means pictures off until the model is set up again. */
   if(isHy4Gguf(config))return asked||shard?{config,args:{...args,vision:'no',visionUnavailable:true},note:PICTURES_WORDS.gone}:keep;
   if(!asked){const none={...args,vision:'no',visionUnavailable:true};return shard?{config,args:none,note:PICTURES_WORDS.gone}:keep;}
   if(typeof control.picturesFetch!=='function')return {config,args:{...args,vision:'no',visionUnavailable:true},note:PICTURES_WORDS.gone};
   job.abort=new AbortController();job.summary=PICTURES_WORDS.download;job.details=undefined;emit();
   try{
    const engine=await control.engine().catch(()=>null),engineDir=engine?.engine?.root??'';
    const here=snapshot.installed?.models?.find(m=>m.model===args.model);
    let fallbackData=null;try{fallbackData=here?.runDataFolder??here?.dataFolder??nativeDataDirectory(preferences.downloadDirectory??modelsDirectory?.())??null;}catch{fallbackData=here?.runDataFolder??here?.dataFolder??null;}
    const got=await control.picturesFetch({configPath:configFile,engineDir,vision:args.vision,dataDir:fallbackData,family:pictureFamily,hardware:pictureCard(config),signal:job.abort.signal,
     onEvent:event=>{if(event?.event!=='progress'||job.state!=='running')return;const total=Number(event.total)||0,done=Number(event.done)||0;
      if(/^Checking/i.test(String(event.step))){job.summary=PICTURES_WORDS.check;}
      else{job.summary=PICTURES_WORDS.download;if(total>0)job.result={install:{download:{file:'picture reader',done_gb:done/1e9,total_gb:total/1e9,remaining_gb:Math.max(0,total-done)/1e9,percent:Math.min(99,Math.floor(100*done/total))}}};}
      emit();}});
    if(job.state!=='running')return keep;
    const device=isDsv41(config)?dsv41VisionDevice(dsv41PicturesCard(snapshot.hardware),['cpu','gpu'].includes(args.vision)?args.vision:config[DSV41_VISION_DEVICE_KEY]):isGlimmer(config)?glimmerVisionDevice(glimmerPicturesCard(snapshot.hardware),['cpu','gpu'].includes(args.vision)?args.vision:config[GLIMMER_VISION_DEVICE_KEY]):isNemochonk(config)?nemochonkVisionDevice(nemochonkPicturesCard(snapshot.hardware),['cpu','gpu'].includes(args.vision)?args.vision:config.nemochonk_vision_device):null;
    const nextArgs=isDsv41(config)?[...withoutNativeStrataVision(config,config.args),...dsv41PictureArgs(got.mmproj,device)]:isGlimmer(config)?[...withoutNativeStrataVision(config,config.args),...glimmerPictureArgs(got.mmproj,device)]:[...withoutNativeStrataVision(config,config.args),...(isNemochonk(config)?nemochonkPictureArgs(config,got.mmproj,device):['--vision',got.mmproj])];
    const next={...config,...(isDsv41(config)?{[DSV41_VISION_KEY]:got.mmproj,[DSV41_VISION_DEVICE_KEY]:device}:isGlimmer(config)?{[GLIMMER_VISION_KEY]:got.mmproj,[GLIMMER_VISION_DEVICE_KEY]:device}:isNemochonk(config)?{nemochonk_vision:got.mmproj,nemochonk_vision_device:device}:{}),args:nextArgs,...(Array.isArray(config.args_written)?{args_written:[...nextArgs]}:{})};
    writeModelConfig(configFile,next);
    if(got.note)append(args.model,`Picture files: ${got.note}`);
    job.result=null;job.summary=PICTURES_WORDS.loading;job.details=undefined;emit();
    return {config:next,args,note:null};
   }catch(error){
    job.result=null;
    if(job.state!=='running')return keep;
    const code=error?.code,details=error?.output?.error?.details;
    append(args.model,`Picture files: ${error?.message??error}${details?` (${details})`:''}`);
    if(strict)throw Object.assign(new Error(PLAIN_PICTURE_CODES.includes(code)?String(error.message):'The picture files could not be downloaded. Try again.'),{details:details?[details]:undefined});
    job.summary=PICTURES_WORDS.loading;job.details=undefined;emit();
    return {config,args:{...args,vision:'no',visionUnavailable:true},note:code==='offline'?PICTURES_WORDS.offline:code==='disk'?PICTURES_WORDS.disk:PICTURES_WORDS.failed};
   }
  }
  const prepared=!!config.vision,asked=askedPictures(args.vision);
  /* Control says the picture file is gone (missing) or, when pictures were asked for, this look at the disk says so; a load that asked for nothing never second-guesses Control. */
  if(prepared&&!missing&&!(asked&&pictureFileGone(config)))return keep;
  if(!asked){const none={...args,vision:'no',visionUnavailable:true};return prepared?{config,args:none,note:PICTURES_WORDS.gone}:keep;}
  if(typeof control.picturesFetch!=='function')return keep;
  job.abort=new AbortController();job.summary=PICTURES_WORDS.download;job.details=undefined;emit();
  try{
   const engine=await control.engine();const engineDir=engine?.engine?.root;
   if(!engineDir)throw Object.assign(new Error('This engine has no picture reader.'),{code:'no_reader'});
   const family=snapshot.catalog?.families?.find(f=>f.sizes?.some(s=>s.id===args.model))?.family??null;
   const here=snapshot.installed?.models?.find(m=>m.model===args.model);
   let fallbackData=null;try{fallbackData=here?.runDataFolder??here?.dataFolder??nativeDataDirectory(preferences.downloadDirectory??modelsDirectory?.())??null;}catch{fallbackData=here?.runDataFolder??here?.dataFolder??null;}
   const got=await control.picturesFetch({configPath:configFile,engineDir,vision:args.vision,dataDir:fallbackData,family,hardware:pictureCard(config),signal:job.abort.signal,
    onEvent:event=>{if(event?.event!=='progress'||job.state!=='running')return;const total=Number(event.total)||0,done=Number(event.done)||0;
     if(/^Checking/i.test(String(event.step))){job.summary=PICTURES_WORDS.check;}
     else{job.summary=PICTURES_WORDS.download;if(total>0)job.result={install:{download:{file:'picture reader',done_gb:done/1e9,total_gb:total/1e9,remaining_gb:Math.max(0,total-done)/1e9,percent:Math.min(99,Math.floor(100*done/total))}}};}
     emit();}});
   if(job.state!=='running')return keep;
   const next={...config,vision:got.vision};
   writeModelConfig(configFile,next);
   if(got.note)append(args.model,`Picture files: ${got.note}`);
   job.result=null;job.summary=PICTURES_WORDS.loading;job.details=undefined;emit();
   return {config:next,args,note:null};
  }catch(error){
   job.result=null;
   if(job.state!=='running')return keep;
   const code=error?.code,details=error?.output?.error?.details;
   append(args.model,`Picture files: ${error?.message??error}${details?` (${details})`:''}`);
   if(strict)throw Object.assign(new Error(PLAIN_PICTURE_CODES.includes(code)?String(error.message):'The picture files could not be downloaded. Try again.'),{details:details?[details]:undefined});
   job.summary=PICTURES_WORDS.loading;job.details=undefined;emit();
   return {config,args:{...args,vision:'no',visionUnavailable:true},note:code==='offline'?PICTURES_WORDS.offline:code==='disk'?PICTURES_WORDS.disk:PICTURES_WORDS.failed};
  }
 }
 /* "Download picture-reading files": the same step without a load. */
 async function picturesOnly(job,args){
  await refresh(true);if(job.state!=='running')return;
  const {path:configFile}=recordFile(args.model);const config=checkedSettingsConfig(readFileSync(configFile,'utf8'));
  if(!packaged)throw new Error('The picture files are downloaded by the installed app.');
  const {entry}=recordFile(args.model);
  const nativeShard=nativeStrataVisionShard(config);
  if(qwen4ReadsWithASection(config)){if(config.vision&&!entry.picturesMissing&&!pictureFileGone(config))return {summary:'The picture files are ready.'};throw new Error('The picture files are not on this computer. Prepare the model again to download them.');}
  if(isNativeStrata(config)?(nativeShard&&!entry.picturesMissing&&existsSync(resolve(repo(),nativeShard))):(config.vision&&!entry.picturesMissing&&!pictureFileGone(config)))return {summary:'The picture files are ready.'};
  await ensurePictures(job,{...args,vision:askedPictures(args.vision)?args.vision:'yes'},configFile,config,{strict:true,missing:entry.picturesMissing===true});
  if(job.state!=='running')return;
  await refresh(true);
  return {summary:'The picture files are ready.'};
 }
 /* Untouched stale run config (settings_epoch.refresh === true, never hand-edited): automatically re-plan from current Strata defaults
    reusing the files on disk (0 model re-downloads, preserving user_args, context, vision, data folder and chats) so auto-load, post-update
    resume and direct loads pick up new release defaults without requiring uninstall/reinstall. Hand-edited configs (refresh !== true) stay untouched. */
 async function refreshStaleUntouched(job,args,entry,config){
  if(entry?.settings_epoch?.refresh!==true||entry?.custom===true||args?.firstLoad===true||args?.skipEpochRefresh===true)return false;
  const fam=snapshot.catalog?.families?.find(f=>f.sizes?.some(s=>s.id===args.model));
  const size=fam?.sizes?.find(s=>s.id===args.model);
  if(!fam||!size)return false;
  const visionChoice=args.vision??(config.ui_vision_enabled===false?'no':(config.ui_vision_device??(config.vision||nativeStrataVisionShard(config)?'yes':'no')));
  const ctxChoice=entry.context>0?entry.context:undefined;
  job.summary='Updating saved model settings to Strata defaults…';job.details=undefined;emit();
  try{
   await install(job,{family:fam.family,model:size.model,...(ctxChoice?{context:ctxChoice}:{}),...(visionChoice?{vision:visionChoice}:{}),...(entry.kv?{kv:entry.kv}:{}),...(entry.lowRamMode&&entry.lowRamMode!=='auto'?{low_ram:entry.lowRamMode}:{}),...(config.ui_context_chosen===true?{contextChosen:true}:{}),loadAfter:false});
   return true;
  }catch{return false;}
 }
 async function loadEngine(job,args,captured=null){
  /* A Control call in the load's own preparation (the refresh, the drafter plan, the unload before the start) never answering used to hang the load job for good before any instance was even registered (job 53a17bb0: ten minutes at the install marker, no instance and no engine on the card). Thirty minutes sits above every legitimate wait here — the start itself is capped at startWait+two minutes and the server ends its own engine a minute earlier; the bulk downloads belong to the install phase, which has its own stall deadline — so only a never-answering call reaches this. */
  let cap=null;
  try{
   const work=loadEngineNow(job,args,captured);work.catch(()=>{});
   return await Promise.race([work,new Promise((_,reject)=>{cap=setTimeout(()=>reject(new Error('The load did not finish in thirty minutes; a Control call never answered. Close and reopen the app, then load again.')),30*60*1000);})]);
  }catch(error){
   for(const row of observations.values())if(row.job===job.id)row.capture.failure(error,job.state==='running'?'error':'cancelled');
   for(const [id,watch] of q36Watches)if(watch.job===job.id)stopQ36Watch(id);
   throw error;
  }finally{clearTimeout(cap);}
 }
 async function loadEngineNow(job,args,captured){
  let observedIdentity;
  repairAllControlPaths();await refresh(true);if(job.state!=='running')return;let {entry,path:configFile}=recordFile(args.model);if(entry.retired)throw new Error(entry.retired.refusal);
  if(captured&&captured.path!==configFile)throw new Error('Model configuration path changed before launch. Try again.');
  let config=captured?.config??checkedSettingsConfig(readFileSync(configFile,'utf8'));// Recheck after refresh; resolve only the launch copy, never rewrite the saved path.
  let unchanged=!captured;if(captured){try{unchanged=JSON.stringify(checkedSettingsConfig(readFileSync(configFile,'utf8')))===JSON.stringify(captured.config);}catch{unchanged=false;}}
  if(unchanged && await refreshStaleUntouched(job,args,entry,config)){
   if(job.state!=='running')return;
   ({entry,path:configFile}=recordFile(args.model));
   if(entry.retired)throw new Error(entry.retired.refusal);
   if(captured && captured.path!==configFile)throw new Error('Model configuration path changed before launch. Try again.');
   config=checkedSettingsConfig(readFileSync(configFile,'utf8'));
   job.summary='Loading the model…';job.details=undefined;emit();
  }
  const runtime=requireRuntime(config,configFile,entry);
  if(runtime){config={...config,exe:runtime.exe};observedIdentity={executable:runtime.exe};}
  else if(packaged&&(denseConfig(config)||!isNativeStrata(config))){const engine=await control.engine(denseConfig(config)?{backend:'cuda',nativeRunner:'qwen38_dense'}:{});observedIdentity={executable:engine.engine?.exe,version:engine.engine?.version};if(!engine.usable)throw new Error(ENGINE_NOT_RECOGNISED+(engine.notice?` ${engine.notice}`:''));}if(!entry.ready){const error=missingFilesError(args.model,entry.missing);append(args.model,error.details[0]);throw error;}
  if(externalRunning().length)throw new Error('A Strata server is already running outside this UI. Stop it before loading here, or connect its API in Settings → Models.');
  if(args.multiple&&instances.size>=8)throw new Error('Unload an instance before adding another. Up to eight native instances can run here.');
  /* Ling-3.2-Air's Expert skip chosen in this Load is saved with the model, as the Terminal's `--expert-skip` saves it (the pair in the args and in user_args), so it is still there after a restart and in the Terminal. A Load that carries no choice leaves the saved config alone. */
  if(isLing32(config)&&LING32_SKIP_CHOICES.includes(args.values?.ling_skip)&&ling32SkipChoice(config)!==args.values.ling_skip){const saved=ling32WithSkip(config,args.values.ling_skip);try{writeConfigExact(configFile,saved);config=saved;}catch{/* a read-only folder: this start still carries the choice (buildConfig) */}}
  /* Qwen4's Loop (2 steps) chosen in this Load is saved with the model (the key and the two flags, in the args and in user_args), so it is there after a restart and in the Terminal. A Load with no choice leaves the saved config alone. */
  const q4LoopWant=qwen4LoopReadyFor(config)?args.values?.q4_loop:(isQwen4(config)&&qwen4LoopChoice(config)==='on'?'off':undefined);   /* Loop is coming for this build on this backend: nothing is turned on, and a key an earlier version saved is stripped */
  if(isQwen4(config)&&QWEN4_LOOP_CHOICES.includes(q4LoopWant)&&qwen4LoopChoice(config)!==q4LoopWant){const path=qwen4LoopPath(config,repo());if(q4LoopWant==='on'&&!path)throw new Error(QWEN4_LOOP_MISSING);const saved=qwen4WithLoop(config,q4LoopWant,path);try{writeConfigExact(configFile,saved);config=saved;}catch{/* a read-only folder: this start still carries the choice (buildConfig) */}}
  /* Off is Off: Loop Off with Loop flags still in the saved file (an older On, a setup run that put the app's copy back, either spelling) is written Off again before the start, whatever the Load carried. */
  if(isQwen4(config)){const clean=qwen4WithoutStaleLoop(config);if(clean!==config){try{writeConfigExact(configFile,clean);}catch{/* a read-only folder: the launch copy is cleaned below */}config=clean;}}
  /* Read pictures is on and the picture files are not here: the Load fetches those files (about 0.9 GB, once) and nothing else of the model, then goes on. No internet: the model loads without pictures and the page says so. */
  let picturesNote=null;if(!denseConfig(config)){const got=await ensurePictures(job,args,configFile,config,{missing:entry.picturesMissing===true});if(job.state!=='running')return;config=got.config;args=got.args;picturesNote=got.note;}
  /* One drafter per run (strata_control/drafting.py): switching to the MTP on a model set up for DFlash2 fetches the layer once, here; DFlash2 is fetched below. */
  let drafts=await draftPlan(args,configFile),noSplit=false;
  /* Auto-repair on Load (0.2.32): a missing draft layer that Auto means to use here is fetched in this Load, whatever button started it; a Load that names another drafter choice does not */
  /* draftPlan asks Control nothing for a Qwen4 model whose drafter is not DFlash2, so the repair asks its own plan (qwen4RepairPlan); a Load whose Drafting menu says Auto (values.drafting / q4_mtp 'auto') is Auto, as a Load that carries no choice */
  const q4RepairAsked=packaged&&isQwen4(config)&&qwen4MtpChoice(config)==='auto'&&loadSaysAuto(args.values?.q4_mtp)&&loadSaysAuto(args.values?.drafting);
  const q4Repair=q4RepairAsked?await qwen4RepairPlan(args,configFile):null;
  if(q4Repair?.mtp_repair===true&&q4Repair?.mtp_needed===true){
   await repairMtpLayer(job,args,config,q4Repair?.mtp_gb===0);if(job.state!=='running')return;await refresh(true);config=checkedSettingsConfig(readFileSync(recordFile(args.model).path,'utf8'));drafts=await draftPlan(args,configFile);
   if((await qwen4RepairPlan(args,configFile))?.mtp_needed===true){job.drafterNote=job.drafterNote??MTP_REPAIR_FAILED;}
   job.summary='Loading the model…';job.details=undefined;emit();}
  if(args.downloadDrafter===true&&drafts?.mtp_needed===true&&(args.values?.drafting!==undefined||(drafts.split===true||args.firstLoad===true)&&(config.drafting==null||String(config.drafting).toLowerCase()==='auto'))){/* firstLoad: the load right after a setup (Prepare and load), whose plan listed the layer: Auto meaning the MTP on this card fetches it, as the Models screen does (QAGUI 0213) *//* the Models screen's own Load carries the choice; a plain Auto load fetches the layer too when Control says the all-cards split engine will take the start (it runs the MTP and nothing else): the same as the Terminal */await installMtpLayer(job,args,config);if(job.state!=='running')return;await refresh(true);config=checkedSettingsConfig(readFileSync(recordFile(args.model).path,'utf8'));drafts=await draftPlan(args,configFile);
   /* the offline words say the model starts without a drafter: not when another drafter on this computer stands in (Control's plan names the one the start runs) */
   if(job.drafterNote===MTP_OFFLINE_NOTE&&typeof drafts?.drafter==='string'&&drafts.drafter!=='off'){job.drafterNote=undefined;emit();}
   /* The draft layer for the split could not be had (no internet, disk): the load goes on as the 0.2.10 app did, the normal layer split with the plan DFlash2's again (the Models screen's own Load fetches that drafter below). One plain line says so. */
   if(drafts?.split===true&&drafts.mtp_needed===true){noSplit=true;job.drafterNote=job.drafterNote??'The MTP drafter could not be downloaded.';job.summary='Loading the model…';emit();drafts=await draftPlan(args,configFile,{noSplit:true});}}
  /* A plain load (the Models screen's own Load carries its choice and fetches below): Auto on a set that has the tuned drafter fetches it now, so the start uses it. Not on this computer and not reachable: the MTP or the stock drafter runs as before. */
  if(args.downloadDrafter===true&&args.values?.drafting===undefined&&drafts?.needed===true){const got=await fetchAutoDrafter(job,args,configFile,drafts,{noSplit,after:'Loading the model…'});if(job.state!=='running')return;if(got){drafts=await draftPlan(args,configFile,{noSplit});if(job.drafterNote===MTP_OFFLINE_NOTE){job.drafterNote=undefined;emit();}}}
  const serving=await inspectServing(args.model,config);
  if(job.state!=='running')return;
  const drafterOffer=drafterOfferOf(drafts,config,args),drafterMissing=drafterOfferOf(drafts,config,args,true);const {cfg,resources,visionPreferences,parallelChoice,parallelNote:chosenNote}=buildConfig(args,config,drafts?.choice??null);/* (a drafter that is not here and will not be fetched by this load: the MTP runs, and the request slots stay) */
  let parallelNote=chosenNote;
  if(serving.id!=='q36'&&!denseConfig(cfg))await prepareDrafter(job,args,cfg,configFile,drafts,{noSplit});if(job.state!=='running')return;
  // Bind access to this specific load. Custom engines without a private-cache contract keep their own profile.
  const memoryAccess=configureDesktopMemory(cfg,{
    enabled:packaged && hakuaChatbot && !isHy4(cfg) && !isLing32(cfg) && !isQwen4(cfg) && !/^deepseek/i.test(cfg.arch??args.model),
    directory,
  });
  if(serving.id==='q36'){
   projectQ36Launch(cfg,serving,!!memoryAccess);
   if(cfg.q36_run.effective.expertStoreMode==='legacy'){
    const gate=admitQ36LegacyPhysical({modelName:`${cfg.model_name??''} ${entry.model_name??''} ${args.model}`,availablePhysicalBytes:os.freemem(),ramBytes:os.totalmem()});
    if(gate.decision==='rejected')throw Object.assign(new Error(gate.message),{code:gate.reason});
   }
  }
  const vectorRoot=control?.control?.dir??repo();
  const preset=projectionRequested(cfg,vectorRoot);
  if(preset || cfg[PROJECTION_KEY]===false)Object.assign(cfg,applyProjection(cfg,preset?projectionContext(args.model,cfg,serving,observedIdentity?.executable):{root:vectorRoot}));
  // The preset is already verified by applyProjection; compare manual flags before GUI expansion.
  const vectorKey=preset?'':await vectorIdentity(config,cfg,serving.id,repo());
  const launchContext={...steeringContext(args.model,serving),exe:observedIdentity?.executable};
  const autoSteering=await resolveAuto(cfg,launchContext,()=>withTuneConfig(directory,cfg,path=>autotuner.effective(path)));
  if(job.state!=='running')return;
  // cfg is a per-load copy. Do not update the run file or saved manual values.
  if(autoSteering.value)cfg.activation_steering=autoSteering.value;
  const steeringHash=admitSteering(cfg,launchContext);
  if(steeringHash){
   if(vectorKey)throw new Error('Choose either desktop steering or explicit control vectors.');
   cfg.ui_steering_sha256=steeringHash;
   cfg.args=[...(cfg.args??[]),...steeringArgs(cfg.activation_steering)];
   // Generated flags are not user overrides and must never migrate into the saved run file.
   if(Array.isArray(cfg.args_written))cfg.args_written=[...cfg.args];
  }
  const fingerprint=createHash('sha256').update(JSON.stringify({...cfg,api_key:undefined,port:undefined,autoSteeringMode:autoSteering.mode})).update(vectorKey).digest('hex');
  const placement=Array.isArray(cfg.gpu)?cfg.gpu:cfg.gpu===undefined?[]:[cfg.gpu];const matching=[...instances.values()].find(i=>i.model===args.model&&JSON.stringify(i.gpus)===JSON.stringify(placement));
  if(matching?.status==='ready'&&matching.fingerprint===fingerprint&&(args.multiple||instances.size===1))return {summary:`${matching.label} is already ready.`,instanceId:matching.id};
  const wasDefault=matching?.id===defaultId;
  const id=matching?.id??randomUUID();let apiModelId=matching?.apiModelId??args.model,suffix=1;while(!matching&&[...instances.values()].some(i=>i.apiModelId===apiModelId))apiModelId=`${args.model}--${++suffix}`;
  const resolvedLabel=(entry.display_name||(entry.custom===true&&entry.model_name)||friendlyModelName(snapshot.catalog,args.model))??entry.model_name??args.model;
  // Ling's catalog label is for display only. Keep configured aliases and the API id.
  cfg.aliases=[...new Set([...(Array.isArray(cfg.aliases)?cfg.aliases:typeof cfg.aliases==='string'?cfg.aliases.split(',').map(s=>s.trim()).filter(Boolean):[]),apiModelId,...(!isLing32(cfg)&&resolvedLabel&&resolvedLabel!==apiModelId?[resolvedLabel]:[])])];
  let key;
  if (cfg.hakua_harness?.enabled === true) {
    key = applyNativeApiKeys(cfg);
  } else {
    const configuredKey = String(apiKey?.() ?? '').trim();
    const existingKey = typeof cfg.api_key === 'string' ? cfg.api_key.trim() : '';
    key = configuredKey || existingKey || randomBytes(32).toString('hex');
    cfg.api_key = key;
  }
  cfg.port=await freePort(args.port);
  const work=join(directory,'native-instances');mkdirSync(work,{recursive:true});const configPath=join(work,`${id}.json`);
  if(serving.id==='q36')bindQ36Launch(cfg,id,work);
  const py=packaged?null:venvPython(repo());if(!packaged&&!existsSync(py))throw new Error('The Strata Python environment is missing. Use Download / repair first.');
  if(job.state!=='running')return;
  await beforeLoad();if(job.state!=='running')return;
  if(!args.multiple){if(busy(requests().filter(r=>instances.has(r.instanceId))))throw new Error('Finish or cancel native requests before switching models.');for(const id of [...instances.keys()])await unload(id);}else if(matching)await unload(matching.id);
  if(job.state!=='running')return;
  await refreshDraftLayer(job,args,configFile,config);if(job.state!=='running')return;   /* the engines this load replaces are stopped now: Qwen's new draft layer goes in before this model starts (never while its engine runs) */
  writeFileSync(configPath,JSON.stringify(cfg,null,2),{mode:0o600});
  const shapeCompOf=c=>{const m=/^component:([^/\\]+)/.exec(String(c?.exe??''));if(m&&m[1]!=='strata-engine')return m[1];if(isQwen4(c))return 'strata-q4-lite';if(isNemochonk(c))return 'strata-nemochonk';if(isGlimmer(c))return 'strata-glimmer';if(isDsv41(c))return 'strata-dsv41';if(isLing32(c))return 'strata-ling32';if(isInkling(c))return 'strata-inkling';if(isHy4(c))return 'strata-hy4';return null;};
  const shapeComp=shapeCompOf(cfg);
  const instanceEngineVersion=(shapeComp&&snapshot.engine?.shapes?.find(s=>s.component===shapeComp&&s.version)?.version)||engineVersionOfExe(cfg.exe)||snapshot.engine?.version||snapshot.installed?.engine?.version||null;
  const instance={id,apiModelId,fingerprint,...(instanceEngineVersion?{engineVersion:instanceEngineVersion}:{}),autoSteeringMode:autoSteering.mode,autoSteeringNote:autoSteering.note,servingPolicy:serving.id,...(drafterOffer?{drafterOffer}:{}),...(drafterMissing?{drafterMissing}:{}),loadArgs:normalizeLoadArgs(args,cfg.port),context:sc117RunContext(args.model,cfg.arch,args.context)??entry.context??0,aliases:cfg.aliases??[],arch:isHy4(cfg)?'hy4flash':isInkling(cfg)?'inkling2_loop':isDsv41(cfg)?DSV41_ARCH:isGlimmer(cfg)?GLIMMER_ARCH:isNemochonk(cfg)?NEMOCHONK_ARCH:isLing32(cfg)?LING32_ARCH:isQwen4(cfg)?QWEN4_ARCH:(cfg.arch??null),vision:isNativeStrata(cfg)&&!qwen4ReadsWithASection(cfg)?!!nativeStrataVisionShard(cfg):!!cfg.vision,...(isQwen4(cfg)?{visionReady:qwen4VisionReadyFor(cfg,undefined,controlPictures(args.model))}:{}),resourceProfile:cfg.ui_resource_profile??null,model:args.model,...(entry.custom===true?{custom:true}:{}),label:(entry.display_name||(entry.custom===true&&entry.model_name)||friendlyModelName(snapshot.catalog,args.model))??entry.model_name??args.model,port:cfg.port,gpus:Array.isArray(cfg.gpu)?cfg.gpu:cfg.gpu===undefined?[]:[cfg.gpu],status:'loading',phase:'loading',parallel:cfg.parallel??1,mcpServers:cfg.mcp_servers??cfg.mcpServers??{},mcpTimeoutS:cfg.mcp_timeout_s??null,key,configPath,loadedAt:new Date().toISOString(),metrics:null,error:null,...(picturesNote?{picturesNote}:{})};
  if(preset)instance.refusalProjection={vectorVerified:true};
  if(memoryAccess)desktopMemoryAccess.set(instance,{...memoryAccess,runtimeId:randomUUID()});
  const capture=(args.runObservation===true||observationEnabled())?beginObservation(instance,job,cfg,observedIdentity):null;
  if(serving.id==='q36'){
   stopQ36Watch(id);
   q36Watches.set(id,{job:job.id,stop:followQ36(cfg,instance,job,emit,engineLogPollMs)});
  }
  /* Another model on the same graphics card: the engine takes the card's free memory, so a second one usually finds none. Loading goes on (recommend, never force); if it fails, the reason is said. */
  const sharedWith=instance.gpus.length?[...instances.values()].find(i=>i.id!==id&&i.status!=='error'&&i.model!==args.model&&i.gpus.some(g=>instance.gpus.includes(g))):null;
  const sharedSentence=sharedWith?`GPU ${instance.gpus.find(g=>sharedWith.gpus.includes(g))} is already used by ${sharedWith.label}, so this model did not fit there. Load it on another GPU, or unload ${sharedWith.label} first.`:null;
  let proc=null,started=null,retried=null,startWait=null,adopted=false;
  if(packaged){
   /* How long this start waits, and the server's own engine wait kept above it. The server ends the engine when its engine wait runs
      out (900 s, or the config's engine_ready_s), so a start that waits longer than that can never win: as in `strata launch`, the
      server gets a wait above the start's. It is only ever raised, never lowered, so a config that already names a longer one
      is left alone. */
   startWait=startWaitFor(config,entry,args.model);
   /* The split engine reads every expert into the cards before it answers, and a start that falls back to the layer split begins again: the 10 minutes the Terminal gives a launch (never above the ceiling). */
   if(!noSplit&&drafts?.split===true)startWait=Math.min(startWaitCeiling(),Math.max(startWait,600));
   if(startWait+60>Math.max(900,Number(cfg.engine_ready_s)||0))cfg.engine_ready_s=startWait+60;
   /* The engine starts under Control's owner runtime, not as our child: a saved profile per slot, then `runtime start`. */
   const used=new Set([...instances.values()].map(i=>i.profile));let slot=1;while(used.has('app-'+slot))slot++;instance.profile='app-'+slot;
   instances.set(id,instance);if(!defaultId||!args.multiple||wasDefault)defaultId=id;emit();
   /* The all-cards split engine: where the plan says it takes this start, Control turns the run config into the split engine's (the step `strata launch` does itself: the rule, the engine package and the draft layer are checked on this computer) and says so in one line. Any "no" leaves the layer split config as it is. The second try after a failed start is never split. */
   const splitStart=async value=>{
    if(steeringHash||noSplit||drafts?.split!==true||typeof control.splitEngine!=='function')return value;
    const input=join(work,id+'.layer.json'),output=join(work,id+'.split.json');
    try{
     writeFileSync(input,JSON.stringify(value,null,2),{mode:0o600});rmSync(output,{force:true});
     const answer=await control.splitEngine({configPath:input,outPath:output});
     if(preset && answer.split===true && answer.written){
      const candidate=JSON.parse(readFileSync(output,'utf8'));
      if(!candidate.exe)return value;
      const verified=applyProjection({...candidate,[PROJECTION_KEY]:true},projectionContext(args.model,candidate,serving,candidate.exe));
      if(answer.line){instance.splitNote=answer.line;append(id,answer.line);}
      return verified;
     }
     if(answer.line){instance.splitNote=answer.line;append(id,answer.line);}
     if(answer.split===true&&answer.written)return JSON.parse(readFileSync(output,'utf8'));
    }catch{/* the layer split config stands */}
    finally{for(const f of [input,output]){try{rmSync(f,{force:true});}catch{/* best effort */}}}
    return value;
   };
   let startBegan=null;   /* when this run's start stage begins: the preamble before it (stopping a leftover engine, saving the profile, the owner host) reports another run's state file, so the guard's death check only reads Control after it */
   const startWith=async(value,split=true)=>{const run=split?await splitStart(value):value;writeFileSync(configPath,JSON.stringify(run,null,2),{mode:0o600});return control.stop(instance.profile).catch(()=>{}).then(()=>control.saveProfile(instance.profile,configPath)).then(()=>{startBegan=Date.now();return control.start(instance.profile,{waitSeconds:startWait,...(isLing32(run)?{drainSeconds:LING32_DRAIN_S}:isNemochonk(run)?{drainSeconds:NEMOCHONK_DRAIN_S}:instance.arch===QWEN4_ARCH?{drainSeconds:QWEN4_DRAIN_S}:{})});});};
   /* A Control whose wait ran out has NOT stopped the engine: `runtime start` answers "startup_wait_expired" (exit 8), or "runtime operation wait expired" when the owner was too busy to answer in time, while the engine is still loading (#5177 #4293). That is not a failure: Control is asked, and a start it still reports as starting (or ready) is kept and watched below instead of being stopped and marked failed. */
   const stillLoading=async e=>{if(!/startup_wait_expired|runtime operation wait expired/i.test(String(e?.message??'')+JSON.stringify(e?.output??'')))return false;if(!instance.profile||typeof control.status!=='function'||job.state!=='running')return false;try{const st=await control.status(instance.profile);return st?.state==='starting'||st?.state==='ready';}catch{return false;}};
   /* A start whose owner runtime wedges (a memory stop can leave Control's owner without an answer: the engine never appears, or died and nobody reports it) used to wait forever inside `control.start`, and the load job hung at "Starting…" for good. The server ends an engine whose own engine wait ran out, a minute after this start's wait, so a start that never answers is over at startWait+two minutes; a Control that reports the engine failed or stopped (asked from thirty seconds in, so a start still building its process is left alone) ends it sooner. Both end the load with the plain reason instead of a silent hang. */
   const startGuard=(promise,note)=>new Promise((resolve,reject)=>{
    const cap=(((startWait??600)+120))*1000;
    let done=false;const finish=(fn,value)=>{if(done)return;done=true;clearTimeout(timer);clearInterval(poll);fn(value);};
    const timer=setTimeout(()=>finish(reject,new Error(`The engine start gave no answer for ${Math.round(cap/60000)} minutes. The owner runtime may be wedged after a memory stop: restart the PC, then load again${note?` (${note})`:''}.`)),cap);
    /* The death check reads Control only from thirty seconds after THIS run's start stage began (startBegan is set inside startWith): the preamble before it reports the leftover run's state file, and reading it there killed healthy loads (the review of this guard, finding 1). */
    const poll=setInterval(()=>{if(done||!startBegan||Date.now()-startBegan<30000)return;Promise.resolve().then(()=>control.status?.(instance.profile)).catch(()=>null).then(st=>{if(!done&&st&&['failed','stopped','stale'].includes(st.state))finish(reject,humanStartError({message:st.error||'the engine stopped while starting',output:st}));});},10000);
    promise.then(value=>finish(resolve,value),error=>finish(reject,error));
   });
   started=startWith(cfg);
   started.then(()=>append(id,'Strata Control reports the engine is ready.'),error=>{append(id,error.message);});
   try{await startGuard(started,'first try');}catch(firstError){let error=firstError;
    /* A settings, profile or run file an elevated run made can be closed to this user: repair the access in Strata's own folders and start again (this is not the memory try below). */
    const isAccess=e=>/PermissionError|access is denied|EACCES/i.test(String(e?.message??'')+JSON.stringify(e?.output??''));
    if(isAccess(error)&&typeof control.repairAccess==='function'&&job.state==='running'){await control.repairAccess();append(id,'Strata repaired access to its own files; starting again.');try{await startGuard(startWith(cfg),'access-repair try');started=Promise.resolve();error=null;}catch(again){error=again;}}
    if(error&&await stillLoading(error)){adopted=true;error=null;}
    if(error&&sharedSentence&&!isAccess(error)){instance.status='error';instance.error=sharedSentence;emit();throw new Error(sharedSentence);}
    if(error){const said=humanStartError(error);
    if(isAccess(error)){instance.status='error';instance.error=said;emit();throw new Error(said);}   // access errors are not memory stops: no safer retry
    /* ONE automatic second try in all, never saved, never repeated (args.retrySafer false turns it off): with a safer memory setting when the
       failure looks like a memory stop, and without several-requests-at-once when that was the app's own default (not a number the user chose).
       Both changes ride on the same single try, with the plain sentence of the memory change when there is one. */
    const allowed=args.retrySafer!==false&&job.state==='running'&&serving.id!=='q36'&&!denseConfig(cfg);
    const safer=allowed?saferStart(cfg,snapshot.hardware,modelArena(args.model),said):null;
    const dropParallel=allowed&&cfg.parallel>1&&!parallelChoice?.explicit;
    /* A .strata tier started with the picture reader and the engine stopped: one more try without it (never saved), in plain words. A load never fails because the reader did not fit; the person reads pictures again after Load with a smaller context or after closing other programs. */
    const dropVision=allowed&&isQwen4(cfg)&&!qwen4ReadsWithASection(cfg)&&!!nativeStrataVisionShard(cfg);
    if(!safer&&!dropParallel&&!dropVision){capture?.failure(error);instance.status='error';instance.error=said;emit();throw new Error(said);}
    let retryConfig=safer?safer.config:cfg;if(dropParallel)retryConfig=withoutParallel(retryConfig);
    if(dropVision)retryConfig={...retryConfig,args:withoutNativeStrataVision(retryConfig,retryConfig.args)};
    const words=dropVision?PICTURES_WORDS.fit:safer?safer.words:FALLBACK_NOTE,detail=[safer?.detail,dropParallel?'one request at a time':null,dropVision?'without picture reading':null].filter(Boolean).join('; ');
    retried={words,detail};if(dropParallel){instance.parallel=1;if(!safer)parallelNote=FALLBACK_NOTE;}
    append(id,`The first start stopped (${said}). Starting once more: ${detail}`);job.summary=words;job.details=[said,`Second try: ${detail}`];instance.notice=words;emit();
    delete instance.splitNote;
    try{await startGuard(startWith(retryConfig,false),'second try');append(id,'Strata Control reports the engine is ready (second try).');if(dropVision){instance.vision=false;instance.picturesNote=PICTURES_WORDS.fit;}}
    catch(second){if(await stillLoading(second))adopted=true;else{capture?.failure(second);const said2=humanStartError(second);instance.status='error';instance.error=said2;/* the first stop and the second try stay in job.details; the pop-up shows the last stop once */emit();throw new Error(instance.error);}}}}
  } else {
  proc=spawnProcess(py,[join(repo(),'serve/server.py'),'--engine','strata','--config',configPath,'--port',String(cfg.port),'--host','127.0.0.1'],{cwd:repo(),detached:process.platform!=='win32',stdio:['ignore','pipe','pipe'],env:sourceServerEnvironment()});
  instances.set(id,instance);processes.set(id,proc);if(!defaultId||!args.multiple||wasDefault)defaultId=id;
  for(const [name,stream] of [['out',proc.stdout],['err',proc.stderr]])stream.on('data',chunk=>{capture?.consume(name,chunk);const lines=chunk.toString().split('\n').filter(Boolean);lines.forEach(line=>append(id,line.replaceAll(key,'[redacted]')));job.summary=lines.at(-1)??job.summary;emit();});
  proc.on('error',error=>{capture?.failure(error);instance.status='error';instance.error=error.message;emit();});proc.on('exit',code=>{capture?.finish(instance.status==='unloading'?'stopped':instance.status==='loading'?'startup_exit':'error',code);if(instances.get(id)===instance&&instance.status!=='unloading'){stopQ36Watch(id);instance.status='error';instance.error=`Engine stopped${code===null?'':` (exit ${code})`}. Open diagnostics or reload.`;emit();}});emit();
  }
  // A replacement may reuse both the public id and the Control slot while start() is pending.
  const cleanupCancelledStart=async()=>{
   if(instances.get(id)===instance)return unload(id);
   if(instance.profile&&![...instances.values()].some(other=>other.profile===instance.profile))await control.stop(instance.profile);
  };
  /* A start Control stopped waiting for is watched for as long as the start asked for (the server ends the engine itself when its own wait runs out, a minute after this one), and Control is asked now and then whether the engine is still there. */
  const deadline=Date.now()+(adopted?Math.max(300,startWait??300)*1000:300000);let lastAsked=0;while(Date.now()<deadline&&job.state==='running'){
   if(instance.status==='error')throw new Error(instance.error);
   if(adopted&&instance.profile&&Date.now()-lastAsked>10000){lastAsked=Date.now();const st=await control.status(instance.profile).catch(()=>null);if(st&&['failed','stopped','stale'].includes(st.state)){capture?.finish('error',st.engine_exit_code);instance.status='error';instance.error=humanStartError({message:st.error||'server_exited',output:st});emit();throw new Error(instance.error);}}
   try{const response=await fetcher(`http://127.0.0.1:${instance.port}/health`,{headers:{authorization:`Bearer ${key}`},signal:AbortSignal.timeout(2000)});if(job.state!=='running'){await cleanupCancelledStart();return;}if(response.ok){instance.status='ready';instance.phase='idle';await noteDrafting(job,instance,key);await noteContext(job,instance,key);const rolePatch=args.gpuRoles!==undefined?{gpu:cfg.gpu,gpu_order:cfg.gpu_order,gpu_none:cfg.gpu_none,gpu_roles:cfg.gpu_roles,gpu_cards:cfg.gpu_cards,hip_ordinal:undefined,gpus_asked:true}:null;if(denseConfig(cfg)){
     // Only persist settings once /health succeeded. Never write generated keys or a transient port.
     try{
      const current=checkedSettingsConfig(readFileSync(configFile,'utf8'));
      const selected=denseRunConfig(JSON.stringify(current)===JSON.stringify(config)
        ?{...current,max_context:cfg.max_context,dense_kv:cfg.dense_kv,output_language:cfg.output_language,[USER_KEY]:cfg[USER_KEY]}:current);
      writeModelConfig(configFile,selected);
      instance.configSave={status:'saved'};
     }catch{instance.configSave={status:'failed'};}
    }else if(sc117RunContext(args.model,cfg.arch,args.context)===undefined&&((serving.id==='q38'&&args.kv!==undefined)||resources||rolePatch||args.vision!==undefined||args.contextChosen===true||JSON.stringify(cfg[USER_KEY]??null)!==JSON.stringify(config[USER_KEY]??null))){
     // READY is a runtime fact. A failed settings write must not retry health or undo it.
     try{
      const path=configFile;
      const current=readJson(path);
      if(!current||!Object.keys(current).length)throw new Error('Missing or unreadable model settings.');
      checkedSettingsConfig(JSON.stringify(current));
      const selected=serving.id==='q38'?persistOrdinaryKv(current,config,args.kv,policyFor(args.model,config)):current;
      writeModelConfig(path,{...selected,...(resources?{...resources,ui_resource_profile:args.resourceProfile}:{}),...(rolePatch??{}),...visionPreferences,...(args.contextChosen===true?{ui_context_chosen:true}:{}),...(args.kv===undefined&&cfg[USER_KEY]&&JSON.stringify(current[USER_KEY])===JSON.stringify(config[USER_KEY])?{[USER_KEY]:cfg[USER_KEY]}:{})});
      instance.configSave={status:'saved'};
     }catch{instance.configSave={status:'failed'};}
    }
    noteLastLoaded(args);emit();ensurePoll();instance.parallelNote=parallelNote;return {summary:retried?`${instance.label} is ready, after a second try: ${retried.words}`:`${instance.label} is ready.${parallelNote?' '+parallelNote:''}${picturesNote?' '+picturesNote:''}`,instanceId:id};}}catch{}
   await new Promise(resolve=>setTimeout(resolve,1200));
  }
  if(job.state!=='running'){await cleanupCancelledStart();return;}
  if(instance.profile)await control.stop(instance.profile).catch(()=>{});else await stopProcess(proc);instance.status='error';instance.error='Loading took more than five minutes. Check the engine log and free memory.';throw new Error(instance.error);
 }
 async function freePort(requested){
  const configured=modelPort().port;
  const base=Number(requested??configured??18500);
  if(!Number.isInteger(base)||base<1024||base>65535)throw new Error('Choose a port from 1024 to 65535.');
  const allow8080=Number(requested)===8080||configured===8080;
  for(let port=base;port<=Math.min(65535,base+20);port++){
   if(!allow8080&&port===8080)continue;
   if([...instances.values()].some(i=>i.port===port)){if(requested)throw new Error('This private engine port is already in use. Choose another model server port in Settings → General, or stop the other program.');continue;}
   const available=await new Promise(resolve=>{const probe=createServer();probe.once('error',()=>resolve(false));probe.listen(port,'127.0.0.1',()=>probe.close(()=>resolve(true)));});
   if(available)return port;
   if(requested)throw new Error('This private engine port is already in use. Choose another model server port in Settings → General, or stop the other program.');
  }
  throw new Error('No free private engine port was found. Choose another model server port in Settings → General.');
 }
 let pollCount=0;
 const MAX_METRICS_REQUESTS=200;

/* The API connections (model-providers.json: a custom provider whose model runs on a server
   outside this app, e.g. the Terminal's serve on 8080) get the same monitor treatment as the
   native instances: their server exposes the very same /metrics document, so every 2 s poll
   reads it and the state carries the connection as a ready, metrics-bearing pseudo-instance.
   The monitor's speed card then shows prefill/decode for an API-connection model too. */
 const providerMetrics=new Map();
 async function pollProviders(){
  let providers=[];
  try{providers=JSON.parse(readFileSync(providersFile||join(nativeDataDirectory?nativeDataDirectory('.'):'.','model-providers.json'),'utf8'));}catch{return;}
  if(!Array.isArray(providers))return;
  const seen=new Set();
  for(const p of providers){
   if(!p?.baseUrl||!Array.isArray(p.models)||!p.models.length)continue;
   const base=String(p.baseUrl).replace(/\/v1\/?$/,'');
   const port=Number(base.match(/:(\d+)/)?.[1]??0);
   const model=String(p.models[0]?.id??p.name??'');
   const ownedByNative=[...instances.values()].some(i=>i.status==='ready'&&((port>0&&i.port===port)||i.model===model||i.apiModelId===model));
   if(ownedByNative)continue;
   seen.add('provider-'+p.id);
   try{
    const headers={};if(p.apiKey)headers.authorization=`Bearer ${p.apiKey}`;
    const response=await fetcher(base+'/metrics?requests=all',{headers,signal:AbortSignal.timeout(5000)});
    if(!response.ok)continue;
    const fresh=await response.json().catch(()=>null);
    if(fresh)providerMetrics.set('provider-'+p.id,{id:'provider-'+p.id,model,apiModelId:model,label:p.name??model,status:'ready',external:true,phase:'idle',gpus:[],port:Number(base.match(/:(\d+)/)?.[1]??0),metrics:fresh,loadedAt:new Date().toISOString()});
   }catch{/* the server is down: the entry keeps its last metrics or stays absent */}
  }
  for(const key of [...providerMetrics.keys()])if(!seen.has(key))providerMetrics.delete(key);
 }
 /* The engine's metrics carry every finished request with `?requests=all`: a long session makes that a large JSON that the host parses and
    pushes to the window every 2 s. Only fetch `?requests=all` when `instance.metrics` was empty or `totals.requests` changed, cap merged
    requests in memory to 200, and refresh `/mcp` on initial ready + every 15th poll (30 s). */
 async function poll(){if(polling||closing)return;polling=true;pollCount++;try{await pollProviders();await Promise.all([...instances.values()].map(async instance=>{if(instance.status!=='ready')return;try{const hadMetrics=!!instance.metrics;const full=!hadMetrics||instance.metrics.totals?.requests!==instance.lastFullRequestsTotal;const response=await fetcher(`http://127.0.0.1:${instance.port}/metrics${full?'?requests=all':''}`,{headers:{authorization:`Bearer ${instance.key}`},signal:AbortSignal.timeout(1500)});if(!response.ok)throw new Error('Metrics unavailable');const fresh=await response.json();if(full)instance.lastFullRequestsTotal=fresh.totals?.requests;const older=instance.metrics?.requests,recent=fresh.requests;let merged=full||!Array.isArray(older)||!Array.isArray(recent)||!recent.length?recent:[...recent,...older.filter(r=>Number(r.time)<Math.min(...recent.map(x=>Number(x.time))))];if(Array.isArray(merged)&&merged.length>MAX_METRICS_REQUESTS)merged=[...merged].sort((a,b)=>(Number(b?.time)||0)-(Number(a?.time)||0)).slice(0,MAX_METRICS_REQUESTS);instance.metrics=Array.isArray(merged)?{...fresh,requests:merged}:fresh;const ticks=instance.pollTicks??0;const wantMcp=!hadMetrics||instance.lastMcp===undefined||ticks%15===0;instance.pollTicks=ticks+1;if(wantMcp){const tools=await fetcher(`http://127.0.0.1:${instance.port}/mcp`,{headers:{authorization:`Bearer ${instance.key}`},signal:AbortSignal.timeout(1500)});instance.lastMcp=tools.ok?await tools.json():null;}if(instance.lastMcp)instance.metrics.mcp=instance.lastMcp;instance.phase=instance.metrics.live?.state??'idle';instance.misses=0;noteEnginePower(instance.id,metricsPowerW(instance.metrics));}catch{instance.metrics=null;instance.pollTicks=0;noteEnginePower(instance.id,null);instance.phase='unavailable';instance.misses=(instance.misses??0)+1;await reconcileLost(instance);}}));if(![...instances.values()].some(i=>i.status==='ready')&&timer){clearInterval(timer);timer=null;}emit();}catch(error){console.warn('[strata host] Native polling failed; the next poll will retry:',error);}finally{polling=false;}}
 /* The engine of a ready instance stopped answering. After a few looks in a row Control is asked: an owner that says the engine is stopped, failed or lost ends the "ready" the app was still showing (the model looked loaded for good while every request failed, #4973); an engine that is only busy stays as it is. */
 async function reconcileLost(instance){if(instance.misses<3||instance.status!=='ready'||!instance.profile||typeof control.status!=='function')return;let st=null;try{st=await control.status(instance.profile);}catch{return;}if(instances.get(instance.id)===instance&&instance.status==='ready'&&['stopped','failed','stale'].includes(st?.state)){stopQ36Watch(instance.id);observedInstances.get(instance)?.capture.finish(st.state==='stopped'?'stopped':'error',st.engine_exit_code);instance.status='error';instance.error='Engine stopped. Open diagnostics or reload.';}}
 function ensurePoll(){if(!timer){timer=setInterval(()=>void poll(),2000);timer.unref?.();}void poll();}
  ensurePoll();   /* the API connections' metrics poll starts with the app: with no native instance loaded the timer would never start and the providers' speed card stayed empty */
 async function benchmark(job,args){const instance=resolveInstance(args.instanceId);job.instanceId=instance.id;if(busy(requests().filter(r=>r.instanceId===instance.id)))throw new Error('Wait for this model to finish before benchmarking.');const started=Date.now();job.abort=new AbortController();const response=await fetcher(`http://127.0.0.1:${instance.port}/v1/chat/completions`,{method:'POST',headers:{'content-type':'application/json',authorization:`Bearer ${instance.key}`},signal:AbortSignal.any([job.abort.signal,AbortSignal.timeout(180000)]),body:JSON.stringify({model:instance.apiModelId,messages:[{role:'user',content:'Explain how a rainbow forms in clear, simple language.'}],temperature:0,reasoning_effort:'none',max_tokens:200,stream:false})});const body=await response.json();if(!response.ok)throw new Error(body.error?.message??'Benchmark failed.');if(job.state!=='running')return;const result={summary:'Measured benchmark complete.',at:new Date().toISOString(),model:instance.apiModelId,durationMs:Date.now()-started,tokensIn:body.usage?.prompt_tokens??null,tokensOut:body.usage?.completion_tokens??null,outputTps:body.timings?.predicted_per_second??null,promptTps:body.timings?.prompt_per_second??null,source:'engine',settings:'Greedy · thinking off · up to 200 output tokens'};writeFileSync(join(directory,'native-benchmark.json'),JSON.stringify(result,null,2),{mode:0o600});return result;}
 function resolveInstance(id){const aliases=[...instances.values()].filter(i=>i.aliases?.includes(id));if(aliases.length>1&&!instances.has(id)&&![...instances.values()].some(i=>i.apiModelId===id))throw new Error('This alias matches more than one instance. Choose its exact model ID.');const i=instances.get(id)??[...instances.values()].find(i=>i.apiModelId===id)??aliases[0]??(!id&&instances.size===1?[...instances.values()][0]:undefined);if(!i)throw new Error('Choose a loaded model ID.');if(i.status!=='ready')throw new Error('This model is not ready.');return i;}
 /* FIX-APP A7: a model whose load FAILED stays listed in state error (its engine process is gone or was stopped), and it made both Settings -> Updates jobs refuse with "Unload native models before changing engine files."
    for the person who went there to fix the failure. An instance in error holds no engine file open: it is unloaded here, so the update goes on. A model that is loading, ready or unloading still refuses. */
 async function dropFailedInstances(){for(const [id,instance] of [...instances]){if(instance.status!=='error')continue;try{await unload(id,true);}catch{instances.delete(id);processes.delete(id);}}}
 /* "Update Strata" pauses the agent first (beforeUpdate), because an app install ends the app. Most updates end without one (a Control-only release, "already up to date", a failed or cancelled
    job), and this app keeps running: the agent works again at once (afterUpdate), instead of staying paused until the next start (#7099). Only a finished app install (appInstalledFor) keeps the pause. */
 const appInstalledFor=new Set();
 // Admission must precede unloading the current engine and writing any tuning profile.
 async function admitTune(job,args,selected=record(args.model)){
  const policy=await inspectServing(args.model,selected.config);
  if(job.state!=='running')return null;
  if(policy.id==='q36'){
   const current=record(args.model);
   if(selected.path!==current.path||JSON.stringify(selected.config)!==JSON.stringify(current.config))throw new Error('Model settings changed while checking the engine. Try again.');
   checkedCandidate(args.model,selected.config,{},policy);
  }
  return policy;
 }
 async function program(job,args){
  if(job.kind==='calibrate'&&!await admitTune(job,args))return;
  if(job.kind!=='update-strata')return programRun(job,args);
  if(args?.seamless===true){
   let paused=false;
   const pauseAgentsOnce=async()=>{
    if(paused)return;
    try{await beforeUpdate();}catch(error){paused=true;throw error;}   /* a pause that failed half way is still undone in the finally below, or the agent would stay paused with the update gone */
    paused=true;
    if(closing||job.state!=='running')throw new Error('The Strata update was cancelled.');
   };
   try{
    return await programRun(job,{...args,pauseAgentsOnce});
   }finally{
    if(appInstalledFor.delete(job.id))updateLog('the app installer took over; agent work stays paused until the restart');
    else if(paused){try{await afterUpdate();}catch(error){updateLog(`could not resume agent work after the update: ${String(error?.message??error).slice(0,200)}`);}}
   }
  }
  try{
   await beforeUpdate();
   if(closing || job.state!=='running') throw new Error('The Strata update was cancelled.');
   return await programRun(job,args);
  }finally{
   if(appInstalledFor.delete(job.id))updateLog('the app installer took over; agent work stays paused until the restart');
   else{try{await afterUpdate();}catch(error){updateLog(`could not resume agent work after the update: ${String(error?.message??error).slice(0,200)}`);}}
  }
 }
 async function programRun(job,args){
  if(packaged)return componentProgram(job,args);
  if(externalRunning().length)throw new Error('Stop the native server running outside this UI before changing engine files.');
  await dropFailedInstances();
  if(job.kind==='update-strata'&&args?.seamless===true){
   const folder=repo();
   const status=await execute('git',['status','--porcelain'],folder);
   if(status.trim())throw new Error('This Strata checkout has local edits. Save or commit them before updating.');
   const remote=await execute('git',['remote','get-url','--all','origin'],folder);
   assertUpdateOrigin(remote);
   job.step='downloading';job.summary='Downloading update…';emit();
   await execute('git',['-c','http.followRedirects=false','fetch','origin'],folder);
   job.step='applying';job.summary='Pausing model and applying update…';emit();
   const savedResume=writeUpdateResume();
   let unloaded=false;
   try{
    if(typeof args.pauseAgentsOnce==='function')await args.pauseAgentsOnce();
    if(instances.size){unloaded=true;for(const id of [...instances.keys()])await unload(id,true);}
    await execute('git',['-c','http.followRedirects=false','pull','--ff-only','origin'],folder);
    const {command,args:prefix}=python();
    await new Promise((resolve,reject)=>{const proc=spawnProcess(command,[...prefix,join(folder,'setup.py'),'--update'],{cwd:folder,windowsHide:true,detached:process.platform!=='win32',stdio:['ignore','pipe','pipe'],env:{...process.env,PYTHONUNBUFFERED:'1',PYTHONUTF8:'1',PYTHONIOENCODING:'utf-8'}});job.process=proc;for(const stream of [proc.stdout,proc.stderr])stream.on('data',chunk=>{chunk.toString().split('\n').filter(Boolean).forEach(line=>append(job.id,line));job.summary=chunk.toString().trim().slice(-500);emit();});proc.on('error',reject);proc.on('exit',code=>{delete job.process;code===0?resolve():reject(new Error(`Operation stopped (exit ${code}). Open diagnostics for details.`));});});
    try{rmSync(resumePath,{force:true});}catch{}
    lastRead=0;await refresh(true).catch(()=>{});
    if(savedResume){job.summary='Reloading your model…';emit();await reloadFromResumeSnapshot(savedResume);}
    return {summary:'Strata is updated.',result:{reloadWindow:true}};
   }catch(error){
    try{rmSync(resumePath,{force:true});}catch{}
    if(unloaded&&savedResume)await reloadFromResumeSnapshot(savedResume).catch(()=>{});
    throw error;
   }
  }
  if(instances.size)throw new Error('Unload native models before changing engine files.');const folder=repo();let {command,args:prefix}=python(),argv;
  if(job.kind==='calibrate'||job.kind==='tune'){if(!state().capabilities.calibration)throw new Error('This installation calibrates NVIDIA GPUs only. Use the short benchmark on other devices.');const model=args.model??snapshot.installed?.models?.[0]?.model;const chosen=record(model);if(!chosen.entry.ready)throw new Error('Prepare this model before calibrating.');command=venvPython(folder);prefix=[];if(!existsSync(command))throw new Error('Prepare the Python environment first.');argv=['-c','import sys; from pathlib import Path; import setup; sys.exit(0 if setup.calibrate_config(Path(sys.argv[1])) else 1)',chosen.path];}
  else if(job.kind==='rollback'){if(!previousEngine())throw new Error('No saved previous engine is available.');argv=[join(folder,'setup.py'),'--rollback-engine'];}
  else if(job.kind==='update-engine'){if(!snapshot.installed?.models?.length)throw new Error('Prepare a model first. Its installer downloads the matching engine.');argv=[join(folder,'setup.py'),'--update'];}
  else if(job.kind==='update-strata'){const status=await execute('git',['status','--porcelain'],folder);if(status.trim())throw new Error('This Strata checkout has local edits. Save or commit them before updating.');const remote=await execute('git',['remote','get-url','--all','origin'],folder);assertUpdateOrigin(remote);await execute('git',['-c','http.followRedirects=false','pull','--ff-only','origin'],folder);argv=[join(folder,'setup.py'),'--update'];}
  else throw new Error('Unsupported native operation.');
  return new Promise((resolve,reject)=>{const proc=spawnProcess(command,[...prefix,...argv],{cwd:folder,windowsHide:true,detached:process.platform!=='win32',stdio:['ignore','pipe','pipe'],env:{...process.env,PYTHONUNBUFFERED:'1',PYTHONUTF8:'1',PYTHONIOENCODING:'utf-8'}});job.process=proc;for(const stream of [proc.stdout,proc.stderr])stream.on('data',chunk=>{chunk.toString().split('\n').filter(Boolean).forEach(line=>append(job.id,line));job.summary=chunk.toString().trim().slice(-500);emit();});proc.on('error',reject);proc.on('exit',code=>{delete job.process;code===0?resolve({summary:job.kind==='calibrate'?'Calibration complete. Native settings were saved.':'Native installation updated.'}):reject(new Error(`Operation stopped (exit ${code}). Open diagnostics for details.`));});});
 }
 /* Packaged app: engine and Control updates and the engine rollback go through Control's explicit update step (`strata update`,
    `strata components rollback`), never through git, setup.py or a download in this process. The app itself is updated by the
    shell's signed Tauri updater. Models are not part of any of it. */
 async function componentProgram(job,args={}){
  if(!COMPONENT_KINDS.includes(job.kind)||typeof control.update!=='function')throw new Error(NO_INSTALL);
  repairAllControlPaths();
  await dropFailedInstances();
  if(instances.size&&!(job.kind==='update-engine'&&args.stopModel===true)&&!(job.kind==='update-strata'&&args.seamless===true))throw new Error('Unload native models before changing engine files.');
  job.abort=new AbortController();
  const subject=job.kind==='update-strata'?'Strata':'engine';
  try{return await withUpdateLock(job,()=>componentSteps(job,subject,args));}catch(error){updateLog(`${job.kind} failed: ${String(error?.message??error).slice(0,400)}`);throw error?.details!==undefined&&error.message?error:plainError(error,subject,args?.firstRun===true?'Continue':undefined);}
 }
 /* Control's update lock is held by another update or a check (the app's own check at start holds it for a few seconds: QAGUI 0213 finding 3). The step waits for it, up to
    LOCK_WAIT_MS, instead of failing at once; nothing was changed by a refused try, so trying again is safe. */
 async function withUpdateLock(job,run){
  const until=Date.now()+lockWaitMs;
  for(;;){
   try{return await run();}
   catch(error){
    const busy=error?.code==='update_busy'||UPDATE_LOCK_HELD.test(String(error?.message??''));
    if(!busy||Date.now()>=until||job.state!=='running'||job.abort?.signal.aborted)throw error;
    job.summary=UPDATE_WAITING_FOR_LOCK;emit();
    await new Promise(r=>setTimeout(r,lockPollMs));
    if(job.state!=='running')throw error;
   }
  }
 }
 /* The first-run card's Download also brings a newer Strata Control the feed offers (the engine first: a Control that cannot be had never costs the engine). Then the app
    uses it at once instead of after the next start, but only while nothing else runs (no model, no other job, no call to Control in flight); anything that goes wrong
    leaves today's behaviour: the new Control takes effect at the next start. Never fails the job. */
 async function firstRunControl(job,onEvent){
  try{await control.update({engine:false,control:true,onEvent,signal:job.abort.signal});updateLog('first run: Control updated');}
  catch(error){updateLog(`first run: the Control update did not finish: ${String(error?.message??error).slice(0,300)}`);return;}
  switchControl();
 }
 function switchControl(){
  try{
   if(instances.size||pending.size||connecting||[...jobs.values()].some(j=>j.state==='running'&&!COMPONENT_KINDS.includes(j.kind))||typeof control.reload!=='function')return false;
   const before=control.control.dir;
   if(!control.reload())return false;
   disconnect();sourceCache={path:'',time:-1,fields:null,responses:false};invalidateDiskSpace();lastRead=0;dflash2Served=null;
   updateLog(`now using Strata Control ${control.version??"?"} (${control.control.dir}, was ${before})`);
   return true;
  }catch(error){updateLog(`Control switch skipped: ${String(error?.message??error).slice(0,200)}`);return false;}
 }
 async function componentSteps(job,subject,args={}){
  const onEvent=event=>{
   if(event.event==='progress'){job.summary=`Downloading: ${event.percent}%`;job.result={install:{step:job.summary,download:{file:event.label,percent:event.percent}}};}
   else if(event.event==='phase'&&PHASE_TEXT[event.phase])job.summary=PHASE_TEXT[event.phase];
   else if(event.event==='waiting')job.summary='Waiting for the running model to stop…';
   emit();
  };
  updateLog(`${job.kind} started (app ${thisAppVersion()??'unknown'})`);
  if(job.kind==='install-engine-file'){if(typeof args.path!=='string'||!args.path)throw new Error('Choose the engine file first.');let done;try{done=await control.installEngineFile(args.path,{onEvent,signal:job.abort.signal});}finally{try{const own=resolve(directory,'incoming-engine')+sep;if(resolve(args.path).startsWith(own))rmSync(args.path,{force:true});}catch{/* the copy in the host's own folder; a leftover is harmless */}}return {summary:updateSummary(done)==='Everything is already up to date.'?(done.results?.[0]?.note??'Nothing was changed.'):updateSummary(done),result:done};}
  if(job.kind==='rollback'){const done=await control.rollbackEngine();return {summary:'The previous engine is back. Your models and settings are unchanged.',result:done};}
  if(job.kind==='update-engine'){
   /* A model is loaded and the person said yes to stopping it (the dialog names it): Control downloads while it serves, stops it cleanly, updates, and leaves it stopped.
      Whatever the result, the models it stopped are kept so the app offers to start them again, on the new engine or, after a failed update, on the old one. */
   const gate=args.stopModel===true&&instances.size?updateGate(job):null;
   try{/* force: the person pressed Update, so a version that failed its test start here earlier (held back for a day) is tried again (QAGUI-LIN 0213) */const done=await control.update({engine:true,control:false,force:true,stopModel:!!gate,onEvent:gate?e=>{onEvent(e);gate.event(e);}:onEvent,signal:job.abort.signal});gate?.finish(true);if(args.firstRun===true&&args.withControl===true&&!gate)await firstRunControl(job,onEvent);return {summary:updateSummary(done),result:done};}
   catch(error){gate?.finish(false);if(gate?.refusal)throw Object.assign(new Error(gate.refusal),{details:`Running outside this app: ${gate.outside.join(', ')}`});throw error;}
  }
  if(job.kind==='update-strata'&&args.seamless===true){
   job.step='downloading';job.summary='Downloading update…';emit();
   const notes=[];
   const engineWaiting=!!snapshot.engine?.updateAvailable?.engine;
   let verdict={available:false};
   let checkProblem=null;
   if(appUpdater){
    try{verdict=await appUpdater.check();}
    catch(error){
     if(job.abort.signal.aborted)throw error;
     const unavailable=error?.code==='app-update-unavailable';
     checkProblem=unavailable?'the app updater is not available':'the check did not work';
     updateLog(`app check: ${checkProblem} (${String(error?.message??error).slice(0,300)})`);
     if(unavailable&&appUpdater.unavailable)notes.push(appUpdater.unavailable);
     else notes.push(unavailable?APP_UPDATER_NOT_READY:APP_CHECK_FAILED);
    }
    if(!checkProblem)updateLog(`app check: ${verdict.available?`version ${verdict.version} is available`:'no newer app version'}`);
    if(verdict.available&&typeof appUpdater.download==='function'){
     await appUpdater.download({
      signal:job.abort.signal,
      onProgress:p=>{
       if(p.total){
        const pct=Math.round(100*p.downloaded/p.total);
        job.summary=`Downloading update: ${pct}%`;
        job.result={install:{step:job.summary,download:{file:'Strata app',percent:pct}}};
        emit();
       }
      },
     });
    }
   }
   job.step='applying';job.summary='Pausing model and applying update…';emit();
   const savedResume=writeUpdateResume();
   let unloaded=false;
   try{
    if(typeof args.pauseAgentsOnce==='function')await args.pauseAgentsOnce();
    if(instances.size){unloaded=true;for(const id of [...instances.keys()])await unload(id,true);}
    /* The app update is already downloaded and verified here (appUpdater.download above). The Control step and the forced engine step come BEFORE the installer, and until now
       a failure in either (the update lock, a Control archive that does not unpack, an engine whose test start fails) ended the whole job: the downloaded app update was dropped,
       the card offered it again, and the same failure came back on every press ("it starts loading, stops, and does it again", 0.2.26 -> 0.2.27 reports). With an app update
       waiting, those two steps are best effort: a failure is written to the update log and said in the summary, and the installer still runs. Without an app update the
       Control or engine update is all that was asked for, and its failure is the job's error as before. */
    const appWaiting=verdict.available&&!!appUpdater;
    const sideFailures=[];
    const bestEffort=async(label,run)=>{
     try{return await run();}
     catch(error){
      if(!appWaiting||job.abort.signal.aborted||job.state!=='running')throw error;
      const text=String(error?.message??error).slice(0,300);
      sideFailures.push(`${label}: ${text}`);
      updateLog(`${label} failed (${text}); the app update goes on`);
      return null;
     }
    };
    const done=(await bestEffort('Control step',()=>withUpdateLock(job,()=>control.update({engine:false,control:true,onEvent,signal:job.abort.signal}))))??{results:[]};
    updateLog(`Control step finished (seamless): ${updateSummary(done)}`);
    const controlChanged=(done.results??[]).some(x=>x.status==='updated');
    if(controlChanged||!notes.length)notes.unshift(updateSummary(done));
    if(engineWaiting){
     const engDone=await bestEffort('Engine step',()=>withUpdateLock(job,()=>control.update({engine:true,control:false,force:true,onEvent,signal:job.abort.signal})));
     if(engDone)done.results=[...(done.results??[]),...(engDone.results??[])];
    }
    const controlSwitched=switchControl();
    if(verdict.available&&appUpdater){
     job.appUpdateFrom=thisAppVersion();job.appUpdateTo=verdict.version??null;emit();
     updateLog(`app update to ${verdict.version??'?'} applying; the installer will restart Strata`);
     const applyFn=typeof appUpdater.apply==='function'?appUpdater.apply:appUpdater.install;
     try{await applyFn({signal:job.abort.signal,onProgress:p=>{if(p.total){const pct=Math.round(100*p.downloaded/p.total);job.summary=`Applying update: ${pct}%`;emit();}}});}
     catch(error){
      /* Say what else went wrong in this job: the person sees one error, and the Control or engine step that was skipped belongs to it. */
      if(sideFailures.length&&error instanceof Error)error.message=`${error.message} (Before that: ${sideFailures.join('; ')})`;
      throw error;
     }
     appInstalledFor.add(job.id);
     if(notes[0]===CONTROL_UPDATED)notes[0]='Strata is updated.';
     notes.push('The app update is installed. Strata will restart.');
     if(sideFailures.length)notes.push(`Not everything was updated (${sideFailures.join('; ')}). Press Update again after the restart.`);
     return {summary:notes.filter(Boolean).join(' '),result:done};
    }
    try{rmSync(resumePath,{force:true});}catch{}
    lastRead=0;await refresh(true).catch(()=>{});
    if(savedResume&&unloaded){job.summary='Reloading your model…';emit();await reloadFromResumeSnapshot(savedResume);}
    if(!controlChanged&&!engineWaiting&&!verdict.available){
     return {summary:notes.filter(Boolean).join(' '),result:done};
    }
    /* Control was changed and the host already moved to it (switchControl above): there is nothing to restart, so the line that asks for a restart is not said (APP-QA 0.2.27). */
    const said=updateSummary(done)==='Everything is already up to date.'?notes.filter(Boolean).join(' '):(controlSwitched?updateSummary(done).replace(CONTROL_UPDATED,'Strata is updated.'):updateSummary(done));
    return {summary:said,result:{...done,reloadWindow:true}};
   }catch(error){
    if(!appInstalledFor.has(job.id)){
     try{rmSync(resumePath,{force:true});}catch{}
     if(unloaded&&savedResume)await reloadFromResumeSnapshot(savedResume).catch(()=>{});
    }
    throw error;
   }
  }
  const done=await control.update({engine:false,control:true,onEvent,signal:job.abort.signal});
  updateLog(`Control step finished: ${updateSummary(done)}`);
  /* The plain job (Terminal-style callers, older pages) used to leave the running host on the Control it started with: active.json named the new one, the page said
     "Strata is updated", and the old Control served every call until the app was restarted (APP-QA, 0.2.27: Settings > Update installed Control 0.1.74.4 while the host
     kept using 0.1.74.2). switchControl moves to the new one at once whenever nothing is running (it refuses itself while a model, a request or another job is). */
  const controlSwitched=(done.results??[]).some(x=>x.status==='updated')&&switchControl();
  const notes=[controlSwitched?'Strata is updated.':updateSummary(done)];
  if(appUpdater){
   job.summary='Looking for a new version of the app…';emit();
   let verdict;
   /* The app's own step (the shell's signed updater) comes AFTER Control's update, which already worked. Whatever happens in the app's check, Control's result stays what it was:
      the job stays done and its summary does not follow a success with a failure sentence (W-F1, 0.2.16 retest: "Strata is updated... The app updater is not ready yet." read as a
      failure after a success). "Not ready" (the window process has not handed over the shell's updater) and "did not work" (the feed could not be reached) go to the update log; the
      Settings recheck that follows every finished update then says "couldn't check for a new version of the app itself", raw text behind Details. Only when Control changed
      nothing is the app's side said in the summary, because then it is all the person asked for. Browser mode keeps its own plain sentence (it says what to do). */
   const controlChanged=(done.results??[]).some(x=>x.status==='updated');
   let checkProblem=null;
   try{verdict=await appUpdater.check();}
   catch(error){
    if(job.abort.signal.aborted)throw error;
    verdict={available:false};
    const unavailable=error?.code==='app-update-unavailable';
    checkProblem=unavailable?'the app updater is not available':'the check did not work';
    updateLog(`app check: ${checkProblem} (${String(error?.message??error).slice(0,300)})`);
    if(unavailable&&appUpdater.unavailable)notes.push(appUpdater.unavailable);
    else if(!controlChanged){notes.length=0;notes.push(unavailable?APP_UPDATER_NOT_READY:APP_CHECK_FAILED);}
   }
   if(!checkProblem)updateLog(`app check: ${verdict.available?`version ${verdict.version} is available`:'no newer app version'}`);
   if(verdict.available){if(instances.size){for(const id of [...instances.keys()])await unload(id,true);}job.appUpdateFrom=thisAppVersion();job.appUpdateTo=verdict.version??null;emit();updateLog(`app update to ${verdict.version??'?'} starting; the installer will end this app`);await appUpdater.install({signal:job.abort.signal,onProgress:p=>{if(p.total){job.summary=`Downloading the app update: ${Math.round(100*p.downloaded/p.total)}%`;job.result={install:{step:job.summary,download:{file:'Strata app',percent:Math.round(100*p.downloaded/p.total)}}};emit();}}});appInstalledFor.add(job.id);if(notes[0]===CONTROL_UPDATED)notes[0]='Strata is updated.';notes.push('The app update is installed. Strata will restart.');}
  }
  return {summary:notes.filter(Boolean).join(' '),result:done};
 }
 /* The engine update with a model loaded (strata update --stop-model --output jsonl). The `models` events say what Control is doing to the models; this turns them into the app's own
    state: the model leaves the list when it is stopped, and a model the app did not start is never stopped (the update is ended before anything is downloaded). */
 function updateGate(job){
  const mine=new Map([...instances.values()].filter(i=>i.profile).map(i=>[i.profile,i])),stopped=[],gate={refusal:null,event(e){
   if(e.event!=='models')return;
   const models=Array.isArray(e.models)?e.models:[],label=m=>mine.get(m.profile)?.label??m.name??'The model';
   if(e.phase==='consent'){
    const other=models.filter(m=>!mine.has(m.profile));
    if(other.length){gate.refusal='A model that was not started from this app is running, so nothing was changed. Stop it, then update the engine again.';gate.outside=other.map(label);job.abort.abort();return;}
    job.step='getting-ready';job.models=models.map(label);job.summary=`Getting the new engine ready. ${job.models.join(' and ')} keeps running until it is ready.`;
   }
   else if(e.phase==='stopping'){for(const m of models){const i=mine.get(m.profile);if(i)i.status='unloading';}job.step='stopping';job.models=models.map(label);job.summary=`Stopping ${job.models.join(' and ')}. Answers in progress finish first.`;}
   else if(e.phase==='stopped'){for(const m of models){const i=mine.get(m.profile);if(i&&instances.get(i.id)===i){observedInstances.get(i)?.capture.finish('stopped');stopQ36Watch(i.id);instances.delete(i.id);stopped.push(i);if(defaultId===i.id)defaultId=instances.keys().next().value??null;}}job.step='stopped';job.models=models.map(label);job.summary=`${job.models.join(' and ')} stopped. Updating the engine…`;}
   emit();
  },finish(updated){stoppedForUpdate=stopped.length?{updated,at:new Date().toISOString(),instances:stopped}:null;emit();}};
  return gate;
 }
 /* "Start again with the same settings": the stopped model's saved profile (the run file it was started with) is started again; the engine in use is whichever Control has primary now. */
 function restartProfile(old){
  const text=readFileSync(old.configPath,'utf8');
  return {text,config:checkedSettingsConfig(text)};
 }
 async function restartStopped(job){
  const offer=stoppedForUpdate;if(!offer?.instances?.length)throw new Error('There is no stopped model to start again.');
  // Recheck every saved profile against the new engine before consuming the offer.
  const admitted=new Map();
  for(const old of offer.instances){
   const profile=restartProfile(old);
   const policy=await inspectServing(old.model,profile.config);
   if(job.state!=='running'||stoppedForUpdate!==offer)return;
   if(policy.id==='q36')checkedCandidate(old.model,profile.config,{},policy);
   admitted.set(old,profile);
  }
  for(const [old,profile] of admitted)if(readFileSync(old.configPath,'utf8')!==profile.text)throw new Error('Model settings changed while checking the engine. Try again.');
  stoppedForUpdate=null;emit();
  const labels=[];
  for(const old of offer.instances){
   if(job.state!=='running')return;
   const instance={...old,status:'loading',phase:'loading',error:null,metrics:null,loadedAt:new Date().toISOString()};
   let capture=null;
   instances.set(instance.id,instance);if(!defaultId||!instances.has(defaultId))defaultId=instance.id;job.summary=`Starting ${instance.label}. Loading can take a few minutes.`;emit();
   await autoDrafterFor(job,instance.model,`Starting ${instance.label}. Loading can take a few minutes.`);
   let wait=960;try{const {config,entry}=record(instance.model);wait=startWaitFor(config,entry,instance.model);}catch{/* the usual wait */}
   try{
    const {config}=admitted.get(old);
    if(observedInstances.has(old)||observationEnabled()){
     const selected=await control.engine().catch(()=>null);
     const engine=selected?.usable?selected.engine:null;
     capture=beginObservation(instance,job,config,{executable:engine?.exe,version:engine?.version});
    }
    if(job.state!=='running'){capture?.finish('cancelled');instances.delete(instance.id);return;}
    await control.start(instance.profile,{waitSeconds:wait,...(instance.arch===LING32_ARCH?{drainSeconds:LING32_DRAIN_S}:instance.arch===NEMOCHONK_ARCH?{drainSeconds:NEMOCHONK_DRAIN_S}:instance.arch===QWEN4_ARCH?{drainSeconds:QWEN4_DRAIN_S}:{})});
    const deadline=Date.now()+300000;let ready=false;
    while(!ready&&Date.now()<deadline&&job.state==='running'){try{const response=await fetcher(`http://127.0.0.1:${instance.port}/health`,{headers:{authorization:`Bearer ${instance.key}`},signal:AbortSignal.timeout(2000)});ready=response.ok;}catch{/* not yet */}if(!ready)await new Promise(resolve=>setTimeout(resolve,1200));}
    if(job.state!=='running'){capture?.finish('cancelled');await unload(instance.id,true);return;}
    if(!ready)throw new Error('Loading took more than five minutes. Check the engine log and free memory.');
    await noteContext(job,instance,instance.key);
    instance.status='ready';instance.phase='idle';
    if(capture)await noteDrafting(job,instance,instance.key);
    if(job.state!=='running'){capture?.finish('cancelled');await unload(instance.id,true);return;}
    ensurePoll();emit();labels.push(instance.label);
   }catch(error){
    capture?.failure(error,job.state==='running'?'error':'cancelled');
    await control.stop(instance.profile).catch(()=>{});
    instance.status='error';instance.error=humanStartError(error);emit();throw new Error(`${instance.label} did not start again. ${instance.error}`);
   }
  }
  return {summary:`${labels.join(' and ')} ${labels.length>1?'are':'is'} running again with the same settings.`};
 }
 function dismissRestart(){stoppedForUpdate=null;emit();return state();}
 function updateSummary(done){const isEngine=c=>c==='engine'||(typeof c==='string'&&c.startsWith('strata-')&&c!=='strata-control');const r=[...new Set((done.results??[]).filter(x=>x.status==='updated').map(x=>x.shape&&x.note?x.note:isEngine(x.component)?'The engine is updated and ready.':CONTROL_UPDATED))];return r.length?r.join(' '):'Everything is already up to date.';}
 function execute(cmd,args,cwd){return new Promise((resolve,reject)=>{let output='';const process=spawnProcess(cmd,args,{cwd,stdio:['ignore','pipe','pipe']});process.stdout.on('data',c=>{output+=c;if(output.length>100000)process.kill();});process.stderr.on('data',c=>append('update',c.toString()));process.on('error',reject);process.on('exit',code=>code===0?resolve(output):reject(new Error('Git could not update this installation. Open diagnostics.')));});}
 /* The run config as it is on disk now (the load wrote its Drafting choice there, prepareDrafter / rememberSetting, after this load read the file): the write at ready starts from it, so a chosen Off, MTP or DFlash2 is kept for the next start (0.2.15 release test T6-app). */
 function policyFor(model,config){
  const family=snapshot.catalog?.families?.find(f=>f.sizes?.some(s=>s.id===model))?.family;
  return nativeServingPolicy(config,family);
 }
 /* Every write of a model's run config keeps the person's options: those they wrote into "args" or "user_args" since the file was last written are read from the file itself, go over what the caller built, and "args_written" is refreshed. */
 /* The config exactly as given (writeModelConfig keeps the options of the file on disk that `next` no longer has, which a removed option must not do). */
 function writeConfigExact(path,next){copyFileSync(path,path+'.bak');chmodSync(path+'.bak',0o600);const temp=path+'.ui-tmp';writeFileSync(temp,JSON.stringify(next,null,2)+'\n',{mode:0o600});renameSync(temp,path);}
 function writeModelConfig(path,next){const mine=mergeUserArgs(captureUserArgs(readJson(path)),next[USER_KEY]??[]);next=stampedUserArgs(next,mine);copyFileSync(path,path+'.bak');chmodSync(path+'.bak',0o600);const temp=path+'.ui-tmp';writeFileSync(temp,JSON.stringify(next,null,2)+'\n',{mode:0o600});renameSync(temp,path);}
 async function tune(job,args){
  await refresh(true);if(job.state!=='running')return;
  const chosen=record(args.model);
  if(!await admitTune(job,args,chosen))return;
  /* The resource preference writes the Qwen engine's options (--pool-workers, --vram-reserve-mib); a DeepSeek settings file (no longer run) is left as it is. */
  const resourceFor=config=>resourceSettings(config,snapshot.hardware,args.profile,modelArena(args.model));
  resourceFor(chosen.config);
  if(!chosen.entry.ready)throw new Error('Prepare the model before tuning.');
  if(externalRunning().length)throw new Error('Stop the native server outside this UI before tuning.');
  if(busy(requests().filter(r=>instances.has(r.instanceId))))throw new Error('Finish requests before tuning.');
  for(const id of [...instances.keys()])await unload(id);
  if(job.state!=='running')return;
  const initialValues=resourceFor(chosen.config);writeModelConfig(chosen.path,{...chosen.config,...initialValues,ui_resource_profile:args.profile});
  if(args.calibrate!==false&&state().capabilities.calibration){job.summary='Measuring the best engine settings for this computer…';emit();await program(job,args);}
  if(job.state!=='running')return;
  const current=record(args.model),values=resourceFor(current.config);
  const next={...current.config,...values,ui_resource_profile:args.profile};
  writeModelConfig(current.path,next);
  job.summary='Applying your resource preference and loading the model…';emit();
  const loaded=await loadEngine(job,{model:args.model,multiple:false,vision:(isNativeStrata(current.config)||current.config.vision)?args.vision:'no',...(args.visionUnavailable===true?{visionUnavailable:true}:{})});
  if(job.state!=='running'||!loaded?.instanceId)return;
  job.summary='Checking your model’s speed…';emit();
  const measured=await benchmark(job,{instanceId:loaded.instanceId});
  return {...loaded,...measured,summary:'Your model is tuned and ready.',profile:args.profile};
 }
 /* What the tuner measures is what a load would start: the saved model config with the user's choices and the resource profile. */
 function tuneConfig(args){const {config,entry}=record(args.model);if(!entry.ready)throw new Error('Prepare the model before tuning it.');const {cfg}=buildConfig({model:args.model,vision:args.vision,resourceProfile:args.resourceProfile,gpus:args.gpus,values:args.values},config);return cfg;}
 async function tuneStatus(args){await refresh();return withTuneConfig(directory,tuneConfig(args),path=>autotuner.status(path));}
 async function tuneEffective(args){await refresh();return withTuneConfig(directory,tuneConfig(args),path=>autotuner.effective(path));}
 async function tuneOff(args){await refresh();return withTuneConfig(directory,tuneConfig(args),path=>autotuner.off(path));}
 async function autotune(job,args){
  await refresh(true);if(job.state!=='running')return;
  if(packaged){const engine=await control.engine();if(!engine.usable)throw new Error(ENGINE_NOT_RECOGNISED+(engine.notice?` ${engine.notice}`:''));}
  const policy=await admitTune(job,args);if(!policy)return;
  const cfg=tuneConfig(args);
  if(policy.id==='q36')projectQ36Launch(cfg,policy,false);
  if(externalRunning().length)throw new Error('Stop the native server running outside this UI before tuning.');
  if(busy(requests().filter(r=>instances.has(r.instanceId))))throw new Error('Finish requests before tuning.');
  await autoDrafterFor(job,args.model,'Finding the fastest settings for your PC…');if(job.state!=='running')return;
  for(const id of [...instances.keys()])await unload(id);
  if(job.state!=='running')return;
  job.summary='Finding the fastest settings for your PC…';emit();
  const room=args.resourceProfile==='work';
  return withTuneConfig(directory,cfg,path=>autotuner.start(job,job.kind==='recheck'?'recheck':'tune',{configPath:path,presetId:args.presetId,mode:args.mode,use:args.use,goal:room?'room':'speed',leaveRam:room?20:0,allowSmallDifferences:args.allowSmallDifferences===true,name:args.name},{onProgress:p=>{job.summary=p.text??job.summary;emit();}}));
 }
 /* A request that comes right after a host restart (the first read of the installation, started at the host's start, has not finished) used to be refused with "Connect the native Strata installation first" (rc0235 QA):
    waits for the connection (the read already running, or one started now) for at most connectWaitMs, then goes on; only if the installation is still not connected is it refused, with the same words. An answer that is already
    there (a connected installation, an operation that needs none, an unsupported word) is given at once, as before. */
 const OPERATION_KINDS=['install','load','pictures','benchmark','tune','autotune','recheck','calibrate','update-engine','update-strata','rollback','install-engine-file','remove','reset','update-model','drafter','drafter-decline','restart-models'];
 async function waitForConnection(){
  let timer;const limit=new Promise(resolve=>{timer=setTimeout(resolve,connectWaitMs);timer.unref?.();});
  try{await Promise.race([refresh(false).catch(()=>{}),limit]);}finally{clearTimeout(timer);}
 }
 function operation(kind,args={}){
  if(snapshot.available||closing||!OPERATION_KINDS.includes(kind)||(packaged&&(COMPONENT_KINDS.includes(kind)||kind==='restart-models')))return operationNow(kind,args);
  return waitForConnection().then(()=>operationNow(kind,args));
 }
 function operationNow(kind,args={}){if(!OPERATION_KINDS.includes(kind))throw new Error('Choose a supported native operation.');if(kind==='restart-models'&&!packaged)throw new Error('Choose a supported native operation.');if(!snapshot.available&&!(packaged&&(COMPONENT_KINDS.includes(kind)||kind==='restart-models')))throw new Error(snapshot.error??'Connect the native Strata installation first.');
  if(kind==='load'&&!safeId(args.model))throw new Error('Choose an installed model.');
  // Validate the same bytes we will launch, before creating a job or stopping the running model.
  if(kind==='restart-models')for(const old of stoppedForUpdate?.instances??[]){
   const {config}=restartProfile(old);
   checkRequest(old.model,{},config);
  }
  if(kind==='install')checkPreparedKv(args);
  let captured=null;
  if(['load','tune','autotune','recheck','calibrate'].includes(kind)&&snapshot.installed?.models?.some(m=>m.model===args.model)){
   if(kind==='load'){
    const {path}=recordFile(args.model);
    captured={path,config:checkedSettingsConfig(readFileSync(path,'utf8'))};
    /* A context this model cannot take is refused before a job starts; a saved SC117 context is used when this Load names none. */
    sc117RunContext(args.model,policyFor(args.model,captured.config).runtimeArch,args.context);
    if(args.context===undefined){
     const context=sc117RunContext(args.model,policyFor(args.model,captured.config).runtimeArch,sc117Contexts[args.model]);
     if(context!==undefined)args={...args,context};
    }
   }
   if(captured&&args.kv!==undefined){
    const policy=policyFor(args.model,captured.config);
    if(policy.id==='q38')applyOrdinaryKv(captured.config,args.kv,policy);
   }
   checkRequest(args.model,args.values,captured?.config);
   if(captured)requireRuntime(captured.config,captured.path,recordFile(args.model).entry);
  }
  if(kind==='install'||kind==='load'){const refusal=engineRefusal(snapshot.catalog,args.model,snapshot.engineInfo);if(refusal)throw new Error(refusal);}return begin(kind,job=>kind==='install'?install(job,args):kind==='load'?loadEngine(job,args,captured).catch(async error=>{await dropFailedInstances().catch(()=>{});emit();throw error;}):kind==='pictures'?picturesOnly(job,args):kind==='benchmark'?benchmark(job,args):kind==='tune'?tune(job,args):kind==='autotune'||kind==='recheck'?autotune(job,args):kind==='remove'?removeModel(job,args):kind==='reset'?resetModel(job,args):kind==='update-model'?updateModelFile(job,args):kind==='drafter'?drafterDownload(job,args):kind==='drafter-decline'?declineDrafter(job,args):kind==='restart-models'?restartStopped(job):program(job,args),{guided:args.guided===true,model:args.model,...(args.family?{family:args.family}:{})});}
 /* ---- The models folder card (0.2.2): what a picked folder means, and the three choices. The copying is Control's (strata models move). ---- */
 const currentModelsFolder=()=>preferences.downloadDirectory??(modelsDirectory?modelsDirectory():snapshot.installed?.data_folder)??null;
 const moveFile=()=>join(directory,'models-move.cancel');
 const folderWords=error=>({message:error.message,details:error.details||''});
 /** A picked folder as the data folder: a whole drive (D:\) becomes D:\Strata, and the person is told (the models then live in D:\Strata\Models). */
 function pickedModelsFolder(input){
  if(typeof input!=='string'||!input.trim()||/[\r\n\0]/.test(input))throw new Error('Choose a models folder.');
  const picked=resolve(input.trim()),target=dataFolderFromPick(picked);
  return {picked,folder:target.path,wholeDrive:!!target.note,shown:target.note?join(target.path,'Models'):target.path};
 }
 async function planModelsFolder(input){
  if(!packaged)throw new Error('Changing the models folder is part of the Strata app.');
  const now=currentModelsFolder();if(!now)throw new Error('Strata is still reading your models folder. Try again in a moment.');
  const pick=pickedModelsFolder(input),plan=await control.planModelsMove(now,pick.folder);
  return {...plan,...pick,current:now,running:instances.size,busy:[...jobs.values()].some(j=>j.state==='running')};
 }
 /* "Start empty": the old models are no longer listed. Their run configs are moved (not deleted) into old-models beside the others; the model files are not touched. */
 function setAsideConfigs(old){
  const folder=repo(),kept=join(folder,'old-models'),aside=[];
  const under=value=>typeof value==='string'&&[ 'models','packs','mtp' ].some(item=>{const base=join(old,item).toLowerCase();const v=value.toLowerCase();return v===base||v.startsWith(base+sep)||v.startsWith(base+'/');});
  const scan=value=>Array.isArray(value)?value.some(scan):value&&typeof value==='object'?Object.values(value).some(scan):under(value);
  for(const name of readdirSync(folder)){
   if(!/^strata-[a-z0-9_.-]+\.json$/i.test(name)||name.endsWith('.shared-settings.json'))continue;
   if(!scan(readJson(join(folder,name))))continue;
   mkdirSync(kept,{recursive:true});renameSync(join(folder,name),join(kept,name));aside.push(name);
  }
  return aside;
 }
 async function startModelsFolder({folder:input,choice,stopRunning=false}){
  if(!packaged)throw new Error('Changing the models folder is part of the Strata app.');
  if(!['move','keep','empty'].includes(choice))throw new Error('Choose what to do with your models.');
  if([...jobs.values()].some(j=>j.state==='running'))throw new Error('Finish or stop the download to change the folder.');
  const plan=await planModelsFolder(input);
  if(plan.issue)throw Object.assign(new Error(plan.issue.message),{details:plan.issue.details,code:plan.issue.code});
  if(!plan.choices[choice].possible)throw Object.assign(new Error(plan.choices[choice].reason||'That choice is not possible here.'),{code:'not_possible'});
  if(instances.size){
   if(!stopRunning)throw Object.assign(new Error('A model is running. Stop it first, then change the folder.'),{code:'running'});
   for(const id of [...instances.keys()])await unload(id);
  }
  const old=plan.current,target=plan.folder;
  if(choice!=='move'){
   makeFolder(target);
   const aside=choice==='empty'?setAsideConfigs(old):[];
   setDownloadDirectory(target);lastRead=0;await refresh(true);
   return {done:true,choice,folder:target,oldFolder:old,setAside:aside};
  }
  return runModelsMove(old,target,(from,to,options)=>control.moveModels(from,to,options));
 }
 /* The move as a job (the progress dialog reads it). `run` is moveModels for a new move, resumeModelsMove for "Finish it". */
 function runModelsMove(old,target,run){
  rmSync(moveFile(),{force:true});
  return begin('models-move',async job=>{
   job.cancelFile=moveFile();job.summary='Starting…';
   try{
    const result=await run(old,target,{installDir:repo(),cancelFile:moveFile(),onEvent:event=>{
     if(event.event!=='progress')return;
     job.progress={done:event.done,total:event.total,file:event.file,group:event.group,index:event.index,count:event.count,secondsLeft:event.seconds_left||0,sameDrive:!!event.same_drive};
     job.summary=`${Math.round(event.done/1e8)/10} of ${Math.round(event.total/1e8)/10} GB`;emit();}});
    const finished={done:!!result.done,stopped:!!result.stopped,moved:result.moved??[],remaining:result.remaining??[],bytes:result.bytes_moved??0,total:result.total_bytes??0,from:old,to:target,files:result.files_moved??0,sameDrive:!!result.same_drive};
    /* Only a whole move changes the folder the app uses: a stopped move leaves it where it was, and every model works where it is. */
    if(result.done){setDownloadDirectory(target,{insideJob:true});finished.folder=target;}
    job.progress=null;
    return {summary:result.done?'Your models are moved.':'Moving stopped. Nothing was lost.',...finished};
   }catch(error){
    const left=error.output;
    job.result={failed:true,code:error.code,moved:left?.moved??[],remaining:left?.remaining??[],bytes:left?.bytes_moved??0,total:left?.total_bytes??0,from:old,to:target};
    job.progress=null;
    throw error;
   }finally{rmSync(moveFile(),{force:true});}
  },{family:undefined});
 }
 /* "A move was interrupted. Finish it or leave it": the next start finds the unfinished move (Control keeps a note in the models folder in use). */
 async function interruptedMove(){
  if(!packaged)return null;
  const now=currentModelsFolder();if(!now)return null;
  if([...jobs.values()].some(j=>j.kind==='models-move'&&j.state==='running'))return null;
  try{return await control.interruptedModelsMove(now);}catch{return null;}
 }
 async function finishInterruptedMove({stopRunning=false}={}){
  const st=await interruptedMove();if(!st)throw new Error('No move was interrupted.');
  if([...jobs.values()].some(j=>j.state==='running'))throw new Error('Finish or stop the download to change the folder.');
  if(instances.size){
   if(!stopRunning)throw Object.assign(new Error('A model is running. Stop it first, then change the folder.'),{code:'running'});
   for(const id of [...instances.keys()])await unload(id);
  }
  return runModelsMove(st.from,st.to,(from,to,options)=>control.resumeModelsMove(from,options));
 }
 async function leaveInterruptedMove(){
  const st=await interruptedMove();if(!st)throw new Error('No move was interrupted.');
  if([...jobs.values()].some(j=>j.state==='running'))throw new Error('Finish or stop the download to change the folder.');
  const result=await control.leaveModelsMove(st.from,{installDir:repo()});
  invalidateDiskSpace();lastRead=0;await refresh(true);
  return {done:true,folder:st.from,partial:st.to,removed:result.removed??0,restored:result.restored??0};
 }
 async function cancel(id){const job=jobs.get(id);if(!job||job.state!=='running')throw new Error('This operation is no longer running.');if(job.refreshAbort&&!job.refreshAbort.signal.aborted){job.refreshAbort.abort();job.summary='Skipping the draft layer update…';emit();return state();}   /* the first Stop while the draft layer is being updated skips only that update: the model loads with the earlier one */job.engineAbort?.abort();/* (a load's drafter download too, not only an install's engine download) */if(job.kind==='install'&&job.abort){job.abort.abort();/* the move to the main engine (moveToMain): Control's own program ends, the run config is as it was */}else if(job.kind==='install'){job.state='cancelling';emit();try{await tool('strata_install',{cancel:true});}catch(error){job.state='failed';job.summary=error.message;emit();throw error;}}else if(job.kind==='models-move'){/* a safe stop: the copy in flight is dropped, files already moved stay */try{writeFileSync(job.cancelFile,'stop');}catch{/* the run ends anyway */}job.summary='Stopping…';emit();return state();}else if(job.abort)job.abort.abort();else if(job.process){if(!['tune','calibrate','autotune','recheck'].includes(job.kind))throw new Error('File updates cannot be cancelled safely while files are being replaced.');job.state='cancelled';await stopProcess(job.process);}job.state='cancelled';for(const row of observations.values())if(row.job===id)row.capture.finish('cancelled');job.summary=job.kind==='install'?'Stopped. Completed downloads are kept.':'Stopped.';emit();return state();}
 /* A call to the installer made while the connection is being closed: it may start the installer again (connect() refuses once closing is set). */
 async function quitCall(name,args,timeout){if(!child||!definitions.length){if(connecting)await connecting;else await startClient();}const result=await send('tools/call',{name,arguments:args},timeout);let value=result.structuredContent;if(!value){const text=result.content?.find(c=>c.type==='text')?.text;try{value=JSON.parse(text);}catch{value={summary:text};}}return value??{};}
 /* Quitting while "Prepare and load" runs: the installer's job (setup and the model packer under it) is stopped, and the stop is checked. Three things made it miss before: a start
    still on its way (the installer launches the job when it gets its lock, after a cancel that found nothing to stop), no connection to the installer at that moment (the cancel was
    skipped), and a cancel whose answer was never looked at. The packer's half-written files stay on disk and the next preparation resumes them (tools/iq_pack.py). */
 async function stopInstallForQuit(){
  const starting=installStart;
  if(starting)await Promise.race([starting.catch(()=>{}),new Promise(resolve=>{const t=setTimeout(resolve,20000);t.unref?.();})]);
  for(let attempt=1;attempt<=3;attempt++){
   try{await quitCall('strata_install',{cancel:true},15000);}catch(error){updateLog(`quit: stopping the model preparation did not answer (${String(error?.message??error).slice(0,200)})`);}
   try{const answer=await quitCall('strata_install',{},10000);if(!answer.install?.running){if(attempt>1)updateLog('quit: the model preparation is stopped');return true;}}catch{/* not confirmed: ask again */}
  }
  updateLog('quit: the model preparation could not be confirmed stopped; it continues in the background and can be stopped from Settings');
  return false;
 }
 async function close(){closing=true;clearInterval(timer);timer=null;clearMcpIdle();
  for(const id of q36Watches.keys())stopQ36Watch(id);
  /* What a job started with a signal ends first. The drafter and the picture reader are fetched (and packed, for minutes) by a Control program under the job's engineAbort / abort: only job.abort was
     aborted here, so a quit during "Prepare and load" at that step left the drafter download running and writing (0.2.16 retest, p1004: the disk fell to 13 GB free after the app had stopped). */
  for(const job of jobs.values()){job.abort?.abort();job.engineAbort?.abort();}
  const installing=packaged&&(installStart||[...jobs.values()].some(j=>j.kind==='install'&&j.state==='running'));if(installing)await stopInstallForQuit();const operations=[];for(const job of jobs.values()){job.abort?.abort();if(job.process)operations.push(stopProcess(job.process));if(job.state==='running'&&!(job.kind==='update-strata'&&typeof job.appUpdateFrom==='string'))job.state='cancelled';}/* (an app update ends the app on purpose: its job stays running, so the next start can say it finished) */await Promise.all(operations);await Promise.all([...instances.keys()].map(id=>unload(id,true).catch(()=>{})));
  /* Whatever Control program of this host is still running now (a fetch nobody holds a signal for) ends with the app. */
  if(typeof control?.killChildren==='function')await control.killChildren().catch(()=>{});
  jobStore.close();disconnect();}
 // Remove nonserializable process references from public jobs.
 const publicState=()=>{const value=state();value.jobs=value.jobs.map(({process,engineAbort,rawResult,...job})=>job);return value;};
 /* Remember a context chosen for an installed SC117 model across Host restarts (run-only: the model's run config is not rewritten). */
 function saveSc117Context({model,context}){
  const {config}=record(model);
  const chosen=sc117RunContext(model,policyFor(model,config).runtimeArch,context);
  if(chosen===undefined)throw new Error('Choose a conversation context for an installed SC117 model.');
  if(sc117Contexts[model]===chosen)return publicState();
  const next={...sc117Contexts,[model]:chosen};
  const temporary=sc117ContextsPath+'.tmp';
  writeFileSync(temporary,JSON.stringify(next,null,2)+'\n',{mode:0o600});
  renameSync(temporary,sc117ContextsPath);
  sc117Contexts=next;
  emit();
  return publicState();
 }
 async function localPreview(path){if(!packaged)throw new Error('Checking local model files is part of the Strata app.');if(typeof path!=='string'||!path.trim()||[...path].some(c=>c.charCodeAt(0)<32))throw new Error('Choose a folder.');return control.importPlan(path.trim());}
 function hakuaMemoryTarget(instanceId){
  if(!hakuaChatbot)throw new Error('Hakua memory chat is off.');
  const instance=resolveInstance(instanceId??defaultId);
  if(instance.status!=='ready')throw new Error('The native model is no longer ready.');
  const access=desktopMemoryAccess.get(instance);
  if(!access)return null; // Explicit operator profiles stay on their existing native page.
  const port=Number(instance.port);
  if(!Number.isInteger(port)||port<1024||port>65535)throw new Error('This model has no valid local port.');
  return {...access,instanceId:instance.id,port,model:instance.apiModelId};
 }
 /** Opt-in Hakua memory chat: app mode is only for an exact desktop-managed load. */
 function openHakuaChat(args={},opener=openLoopbackUrl){
  if(!hakuaChatbot)throw new Error('Hakua memory chat is off. Set STRATA_HAKUA_CHATBOT=1 to show it.');
  const instance=resolveInstance(args.instanceId??defaultId);
  if(instance.status!=='ready')throw new Error('Load a model first. Hakua memory chat needs a ready native instance.');
  const port=Number(instance.port);
  if(!Number.isInteger(port)||port<1024||port>65535)throw new Error('This model has no valid local port.');
  const access=desktopMemoryAccess.get(instance);
  if(args.mode==='app'&&access)return {...access,instanceId:instance.id,localMemory:true,transport:'native'};
  // Keys stay out of the URL and command line; the person authenticates in the memory-chat page.
  const opened=opener(`http://127.0.0.1:${port}/`);
  return {...opened,...(access?{profileKey:access.profileKey,profileRoot:access.profileRoot}:{})};
 }
  return {state:publicState,saveSc117Context,runObservations,forgetServed,hakuaMemoryTarget,openHakuaChat,downloadSource,saveDownloadSource,hasPendingResume:()=>existsSync(resumePath),writeUpdateResume,ramReserve,saveRamReserve,modelPort,saveModelPort,promptCacheSpread,savePromptCacheSpread,autoLoad,saveAutoLoad,settingsHints,tuneStatus,tuneEffective,tuneOff,tunePresets:{list:()=>autotuner.list(),action:(kind,id,extra)=>autotuner.action(kind,id,extra),undoFor:async args=>withTuneConfig(directory,tuneConfig(args),path=>autotuner.undoFor(path))},refresh,localPreview,configure,setDownloadDirectory,planModelsFolder,startModelsFolder,interruptedMove,finishInterruptedMove,leaveInterruptedMove,plan,settings,settingsKv,save,saveChecked,settingsFile,openSettingsFile,operation,resetPlan,dismissRestart,cancel,unload,resolveInstance,poll,hasPollTimer:()=>timer!==null,hasMcpClient:()=>child!==null,logs:()=>logs.slice(),benchmarkReport:()=>readJson(join(directory,'native-benchmark.json'),null),setDefault(id){defaultId=resolveInstance(id).id;emit();return publicState();},hasLive:()=>[...instances.values()].some(i=>i.status==='ready'),hasActiveWork:()=>[...instances.values()].some(i=>i.status==='loading'||(i.status==='ready'&&i.phase&&i.phase!=='idle'&&i.phase!=='unavailable'))||busy(requests().filter(r=>instances.has(r.instanceId))),readyInstances:()=>[...instances.values()].filter(i=>i.status==='ready'),defaultInstanceId:()=>defaultId,close};
}

/* A DeepSeek config on AMD written by setup 0.2.8 or earlier names ONE card and marks it "asked", though setup picked it itself (strata_control/gpu_pick.py): it must not stop the app's recommended cards from applying. A card setup named for itself is the first of the usable cards, largest memory first; another card number was the person's. Roles and a "gpus_by" marker are always honoured. */
export function setupPickedOneCard(config,hardware){
 if(!config||config.arch!=='deepseek41'||config.backend!=='hip'||config.gpus_by||config.gpu_roles||!config.gpus_asked)return false;
 const one=Array.isArray(config.gpu)?(config.gpu.length===1?config.gpu[0]:null):config.gpu;if(!Number.isInteger(Number(one))||one===null||one==='')return false;
 const cards=(hardware?.gpus??[]).filter(g=>(g.vendor==='amd')&&g.usable!==false),shares=g=>!!(g.uma||g.integrated||g.unified_gb),vram=g=>Number(g.vram_gb)||0;
 const real=cards.some(g=>!shares(g)&&vram(g)>=4),keep=cards.filter(g=>!(shares(g)&&real)&&vram(g)>=8);
 if(process.platform==='win32'||keep.length<2)return false;
 const first=[...keep].sort((a,b)=>Math.round(vram(b))-Math.round(vram(a))||a.index-b.index)[0];
 return Number(one)===first.index;
}
