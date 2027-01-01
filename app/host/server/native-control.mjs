import { inspectConversationCache } from './conversation-cache.mjs';
import { saveRecoverySet } from './update-review.mjs';
import { launchRecord, unchanged, checkRevision } from './local-readiness.mjs';
import { engineCards, gpuIdentityMatches, legacyIndexes, vendorName } from './model-devices.mjs';
import { backendReason, GPU_REQUIRED } from './model-support.mjs';
import { sameInstances, instancesChanged } from './storage-check.mjs';
/** Native Strata control plane. All user actions are explicit; opening the UI only reads state. */
import {missingFilesError,missingNames} from './missing-files.mjs';
import { createJobStore } from './native-job-store.mjs';
import { HY4_ARCH, HY4_GGUF_ARCH, isHy4, isHy4Family, isHy4Gguf, isHy4GgufModel, hy4VisionShard, hy4VisionMode, withoutHy4Vision, withoutHy4GgufDrafting } from './hy4.mjs';
import { isInkling, isInklingFamily, inklingVisionShard, withoutInklingVision } from './inkling.mjs';
import { ling32ReserveArgs, isLing32, isLing32Family, ling32VisionShard, LING32_ARCH, LING32_MTP_KEY, LING32_MTP_FILE, LING32_MTP_MODE_KEY, ling32MtpChoice, ling32MtpPatch, ling32SkipChoice, ling32WithSkip, withoutLing32Skip, LING32_SKIP_FLAG, LING32_SKIP_MEDIUM, LING32_SKIP_CHOICES, LING32_READY_S, LING32_DRAIN_S } from './ling32.mjs';
import { nemochonkParallelFor, nemochonkRamKeepGib, nemochonkVramReserveMib, nemochonkOwnRamKeep, nemochonkVisionSync, nemochonkNormalized, nemochonkPictureArgs, nemochonkVisionDevice, nemochonkDraftingOn, nemochonkVisionPatch, nemochonkPicturesCard, isNemochonk, isNemochonkFamily, nemochonkMtpChoice, nemochonkMtpPatch, nemochonkVisionShard, NEMOCHONK_ARCH, NEMOCHONK_DMTP5_KEY, NEMOCHONK_DMTP5_FILE, NEMOCHONK_READY_S, NEMOCHONK_DRAIN_S, nemochonkEffortChoice, nemochonkEffortPatch } from './nemochonk.mjs';
import { isGlimmer, GLIMMER_ARCH, GLIMMER_DRAFT_KEY, GLIMMER_DFLASH_FILE, GLIMMER_VISION_KEY, GLIMMER_VISION_DEVICE_KEY, glimmerVisionDevice, glimmerPicturesCard, glimmerVisionPatch, glimmerPictureArgs, glimmerMtpChoice, glimmerMtpPatch, glimmerEffortChoice, glimmerEffortPatch } from './glimmer.mjs';
import { isDsv41, DSV41_ARCH, DSV41_DSPARK_KEY, DSV41_DSPARK_FILE, DSV41_VISION_KEY, DSV41_VISION_DEVICE_KEY, dsv41VisionDevice, dsv41PicturesCard, dsv41VisionPatch, dsv41PictureArgs, dsv41MtpChoice, dsv41MtpPatch, dsv41EffortChoice, dsv41EffortPatch } from './dsv41.mjs';
import { isQwen4, isQwen4Family, QWEN4_ARCH, QWEN4_MTP_KEY, QWEN4_MTP_FILE, QWEN4_MTP_MODE_KEY, qwen4MtpChoice, qwen4MtpPatch, qwen4EffortChoice, qwen4EffortPatch, qwen4LoopChoice, qwen4LoopPath, qwen4WithLoop, qwen4WithoutStaleLoop, QWEN4_LOOP_CHOICES, qwen4LoopReadyFor, qwen4ParallelFor, qwen4RunsOnMainEngine, qwen4ParallelPlan, qwen4MtpReadyFor, qwen4VisionReadyFor, withoutQwen4Vision, QWEN4_LOOP_MISSING, QWEN4_READY_S, QWEN4_DRAIN_S, qwen4RamReserveArgs, qwen4VramReserveArgs } from './qwen4.mjs';
import { applyHyDraft, companionList, draftList, hyDraftList, normalizeHyDraft, offerDeclined } from './drafter-options.mjs';
import { companionEngine, companionFamily, companionPicturePatch, applyCompanionOptions } from './native-companions.mjs';
import { GLIMMER_KV_FORMATS } from './glimmer.mjs';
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
import { expertCatalogFor } from './expert-catalog.mjs';
import { validModelPort } from './ports.mjs';
import { resourceSettings, saferStart, reserveChoice, validRamReserve, withRamReserve, launchBudgetArgs, engineVersionOfExe } from './native-resources.mjs';
import { IN_USE, replaceFile, retryLocked } from './atomic-file.mjs';
import { USER_KEY, capture as captureUserArgs, flagValue, merge as mergeUserArgs, setFlag as setUserFlag, stamped as stampedUserArgs } from './native-user-args.mjs';
import { resolvePython, venvPython } from './python-resolver.mjs';
import os from 'node:os';
import { markPictures, runtimeVision, qwen4ReadsWithASection } from './native-vision.mjs';
import { componentsDirectory, installerEnvironment, controlEnvironment, sourceServerEnvironment, UPDATE_LOCK_HELD } from './control-runtime.mjs';
import { createEngineStep } from './engine-step.mjs';
import { inspectLocalFiles, reviewLocalFiles, verifyLocalFiles, relinkLocalFiles, rememberLocalFiles } from './local-model-files.mjs';
import { installReview, checkInstallConsent } from './install-review.mjs';
import { dataFolderFromPick, isDriveRoot, makeFolder, rememberDataFolder, syncDataFolder, terminalSettingsFile } from './model-folder.mjs';
import { createAutoTune, withTuneConfig } from './native-autotune.mjs';
import { plainError, formatUpdatePhase, resolveUpdatePercent, PHASE_TEXT, UPDATE_WAITING_FOR_LOCK, APP_UPDATER_NOT_READY, APP_CHECK_FAILED, CONTROL_UPDATED, CONTROL_UPDATED_DOWNLOADING_ENGINE, CONTROL_UPDATED_ENGINE_PENDING, CONTROL_AND_ENGINE_UPDATED, partialEngineUpdateError } from './update-messages.mjs';
import { runFourStageBenchmark, normalizeBenchmarkReport } from './benchmark.mjs';
import { cachedHardware, detect as detectHostHardware } from './hardware.mjs';
import { checkAndParseRunConfig, checkRunConfig, describeIssues } from './run-config-check.mjs';
import { openTextFile } from './open-text-file.mjs';
import { customLabel } from './local-models.mjs';
import { notFinishedText, readShellFailure, removeShellFailure } from './app-update-failure.mjs';
import { markEngine, engineRefusal } from './engine-version.mjs';
import { friendlyModelName } from './model-names.mjs';
import { parseSaved as parseRoles, mirror as mirrorRoles } from './gpu-roles.mjs';
import { slotCacheMib } from './slot-cache-policy.mjs';
import { reasoningMetadataFromModelList } from './native-models.mjs';
import { announcedContext, effectiveContext, announcedContextNote } from './announced-context.mjs';
import { dropOrphanedRunConfig, isMissingDriveError, readContextFromConfig, validContextTokens, withContext, withKv, withLowRam } from './native-context.mjs';

const ROOT=resolve(dirname(fileURLToPath(import.meta.url)),'..');
const NVLINK_PEER_ENV={
 STRATA_PEER_HOT:'0.50',
 STRATA_PEER_HOT_AT:'10240',
 STRATA_PEER_AUTONOMOUS:'1',
 STRATA_PEER_NVLINK:'1',
 STRATA_ZERO_COPY_COMBINE:'1',
 STRATA_PEER_HEAD_SPLIT:'1',
 STRATA_PEER_TP:'1',
 STRATA_PF_PEER_FUSED:'1',
 STRATA_PEER_FAST_MOE:'1',
 STRATA_PEER_NVLINK_PTX:'1',
 STRATA_PEER_TP_OUT:'1',
 STRATA_PLE_VRAM:'1',
 STRATA_PF_PEER_TP:'1',
 STRATA_PF_PEER_ATTN:'1',
 STRATA_PF_FUSE_COMBINE_WRITE:'1',
 STRATA_PF_PEER_COMBINE_WRITE:'1',
 STRATA_PF_PEER_GDN:'1',
 STRATA_MTP_2TIER_VOCAB:'1',
};
function stripFlagPair(list,flag){
 const out=[];
 for(let i=0;i<(list??[]).length;i++){
  if(list[i]===flag){if(i+1<list.length&&!String(list[i+1]).startsWith('--'))i++;continue;}
  out.push(list[i]);
 }
 return out;
}
function applyNvlinkPeer(cfg,on){
 let args=Array.isArray(cfg.args)?[...cfg.args]:[];
 const env={...(cfg.env&&typeof cfg.env==='object'?cfg.env:{})};
 if(on){
  args=stripFlagPair(stripFlagPair(args,'--layer-split'),'--peer-device');
  args.push('--peer-device','1');
  delete cfg.layer_split;
  for(const [k,v] of Object.entries(NVLINK_PEER_ENV)){
   if(k==='STRATA_PEER_HOT'||k==='STRATA_PEER_HOT_AT'){if(env[k]===undefined)env[k]=v;}
   else env[k]=v;
  }
  cfg.args=args;
  cfg.env=env;
  cfg.ui_nvlink=true;
 }else{
  args=stripFlagPair(args,'--peer-device');
  cfg.args=args;
  for(const k of Object.keys(NVLINK_PEER_ENV))delete env[k];
  if(Object.keys(env).length)cfg.env=env;else delete cfg.env;
  cfg.ui_nvlink=false;
 }
}
const TP_MODES=['auto','on','off'];
function tpVendorOf(cfg,hardware=null){
 const direct=vendorName(cfg?.backend);
 if(direct)return direct;
 const hw=vendorName(hardware?.engine_vendor??hardware?.backend);
 if(hw)return hw;
 const cards=engineCards(hardware?.gpus,hardware?.engine_vendor);
 const first=vendorName(cards[0]?.vendor??cards[0]?.backend);
 if(first)return first;
 const exe=String(cfg?.exe??'').toLowerCase();
 if(/(?:^|[-_\\/])(hip|rocm)(?:$|[-_\\/])/.test(exe))return 'amd';
 if(/(?:^|[-_\\/])sycl(?:$|[-_\\/])/.test(exe))return 'intel';
 if(/(?:^|[-_\\/])metal(?:$|[-_\\/])/.test(exe))return 'apple';
 if(/(?:^|[-_\\/])cpu(?:$|[-_\\/])/.test(exe))return 'cpu';
 return 'nvidia';
}
export function tpSupportedFor(cfg,hardware=null){
 if(!cfg||typeof cfg!=='object')return false;
 const vendor=tpVendorOf(cfg,hardware);
 if(isDsv41(cfg))return vendor==='nvidia'||vendor==='amd';
 if(isQwen4(cfg)||isNemochonk(cfg)||isGlimmer(cfg))return vendor==='nvidia';
 return false;
}
export function tpModeOf(cfg){
 if(TP_MODES.includes(cfg?.ui_tp))return cfg.ui_tp;
 const raw=flagValue(cfg?.args,'--tp');
 if(raw===undefined)return 'auto';
 const val=String(raw).trim().toLowerCase();
 if(val==='auto')return 'auto';
 if(isGlimmer(cfg)){
  if(val==='1'||val==='on'||val==='true')return 'on';
  if(val==='0'||val==='off'||val==='false')return 'off';
  return 'auto';
 }
 if(val==='2'||val==='on')return 'on';
 if(val==='1'||val==='0'||val==='off')return 'off';
 return 'auto';
}
export function applyTpMode(cfg,mode,hardware=null){
 let args=stripFlagPair(Array.isArray(cfg.args)?[...cfg.args]:[],'--tp');
 const env={...(cfg.env&&typeof cfg.env==='object'?cfg.env:{})};
 delete env.STRATA_TP;
 delete env.NCX_TP_AUTO;
 if(!tpSupportedFor(cfg,hardware)){
  cfg.args=args;
  if(Object.keys(env).length)cfg.env=env;else delete cfg.env;
  delete cfg.ui_tp;
  return cfg;
 }
 const want=TP_MODES.includes(mode)?mode:'auto';
 if(want==='on'){
  args.push('--tp',isGlimmer(cfg)?'1':'2');
 }else if(want==='off'){
  args.push('--tp',isGlimmer(cfg)?'0':'1');
 }
 cfg.args=args;
 if(Object.keys(env).length)cfg.env=env;else delete cfg.env;
 cfg.ui_tp=want;
 return cfg;
}
export function instanceTpDegree(cfg,metrics){
 const eng=metrics?.engine;
 if(eng&&typeof eng==='object'){
  if(Number.isFinite(Number(eng.tp))&&Number(eng.tp)>=2)return Number(eng.tp);
  if(eng.tp_active===true||eng.tp2===true)return 2;
  if(Number(eng.tp)===1||eng.tp_active===false)return 1;
 }
 if(!cfg)return undefined;
 const gpus=Array.isArray(cfg.gpu)?cfg.gpu.length:(cfg.gpu!==undefined&&cfg.gpu!==null&&cfg.gpu!==''&&!cfg.gpu_none?1:0);
 if(gpus<2)return undefined;
 if(tpModeOf(cfg)==='on'||cfg.ui_nvlink===true)return 2;
 if(tpModeOf(cfg)==='off')return 1;
 return undefined;
}

/* A Qwen4 drafter install also rewrites its run config. Use the existing context instead of asking Setup for its default. */
/** #9852: the folder of the model's own files for the installer's --gguf-dir when the app fetches the MTP layer. The person's own folder (`own_gguf_dir`) when
 *  setup remembered it; for a Qwen4 .strata tier that Strata converted (<family folder>/main/<tier>/<Tier>.gguf, or metal/<tier>/ on a Mac) the family folder
 *  that holds the tier file, not the conversion's own folder: setup adds main/<tier> or metal/<tier> to the folder it is given, and with the conversion folder
 *  it looked for the tier in metal/compact/metal/compact (and a Mac model was "missing" after every restart). Otherwise the folder of --native, as before. */
export function mtpSourceDir(config,native){
 const stripConv=dir=>{let cur=dir;for(let i=0;i<4&&cur;i++){const p=dirname(cur),kind=basename(p).toLowerCase();if(kind==='main'||kind==='metal'){const up=dirname(p);if(!up||up===cur)break;cur=up;}else break;}return cur;};
 if(typeof config?.own_gguf_dir==='string'&&config.own_gguf_dir&&existsSync(config.own_gguf_dir)){const stripped=stripConv(config.own_gguf_dir);return existsSync(stripped)?stripped:config.own_gguf_dir;}
 if(!native)return undefined;
 return stripConv(dirname(native));
}
/** Strip trailing Strata conversion subdirectories (`main/<tier>` or `metal/<tier>`, including any accidentally nested repeats, #12220). */
export function unwrapConversionDir(dir){
 if(typeof dir!=='string'||!dir)return {dir,stripped:false};
 let cur=dir,stripped=false;
 for(let i=0;i<4&&cur;i++){
  const parent=dirname(cur),kind=basename(parent).toLowerCase();
  if(kind==='main'||kind==='metal'){const up=dirname(parent);if(!up||up===cur)break;cur=up;stripped=true;}
  else break;
 }
 return {dir:cur,stripped};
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

/* These give back much memory when they stop: longer than the 23 s of the others. */
const DRAIN_S={[LING32_ARCH]:LING32_DRAIN_S,[NEMOCHONK_ARCH]:NEMOCHONK_DRAIN_S,[QWEN4_ARCH]:QWEN4_DRAIN_S},drainOf=instance=>DRAIN_S[instance.arch]?{drainSeconds:DRAIN_S[instance.arch]}:{};
const CHOICES_UNSAVED='Your choices for this model could not be saved. Its settings file may be read-only, or another program has it open.';
/* Saved combined KV for the ordinary Flash-Next families, not an observed engine precision. */
function savedKv(config,model,catalog){
 const family=catalog?.families?.find(f=>(f.sizes??[]).some(s=>s.id===model))?.family;
 if (family === 'glimmer' || (family === 'hy4-flash' && isHy4Gguf(config))) {
  const kv = flagValue(mergeUserArgs(config.args, captureUserArgs(config)), '--kv');
  return (family === 'glimmer' ? GLIMMER_KV_FORMATS : ['fp16', 'int8']).includes(kv) ? kv : undefined;
 }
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
export const ENGINE_NOT_RECOGNISED='Strata didn’t recognise an engine for this computer. The model is downloaded, but it can’t run until the right engine is installed. Open Models → Engines.';
export function createNativeControl({directory,requests=()=>[],changed=()=>{},spawnProcess=spawn,fetcher=fetch,modelsDirectory,nativeDataDirectory=value=>value,beforeUpdate=async()=>{},afterUpdate=async()=>{},beforeLoad=async()=>{},hardwareProbe=()=>[],control=null,ready=null,appUpdater=null,apiKey=()=>null,lockWaitMs=60000,lockPollMs=2000,connectWaitMs=8000,lostWindowMs=30*60_000,mcpIdleMs=Number(process.env.STRATA_MCP_IDLE_MS??60000),statfsImpl=statfsSync,updateStateFile=null,defaultRepo=process.env.STRATA_NATIVE_REPO??resolve(ROOT,'../../Strata')}={}){
 mkdirSync(directory,{recursive:true});
 const settingsPath=join(directory,'native-host.json');
 let preferences=readJson(settingsPath,{repo:defaultRepo});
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
 /* "Download source" (A20 + #12098): where model files and Strata updates come from. Control reads download-source.json beside app-settings.json:
    {"download_source": "auto" | "huggingface" | "modelscope" | "hf-mirror", "update_feed"?: "https://..."}; nothing saved = auto. */
 const DOWNLOAD_SOURCES=['auto','huggingface','modelscope','hf-mirror'];
 const downloadSourceFile=()=>join(dirname(controlSettingsFile()),'download-source.json');
 function downloadSource(){
  const raw=readJson(downloadSourceFile(),{});
  const saved=String(raw.download_source??'').trim().toLowerCase();
  const feedRaw=typeof raw.update_feed==='string'?raw.update_feed.trim():'';
  const updateFeed=/^https?:\/\/[^\s\u0000-\u001f]+$/i.test(feedRaw)?feedRaw:'';
  return {source:DOWNLOAD_SOURCES.includes(saved)?saved:'auto',choices:[...DOWNLOAD_SOURCES],updateFeed};
 }
 function saveDownloadSource(input){
  const isObj=input&&typeof input==='object'&&!Array.isArray(input);
  const current=downloadSource();
  const rawVal=isObj?(input.source!==undefined?input.source:current.source):input;
  const norm=String(rawVal??'').trim().toLowerCase();
  const word={hf:'huggingface',ms:'modelscope',mirror:'hf-mirror',hf_mirror:'hf-mirror'}[norm]??norm;
  if(!DOWNLOAD_SOURCES.includes(word))throw new Error('Choose Automatic, Hugging Face, ModelScope, or HF Mirror.');
  let updateFeed=current.updateFeed;
  if(isObj&&input.updateFeed!==undefined){
   const rawFeed=String(input.updateFeed??'').trim();
   if(!rawFeed){updateFeed='';}
   else{
    if(rawFeed.length>512||/[\r\n\0\s]/.test(rawFeed))throw new Error('Enter a valid http:// or https:// update feed URL.');
    let parsed;try{parsed=new URL(rawFeed);}catch{throw new Error('Enter a valid http:// or https:// update feed URL.');}
    if(!['http:','https:'].includes(parsed.protocol))throw new Error('Enter a valid http:// or https:// update feed URL.');
    updateFeed=rawFeed;
   }
  }
  const file=downloadSourceFile(),temp=file+'.tmp';
  mkdirSync(dirname(file),{recursive:true});
  const record={download_source:word,...(updateFeed?{update_feed:updateFeed}:{})};
  writeFileSync(temp,JSON.stringify(record,null,2),{mode:0o600});
  renameSync(temp,file);
  return downloadSource();
 }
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
   ...(typeof args.layerSplit==='string'?{layerSplit:args.layerSplit}:{}),
   ...(typeof args.nvlink==='boolean'?{nvlink:args.nvlink}:{}),
   ...(TP_MODES.includes(args.tp)?{tp:args.tp}:{}),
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
 /* `updateJob`: the update that stopped them. While it runs no other job can begin, so they load in it. */
 async function reloadFromResumeSnapshot(snap,updateJob=null){
  if(!snap?.instances?.length)return;
  for(let idx=0;idx<snap.instances.length;idx++){
   const entry=snap.instances[idx];
   if(!entry?.model||closing)break;
   const installed=snapshot.installed?.models?.find(m=>m.model===entry.model&&m.ready);
   if(!installed||engineRefusal(snapshot.catalog,entry.model,snapshot.engineInfo))continue;
   try{
    if(updateJob?.state==='running'){await loadEngine(updateJob,{...entry,multiple:idx>0});continue;}
    const job=operation('load',{...entry,multiple:idx>0});
    const deadline=Date.now()+600000;
    while(Date.now()<deadline&&!closing){
     const cur=jobs.get(job.id);
     if(!cur||cur.state!=='running')break;
     await new Promise(r=>setTimeout(r,400));
    }
   }catch(error){await dropFailedInstances().catch(()=>{});updateLog(`post-update model resume skipped ${entry.model}: ${String(error?.message??error).slice(0,200)}`);}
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
 /* The person unloaded it: no goal loads it until somebody does, also after a restart. When another model still runs, that one is the last. */
 function noteUnloaded(model){
  if(!model||preferences.lastLoaded?.model!==model)return;
  const left=instances.get(defaultId);if(left?.status==='ready')return noteLastLoaded(left.loadArgs??{model:left.model});
  const next={...preferences,lastLoaded:{...preferences.lastLoaded,unloaded:true}};
  try{const temp=settingsPath+'.last-loaded-tmp';writeFileSync(temp,JSON.stringify(next,null,2),{mode:0o600});renameSync(temp,settingsPath);preferences=next;}catch{}
 }
 /* For a goal that waits for a model (index.mjs), and only then: a server that ended is started again, or the model of before is loaded. Once in half an hour, never beside other work, and not
    after the person stopped such a start (Infinity) until a model runs again. */
 let nextLoad=0;
 const nothingRuns=()=>snapshot.available&&!closing&&!externalRunning().length&&![...jobs.values()].some(j=>j.state==='running')&&[...instances.values()].every(i=>i.status==='error');
 function loadable(){const last=preferences.lastLoaded;return last?.model&&!last.unloaded&&nextLoad<Infinity&&snapshot.installed?.models?.some(m=>m.model===last.model&&m.ready)&&!engineRefusal(snapshot.catalog,last.model,snapshot.engineInfo)?last:null;}
 const onlyByHand=()=>nothingRuns()&&!instances.size&&!loadable();
 function loadLast(){
  if(!nothingRuns()||nextLoad===Infinity||(nextLoad>Date.now()&&nextLoad<=Date.now()+lostWindowMs))return false;   /* further ahead: the clock was set back */
  const lost=packaged?[...instances.values()].find(i=>i.profile):null,last=lost?null:loadable();
  if(!lost&&!last)return false;
  nextLoad=Date.now()+lostWindowMs;stoppedForUpdate=null;/* the offer to start it again is taken */
  if(lost){begin('restart-models',async job=>{await stopOwned(lost).catch(()=>{});await startSaved(job,lost);return {summary:`${lost.label} stopped and was started again.`};},{model:lost.model});return true;}
  try{operation('load',{model:last.model,confirmedUnloads:[],...(last.resourceProfile?{resourceProfile:last.resourceProfile}:{}),...(last.vision?{vision:last.vision}:{})});return true;}catch{return false;}
 }
 function noteLastLoaded(args){
  if(!args?.model)return;nextLoad=0;
  const lastLoaded={model:String(args.model),...(args.resourceProfile?{resourceProfile:String(args.resourceProfile)}:{}),...(args.vision?{vision:String(args.vision)}:{})};
  const next={...preferences,lastLoaded};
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
 /* A record an OLDER host wrote (no appUpdateFrom): the app's own program file was replaced after the job began, so the installer finished. <install>/host/server is ROOT's parent chain: ROOT = <install>/host. */
 const appProgramNewerThan=started=>{try{const t=Date.parse(started);if(!Number.isFinite(t))return false;const dir=dirname(ROOT),exe=join(dir,process.platform==='win32'?'strata-desktop.exe':'strata-desktop'),times=[];for(const f of [exe,join(dir,'uninstall.exe')])if(existsSync(f)){const st=statSync(f);times.push(st.mtimeMs,st.ctimeMs);}/* the installer keeps the build time as the program's modified time but writes uninstall.exe and changes the program file's metadata when it installs */return times.some(x=>x>t);}catch{return false;}};
 const settledByAppUpdate=j=>closedForAppUpdate(j)&&j.kind==='update-strata'&&((typeof j.appUpdateFrom==='string'&&!!thisAppVersion()&&thisAppVersion()!==j.appUpdateFrom)||(typeof j.appUpdateFrom!=='string'&&appProgramNewerThan(j.startedAt)));
 const neverFinishedAppUpdate=j=>closedForAppUpdate(j)&&j.kind==='update-strata'&&typeof j.appUpdateFrom==='string'&&!!thisAppVersion()&&thisAppVersion()===j.appUpdateFrom;
 for(const j of (Array.isArray(savedJobs)?savedJobs:[]).slice(-12))jobs.set(j.id,{...j,...(settledByAppUpdate(j)?{state:'done',error:null,summary:`Strata is updated to ${thisAppVersion()}.`,finishedAt:new Date().toISOString()}:neverFinishedAppUpdate(j)?{state:'error',error:notFinishedText(j,readShellFailure(process.env.STRATA_APP_UPDATE_FAILURE_FILE,{from:j.appUpdateFrom,to:j.appUpdateTo})),summary:'The app update did not finish',finishedAt:new Date().toISOString()}:j.state==='running'?{state:'error',error:'The host restarted before completion. Check diagnostics, then retry; completed files are kept.',summary:'Interrupted operation'}:{})});removeShellFailure(process.env.STRATA_APP_UPDATE_FAILURE_FILE);/* #10194: the shell's reason was said in the job above; it is said once */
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
 /* #12695 / #12748: mark stale update-engine error jobs and update-strata enginePending notices as resolved
    when a newer check or engine update confirms all installed engines are current, keeping rows intact for Diagnostics. */
 function reconcileEngineJobs({checkedAt,engineCurrent=false,silent=false}={}){
  if(!engineCurrent)return false;
  const stamp=typeof checkedAt==='string'&&Number.isFinite(Date.parse(checkedAt))?checkedAt:new Date().toISOString();
  const at=Date.parse(stamp);
  let touched=false;
  for(const job of jobs.values()){
   if(job.resolvedAt)continue;
   const t=Date.parse(job.finishedAt??job.startedAt??'');
   if(Number.isFinite(t)&&t>at)continue;
   const staleEngineError=job.kind==='update-engine'&&job.state==='error';
   const staleEnginePending=job.kind==='update-strata'&&job.state==='done'&&(job.result?.enginePending===true||job.result?.result?.enginePending===true);
   if(staleEngineError||staleEnginePending){job.resolvedAt=stamp;touched=true;}
  }
  if(touched&&!silent)emit();
  return touched;
 }
 /* Reconcile against Control's components/.updates/state.json last_check (covers CLI `strata update` both at startup and on refresh #12695/#12748). */
 function reconcileFromUpdateState(silent=false){
  const statePath=updateStateFile??(packaged?join(componentsDirectory(),'.updates','state.json'):null);
  if(!statePath||!existsSync(statePath))return false;
  const lc=readJson(statePath,null)?.last_check;
  const hasPendingShapes=lc?.shapes&&typeof lc.shapes==='object'&&Object.keys(lc.shapes).length>0;
  if(lc&&typeof lc.at==='string'&&Number.isFinite(Date.parse(lc.at))&&lc.engine===null&&!hasPendingShapes){
   if(reconcileEngineJobs({checkedAt:lc.at,engineCurrent:true,silent})){
    if(silent)jobStore.save([...jobs.values()].slice(-12).map(({process,abort,engineAbort,rawResult,...j})=>j));
    return true;
   }
  }
  return false;
 }
 reconcileFromUpdateState(true);
 const append=(instanceId,line)=>{logs.push({at:new Date().toISOString(),instanceId,line:String(line).slice(0,2000)});if(logs.length>400)logs.shift();};
 const diskSpaceCache=new Map();
 const DISK_SPACE_TTL_MS=30000;
 function invalidateDiskSpace(){diskSpaceCache.clear();}
 function diskSpace(path){if(!path)return null;const now=Date.now(),hit=diskSpaceCache.get(path);if(hit&&now-hit.at<DISK_SPACE_TTL_MS)return hit.value;try{const s=statfsImpl(path);const value={free:Number(s.bavail)*Number(s.bsize),total:Number(s.blocks)*Number(s.bsize)};diskSpaceCache.set(path,{at:now,value});if(diskSpaceCache.size>16)diskSpaceCache.delete(diskSpaceCache.keys().next().value);return value;}catch{return null;}}
 /* Does the engine in this release serve DFlash2? Control knows (strata_control/drafting.py); asked once, false until it answers. The Models screen offers the choice only when true. */
 let dflash2Served=null,dflash2Support=null,dflash2Selq4=false,dflash2Split=false;
 function probeDrafting(){if(!packaged||dflash2Served!==null||typeof control.draftingPlan!=='function')return;dflash2Served=false;control.draftingPlan({mode:'auto'}).then(p=>{dflash2Served=p.serves===true;dflash2Support=p.serves===true&&p.support&&p.support_line?{level:p.support,line:p.support_line}:null;dflash2Selq4=p.serves===true&&p.selq4===true;dflash2Split=p.split===true;emit();}).catch(()=>{});}
 let sourceCache={path:'',time:-1,fields:null,responses:false};
 function computeFields(source){return NATIVE_FIELDS.map(field=>({...field,supported:APP_OWNED_FIELDS.includes(field.id)||field.id.startsWith('vision_')||field.id.startsWith('mcp_')||field.id==='vram_reserve_mib'||field.id==='prompt_cache_spread'||source.includes(field.id)}));}
 function sourceMeta(){try{const path=join(packaged?control.control.dir:repo(),'serve/server.py'),time=statSync(path).mtimeMs;if(sourceCache.path===path&&sourceCache.time===time&&sourceCache.fields)return sourceCache;const text=readFileSync(path,'utf8');sourceCache={path,time,fields:computeFields(text),responses:text.includes('/v1/responses')};return sourceCache;}catch{return {path:'',time:-1,fields:computeFields(''),responses:false};}}
 function nativeFields(){return sourceMeta().fields.map(f=>({...f}));}
 /* Keep the one-run picture choice out of cached settings, including when a refresh
    completes while that instance is running. No disk or catalog read on this path. */
 function installedState(){
  const installed=snapshot.installed;
  if(!instances.size||!installed?.models)return installed;
  const reading=new Map();
  for(const instance of instances.values()){
   if(instance.status==='ready'&&(!reading.has(instance.model)||instance.id===defaultId))
    reading.set(instance.model,!!instance.vision);
  }
  if(!reading.size)return installed;
  return {...installed,models:installed.models.map(entry=>entry.visionEnabled==null&&reading.has(entry.model)
   ?{...entry,visionEnabled:reading.get(entry.model)}:entry)};
 }
 function knownFolders(){
  const current=preferences.downloadDirectory??(modelsDirectory?modelsDirectory():snapshot.installed?.data_folder)??null;
  const currentKey=current?(process.platform==='win32'?resolve(current).toLowerCase():resolve(current)):null;
  const raw=[current,snapshot.installed?.data_folder,...(snapshot.installed?.models??[]).flatMap(m=>[m.dataFolder,m.runDataFolder])].filter(p=>typeof p==='string'&&p.trim());
  const seen=new Set(),out=[];
  for(const candidate of raw){
   let norm;try{norm=resolve(candidate.trim());}catch{continue;}
   const key=process.platform==='win32'?norm.toLowerCase():norm;
   if(seen.has(key))continue;
   const isCurrent=!!currentKey&&currentKey===key;
   if(!isCurrent&&!existsSync(norm))continue;
   seen.add(key);
   const sp=diskSpace(norm);
   out.push({path:norm,freeBytes:sp?.free??null,totalBytes:sp?.total??null,current:isCurrent});
  }
  return out;
 }
 function state(){const checking=!everRead&&failedReads<READ_TRIES;const folder=preferences.downloadDirectory??(modelsDirectory?modelsDirectory():snapshot.installed?.data_folder),space=folder?diskSpace(folder):null;const meta=sourceMeta();return {...snapshot,installed:installedState(),checking,downloadDirectory:folder,downloadFreeBytes:space?.free??null,downloadTotalBytes:space?.total??null,knownFolders:knownFolders(),fields:meta.fields.map(f=>({...f})),instances:[...instances.values()].map(({key,configPath,fingerprint,mcpServers,loadArgs,lastFullRequestsTotal,lastMcp,pollTicks,_prefillTrack,...i})=>structuredClone(i)),defaultId,lastLoadedModel:preferences.lastLoaded?.model??null,stoppedForUpdate:stoppedForUpdate?{updated:stoppedForUpdate.updated,at:stoppedForUpdate.at,models:stoppedForUpdate.instances.map(i=>({id:i.id,label:i.label}))}:null,jobs:[...jobs.values()].slice(-12).map(({process,abort,engineAbort,rawResult,...j})=>j),capabilities:{responses:meta.responses,updates:!!snapshot.available,rollback:previousEngine(),componentUpdates:packaged&&typeof control.update==='function',calibration:packaged?false:snapshot.hardware?.gpus?.some(g=>/nvidia/i.test(g.name??''))??false,dflash2:dflash2Served===true,dflash2Support,dflash2Selq4,dflash2Split}};}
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
 const launchRecords = new Map();
 function withReadiness(info,catalog,engine){
  const installed=installedInfo(info,catalog);
  launchRecords.clear();
  if(!installed?.models)return installed;
  const sizes=new Map((catalog?.families??[]).flatMap(f=>(f.sizes??[]).map(size=>[size.id,size])));
  for(const entry of installed.models){
   const proof=entry.localProof;delete entry.localProof;
   if(!/^strata-[a-z0-9_.-]+\.json$/i.test(entry.config??''))continue;
   try{
    const path=entry.configPath??join(repo(),entry.config);
    const raw=readFileSync(path,'utf8'),config=JSON.parse(raw.replace(/^\uFEFF/,''));
    const record=launchRecord({entry,config,path,raw,engine,proof,native:isNativeStrata(config),size:sizes.get(entry.model)});
    entry.readiness=record.readiness;
    if(config.custom && config.ui_local_files?.version===1) entry.canRelink=true;
    launchRecords.set(entry.model,record);
   }catch{/* An invalid or disconnected file is diagnosed by recordFile. */}
  }
  return installed;
 }
 function installedInfo(info,catalog){if(!info)return info;return {...info,models:(info.models??[]).map(entry=>{const cfg=/^strata-[a-z0-9_.-]+\.json$/i.test(entry.config??'')?readJson(entry.configPath??join(repo(),entry.config)):{};const at=cfg.args?.indexOf('--native')??-1,nativeFile=at>=0?cfg.args[at+1]:null;const nativeBaseDir=typeof nativeFile==='string'?unwrapConversionDir(dirname(nativeFile)).dir:null;const dataFolder=typeof nativeBaseDir==='string'&&basename(dirname(nativeBaseDir)).toLowerCase()==='models'?dirname(dirname(nativeBaseDir)):info.data_folder;/* The folder this model's own run config keeps its prepared data in: the one that holds its packs/<tag> (or mtp/rt). It is the real data folder of the model, wherever the app's models folder is; a model in the person's own GGUF folder has its pack and draft layer here, not in the app's folder. A layout that only looks like <data>/models/<tag> says nothing: no pack, no folder. */const flagValue=flag=>{const i=cfg.args?.indexOf(flag)??-1;return i>=0&&typeof cfg.args[i+1]==='string'?cfg.args[i+1]:undefined;};const holder=(path,child,name)=>{if(!path||basename(dirname(path)).toLowerCase()!==child||(name&&basename(path).toLowerCase()!==name))return undefined;return dirname(dirname(path));};const runDataFolder=holder(flagValue('--pack'),'packs')??holder(flagValue('--mtp'),'mtp','rt');/* A model the person pointed at their own GGUF folder (not <data>/models/<tag>): remembered, so a later load runs setup with that folder again instead of downloading the files (#3199). A Qwen4 .strata tier converted for the main route (<models>/qwen4-35b-a3b/main/<tier>/<Tier>.gguf) or on a Mac (metal/<tier>) is Strata's own conversion, not the person's GGUF folder (#12220): unwrap conversion subdirs so a later preparation never doubles main/<tier>/main/<tier>. */const ownGgufDir=(()=>{if(typeof cfg.own_gguf_dir==='string'&&cfg.own_gguf_dir&&existsSync(cfg.own_gguf_dir)){const u=unwrapConversionDir(cfg.own_gguf_dir);if(u.stripped){if(basename(dirname(u.dir)).toLowerCase()==='models')return undefined;return existsSync(u.dir)?u.dir:undefined;}return cfg.own_gguf_dir;}if(typeof nativeFile==='string'&&existsSync(nativeFile)){const u=unwrapConversionDir(dirname(nativeFile));if(u.stripped||basename(dirname(nativeFile)).toLowerCase()==='metal'||['models','prepared'].includes(basename(dirname(u.dir)).toLowerCase()))return undefined;return dirname(nativeFile);}return undefined;})();const ownGgufFiles=cfg.own_gguf_files&&typeof cfg.own_gguf_files==='object'&&!Array.isArray(cfg.own_gguf_files)?cfg.own_gguf_files:undefined;const hy4Vis=!!companionEngine(cfg)?.shard(cfg)||!!hy4VisionShard(cfg)||!!inklingVisionShard(cfg)||!!ling32VisionShard(cfg)||!!nemochonkVisionShard(cfg)||(isQwen4(cfg)&&!qwen4ReadsWithASection(cfg)&&(()=>{const v=flagValue('--vision');return typeof v==='string'&&!v.startsWith('--')&&existsSync(v);})());/* a Qwen4 .strata tier on strata-q4-lite reads pictures with the picture file its args name (--vision <Vision.strata>), not with a vision section: that is a picture setting too, so its Load is a plain load (and the first one after Control's move to the main engine is the move, not a whole setup) *//* The run config of a custom build says what it is; a row that did not carry it (an older Control, a list that left the fields out) is completed from the config. */const fromConfig=entry.custom!==true&&cfg.custom===true&&typeof cfg.base_family==='string'&&cfg.base_family?{custom:true,display_name:typeof cfg.display_name==='string'?cfg.display_name:undefined,base_family:cfg.base_family,base_model:typeof cfg.base_model==='string'?cfg.base_model:undefined,custom_bytes:Number.isFinite(cfg.custom_bytes)?cfg.custom_bytes:undefined}:{};const savedContext=readContextFromConfig(cfg);return {...entry,...fromConfig,...(savedContext?{context:savedContext}:{}),...(packaged?{kv:savedKv(cfg,entry.model,catalog)}:{}),ownGgufDir,ownGgufFiles,runDataFolder,folderPath:ownGgufDir??nativeBaseDir??runDataFolder??dataFolder,diskGb:entry.diskGb??entry.disk_gb??(entry.custom===true&&Number.isFinite(entry.custom_bytes)?entry.custom_bytes/1024**3:undefined),diskBytes:entry.diskBytes??entry.disk_bytes??(entry.custom===true&&Number.isFinite(entry.custom_bytes)?entry.custom_bytes:undefined),sharedBytes:entry.sharedBytes??entry.shared_bytes,removableGb:entry.removableGb??entry.removable_gb,dataFolder,contextChosen:cfg.ui_context_chosen===true,visionPrepared:(!!cfg.vision||hy4Vis)&&entry.picturesMissing!==true,/* The picture files are prepared when the run config has a vision section (or Hy4-Flash's --vision shard): the Models screen then loads straight away instead of running setup again (it used to read 'off' for every model, which sent every load of a picture-capable model through "Apply settings and load", and setup writes the arguments, the draft layer and the reader back each time). */images:((!!cfg.vision||hy4Vis)&&entry.picturesMissing!==true)?'yes':'off',draftLayer:isLing32(cfg)?(cfg.mtp===true||(cfg.mtp!==false&&!!cfg[LING32_MTP_KEY])):isNemochonk(cfg)?nemochonkDraftingOn(cfg):isQwen4(cfg)?(cfg.mtp===true||(cfg.mtp!==false&&!!cfg[QWEN4_MTP_KEY])):cfg.mtp!==false,lingMtp:isLing32(cfg)?ling32MtpChoice(cfg):isNemochonk(cfg)?nemochonkMtpChoice(cfg):isQwen4(cfg)?qwen4MtpChoice(cfg):companionEngine(cfg)?.choice(cfg),lingSkip:isLing32(cfg)?ling32SkipChoice(cfg):undefined,q4Loop:isQwen4(cfg)?qwen4LoopChoice(cfg):undefined,q4Ple:isQwen4(cfg)&&cfg.qwen4_ple==='bf16'?'bf16':isQwen4(cfg)&&cfg.qwen4_ple==='default'?'default':undefined,drafting:!isNativeStrata(cfg)&&cfg.mtp===false?'off':cfg.drafting??'auto',gpu:cfg.gpu,gpuOrder:cfg.gpu_order,gpuNone:cfg.gpu_none===true,gpuCards:cfg.gpu_cards,layerSplit:cfg.layer_split,gpuRoles:cfg.gpu_roles&&typeof cfg.gpu_roles==='object'&&!Array.isArray(cfg.gpu_roles)?{...cfg.gpu_roles}:undefined,nvlink:cfg.ui_nvlink===true||(cfg.ui_nvlink!==false&&Array.isArray(cfg.args)&&cfg.args.includes('--peer-device')&&cfg.env?.STRATA_PEER_NVLINK==='1'),tpMode:tpSupportedFor(cfg,snapshot.hardware)?tpModeOf(cfg):'auto',/* Picture reading is ON unless the person turned it off: no saved choice and not loaded is undefined, not false (owner rule: pictures on by default). */visionChosen:cfg.ui_vision_chosen===true,visionEnabled:cfg.ui_vision_enabled,visionDevice:cfg.ui_vision_device,resourceProfile:cfg.ui_resource_profile,lowRamMode:cfg.args?.includes('--resident-experts')?'resident':cfg.args?.includes('--mmap-experts')?'mmap':'auto'};})};}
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
  const baseEnv=packaged?installerEnvironment(control.control,{installDir:folder,modelPort:configuredPort}):{...process.env,...(process.env.STRATA_SETTINGS_FILE?{}:{STRATA_SETTINGS_FILE:controlSettingsFile()}),PYTHONUNBUFFERED:'1',PYTHONUTF8:'1',PYTHONIOENCODING:'utf-8',...portEnv};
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
 async function controlTool(name,args={}){
  if(name==='strata_status'){
   repairAllControlPaths();
   // Always the app's own install folder (or the one the person chose in Settings): Control is told explicitly, so it never falls
   // back to an older command-line Strata's folder remembered in %APPDATA% (tester report 2026-10-17: logs landed in T:\Strata).
   const list=await control.installedModels({installDir:installRoot()});
   packagedInstall=list.install_dir;
   const engine=await control.engine({passive:args?.passive===true});
   const engineRoots=[engine?.engine?.root??(engine?.engine?.exe?dirname(engine.engine.exe):''),...((engine?.shapes??[]).map(s=>s?.engine?.root??(s?.engine?.exe?dirname(s.engine.exe):'')))].filter(Boolean);
   const visionReader=engineRoots.some(root=>['strata-vision','strata-vision.exe'].some(n=>existsSync(join(root,n))));
   const installer=await mcpCall('strata_status',{hardware:true}).catch(error=>({error:error.message}));
   const disk=Object.fromEntries((installer.installed?.models??[]).map(m=>[m.model,{diskGb:m.disk_gb,diskBytes:m.disk_bytes,sharedBytes:m.shared_bytes,removableGb:m.removable_gb,partsMissing:m.parts_missing??0,missingFiles:m.missing_files,/* Control: a Qwen4-35B-A3B Compact / Balanced that is still the v2 file is offered the v3 file (strata_control/qwen4_update.py); the v2 file is a whole, runnable install */...(m.update&&typeof m.update==='object'?{update:{from:String(m.update.from??'v2'),to:String(m.update.to??'v3'),oldBytes:Number(m.update.old_bytes)||0,newBytes:Number(m.update.new_bytes)||0,converted:m.update.converted===true,/* W1-13: the Update installs the newer Qwen4 engine first (Control: update.engine, null when the engine here is good enough); its download is part of the size */engineBytes:Number(m.update.engine?.bytes)||0,engine:m.update.engine?{from:m.update.engine.from??null,to:m.update.engine.to??null}:null}}:{}),/* Control: a Qwen4 .strata model on strata-q4-lite that the route rule now sends to the main engine (strata_control/qwen4_move.py); `ok` = the disk and the picture reader allow the one-time move now, `note` = why not */...(m.move&&typeof m.move==='object'?{move:{build:String(m.move.build??''),minutes:Number(m.move.minutes)||0,pictures:m.move.pictures===true,need_gb:Number(m.move.need_gb)||0,free_gb:Number.isFinite(m.move.free_gb)?m.move.free_gb:null,ok:m.move.ok===true,reason:typeof m.move.reason==='string'?m.move.reason:null,note:typeof m.move.note==='string'?m.move.note:null,converted:m.move.converted===true}}:{}),/* Control: were this model's saved options planned by an older Strata (strata_control/state_epoch.py)? The Models page offers "Prepare again" for refresh (A14). Only a real answer is carried. */...(m.settings_epoch&&typeof m.settings_epoch==='object'?{settings_epoch:{stale:m.settings_epoch.stale===true,refresh:m.settings_epoch.refresh===true,why:typeof m.settings_epoch.why==='string'?m.settings_epoch.why:null}}:{})}]));
   // Only the two features with a supported one-run opt-out can leave a
   // model usable. Missing paths or unrelated errors still block the start.
   const optionalOnly=m=>m.component_status==='missing_or_invalid'&&Array.isArray(m.missing)&&m.missing.length>0&&
    m.missing.every(p=>p?.file&&['vision/mmproj','mtp'].includes(p.part))&&Array.isArray(m.issue_codes)&&
    m.issue_codes.length===m.missing.length&&m.issue_codes.every(c=>/^COMPONENT_(MISSING|INVALID)$/.test(c));
   const models=(list.models??[]).filter(m=>m.component_status!=='invalid'&&m.source_config).map(m=>({...(disk[m.id]??{}),model:m.id,engineComponent:m.engine_component,localProof:m.readiness,config:basename(m.source_config),configPath:m.source_config,model_name:m.name,/* A custom build (the person's own files): Control's row says so (custom, display_name, base_family, base_model, custom_bytes). Without these the Models page cannot list it as a version of its parent model (#7483, #8205). */...(m.custom===true?{custom:true,display_name:typeof m.display_name==='string'?m.display_name:undefined,base_family:typeof m.base_family==='string'?m.base_family:undefined,base_model:typeof m.base_model==='string'?m.base_model:undefined,custom_bytes:Number.isFinite(m.custom_bytes)?m.custom_bytes:undefined}:{}),context:m.context_tokens??0,backend:m.backend,ready:(m.component_status==='present'||optionalOnly(m))&&!(disk[m.id]?.partsMissing),picturesMissing:optionalOnly(m)&&m.missing.some(p=>p.part==='vision/mmproj'),draftMissing:optionalOnly(m)&&m.missing.some(p=>p.part==='mtp'),missing:missingNames(m.missing,disk[m.id]?.missingFiles),images:'off',port:undefined,last_used:null,...(m.component_status==='retired'?{retired:{line:m.retired_line,refusal:m.refusal}}:{})}));
   const cores=os.cpus().length;
   return {summary:engine.usable?`Strata Control is ready; engine ${engine.engine.version} (${engine.engine.platform}-${engine.engine.backend}).`:(engine.notice??'No engine for this PC was found.'),
    visionRoot:engine?.engine?.root??(engine?.engine?.exe?dirname(engine.engine.exe):''),installDir:list.install_dir,engine:{usable:engine.usable,notice:engine.notice,wrongMake:engine.wrongMake===true,version:engine.engine?.version??null,backend:engine.backend,componentsDir:engine.components_dir,previous:engine.previous??null,pinned:engine.pinned??null,updateNotice:engine.update_notice??null,updateAvailable:engine.update_available??null,shapes:Array.isArray(engine.shapes)?engine.shapes.map(s=>({shape:s.shape,component:s.component,usable:s.usable===true,version:s.engine?.version??null,backend:s.engine?.backend??null,notice:s.notice??null})):[]},
    installed:{strata_folder:list.install_dir,data_folder:null,engine:engine.engine?{version:engine.engine.version,backend:engine.engine.backend,folder:engine.engine.root}:{folder:null,version:null},models,usage:installer.installed?.usage??null},
    hardware:installer.hardware?{...installer.hardware,cpu:{...(installer.hardware.cpu??{}),cores:installer.hardware.cpu?.cores??cores},gpus:installer.hardware.gpus??[]}:{cpu:{cores},ram_gb:Math.round(os.totalmem()/1024**3),gpus:[]},
    recommendation:installer.recommendation??null,installerError:installer.error??null,install:installer.install??null,running:null,visionReader};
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
   const installed=snapshot.installed?.models?.find(m=>m.model===last.model&&m.ready);
   if(!installed||engineRefusal(snapshot.catalog,last.model,snapshot.engineInfo))return false;
   autoLoadTriggered=true;
   try{operation('load',{model:last.model,confirmedUnloads:[],...(last.resourceProfile?{resourceProfile:last.resourceProfile}:{}),...(last.vision?{vision:last.vision}:{})});return true;}catch{return false;}
  };
  /* A read that is not forced never makes the window wait for the (slow) status of Control: it gets the last state at once, and a stale one
     is refreshed in the background. Only the first read, and a forced one after an operation, waits. */
  if(refreshing)return !force&&snapshot.available?state():force?refreshing.then(()=>refresh(true)):refreshing;      /* a forced read that meets one already running (started before an engine update finished) waits for it and reads again, so it never settles on the old answer */if(!force&&Date.now()-lastRead<45000)return state();
  probeDrafting();
  refreshing=(async()=>{try{const [catalog,status]=packaged?await (async()=>{const s=await tool('strata_status',{hardware:true,passive:!force});const c=await tool('strata_models').catch(error=>({families:[],contexts:[],recommendation:{family:null,model:null},context_note:'',error:error.message}));return [c,s];})():await Promise.all([tool('strata_models'),tool('strata_status',{hardware:true})]);const visionReader=packaged?(typeof status.visionReader==='boolean'?status.visionReader:snapshot.visionReader===true):true;const markImages=c=>markPictures(c,visionReader);const enrichedCatalog=markLocalFilesOnDisk(markEngine(packaged?markImages(catalog):catalog,status.engine),currentModelsFolder());snapshot={available:true,repo:packaged?status.installDir:repo(),version:packaged?(control.version??null):await execute('git',['describe','--tags','--always'],repo()).then(s=>s.trim()).catch(()=>null),summary:status.summary,catalog:enrichedCatalog,engineInfo:{version:status.engine?.version??null,source:status.engine?.source??null},visionReader:packaged?visionReader:true,installed:withReadiness(status.installed,enrichedCatalog,status.engine),hardware:status.hardware,error:null,install:status.install,external:status.running??null,...(packaged?{packaged:true,installDir:status.installDir,engine:status.engine,installerError:status.installerError}:{})};lastRead=Date.now();everRead=true;failedReads=0;reconcileFromUpdateState(true);if(status.install?.running&&![...jobs.values()].some(j=>j.state==='running'))begin('install',j=>watchInstall(j,status.install));maybeAutoLoadLastModel();}catch(error){failedReads++;snapshot={...snapshot,available:false,error:error.message};lastRead=!everRead&&failedReads<READ_TRIES?Date.now()-45000+RETRY_MS:Date.now();}emit();return state();})().finally(()=>{refreshing=null;});const run=refreshing;if(!force&&snapshot.available){run.catch(()=>{});return state();}return run;
 }
 function configure({repository}){if(packaged){if(instances.size||[...jobs.values()].some(j=>j.state==='running'))throw new Error('Unload models and finish operations before changing the installation.');const next=realpathSync(String(repository));if(!statSync(next).isDirectory())throw new Error('Choose the folder that holds your Strata model configurations.');preferences={...preferences,installDir:next};packagedInstall=null;invalidateDiskSpace();disconnect();writeFileSync(settingsPath,JSON.stringify(preferences,null,2),{mode:0o600});lastRead=0;return refresh(true);}if(instances.size||[...jobs.values()].some(j=>j.state==='running'))throw new Error('Unload models and finish operations before changing the installation.');const next=realpathSync(String(repository));const old=preferences;preferences={...preferences,repo:next};try{repo();}catch(e){preferences=old;throw e;}invalidateDiskSpace();disconnect();writeFileSync(settingsPath,JSON.stringify(preferences,null,2),{mode:0o600});lastRead=0;return refresh(true);}
 function setDownloadDirectory(input,{insideJob=false}={}){if(!insideJob&&[...jobs.values()].some(j=>j.state==='running'))throw new Error('Finish the current operation before changing the folder.');if(typeof input!=='string'||!input.trim()||/[\r\n\0]/.test(input))throw new Error('Choose a model folder.');let path;try{path=realpathSync(input.trim());}catch{throw new Error('That folder does not exist. Check the path, or that the drive is connected.');}if(!statSync(path).isDirectory())throw new Error('Choose a folder, not a file.');/* A whole drive (D:\) is not filled with models: D:\Strata is made and used. */if(isDriveRoot(path)){const own=dataFolderFromPick(path).path;makeFolder(own);path=realpathSync(own);}try{accessSync(path,constants.R_OK|constants.W_OK);}catch{throw new Error('Strata cannot write in that folder. Choose a folder you can save files in.');}preferences={...preferences,downloadDirectory:path};/* the same choice for the installer and the Terminal: the Control settings file */if(packaged)rememberDataFolder(controlSettingsFile(),path,Date.now()/1000,true);writeFileSync(settingsPath,JSON.stringify(preferences,null,2),{mode:0o600});shareDataFolder();invalidateDiskSpace();disconnect();lastRead=0;emit();void refresh(true);return state();}
 function recordFile(model){if(!safeId(model))throw new Error('Choose an installed model.');const entry=snapshot.installed?.models?.find(i=>i.model===model);if(!entry)throw new Error('This model is not installed. Download and prepare it first.');const path=realpathSync(entry.configPath??join(repo(),entry.config));if(dirname(path)!==repo()||!/^strata-[a-z0-9_.-]+\.json$/i.test(basename(path)))throw new Error('The model configuration is outside the Strata installation.');return {entry,path};}
 function record(model){const {entry,path}=recordFile(model);return {entry,path,config:readJson(path)};}
 /* For a change of single values: the whole file, or an error, because all of it is written back. A wrong value in it is no reason: it may be what the person mends. */
 function recordToChange(model){const {entry,path}=recordFile(model),text=savedText(path);let config=null;try{config=JSON.parse(text.replace(/^\uFEFF/,''));}catch{/* named below */}if(!config||typeof config!=='object'||Array.isArray(config))checkedSettingsConfig(text,'nothing was changed');return {entry,path,config};}
 /* The text file a power user edits by hand: where it is and what is wrong in it (run-config-check.mjs). */
 async function conversationCache(model, action = {}) {
  const {path} = recordFile(model);
  let raw = readFileSync(path);
  const config = checkedSettingsConfig(raw.toString('utf8'));
  if (!isInkling(config)) throw new Error('This engine does not support saved conversation cache.');
  // The confirmation belongs to both this installed record and these exact bytes.
  const revision = data => createHash('sha256').update(path).update('\0').update(data).digest('hex');
  const unchanged = () => {
    if (recordFile(model).path !== path || !raw.equals(readFileSync(path)))
      throw new Error('Model settings changed. Refresh and try again.');
  };
  const mode = action?.mode ?? 'inspect';
  if (!['inspect','clear','enable','disable'].includes(mode)) throw new Error('Unknown cache action.');
  const resident = () => [...instances.values()].filter(i=>i.model===model);
  const ensureSafe = () => {
    unchanged();
    if (action.version !== revision(raw))
      throw new Error('Model settings changed. Refresh and try again.');
    if (resident().length || [...jobs.values()].some(j=>j.state==='running'))
      throw new Error('Unload the model and finish the current operation first.');
  };
  if (mode !== 'inspect') ensureSafe();
  const cwd = packaged ? control.control.dir : repo();
  const env = packaged ? installerEnvironment(control.control,{installDir:repo(),modelPort:modelPort().port}) : {...process.env,PYTHONUTF8:'1'};
  const py = packaged ? {command:control.control.python,args:[]} : python();
  const overridden = env.STRATA_CONVERSATION_CACHE_GB === '0';
  const inspect = clear => inspectConversationCache({cwd,env,python:py,path,clear,
    expected:createHash('sha256').update(raw).digest('hex')});
  let info = await inspect(false);
  if (mode !== 'inspect') {
    ensureSafe();
    if (info.busy) throw new Error('Unload this model in all instances before changing the cache.');
    if (mode === 'clear') info = await inspect(true);
    else {
      if (overridden || !info.eligible) throw new Error('This model has custom cache settings or an unsupported backend.');
      const enabled = mode === 'enable';
      if (enabled !== info.enabled) {
        const saved = config.strata_saved_cache_gb;
        const budget = Number.isFinite(saved) && saved > 0 && saved <= 8192 ? saved : 8;
        const next = {...config,conversation_cache_gb:enabled ? budget : 0};
        if (!enabled && info.limitBytes) next.strata_saved_cache_gb = info.limitBytes / 2**30;
        if (enabled) delete next.strata_saved_cache_gb;
        writeModelConfig(path,next);
        raw = readFileSync(path);
        info = await inspect(false);
      }
    }
  }
  unchanged();
  const live = resident();
  const report = live.find(i=>i.metrics?.engine?.conversation_cache_supported!=null)?.metrics.engine;
  return {...info,overridden,version:revision(raw),busy:info.busy||live.length>0,
    supported:report ? Number(report.conversation_cache_supported)===1 : null,
    activeBytes:report ? Number(report.conversation_cache_bytes)||0 : null};
 }
 function settingsFile(model){const {path}=recordFile(model);return {model,path,name:basename(path),...checkRunConfig(readFileSync(path,'utf8')),note:'Changes you make in the file apply the next time the model starts.'};}
 async function openSettingsFile(model,options={}){const info=settingsFile(model);await openTextFile(info.path,options);return info;}
 /* A mistake in the file holds the start back with the line, instead of an engine that dies on it. Warnings (an unknown key) never do. */
 function checkedSettingsConfig(text,so='the model was not started'){const check=checkAndParseRunConfig(text);if(!check.ok)throw new Error(`The settings file for this model has a mistake, so ${so}. ${describeIssues(check.issues,'error').join(' ')}`);return check.config;}
 function settings(model){const {entry,config}=record(model);const values=Object.fromEntries(NATIVE_FIELDS.map(f=>[f.id,config[f.id]??null]));if(typeof values.aliases==='string')values.aliases=values.aliases.split(',').map(v=>v.trim()).filter(Boolean);const companion=companionEngine(config);if(companion){values.ling_mtp=companion.choice(config);values.mtp=null;values[companion.effort]=companion.effortChoice(config);}if(isNemochonk(config)){values.ling_mtp=nemochonkMtpChoice(config);values.mtp=null;values.nemo_effort=nemochonkEffortChoice(config);}if(isGlimmer(config)){values.ling_mtp=glimmerMtpChoice(config);values.mtp=null;values.glimmer_effort=glimmerEffortChoice(config);}if(isDsv41(config)){values.ling_mtp=dsv41MtpChoice(config);values.mtp=null;values.dsv41_effort=dsv41EffortChoice(config);}if(isLing32(config)){values.ling_mtp=ling32MtpChoice(config);values.ling_skip=ling32SkipChoice(config);values.mtp=null;values.thinking=config.thinking??'off';}if(isQwen4(config)){values.q4_mtp=qwen4MtpChoice(config);values.mtp=null;values.effort=qwen4EffortChoice(config);values.q4_loop=qwen4LoopChoice(config);}/* Ling-3.2-Air: the switch shows what the saved model does (its sidecar named and not switched off), and thinking is off unless the file says on */values.sampling=config.sampling??{};values.args=config.args??[];values.env=publicNativeEnv(config.env??{});const activeBackend=config.backend??entry?.backend??snapshot.installed?.engine?.backend??null;return {model,values,mcp:publicMcpServers(config.mcp_servers??config.mcpServers??{}),restartNeeded:true,speedSwitches:speedSwitchRows(config.env??{},{deepseek:!!entry?.retired,arch:config.arch??null,vision:!!config.vision,backend:activeBackend,gpus:snapshot.hardware?.gpus??[]}),expertFlags:expertCatalogFor({arch:config.arch??null,model,backend:activeBackend})};}
 /* The Drafting hint of this model's settings: the size of the drafter DFlash2 would fetch for it (Control's plan with the choice DFlash2); the generic hint when Control does not say. */
 async function settingsHints(model){try{const {path,config}=record(model);if(companionEngine(config))return {ling_mtp:companionEngine(config).family==='glimmer'?'Use the DFlash-2 drafter prepared with this model.':'Use the DSpark-3 drafter prepared with this model.'};if(isHy4Gguf(config))return {drafting:'Choose DFly2.1 or built-in MTP for faster replies. Off disables drafting.'};if(isHy4(config))return {drafting:'DFly2 is Hy4-Flash’s built-in speculative drafter (on by default). Off disables speculative drafting.'};if(isNemochonk(config))return {ling_mtp:'DMTP5 is NemoChonk-Nano-95B-A7B’s drafter: a 1.00 GB file (NemoChonk-Nano-95B-A7B-DMTP5.strata) that setup downloads beside the model and the engine loads at the start. Auto and On draft with it, Off never loads it.',vram_reserve_mib:'The model gets the card’s memory less this number, for other apps. Empty (the default) gives it all of the card.'};if(isInkling(config))return {drafting:'DFlash 2 is Inkling-2-Mini’s drafter: a 0.55 GB file (dflash2.safetensors) that setup downloads beside the model. Without the file the model runs with no drafter. Off disables speculative drafting.'};if(!packaged||typeof control.draftingPlan!=='function')return {};const d=await control.draftingPlan({configPath:path,mode:'dflash2'});return Number(d?.drafter_gb)>0?{drafting:draftingHint(d.drafter_gb)}:{};}catch{return {};}}
 function save(model,{values,mcp,base}){if([...jobs.values()].some(j=>j.state==='running'))throw new Error('Finish the current operation before saving native settings.');const {path,config}=recordToChange(model);if(busy(requests().filter(r=>instances.get(r.instanceId)?.model===model)))throw new Error('Finish this model’s requests before saving its settings.');const patch=validateNativeSettings(values??{},config);const companion=companionEngine(config);let next={...config},lingSkip,q4Loop,nextContext;/* #6772: the panel sends the values it loaded as `base`: only what the person changed in it is written, and an entry added to the file by hand since (an env flag, an argument) stays. Without a base the whole form is written, as before. */let baseValues=null;try{if(base&&typeof base==='object'&&!Array.isArray(base))baseValues=validateNativeSettings(base,config);}catch{baseValues=null;}const changed=key=>!baseValues||!(key in baseValues)||JSON.stringify(patch[key])!==JSON.stringify(baseValues[key]);for(const field of nativeFields())if(field.supported===false&&patch[field.id]!=null&&JSON.stringify(patch[field.id])!==JSON.stringify(config[field.id]))throw new Error(`${field.label} needs a newer native Strata installation. Update it in Settings → About.`);for(const [key,value] of Object.entries(patch)){if(!changed(key))continue;if(key==='context'){if(value!==null)nextContext=value;}else if(key==='env')next.env=restoreNativeEnv(baseValues?mergeEnvChanges(value,baseValues.env??{},config.env??{}):value,config.env??{});else if(key==='ling_skip'){lingSkip=value??'off';}else if(key==='q4_loop'){q4Loop=value??'off';}else if(key==='glimmer_effort'||key==='dsv41_effort'){if(companion?.effort===key){for(const [k,v] of Object.entries(companion.effortPatch(value))){if(v===null)delete next[k];else next[k]=v;}}}else if(key==='nemo_effort'){if(isNemochonk(next)){for(const [k,v] of Object.entries(nemochonkEffortPatch(value??'high'))){if(v===null)delete next[k];else next[k]=v;}}}else if(key==='ling_mtp'){for(const [k,v] of Object.entries(companion?companion.mtp(value):isNemochonk(next)?nemochonkMtpPatch(value):ling32MtpPatch(value))){if(v===null)delete next[k];else next[k]=v;}}else if(key==='effort'&&isQwen4(next)){for(const [k,v] of Object.entries(qwen4EffortPatch(value))){if(v===null)delete next[k];else next[k]=v;}}else if(key==='q4_mtp'){if(isQwen4(next)){for(const [k,v] of Object.entries(qwen4MtpPatch(value??'auto'))){if(v===null)delete next[k];else next[k]=v;}if((value??'auto')!=='dflash2'&&next.drafting==='dflash2')next.drafting='off';}}else if(value===null)delete next[key];else next[key]=value;}if(nextContext!==undefined)next=withContext(next,nextContext);if('vram_reserve_mib' in patch&&changed('vram_reserve_mib')&&!isNemochonk(next)){const base=captureUserArgs(next);const mine=setUserFlag(base,'--vram-reserve-mib',patch.vram_reserve_mib);if(mine.length)next[USER_KEY]=mine;else delete next[USER_KEY];next.args=mine.length&&patch.vram_reserve_mib!==null?mergeUserArgs(next.args??[],mine):setUserFlag(next.args??[],'--vram-reserve-mib',null);delete next.ui_reserve_applied;if(Array.isArray(next.args_written))next.args_written=[...next.args];}if(q4Loop!==undefined&&isQwen4(next)&&QWEN4_LOOP_CHOICES.includes(q4Loop)){const path=qwen4LoopPath(next,repo());if(q4Loop==='on'&&!path)throw new Error(QWEN4_LOOP_MISSING);next=qwen4WithLoop(next,q4Loop,path);}if(lingSkip!==undefined&&isLing32(next))next=ling32WithSkip(next,lingSkip);/* Expert skip: the pair `--skip-tau 0.05` in the args and in user_args (ling32.mjs), nothing at all for Off */if(mcp!==undefined){next.mcp_servers=validateMcpServers(mcp,config.mcp_servers??config.mcpServers??{});delete next.mcpServers;}if(isNemochonk(next))next=nemochonkNormalized(next);writeConfigExact(path,next);return settings(model);}
 /* #12262: Persist Run settings (conversation context, KV precision, low-RAM mode, resource profile, picture reading,
    drafter choice, Expert skip, Loop off, GPU roles & layer split) directly into the model's run config JSON without
    requiring weight-file re-preparation or refusing because the model is currently loaded. */
 function saveRunSettings(model,body={}){
  if([...jobs.values()].some(j=>j.state==='running'))throw new Error('Finish the current operation before saving native settings.');
  if(!body||typeof body!=='object'||Array.isArray(body))throw new Error('Run settings must be an object.');
  const {path,config}=recordToChange(model);
  if(busy(requests().filter(r=>instances.get(r.instanceId)?.model===model)))throw new Error('Finish this model’s requests before saving its settings.');
  let next={...config};
  if(body.context!==undefined){
   const ctx=Number(body.context);
   if(!validContextTokens(ctx))throw new Error('Conversation context: choose a whole number from 1024 to 16777216.');
   next=withContext(next,ctx);
  }
  if(body.kv!==undefined){
   next=withKv(next,body.kv);
  }
  if(body.low_ram!==undefined){
   next=withLowRam(next,body.low_ram);
  }
  if(body.resourceProfile!==undefined){
   if(!['work','performance'].includes(body.resourceProfile))throw new Error('Choose a supported computer use profile.');
   const vision=runtimeVision(next,body.visionUnavailable===true?'no':body.vision);
   const res=resourceSettings(next,snapshot.hardware,body.resourceProfile,modelArena(model),{});
   next={...next,...res,ui_resource_profile:body.resourceProfile};
  }
  if(body.vision!==undefined&&body.visionUnavailable!==true){
   if(!['no','yes','cpu','gpu'].includes(body.vision))throw new Error('Choose a supported picture reading option.');
   next={...next,ui_vision_enabled:body.vision!=='no',ui_vision_device:body.vision==='no'?next.ui_vision_device??'yes':body.vision,ui_vision_chosen:true};
  }
  const companion=companionEngine(next);
  if(body.drafting!==undefined&&!companion&&!isLing32(next)&&!isNemochonk(next)&&!isQwen4(next)){
   const valid=validateNativeSettings({drafting:body.drafting},next).drafting;
   if(!isNativeStrata(next)&&['auto','mtp','dflash2'].includes(valid)&&next.mtp===false)delete next.mtp;
   if(valid===null||valid==='auto')delete next.drafting;
   else next.drafting=valid;
  }
  if(body.ling_mtp!==undefined){
   const valid=validateNativeSettings({ling_mtp:body.ling_mtp},next).ling_mtp;
   if(companion){
    for(const [k,v] of Object.entries(companion.mtp(valid))){if(k===companion.draft)continue;if(v===null)delete next[k];else next[k]=v;}
   }else if(isNemochonk(next)){
    for(const [k,v] of Object.entries(nemochonkMtpPatch(valid))){if(k===NEMOCHONK_DMTP5_KEY)continue;if(v===null)delete next[k];else next[k]=v;}
   }else if(isLing32(next)){
    for(const [k,v] of Object.entries(ling32MtpPatch(valid))){if(k===LING32_MTP_KEY)continue;if(v===null)delete next[k];else next[k]=v;}
   }
  }
  if(body.q4_mtp!==undefined&&isQwen4(next)){
   const valid=validateNativeSettings({q4_mtp:body.q4_mtp},next).q4_mtp??'auto';
   for(const [k,v] of Object.entries(qwen4MtpPatch(valid))){if(k===QWEN4_MTP_KEY)continue;if(v===null)delete next[k];else next[k]=v;}
   if(valid!=='dflash2'&&next.drafting==='dflash2')next.drafting='off';
  }
  if(body.ling_skip!==undefined&&isLing32(next)){
   const valid=validateNativeSettings({ling_skip:body.ling_skip},next).ling_skip??'off';
   next=ling32WithSkip(next,valid);
  }
  if(body.q4_loop!==undefined&&isQwen4(next)){
   const valid=validateNativeSettings({q4_loop:body.q4_loop},next).q4_loop??'off';
   const loopPath=qwen4LoopPath(next,repo());
   if(valid==='on'&&!loopPath)throw new Error(QWEN4_LOOP_MISSING);
   next=qwen4WithLoop(next,valid,loopPath);
  }
  if(body.gpuRoles!==undefined){
   const cards=engineCards(snapshot.hardware?.gpus,snapshot.hardware?.engine_vendor),named=parseRoles(body.gpuRoles);
   if(!named)throw new Error('Choose Main, Helper or Off for each graphics card, with one Main.');
   const known=new Set(cards.map(g=>g.index));
   if(Object.keys(named).some(k=>!known.has(Number(k))))throw new Error('Choose detected graphics cards.');
   const roles=Object.fromEntries(cards.map(g=>[g.index,named[g.index]??'off'])),m=mirrorRoles(roles,cards);
   for(const k of ['gpu','gpu_order','gpu_none','gpu_roles','gpu_cards','hip_ordinal'])delete next[k];
   Object.assign(next,m);
   next.gpus_asked=true;
   const count=Array.isArray(m.gpu)?m.gpu.length:m.gpu_none?0:1;
   if(isNativeStrata(next)){delete next.layer_split;}
   else{
    next.layer_split=count>1?validateNativeSettings({layer_split:body.layerSplit??'auto'}).layer_split:'auto';
    if(next.layer_split!=='auto'&&next.layer_split.split(',').length!==count-1)throw new Error('Choose one layer split point between each pair of GPUs.');
   }
  }else if(body.layerSplit!==undefined&&!isNativeStrata(next)){
   next.layer_split=validateNativeSettings({layer_split:body.layerSplit}).layer_split??'auto';
  }
  if(body.tp!==undefined){
   if(!TP_MODES.includes(body.tp))throw new Error('Choose Auto, On, or Off for tensor parallelism.');
   applyTpMode(next,body.tp,snapshot.hardware);
  }
  if(isNemochonk(next))next=nemochonkNormalized(next);
  writeConfigExact(path,next);
  return {ok:true,model,context:readContextFromConfig(next)??null,restartNeeded:[...instances.values()].some(i=>i.model===model&&i.status==='ready')};
 }
 function previousEngine(){if(packaged)return !!snapshot.engine?.previous;try{const data=snapshot.installed?.data_dir??snapshot.installed?.data_folder;return [join(repo(),'engine/.previous'),data&&join(data,'engine/.previous')].filter(Boolean).some(existsSync)&&readFileSync(join(repo(),'setup.py'),'utf8').includes('--rollback-engine');}catch{return false;}}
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
 /* A folder chosen for a download (Chat review OR Models page review, #10905 / F-19) is local to this install.
    Avoid changing the app or Terminal default just to let Control examine a different drive.
    Control accepts a private Strata subfolder inside an arbitrary picked folder. */
 function chatDownloadArgs(args) {
  if ((args.chatDownload !== true && args.reviewDownload !== true && args.backgroundQueue !== true) || args.data_dir === undefined) return args;
  if (typeof args.data_dir !== 'string' || !isAbsolute(args.data_dir) || /[\r\n\0]/.test(args.data_dir))
   throw new Error('Choose a model folder.');
  let folder;
  try {
   folder = realpathSync(args.data_dir);
   if (!statSync(folder).isDirectory()) throw new Error();
  } catch { throw new Error('That folder does not exist. Check the path, or that the drive is connected.'); }
  const knownDirs = knownFolders().map(f => f.path);
  const isKnown = knownDirs.some(k => (process.platform === 'win32' ? k.toLowerCase() === folder.toLowerCase() : k === folder));
  const curDir = currentModelsFolder();
  const isCur = curDir ? (process.platform === 'win32' ? curDir.toLowerCase() === folder.toLowerCase() : curDir === folder) : false;
  if (!isKnown && !isCur && !/^strata/i.test(basename(folder)) && !existsSync(join(folder, 'models'))) folder = join(folder, 'Strata');
  const existing = existsSync(folder) ? folder : dirname(folder);
  try {
   if (!statSync(existing).isDirectory()) throw new Error();
   accessSync(existing, constants.W_OK | constants.R_OK);
  } catch { throw new Error('Strata cannot write in that folder. Choose a folder you can save files in.'); }
  return { ...args, data_dir: folder };
 }
 const needsReview = args => args.chatDownload === true || args.reviewDownload === true;
 const freeOn = drive => {
  diskSpaceCache.delete(drive);
  return diskSpace(drive)?.free ?? null;
 };
 // The control snapshot can omit the default folder on a packaged install.
 function draftFolder(args, installed) {
  const preferred = args.data_dir ?? installed?.runDataFolder;
  if (preferred) return preferred;
  const folder = needsReview(args) && currentModelsFolder();
  return folder ? nativeDataDirectory(folder) : snapshot.installed?.data_folder ?? null;
 }
 function localInspection(args) {
  return inspectLocalFiles(args,{preview:localPreview,root:currentModelsFolder(),freeOn,record});
 }
 async function checkOwnFiles(job, local) {
  const signal=job.abort.signal;
  let previous=0;
  job.summary=local.mode==='copy'?'Copying model files…':'Verifying model files…';
  emit();
  return verifyLocalFiles(local,{signal,freeOn,progress(file,done,total){
   if(signal.aborted || (done<total && Date.now()-previous<250))return;
   previous=Date.now();
   job.result={install:{running:true,label:job.summary,download:{file,done_gb:done/1e9,total_gb:total/1e9,percent:Math.floor(100*done/total)}}};
   emit();
  }});
 }
 async function plan(args){
  await refresh();
  if(!snapshot.available)throw new Error(snapshot.error);
  if(args.ownFiles && args.ownFiles!=='link')return reviewLocalFiles(await localInspection(args));
  args=await controlDrafter(chatDownloadArgs(customModelArgs(args)));
  return readInstallPlan(args, installArgs(args, false));
 }
 async function readInstallPlan(args, request, local) {
  if (needsReview(args) && isQwen4Family(args.family)) {
   // Setup silently uses the regular table on a build that cannot select
   // BF16. Never submit that substitution for an explicitly reviewed choice.
   const size = snapshot.catalog?.families?.find(f => f.family === args.family)?.sizes?.find(s => s.model === args.model);
   if (args.ple !== request.ple || (args.ple === 'bf16' && !size?.qwen4?.ple_options?.some(p => p.id === 'bf16')))
    throw new Error('The model changed. Review your selection and try again.');
  }
  const result = await tool('strata_install', request);
  if(args.customModelId&&result.plan?.run_id&&result.plan.run_id!==args.customModelId)throw new Error('The saved model files no longer match the selected custom model.');
  /* A chosen drafter that is not on this computer yet is part of the download: its size is listed beside the model's (Control decides; nothing is fetched here). */
  const choice = args.drafting ?? (dflash2Served === true ? 'auto' : undefined);
  if (packaged && !companionFamily(args.family) && !isLing32Family(args.family) && !isNemochonkFamily(args.family) &&
      (!isQwen4Family(args.family) || args.drafting === 'dflash2') &&
      typeof choice === 'string' && typeof control.draftingPlan === 'function') {
   try {
    const size = snapshot.catalog?.families?.find(f => f.family === args.family)?.sizes.find(s => s.model === args.model);
    const here = snapshot.installed?.models?.find(m => m.model === size?.id);
    const d = await control.draftingPlan({ mode: choice, family: args.family ?? null, model: args.model ?? null,
     dataDir: draftFolder(args, here), ...(unloadsRunning(args) ? { unloading: true } : {}) });
    if (d.needed || d.mtp_needed) result.drafting = { needed: true, drafter: d.needed ? 'dflash2' : 'mtp',
     gb: d.needed ? d.gb : d.mtp_gb, line: d.line, ...(d.needed && d.tuned === true ? { tuned: true } : {}) };
   } catch (error) {
    if (needsReview(args)) throw error;
   }
  }
  const setup=needsReview(args) ? installReview(request, result, {
   pickedFolder: args.data_dir !== undefined, freeOn,
  }) : result;
  return args.ownFiles==='link' ? reviewLocalFiles(local??await localInspection(args),setup) : setup;
 }
 /* Which drafter the install prepares: Control's plan decides, as at the load (strata_control/drafting.py, the per-card Auto). The host's own rule said DFlash2 wherever it is
    served, so a card where Auto means the MTP (a 12 GB CUDA card streaming IQ3_S, an RX 9070) was set up without the MTP layer and its first load ran undrafted (QAGUI 0213).
    No plan (an older Control, an error): the old rule (installArgs). A drafter named by the caller (the MTP layer fetch) is kept. */
 async function controlDrafter(args){
  if(!packaged||args.drafter!==undefined||typeof control.draftingPlan!=='function'||companionFamily(args.family)||isNemochonkFamily(args.family)||isLing32Family(args.family)||isQwen4Family(args.family)||(args.family==='hy4-flash'&&isHy4GgufModel(args.model)))return args;   /* a Hy4-Flash GGUF has no DFlash 2 or Qwen draft pack to plan */
  const choice=args.drafting??(dflash2Served===true?'auto':undefined);if(typeof choice!=='string')return args;
  try{const size=snapshot.catalog?.families?.find(f=>f.family===args.family)?.sizes.find(s=>s.model===args.model),here=snapshot.installed?.models?.find(m=>m.model===size?.id);
   const d=await control.draftingPlan({mode:choice,family:args.family??null,model:args.model??null,dataDir:draftFolder(args,here)});
   if(d?.choice==='mtp'||d?.choice==='dflash2')return {...args,drafter:d.choice};}catch{/* the old rule below */}
  return args;
 }
 /* The folder the person picked in the first-run chooser can be the one that holds their GGUF files (or a folder inside it). It is theirs, not a Strata data folder: packs are never made in it, and a Strata folder around it (<Strata>/models/<tag>) is used instead (#3507, #3424). */
 function ownFilesDataFolder(candidate,args){if(!candidate||args.data_dir!==undefined||!args.gguf_dir)return candidate;const same=(a,b)=>{const x=resolve(a),y=resolve(b);return process.platform==='win32'?x.toLowerCase()===y.toLowerCase():x===y;};const inside=(a,b)=>{const rel=relative(resolve(b),resolve(a));return rel===''||(!!rel&&!rel.startsWith('..')&&!isAbsolute(rel));};if(!same(candidate,args.gguf_dir)&&!inside(candidate,args.gguf_dir))return candidate;const models=dirname(resolve(args.gguf_dir)),top=dirname(models);return basename(models).toLowerCase()==='models'&&/strata/i.test(basename(top))?top:undefined;}
 function installArgs(args,confirm){const allowed=['family','model','context','vision','kv','gpu','gpus','gpu_roles','backend','low_ram','port','gguf_dir','gguf_files','prepared_beside','drafter','mtp','tier'];/* #8011/#10912: pass --gpu-roles to setup instead of --gpus so roles and Main/Helper order persist cleanly */if(args.gpuRoles!==undefined&&args.gpu_roles===undefined){const parsed=typeof args.gpuRoles==='string'?args.gpuRoles.trim():args.gpuRoles&&typeof args.gpuRoles==='object'?Object.entries(args.gpuRoles).filter(([k,v])=>/^\d+$/.test(String(k))&&['main','helper','off'].includes(String(v??'').toLowerCase())).map(([k,v])=>`${k}=${String(v).toLowerCase()}`).join(','):'';if(parsed)args={...args,gpu_roles:parsed,gpu:undefined,gpus:undefined};}if(args.gpu_roles!==undefined)args={...args,gpu:undefined,gpus:undefined};/* The word table (PLE) of a Qwen4 kquants build or GSQ-RCO-IQ3_S: default or bf16 (Control's setup --ple; any other word is dropped here). */if(isQwen4Family(args.family)&&['default','bf16'].includes(String(args.ple??'')))allowed.push('ple');/* A custom build (the person's own fine-tune or quantization, named by them): the name is cleaned to a short printable string, never a path, and the build is never matched to the official install of the same size (its own run config is written). */const custom=customLabel(args.custom_label);args={...args,custom_label:custom};if(custom)allowed.push('custom_label');if(isQwen4Family(args.family)&&args.loop==='on'&&!custom)allowed.push('loop');/* A Hy4-Flash GGUF build (AngelSlim's, NVIDIA only): its drafter is the built-in MTP, so the only choice that reaches setup is Off; and a context the person did not pick is left to the engine's own fit (128K, or the largest step the card holds). */const hy4Gguf=args.family==='hy4-flash'&&isHy4GgufModel(args.model);if(hy4Gguf){const off=[args.drafting,args.drafter,args.mtp].some(v=>String(v??'').toLowerCase()==='off');args={...args,drafting:undefined,drafter:off?'off':undefined,mtp:off?'off':undefined,...(args.contextChosen===true?{}:{context:undefined})};}/* One drafter per run: when the choice means DFlash2 the installer does not fetch the MTP layer's ~5 GB (the drafter is fetched by the load); choosing the MTP later fetches the layer once. *//* Ling-3.2-Air: no Qwen draft pack or DFlash 2; its draft layer is the MTP sidecar, and the only choice that reaches setup is `--mtp on|off` (nothing = the family default: on, except on a card of 12 GB or less); a context the person did not pick is the family's 128K. */const ling=isLing32Family(args.family)||isNemochonkFamily(args.family)||companionFamily(args.family)||isQwen4Family(args.family);if(ling){const word=[args.mtp,args.drafting,args.drafter].map(v=>String(v??'').toLowerCase()).find(v=>v==='on'||v==='off'||v==='mtp');args={...args,drafting:undefined,drafter:undefined,mtp:word==='off'?'off':word?'on':undefined};}if(!hy4Gguf&&!ling&&(args.drafter===undefined&&args.drafting!==undefined||args.drafter===undefined&&dflash2Served===true)){const d=resolveDrafter(args.drafting,args.family,dflash2Served,dflash2Split);if(d==='dflash2')args={...args,drafter:'dflash2'};else if(d==='off'&&args.mtp===undefined)args={...args,mtp:'off'};}/* Drafting Off: setup is told `--mtp off`, so it fetches no draft layer (the Mac's setup step too: the Terminal's 1821f298d) */const size=snapshot.catalog?.families?.find(f=>f.family===args.family)?.sizes.find(s=>s.model===args.model);const existing=custom?undefined:snapshot.installed?.models?.find(m=>m.model===size?.id);/* A model adopted from the person's own GGUF folder reports that folder's parent as its data folder: it is theirs, not Strata's, so a second preparation never uses it for the packs. */if(args.gguf_dir===undefined&&existing?.ownGgufDir)args={...args,gguf_dir:existing.ownGgufDir,...(args.gguf_files===undefined&&existing.ownGgufFiles?{gguf_files:existing.ownGgufFiles}:{})};if(typeof args.gguf_dir==='string'&&args.gguf_dir){const u=unwrapConversionDir(args.gguf_dir);if(u.stripped){if(!custom&&basename(dirname(u.dir)).toLowerCase()==='models')args={...args,gguf_dir:undefined};else if(existsSync(u.dir))args={...args,gguf_dir:u.dir};}}if(args.gguf_dir===undefined&&!existing?.ready&&size?.local_files_path&&existsSync(size.local_files_path))args={...args,gguf_dir:size.local_files_path};/* A model that is installed keeps working in the data folder its own run config names (where its pack and draft layer are), whether its files are under it or in the person's own folder: that is never changed or written to the settings from here. Only a folder taken from the app's models folder is the person's choice, and the one the installer is told about. */const own=args.data_dir===undefined?existing?.runDataFolder:undefined;const data=own??nativeDataDirectory(ownFilesDataFolder(args.data_dir??(args.gguf_dir?undefined:existing?.dataFolder)??preferences.downloadDirectory??modelsDirectory?.(),args));if(data&&packaged&&!args.data_dir&&!own)rememberDataFolder(controlSettingsFile(),data);return {...(data?{data_dir:data}:{}),...Object.fromEntries(allowed.filter(k=>args[k]!==undefined).map(k=>[k,args[k]])),/* One card is "gpu", never "gpus" (the installer wants two or more there: "Gpus='0' is not valid", #3203). */...(/^\d{1,2}$/.test(String(args.gpus??''))?{gpu:Number(args.gpus),gpus:undefined}:{}),/* Picture reading is only downloaded when it was asked for (Read pictures); the default stays the smaller download (Hy4-Flash and Inkling-2-Mini default pictures on). */...(packaged&&args.vision===undefined&&!isNativeStrataFamily(args.family)?{vision:'no'}:{}),confirm};}

 function begin(kind,run,metadata={}){if([...jobs.values()].some(j=>j.state==='running'))throw new Error('Finish or cancel the current engine operation first.');const job={id:randomUUID(),kind,state:'running',startedAt:new Date().toISOString(),summary:'Starting…',result:null,error:null,...metadata};for(const [id,old] of jobs)if(jobs.size>=12&&old.state!=='running')jobs.delete(id);jobs.set(job.id,job);emit();void run(job).then(result=>{if(job.state==='running'){const finishedAt=new Date().toISOString();Object.assign(job,{state:'done',summary:result?.summary??'Complete',result,finishedAt});if(job.kind==='update-engine')reconcileEngineJobs({checkedAt:finishedAt,engineCurrent:true,silent:true});}}).catch(error=>{if(job.state==='running')Object.assign(job,{state:'error',error:error.message,summary:error.message,...(error.details?{details:error.details}:{}),finishedAt:new Date().toISOString()});}).finally(()=>{if(['install','remove','models-move','pictures','update-engine','update-strata','rollback','install-engine-file'].includes(job.kind))invalidateDiskSpace();if(job.kind.startsWith('update')||job.kind==='rollback')disconnect();
   if(job.kind==='load'&&job.state==='done'&&unchanged(launchRecords.get(job.model))){emit();return;}
   lastRead=0;emit();void refresh(true);});return state().jobs.find(j=>j.id===job.id);}
 async function watchInstall(job,current){job.summary=current.step??'Resuming preparation status…';job.result={install:current};while(job.state==='running'){await new Promise(r=>setTimeout(r,1500));const result=await tool('strata_install');job.summary=result.summary;job.result=result;emit();if(!result.install?.running){if(result.install?.exit_code!==0)throw new Error(result.install?.error??'Preparation did not finish. Retry to reuse completed files.');return {summary:'Model preparation complete. Load it from Models.'};}}}
 function externalRunning(){return Array.isArray(snapshot.external)?snapshot.external.filter(s=>![...instances.values()].some(i=>i.port===s.port)):[];}
 async function install(job,args){
  if(args.ownFiles)job.abort=new AbortController();
  if(ready)await ready.catch(()=>{});
  if(job.state!=='running')return;
  if(args.ownFiles && args.ownFiles!=='link'){
   const local=await localInspection(args);
   checkInstallConsent(args.reviewKey,reviewLocalFiles(local));
   const canRelink=()=>{
    if(externalRunning().length || [...instances.values()].some(i=>i.model===local.id && i.status!=='error'))
      throw new Error('Unload this model before changing its files.');
    checkRevision(launchRecords.get(local.id),local.revision,readFileSync(local.path,'utf8'));
   };
   if(local.mode==='relink')canRelink();
   const manifest=await checkOwnFiles(job,local);
   if(job.state!=='running')return;
   if(local.mode==='copy')return {summary:'Copy complete. Review the copied files to prepare the model.'};
   canRelink();
   relinkLocalFiles(local,manifest);
   return {summary:'Model files reconnected. Your settings are unchanged.'};
  }
  if(args.ownFiles && (!needsReview(args)||args.moveOnly))throw new Error('Review these files before importing.');
  if (args.catalogId || args.customModelId !== undefined || args.loadAfter) {
   await refresh(true);
   if (job.state !== 'running') return;
   if (!snapshot.available || snapshot.error) throw new Error(snapshot.error || 'Refresh the model list and try again.');
   if (!Array.isArray(snapshot.hardware?.gpus)) throw new Error(GPU_REQUIRED);
  }
  if(args.customModelId!==undefined){
   args=customModelArgs(args);
  }
  const source = snapshot.catalog?.families?.find(f => f.family === args.family);
  const build = source?.sizes?.find(s => s.model === args.model);
  if (args.catalogId && (!build || build.id !== args.catalogId || snapshot.catalog.error ||
      (!args.loadAfter && !args.reviewDownload && snapshot.installed?.models?.some(m => m.model === args.catalogId && m.ready))))
    throw new Error('This version changed. Refresh the model list and try again.');
  if (args.loadAfter || args.catalogId) {
    const reason = backendReason(snapshot.hardware, args.family, args.model, build);
    if (reason) throw new Error(reason);
    if (source?.available === false || (build?.offered === false && !args.customModelId))
      throw new Error(source?.unavailable_reason || build?.offered_note || 'This version is no longer offered.');
    if (args.gpuRoles !== undefined || args.gpus != null || args.gpu != null) {
      const gpus = args.gpus ?? (args.gpu != null ? [args.gpu] : undefined);
      verifyGpuSelection(snapshot.hardware, {...args, gpus}, {});
    }
  }
  if (args.gguf_dir && (!existsSync(args.gguf_dir) || Object.values(args.gguf_files ?? {}).some(file =>
      typeof file !== 'string' || !existsSync(isAbsolute(file) ? file : join(args.gguf_dir, file)))))
    throw new Error('The selected files changed. Check them again before importing.');
  const beforeImport = args.custom_label ? new Set(snapshot.installed?.models?.map(m => m.model)) : null;
  const reviewed = args.moveOnly !== true && needsReview(args);
  // A transfer never authorizes an unload. Avoid replacing a config used by
  // a live instance. Acquisition of a different build can run during chat.
  const background = !args.moveOnly && (args.backgroundQueue === true || reviewed || args.loadAfter !== true || args.drafterOnly);
  const stopApproved = async () => {
   if(background){
    const target=args.customModelId??(args.custom_label?undefined:args.catalogId??build?.id);
    if(!args.drafterOnly&&target&&[...instances.values()].some(i=>i.model===target&&i.status!=='error'))
     throw new Error('Unload this model before replacing its files. Other chats can keep running.');
    return;
   }
   if (externalRunning().length) throw new Error('Stop the native server running outside this UI before preparing files.');
   if (busy(requests().filter(r => instances.has(r.instanceId)))) throw new Error('Finish or cancel requests before preparing model files.');
   // Another window can load a model while Control is planning. Check the
   // identities only once the final preflight has finished.
   if (Array.isArray(args.confirmedUnloads) && [...instances.values()].some(i => i.status !== 'error' &&
       !args.confirmedUnloads.some(item => item.id === i.id && item.model === i.model && item.loadedAt === i.loadedAt)))
    throw new Error('The list of running models changed. Try again.');
   if (Array.isArray(args.confirmedUnloadIds) && [...instances.values()].some(i => i.status !== 'error' && !args.confirmedUnloadIds.includes(i.id)))
    throw new Error('The list of running models changed. Try again.');
   if (args.drafterOnly !== true) for (const id of [...instances.keys()]) await unload(id);
  };
  if (!reviewed) await stopApproved();
  if(job.state!=='running')return;
  /* One engine (owner, 2026-12-14): the first Load of a model that Control moves to the main engine is this install job with ONE step, the move (nothing is downloaded, no setup run, no draft layer fetch), then the model loads. */
  if(args.moveOnly===true)return moveToMain(job,args);
  args=await controlDrafter(chatDownloadArgs(args));if(job.state!=='running')return;
  // Re-read the actual file list before stopping any working models. A stale
  // approval must neither unload a model nor start a different transfer.
  let approvedRequest,currentDraft,local,manifest;
  if (reviewed) {
   if (args.chatDownload === true && !args.reviewDownload && packaged && !isNativeStrataFamily(args.family) && !snapshot.engine?.usable)
    throw new Error('Install a compatible engine to load this model.');
   const request = installArgs(args, false);
   if(args.ownFiles==='link') local=await localInspection(args);
   const current = await readInstallPlan(args, request, local);
   if (job.state !== 'running') return;
   checkInstallConsent(args.reviewKey, current);
   if(local){
    if(externalRunning().length || [...instances.values()].some(i=>i.status!=='error' && i.model===current.plan.run_id))
      throw new Error('Unload this model before changing its files.');
    manifest=await checkOwnFiles(job,local);
    if(job.state!=='running')return;
    checkInstallConsent(args.reviewKey,await readInstallPlan(args,request));
    if(job.state!=='running')return;
    delete job.abort;
   }
   currentDraft=current.drafting;
   approvedRequest = { ...request, confirm: true };
   await stopApproved();
   if (job.state !== 'running') return;
  }
  /* The engine comes with the model: the same job makes sure this PC has a usable engine (none installed, or a newer compatible
     one in the signed feed) through Control's component updater, and shows it in the job's own progress (install.engine, install.parts,
     one combined download total). A failed engine download keeps the model files and ends with a retry message. */
  job.engineAbort=new AbortController();
  const engineStep=!reviewed&&!snapshot.engine?.usable&&args.chatDownload!==true&&args.drafterOnly!==true&&!isNemochonkFamily(args.family)&&!companionFamily(args.family)&&(!isHy4Family(args.family)||isHy4GgufModel(args.model))&&!isInklingFamily(args.family)&&!isLing32Family(args.family)&&!isQwen4Family(args.family)&&packaged&&typeof control.update==='function'?createEngineStep({control,signal:job.engineAbort.signal,onChange:()=>{if(job.rawResult)publish(job.rawResult);else emit();}}):null;
  const publish=r=>{job.rawResult=r;job.summary=r.summary;job.result=engineStep&&r.install?{...r,install:engineStep.merge(r.install)}:r;emit();};
  /* No usable engine on this PC yet (a first run): the engine comes first, then setup. Setup reads the picture reader and the model families
     from the engine folder (step 4); while the engine was still coming it set pictures off, and Qwen3.6 came up text-only (0.2.15 release
     test). An engine that is there already is checked for a newer one beside the download, as before. */
  let engineTask=null;
  if(engineStep&&!(await control.engine().then(e=>!!e?.usable).catch(()=>false))){
   publish({summary:job.summary,install:{running:true,parts:[{kind:'model',name:'Model files',state:'waiting',done_gb:0,total_gb:0}]}});
   engineTask=engineStep.run();
   await engineTask;
   if(job.state!=='running')return;
   // Installing a missing engine can change picture support and disk space.
   if (reviewed) {
    const updated = await readInstallPlan(args, { ...approvedRequest, confirm: false });
    if (job.state !== 'running') return;
    checkInstallConsent(args.reviewKey, updated);
   }
  }
  /* the start call is remembered while it is on its way: a quit meets it (stopInstallForQuit) */
  const request = approvedRequest ?? installArgs(args, true);
  let result;installStart=tool('strata_install',request);try{result=await installStart;}finally{installStart=null;}
  publish(result);

  try{
   let noInstall=0;
   for(;;){
    if(job.state!=='running')return;
    await new Promise(resolve=>setTimeout(resolve,INSTALL_POLL_MS));
    result=await tool('strata_install');
    /* The Control has no install job (its state was not there, the job never began): the poll used to fall through to a default PLAN (no `install` key) and this loop waited for ever (QA: "Plan: install Qwen3.8-Flash-Next IQ3_S ... Nothing was done yet" for 10+ minutes). Three such answers in a row end the job with a plain error the person can retry. */
    if(!result?.install){if(++noInstall>=3)throw new Error('The preparation did not start. Press Download & load again.');continue;}
    noInstall=0;
    publish(result);
    if(result.install&&!result.install.running){
     if(result.install.exit_code!==0)throw new Error(result.install.error??result.summary);
     if(engineTask){job.summary='Model files are ready. Finishing the engine for this PC…';emit();await engineTask;publish(result);}
     await refresh(true);
     /* Re-preparing already has an exact model id. A first import may need the installed label when Control omits run_id. */
     const runId=typeof result.install.run_id==='string'&&result.install.run_id?result.install.run_id:undefined;
     if(args.customModelId&&runId&&runId!==args.customModelId)throw new Error('The prepared files do not match the selected custom model.');
     const customName=customLabel(args.custom_label);
     const matching = customName && !runId && !args.customModelId ? (snapshot.installed?.models ?? []).filter(m =>
       m.custom && m.display_name === customName && !beforeImport?.has(m.model) && (!m.base_family || m.base_family === args.family)) : [];
     const customId = args.customModelId ?? (customName ? runId ?? (matching.length === 1 ? matching[0].model : undefined) : undefined);
     if (customName && !customId) throw new Error('Couldn’t identify the imported model. Check My models before loading.');
     const preparedId = customId ?? args.catalogId ?? build?.id ?? runId ??
       ((result.install.family ?? args.family ?? 'qwen') === 'qwen' ? String(args.model).toLowerCase() : `${args.family}-${String(args.model).toLowerCase()}`);
     if (args.catalogId && runId && runId !== args.catalogId) throw new Error('The prepared files do not match the selected model.');
     if(manifest){
      rememberLocalFiles(recordToChange(preparedId),local,manifest);
      await refresh(true);
     }
     const note=engineStep?.summaryNote();
     const finalResult=engineStep?job.result:result;
     if(note)return {...finalResult,summary:note};
     /* A context the person picked is kept with a marker (ui_context_chosen), so only an old saved 32K, which has no marker, is read as the old default. */
     if(args.contextChosen===true){try{rememberSetting(record(preparedId).path,'ui_context_chosen',true);}catch{/* the install succeeded */}}
     if(job.state!=='running')return;
     if(reviewed&&currentDraft){
      try{
       const rec=recordToChange(preparedId);
       const planned=await draftPlan({model:preparedId,values:{drafting:currentDraft.drafter}},rec.path);
       if(planned?.needed && currentDraft.drafter==='dflash2'){
        if(!Number.isFinite(planned.gb)||planned.gb>currentDraft.gb)throw new Error('Drafter size changed. Review it in Model files.');
        await drafterDownload(job,{model:preparedId,drafting:'dflash2'});
       }
      }catch(error){throw new Error('Model files are ready. '+error.message);}
     }
     if(args.loadAfter===true){
      if(background&&(externalRunning().length||[...instances.values()].some(i=>i.status!=='error')||busy(requests())))
       return {...finalResult,summary:'Download complete. Another model is active. Load from My models when ready.'};
      if(reviewed&&snapshot.installed?.models?.find(m=>m.model===preparedId)?.readiness?.action==='engine')
       return {...finalResult,summary:'Download complete. Choose a compatible engine in Models → Engines.'};
      return loadAfterInstall(job,args,preparedId);
     }
     return finalResult;
    }
   }
  }catch(error){/* A failed model install lets the engine download it started run to its end, so a retry finds the engine (DL99: Qwen3.6's setup stopped
     at step 4 while the engine was still coming, and cancelling it here made every retry fail the same way). Stop still cancels both (cancel()). */
   if(engineTask&&job.state==='running')await engineTask;else job.engineAbort?.abort();
   throw error;}
 }
 /* The load an install job ends with (args.loadAfter): the page's choices (cards, roles, pictures, drafting) go to the Load as they were asked. `model` is the installed run config's id. */
 function loadAfterInstall(job,args,model){const gpusArr=Array.isArray(args.gpus)?args.gpus:typeof args.gpus==='string'?args.gpus.split(',').map(Number).filter(Number.isInteger):args.gpu!==undefined&&Number.isInteger(Number(args.gpu))?[Number(args.gpu)]:undefined;return loadEngine(job,{model,firstLoad:true,...(needsReview(args)?{localOnly:true,confirmedUnloads:[]}:{}),...(args.layerSplit?{layerSplit:args.layerSplit}:{}),...(typeof args.nvlink==='boolean'?{nvlink:args.nvlink}:{}),/* 0.2.33 (QA 0232, 5070): Drafting = DFlash2 chosen before "Download & load" fetches its drafter in this same job (prepareDrafter), instead of the first Load falling back to the MTP; 0.2.34 owner decision "fetch at install": the load that belongs to an INSTALL fetches the drafter its plan picks (Auto included); a plain Load of an installed model still never does (#7918) */downloadDrafter:true,multiple:!!args.multiple,resourceProfile:args.resourceProfile,vision:args.loadVision,...(args.visionUnavailable===true?{visionUnavailable:true}:{}),...(args.gpuRoles!==undefined?{gpuRoles:args.gpuRoles}:gpusArr?.length?{gpus:gpusArr}:{}),...(typeof args.drafting==='string'||(isLing32Family(args.family)&&LING32_SKIP_CHOICES.includes(args.ling_skip))?{values:{...(typeof args.drafting==='string'?{drafting:args.drafting}:{}),...(isLing32Family(args.family)&&LING32_SKIP_CHOICES.includes(args.ling_skip)?{ling_skip:args.ling_skip}:{})}}:{})});}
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
 /* Instances whose server is not known to be the one that was started: after the computer slept, or when another answers on the port. A look that got no answer, or an engine that is held,
    is no reason to refuse a message: the server decides. */
 const unverified = new WeakSet();
 const dispatchable = instance => instance.status==='ready' && instance.phase!=='error' && !unverified.has(instance);
 function rememberLaunch(instance, result) {
  const identity = result?.instance_id;
  if (typeof identity === 'string' && /^[a-f0-9]{32}$/.test(identity)) serverIdentities.set(instance,identity);
  return result;
 }
 function stopOwned(instance) {
  const expectedInstanceId = serverIdentities.get(instance);
  return expectedInstanceId ? control.stop(instance.profile,{ expectedInstanceId }) : control.stop(instance.profile);
 }
 async function unload(id,force=false){const instance=instances.get(id);if(!instance)throw new Error('This model is no longer loaded.');if(!force&&[...jobs.values()].some(j=>j.kind==='benchmark'&&j.state==='running'&&j.instanceId===id))throw new Error('Stop the benchmark before unloading this model.');if(!force&&busy(requests().filter(r=>r.instanceId===id)))throw new Error('Finish or cancel this model’s requests first.');instance.status='unloading';if(instance.profile){try{await stopOwned(instance);}catch(error){if(!force){instance.status='error';instance.error=error.message;emit();throw error;}}}else await stopProcess(processes.get(id));processes.delete(id);instances.delete(id);if(![...instances.values()].some(i=>i.status==='ready')&&timer){clearInterval(timer);timer=null;}try{unlinkSync(instance.configPath);}catch{}if(defaultId===id)defaultId=instances.keys().next().value??null;emit();return state();}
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
  job.summary=row.update.engine?'Updating the Qwen4 engine, then downloading v3…':'Updating to the v3 file…';job.details=undefined;emit();
  let got;
  try{got=await control.modelUpdate({configPath:row.configPath,signal:abort.signal,onEvent:event=>{if(job.state!=='running')return;if(event?.event==='progress'){job.summary=/Qwen4 engine/i.test(String(event.step??''))?'Updating the Qwen4 engine, then downloading v3…':'Updating to the v3 file…';job.details=event.total>1&&event.done<event.total?`${(event.done/1e9).toFixed(2)} of ${(event.total/1e9).toFixed(2)} GB`:undefined;emit();}else if(event?.event==='line'&&/Preparing the model/i.test(String(event.text??''))){job.summary='Preparing the model for the new file…';job.details=undefined;emit();}}});}
  finally{job.abort=undefined;}
  await refresh(true);
  if(job.state!=='running')return;
  if(got?.updated!==true)throw new Error(got?.note||'The update did not finish. Nothing was changed.');
  return {summary:'Updated to the v3 file. Load the model from Models.'};}
 async function removeModel(job,args){if(!safeId(args.model))throw new Error('Choose an installed model.');
  if(externalRunning().length)throw new Error('Stop the native server running outside this UI before deleting a model.');
  for(const instance of [...instances.values()].filter(i=>i.model===args.model)){if(busy(requests().filter(r=>r.instanceId===instance.id)))throw new Error('Finish or cancel requests before deleting this model.');await unload(instance.id);}
  /* A custom build is a reference to the person's own files: only Strata's run config is removed (Control does it), the model files stay where they are. */
  const row=(snapshot.installed?.models??[]).find(m=>m.model===args.model);
  const customRow=row?.custom===true?row:undefined;
  job.summary=customRow?'Removing from Strata…':'Deleting downloaded files…';emit();
  let result;
  try{
   result=await tool('strata_remove',{model:args.model,confirm:true});
  }catch(error){
   if(!isMissingDriveError(error?.message??error)||!dropOrphanedRunConfig(row,repo()))throw error;
   result={summary:'Removed from Strata. Its model files were already missing.',plan:{remove:[],gb:0}};
  }
  if(result.failed?.length){
   if(!(result.failed.every(isMissingDriveError)&&dropOrphanedRunConfig(row,repo())))
    throw new Error(`Some files could not be removed: ${result.failed.slice(0,3).join('; ')}`);
  }
  await refresh(true);
  /* Verify it is really gone: the model must no longer be listed as installed, and the files the plan named must not exist. */
  if(snapshot.error || !snapshot.installed || snapshot.installed.models.some(m => m.model === args.model))
    throw new Error('Couldn’t confirm removal. Refresh My models and check the files before trying again.');
  const still=(result.plan?.remove??[]).map(i=>i.path).filter(p=>{try{return existsSync(p);}catch{return false;}});
  if(still.length)throw new Error(`Some files could not be removed: ${still.slice(0,3).map(p=>basename(p)).join('; ')}`);
  return {summary:result.summary??(customRow?'Removed from Strata. Your model files were left in place.':'Deleted'),removed:result.plan?.gb??null};}
 /* The configuration a load starts the engine with (before its port and key): the saved model config, the user's choices and the resource profile. The tuner measures exactly this, so a saved tuning belongs to the same choices a load makes. */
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
  /* `visionUnavailable`: this engine has no picture reader, so the run goes without pictures but nothing is saved: the model's own setting stays what the person had (it used to save "off", and the model stayed off after the engine got the reader). */
  const noReader=args.visionUnavailable===true;
  const vision=runtimeVision(config,noReader?'no':args.vision);
  const visionPreferences=args.vision!==undefined&&!noReader?{ui_vision_enabled:args.vision!=='no',ui_vision_device:args.vision==='no'?config.ui_vision_device??'yes':args.vision,ui_vision_chosen:true}:{};/* ui_vision_chosen: this choice was made with a reader present (0.2.14); an older off without it may be the one 0.2.9 saved when the engine had no reader */
  /* The engine options the person set by hand (user_args, and what they wrote into "args" since the last write) go over everything the app generates, and an
     explicit GPU-memory reserve (the Expert setting, user_args, a value they wrote) is never replaced by the safety default (#3215 #3270 #3216). */
  const values0=args.values??{},cleared='vram_reserve_mib' in values0&&(values0.vram_reserve_mib===null||values0.vram_reserve_mib===''),base0=cleared?{...config,vram_reserve_mib:undefined,[USER_KEY]:setUserFlag(config[USER_KEY],'--vram-reserve-mib',null)}:config;
  let mine=captureUserArgs(base0);const asked=cleared?null:reserveChoice({...base0,[USER_KEY]:mine},snapshot.hardware,values0).asked;
  if(asked!==null)mine=setUserFlag(mine,'--vram-reserve-mib',asked);
  const resources=args.resourceProfile?resourceSettings({...base0,[USER_KEY]:mine,vision},snapshot.hardware,args.resourceProfile,modelArena(args.model),values0):null;
  const cfg={...config,...visionPreferences,...(args.contextChosen===true?{ui_context_chosen:true}:{}),...(resources?{...resources,ui_resource_profile:args.resourceProfile}:{}),host:'127.0.0.1',open_browser:false,...validateNativeSettings(args.values??{},config),vision};
  /* The app's suggested cards only fill a gap: a model whose settings file already names its GPUs ("gpu": [1, 0], with "gpu_order": "as_given") keeps them (#3256). A card the person picked in the screen always wins. */
  const namedInFile=((Array.isArray(config.gpu)?config.gpu.length>0:config.gpu!==undefined&&config.gpu!==null&&config.gpu!=='')||!!config.gpu_roles);
  /* Roles chosen in the screen (Main / Helper / Off per card, gpu-roles.mjs): the card list is the roles' mirror - Helpers first, the Main card LAST, Off cards left out - with "gpu_roles" beside it. At least one usable card must remain on. */
  const nativeEp=isNativeStrata(cfg);
  if(args.gpuRoles!==undefined){const cards=engineCards(snapshot.hardware?.gpus,snapshot.hardware?.engine_vendor),named=parseRoles(args.gpuRoles);if(!named)throw new Error('Choose Main, Helper or Off for each graphics card, with one Main.');const known=new Set(cards.map(g=>g.index));if(Object.keys(named).some(k=>!known.has(Number(k))))throw new Error('Choose detected graphics cards.');const roles=Object.fromEntries(cards.map(g=>[g.index,named[g.index]??'off'])),m=mirrorRoles(roles,cards);for(const k of ['gpu','gpu_order','gpu_none','gpu_roles','gpu_cards','hip_ordinal'])delete cfg[k];Object.assign(cfg,m);const count=Array.isArray(m.gpu)?m.gpu.length:m.gpu_none?0:1;if(nativeEp){delete cfg.layer_split;}else{cfg.layer_split=count>1?validateNativeSettings({layer_split:args.layerSplit??'auto'}).layer_split:'auto';if(cfg.layer_split!=='auto'&&cfg.layer_split.split(',').length!==count-1)throw new Error('Choose one layer split point between each pair of GPUs.');}}
  else   if(args.gpus!==undefined&&!(args.gpusFromRecommendation&&namedInFile)){const detected=new Set(engineCards(snapshot.hardware?.gpus,snapshot.hardware?.engine_vendor).filter(g=>g.usable!==false).map(g=>g.index));if(!Array.isArray(args.gpus)||!args.gpus.length||new Set(args.gpus).size!==args.gpus.length||args.gpus.some(g=>!Number.isInteger(g)||!detected.has(g)))throw new Error('Choose distinct detected GPUs. CPU-only text inference is not supported by this native adapter.');cfg.gpu=args.gpus.length===1?args.gpus[0]:args.gpus;for(const k of ['gpu_roles','gpu_cards','gpu_none'])delete cfg[k];delete cfg.hip_ordinal;if(nativeEp){delete cfg.layer_split;}else{cfg.layer_split=args.gpus.length>1?validateNativeSettings({layer_split:args.layerSplit??'auto'}).layer_split:'auto';if(cfg.layer_split!=='auto'&&cfg.layer_split.split(',').length!==args.gpus.length-1)throw new Error('Choose one layer split point between each pair of GPUs.');}}
  if(!isNativeStrata(cfg)&&cfg.vram_reserve_mib!==undefined&&cfg.vram_reserve_mib!==null){cfg.args=[...(cfg.args??[])];const at=cfg.args.indexOf('--vram-reserve-mib');if(at>=0)cfg.args.splice(at,2);cfg.args.push('--vram-reserve-mib',String(cfg.vram_reserve_mib));}
  /* Ling-3.2-Air's Expert skip (a Load's values, the Models page): Medium = `--skip-tau 0.05` as the person's option (it survives setup and every later Load), Off = no pair anywhere; no choice in the Load leaves the saved config as it is (the default start is unchanged). */
  if(isLing32(cfg)&&cfg.ling_skip!==undefined){if(LING32_SKIP_CHOICES.includes(cfg.ling_skip)){mine=setUserFlag(mine,LING32_SKIP_FLAG,cfg.ling_skip==='medium'?LING32_SKIP_MEDIUM:null);cfg.args=withoutLing32Skip(cfg.args);}delete cfg.ling_skip;}else if(!isLing32(cfg))delete cfg.ling_skip;
  const activeGpuCount=Array.isArray(cfg.gpu)?cfg.gpu.length:cfg.gpu_none?0:(cfg.gpu!==undefined&&cfg.gpu!==null&&cfg.gpu!==''?1:0);
  if(typeof args.nvlink==='boolean'){
   if(args.nvlink===false)mine=stripFlagPair(mine,'--peer-device');
   applyNvlinkPeer(cfg,args.nvlink&&activeGpuCount>=2);
  }else if(config.ui_nvlink===true&&activeGpuCount>=2){
   applyNvlinkPeer(cfg,true);
  }
  if(!tpSupportedFor(cfg,snapshot.hardware)){
   mine=stripFlagPair(mine,'--tp');
   applyTpMode(cfg,'auto',snapshot.hardware);
  }else if(TP_MODES.includes(args.tp)){
   mine=stripFlagPair(mine,'--tp');
   applyTpMode(cfg,activeGpuCount>=2?args.tp:'auto',snapshot.hardware);
  }else if(TP_MODES.includes(config.ui_tp)&&config.ui_tp!=='auto'&&activeGpuCount>=2){
   applyTpMode(cfg,config.ui_tp,snapshot.hardware);
  }
  if(mine.length){cfg.args=mergeUserArgs(cfg.args??[],mine);cfg[USER_KEY]=mine;}else delete cfg[USER_KEY];
  if(cfg.vision){if(cfg.vision_tokens!=null)cfg.vision={...cfg.vision,max_tokens:cfg.vision_tokens};if(cfg.vision_min_tokens!=null)cfg.vision={...cfg.vision,min_tokens:cfg.vision_min_tokens};}cfg.mcp={...(cfg.mcp??{}),...(cfg.mcp_timeout_s!=null?{timeout_s:cfg.mcp_timeout_s}:{}),...(cfg.mcp_max_rounds!=null?{max_rounds:cfg.mcp_max_rounds}:{}),...(cfg.mcp_max_result_chars!=null?{max_result_chars:cfg.mcp_max_result_chars}:{})};
  // A deliberate run-settings choice supersedes the older MTP master switch.
  if(!nativeEp && cfg.mtp===false && ['auto','mtp','dflash2'].includes(values0.drafting))delete cfg.mtp;
  /* The model's own choices win over what setup wrote into the arguments: "Draft layer (MTP)" off leaves --mtp out of every start, and a picture reading that is off leaves --vision out (setup writes both again whenever it runs; the saved settings are applied here, on every load). */
  // Hy4 GGUF records mtp:false for a working DFly run. Only the drafting choice disables DFly.
  if(isHy4Gguf(cfg)&&args.onceWithout!=='drafting'){
   const word=values0.drafting??config.drafting;
   if(word && ['auto','dfly','dfly2.1','mtp','off'].includes(word)){
    const want=normalizeHyDraft(word);
    const currentDraft=normalizeHyDraft(flagValue(cfg.args,'--draft'));
    const hasDfly=currentDraft==='dfly2.1'&&!!flagValue(cfg.args,'--draft-model');
    if(values0.drafting!==undefined||want==='off'||want==='auto'||(want==='mtp'&&!cfg.args?.includes('--mtp'))||
       (want==='dfly2.1'&&!hasDfly))applyHyDraft(cfg,repo(),word);
    cfg.mtp=cfg.drafting==='mtp';
    if(cfg.drafting!=='off'&&!cfg.mtp)delete cfg.mtp;
   } else if(!word&&cfg.mtp===false&&normalizeHyDraft(flagValue(cfg.args,'--draft'))==='dfly2.1'&&flagValue(cfg.args,'--draft-model')){
    delete cfg.mtp;
   }
  }
  if((cfg.mtp===false||cfg.drafting==='off')&&Array.isArray(cfg.args))cfg.args=withoutDraftLayer(cfg.args);
  if((cfg.mtp===false||cfg.drafting==='off')&&isHy4Gguf(cfg)&&Array.isArray(cfg.args))cfg.args=withoutHy4GgufDrafting(cfg.args);   /* a Hy4-Flash GGUF also drafts with --draft-tokens N (or Dfly): all of it goes */
  /* The Qwen engine's --vision stands alone, so it goes (with a picture word after it, if an older file has one); Hy4-Flash & Inkling-2-Mini pass --vision <shard.strata> directly in args and keep it unless pictures are turned off. */
  if(isNativeStrata(cfg)){if((noReader||args.vision==='no'||(args.vision===undefined&&config.ui_vision_enabled===false))&&Array.isArray(cfg.args))cfg.args=withoutNativeStrataVision(cfg,cfg.args);}
  else if(!cfg.vision&&Array.isArray(cfg.args))cfg.args=withoutVisionFlag(cfg.args);
  applyCompanionOptions(cfg, noReader ? 'no' : args.vision, snapshot.hardware, repo());
  if (isHy4Gguf(cfg) && hy4VisionShard(cfg) && ['cpu', 'gpu', 'yes'].includes(args.vision)) {
    cfg.vision_mode = args.vision === 'yes' ? 'auto' : args.vision;
    cfg.args = setUserFlag(cfg.args, '--vision-mode', cfg.vision_mode === 'auto' ? null : cfg.vision_mode);
  }
  if (isNemochonk(cfg) && (noReader || args.vision !== undefined)) {
    const planned = !args.gpuRoles && (!args.gpus || args.gpusFromRecommendation) ?
      snapshot.catalog?.families?.find(f => f.family === 'nemochonk')?.sizes?.find(s => s.id === args.model)?.nemochonk?.vision_device : null;
    const choice = args.vision === 'yes' && ['cpu', 'gpu'].includes(planned) ? planned : args.vision;
    for (const [k,v] of Object.entries(nemochonkVisionPatch(noReader ? 'no' : choice, nemochonkPicturesCard(snapshot.hardware, cfg)))) {
      if (v === null) delete cfg[k]; else cfg[k] = v;
    }
  }
  if(isNemochonk(cfg)&&!noReader&&args.vision!=='no'&&!(args.vision===undefined&&config.ui_vision_enabled===false)){Object.assign(cfg,nemochonkVisionSync(cfg,nemochonkPicturesCard(snapshot.hardware,cfg)));}   /* a pack reads --vision FILE --vision-mode cpu|gpu, a GGUF --mmproj; the keys say the same (serve rebuilds from them) */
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
  if(isLing32(cfg)&&cfg.ling_mtp!==undefined){if(cfg.ling_mtp!==null)for(const [k,v] of Object.entries(ling32MtpPatch(cfg.ling_mtp))){if(v===null)delete cfg[k];else cfg[k]=v;}delete cfg.ling_mtp;}   /* the Draft layer menu of the Models page (a Load's values) or the settings: off / on / auto */
  if(isQwen4(cfg)){if(cfg.mtp===false)delete cfg[QWEN4_MTP_KEY];else if(cfg.mtp===true&&!cfg[QWEN4_MTP_KEY]){const at=(cfg.args??[]).findIndex(a=>a==='--native'||a==='--model'),model=at>=0?cfg.args[at+1]:null,side=model?join(dirname(resolve(repo(),model)),QWEN4_MTP_FILE):null;if(side&&existsSync(side))cfg[QWEN4_MTP_KEY]=side;}}
  if(isLing32(cfg)){if(cfg.mtp===false)delete cfg[LING32_MTP_KEY];else if(cfg.mtp===true&&!cfg[LING32_MTP_KEY]){const at=(cfg.args??[]).indexOf('--model'),model=at>=0?cfg.args[at+1]:null,side=model?join(dirname(resolve(repo(),model)),LING32_MTP_FILE):null;if(side&&existsSync(side))cfg[LING32_MTP_KEY]=side;}}
  for(const arg of cfg.args??[])if(arg.endsWith('.gguf')&&!existsSync(resolve(repo(),arg)))throw new Error('An engine argument names a missing GGUF. Restore the saved arguments or repair the files.');
  for(const arg of cfg.args??[])if(isNativeStrata(cfg)&&arg.endsWith('.strata')&&!existsSync(resolve(repo(),arg)))throw new Error(isInkling(cfg)?'An Inkling-2-Mini file is missing. Restore the saved arguments or download the model again.':isLing32(cfg)?'A Ling-3.2-Air file is missing. Restore the saved arguments or download the model again.':isNemochonk(cfg)?'A NemoChonk-Nano-95B-A7B file is missing. Restore the saved arguments or download the model again.':isQwen4(cfg)?'A Qwen4-35B-A3B file is missing. Restore the saved arguments or download the model again.':'A Hy4-Flash file is missing. Restore the saved arguments or download the model again.');
  /* The app's own choice of request slots (4, fewer where the card has no room) is part of the configuration, so a tune measures the engine a load will start: slots take VRAM from the expert cache. */
  const parallelHardware=()=>snapshot.hardware?.gpus?.length?snapshot.hardware:{...snapshot.hardware,gpus:hardwareProbe()??[]};
  const parallelChoice=!companionEngine(cfg)&&!isNemochonk(cfg)&&packaged&&!isHy4(cfg)&&!isLing32(cfg)&&!isQwen4(cfg)?chooseParallel({config:cfg,values:args.values??{},drafter,hardware:parallelHardware()}):null;
  let parallelNote=null;
  /* The agent asks for long answers (a thinking model can use most of the window): let the engine clamp the output to what is left of the context instead of refusing the request. */
  if(packaged&&cfg.fit_max_tokens===undefined)cfg.fit_max_tokens=true;
  /* Keep reasoning-effort overrides at the trailing turn (#458 / #7241) so switching thinking effort mid-chat never flushes the cached conversation prefix, and pin Inkling's shared system prefix across sessions. */
  if(cfg.effort_position===undefined)cfg.effort_position='end';
  if(isInkling(cfg)&&cfg.env?.STRATA_INKLING_SHARED_PREFIX===undefined)cfg.env={...(cfg.env??{}),STRATA_INKLING_SHARED_PREFIX:'1'};
  if(isNemochonk(cfg)){
   const slots=nemochonkParallelFor(cfg,parallelHardware());
   if(slots!==undefined){
    cfg.parallel=slots;
    // Python replays user_args after parallel. Clamp both aliases on this launch only.
    if(mine.includes('--parallel')||mine.includes('--batch')){
     const normalize=a=>setUserFlag(setUserFlag(a,'--batch',null),'--parallel',slots);
     cfg.args=normalize(cfg.args);cfg[USER_KEY]=normalize(mine);
    }
   }
  }
  if(isQwen4(cfg)&&cfg.parallel!==undefined){const plan=qwen4RunsOnMainEngine(cfg)?qwen4ParallelPlan(cfg,snapshot.hardware,cfg.parallel):null;const slots=qwen4ParallelFor(cfg);if(slots===undefined)delete cfg.parallel;else cfg.parallel=plan?Math.min(slots,plan.maxSlots):slots;}   /* S3 (#10041): preserve saved Qwen4 parallel on main engine (clamped to VRAM fit), drop only when Loop is on or retired strata-q4-lite */
  if(parallelChoice){const applied=applyParallel(cfg,parallelChoice);for(const k of Object.keys(cfg))if(!(k in applied.cfg))delete cfg[k];Object.assign(cfg,applied.cfg);parallelNote=applied.note;}
  /* One slot: the engine parks the chat in host RAM before a helper request would overwrite it (#7620; slot-cache-policy.mjs). Serve passes it to an engine that has the option. */
  if(isInkling(cfg)){const mib=slotCacheMib({parallel:cfg.parallel,ramGb:snapshot.hardware?.ram_gb,configured:cfg.slot_cache_mib});if(mib>0)cfg.slot_cache_mib=mib;}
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
  /* #6469 / S3: keep prompt cache checkpoints spaced geometrically back through long agent chats on Flash-Next/Gyro and Qwen4 main-engine models so compaction resumes near the cut. */
  if((!isNativeStrata(launch)||qwen4RunsOnMainEngine(launch))&&Array.isArray(launch.args)){
   const spread=launch.prompt_cache_spread===false?false:launch.prompt_cache_spread===true?true:mine.includes('--prompt-cache-spread')?true:promptCacheSpread().enabled;
   if(spread)launch.args=withPromptCacheSpread(launch.args);
   else if(launch.prompt_cache_spread===false)launch.args=withoutPromptCacheSpread(launch.args);
  }
  return {cfg:launch,resources,visionPreferences,parallelChoice,parallelNote};
 }
 /* One drafter per run. Control (strata_control/drafting.py) says which one this load runs and whether its file is on this computer: the plan of the saved model file with the choice the Load carries. */
 /* The engines this Load is about to unload (the load below unloads every instance unless it adds one beside them): their graphics memory is given back before the new engine starts, so Control must not count it as busy memory when it asks whether the all-cards split engine fits (`--engines-unloading`; the Terminal does the same, Runner.card_probe). A model added beside the others (`multiple`) keeps their memory busy. */
 function unloadsRunning(args){return instances.size>0&&args?.multiple!==true;}
 // Inspect only the selected installation. No inventory scans, feed calls or writes on a normal load.
 async function drafterOptions({model, expectedRevision, gpus} = {}){
  const {path, config}=record(model);
  const check=()=>{if(expectedRevision!=null)checkRevision(launchRecords.get(model),expectedRevision,readFileSync(path,'utf8'));};
  check();
  if(companionEngine(config))return companionList(config,companionEngine(config),repo());
  if(isHy4Gguf(config))return hyDraftList(config,repo());
  if(!packaged||!control.draftingPlan||isHy4(config)||isLing32(config)||isNemochonk(config))return {options:[]};
  const cards=Array.isArray(gpus)&&gpus.length<=32&&gpus.every(n=>Number.isSafeInteger(n)&&n>=0)?gpus:undefined;
  const plan=await withPlanFile({gpus:cards},path,configPath=>control.draftingPlan({configPath,mode:'auto',options:true}));
  check();
  if(isInkling(config))return draftList([{id:'dflash2',state:plan.needed?'download':plan.ready?'ready':'unavailable',gb:plan.gb}],['dflash2'],plan.drafter);
  return draftList(plan.options,['mtp','dflash2'],plan.drafter);
 }
 async function draftPlan(args,configFile,{noSplit=false}={}){
  if(!packaged||typeof control.draftingPlan!=='function')return null;
  try{const c0=readJson(configFile),q4Df2=isQwen4(c0)&&(args?.values?.q4_mtp==='dflash2'||args?.values?.drafting==='dflash2'||(args?.values?.q4_mtp===undefined&&args?.values?.drafting===undefined&&String(c0?.drafting??'').toLowerCase()==='dflash2'));if(isNemochonk(c0))return null;if(companionEngine(c0))return null;if(isLing32(c0)||(isQwen4(c0)&&!q4Df2))return null;}catch{/* Ling-3.2-Air: no Qwen draft pack either, its draft layer is the MTP sidecar */}try{if(isHy4Gguf(readJson(configFile)))return null;}catch{/* an unreadable file is the plan's own business */}   /* a Hy4-Flash GGUF drafts with its built-in MTP: no DFlash 2 / Qwen draft pack to fetch or plan */
  const asked=args.values?.drafting!==undefined?args.values.drafting:(args.values?.q4_mtp==='dflash2'?'dflash2':undefined);
  try{return await withPlanFile(args,configFile,planFile=>control.draftingPlan({configPath:planFile,...(asked===undefined?{}:{mode:asked===null?'auto':asked}),...(noSplit?{noSplit:true}:{}),...(unloadsRunning(args)?{unloading:true}:{})}));}catch{return null;}
 }
 /* The plan is for the cards this Load uses: the screen's own card choice goes over the ones the saved settings name (the all-cards split engine needs two or more). `use` gets the file to hand to Control; a temporary one is removed after. */
 async function withPlanFile(args,configFile,use){
  let planFile=configFile,temporary=null;
  const cards=Array.isArray(args.gpus)&&args.gpus.length&&args.gpus.every(Number.isInteger);
  const preset=args.values?.drafting==='auto'?readJson(configFile):null;
  const enabling=preset?.mtp===false&&!isNativeStrata(preset);
  if(cards||enabling){
   const work=join(directory,'native-instances');
   mkdirSync(work,{recursive:true});
   const copy={...(preset??readJson(configFile))};
   if(cards)copy.gpu=args.gpus.length===1?args.gpus[0]:args.gpus;
   if(enabling)delete copy.mtp;
   temporary=join(work,'drafting-plan-'+randomUUID()+'.json');
   try{writeFileSync(temporary,JSON.stringify(copy),{mode:0o600});}
   catch(error){rmSync(temporary,{force:true});throw error;}
   planFile=temporary;
  }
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
 function rememberDrafting(args,cfg,configFile){
  const asked=args.values?.drafting,engine=companionEngine(cfg);
  if(isQwen4(cfg)&&args.values?.q4_mtp!==undefined){
   const q4Choice=args.values.q4_mtp;
   for(const [k,v] of Object.entries(qwen4MtpPatch(q4Choice??'auto')))rememberSetting(configFile,k,v);
   if(q4Choice!=='dflash2'&&savedNow(configFile)?.drafting==='dflash2')rememberSetting(configFile,'drafting','off');
  }else if(engine&&args.values?.ling_mtp!==undefined){
   for(const [key,value] of Object.entries(engine.mtp(args.values.ling_mtp)))if(key!==engine.draft)rememberSetting(configFile,key,value);
  }else if(asked!==undefined){
   if(!isNativeStrata(cfg)&&['auto','mtp','dflash2'].includes(asked)&&savedNow(configFile)?.mtp===false)rememberSetting(configFile,'mtp',null);
   rememberSetting(configFile,'drafting',asked===null||asked==='auto'?null:asked);
  }
 }
 async function prepareDrafter(job,args,cfg,configFile,drafts,{noSplit=false}={}){
  if(args.onceWithout==='drafting')return;
  try{rememberDrafting(args,cfg,configFile);}catch{/* this start has the choice all the same; keepChoices tries again and says it */}
  const asked=args.values?.drafting===undefined&&isQwen4(cfg)&&args.values?.q4_mtp==='dflash2'?'dflash2':args.values?.drafting;
  /* Only the Models screen's own Load passes the choice (its dialog has listed the download): a restart, a tuning run or any other load leaves `asked` undefined and never fetches; the model then starts with the drafter that is on this computer and says why. */
 if(!packaged||typeof control.draftingFetch!=='function'||asked===undefined||drafts?.needed!==true||args.downloadDrafter!==true)return;
  const work=join(directory,'native-instances');mkdirSync(work,{recursive:true});const probe=join(work,'drafting-'+randomUUID()+'.json');
  try{
   writeFileSync(probe,JSON.stringify(cfg),{mode:0o600});
   job.engineAbort??=new AbortController();
   if(job.state==='running'){drafterDownloadStart(job,drafts);emit();}
   await control.draftingFetch({configPath:probe,mode:cfg.drafting??'auto',...(noSplit?{noSplit:true}:{}),...(unloadsRunning(args)?{unloading:true}:{}),signal:job.engineAbort.signal,onEvent:drafterProgress(job,emit)});
   if(job.state==='running'){job.summary='Loading the model…';job.details=undefined;emit();}
   return true;
  }catch(error){if(job.state==='running'){job.drafterNote=error.message;job.summary=drafts.mtp_here===false?'The DFlash2 drafter could not be downloaded, so the model starts without a drafter. Loading the model…':'The DFlash2 drafter could not be downloaded. The model starts with the draft layer instead. Loading the model…';emit();}}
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
  const kind=drafts.needed?'dflash2':'mtp';
  if(!ignoreDeclined&&offerDeclined(config,kind)&&asked!==kind)return null;
  if(drafts.needed===true)return {kind:'dflash2',gb:Number(drafts.gb)||null};
  if(drafts.mtp_needed===true)return {kind:'mtp',gb:Number(drafts.mtp_gb)||5.2};
  return null;
 }
 async function drafterDownload(job,args){
  if(!safeId(args.model))throw new Error('Choose an installed model.');
  const {path:configFile}=recordFile(args.model);let config=readJson(configFile);
  const checkTarget=()=>{if(args.expectedRevision!=null)checkRevision(launchRecords.get(args.model),args.expectedRevision,readFileSync(configFile,'utf8'));};
  checkTarget();
  if(args.drafting!=null&&!['mtp','dflash2'].includes(args.drafting))throw new Error('Choose a supported drafter.');
  if(companionEngine(config)||isHy4(config))throw new Error('Prepare the companion file with this model.');
  const cards=Array.isArray(args.gpus)&&args.gpus.length<=32&&args.gpus.every(n=>Number.isSafeInteger(n)&&n>=0)?args.gpus:undefined;
  const own={model:args.model,multiple:true,gpus:cards,...(args.vision!==undefined?{vision:args.vision}:{})};
  const chosen=['dflash2','mtp'].includes(args.drafting)?args.drafting:undefined;
  if(chosen)own.values={drafting:chosen};
  const getPlan=async()=>{
   if(chosen==='mtp'&&isQwen4(config)){
    return withPlanFile(own,configFile,configPath=>control.draftingPlan({configPath,mode:'mtp'}));
   }
   return await draftPlan(own,configFile)??(isQwen4(config)&&!chosen?await qwen4RepairPlan(own,configFile):null);
  };
  const drafts=await getPlan();
  checkTarget();
  if(!drafts)throw new Error('Could not check the draft layer. Review the model files.');
  if(chosen&&((chosen==='mtp'&&drafts.needed)||(chosen==='dflash2'&&drafts.mtp_needed)))
   throw new Error('The available drafter changed. Review the model files.');
  if(args.reviewedGb!==undefined&&args.reviewedGb!==(drafts.needed?drafts.gb:drafts.mtp_gb))
   throw new Error('The download size changed. Review the model files.');
  if(!chosen)tryRemember(configFile,'ui_drafter_offer',null);
  if(drafts.needed!==true&&drafts.mtp_needed!==true){
   if(chosen&&drafts.drafter!==chosen)throw new Error('This drafter is unavailable for the selected model and cards.');
   for(const instance of instances.values())if(instance.model===args.model){
    if(!chosen||instance.drafterOffer?.kind===chosen)instance.drafterOffer=null;
    if(!chosen||instance.drafterMissing?.kind===chosen)instance.drafterMissing=null;
   }
   emit();
   return {summary:'The draft layer is already on this computer.'};
  }
  let got=false;
  if(drafts.mtp_repair===true&&drafts.mtp_needed===true&&chosen!=='mtp')got=await repairMtpLayer(job,own,config,drafts.mtp_gb===0);
  else if(drafts.mtp_needed===true)got=await installMtpLayer(job,own,config,{keepRunning:true});
  else if(chosen==='dflash2'){
   // An explicit choice must never run the Auto fetch or overwrite a working preset.
   job.engineAbort??=new AbortController();
   drafterDownloadStart(job,drafts);emit();
   await withPlanFile(own,configFile,configPath=>control.draftingFetch({configPath,mode:chosen,signal:job.engineAbort.signal,onEvent:drafterProgress(job,emit)}));
   got=true;
  }
  else{config=readJson(configFile);got=await fetchAutoDrafter(job,own,configFile,{...drafts,needed:true},{after:'Downloading the drafter…'})||await (async()=>{try{await prepareDrafter(job,{...own,values:{drafting:chosen??config.drafting??null},downloadDrafter:true},config,configFile,drafts);return true;}catch{return false;}})();}
  if(job.state!=='running')return;
  const after=await getPlan(),ready=!!after&&after.needed!==true&&after.mtp_needed!==true&&
   (!chosen||!after.drafter||after.drafter===chosen||chosen==='mtp'&&after.mtp_here===true);
  /* 0.2.33 (QA 0232): which drafter came, so a loaded model offers "Reload to use DFlash2" (the running engine keeps the drafter it started with until the next load) */
  const kind=drafts.mtp_needed===true?'mtp':'dflash2';
  if(ready){
   const declines=readJson(configFile).ui_drafter_declined;
   if(Array.isArray(declines))tryRemember(configFile,'ui_drafter_declined',declines.filter(k=>k!==kind));
   tryRemember(configFile,'ui_drafter_offer',null);
  }
  for(const instance of instances.values())if(instance.model===args.model){if(ready){if(instance.drafterOffer?.kind===kind)instance.drafterOffer=null;if(instance.drafterMissing?.kind===kind)instance.drafterMissing=null;if(!chosen){instance.drafterReady=true;instance.drafterReadyKind=kind;}}}
  emit();
  const what=kind==='dflash2'?'DFlash2 drafter':'Draft layer';
  if(ready&&chosen)return {summary:what+' ready. Choose it in Run settings to use it.'};
  if(ready){const running=[...instances.values()].some(i=>i.model===args.model&&i.status==='ready');return {summary:running?`${what} ready: used from the next load. Reload the model to use it now.`:`${what} ready: used from the next load.`,...(running?{reload:true}:{})};}
  throw new Error(job.drafterNote??'The draft layer could not be downloaded. It is offered again next time.');
 }
 async function declineDrafter(job,args){
  if(!safeId(args.model))throw new Error('Choose an installed model.');
  const {path:configFile,config}=record(args.model);
  const offered=[...instances.values()].find(i=>i.model===args.model&&i.drafterOffer)?.drafterOffer?.kind;
  const kind=args.drafting??offered;
  if(!['mtp','dflash2'].includes(kind)||(offered&&kind!==offered))throw new Error('The drafter offer changed. Review it again.');
  const prior=Array.isArray(config.ui_drafter_declined)?config.ui_drafter_declined:[];
  tryRemember(configFile,'ui_drafter_declined',[...new Set([...prior,kind])]);
  tryRemember(configFile,'ui_drafter_offer','declined');
  for(const instance of instances.values())if(instance.model===args.model&&instance.drafterOffer?.kind===kind)instance.drafterOffer=null;
  emit();
  return {summary:'Not now. The Drafting choice keeps the download.'};
 }
 /* One key of a model's settings file, set or removed (the Drafting choice): written like the Settings screen writes it, to be there for the next load. */
 function rememberSetting(configFile,key,value){const current=checkedSettingsConfig(savedText(configFile));if(value===null?!(key in current):current[key]===value)return;const next={...current};if(value===null)delete next[key];else next[key]=value;replaceConfig(configFile,next);}
 /* The same where the work goes on without it: it is asked again the next time. */
 const tryRemember=(...change)=>{try{rememberSetting(...change);}catch{/* held or read-only */}};
 /* Which drafter runs, when it is not the one that was asked for (the engine's own words, "Drafting: MTP (DFlash2 didn't fit)"): under Details of the load. */
 /* What the server really serves (announced-context.mjs): the context the engine sized, when it is less than the Load asked for. The agent's window and the chat's follow it. */
 async function noteContext(job,instance,key){try{const r=await fetcher(`http://127.0.0.1:${instance.port}/v1/models`,{headers:{authorization:`Bearer ${key}`},signal:AbortSignal.timeout(2000)});if(!r.ok)return;const announced=announcedContext(await r.json());const asked=Number(instance.context);const use=effectiveContext(asked,announced);if(announced>0&&asked>0&&use<asked){instance.askedContext=asked;instance.context=use;const note=announcedContextNote(asked,announced);if(note)job.details=[job.details,note].filter(Boolean).join('\n');}}catch{/* a convenience: the asked-for context stays */}}
 // The port and model name can both be reused after sleep. Only the server
 // process ID survives an idle unload and reload of its weights. Control
 // returned that ID at launch before Serve exposed it in /metrics.
 const serverIdentities = new WeakMap();
 const reportedIdentities = new WeakSet();
 const legacyChecks = new WeakMap();
 async function verifyServer(instance, metrics) {
  const known = serverIdentities.get(instance);
  const identity = metrics?.instance_id;
  if (identity !== undefined) {
    reportedIdentities.add(instance);
    legacyChecks.delete(instance);
    if (typeof identity === 'string' && identity && (!known || known === identity)) {
      serverIdentities.set(instance, identity);
      return;
    }
  } else if (!reportedIdentities.has(instance)) {
    // Older servers still authenticate every request with the launch key.
    // Check their owner at launch, after wake or a miss, and every 30 s
    // while healthy, without starting a CLI process every two seconds.
    if (!known || !instance.profile || typeof control?.status !== 'function') return;
    const generation = resumeGeneration;
    const check = legacyChecks.get(instance);
    if (check?.generation === generation && check.expires > Date.now()) return;
    let status;
    let statusFailed = false;
    try { status = await control.status(instance.profile); } catch { statusFailed = true; }
    if (generation !== resumeGeneration) return;
    if (!reportedIdentities.has(instance) && status?.ok !== false && status?.state === 'ready' && status.instance_id === known) {
      legacyChecks.set(instance, {generation, expires: Date.now() + 30_000});
      return;
    }
    // Transient Control CLI timeout/error while the already-verified server still authenticated /metrics:
    // drop the 30s cache so the next poll retries, without falsely evicting an active local route (#12866).
    if (statusFailed && !unverified.has(instance)) {
      legacyChecks.delete(instance);
      return;
    }
  }
  legacyChecks.delete(instance);
  unverified.add(instance);
  instance.phase = 'unavailable';
  instance.metrics = null;
  throw new Error('The model server changed. Reload this model.');
 }
 async function noteDrafting(job,instance,key){
  const generation = resumeGeneration;
  // A health response alone cannot confirm a packaged launch's owner.
  if (serverIdentities.has(instance)) { instance.phase = 'unavailable'; unverified.add(instance); }
  let note='',fellBack=false;
  try {
   const r=await fetcher(`http://127.0.0.1:${instance.port}/metrics`,{headers:{authorization:`Bearer ${key}`},signal:AbortSignal.timeout(2000)});
   if (r.ok) {
    const metrics=await r.json();
    if (generation !== resumeGeneration) return;
    await verifyServer(instance,metrics);
    if (generation !== resumeGeneration) return;
    unverified.delete(instance);
    if (instance.phase === 'unavailable' && !instance.misses) instance.phase = 'idle';
    const engine=metrics?.engine;note=String(engine?.drafting_note??'');fellBack=engine?.split_fallback===true;instance.slotCache=Number(engine?.slot_cache_mib)||0;}}catch{/* a convenience */}/* the all-cards split engine: the line of what runs (the server starts the normal layer split by itself when the split engine would not come up) */const lines=[job.drafterNote,fellBack?SPLIT_FELL_BACK:instance.splitNote,note].filter(Boolean);if(lines.length)job.details=[job.details,...lines].filter(Boolean).join('\n');}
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
  if(!packaged||args.visionUnavailable===true)return keep;
  /* A Qwen4 run on the program `strata` (the UD GGUF builds, a .strata tier on a Mac) reads pictures with the run config's "vision" section, which setup wrote with the install; `--vision <file>` is a bare switch there and a path after it ends the start with "unknown argument" (#7905). Nothing to fetch or write: the section is there and its file is on the disk, or pictures are off for this start. */
  if(qwen4ReadsWithASection(config)){
   if(missing||pictureFileGone(config))return config.vision||askedPictures(args.vision)?{config,args:{...args,vision:'no',visionUnavailable:true},note:PICTURES_WORDS.gone}:keep;
   return keep;
  }
  if(isNativeStrata(config)){
   const companion=companionEngine(config);
   const pictureFamily=isLing32(config)?'ling-3.2-air':isNemochonk(config)?'nemochonk':isGlimmer(config)?'glimmer':isDsv41(config)?'deepseek41':isQwen4(config)?'qwen4-35b-a3b':isInkling(config)?'inkling-2-mini':companion?.family??'hy4-flash';
   const shard=nativeStrataVisionShard(config),asked=askedPictures(args.vision);
   if(shard&&!missing&&existsSync(resolve(repo(),shard)))return keep;
   if(!asked){const none={...args,vision:'no',visionUnavailable:true};return shard?{config,args:none,note:PICTURES_WORDS.gone}:keep;}
   if(args.localOnly||typeof control.picturesFetch!=='function'){if(strict)throw new Error('The picture files could not be downloaded. Try again.');return {config,args:{...args,vision:'no',visionUnavailable:true},note:PICTURES_WORDS.gone};}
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
    if(!got?.mmproj)throw new Error('The picture files could not be downloaded. Try again.');
    const device=isNemochonk(config)?nemochonkVisionDevice(nemochonkPicturesCard(snapshot.hardware,config),['cpu','gpu'].includes(args.vision)?args.vision:config.nemochonk_vision_device):null;
    const patch=companion?companionPicturePatch(config,got.mmproj,args.vision,snapshot.hardware):null;
    const hy4Mode=isHy4Gguf(config)?(['cpu','gpu'].includes(args.vision)?args.vision:(hy4VisionMode(config)||(['cpu','gpu'].includes(config.vision_mode)?config.vision_mode:null))):null;
    const nextArgs=patch?.args??[...withoutNativeStrataVision(config,config.args),...(isNemochonk(config)?nemochonkPictureArgs(config,got.mmproj,device):isHy4Gguf(config)?['--vision-shard',got.mmproj,...(hy4Mode?['--vision-mode',hy4Mode]:[])]:['--vision',got.mmproj])];
    const next={...config,...patch,...(isNemochonk(config)?{nemochonk_vision:got.mmproj,nemochonk_vision_device:device}:isHy4Gguf(config)?{hy4_vision:got.mmproj,...(hy4Mode?{vision_mode:hy4Mode}:{})}:{}),args:nextArgs,...(Array.isArray(config.args_written)?{args_written:[...nextArgs]}:{})};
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
  if(args.localOnly||typeof control.picturesFetch!=='function')return keep;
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
  const fetched=await ensurePictures(job,{...args,vision:askedPictures(args.vision)?args.vision:'yes'},configFile,config,{strict:true,missing:entry.picturesMissing===true});
  if(job.state!=='running')return;
  if(fetched?.args?.visionUnavailable===true||fetched?.note)throw new Error(fetched.note||'The picture files could not be downloaded. Try again.');
  const updatedConfig=fetched?.config??config;
  const updatedShard=isNativeStrata(updatedConfig)?nativeStrataVisionShard(updatedConfig):null;
  if(isNativeStrata(updatedConfig)?(!updatedShard||!existsSync(resolve(repo(),updatedShard))):pictureFileGone(updatedConfig))throw new Error('The picture files could not be downloaded. Try again.');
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
 // Run before any downloads, config writes or instance changes, including install-and-load.
 function verifyGpuSelection(hardware, args, config) {
  const cards = engineCards(hardware?.gpus, hardware?.engine_vendor);
  const explicit = args.gpuRoles !== undefined;
  const named = config.gpu != null || config.gpu_roles || config.gpu_none;
  const useSaved = !explicit && (args.gpus == null || (args.gpusFromRecommendation && named));
  if (useSaved && config.gpu_none) throw new Error(GPU_REQUIRED);
  const input = explicit ? args.gpuRoles : useSaved ? config.gpu_roles : undefined;
  const roles = input == null ? null : parseRoles(input);
  if (input !== undefined && (!roles || Object.values(roles).filter(r => r === 'main').length !== 1))
    throw new Error('Choose Main, Helper or Off for each graphics card, with one Main.');
  const raw = useSaved ? config.gpu : !explicit ? args.gpus : undefined;
  const ids = raw != null ? legacyIndexes(raw)
    : roles ? Object.keys(roles).filter(k => roles[k] !== 'off').map(Number) : null;
  if (!ids) return;
  if (explicit && Object.keys(roles).some(id => !cards.some(c => c.index === Number(id))))
    throw new Error('Choose detected graphics cards.');
  if (!ids.length || new Set(ids).size !== ids.length || ids.some(id => !cards.some(c => c.index === id && c.usable !== false)))
    throw new Error('Choose detected graphics cards. A saved GPU is unavailable.');
  if (useSaved && ids.some(id => !gpuIdentityMatches(cards.find(c => c.index === id), config.gpu_cards?.[id])))
    throw new Error('The saved GPU selection is unavailable. Review the model settings.');
  if (args.layerSplit && args.layerSplit !== 'auto') {
    const split = validateNativeSettings({layer_split: args.layerSplit}).layer_split;
    if (split.split(',').length !== ids.length - 1) throw new Error('Choose one layer split point between each pair of GPUs.');
  }
 }
 function verifyLoad(entry, config, args) {
  if (!snapshot.available || snapshot.error) throw new Error(snapshot.error || 'Refresh the model list and try again.');
  if (!Array.isArray(snapshot.hardware?.gpus)) throw new Error(GPU_REQUIRED);
  const family = snapshot.catalog?.families?.find(f => f.sizes.some(s => s.id === args.model));
  const size = family?.sizes?.find(s => s.id === args.model);
  const reason = backendReason(snapshot.hardware, family?.family ?? entry.base_family, size?.model ?? entry.base_model ?? args.model, size);
  if (reason) throw new Error(reason);
  if (family?.available === false) throw new Error(family.unavailable_reason || 'This model is unsupported.');
  verifyGpuSelection(snapshot.hardware, args, config);
 }
 async function loadEngine(job,args){
  // Milestones live with the bounded job history. They contain elapsed time
  // only. First-token latency belongs to the subsequent chat request.
  const began=performance.now();
  const elapsed=()=>Math.round((performance.now()-began)*10)/10;
  const launch=job.launch={};
  // The installed list is a validated snapshot. Do not query every model,
  // probe every GPU and run the installer again for an unchanged launch.
  const localOnly=job.kind!=='prepare-load'&&!(job.kind==='install'&&args.firstLoad&&!args.localOnly);
  const known=launchRecords.get(args.model);
  const cached=packaged&&localOnly&&snapshot.available&&!snapshot.error&&Date.now()-lastRead<45000&&
    known?.readiness.action==='load'&&unchanged(known);
  launch.cached=!!cached;
  if(!cached){
   if(refreshing)await refreshing;
   else await refresh(true);
  }
  if(job.state!=='running')return;
  let {entry,path:configFile}=recordFile(args.model);if(entry.retired)throw new Error(entry.retired.refusal);
  let raw=savedText(configFile);
  let config=checkedSettingsConfig(raw);
  launch.lookupMs=elapsed();
  let decision=launchRecords.get(args.model);
  if(localOnly&&(decision||args.expectedRevision!=null))checkRevision(decision,args.expectedRevision,raw);
  launch.filesMs=elapsed();
  verifyLoad(entry, config, args);
  launch.resourcesMs=elapsed();
  if(localOnly&&entry.readiness?.action==='engine'&&(snapshot.engine?.usable||isNativeStrata(config)))throw new Error(entry.readiness.reason);
  const refusal=engineRefusal(snapshot.catalog,args.model,snapshot.engineInfo,{action:'load'});
  if(refusal)throw new Error(refusal);
  if(await refreshStaleUntouched(job,args,entry,config)){
   if(job.state!=='running')return;
   // The run config is a new file now: read the row, the file and the watch list again.
   await refresh(true);if(job.state!=='running')return;
   ({entry,path:configFile}=recordFile(args.model));raw=savedText(configFile);config=checkedSettingsConfig(raw);decision=launchRecords.get(args.model);
   job.summary='Loading the model…';job.details=undefined;emit();
  }
  // Chat approves no replacements. Check before any side effects and again
  // after asynchronous preparation, in case another window loaded a model.
  // A second click while the same model is ready must not stop, restart
  // or request approval to unload it. Include the reviewed local revision.
  const keyOfLoad=localOnly&&decision?createHash('sha256').update(JSON.stringify([
    decision.readiness.revision,normalizeLoadArgs(args,args.port),args.onceWithout,args.visionUnavailable,args.contextChosen
  ])).digest('hex'):null;
  if(keyOfLoad){
   const ready=[...instances.values()].find(i=>i.status==='ready'&&i.fingerprint&&i.requestKey===keyOfLoad);
   if(ready&&ready.drafterReadyKind!=='dflash2'&&ready.drafterMissing?.kind!=='dflash2'&&!ready.unsavedNote&&!ready.held&&(args.multiple||instances.size===1))return {summary:`${ready.label} is already ready.`,instanceId:ready.id};
  }
  const checkReplacements=(target=null)=>{
   if(Array.isArray(args.confirmedUnloads)&&[...instances.values()].some(i=>i.status!=='error'&&(!args.multiple||i===target)&&
       !args.confirmedUnloads.some(item=>item?.id===i.id&&item.model===i.model&&item.loadedAt===i.loadedAt)))
    throw new Error('The list of running models changed. Try again.');
  };
  checkReplacements();
  if(localOnly){
   const missing=entry.readiness?.missing;
   if(missing&&args.onceWithout!==missing&&!(missing==='vision'&&args.vision==='no')&&
      !(missing==='drafting'&&(['off','dflash2'].includes(args.values?.drafting)||['off','dflash2'].includes(args.values?.q4_mtp))))throw new Error(entry.readiness.reason);
   args={...args,downloadDrafter:false,localOnly:true};
   if(args.onceWithout==='vision')args={...args,vision:'no',visionUnavailable:true};
   if(args.onceWithout==='drafting')args={...args,values:{...args.values,drafting:'off',...(isQwen4(config)?{q4_mtp:'off'}:{})}};
  }
  if(packaged&&!isNativeStrata(config)&&!snapshot.engine?.usable)throw new Error(ENGINE_NOT_RECOGNISED+(snapshot.engine?.notice?' '+snapshot.engine.notice:''));
  if(!entry.ready){const error=missingFilesError(args.model,entry.missing);append(args.model,error.details[0]);throw error;}
  if(externalRunning().length)throw new Error('A Strata server is already running outside this UI. Stop it before loading here, or connect its API in Settings → Models.');
  if(args.multiple&&instances.size>=8)throw new Error('Unload an instance before adding another. Up to eight native instances can run here.');
  /* Ling-3.2-Air's Expert skip chosen in this Load is saved with the model, as the Terminal's `--expert-skip` saves it (the pair in the args and in user_args), so it is still there after a restart and in the Terminal. A Load that carries no choice leaves the saved config alone. */
  /* What cannot be written now (late) goes into the file as it is when the model is ready; this start carries the choice all the same (buildConfig). */
  let late=null;const keepNow=change=>{const saved=change(config);try{writeConfigExact(configFile,saved);config=saved;}catch{const before=late;late=c=>change(before?before(c):c);}};
  if(args.context!==undefined&&validContextTokens(Number(args.context))&&readContextFromConfig(config)!==Number(args.context)){const ctx=Number(args.context);keepNow(c=>withContext(c,ctx));}
  if(isLing32(config)&&LING32_SKIP_CHOICES.includes(args.values?.ling_skip)&&ling32SkipChoice(config)!==args.values.ling_skip){const skip=args.values.ling_skip;keepNow(c=>ling32WithSkip(c,skip));}
  /* Qwen4's Loop (2 steps) chosen in this Load is saved with the model (the key and the two flags, in the args and in user_args), so it is there after a restart and in the Terminal. A Load with no choice leaves the saved config alone. */
  const q4LoopWant=qwen4LoopReadyFor(config)?args.values?.q4_loop:(isQwen4(config)&&qwen4LoopChoice(config)==='on'?'off':undefined);   /* Loop is coming for this build on this backend: nothing is turned on, and a key an earlier version saved is stripped */
  if(isQwen4(config)&&QWEN4_LOOP_CHOICES.includes(q4LoopWant)&&qwen4LoopChoice(config)!==q4LoopWant){const path=qwen4LoopPath(config,repo());if(q4LoopWant==='on'&&!path)throw new Error(QWEN4_LOOP_MISSING);keepNow(c=>qwen4WithLoop(c,q4LoopWant,path));}
  /* Off is Off: Loop Off with Loop flags still in the saved file (an older On, a setup run that put the app's copy back, either spelling) is written Off again before the start, whatever the Load carried. */
  if(isQwen4(config)){const clean=qwen4WithoutStaleLoop(config);if(clean!==config){try{writeConfigExact(configFile,clean);}catch{/* a read-only folder: the launch copy is cleaned below */}config=clean;}}
  // An explicit vision selection must be satisfied or reviewed. A missing
  // optional projector never turns a text load into a transfer.
  if(localOnly&&askedPictures(args.vision)&&!args.visionUnavailable&&packaged&&
    (entry.picturesMissing||!(config.vision&&!pictureFileGone(config)||nativeStrataVisionShard(config)&&existsSync(resolve(repo(),nativeStrataVisionShard(config)))))){
    if(args.expectedRevision!=null||args.requireVision===true)throw new Error('Add the vision files in Models → Files, or load once without images.');
    args={...args,vision:undefined};

  }
  // Snapshot after the synchronous saved-choice edits. Never adopt an
  // external edit as the expected contents after awaiting Control.
  let prepared=localOnly?savedText(configFile):null;
  const checkFiles=()=>{
   if(localOnly&&(prepared!==savedText(configFile)||!unchanged(decision,{skipConfig:true})))
    throw new Error('Model files or settings changed. Review the model and try again.');
  };
  let picturesNote=null;{const got=await ensurePictures(job,args,configFile,config,{missing:entry.picturesMissing===true});if(job.state!=='running')return;config=got.config;args=got.args;picturesNote=got.note;}
  checkFiles();
  /* One drafter per run (strata_control/drafting.py): switching to the MTP on a model set up for DFlash2 fetches the layer once, here; DFlash2 is fetched below. */
  let drafts=await draftPlan(args,configFile),noSplit=false;
  if(job.state!=='running')return;
  checkFiles();
  /* Only explicit preparation can repair the draft layer. */
  /* draftPlan asks Control nothing for a Qwen4 model whose drafter is not DFlash2, so the repair asks its own plan (qwen4RepairPlan); a Load whose Drafting menu says Auto (values.drafting / q4_mtp 'auto') is Auto, as a Load that carries no choice */
  const explicitDraft=args.values?.drafting??args.values?.q4_mtp??config.drafting;
  if(localOnly&&args.expectedRevision!=null&&explicitDraft==='dflash2'&&!companionEngine(config)&&
     (!drafts||drafts.drafter&&drafts.drafter!=='dflash2'&&!drafts.needed))
   throw new Error('DFlash2 is unavailable for these run settings. Review drafting or choose Auto.');
  if(localOnly&&args.expectedRevision!=null&&explicitDraft==='mtp'&&!isHy4(config)&&!isQwen4(config)&&
     (!drafts||drafts.drafter&&drafts.drafter!=='mtp'&&!drafts.mtp_needed))
   throw new Error('MTP is unavailable. Review drafting or choose Auto.');
  if(localOnly&&args.expectedRevision!=null&&isQwen4(config)&&explicitDraft==='on'&&control.draftingPlan){
   const layer=await withPlanFile(args,configFile,configPath=>control.draftingPlan({configPath,mode:'mtp'}));
   if(layer.mtp_needed||layer.drafter==='off')throw new Error('MTP is unavailable. Review drafting or choose Auto.');
  }
  if(localOnly&&args.expectedRevision!=null&&((explicitDraft==='dflash2'&&drafts?.needed)||(explicitDraft==='mtp'&&drafts?.mtp_needed)))
   throw new Error('Add the requested drafter in Models → Files, or load once without drafting.');
  const q4RepairAsked=packaged&&isQwen4(config)&&qwen4MtpChoice(config)==='auto'&&loadSaysAuto(args.values?.q4_mtp)&&loadSaysAuto(args.values?.drafting);
  const q4Repair=q4RepairAsked&&!localOnly?await qwen4RepairPlan(args,configFile):null;
  if(q4Repair?.mtp_repair===true&&q4Repair?.mtp_needed===true){
   await repairMtpLayer(job,args,config,q4Repair?.mtp_gb===0);if(job.state!=='running')return;await refresh(true);config=checkedSettingsConfig(savedText(configFile));drafts=await draftPlan(args,configFile);
   if((await qwen4RepairPlan(args,configFile))?.mtp_needed===true){job.drafterNote=job.drafterNote??MTP_REPAIR_FAILED;}
   job.summary='Loading the model…';job.details=undefined;emit();}
  if(args.downloadDrafter===true&&drafts?.mtp_needed===true&&(args.values?.drafting!==undefined||(drafts.split===true||args.firstLoad===true)&&(config.drafting==null||String(config.drafting).toLowerCase()==='auto'))){/* firstLoad: the load right after a setup (Prepare and load), whose plan listed the layer: Auto meaning the MTP on this card fetches it, as the Models screen does (QAGUI 0213) *//* the Models screen's own Load carries the choice; a plain Auto load fetches the layer too when Control says the all-cards split engine will take the start (it runs the MTP and nothing else): the same as the Terminal */await installMtpLayer(job,args,config);if(job.state!=='running')return;await refresh(true);config=checkedSettingsConfig(savedText(configFile));drafts=await draftPlan(args,configFile);
   /* the offline words say the model starts without a drafter: not when another drafter on this computer stands in (Control's plan names the one the start runs) */
   if(job.drafterNote===MTP_OFFLINE_NOTE&&typeof drafts?.drafter==='string'&&drafts.drafter!=='off'){job.drafterNote=undefined;emit();}
   /* The draft layer for the split could not be had (no internet, disk): the load goes on as the 0.2.10 app did, the normal layer split with the plan DFlash2's again (the Models screen's own Load fetches that drafter below). One plain line says so. */
   if(drafts?.split===true&&drafts.mtp_needed===true){noSplit=true;job.drafterNote=job.drafterNote??'The MTP drafter could not be downloaded.';job.summary='Loading the model…';emit();drafts=await draftPlan(args,configFile,{noSplit:true});}}
  /* A plain load (the Models screen's own Load carries its choice and fetches below): Auto on a set that has the tuned drafter fetches it now, so the start uses it. Not on this computer and not reachable: the MTP or the stock drafter runs as before. */
  if(args.downloadDrafter===true&&args.values?.drafting===undefined&&drafts?.needed===true){const got=await fetchAutoDrafter(job,args,configFile,drafts,{noSplit,after:'Loading the model…'});if(job.state!=='running')return;if(got){drafts=await draftPlan(args,configFile,{noSplit});if(job.drafterNote===MTP_OFFLINE_NOTE){job.drafterNote=undefined;emit();}}}
  const {cfg,resources,visionPreferences,parallelChoice,parallelNote:chosenNote}=buildConfig(args,config,drafts?.choice??null);/* (a drafter that is not here and will not be fetched by this load: the MTP runs, and the request slots stay) */
  let parallelNote=chosenNote;
  const preparing=prepareDrafter(job,args,cfg,configFile,drafts,{noSplit});
  // prepareDrafter persists choices synchronously before its first await.
  if(localOnly)prepared=savedText(configFile);
  const fetched=await preparing;if(job.state!=='running')return;
  // A download may change which pack is missing. Keep the previous plan if Control cannot recheck it.
  if(fetched){drafts=await draftPlan(args,configFile,{noSplit})??drafts;if(job.state!=='running')return;}
  const drafterOffer=drafterOfferOf(drafts,config,args),drafterMissing=drafterOfferOf(drafts,config,args,true);
  checkFiles();
  const fingerprint=createHash('sha256').update(JSON.stringify({...cfg,api_key:undefined,port:undefined})).digest('hex');
  const placement=Array.isArray(cfg.gpu)?cfg.gpu:cfg.gpu===undefined?[]:[cfg.gpu];const matching=[...instances.values()].find(i=>i.model===args.model&&JSON.stringify(i.gpus)===JSON.stringify(placement));
  /* The model runs: choices that cannot be written down take nothing from it. They go into the file as it is now, so what the person wrote meanwhile stays. */
  const keepChoices=instance=>{
   const rolePatch=(args.gpuRoles!==undefined||(args.firstLoad===true&&(args.gpus!==undefined||cfg.gpu!==undefined||cfg.gpu_roles!==undefined)))?{gpu:cfg.gpu,gpu_order:cfg.gpu_order,gpu_none:cfg.gpu_none,gpu_roles:cfg.gpu_roles,gpu_cards:cfg.gpu_cards,layer_split:cfg.layer_split,hip_ordinal:args.gpuRoles!==undefined?undefined:cfg.hip_ordinal,gpus_asked:true}:null;
   const nvlinkPatch=typeof args.nvlink==='boolean'?{ui_nvlink:cfg.ui_nvlink,args:cfg.args,env:cfg.env,...(cfg.ui_nvlink===true?{layer_split:undefined}:{})}:null;
   const tpSupported=tpSupportedFor(cfg,snapshot.hardware);
   const hasStaleTp=config.ui_tp!==undefined||(Array.isArray(config.args)&&config.args.includes('--tp'))||config.env?.STRATA_TP!==undefined||config.env?.NCX_TP_AUTO!==undefined;
   const tpPatch=TP_MODES.includes(args.tp)&&tpSupported
    ?{ui_tp:cfg.ui_tp,args:cfg.args,env:cfg.env}
    :(!tpSupported&&hasStaleTp
     ?(()=>{const base=savedNow(configFile,config);const rawEnv=resources?.env??base.env;const env={...(rawEnv&&typeof rawEnv==='object'?rawEnv:{})};delete env.STRATA_TP;delete env.NCX_TP_AUTO;const baseArgs=resources?.args??base.args;return {ui_tp:undefined,args:stripFlagPair(Array.isArray(baseArgs)?baseArgs:[],'--tp'),env:Object.keys(env).length?env:undefined};})()
     :null);
   try{
    if(args.onceWithout!=='drafting')rememberDrafting(args,cfg,configFile);
    if(late)writeConfigExact(configFile,late(checkedSettingsConfig(savedText(configFile))));
    if(resources||rolePatch||nvlinkPatch||tpPatch||args.vision!==undefined||args.contextChosen===true||JSON.stringify(cfg[USER_KEY]??null)!==JSON.stringify(config[USER_KEY]??null))writeModelConfig(configFile,{...savedNow(configFile,config),...(resources?{...resources,ui_resource_profile:args.resourceProfile}:{}),...(rolePatch??{}),...(nvlinkPatch??{}),...(tpPatch??{}),...visionPreferences,...(args.contextChosen===true?{ui_context_chosen:true}:{}),...(cfg[USER_KEY]?{[USER_KEY]:cfg[USER_KEY]}:{})});
    delete instance.unsavedNote;return '';
   }catch(error){instance.unsavedNote=CHOICES_UNSAVED;append(instance.id,`${CHOICES_UNSAVED} ${String(error?.message??error).slice(0,200)}`);return ' '+CHOICES_UNSAVED;}
  };
  // A pack on disk does not change the config fingerprint. Reload once when the running engine predates it.
  const reloadDFlash=matching?.drafterReadyKind==='dflash2'||(!fetched&&matching?.drafterMissing?.kind==='dflash2'&&drafts?.drafter==='dflash2'&&drafts.needed===false);
  if(matching?.status==='ready'&&!matching.held&&!reloadDFlash&&matching.fingerprint===fingerprint&&(args.multiple||instances.size===1)){
   // A reused engine still has its original drafter until it is loaded again.
   if(fetched){
    matching.drafterOffer=drafterOffer;matching.drafterMissing=drafterMissing;
    if(drafts.needed!==true&&drafts.mtp_needed!==true){matching.drafterReady=true;matching.drafterReadyKind='dflash2';}
    emit();
   }
   return {summary:`${matching.label} is already ready.${matching.unsavedNote?keepChoices(matching):''}`,instanceId:matching.id};
  }
  const wasDefault=matching?.id===defaultId;
  const id=matching?.id??randomUUID();let apiModelId=matching?.apiModelId??args.model,suffix=1;while(!matching&&[...instances.values()].some(i=>i.apiModelId===apiModelId))apiModelId=`${args.model}--${++suffix}`;
  cfg.aliases=[...new Set([...(Array.isArray(cfg.aliases)?cfg.aliases:typeof cfg.aliases==='string'?cfg.aliases.split(',').map(s=>s.trim()).filter(Boolean):[]),apiModelId])];
  const configuredKey=typeof apiKey==='function'?String(apiKey()??'').trim():'';
  const existingKey=typeof cfg.api_key==='string'?cfg.api_key.trim():'';
  /* The same model again keeps its key and its port: what the person or another program set up with them goes on. A port that another program has is refused before anything is unloaded. */
  const key=configuredKey||existingKey||matching?.key||randomBytes(32).toString('hex');cfg.api_key=key;
  if(args.port!==undefined&&![...instances.values()].some(i=>i.port===Number(args.port)&&(i.id===matching?.id||!args.multiple)))await freePort(args.port);
  const work=join(directory,'native-instances');mkdirSync(work,{recursive:true});const configPath=join(work,`${id}.json`);
  const py=packaged?null:venvPython(repo());if(!packaged&&!existsSync(py))throw new Error('The Strata Python environment is missing. Use Download / repair first.');
  if(job.state!=='running')return;
  checkReplacements(matching);
  checkFiles();
  launch.plannedMs=elapsed();
  await beforeLoad();if(job.state!=='running')return;
  checkReplacements(matching);
  checkFiles();
  if(!args.multiple&&busy(requests().filter(r=>instances.has(r.instanceId))))throw new Error('Finish or cancel native requests before switching models.');
  const kept=[...instances.values()].filter(i=>i.status==='ready'&&i.profile&&(!args.multiple||i===matching)).flatMap(i=>{try{return [{instance:i,wasDefault:i.id===defaultId,config:readFileSync(i.configPath,'utf8')}];}catch{return [];}});
  if(!args.multiple)for(const id of [...instances.keys()])await unload(id);else if(matching)await unload(matching.id);
  if(kept.length)replaced.set(job,kept);
  /* Asked for, then the saved one, then the one it had, else the next free one. */
  cfg.port=undefined;for(const want of [args.port,modelPort().port,matching?.port])if(want!=null)cfg.port??=await freePort(want).catch(()=>undefined);cfg.port??=await freePort();
  if(job.state!=='running')return;
  checkFiles();
  if(!localOnly)await refreshDraftLayer(job,args,configFile,config);
  if(job.state!=='running')return;
  if(!packaged)writeFileSync(configPath,JSON.stringify(cfg,null,2),{mode:0o600});
  // Freeze the resolved version on the instance. The next selection may
  // change independently of the executable that is already running.
  const shapeCompOf=c=>{const m=/^component:([^/\\]+)/.exec(String(c?.exe??''));if(m&&m[1]!=='strata-engine')return m[1];if(isQwen4(c))return 'strata-q4-lite';if(isNemochonk(c))return 'strata-nemochonk';if(isGlimmer(c))return 'strata-glimmer';if(isDsv41(c))return 'strata-dsv41';if(isLing32(c))return 'strata-ling32';if(isInkling(c))return 'strata-inkling';if(isHy4(c)&&!isHy4Gguf(c))return 'strata-hy4';return null;};
  const component=entry.engineComponent??shapeCompOf(cfg)??/^component:([^/\\]+)/.exec(String(cfg.exe??''))?.[1]??(isNativeStrata(cfg)&&!isHy4Gguf(cfg)?null:'strata-engine');
  const shapeVersion=component&&snapshot.engine?.shapes?.find(s=>s.component===component&&s.usable!==false)?.version;
  const engineVersion=engineVersionOfExe(cfg.exe)||shapeVersion||(component==='strata-engine'?snapshot.engine?.version??snapshot.installed?.engine?.version:null);
  const initialTp=instanceTpDegree(cfg,null);
  const instance={id,apiModelId,fingerprint,requestKey:keyOfLoad,...(initialTp?{tpDegree:initialTp}:{}),...(engineVersion?{engineVersion}:{}),...(cfg.backend?{backend:cfg.backend}:{}),...(drafterOffer?{drafterOffer}:{}),...(drafterMissing?{drafterMissing}:{}),drafter:cfg.drafting??(cfg.mtp===false?'off':'auto'),reasoningLoopRecovery:cfg.reasoning_loop_recovery===true||cfg.reasoning_loop_recovery==='recover'||cfg.reasoning_loop_recovery==='stop',loadArgs:normalizeLoadArgs(args,cfg.port),context:readContextFromConfig(cfg)??entry.context??0,aliases:cfg.aliases??[],arch:isHy4Gguf(cfg)?HY4_GGUF_ARCH:isHy4(cfg)?HY4_ARCH:isInkling(cfg)?'inkling2_loop':isNemochonk(cfg)?NEMOCHONK_ARCH:isLing32(cfg)?LING32_ARCH:isQwen4(cfg)?QWEN4_ARCH:(companionEngine(cfg)?.arch??cfg.arch??null),vision:isNativeStrata(cfg)&&!qwen4ReadsWithASection(cfg)?!!nativeStrataVisionShard(cfg):!!cfg.vision,...(isQwen4(cfg)?{visionReady:qwen4VisionReadyFor(cfg,undefined,controlPictures(args.model))}:{}),resourceProfile:cfg.ui_resource_profile??null,model:args.model,...(entry.custom===true?{custom:true}:{}),label:((entry.custom===true&&(entry.display_name||entry.model_name))||friendlyModelName(snapshot.catalog,args.model))??entry.model_name??args.model,port:cfg.port,gpus:Array.isArray(cfg.gpu)?cfg.gpu:cfg.gpu===undefined?[]:[cfg.gpu],status:'loading',phase:'loading',parallel:cfg.parallel??1,mcpServers:cfg.mcp_servers??cfg.mcpServers??{},mcpTimeoutS:cfg.mcp_timeout_s??null,key,configPath,loadedAt:new Date().toISOString(),metrics:null,error:null,...(picturesNote?{picturesNote}:{})};
  /* Another model on the same graphics card: the engine takes the card's free memory, so a second one usually finds none. Loading goes on (recommend, never force); if it fails, the reason is said. */
  const sharedWith=instance.gpus.length?[...instances.values()].find(i=>i.id!==id&&i.status!=='error'&&i.model!==args.model&&i.gpus.some(g=>instance.gpus.includes(g))):null;
  const sharedSentence=sharedWith?`GPU ${instance.gpus.find(g=>sharedWith.gpus.includes(g))+1} is already used by ${sharedWith.label}, so this model did not fit there. Load it on another GPU, or unload ${sharedWith.label} first.`:null;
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
   const used=new Set([...instances.values()].map(i=>i.profile));let slot=1;while(used.has('app-'+slot))slot++;
   const profile='app-'+slot;
   // A previous host may still be draining, or another window may own
   // the slot. Never stop that process to make a fresh start possible.
   if(control.requireFreeSlot)await control.requireFreeSlot(profile);
   if(job.state!=='running')return;
   checkFiles();
   instance.profile=profile;
   instances.set(id,instance);if(!defaultId||!args.multiple||wasDefault)defaultId=id;emit();
   /* The all-cards split engine: where the plan says it takes this start, Control turns the run config into the split engine's (the step `strata launch` does itself: the rule, the engine package and the draft layer are checked on this computer) and says so in one line. Any "no" leaves the layer split config as it is. The second try after a failed start is never split. */
   const splitStart=async value=>{
    if(noSplit||drafts?.split!==true||typeof control.splitEngine!=='function')return value;
    const input=join(work,id+'.layer.json'),output=join(work,id+'.split.json');
    try{
     writeFileSync(input,JSON.stringify(value,null,2),{mode:0o600});rmSync(output,{force:true});
     const answer=await control.splitEngine({configPath:input,outPath:output});
     if(answer.line){instance.splitNote=answer.line;append(id,answer.line);}
     if(answer.split===true&&answer.written)return JSON.parse(readFileSync(output,'utf8'));
    }catch{/* the layer split config stands */}
    finally{for(const f of [input,output]){try{rmSync(f,{force:true});}catch{/* best effort */}}}
    return value;
   };
   const startWith=async(value,split=true)=>{
    const run=split?await splitStart(value):value;
    if(job.state!=='running')return;
    checkFiles();
    writeFileSync(configPath,JSON.stringify(run,null,2),{mode:0o600});
    await control.saveProfile(profile,configPath);
    if(job.state!=='running')return;
    checkFiles();
    launch.startMs=elapsed();
    return rememberLaunch(instance,await control.start(profile,{waitSeconds:startWait,...drainOf(instance)}));
   };
   /* A Control whose wait ran out has NOT stopped the engine: `runtime start` answers "startup_wait_expired" (exit 8), or "runtime operation wait expired" when the owner was too busy to answer in time, while the engine is still loading (#5177 #4293). That is not a failure: Control is asked, and a start it still reports as starting (or ready) is kept and watched below instead of being stopped and marked failed. */
   const stillLoading=async e=>{if(!/startup_wait_expired|runtime operation wait expired/i.test(String(e?.message??'')+JSON.stringify(e?.output??'')))return false;if(!instance.profile||typeof control.status!=='function'||job.state!=='running')return false;try{const st=await control.status(instance.profile);if(st?.state==='ready')rememberLaunch(instance,st);return st?.state==='starting'||st?.state==='ready';}catch{return false;}};
   started=startWith(cfg);
   started.then(()=>append(id,'Strata Control reports the engine is ready.'),error=>{append(id,error.message);});
   try{await started;}catch(firstError){let error=firstError;
    /* A settings, profile or run file an elevated run made can be closed to this user: repair the access in Strata's own folders and start again (this is not the memory try below). */
    const isAccess=e=>/PermissionError|access is denied|EACCES/i.test(String(e?.message??'')+JSON.stringify(e?.output??''));
    if(isAccess(error)&&typeof control.repairAccess==='function'&&job.state==='running'){await control.repairAccess();append(id,'Strata repaired access to its own files; starting again.');try{await startWith(cfg);started=Promise.resolve();error=null;}catch(again){error=again;}}
    if(error&&await stillLoading(error)){adopted=true;error=null;}
    if(error&&sharedSentence&&!isAccess(error)){instance.status='error';instance.error=sharedSentence;emit();throw new Error(sharedSentence);}
    if(error){const said=humanStartError(error);
    if(isAccess(error)){instance.status='error';instance.error=said;emit();throw new Error(said);}   // access errors are not memory stops: no safer retry
    /* ONE automatic second try in all, never saved, never repeated (args.retrySafer false turns it off): with a safer memory setting when the
       failure looks like a memory stop, and without several-requests-at-once when that was the app's own default (not a number the user chose).
       Both changes ride on the same single try, with the plain sentence of the memory change when there is one. */
    const allowed=args.retrySafer!==false&&job.state==='running';
    const safer=allowed?saferStart(cfg,snapshot.hardware,modelArena(args.model),said):null;
    const dropParallel=allowed&&cfg.parallel>1&&!parallelChoice?.explicit;
    /* A .strata tier started with the picture reader and the engine stopped: one more try without it (never saved), in plain words. A load never fails because the reader did not fit; the person reads pictures again after Load with a smaller context or after closing other programs. */
    const dropVision=allowed&&!(localOnly&&(askedPictures(args.vision)||config.ui_vision_chosen&&config.ui_vision_enabled))&&isQwen4(cfg)&&!qwen4ReadsWithASection(cfg)&&!!nativeStrataVisionShard(cfg);
    if(!safer&&!dropParallel&&!dropVision){instance.status='error';instance.error=said;emit();throw new Error(said);}
    let retryConfig=safer?safer.config:cfg;if(dropParallel)retryConfig=withoutParallel(retryConfig);
    if(dropVision)retryConfig={...retryConfig,args:withoutNativeStrataVision(retryConfig,retryConfig.args)};
    const words=dropVision?PICTURES_WORDS.fit:safer?safer.words:FALLBACK_NOTE,detail=[safer?.detail,dropParallel?'one request at a time':null,dropVision?'without picture reading':null].filter(Boolean).join('; ');
    instance.fingerprint=null; // the effective settings differ from the requested launch
    retried={words,detail};if(dropParallel){instance.parallel=1;if(!safer)parallelNote=FALLBACK_NOTE;}
    append(id,`The first start stopped (${said}). Starting once more: ${detail}`);job.summary=words;job.details=[said,`Second try: ${detail}`];instance.notice=words;emit();
    delete instance.splitNote;
    try{await startWith(retryConfig,false);append(id,'Strata Control reports the engine is ready (second try).');if(dropVision){instance.vision=false;instance.picturesNote=PICTURES_WORDS.fit;}}
    catch(second){if(await stillLoading(second))adopted=true;else{const said2=humanStartError(second);instance.status='error';instance.error=said2;/* the first stop and the second try stay in job.details; the pop-up shows the last stop once */emit();throw new Error(instance.error);}}}}
  } else {
  launch.startMs=elapsed();
  proc=spawnProcess(py,[join(repo(),'serve/server.py'),'--engine','strata','--config',configPath,'--port',String(cfg.port),'--host','127.0.0.1'],{cwd:repo(),detached:process.platform!=='win32',stdio:['ignore','pipe','pipe'],env:sourceServerEnvironment()});
  instances.set(id,instance);processes.set(id,proc);if(!defaultId||!args.multiple||wasDefault)defaultId=id;
  for(const stream of [proc.stdout,proc.stderr])stream.on('data',chunk=>{const lines=chunk.toString().split('\n').filter(Boolean);lines.forEach(line=>append(id,line.replaceAll(key,'[redacted]')));job.summary=lines.at(-1)??job.summary;emit();});
  proc.on('error',error=>{instance.status='error';instance.error=error.message;emit();});proc.on('exit',code=>{if(instances.has(id)&&instance.status!=='unloading'){instance.status='error';instance.error=`Engine stopped${code===null?'':` (exit ${code})`}. Open diagnostics or reload.`;emit();}});emit();
  }
  /* A start Control stopped waiting for is watched for as long as the start asked for (the server ends the engine itself when its own wait runs out, a minute after this one), and Control is asked now and then whether the engine is still there. */
  const deadline=Date.now()+(adopted?Math.max(300,startWait??300)*1000:300000);let lastAsked=0;while(Date.now()<deadline&&job.state==='running'){
   if(instance.status==='error')throw new Error(instance.error);
   if(adopted&&instance.profile&&Date.now()-lastAsked>10000){lastAsked=Date.now();const st=await control.status(instance.profile).catch(()=>null);if(st?.state==='ready'&&!serverIdentities.has(instance))rememberLaunch(instance,st);if(st&&['failed','stopped','stale'].includes(st.state)){instance.status='error';instance.error=humanStartError({message:st.error||'server_exited',output:st});emit();throw new Error(instance.error);}}
   try{const response=await fetcher(`http://127.0.0.1:${instance.port}/health`,{headers:{authorization:`Bearer ${key}`},signal:AbortSignal.timeout(2000)});if(job.state!=='running'){await unload(id);return;}if(response.ok){launch.readyMs=elapsed();instance.status='ready';instance.phase='idle';await noteDrafting(job,instance,key);await noteContext(job,instance,key);const unsaved=keepChoices(instance);emit();ensurePoll();noteLastLoaded(args);instance.parallelNote=parallelNote;return {summary:retried?`${instance.label} is ready, after a second try: ${retried.words}`:`${instance.label} is ready.${parallelNote?' '+parallelNote:''}${picturesNote?' '+picturesNote:''}${unsaved}`,instanceId:id};}}catch{}
   await new Promise(resolve=>setTimeout(resolve,1200));
  }
  if(job.state!=='running'){await unload(id);return;}
  if(instance.profile)await stopOwned(instance).catch(()=>{});else await stopProcess(proc);instance.status='error';instance.error='Loading took more than five minutes. Check the engine log and free memory.';throw new Error(instance.error);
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
 /* The engine's metrics carry every finished request with `?requests=all`: a long session makes that a large JSON that the host parses and
    pushes to the window every 2 s. Only fetch `?requests=all` when `instance.metrics` was empty or `totals.requests` changed, cap merged
    requests in memory to 200, and refresh `/mcp` on initial ready + every 15th poll (30 s). */
 let resumeGeneration = 0;
 async function resumeAfterSleep() {
  resumeGeneration++;
  for (const instance of instances.values()) if (instance.status === 'ready') {
    instance.phase='unavailable';
    unverified.add(instance);
    instance.metrics=null;
    instance.lastMcp=undefined;
  }
  // Existing work is left alone. If a pre-sleep poll is still in flight
  // its answer is discarded and a fresh poll follows immediately.
  await poll();
  return publicState();
 }
 /* A missed poll empties instance.metrics, but the engine still has the same slots and window. */
 function noteServed(instance,read){const slots=read?.live?.slots?.length,context=read?.engine?.max_context;if(slots>0)instance.servedSlots=slots;if(context>0)instance.servedContext=context;}
 /* The server does not start a crashing engine again for some minutes. /metrics says only "unloaded"; the 503 of a request says why (serve/server.py). `where`: the instance's id or its
    address. This only tells: a message still goes out and the server decides. */
 function noteRefusal(where,text){text=String(text);try{text=JSON.parse(text.slice(text.indexOf('{'))).error.message;}catch{/* no JSON: the sentence itself */}const said=/(\d+) times in (\d+) minutes, so (?:it|the engine) is not started again/.exec(String(text));const instance=said&&[...instances.values()].find(i=>i.id===where||String(where).startsWith(`http://127.0.0.1:${i.port}/`));if(!instance)return;const last=/last thing it said: (.*?)\. (?:Its log:|This is the known|A request after)|\(the last: (.*?)\)\. Check/s.exec(text);instance.refused??={count:Number(said[1]),until:Date.now()/1000+60*Number(said[2]),reason:last?.[1]??last?.[2]??''};}
 function showHeld(instance){
  if(instance.refused&&(instance.metrics.live?.state!=='unloaded'||Date.now()/1000>=instance.refused.until))delete instance.refused;
  const held=instance.metrics.live?.held??instance.refused;
  if(held){instance.phase='unavailable';instance.error=`The engine stopped ${held.count} times in 10 minutes. A message starts it again, at the latest from ${new Date(held.until*1000).toLocaleTimeString()} on. ${String(held.reason??'').slice(0,300)}`;instance.held=true;}
  else if(instance.held){instance.error=null;delete instance.held;}
 }
 function enrichLivePrefill(instance,fresh,now=Date.now()){
  const live=fresh?.live;
  if(!live||typeof live!=='object'){instance._prefillTrack=null;return;}
  const slots=Array.isArray(live.slots)?live.slots:[];
  const readingSlot=slots.find(s=>s&&s.state==='reading');
  const decodingSlot=slots.find(s=>s&&(s.state==='decoding'||s.state==='generating'||s.state==='thinking'));
  const isReading=live.state==='reading'||!!readingSlot;
  const isActiveDecode=live.state==='generating'||live.state==='thinking'||!!decodingSlot||(Number.isFinite(live.running)&&live.running>0);
  if(!isReading){
   const track=instance._prefillTrack;
   if(isActiveDecode&&track){
    if(!(Number.isFinite(live.prefill_tok_s_mean)&&live.prefill_tok_s_mean>0)){
     let rate=track.lastRate;
     if(!(Number.isFinite(rate)&&rate>0)&&track.total>0){
      const spanS=(now-track.startAt)/1000;
      const freshTokens=Math.max(0,track.total-(track.reused||0));
      if(freshTokens>0&&spanS>=0.2)rate=Math.round((freshTokens/spanS)*10)/10;
     }
     if(Number.isFinite(rate)&&rate>0){live.prefill_tok_s_mean=rate;track.lastRate=rate;}
    }
    if(!(Number.isFinite(live.prompt_tokens)&&live.prompt_tokens>0)&&Number.isFinite(track.total)&&track.total>0){
     live.prompt_tokens=track.total;
    }
    return;
   }
   instance._prefillTrack=null;
   return;
  }
  const total=Number.isFinite(live.prompt_total)&&live.prompt_total>0?live.prompt_total
   :Number.isFinite(readingSlot?.prompt_tokens)&&readingSlot.prompt_tokens>0?readingSlot.prompt_tokens
   :Number.isFinite(live.prompt_tokens)&&live.prompt_tokens>0?live.prompt_tokens:null;
  const read=Number.isFinite(live.prompt_read)&&live.prompt_read>=0?live.prompt_read
   :Number.isFinite(readingSlot?.prompt_read)&&readingSlot.prompt_read>=0?readingSlot.prompt_read
   :total!==null?0:null;
  const reused=Number.isFinite(live.reused)&&live.reused>=0?live.reused:0;
  if(total!==null&&!(Number.isFinite(live.prompt_total)&&live.prompt_total>0))live.prompt_total=total;
  if(read!==null&&!(Number.isFinite(live.prompt_read)&&live.prompt_read>=0))live.prompt_read=read;
  if(read!==null&&total!==null){
   const prev=instance._prefillTrack;
   if(!prev||prev.total!==total||read<prev.lastRead){
    instance._prefillTrack={total,startRead:read,startAt:now,lastRead:read,lastAt:now,reused,lastRate:null};
   } else {
    prev.lastRead=read;prev.lastAt=now;prev.reused=reused;
   }
   const track=instance._prefillTrack;
   const hasReportedRate=Number.isFinite(live.prefill_tok_s_mean)&&live.prefill_tok_s_mean>0;
   if(hasReportedRate){
    track.lastRate=live.prefill_tok_s_mean;
   } else {
    const spanS=(now-track.startAt)/1000;
    const delta=read-track.startRead;
    if(delta>0&&spanS>=0.4){
     live.prefill_tok_s_mean=Math.round((delta/spanS)*10)/10;
     track.lastRate=live.prefill_tok_s_mean;
    } else if(read>0&&Number.isFinite(live.elapsed_s)&&live.elapsed_s>=0.3){
     const freshRead=reused<read?read-reused:read;
     if(freshRead>0){
      live.prefill_tok_s_mean=Math.round((freshRead/live.elapsed_s)*10)/10;
      track.lastRate=live.prefill_tok_s_mean;
     }
    }
   }
  }
 }
 let fastPollTimer=null;
 async function poll(){if(polling||closing)return;const generation=resumeGeneration;polling=true;pollCount++;try{await Promise.all([...instances.values()].map(async instance=>{if(instance.status!=='ready')return;try{const hadMetrics=!!instance.metrics;const full=!hadMetrics||instance.metrics.totals?.requests!==instance.lastFullRequestsTotal;const response=await fetcher(`http://127.0.0.1:${instance.port}/metrics${full?'?requests=all':''}`,{headers:{authorization:`Bearer ${instance.key}`},signal:AbortSignal.timeout(1500)});if(!response.ok)throw new Error('Metrics unavailable');const fresh=await response.json();if(generation!==resumeGeneration)return;await verifyServer(instance,fresh);if(generation!==resumeGeneration)return;unverified.delete(instance);noteServed(instance,fresh);enrichLivePrefill(instance,fresh);if(full)instance.lastFullRequestsTotal=fresh.totals?.requests;const older=instance.metrics?.requests,recent=fresh.requests;let merged=full||!Array.isArray(older)||!Array.isArray(recent)||!recent.length?recent:[...recent,...older.filter(r=>Number(r.time)<Math.min(...recent.map(x=>Number(x.time))))];if(Array.isArray(merged)&&merged.length>MAX_METRICS_REQUESTS)merged=[...merged].sort((a,b)=>(Number(b?.time)||0)-(Number(a?.time)||0)).slice(0,MAX_METRICS_REQUESTS);instance.metrics=Array.isArray(merged)?{...fresh,requests:merged}:fresh;const liveTp=instanceTpDegree(null,instance.metrics);if(liveTp)instance.tpDegree=liveTp;const ticks=instance.pollTicks??0;const wantMcp=!hadMetrics||instance.lastMcp===undefined||ticks%15===0;instance.pollTicks=ticks+1;if(wantMcp){const tools=await fetcher(`http://127.0.0.1:${instance.port}/mcp`,{headers:{authorization:`Bearer ${instance.key}`},signal:AbortSignal.timeout(1500)});const toolsNow=tools.ok?await tools.json():null;if(generation!==resumeGeneration)return;instance.lastMcp=toolsNow;}if(instance.lastMcp)instance.metrics.mcp=instance.lastMcp;instance.phase=instance.metrics.live?.state??'idle';showHeld(instance);instance.misses=0;noteEnginePower(instance.id,metricsPowerW(instance.metrics));}catch{if(generation!==resumeGeneration)return;legacyChecks.delete(instance);instance.phase='unavailable';instance.misses=(instance.misses??0)+1;/* the numbers of before stand for two missed looks: the agent's watchdog reads them */if(instance.misses>2||unverified.has(instance)){instance.metrics=null;instance.pollTicks=0;noteEnginePower(instance.id,null);}await reconcileLost(instance);}}));if(![...instances.values()].some(i=>i.status==='ready')&&timer){clearInterval(timer);timer=null;}emit();const anyReading=[...instances.values()].some(i=>i.status==='ready'&&(i.phase==='reading'||(Array.isArray(i.metrics?.live?.slots)&&i.metrics.live.slots.some(s=>s?.state==='reading'))));if(anyReading&&!fastPollTimer&&!closing){fastPollTimer=setTimeout(()=>{fastPollTimer=null;void poll();},1000);fastPollTimer.unref?.();}}catch(error){console.warn('[strata host] Native polling failed; the next poll will retry:',error);}finally{polling=false;if(generation!==resumeGeneration)void poll();}}
 /* The engine of a ready instance stopped answering. After a few looks in a row Control is asked: an owner that says the engine is stopped, failed or lost ends the "ready" the app was still showing (the model looked loaded for good while every request failed, #4973); an engine that is only busy stays as it is. */
 async function reconcileLost(instance) {
  if(instance.status!=='ready')return;
  const localProc=processes.get(instance.id);
  if(localProc&&localProc.exitCode!=null){instance.status='error';instance.error='Engine stopped. Open diagnostics or reload.';return;}
  if(instance.misses<3||!instance.profile||typeof control.status!=='function')return;
  if(instance.misses>6&&instance.misses%5!==0)return;
  const generation = resumeGeneration;
  let st;
  try { st = await control.status(instance.profile); } catch { return; }
  // A stale failure would remove the worker from the first poll after wake.
  if (generation !== resumeGeneration || instance.status !== 'ready') return;
  if (['stopped','failed','stale'].includes(st?.state)) {
   append(instance.id,`The model server ended: ${[st.state,exitCodeText(st.engine_exit_code??st.exit_code),st.error,st.log_tail].filter(Boolean).join(' · ').replaceAll(instance.key,'[redacted]').slice(-600)}`);
   instance.status = 'error';
   instance.error = 'Engine stopped. Open diagnostics or reload.';
  }
 }
 function ensurePoll(){if(!timer){timer=setInterval(()=>void poll(),2000);timer.unref?.();}void poll();}
 async function benchmark(job,args={}){
  const instance=resolveInstance(args.instanceId);
  job.instanceId=instance.id;
  if(busy(requests().filter(r=>r.instanceId===instance.id))||['reading','generating','thinking','loading'].includes(instance.phase))
   throw new Error('Wait for this model to finish before benchmarking.');
  job.abort=new AbortController();
  if(args.quick===true){
   const started=Date.now();
   const response=await fetcher(`http://127.0.0.1:${instance.port}/v1/chat/completions`,{method:'POST',headers:{'content-type':'application/json',authorization:`Bearer ${instance.key}`},signal:AbortSignal.any([job.abort.signal,AbortSignal.timeout(180000)]),body:JSON.stringify({model:instance.apiModelId,messages:[{role:'user',content:'Explain how a rainbow forms in clear, simple language.'}],temperature:0,reasoning_effort:'none',max_tokens:200,stream:false})});
   const body=await response.json();
   if(!response.ok)throw new Error(body.error?.message??'Benchmark failed.');
   if(job.state!=='running')return;
   const result={summary:'Measured benchmark complete.',at:new Date().toISOString(),model:instance.apiModelId,durationMs:Date.now()-started,tokensIn:body.usage?.prompt_tokens??null,tokensOut:body.usage?.completion_tokens??null,outputTps:body.timings?.predicted_per_second??null,promptTps:body.timings?.prompt_per_second??null,source:'engine',settings:'Greedy · thinking off · up to 200 output tokens'};
   writeFileSync(join(directory,'native-benchmark.json'),JSON.stringify(result,null,2),{mode:0o600});
   return result;
  }
  const hostHardware=cachedHardware()??(await detectHostHardware().catch(()=>null));
  const result=await runFourStageBenchmark({
   instance,
   fetcher,
   signal:job.abort.signal,
   nativeHardware:snapshot.hardware,
   hostHardware,
   backend:instance.backend??instance.metrics?.engine?.backend??snapshot.engine?.backend??snapshot.engineInfo?.backend??snapshot.hardware?.engine_vendor??null,
   catalog:snapshot.catalog,
   buildVersion:thisAppVersion()??control?.version??'',
   ...(Number.isFinite(args.stageBudgetMs)?{stageBudgetMs:args.stageBudgetMs}:{}),
   ...(Number.isFinite(args.prefillTimeoutMs)?{prefillTimeoutMs:args.prefillTimeoutMs}:{}),
   onProgress:progress=>{
    if(job.state!=='running')return;
    job.progress=progress;
    job.summary=progress.summary||job.summary;
    emit();
   },
  });
  if(job.state!=='running'||job.abort.signal.aborted)return;
  const target=join(directory,'native-benchmark.json');
  const temp=target+'.tmp';
  writeFileSync(temp,JSON.stringify(result,null,2),{mode:0o600});
  renameSync(temp,target);
  return result;
 }
 function resolveInstance(id){const aliases=[...instances.values()].filter(i=>i.aliases?.includes(id));if(aliases.length>1&&!instances.has(id)&&![...instances.values()].some(i=>i.apiModelId===id))throw new Error('This alias matches more than one instance. Choose its exact model ID.');const i=instances.get(id)??[...instances.values()].find(i=>i.apiModelId===id)??aliases[0]??(!id&&instances.size===1?[...instances.values()][0]:undefined);if(!i)throw new Error('Choose a loaded model ID.');if(!dispatchable(i))throw new Error('This model is not ready.');return i;}
 /* FIX-APP A7: a model whose load FAILED stays listed in state error (its engine process is gone or was stopped), and it made both Settings -> Updates jobs refuse with "Unload native models before changing engine files."
    for the person who went there to fix the failure. An instance in error holds no engine file open: it is unloaded here, so the update goes on. A model that is loading, ready or unloading still refuses. */
 async function dropFailedInstances(){for(const [id,instance] of [...instances]){if(instance.status!=='error')continue;try{await unload(id,true);}catch{instances.delete(id);processes.delete(id);}}}
 /* "Update Strata" pauses the agent first (beforeUpdate), because an app install ends the app. Most updates end without one (a Control-only release, "already up to date", a failed or cancelled
    job), and this app keeps running: the agent works again at once (afterUpdate), instead of staying paused until the next start (#7099). Only a finished app install (appInstalledFor) keeps the pause. */
 const appInstalledFor=new Set();
 const resumeAgents=async()=>{try{await afterUpdate();}catch(error){updateLog(`could not resume agent work after the update: ${String(error?.message??error).slice(0,200)}`);}};
 async function program(job,args){
  if(job.kind==='update-engine'&&args?.stopModel===true){
   /* Work on the model pauses the agent. Asked now and again when Control stops the model: chats go on during the download. */
   let paused=null;const pause=()=>paused??=busy(requests().filter(r=>instances.has(r.instanceId)))?beforeUpdate():null;
   try{
    await pause();
    try{return await programRun(job,{...args,onStopping:()=>void pause()?.catch(error=>updateLog(`could not pause agent work for the update: ${String(error?.message??error).slice(0,200)}`))});}
    finally{await paused?.catch(()=>{});if(paused&&stoppedForUpdate&&job.state==='running')await restartStopped(job);}
   }finally{if(paused)await resumeAgents();}
  }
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
    if(typeof args.finish==='function')args.finish();
    if(appInstalledFor.delete(job.id))updateLog('the app installer took over; agent work stays paused until the restart');
    else if(paused)await resumeAgents();
   }
  }
  try{
   await beforeUpdate();
   if(closing || job.state!=='running') throw new Error('The Strata update was cancelled.');
   return await programRun(job,args);
  }finally{
   if(appInstalledFor.delete(job.id))updateLog('the app installer took over; agent work stays paused until the restart');
   else await resumeAgents();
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
   const remote=await execute('git',['remote','get-url','origin'],folder);
   if(!/^https:\/\/github\.com\/Niko1221\/Strata(?:\.git)?\s*$/.test(remote))throw new Error('The native installation must use the official Strata repository to update here.');
   job.step='downloading';job.summary='Downloading update…';emit();
   await execute('git',['fetch','origin'],folder);
   job.step='applying';job.summary='Pausing model and applying update…';emit();
   const savedResume=writeUpdateResume();
   let unloaded=false;
   try{
    if(typeof args.pauseAgentsOnce==='function')await args.pauseAgentsOnce();
    if(instances.size){unloaded=true;for(const id of [...instances.keys()])await unload(id,true);}
    await execute('git',['pull','--ff-only'],folder);
    const {command,args:prefix}=python();
    await new Promise((resolve,reject)=>{const proc=spawnProcess(command,[...prefix,join(folder,'setup.py'),'--update'],{cwd:folder,windowsHide:true,detached:process.platform!=='win32',stdio:['ignore','pipe','pipe'],env:{...process.env,PYTHONUNBUFFERED:'1',PYTHONUTF8:'1',PYTHONIOENCODING:'utf-8'}});job.process=proc;for(const stream of [proc.stdout,proc.stderr])stream.on('data',chunk=>{chunk.toString().split('\n').filter(Boolean).forEach(line=>append(job.id,line));job.summary=chunk.toString().trim().slice(-500);emit();});proc.on('error',reject);proc.on('exit',code=>{delete job.process;code===0?resolve():reject(new Error(`Operation stopped (exit ${code}). Open diagnostics for details.`));});});
    try{rmSync(resumePath,{force:true});}catch{}
    lastRead=0;await refresh(true).catch(()=>{});
    if(savedResume){job.summary='Reloading your model…';emit();await reloadFromResumeSnapshot(savedResume,job);}
    return {summary:'Strata is updated.',result:{reloadWindow:true}};
   }catch(error){
    try{rmSync(resumePath,{force:true});}catch{}
    if(unloaded&&savedResume)await reloadFromResumeSnapshot(savedResume,job).catch(()=>{});
    throw error;
   }
  }
  if(instances.size)throw new Error('Unload native models before changing engine files.');const folder=repo();let {command,args:prefix}=python(),argv;
  if(job.kind==='calibrate'||job.kind==='tune'){if(!state().capabilities.calibration)throw new Error('This installation calibrates NVIDIA GPUs only. Use the short benchmark on other devices.');const model=args.model??snapshot.installed?.models?.[0]?.model;const chosen=record(model);if(!chosen.entry.ready)throw new Error('Prepare this model before calibrating.');command=venvPython(folder);prefix=[];if(!existsSync(command))throw new Error('Prepare the Python environment first.');argv=['-c','import sys; from pathlib import Path; import setup; sys.exit(0 if setup.calibrate_config(Path(sys.argv[1])) else 1)',chosen.path];}
  else if(job.kind==='rollback'){if(!previousEngine())throw new Error('No saved previous engine is available.');argv=[join(folder,'setup.py'),'--rollback-engine'];}
  else if(job.kind==='update-engine'){if(!snapshot.installed?.models?.length)throw new Error('Prepare a model first. Its installer downloads the matching engine.');argv=[join(folder,'setup.py'),'--update'];}
  else if(job.kind==='update-strata'){const status=await execute('git',['status','--porcelain'],folder);if(status.trim())throw new Error('This Strata checkout has local edits. Save or commit them before updating.');const remote=await execute('git',['remote','get-url','origin'],folder);if(!/^https:\/\/github\.com\/Niko1221\/Strata(?:\.git)?\s*$/.test(remote))throw new Error('The native installation must use the official Strata repository to update here.');await execute('git',['pull','--ff-only'],folder);argv=[join(folder,'setup.py'),'--update'];}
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
 const OUTSIDE_MODEL='A model that was not started from this app is running, so nothing was changed. Stop it, then update the engine again.';
 async function componentSteps(job,subject,args={}){
  let outsideModel=false;
  const onEvent=event=>{
   const pct=resolveUpdatePercent(event);
   const meta={
    ...(typeof event.done==='number'&&Number.isFinite(event.done)?{done:event.done}:{}),
    ...(typeof event.total==='number'&&Number.isFinite(event.total)?{total:event.total}:{}),
    ...(pct!==null?{percent:pct}:{}),
    ...(typeof event.stage==='string'&&event.stage?{stage:event.stage}:{}),
    ...(typeof event.elapsed_s==='number'&&Number.isFinite(event.elapsed_s)?{elapsed_s:Math.round(event.elapsed_s)}:{}),
    ...(event.model?{model:String(event.model)}:{}),
   };
   if(event.event==='progress'){
    const phase=typeof event.phase==='string'&&event.phase?event.phase:'download';
    if(phase==='download'){
     job.summary=pct!==null?`Downloading: ${pct}%`:'Downloading…';
     job.progress={phase:'download',...meta};
     job.result={install:{step:job.summary,phase:'download',...meta,download:{file:event.label,percent:pct}}};
    }else{
     job.summary=formatUpdatePhase(phase,event)||job.summary;
     job.progress={phase,...meta};
     job.result={install:{step:job.summary,phase,...meta,...(pct!==null?{download:{file:event.label||event.model||phase,percent:pct}}:{})}};
    }
   }
   else if(event.event==='phase'){
    const phase=typeof event.phase==='string'&&event.phase?event.phase:'';
    const text=formatUpdatePhase(phase,event);
    if(text)job.summary=text;
    job.progress={phase,...meta};
    job.result={install:{step:job.summary,phase,...meta,...(pct!==null?{download:{file:event.label||event.model||phase,percent:pct}}:{})}};
   }
   else if(event.event==='waiting'){job.summary='Waiting for the running model to stop…';job.progress={phase:'waiting'};job.result={install:{step:job.summary,phase:'waiting'}};}
   else if(event.event==='models'&&event.phase==='consent'&&event.models?.length&&!instances.size)outsideModel=true;
   emit();
  };
  updateLog(`${job.kind} started (app ${thisAppVersion()??'unknown'})`);
  if(job.kind==='install-engine-file'){if(typeof args.path!=='string'||!args.path)throw new Error('Choose the engine file first.');let done;try{done=await control.installEngineFile(args.path,{onEvent,signal:job.abort.signal});}finally{try{const own=resolve(directory,'incoming-engine')+sep;if(resolve(args.path).startsWith(own))rmSync(args.path,{force:true});}catch{/* the copy in the host's own folder; a leftover is harmless */}}return {summary:updateSummary(done)==='Everything is already up to date.'?(done.results?.[0]?.note??'Nothing was changed.'):updateSummary(done),result:done};}
  if(job.kind==='rollback'){const done=await control.rollbackEngine();return {summary:'The previous engine is back. Your models and settings are unchanged.',result:done};}
  if(job.kind==='update-engine'){
   const requestedShape=typeof args.family==='string'&&args.family.startsWith('shape:')?args.family.slice('shape:'.length):null;
   if(args.stageEngine){
    if(!/^[a-f0-9]{64}$/.test(args.stageEngine)||args.stopModel||args.withControl)throw new Error('Review the engine offer again.');
    const done=await control.update({engine:true,control:false,stageEngine:args.stageEngine,wantEngine:!requestedShape,wantShape:requestedShape,onEvent,signal:job.abort.signal});
    reconcileEngineJobs({checkedAt:new Date().toISOString(),engineCurrent:true,silent:true});
    return {summary:done.results?.[0]?.note??updateSummary(done),result:done};
   }
   const explicitInstall=args.wantEngine===true||args.firstRun===true||!!requestedShape;
   if(!explicitInstall&&(snapshot.engine?.pinned || snapshot.engine?.usable && typeof control.engines==='function'))
    throw new Error('Review installed versions in Models > Engines before changing engines.');
   /* A model is loaded and the person said yes to stopping it (the dialog names it): Control downloads while it serves, stops it cleanly, updates, and leaves it stopped.
      Whatever the result, the models it stopped are kept so the app offers to start them again, on the new engine or, after a failed update, on the old one. */
   const gate=args.stopModel===true&&instances.size?updateGate(job,args.onStopping):null;
   const wantEngine=requestedShape?false:(explicitInstall||!snapshot.engine?.usable);
   try{/* force: the person pressed Update, so a version that failed its test start here earlier (held back for a day) is tried again (QAGUI-LIN 0213) */const done=await control.update({engine:true,control:false,force:true,wantEngine,wantShape:requestedShape,stopModel:!!gate,onEvent:gate?e=>{onEvent(e);gate.event(e);}:onEvent,signal:job.abort.signal});gate?.finish(true);const rows=Array.isArray(done?.results)?done.results:[];const engRow=requestedShape?rows.find(r=>r.shape===requestedShape||r.component===`strata-${requestedShape}`||r.component===`strata-${requestedShape.replace(/_/g,'-')}`||(requestedShape==='inkling2'&&r.component==='strata-inkling')):rows.find(r=>r.component==='engine'||(typeof r.component==='string'&&r.component.startsWith('strata-')&&r.component!=='strata-control'));if(requestedShape&&(!engRow||['not-used','none-for-this-pc','none-installed','wrong-make','not-in-feed','skipped','failed-before'].includes(engRow.status))){throw new Error(engRow?.note||engRow?.error||'No compatible engine package could be downloaded for this model.');}if(explicitInstall&&!requestedShape&&engRow&&['not-used','none-for-this-pc','wrong-make','not-in-feed','skipped','failed-before'].includes(engRow.status)){throw new Error(engRow.note||engRow.error||'No compatible engine package could be downloaded for this computer.');}reconcileEngineJobs({checkedAt:new Date().toISOString(),engineCurrent:true,silent:true});return {summary:updateSummary(done),result:done};}
   catch(error){
    gate?.finish(false);
    if(gate?.refusal)throw Object.assign(new Error(gate.refusal),{details:`Running outside this app: ${gate.outside.join(', ')}`});
    // Control can see a model even when Models is empty. The app cannot unload it (#10038).
    if(!gate&&!args.firstRun&&outsideModel&&error?.exitCode===7&&error.code!=='update_busy'&&!UPDATE_LOCK_HELD.test(error.message))
     throw Object.assign(new Error(OUTSIDE_MODEL),{details:error.message});
    throw error;
   }
  }
  if(job.kind==='update-strata'&&args.seamless===true){
   job.step='downloading';job.summary='Downloading update…';emit();
   const notes=[];
   const plan=args.review;
   let verdict=plan?.component==='app'?{available:true,version:plan.target}:{available:false};
   let checkProblem=null;
   if(plan){
    if(typeof args.beforeApply!=='function'||!['app','control'].includes(plan.component)||!plan.packageId||
        (plan.component==='app'&&!appUpdater))throw new Error('Review the update again.');
    if(plan.component==='control'){
     const check=await control.updateCheck({appVersion:thisAppVersion()});
     if(check.control?.status!=='available'||check.control.offered!==plan.target||check.control.identity!==plan.packageId)
      throw new Error('The Control release changed. Check for updates again.');
    }
    await args.beforeApply();
    await saveRecoverySet({directory,control,plan,snapshot,resume:captureResumeSnapshot()});
    await args.beforeApply();
   }else if(appUpdater){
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
    if(plan)await args.beforeApply();
    if(instances.size){unloaded=true;for(const id of [...instances.keys()])await unload(id,true);}
    if(verdict.available&&appUpdater){
     if(plan)await args.beforeApply();
     job.appUpdateFrom=thisAppVersion();job.appUpdateTo=verdict.version??null;emit();
     updateLog(`app update to ${verdict.version??'?'} applying; the installer will restart Strata`);
     const applyFn=typeof appUpdater.apply==='function'?appUpdater.apply:appUpdater.install;
     await applyFn({packageId:plan?.packageId,signal:job.abort.signal,onProgress:p=>{if(p.total){const pct=Math.round(100*p.downloaded/p.total);job.summary=`Applying update: ${pct}%`;emit();}}});
     appInstalledFor.add(job.id);
     return {summary:'The app update is installed. Strata will restart.',result:{results:[]}};
    }
    // A Control-only review never changes an engine, even when a newer one is available.
    if(plan)await args.beforeApply();
    const done=await withUpdateLock(job,()=>control.update({engine:false,control:true,
      ...(plan?{expectedControl:plan.packageId}:{}),onEvent,signal:job.abort.signal}));
    const controlChanged=(done.results??[]).some(x=>x.status==='updated');
    if(controlChanged||!notes.length)notes.unshift(updateSummary(done));
    const controlSwitched=switchControl();
    try{rmSync(resumePath,{force:true});}catch{}
    lastRead=0;await refresh(true).catch(()=>{});
    if(savedResume&&unloaded){job.summary='Reloading your model…';emit();await reloadFromResumeSnapshot(savedResume,job);}
    if(!controlChanged&&!verdict.available){
     return {summary:notes.filter(Boolean).join(' '),result:done};
    }
    /* Control was changed and the host already moved to it (switchControl above): there is nothing to restart, so the line that asks for a restart is not said (APP-QA 0.2.27).
       #12098: never claim "Strata is updated" while an engine update is still pending or still downloading. */
    const engineWaiting=args.engineWaiting===true||Boolean(snapshot.engine?.updateAvailable?.engine)||(done.results??[]).some(x=>x.component==='engine'&&['pending','available','deferred'].includes(x.status));
    if(engineWaiting&&controlChanged){
     return {summary:CONTROL_UPDATED_ENGINE_PENDING,result:{...done,enginePending:true,reloadWindow:true}};
    }
    const said=updateSummary(done)==='Everything is already up to date.'?notes.filter(Boolean).join(' '):(controlSwitched?updateSummary(done).replace(CONTROL_UPDATED,'Strata is updated.'):updateSummary(done));
    return {summary:said,result:{...done,reloadWindow:true}};
   }catch(error){
    if(!appInstalledFor.has(job.id)){
     try{rmSync(resumePath,{force:true});}catch{}
     if(unloaded&&savedResume)await reloadFromResumeSnapshot(savedResume,job).catch(()=>{});
    }
    throw error;
   }
  }
  const done=await control.update({engine:false,control:true,onEvent,signal:job.abort.signal});
  updateLog(`Control step finished: ${updateSummary(done)}`);
  const controlChanged=(done.results??[]).some(x=>x.status==='updated');
  const controlSwitched=controlChanged&&switchControl();
  if(args.withEngine===true){
   job.step='downloading-engine';
   job.summary=controlChanged?CONTROL_UPDATED_DOWNLOADING_ENGINE:'Downloading engine update…';
   emit();
   let engDone;
   try{
    engDone=await control.update({engine:true,control:false,force:true,wantEngine:true,onEvent,signal:job.abort.signal});
   }catch(error){
    if(controlChanged){
     job.result={controlUpdated:true,engineFailed:true,failedComponent:'engine',control:done};
     throw partialEngineUpdateError(error);
    }
    throw error;
   }
   const engineChanged=(engDone.results??[]).some(x=>x.status==='updated');
   const combined={...done,results:[...(done.results??[]),...(engDone.results??[])],controlUpdated:controlChanged,engineUpdated:engineChanged};
   if(controlChanged&&engineChanged)return {summary:CONTROL_AND_ENGINE_UPDATED,result:combined};
   if(controlChanged)return {summary:controlSwitched?'Strata is updated.':CONTROL_UPDATED,result:combined};
   if(engineChanged)return {summary:updateSummary(engDone),result:combined};
   return {summary:'Everything is already up to date.',result:combined};
  }
  const engineWaiting=args.engineWaiting===true||Boolean(snapshot.engine?.updateAvailable?.engine)||(done.results??[]).some(x=>x.component==='engine'&&['pending','available','deferred'].includes(x.status));
  /* The plain job (Terminal-style callers, older pages) used to leave the running host on the Control it started with: active.json named the new one, the page said
     "Strata is updated", and the old Control served every call until the app was restarted (APP-QA, 0.2.27: Settings > Update installed Control 0.1.74.4 while the host
     kept using 0.1.74.2). switchControl moves to the new one at once whenever nothing is running (it refuses itself while a model, a request or another job is). */
  const notes=[controlChanged&&engineWaiting?CONTROL_UPDATED_ENGINE_PENDING:(controlSwitched?'Strata is updated.':updateSummary(done))];
  if(appUpdater){
   job.summary='Looking for a new version of the app…';emit();
   let verdict;
   /* The app's own step (the shell's signed updater) comes AFTER Control's update, which already worked. Whatever happens in the app's check, Control's result stays what it was:
      the job stays done and its summary does not follow a success with a failure sentence (W-F1, 0.2.16 retest: "Strata is updated... The app updater is not ready yet." read as a
      failure after a success). "Not ready" (the window process has not handed over the shell's updater) and "did not work" (the feed could not be reached) go to the update log; the
      Settings recheck that follows every finished update then says "couldn't check for a new version of the app itself", raw text behind Details. Only when Control changed
      nothing is the app's side said in the summary, because then it is all the person asked for. Browser mode keeps its own plain sentence (it says what to do). */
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
  return {summary:notes.filter(Boolean).join(' '),result:{...done,...(controlChanged&&engineWaiting?{enginePending:true}:{})}};
 }
 /* The engine update with a model loaded (strata update --stop-model --output jsonl). The `models` events say what Control is doing to the models; this turns them into the app's own
    state: the model leaves the list when it is stopped, and a model the app did not start is never stopped (the update is ended before anything is downloaded). */
 function updateGate(job,onStopping){
  const mine=new Map([...instances.values()].filter(i=>i.profile).map(i=>[i.profile,i])),stopped=[],gate={refusal:null,event(e){
   if(e.event!=='models')return;
   const models=Array.isArray(e.models)?e.models:[],label=m=>mine.get(m.profile)?.label??m.name??'The model';
   if(e.phase==='consent'){
    const other=models.filter(m=>!mine.has(m.profile));
    if(other.length){gate.refusal=OUTSIDE_MODEL;gate.outside=other.map(label);job.abort.abort();return;}
    job.step='getting-ready';job.models=models.map(label);job.summary=`Getting the new engine ready. ${job.models.join(' and ')} keeps running until it is ready.`;
   }
   else if(e.phase==='stopping'){onStopping?.();for(const m of models){const i=mine.get(m.profile);if(i)i.status='unloading';}job.step='stopping';job.models=models.map(label);job.summary=`Stopping ${job.models.join(' and ')}. Answers in progress finish first.`;}
   else if(e.phase==='stopped'){for(const m of models){const i=mine.get(m.profile);if(i&&instances.get(i.id)===i){instances.delete(i.id);stopped.push(i);if(defaultId===i.id)defaultId=instances.keys().next().value??null;}}job.step='stopped';job.models=models.map(label);job.summary=`${job.models.join(' and ')} stopped. Updating the engine…`;}
   emit();
  },finish(updated){stoppedForUpdate=stopped.length?{updated,at:new Date().toISOString(),instances:stopped}:null;emit();}};
  return gate;
 }
 /* "Start again with the same settings": the stopped model's saved profile (the run file it was started with) is started again; the engine in use is whichever Control has primary now. */
 async function restartStopped(job){
  const offer=stoppedForUpdate;if(!offer?.instances?.length)throw new Error('There is no stopped model to start again.');
  stoppedForUpdate=null;emit();
  const labels=[];
  for(const old of offer.instances){
   try{await startSaved(job,old);}catch(error){if(job.state==='running')nextLoad=Date.now()+lostWindowMs;/* a goal tries again */throw error;}
   labels.push(old.label);
  }
  return {summary:`${labels.join(' and ')} ${labels.length>1?'are':'is'} running again with the same settings.`};
 }
 /* The models that a load took the place of, until it is ready. Jobs are shown and saved, and a run config holds the key: so not in the job. */
 const replaced=new WeakMap();
 async function bringBack(job){
  const kept=replaced.get(job);replaced.delete(job);if(!kept||closing)return;
  for(const {instance,config,wasDefault} of kept){
   if(job.state!=='running'||instances.has(instance.id))continue;
   try{writeFileSync(instance.configPath,config,{mode:0o600});await control.saveProfile(instance.profile,instance.configPath);await startSaved(job,instance);if(wasDefault)defaultId=instance.id;append(instance.id,'The other model did not start, so this one was started again.');}
   catch(error){append(instance.id,`It could not be started again: ${String(error?.message??error).slice(0,300)}`);await dropFailedInstances().catch(()=>{});}
  }
 }
 /* The saved profile again, on the engine that Control uses now. */
 async function startSaved(job,old){
   const instance={...old,status:'loading',phase:'loading',error:null,metrics:null,servedSlots:undefined,servedContext:undefined,loadedAt:new Date().toISOString()};delete instance.refused;delete instance.held;
   instances.set(instance.id,instance);if(!defaultId||!instances.has(defaultId))defaultId=instance.id;job.summary=`Starting ${instance.label}. Loading can take a few minutes.`;emit();
   await autoDrafterFor(job,instance.model,`Starting ${instance.label}. Loading can take a few minutes.`);
   let wait=960;try{const {config,entry}=record(instance.model);wait=startWaitFor(config,entry,instance.model);}catch{/* the usual wait */}
   try{
    rememberLaunch(instance,await control.start(instance.profile,{waitSeconds:wait,...drainOf(instance)}));
    const deadline=Date.now()+300000;let ready=false;
    while(!ready&&Date.now()<deadline&&job.state==='running'){try{const response=await fetcher(`http://127.0.0.1:${instance.port}/health`,{headers:{authorization:`Bearer ${instance.key}`},signal:AbortSignal.timeout(2000)});ready=response.ok;}catch{/* not yet */}if(!ready)await new Promise(resolve=>setTimeout(resolve,1200));}
    if(!ready)throw new Error('Loading took more than five minutes. Check the engine log and free memory.');
    await noteContext(job,instance,instance.key);instance.status='ready';instance.phase='idle';if(serverIdentities.has(instance))await noteDrafting(job,instance,instance.key);ensurePoll();emit();
   }catch(error){
    await stopOwned(instance).catch(()=>{});
    instance.status='error';instance.error=humanStartError(error);emit();throw new Error(`${instance.label} did not start again. ${instance.error}`);
   }
 }
 function dismissRestart(){stoppedForUpdate=null;emit();return state();}
 function updateSummary(done){const isEngine=c=>c==='engine'||(typeof c==='string'&&c.startsWith('strata-')&&c!=='strata-control');const r=[...new Set((done.results??[]).filter(x=>x.status==='updated'||x.status==='installed').map(x=>x.shape&&x.note?x.note:isEngine(x.component)?'The engine is updated and ready.':CONTROL_UPDATED))];return r.length?r.join(' '):'Everything is already up to date.';}
 function execute(cmd,args,cwd){return new Promise((resolve,reject)=>{let output='';const process=spawnProcess(cmd,args,{cwd,stdio:['ignore','pipe','pipe']});process.stdout.on('data',c=>{output+=c;if(output.length>100000)process.kill();});process.stderr.on('data',c=>append('update',c.toString()));process.on('error',reject);process.on('exit',code=>code===0?resolve(output):reject(new Error('Git could not update this installation. Open diagnostics.')));});}
 /* The run config as it is on disk now (the load wrote its Drafting choice there, prepareDrafter / rememberSetting, after this load read the file): the write at ready starts from it, so a chosen Off, MTP or DFlash2 is kept for the next start (0.2.15 release test T6-app). */
 /* A file that another program holds is waited for (1 s), then it is an error: something else in its place would be written over the settings of the person. */
 const savedText=path=>{try{return retryLocked(()=>readFileSync(path,'utf8'));}catch(error){throw error.code==='EBUSY'?Object.assign(error,{message:IN_USE}):error;}};
 /* The fallback is for a damaged file. */
 function savedNow(path,fallback){const text=savedText(path);try{return checkedSettingsConfig(text);}catch{return fallback;}}
 /* Every write of a model's run config keeps the person's options: those they wrote into "args" or "user_args" since the file was last written are read from the file itself, go over what the caller built, and "args_written" is refreshed. */
 /* The config exactly as given (writeModelConfig keeps the options of the file on disk that `next` no longer has, which a removed option must not do). */
 function writeConfigExact(path,next){writeFileSync(path+'.bak',savedText(path),{mode:0o600});chmodSync(path+'.bak',0o600);replaceConfig(path,next);}
 /* Windows gives a read-only file the same error as one that is held. Waiting for it would hold up the whole host for a second. */
 function replaceConfig(path,next){if(process.platform==='win32')accessSync(path,constants.W_OK);replaceFile(path,JSON.stringify(next,null,2)+'\n',{prepare:temp=>chmodSync(temp,0o600)});}
 function writeModelConfig(path,next){const current=savedNow(path,{});const mine=mergeUserArgs(captureUserArgs(current),next[USER_KEY]??[]);next=stampedUserArgs(next,mine);if(JSON.stringify(current)===JSON.stringify(next))return;writeConfigExact(path,next);}
 async function tune(job,args){
  await refresh(true);if(job.state!=='running')return;
  const chosen=recordToChange(args.model);
  verifyLoad(chosen.entry, chosen.config, {model: args.model});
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
  const current=recordToChange(args.model),values=resourceFor(current.config);
  const next={...current.config,...values,ui_resource_profile:args.profile};
  writeModelConfig(current.path,next);
  job.summary='Applying your resource preference and loading the model…';emit();
  const loaded=await loadEngine(job,{model:args.model,multiple:false,vision:(isNativeStrata(current.config)||current.config.vision)?args.vision:'no',...(args.visionUnavailable===true?{visionUnavailable:true}:{})});
  if(job.state!=='running'||!loaded?.instanceId)return;
  job.summary='Checking your model’s speed…';emit();
  const measured=await benchmark(job,{instanceId:loaded.instanceId,quick:true});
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
  const cfg=tuneConfig(args);
  if(externalRunning().length)throw new Error('Stop the native server running outside this UI before tuning.');
  if(busy(requests().filter(r=>instances.has(r.instanceId))))throw new Error('Finish requests before tuning.');
  await autoDrafterFor(job,args.model,'Finding the fastest settings for your PC…');if(job.state!=='running')return;
  for(const id of [...instances.keys()])await unload(id);
  if(job.state!=='running')return;
  job.summary='Finding the fastest settings for your PC…';emit();
  const room=args.resourceProfile==='work';
  return withTuneConfig(directory,cfg,path=>autotuner.start(job,job.kind==='recheck'?'recheck':'tune',{configPath:path,presetId:args.presetId,mode:args.mode,use:args.use,goal:room?'room':'speed',leaveRam:room?20:0,allowSmallDifferences:args.allowSmallDifferences===true,name:args.name},{onProgress:p=>{job.summary=p.text??job.summary;emit();}}));
 }
 /* A request that comes right after a host restart (the first read of the installation, started at the host's start, has not finished) used to be refused with "Connect the native Strata installation first" (rc0235 QA): it
    waits for the connection (the read already running, or one started now) for at most connectWaitMs, then goes on; only if the installation is still not connected is it refused, with the same words. An answer that is already
    there (a connected installation, an operation that needs none, an unsupported word) is given at once, as before. */
 const OPERATION_KINDS=['install','load','prepare-load','pictures','benchmark','tune','autotune','recheck','calibrate','update-engine','update-strata','rollback','install-engine-file','remove','reset','update-model','drafter','drafter-decline','restart-models'];
 async function waitForConnection(){
  let timer;const limit=new Promise(resolve=>{timer=setTimeout(resolve,connectWaitMs);timer.unref?.();});
  try{await Promise.race([refresh(false).catch(()=>{}),limit]);}finally{clearTimeout(timer);}
 }
 let inflightLoad;
 function operation(kind,args={}){
  if(kind==='load'&&snapshot.available){
   const key=createHash('sha256').update(JSON.stringify(args)).digest('hex');
   if(inflightLoad?.key===key&&jobs.get(inflightLoad.id)?.state==='running')
    return state().jobs.find(j=>j.id===inflightLoad.id);
   const started=operationNow(kind,args);
   inflightLoad={key,id:started.id};
   return started;
  }
  if(snapshot.available||closing||!OPERATION_KINDS.includes(kind)||(packaged&&(COMPONENT_KINDS.includes(kind)||kind==='restart-models')))return operationNow(kind,args);
  return waitForConnection().then(()=>operationNow(kind,args));
 }
 function operationNow(kind,args={}){if(!OPERATION_KINDS.includes(kind))throw new Error('Choose a supported native operation.');if(kind==='restart-models'&&!packaged)throw new Error('Choose a supported native operation.');if(!snapshot.available&&!(packaged&&(COMPONENT_KINDS.includes(kind)||kind==='restart-models')))throw new Error(snapshot.error??'Connect the native Strata installation first.');if(kind==='install'||kind==='load'||kind==='prepare-load'){const refusal=engineRefusal(snapshot.catalog,args.model,snapshot.engineInfo,{action:kind});if(refusal)throw new Error(refusal);}return begin(kind,job=>kind==='install'?install(job,args):(kind==='load'||kind==='prepare-load')?loadEngine(job,args).catch(async error=>{await dropFailedInstances().catch(()=>{});await bringBack(job);emit();throw error;}):kind==='pictures'?picturesOnly(job,args):kind==='benchmark'?benchmark(job,args):kind==='tune'?tune(job,args):kind==='autotune'||kind==='recheck'?autotune(job,args):kind==='remove'?removeModel(job,args):kind==='reset'?resetModel(job,args):kind==='update-model'?updateModelFile(job,args):kind==='drafter'?drafterDownload(job,args):kind==='drafter-decline'?declineDrafter(job,args):kind==='restart-models'?restartStopped(job):program(job,args),{guided:args.guided===true,model:args.model,...(kind==='install'?{catalogId:args.customModelId??args.catalogId,imported:!!args.gguf_dir}:{}),...(args.family?{family:args.family}:{})});}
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
 async function stopForFolderChange(stopRunning, expectedInstances) {
  if ([...jobs.values()].some(j=>j.state==='running')) throw new Error('Finish or stop the download to change the folder.');
  if (expectedInstances !== undefined && !sameInstances(expectedInstances, [...instances.keys()])) throw new Error(instancesChanged);
  if(instances.size){
   if(!stopRunning)throw Object.assign(new Error('A model is running. Stop it first, then change the folder.'),{code:'running'});
   for(const id of [...instances.keys()])await unload(id);
  }
  if (instances.size) throw new Error(instancesChanged);
 }
 async function startModelsFolder({folder:input,choice,stopRunning=false,expectedInstances}){
  if(!packaged)throw new Error('Changing the models folder is part of the Strata app.');
  if(!['move','keep','empty'].includes(choice))throw new Error('Choose what to do with your models.');
  if([...jobs.values()].some(j=>j.state==='running'))throw new Error('Finish or stop the download to change the folder.');
  const plan=await planModelsFolder(input);
  if(plan.issue)throw Object.assign(new Error(plan.issue.message),{details:plan.issue.details,code:plan.issue.code});
  if(!plan.choices[choice].possible)throw Object.assign(new Error(plan.choices[choice].reason||'That choice is not possible here.'),{code:'not_possible'});
  await stopForFolderChange(stopRunning,expectedInstances);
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
 async function finishInterruptedMove({stopRunning=false,expectedInstances}={}){
  const st=await interruptedMove();if(!st)throw new Error('No move was interrupted.');
  if([...jobs.values()].some(j=>j.state==='running'))throw new Error('Finish or stop the download to change the folder.');
  await stopForFolderChange(stopRunning,expectedInstances);
  return runModelsMove(st.from,st.to,(from,to,options)=>control.resumeModelsMove(from,options));
 }
 async function leaveInterruptedMove(){
  const st=await interruptedMove();if(!st)throw new Error('No move was interrupted.');
  if([...jobs.values()].some(j=>j.state==='running'))throw new Error('Finish or stop the download to change the folder.');
  const result=await control.leaveModelsMove(st.from,{installDir:repo()});
  invalidateDiskSpace();lastRead=0;await refresh(true);
  return {done:true,folder:st.from,partial:st.to,removed:result.removed??0,restored:result.restored??0};
 }
 async function cancel(id){const job=jobs.get(id);if(!job||job.state!=='running')throw new Error('This operation is no longer running.');if(job.refreshAbort&&!job.refreshAbort.signal.aborted){job.refreshAbort.abort();job.summary='Skipping the draft layer update…';emit();return state();}   /* the first Stop while the draft layer is being updated skips only that update: the model loads with the earlier one */job.engineAbort?.abort();/* (a load's drafter download too, not only an install's engine download) */if(job.kind==='install'&&job.abort){job.abort.abort();/* the move to the main engine (moveToMain): Control's own program ends, the run config is as it was */}else if(job.kind==='install'){await tool('strata_install',{cancel:true});}else if(job.kind==='models-move'){/* a safe stop: the copy in flight is dropped, files already moved stay */try{writeFileSync(job.cancelFile,'stop');}catch{/* the run ends anyway */}job.summary='Stopping…';emit();return state();}else if(job.abort)job.abort.abort();else if(job.process){if(!['tune','calibrate','autotune','recheck'].includes(job.kind))throw new Error('File updates cannot be cancelled safely while files are being replaced.');job.state='cancelled';await stopProcess(job.process);}if(job.kind==='load'||job.kind==='restart-models')nextLoad=Infinity;job.state='cancelled';job.summary=job.kind==='install'?'Stopped. Completed downloads are kept.':'Stopped.';emit();return state();}
 /** #12587: dismiss a finished/failed native operation card so stale install errors can be cleared from Downloads -> Needs attention. */
 function dismissJob(id){const job=jobs.get(id);if(!job)throw new Error('This operation is no longer listed.');if(job.state==='running')throw new Error('Stop the operation before dismissing it.');job.dismissed=true;emit();return publicState();}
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
 async function close(){closing=true;clearInterval(timer);timer=null;if(fastPollTimer){clearTimeout(fastPollTimer);fastPollTimer=null;}clearMcpIdle();
  /* What a job started with a signal ends first. The drafter and the picture reader are fetched (and packed, for minutes) by a Control program under the job's engineAbort / abort: only job.abort was
     aborted here, so a quit during "Prepare and load" at that step left the drafter download running and writing (0.2.16 retest, p1004: the disk fell to 13 GB free after the app had stopped). */
  for(const job of jobs.values()){job.abort?.abort();job.engineAbort?.abort();}
  const installing=packaged&&(installStart||[...jobs.values()].some(j=>j.kind==='install'&&j.state==='running'));if(installing)await stopInstallForQuit();const operations=[];for(const job of jobs.values()){job.abort?.abort();if(job.process)operations.push(stopProcess(job.process));if(job.state==='running'&&!(job.kind==='update-strata'&&typeof job.appUpdateFrom==='string'))job.state='cancelled';}/* (an app update ends the app on purpose: its job stays running, so the next start can say it finished) */await Promise.all(operations);await Promise.all([...instances.keys()].map(id=>unload(id,true).catch(()=>{})));
  /* Whatever Control program of this host is still running now (a fetch nobody holds a signal for) ends with the app. */
  if(typeof control?.killChildren==='function')await control.killChildren().catch(()=>{});
  jobStore.close();disconnect();}
 // Remove nonserializable process references from public jobs.
 const publicState=()=>{const value=state();value.jobs=value.jobs.map(({process,engineAbort,rawResult,...job})=>job);return value;};
 /* Each ready engine's own /v1/models says which reasoning levels it supports and its current default (#7539). Read at listing time so a changed default is current; a failed read omits the fields. */
 async function reasoningByInstance(){const ready=[...instances.values()].filter(dispatchable);const found=await Promise.all(ready.map(async instance=>{try{const r=await fetcher(`http://127.0.0.1:${instance.port}/v1/models`,{headers:{authorization:`Bearer ${instance.key}`},signal:AbortSignal.timeout(2000)});if(!r.ok)return null;const reasoning=reasoningMetadataFromModelList(await r.json(),instance.apiModelId);return reasoning?[instance.id,reasoning]:null;}catch{return null;}}));return Object.fromEntries(found.filter(Boolean));}
 async function localPreview(path){if(!packaged)throw new Error('Checking local model files is part of the Strata app.');if(typeof path!=='string'||!path.trim()||[...path].some(c=>c.charCodeAt(0)<32))throw new Error('Choose a folder.');return control.importPlan(path.trim());}
 // Only host-owned callbacks may enter this lock. The public operation route accepts no callback.
 function engineJob(kind, run) {
  if(closing || !packaged)throw new Error('Engines are unavailable.');
  return begin(kind, async job => {
   const result=await run(job,emit);
   lastRead=0;
   return result;
  });
 }
 /** #12568: installed ready models whose saved run config enables `lazy_load: true` and are not currently running. */
 function lazyModels(){
  const loadedModels=new Set([...instances.values()].map(i=>i.model).filter(Boolean));
  const out=[];
  for(const entry of (snapshot.installed?.models??[])){
   if(!entry?.ready||!entry.model||loadedModels.has(entry.model))continue;
   const cfgPath=entry.configPath??(entry.config?join(repo(),entry.config):null);
   if(!cfgPath)continue;
   const cfg=readJson(cfgPath,null);
   if(!cfg||cfg.lazy_load!==true)continue;
   const apiModelId=typeof cfg.model_name==='string'&&cfg.model_name?cfg.model_name:entry.model;
   const aliases=Array.isArray(cfg.aliases)?cfg.aliases.filter(a=>typeof a==='string'&&a):[];
   out.push({
    model:entry.model,
    apiModelId,
    label:entry.label||apiModelId,
    context:entry.context||cfg.context||null,
    vision:Boolean(cfg.vision||nativeStrataVisionShard(cfg)),
    aliases,
   });
  }
  return out;
 }
 async function ensureLazyLoaded(asked,{timeoutMs=300000}={}){
  const candidates=lazyModels();
  if(!candidates.length)return null;
  let target=null;
  if(typeof asked==='string'&&asked.trim()){
   const needle=asked.trim().toLowerCase();
   target=candidates.find(m=>m.apiModelId.toLowerCase()===needle||m.model.toLowerCase()===needle||m.aliases.some(a=>a.toLowerCase()===needle))??null;
  }else if(candidates.length===1){
   target=candidates[0];
  }
  if(!target)return null;
  const started=await operation('load',{model:target.model});
  const jobId=started?.id;
  const deadline=Date.now()+timeoutMs;
  while(jobId&&Date.now()<deadline){
   const cur=jobs.get(jobId);
   if(!cur||cur.state!=='running')break;
   await new Promise(resolve=>{const t=setTimeout(resolve,100);t.unref?.();});
  }
  return [...instances.values()].find(i=>dispatchable(i)&&i.model===target.model)??null;
 }
 return {state:publicState,engineJob,reconcileEngineJobs,reasoningByInstance,drafterOptions,downloadSource,saveDownloadSource,hasPendingResume:()=>existsSync(resumePath),writeUpdateResume,ramReserve,saveRamReserve,modelPort,saveModelPort,promptCacheSpread,savePromptCacheSpread,autoLoad,saveAutoLoad,settingsHints,tuneStatus,tuneEffective,tuneOff,tunePresets:{list:()=>autotuner.list(),action:(kind,id,extra)=>autotuner.action(kind,id,extra),undoFor:async args=>withTuneConfig(directory,tuneConfig(args),path=>autotuner.undoFor(path))},refresh,localPreview,configure,setDownloadDirectory,planModelsFolder,startModelsFolder,interruptedMove,finishInterruptedMove,leaveInterruptedMove,plan,settings,save,saveRunSettings,conversationCache,settingsFile,openSettingsFile,operation,resetPlan,dismissRestart,dismissJob,cancel,async unload(id,force){const model=instances.get(id)?.model,s=await unload(id,force);noteUnloaded(model);return s;},loadLast,onlyByHand,noteRefusal,resolveInstance,poll,resumeAfterSleep,hasPollTimer:()=>timer!==null,hasMcpClient:()=>child!==null,logs:()=>logs.slice(),benchmarkReport:()=>normalizeBenchmarkReport(readJson(join(directory,'native-benchmark.json'),null)),setDefault(id){defaultId=resolveInstance(id).id;emit();return publicState();},hasLive:()=>[...instances.values()].some(i=>i.status==='ready'),hasActiveWork:()=>[...instances.values()].some(i=>i.status==='loading'||(i.status==='ready'&&i.phase&&!['idle','unavailable','unloaded'].includes(i.phase)))||busy(requests().filter(r=>instances.has(r.instanceId))),readyInstances:()=>[...instances.values()].filter(dispatchable),lazyModels,ensureLazyLoaded,reservedPorts:()=>[...instances.values()].map(i=>i.port),defaultInstanceId:()=>defaultId,close};
}
