import { useEffect, useSyncExternalStore } from 'react';
import { api } from './client';
import { nativeActivity } from './monitor-activity';
import { instanceReady } from './no-model';
import type { Hardware, RuntimeModels } from './types';
export interface GpuChoiceOption {key:string;cards:number[];label:string;verdict:'fits'|'tight'|'spills'|'unknown';words:string;notes:string[];recommended:boolean}
export interface GpuChoice {options:GpuChoiceOption[];recommended:string|null;ignored:{name?:string;why_ignored:string}[];cards:number}
interface CompanionFit {
  build: string;
  recommended: boolean;
  recommended_build?: string;
  mode: string;
  words?: string;
  placement: {vram_gb: number; ram_gb: number; ssd_gb: number};
  unified: boolean;
  context: number;
  contexts?: number[];
  parallel?: number;
  parallel_choices?: number[];
  parallel_max?: number;
  vision?: boolean;
  vision_device?: 'cpu' | 'gpu';
  vision_ram_gib?: number;
  feasible: boolean;
  backend?: 'cuda' | 'hip' | 'metal' | 'sycl';
  shipped?: boolean;
  backend_words?: string | null;
  cards?: number;
}
export interface NativeSize {
  /** Meta Muse-Glimmer 1.5 30B (strata_control/glimmer_fit.py through the catalog). */
  glimmer?: CompanionFit & {kv?: string; kv_choices?: string[]; dflash?: boolean; suffix?: boolean; host_selector?: string; effort_levels?: string[]; default_effort?: string} | null;
  dsv41?: CompanionFit & {dspark?: boolean; dspark_mode?: string; engram_format?: string; min_vram_gb?: number} | null;
  /** The first engine that reads this size's files (the catalog), and whether the installed engine is older: the screen then says "needs a newer engine" and offers the update. */engine_min?:string|null;/** A Qwen4 .strata build: does the installed engine folder hold `strata-q4-lite` (its program)? false = "needs a newer engine"; absent/null = not judged. */engine_has_program?:boolean|null;needsNewerEngine?:boolean;id:string;model:string;about:string;download_gb:number;ram_needed_gb:number;experts_gb:number;on_this_pc:string|null;/** The files without the lookup table (the download minus the n-gram / PLE / Engram file): what the fit label and the "Needs" figure use. */fit_gb?:number|null;format?:string;/** The make of card a build runs on (a Hy4-Flash GGUF build: "nvidia"), and its short name in the version list. */gpu_vendor?:string;label?:string;/** Qwen3.6: its own context rule (strata_control/own_path_fit.py via the catalog, #5715). */context_fit?:import('./native-fit').ContextFit|null;/** Tencent Hy4-Flash: where the build's experts go on this PC (strata_control/hy4_fit.py via the catalog). */hy4?:{placement?:{vram_gb:number;ram_gb:number;ssd_gb:number};mode:'ram_vram_zero_ssd'|'near_resident_ssd'|'cross_tier_ssd';recommended:boolean;unified:boolean;engram_gb?:number;engram_type?:string;gsq_rco?:boolean;dfly_file?:string;vision_mode?:string;/** A GGUF build (ISTA-DASLab GSQ-RCO, AngelSlim, Xylolabs): the RAM it wants against this PC's, in words (strata_control/hy4_gguf.py fit_words). */gguf?:boolean;ram_need_gb?:number;fit?:{level:'ok'|'tight'|'unknown';text:string;suggest:string|null};context?:number}|null;/** Inkling-2-Mini: hardware placement & auto-selection (strata_control/inkling_fit.py via the catalog). */inkling?:{placement:{vram_gb:number;ram_gb:number;ssd_gb:number;full_vram?:boolean};mode:'full_vram'|'ram_vram_zero_ssd'|'near_resident_ssd'|'cross_tier_ssd';recommended:boolean;unified:boolean;context:number;kv_gb:number;parallel_choices?:number[]}|null;/** inclusionAI Ling-3.2-Air: the memory tier this PC gets (terminal/strata_control/ling32_fit.py via the catalog) and what is different about this make of card (codes in notes; no speed figure). */ling32?:{tier:'A'|'B'|'C'|null;placement:{vram_gb:number;ram_gb:number;ssd_gb:number};mode:'ram_vram_zero_ssd'|'cross_tier_ssd';recommended:boolean;unified:boolean;context:number;feasible:boolean;backend?:'cuda'|'hip'|'metal'|'sycl';engine_exists?:boolean;mac?:boolean;mac_advice?:string|null;mtp_default?:boolean;notes?:{code:string;card?:string;cards?:string[];ram_gb?:number;below?:boolean;advice?:string}[]}|null;/** NemoChonk-Nano-95B-A7B (strata_control/nemochonk_fit.py through the catalog): the same shape as ling32 above. tier A = everything in video memory, B = the hot experts there and the rest in RAM, C = part read from the SSD (mode cross_tier_ssd); it starts on an 8 GB card with the rest in RAM or on the SSD. */nemochonk?:{tier:'A'|'B'|'C'|null;tier_word?:string;placement:{vram_gb:number;ram_gb:number;ssd_gb:number};mode:'ram_vram_zero_ssd'|'cross_tier_ssd';words?:string;recommended:boolean;unified:boolean;context:number;warnings?:unknown[];feasible:boolean;need_more_gb?:number;vision?:boolean;dmtp5?:boolean;kv?:string;elastic?:boolean;resident_pct?:number;backend?:'cuda'|'hip'|'metal'|'sycl';mac?:boolean;no_card?:boolean;cards?:number;/** false: this release ships no engine for this backend on this platform (nemochonk_family.SHIPPED_BACKENDS) */shipped?:boolean;backend_words?:string|null;/** the plain sentences of the Models page: where pictures are read (and its RAM), and why drafting is not there (null when it is) */vision_words?:string;vision_device?:'cpu'|'gpu'|null;vision_ram_gib?:number;drafting_words?:string|null;engine_exists?:boolean}|null;/** The size is not offered on this computer (Control: offered false); offered_note says why. */offered_note?:string|null;/** Qwen4-35B-A3B (strata_control/qwen4_fit.py through the catalog): the build and PLE table this PC gets, where the model lives (mode), the memory it needs, the engine row of this card and whether the engine reads pictures. */qwen4?:{
  build: import('./qwen4').Qwen4Build | typeof import('./qwen4').QWEN4_GGUF_CATALOG_BUILDS[number] | string;
  recommended_build?: string;
  context?: number;
  placement?: { vram_gb: number; ram_gb: number };
  feasible?: boolean;
  files?: string[];
  warnings?: string[];
  /** The model's own context menu (qwen4_fit.CONTEXTS: 8K to 1M). */contexts?:number[];ple:'Q4'|'Q8'|'Q8_0'|'BF16'|null;recommended_ple?:'Q4'|'Q8';mode:'resident'|'hybrid'|'drive'|'unified'|'short';recommended?:boolean;unified?:boolean;vram_need_gib?:number;ram_need_gib?:number;download_gb?:number;backend?:'cuda'|'hip'|'metal'|'sycl';engine_exists?:boolean;engine_images?:boolean;/** Compact / Balanced: the one plain line for an AMD card when the v3 file no longer fits it but v2 did (qwen4_family.tier_update_hint). */update_hint?:string|null;loop_available?:boolean;/** Parallel requests (.strata builds on NVIDIA / AMD): offered, the menu, the largest, and the measured default for this card and context (qwen4_family.parallel_for). */parallel_ready?:boolean;parallel_choices?:number[];parallel_max?:number;parallel_default?:number;/** The K/V formats this build takes on this card (qwen4_family.kv_choices), the one it starts with, and what Auto does with the draft layer here. */kv?:string;/** true when nobody named a format and the default was stepped down (int8 -> k8v4 -> q4_0) so the context fits; kv_note says so in one line. */kv_stepped?:boolean;kv_note?:string|null;kv_choices?:string[];kv_default?:string;mtp_default?:boolean;mtp_available?:boolean;dflash2_ready?:boolean;/** 0.2.33 (owner: everyone can select DFlash2): Control's one line why DFlash2 cannot be chosen on this PC (qwen4_family.dflash2_reason); null where it can. The menu shows DFlash2 disabled with it, never hidden. */dflash2_note?:string|null;/** where DFlash2 can be chosen but was measured slower than the MTP on this class of card (Pascal): Control's one line (qwen4_family.dflash2_hint) */dflash2_hint?:string|null;/** AMD-ONE 0.2.33: this tier runs on the main strata here (one request; AMD by the gated card classes): the server turns Read pictures on for an AMD tier only then (server/native-vision.mjs). */main_route?:boolean;/** The word table (PLE) choice of this build (the kquants, GSQ-RCO-IQ3_S; empty elsewhere): each table's size and, for the full-precision one, the one line when this PC streams it from the drive. */ple_options?:{id:'default'|'bf16';label:string;kind:string;gb:number;note:string|null;/** what choosing it adds on the card (Control's plan, the same as setup's): RAM where it is held in RAM, the download unless it is on the disk */ram_extra_gb?:number;download_extra_gb?:number}[];ple_hint?:string|null;notes?:{code:string;card?:string;cards?:string[];ram_gb?:number;advice?:string}[]}|null;installed:boolean;/** Model files are already present on disk in the models folder even before a run config is created (#7216 / SQv2-20). */files_on_disk?:boolean;/** Path to the discovered local .strata/.gguf weight file on disk when unregistered. */local_files_path?:string;/** Remaining download size in GB when primary model files are already on disk. */remaining_download_gb?:number;/** Inkling-2-Mini: false for a quant 0.2.23 no longer offers (listed only while it is installed; never recommended, never downloaded). */offered?:boolean;/** The line of credit shown with the version (GSQ-RCO: GSQ + RCO by IST Austria DASLab, Apache-2.0). */credit?:string;/** Installed, but the file is an older one than the one offered now (SQ-20 of 0.2.22): the list says so; the old file keeps working and is never deleted. */update_available?:boolean;gpu_options?:GpuChoice|null;images?:boolean;imagesCapable?:boolean;/** A custom build (the person's own .strata or .gguf, used in place): its id is its own run config; `model` is the closest official build. */custom?:boolean;displayName?:string;customBytes?:number;}
export interface NativeFamily {family:string;title:string;about:string;experimental:boolean;images:boolean;sizes:NativeSize[];/** A model of the signed update feed (shown after the built-in ones); `available:false` = this engine does not run it, `unavailable_reason` says so in plain words. */feed?:boolean;available?:boolean;unavailable_reason?:string}
export interface NativeField {id:string;label:string;group:string;type:'number'|'boolean'|'string'|'enum'|'array';min?:number;max?:number;choices?:string[];hint?:string;supported?:boolean}
export interface NativeJob {id:string;catalogId?:string;imported?:boolean;dismissed?:boolean;resolvedAt?:string;finishedAt?:string;kind:string;guided?:boolean;model?:string;family?:string;state:'running'|'done'|'error'|'cancelled';startedAt:string;summary:string;error:string|null;details?:string;result:Record<string,any>|null;progress?:{phase?:string;done?:number;total?:number;percent?:number|null;stage?:string;elapsed_s?:number;model?:string;[key:string]:any}|null;/** An engine or Strata update beside a loaded model: which step it is on and the models it concerns (the app words these itself). */step?:'downloading'|'applying'|'getting-ready'|'stopping'|'stopped';models?:string[]}
export interface NativeInstance {id:string;/** Explicit tensor-parallel degree (2 when TP=2 is active across two GPUs). */tpDegree?:number;/** The model runs, but its run config could not be written. */unsavedNote?:string;/** The server does not start its crashing engine again for some minutes; `error` says why. */held?:boolean;/** #10762: the version of the engine program that serves this instance. */engineVersion?:string|null;backend?:string|null;/** #7918: the model loaded without its draft layer or drafter; the page offers the download (kind, size in GB). */drafterOffer?:{kind:"mtp"|"dflash2";gb:number|null};/** the same while the file is missing, whatever the person answered to the offer: the Drafting choice names the download */drafterMissing?:{kind:"mtp"|"dflash2";gb:number|null};drafterReady?:boolean;/** which drafter the Download on this loaded model fetched (0.2.33): DFlash2 offers "Reload to use DFlash2", since the running engine keeps its drafter until the next load */drafterReadyKind?:"mtp"|"dflash2";/** a Qwen4 model whose engine cannot read pictures yet (false): the load works, attaching a picture says it comes later */visionReady?:boolean;apiModelId:string;model:string;label:string;/** A custom build (the person's own model files, used in place). */custom?:boolean;arch?:string|null;aliases?:string[];vision?:boolean;resourceProfile?:'work'|'performance'|null;context?:number;port:number;gpus:number[];status:'loading'|'ready'|'unloading'|'error';phase:string;loadedAt:string;error:string|null;/** One short line when the model was loaded without picture reading although it was on (no internet for the picture files, no room on the disk). */picturesNote?:string;metrics:Record<string,any>|null}
export type ModelExtra = 'vision' | 'drafting';
export interface ModelReadiness {
  action: 'load' | 'repair' | 'prepare' | 'engine' | 'locate';
  revision: string;
  reason?: string;
  missing?: ModelExtra;
  optional?: ModelExtra[];
}
export interface NativeState {
  /** The host has not had an answer from Control yet (it is still starting): not "nothing installed". */
  checking?: boolean;
  /** The picture reader (strata-vision) is installed with the engine, so models marked for pictures can read them here. */
  /** Strata Control's view of the engine for this computer (the app): usable false = none found or recognised; `notice` says why in plain words. */
  engine?:{usable:boolean;notice?:string|null;wrongMake?:boolean;version?:string|null;/** Installed shape engines (e.g. strata-inkling, strata-hy4) reported by Control. */shapes?:{shape:string;component:string;usable:boolean;version?:string|null;backend?:string|null;notice?:string|null}[];/** What the last update check found newer (kept on this PC, read without the network): the engine, the app. */updateAvailable?:{engine?:string|null;app?:string|null}|null};
  visionReader?: boolean;/** The installed app (Strata Control is bundled): picture files, engines and updates go through it. */packaged?: boolean;available:boolean;repo:string;downloadDirectory?:string;/** Free bytes on the drive that holds the models folder. */downloadFreeBytes?:number|null;downloadTotalBytes?:number|null;/** Known Strata model folders with live free space for per-download folder selection (#10905 / F-19). */knownFolders?:{path:string;freeBytes:number|null;totalBytes:number|null;current?:boolean}[];version?:string|null;summary:string;error:string|null;catalog:{error?:string|null;families:NativeFamily[];contexts:number[];recommendation:{family:string|null;model:string|null;context?:number;why?:string};context_note:string}|null;installed:{models:{model:string;config:string;model_name:string;ready:boolean;canRelink?:boolean;readiness?:ModelReadiness;/** Qwen4-35B-A3B Compact / Balanced that is still the v2 file: the v3 file is offered (Control: strata_control/qwen4_update.py). v2 is a whole, runnable install. */update?:{from:string;to:string;oldBytes:number;newBytes:number;converted:boolean;engineBytes?:number;engine?:{from:string|null;to:string|null}|null};/** Qwen4 .strata model on strata-q4-lite that the route rule now sends to the main engine (Control: strata_control/qwen4_move.py): the first Load runs the one-time move. ok = the disk and the picture reader allow it now; note = why not, in one plain sentence. */move?:{build:string;minutes:number;pictures?:boolean;need_gb?:number;free_gb?:number|null;ok:boolean;reason?:string|null;note?:string|null;converted?:boolean}|null;/** A custom build kept in place (Control writes its own run config, with these fields): only the run config is removed, never the person's files. */custom?:boolean;display_name?:string;base_family?:string;base_model?:string;custom_bytes?:number;/** A DeepSeek model of an earlier Strata (Control's models list: no longer run): its one line and Control's refusal. */retired?:{line:string;refusal:string};/** The picture-reading files are on this computer (notes-split-agent8.md, item 8). */visionPrepared?:boolean;/** The picture choice saved was made with a reader present (ui_vision_chosen): an off holds even without the picture files. */visionChosen?:boolean;/** The data folder the model's own run config keeps its pack and draft layer in (not the app's models folder). */runDataFolder?:string;/** Resolved on-disk folder path for this installed or external model (#7006). */folderPath?:string;/** External GGUF directory when user-imported. */ownGgufDir?:string;context?:number;kv?:string;images?:string;visionEnabled?:boolean;visionDevice?:string;lowRamMode?:string;/** Control: the saved options were planned by an older Strata; refresh = preparing again re-plans them and keeps what the person set (strata_control/state_epoch.py). */settings_epoch?:{stale:boolean;refresh:boolean;why:string|null};/** The Main / Helper / Off per card the model was last started with (its run config's gpu_roles), when it has them. */gpuRoles?:Record<string,string>;gpu?:number|number[];gpuOrder?:string;gpuNone?:boolean;gpuCards?:Record<string,string>;layerSplit?:string;resourceProfile?:'work'|'performance';/** The Drafting choice saved with the model: auto | mtp | dflash2 | off. */drafting?:string;/** The draft layer (MTP) is on for this model: Ling-3.2-Air has its sidecar file named in the run config and it was not switched off; the other models say true unless switched off. */draftLayer?:boolean;/** Ling-3.2-Air's Draft layer (MTP) choice as saved: auto (the engine decides at start), on (forced) or off. */lingMtp?:'auto'|'on'|'off'|'dflash2';/** Qwen4-35B-A3B's Loop (2 steps) as saved: off (the default) or on (the run config names the Loop file). */q4Loop?:'off'|'on';/** NVLink peer mode saved on this model's run config (opt-in --peer-device 1 + P2P/TP env flags). */nvlink?:boolean;/** Saved tensor-parallelism mode (`auto` | `on` | `off`, #G-01). */tpMode?:'auto'|'on'|'off';/** Qwen4-35B-A3B's word table (PLE) as saved (run config qwen4_ple): default (the build's own) or bf16 (full precision); a kquants build and GSQ-RCO-IQ3_S only. */q4Ple?:'default'|'bf16';/** Ling-3.2-Air's Expert skip as saved: off (the default), medium (--skip-tau 0.05) or custom (another value written by hand). */lingSkip?:'off'|'medium'|'custom';/** The context was picked by a person (a marker saved with the model); a saved 32K without it is the old default. */contextChosen?:boolean;dataFolder?:string;diskGb?:number;diskBytes?:number;/** Files this model shares with another (the picture reader, the draft layer): counted once, in `usage`. */sharedBytes?:number;/** What Delete frees: files in Strata's own folders that no other model uses. */removableGb?:number;missing_files?:string[]}[];/** What all models take on disk, from their real files, shared files counted once. */usage?:{total_bytes:number;total_gb:number;shared_bytes:number;shared_gb:number;models:Record<string,{bytes:number;gb:number}>}|null;data_folder:string;engine:{version:string|null}}|null;hardware:{ram_gb:number;engine_vendor?:string;gpus:{index:number;name:string;arch?:string;bus?:string;vram_gb:number;usable:boolean;/** SMs x clock: only the order between cards matters (strata_control/gpu_roles.py). */speed?:number;vendor?:string;uma?:boolean;/** a unified-memory chip's BIOS carve-out (setup.py amd_apply_uma) */dedicated_gb?:number;integrated?:boolean;unified_gb?:number;problem?:string|null}[]}|null;fields:NativeField[];instances:NativeInstance[];defaultId:string|null;/** The model id last loaded by the user, persisted in native-host.json (#11827). */lastLoadedModel?:string|null;/** Models an engine update stopped, to offer starting them again with the same settings (updated: false = the update did not finish, the old engine is unchanged). */stoppedForUpdate?:{updated:boolean;at:string;models:{id:string;label:string}[]}|null;jobs:NativeJob[];capabilities:{/** The engine serves DFlash2 (Control says): the Drafting choice then offers it. */dflash2?:boolean;/** Control's word that DFlash2 uses the converted pack (the selector as Q4_0 rows, 175 MiB less graphics memory): the fit says 0.72 GB instead of 0.89 */dflash2Selq4?:boolean;/** Control's plan: the all-cards split engine takes an Auto start on this computer (it runs the MTP, so Auto is the MTP, not DFlash2) */dflash2Split?:boolean;/** What was measured on this kind of card, in Control's words (null until Control answers). */dflash2Support?:{level:'tested'|'slower'|'untested';line:string}|null;responses?:boolean;updates:boolean;rollback:boolean;calibration:boolean;componentUpdates?:boolean}}
let state:NativeState|null=null;
const listeners=new Set<()=>void>();
/** True once the first read of the native state has ended, whatever its answer: until then the Models page must not pick a model of its own (#3740). */
let settled=false;
export const nativeSettled=()=>settled;
export function subscribeNative(fn:()=>void){listeners.add(fn);return()=>{listeners.delete(fn);};}
function put(value:NativeState){if(state&&JSON.stringify(state)===JSON.stringify(value))return;state=value;listeners.forEach(fn=>fn());}
// Light reads and forced reads can overlap. A slower response or timeout
// must not restore a previous default or invalidate a later live update.
let issued = 0, applied = 0;
/** The host pushes its whole native state (jobs included) at every progress step: the page shows it at once, without waiting for the next poll. */
export function applyNativeEvent(value:unknown){
 if(value&&typeof value==='object'&&'available' in value&&'jobs' in value){
  applied = ++issued;
  put(value as NativeState);
 }
}
const READ_LIMIT_MS=60000;
function read(force:boolean, resume=false):Promise<void>{
 const id = ++issued;
 const request=api.get<NativeState>(`/api/native${force?'?refresh=1':resume?'?resume=1':''}`);
 // A read that never answers must not freeze the page: after the limit the next poll starts a fresh one.
 let stop:ReturnType<typeof setTimeout>|undefined;
 const limit=new Promise<never>((_,reject)=>{stop=setTimeout(()=>reject(new Error('The host did not answer in time.')),READ_LIMIT_MS);});
 return Promise.race([request,limit]).then(value => {
  if (id < applied) return;
  applied = id;
  put(value);
 }).catch(error => {
  if (id < applied || !state) return;
  applied = id;
  put({...state, error: error.message, instances: state.instances.map(i => ({...i, metrics:null, phase:'unavailable', held:false}))});
 }).finally(()=>{clearTimeout(stop);if(!settled){settled=true;listeners.forEach(fn=>fn());}});
}
/* Two kinds of read that never wait for each other: the light poll (the host answers at once with the jobs it holds) and the forced read after an action (the host
   re-reads the installation, which can take many seconds while a download is writing). A slow forced read used to hold every later poll, so a running download looked stuck. */
let light:Promise<void>|null=null,forced:Promise<void>|null=null,again=false;
/** A forced refresh (after an action) never joins a read that began before the action: that read cannot know about the new job. It waits for it, then reads again. */
// Reuse the visibility-aware poll. A suspended renderer can have an old
// request in flight as well as a queued timeout and several focus events.
let lastPoll = Date.now(), lastResume = -Infinity, resumeNeeded = false;
function checkResume(explicit = false) {
 const now = Date.now();
 const elapsed = now - lastPoll;
 lastPoll = now;
 if ((!explicit && elapsed >= 0 && elapsed < 30000) || (now >= lastResume && now - lastResume < 2500)) return;
 lastResume = now;
 resumeNeeded = true;
 applied = ++issued;
 light = null;
 if (state?.instances.length) put({...state, instances:state.instances.map(i=>({...i,metrics:null,phase:'unavailable'}))});
 if (typeof window !== 'undefined') window.dispatchEvent?.(new Event('strata:resume'));
}
export function refreshNative(force=false):Promise<void>{
 if(!force){
  checkResume();
  if(light)return light;
  const resume = resumeNeeded;
  resumeNeeded = false;
  const current=read(false,resume).finally(()=>{if(light===current)light=null;});
  light=current;
  return current;
 }
 if(forced){if(again)return forced;again=true;return forced.then(()=>{again=false;return refreshNative(true);});}
 forced=read(true).finally(()=>{forced=null;});return forced;
}
const POLL_MS=2500,RUNNING_POLL_MS=1000;
let users=0,timeout:ReturnType<typeof setTimeout>|null=null,watching=false,lastReturnAt=-Infinity;
const hidden=()=>typeof document!=='undefined'&&(document.hidden===true||document.visibilityState==='hidden');
/** How long until the next poll: quicker while a download or load is running, none while the window is hidden (it reads again the moment it is shown). */
export const nativePollDelay=(value:NativeState|null,isHidden=false):number|null=>isHidden?null:value?.jobs?.some(j=>j.state==='running')?RUNNING_POLL_MS:POLL_MS;
function schedule(){
 if(timeout){clearTimeout(timeout);timeout=null;}
 if(!users)return;
 const wait=nativePollDelay(state,hidden());
 if(wait===null)return;
 timeout=setTimeout(()=>{timeout=null;void refreshNative().finally(schedule);},wait);
}
const shown=()=>{if(!hidden()&&users){const now=Date.now();if(now-lastReturnAt<1000){if(!timeout)schedule();return;}lastReturnAt=now;void refreshNative().finally(schedule);}};
const resumed=()=>{if(users){checkResume(true);shown();}};
const restored=(event:PageTransitionEvent)=>{if(event.persisted)resumed();};
const onVisibility=()=>{if(hidden()){if(timeout){clearTimeout(timeout);timeout=null;}}else shown();};
const identityNative=<T,>(s:NativeState|null):T=>s as unknown as T;
export function useNative<T=NativeState|null>(selector:(s:NativeState|null)=>T=identityNative):T{
 const slice=useSyncExternalStore(subscribeNative,()=>selector(state),()=>selector(state));
 const running=useSyncExternalStore(subscribeNative,()=>state?.jobs?.some(j=>j.state==='running')??false,()=>false);
 useEffect(()=>{
  users++;if(!hidden())void refreshNative().finally(schedule);
  if(!watching&&typeof document!=='undefined'){watching=true;document.addEventListener('visibilitychange',onVisibility);window.addEventListener('focus',shown);window.addEventListener('online',resumed);window.addEventListener('pageshow',restored);}
  return()=>{users--;if(!users){if(timeout){clearTimeout(timeout);timeout=null;}if(watching&&typeof document!=='undefined'){watching=false;document.removeEventListener('visibilitychange',onVisibility);window.removeEventListener('focus',shown);window.removeEventListener('online',resumed);window.removeEventListener('pageshow',restored);}}};
 },[]);
 // a new job (or its end) changes how fast the next poll should come
 useEffect(()=>{schedule();},[running]);
 return slice;
}
export const nativeState=()=>state;
/** QAGUI 0213: the engine answered but Control's list of installed models has not arrived yet (the first seconds after a start): a downloaded model must not be offered as a download. */
export const installedListPending=(value:Pick<NativeState,'available'|'installed'|'error'|'checking'>|null|undefined):boolean=>!!value&&(value.checking===true||value.available===true&&!value.installed&&!value.error);
/** FIX-APP A2: the first-run "Your model" step has no version list yet because the host is still reading the PC (nothing read yet, Control still starting, or the engine
 *  answered and its catalog has not come): the page says it is checking, not "Connect engine" with a disabled Continue. A real "no installation" answer (`available` false
 *  after the reads, or an error) is not loading. */
export const catalogLoading=(value:Pick<NativeState,'available'|'catalog'|'error'|'checking'>|null|undefined):boolean=>!value||value.checking===true||(value.available===true&&!value.catalog&&!value.error);
/** Serving can route only to ready models. Monitor also shows launches and failures. */
export function nativeRouting(native:NativeState|null,hardware:Hardware|null,monitor=false):RuntimeModels|null{
 if(!native?.instances.length)return null;
 const instances = monitor ? native.instances : native.instances.filter(instanceReady);
 return {
  revision:Date.now(),mode:'real',capabilities:{multipleModels:true,deviceAssignment:true},defaultId:native.defaultId,
  instances:instances.map(i=>{
   // With automatic placement the engine names the actual assigned cards.
   const reported = i.metrics?.hardware?.gpus;
   const indices:number[] = i.gpus.length ? i.gpus : Array.isArray(reported) ? reported.map(g=>g?.index).filter(Number.isFinite) : [];
   const gpuIds = indices.map(index=>{
    const g=hardware?.gpus.find(g=>g.index===index);
    return g?.id??`${g?.vendor??'native'}:${index}`;
   });
   const limit = i.metrics?.engine?.max_context;
   const context = Number.isFinite(limit) && limit > 0 ? limit : i.context ?? 0;
   const live = i.metrics?.live;
   const rSlot = Array.isArray(live?.slots) ? live.slots.find((s: Record<string, unknown> | null) => s?.state === 'reading') : null;
   const pTotal = Number.isFinite(live?.prompt_total) && live.prompt_total > 0 ? live.prompt_total
    : Number.isFinite(rSlot?.prompt_tokens) && rSlot.prompt_tokens > 0 ? rSlot.prompt_tokens
    : live?.state === 'reading' && Number.isFinite(live?.prompt_tokens) && live.prompt_tokens > 0 ? live.prompt_tokens : 0;
   const pDone = Number.isFinite(live?.prompt_read) && live.prompt_read >= 0 ? live.prompt_read
    : Number.isFinite(rSlot?.prompt_read) && rSlot.prompt_read >= 0 ? rSlot.prompt_read : 0;
   const pPct = pTotal > 0 ? Math.min(100, (pDone / pTotal) * 100) : 0;
   return {
    id:i.id,apiModelId:i.apiModelId,variantId:i.model,family:i.label,name:i.model,quant:i.model,
    loadedAt:i.loadedAt,status:i.status,gpuIds,
    ...(monitor ? nativeActivity(i) : {
      phase:i.phase as RuntimeModels['instances'][number]['phase'],
      active:i.metrics?.live?.running??0,queued:i.metrics?.live?.queued??0,outputTps:0,promptTps:0,
    }),
    prompt:{done:pDone,total:pTotal,pct:pPct},context:{usedTokens:0,maxTokens:context,pct:0},
    memory:{context,ramGb:0,gpuGb:0,spillGb:0,reserveGb:0,totalGb:0,devices:[]},
   };
  }),
  memory:{ramGb:0,budgetGb:0,reserveGb:0,totalGb:0,fits:true,devices:[]},
 };
}
export async function nativeAction<T=unknown>(path:string,body:unknown={},onAccepted?:(result:T)=>void){const result=await api.post<T>(`/api/native/${path}`,body);
 // Persist the initiating conversation before publishing progress or waiting
 // on a forced inventory refresh, which can take up to a minute.
 onAccepted?.(result);
 // A started operation is a job: show it at once instead of waiting for the next read (the owner saw download progress only after switching tabs).
 const job=result as unknown as NativeJob|undefined;
 if(state&&job&&typeof job.id==='string'&&path==='operations'&&!state.jobs.some(j=>j.id===job.id)){applied = ++issued;state={...state,jobs:[...state.jobs,job]};listeners.forEach(fn=>fn());}
 // A job publishes its own inventory changes. A forced catalog scan here
 // delays acknowledgement and can race the operation's own local checks.
 await refreshNative(path !== 'operations');return result;}

export const isTp2Active = (instance?: Pick<NativeInstance, 'tpDegree' | 'metrics'> | null): boolean =>
  !!instance && (instance.tpDegree === 2 || Number(instance.metrics?.engine?.tp) >= 2 || instance.metrics?.engine?.tp_active === true || instance.metrics?.engine?.tp2 === true);

export {nativeVersionLabel} from './native-catalog';
