import { useEffect, useSyncExternalStore } from 'react';
import { api } from './client';
import type { Hardware, RuntimeModels } from './types';
export interface GpuChoiceOption {key:string;cards:number[];label:string;verdict:'fits'|'tight'|'spills'|'unknown';words:string;notes:string[];recommended:boolean}
export interface GpuChoice {options:GpuChoiceOption[];recommended:string|null;ignored:{name?:string;why_ignored:string}[];cards:number}
export interface NativeSize {/** The first engine that reads this size's files (the catalog), and whether the installed engine is older: the screen then says "needs a newer engine" and offers the update. */engine_min?:string|null;/** A Qwen4 .strata build: does the installed engine folder hold `strata-q4-lite` (its program)? false = "needs a newer engine"; absent/null = not judged. */engine_has_program?:boolean|null;needsNewerEngine?:boolean;id:string;model:string;about:string;download_gb:number;ram_needed_gb:number;experts_gb:number;on_this_pc:string|null;/** The files without the lookup table (the download minus the n-gram / PLE / Engram file): what the fit label and the "Needs" figure use. */fit_gb?:number|null;format?:string;/** The make of card a build runs on (a Hy4-Flash GGUF build: "nvidia"), and its short name in the version list. */gpu_vendor?:string;label?:string;/** Qwen3.6: its own context rule (strata_control/own_path_fit.py via the catalog, #5715). */context_fit?:import('./native-fit').ContextFit|null;/** Tencent Hy4-Flash: where the build's experts go on this PC (strata_control/hy4_fit.py via the catalog). */hy4?:{placement?:{vram_gb:number;ram_gb:number;ssd_gb:number};mode:'ram_vram_zero_ssd'|'near_resident_ssd'|'cross_tier_ssd';recommended:boolean;unified:boolean;engram_gb?:number;/** A GGUF build (AngelSlim's, NVIDIA): the RAM it wants against this PC's, in words (strata_control/hy4_gguf.py fit_words). */gguf?:boolean;ram_need_gb?:number;fit?:{level:'ok'|'tight'|'unknown';text:string;suggest:string|null};context?:number}|null;/** Inkling-2-Mini: hardware placement & auto-selection (strata_control/inkling_fit.py via the catalog). */inkling?:{placement:{vram_gb:number;ram_gb:number;ssd_gb:number;full_vram?:boolean};mode:'full_vram'|'ram_vram_zero_ssd'|'near_resident_ssd'|'cross_tier_ssd';recommended:boolean;unified:boolean;context:number;kv_gb:number;parallel_choices?:number[]}|null;/** inclusionAI Ling-3.2-Air: the memory tier this PC gets (terminal/strata_control/ling32_fit.py via the catalog) and what is different about this make of card (codes in notes; no speed figure). */ling32?:{tier:'A'|'B'|'C'|null;placement:{vram_gb:number;ram_gb:number;ssd_gb:number};mode:'ram_vram_zero_ssd'|'cross_tier_ssd';recommended:boolean;unified:boolean;context:number;feasible:boolean;backend?:'cuda'|'hip'|'metal'|'sycl';engine_exists?:boolean;mac?:boolean;mac_advice?:string|null;mtp_default?:boolean;notes?:{code:string;card?:string;cards?:string[];ram_gb?:number;below?:boolean;advice?:string}[]}|null;/** Qwen4-35B-A3B (strata_control/qwen4_fit.py through the catalog): the build and PLE table this PC gets, where the model lives (mode), the memory it needs, the engine row of this card and whether the engine reads pictures. */qwen4?:{build:'Compact'|'Balanced'|'Ultra'|'UD-Q4_K_XL'|'UD-IQ4_XS'|'UD-IQ3_XXS';/** The model's own context menu (qwen4_fit.CONTEXTS: 8K to 1M). */contexts?:number[];ple:'Q4'|'Q8'|null;recommended_ple?:'Q4'|'Q8';mode:'resident'|'hybrid'|'drive'|'unified'|'short';recommended?:boolean;unified?:boolean;vram_need_gib?:number;ram_need_gib?:number;download_gb?:number;backend?:'cuda'|'hip'|'metal';engine_exists?:boolean;engine_images?:boolean;/** Compact / Balanced: the one plain line for an AMD card when the v3 file no longer fits it but v2 did (qwen4_family.tier_update_hint). */update_hint?:string|null;loop_available?:boolean;/** Parallel requests (.strata builds on NVIDIA / AMD): offered, the menu, the largest, and the measured default for this card and context (qwen4_family.parallel_for). */parallel_ready?:boolean;parallel_choices?:number[];parallel_max?:number;parallel_default?:number;/** The K/V formats this build takes on this card (qwen4_family.kv_choices), the one it starts with, and what Auto does with the draft layer here. */kv?:string;/** true when nobody named a format and the default was stepped down (int8 -> k8v4 -> q4_0) so the context fits; kv_note says so in one line. */kv_stepped?:boolean;kv_note?:string|null;kv_choices?:string[];kv_default?:string;mtp_default?:boolean;mtp_available?:boolean;dflash2_ready?:boolean;notes?:{code:string;card?:string;cards?:string[];ram_gb?:number;advice?:string}[]}|null;installed:boolean;/** Model files are already present on disk in the models folder even before a run config is created (#7216 / SQv2-20). */files_on_disk?:boolean;/** Path to the discovered local .strata/.gguf weight file on disk when unregistered. */local_files_path?:string;/** Remaining download size in GB when primary model files are already on disk. */remaining_download_gb?:number;/** Inkling-2-Mini: false for a quant 0.2.23 no longer offers (listed only while it is installed; never recommended, never downloaded). */offered?:boolean;/** The line of credit shown with the version (GSQ-RCO: GSQ + RCO by IST Austria DASLab, Apache-2.0). */credit?:string;/** Installed, but the file is an older one than the one offered now (SQ-20 of 0.2.22): the list says so; the old file keeps working and is never deleted. */update_available?:boolean;gpu_options?:GpuChoice|null;images?:boolean;imagesCapable?:boolean;/** A custom build (the person's own .strata or .gguf, used in place): its id is its own run config; `model` is the closest official build. */custom?:boolean;displayName?:string;customBytes?:number;}
export interface NativeFamily {family:string;title:string;about:string;experimental:boolean;images:boolean;sizes:NativeSize[];/** A model of the signed update feed (shown after the built-in ones); `available:false` = this engine does not run it, `unavailable_reason` says so in plain words. */feed?:boolean;available?:boolean;unavailable_reason?:string}
export interface NativeField {id:string;label:string;group:string;type:'number'|'boolean'|'string'|'enum'|'array';min?:number;max?:number;choices?:string[];hint?:string;supported?:boolean}
export interface NativeJob {id:string;kind:string;guided?:boolean;model?:string;family?:string;state:'running'|'cancelling'|'done'|'error'|'cancelled';startedAt:string;summary:string;error:string|null;details?:string;result:Record<string,any>|null;progress?:Record<string,any>|null;/** An engine or Strata update beside a loaded model: which step it is on and the models it concerns (the app words these itself). */step?:'downloading'|'applying'|'getting-ready'|'stopping'|'stopped';models?:string[]}
export interface NativeInstance {external?:boolean;refusalProjection?:{vectorVerified:boolean;requested:boolean};id:string;/** #7918: the model loaded without its draft layer or drafter; the page offers the download (kind, size in GB). */drafterOffer?:{kind:"mtp"|"dflash2";gb:number|null};/** the same while the file is missing, whatever the person answered to the offer: the Drafting choice names the download */drafterMissing?:{kind:"mtp"|"dflash2";gb:number|null};drafterReady?:boolean;/** a Qwen4 model whose engine cannot read pictures yet (false): the load works, attaching a picture says it comes later */visionReady?:boolean;apiModelId:string;model:string;label:string;/** A custom build (the person's own model files, used in place). */custom?:boolean;arch?:string|null;aliases?:string[];vision?:boolean;resourceProfile?:'work'|'performance'|null;context?:number;port:number;gpus:number[];status:'loading'|'ready'|'unloading'|'error';phase:string;loadedAt:string;error:string|null;/** One short line when the model was loaded without picture reading although it was on (no internet for the picture files, no room on the disk). */picturesNote?:string;metrics:Record<string,any>|null}
export interface NativeState {
  served?: {id: string; servedAt: string}[];
  forgotten?: string[];
  servingPolicies?:Record<string,any>|null;
  /** The host has not had an answer from Control yet (it is still starting): not "nothing installed". */
  checking?: boolean;
  /** The picture reader (strata-vision) is installed with the engine, so models marked for pictures can read them here. */
  /** Strata Control's view of the engine for this computer (the app): usable false = none found or recognised; `notice` says why in plain words. */
  engine?:{usable:boolean;notice?:string|null;wrongMake?:boolean;version?:string|null;/** Installed shape engines (e.g. strata-inkling, strata-hy4) reported by Control. */shapes?:{shape:string;component:string;usable:boolean;version?:string|null;backend?:string|null;notice?:string|null}[];/** What the last update check found newer (kept on this PC, read without the network): the engine, the app. */updateAvailable?:{engine?:string|null;app?:string|null}|null};
  visionReader?: boolean;hakuaChatbot?:boolean;/** The installed app (Strata Control is bundled): picture files, engines and updates go through it. */packaged?: boolean;available:boolean;repo:string;downloadDirectory?:string;/** Free bytes on the drive that holds the models folder. */downloadFreeBytes?:number|null;downloadTotalBytes?:number|null;version?:string|null;summary:string;error:string|null;catalog:{families:NativeFamily[];contexts:number[];recommendation:{family:string|null;model:string|null;context?:number;why?:string};context_note:string}|null;installed:{models:{model:string;config:string;model_name:string;ready:boolean;/** Qwen4-35B-A3B Compact / Balanced that is still the v2 file: the v3 file is offered (Control: strata_control/qwen4_update.py). v2 is a whole, runnable install. */update?:{from:string;to:string;oldBytes:number;newBytes:number;converted:boolean};/** A custom build kept in place (Control writes its own run config, with these fields): only the run config is removed, never the person's files. */custom?:boolean;display_name?:string;base_family?:string;base_model?:string;custom_bytes?:number;/** A DeepSeek model of an earlier Strata (Control's models list: no longer run): its one line and Control's refusal. */retired?:{line:string;refusal:string};/** The picture-reading files are on this computer (notes-split-agent8.md, item 8). */visionPrepared?:boolean;/** The picture choice saved was made with a reader present (ui_vision_chosen): an off holds even without the picture files. */visionChosen?:boolean;/** The data folder the model's own run config keeps its pack and draft layer in (not the app's models folder). */runDataFolder?:string;context?:number;kv?:string;images?:string;visionEnabled?:boolean;visionDevice?:string;lowRamMode?:string;/** Control: the saved options were planned by an older Strata; refresh = preparing again re-plans them and keeps what the person set (strata_control/state_epoch.py). */settings_epoch?:{stale:boolean;refresh:boolean;why:string|null};/** The Main / Helper / Off per card the model was last started with (its run config's gpu_roles), when it has them. */gpuRoles?:Record<string,string>;resourceProfile?:'work'|'performance';/** The Drafting choice saved with the model: auto | mtp | dflash2 | off. */drafting?:string;/** The draft layer (MTP) is on for this model: Ling-3.2-Air has its sidecar file named in the run config and it was not switched off; the other models say true unless switched off. */draftLayer?:boolean;/** Ling-3.2-Air's Draft layer (MTP) choice as saved: auto (the engine decides at start), on (forced) or off. */lingMtp?:'auto'|'on'|'off'|'dflash2';/** Qwen4-35B-A3B's Loop (2 steps) as saved: off (the default) or on (the run config names the Loop file). */q4Loop?:'off'|'on';/** Ling-3.2-Air's Expert skip as saved: off (the default), medium (--skip-tau 0.05) or custom (another value written by hand). */lingSkip?:'off'|'medium'|'custom';/** The context was picked by a person (a marker saved with the model); a saved 32K without it is the old default. */contextChosen?:boolean;dataFolder?:string;diskGb?:number;diskBytes?:number;/** Files this model shares with another (the picture reader, the draft layer): counted once, in `usage`. */sharedBytes?:number;/** What Delete frees: files in Strata's own folders that no other model uses. */removableGb?:number;missing_files?:string[]}[];/** What all models take on disk, from their real files, shared files counted once. */usage?:{total_bytes:number;total_gb:number;shared_bytes:number;shared_gb:number;models:Record<string,{bytes:number;gb:number}>}|null;data_folder:string;engine:{version:string|null}}|null;hardware:{ram_gb:number;engine_vendor?:string;gpus:{index:number;name:string;vram_gb:number;usable:boolean;/** SMs x clock: only the order between cards matters (strata_control/gpu_roles.py). */speed?:number;vendor?:string;uma?:boolean;/** a unified-memory chip's BIOS carve-out (setup.py amd_apply_uma) */dedicated_gb?:number;integrated?:boolean;unified_gb?:number;problem?:string|null}[]}|null;fields:NativeField[];instances:NativeInstance[];defaultId:string|null;/** Models an engine update stopped, to offer starting them again with the same settings (updated: false = the update did not finish, the old engine is unchanged). */stoppedForUpdate?:{updated:boolean;at:string;models:{id:string;label:string}[]}|null;jobs:NativeJob[];capabilities:{/** The engine serves DFlash2 (Control says): the Drafting choice then offers it. */hakuaChatbot?:boolean;dflash2?:boolean;/** Control's word that DFlash2 uses the converted pack (the selector as Q4_0 rows, 175 MiB less graphics memory): the fit says 0.72 GB instead of 0.89 */dflash2Selq4?:boolean;/** Control's plan: the all-cards split engine takes an Auto start on this computer (it runs the MTP, so Auto is the MTP, not DFlash2) */dflash2Split?:boolean;/** What was measured on this kind of card, in Control's words (null until Control answers). */dflash2Support?:{level:'tested'|'slower'|'untested';line:string}|null;responses?:boolean;updates:boolean;rollback:boolean;calibration:boolean;componentUpdates?:boolean}}
let state:NativeState|null=null;
const listeners=new Set<()=>void>();
/** True once the first read of the native state has ended, whatever its answer: until then the Models page must not pick a model of its own (#3740). */
let settled=false;
export const nativeSettled=()=>settled;
export function subscribeNative(fn:()=>void){listeners.add(fn);return()=>{listeners.delete(fn);};}
function put(value:NativeState){if(state&&JSON.stringify(state)===JSON.stringify(value))return;state=value;listeners.forEach(fn=>fn());}
/** The host pushes its whole native state (jobs included) at every progress step: the page shows it at once, without waiting for the next poll. */
export function applyNativeEvent(value:unknown){if(value&&typeof value==='object'&&'available' in value&&'jobs' in value)put(value as NativeState);}
const READ_LIMIT_MS=60000;
function read(force:boolean):Promise<void>{
 const request=api.get<NativeState>(`/api/native${force?'?refresh=1':''}`);
 // A read that never answers must not freeze the page: after the limit the next poll starts a fresh one.
 let stop:ReturnType<typeof setTimeout>|undefined;
 const limit=new Promise<never>((_,reject)=>{stop=setTimeout(()=>reject(new Error('The host did not answer in time.')),READ_LIMIT_MS);});
 return Promise.race([request,limit]).then(put).catch(error=>{if(state){state={...state,error:error.message,instances:state.instances.map(i=>({...i,metrics:null,phase:'unavailable'}))};listeners.forEach(fn=>fn());}}).finally(()=>{clearTimeout(stop);if(!settled){settled=true;listeners.forEach(fn=>fn());}});
}
/* Two kinds of read that never wait for each other: the light poll (the host answers at once with the jobs it holds) and the forced read after an action (the host
   re-reads the installation, which can take many seconds while a download is writing). A slow forced read used to hold every later poll, so a running download looked stuck. */
let light:Promise<void>|null=null,forced:Promise<void>|null=null,again=false;
/** A forced refresh (after an action) never joins a read that began before the action: that read cannot know about the new job. It waits for it, then reads again. */
export function refreshNative(force=false):Promise<void>{
 if(!force){if(light)return light;light=read(false).finally(()=>{light=null;});return light;}
 if(forced){if(again)return forced;again=true;return forced.then(()=>{again=false;return refreshNative(true);});}
 forced=read(true).finally(()=>{forced=null;});return forced;
}
const POLL_MS=2500,RUNNING_POLL_MS=1000;
let users=0,timeout:ReturnType<typeof setTimeout>|null=null,watching=false;
const hidden=()=>typeof document!=='undefined'&&document.visibilityState==='hidden';
/** How long until the next poll: quicker while a download or load is running, none while the window is hidden (it reads again the moment it is shown). */
export const nativePollDelay=(value:NativeState|null,isHidden=false):number|null=>isHidden?null:value?.jobs?.some(j=>j.state==='running')?RUNNING_POLL_MS:POLL_MS;
function schedule(){
 if(timeout){clearTimeout(timeout);timeout=null;}
 if(!users)return;
 const wait=nativePollDelay(state,hidden());
 if(wait===null)return;
 timeout=setTimeout(()=>{timeout=null;void refreshNative().finally(schedule);},wait);
}
const shown=()=>{if(!hidden()&&users){void refreshNative();schedule();}};
const onVisibility=()=>{if(hidden()){if(timeout){clearTimeout(timeout);timeout=null;}}else shown();};
const identityNative=<T,>(s:NativeState|null):T=>s as unknown as T;
export function useNative<T=NativeState|null>(selector:(s:NativeState|null)=>T=identityNative):T{
 const slice=useSyncExternalStore(subscribeNative,()=>selector(state),()=>selector(state));
 const running=useSyncExternalStore(subscribeNative,()=>state?.jobs?.some(j=>j.state==='running')??false,()=>false);
 useEffect(()=>{
  users++;if(!hidden())void refreshNative().finally(schedule);
  if(!watching&&typeof document!=='undefined'){watching=true;document.addEventListener('visibilitychange',onVisibility);window.addEventListener('focus',shown);}
  return()=>{users--;if(!users){if(timeout){clearTimeout(timeout);timeout=null;}if(watching&&typeof document!=='undefined'){watching=false;document.removeEventListener('visibilitychange',onVisibility);window.removeEventListener('focus',shown);}}};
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
/** Connection-list projection only; memory reservations are not inferred. */
export function nativeRouting(native:NativeState|null,hardware:Hardware|null):RuntimeModels|null{
 if(!native?.instances.length)return null;
 return {revision:Date.now(),mode:'real',capabilities:{multipleModels:true,deviceAssignment:true},defaultId:native.defaultId,instances:native.instances.filter(i=>i.status==='ready').map(i=>({id:i.id,apiModelId:i.apiModelId,variantId:i.model,family:i.label,name:i.model,quant:i.model,loadedAt:i.loadedAt,status:'ready',phase:i.phase as RuntimeModels['instances'][number]['phase'],active:i.metrics?.live?.running??0,queued:i.metrics?.live?.queued??0,prompt:{done:0,total:0,pct:0},outputTps:i.metrics?.live?.tok_s??0,promptTps:i.metrics?.live?.prefill_tok_s_mean??0,context:{usedTokens:0,maxTokens:i.metrics?.engine?.max_context??i.context??0,pct:0},gpuIds:/* Automatic placement names no card in the config: the cards the engine reports (or the only card) are the ones it runs on. */(i.gpus.length?i.gpus:(i.metrics?.hardware?.gpus??[]).map((g:{index:number})=>g.index).filter((n:unknown)=>typeof n==='number')).map((index:number)=>{const g=hardware?.gpus.find(g=>g.index===index);return g?.id??`${g?.vendor??'native'}:${index}`;}),memory:{context:i.metrics?.engine?.max_context??i.context??0,ramGb:0,gpuGb:0,spillGb:0,reserveGb:0,totalGb:0,devices:[]}})),memory:{ramGb:0,budgetGb:0,reserveGb:0,totalGb:0,fits:true,devices:[]}};
}
export async function nativeAction<T=unknown>(path:string,body:unknown={}){const result=await api.post<T>(`/api/native/${path}`,body);
 // A started operation is a job: show it at once instead of waiting for the next read (the owner saw download progress only after switching tabs).
 const job=result as unknown as NativeJob|undefined;
 if(state&&job&&typeof job.id==='string'&&path==='operations'&&!state.jobs.some(j=>j.id===job.id)){state={...state,jobs:[...state.jobs,job]};listeners.forEach(fn=>fn());}
 await refreshNative(true);return result;}

export async function waitForNativeModel(jobId:string, model?:string):Promise<string> {
 const deadline = Date.now()+600000;
 let lastRefresh = 0;
 while (Date.now()<deadline) {
  const status=nativeState(), job=status?.jobs.find(j=>j.id===jobId);
  if (job?.state==='error'||job?.state==='cancelled') throw new Error(job.error??job.summary);
  if (job?.state==='done') {
   const id=job.result?.instanceId;
   if (typeof id==='string' && status?.instances.some(i=>!i.external && i.id===id && (!model || i.model===model) && i.status==='ready')) return id;
   throw new Error('The selected native model is not ready.');
  }
  if (Date.now()-lastRefresh>5000) { lastRefresh=Date.now(); await refreshNative(false); }
  await new Promise<void>(resolve=>setTimeout(resolve,400));
 }
 throw new Error('The model is still loading. Check progress in Models.');
}
export async function loadNativeChatModel(model:string) {
 const job=await nativeAction<NativeJob>('operations',{kind:'load',args:{model}});
 return waitForNativeModel(job.id,model);
}
export async function selectNativeChatInstance(id:string) {
 const result=await api.post<NativeState>('/api/native/instances/'+encodeURIComponent(id)+'/default',{});
 if (result.defaultId!==id || !result.instances.some(i=>!i.external && i.id===id && i.status==='ready'))
  throw new Error('The selected native model is not ready.');
 put(result);
}

export {nativeVersionLabel} from './native-catalog';

/** Fork-only: a running/cancelling native job keeps the page busy. */
export const isNativeJobBusy = (job: Pick<NativeJob, 'state'>): boolean => job.state === 'running' || job.state === 'cancelling';
