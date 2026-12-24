import type {NativeFamily,NativeSize} from './native';
import {tr} from './i18n';
import {nvfp4Version} from './native-names';
import {QWEN4_FAMILY,QWEN4_GGUF_TITLES,qwen4GgufBuildOf,orderQwen4Sizes} from './qwen4';
import {GLIMMER_FAMILY_ID,orderGlimmerSizes,glimmerVersionLabel} from './glimmer-catalog';
import {nemochonkVersionLabel,orderNemochonkSizes,isNemochonkGsqrcoModel} from './nemochonk-catalog';
import {DSV41_FAMILY_ID} from './dsv41-catalog';
import {withCustomBuilds,type CustomRow} from './custom-models';
export interface CatalogVersion extends NativeSize{sourceFamily:string;edition:string;images:boolean;localProfile?:boolean}
export interface CatalogModel extends Omit<NativeFamily,'sizes'>{sizes:CatalogVersion[]}
export function nativeVersionLabel(model:string){const nv=nvfp4Version(model);if(nv)return tr(nv.name);return tr(({Q2_0:'Fastest',IQ2_XS:'Compact',IQ3_XXS:'Balanced',IQ3_S:'High quality',IQ1_M:'Coding','Gyro-S':'Smallest','Gyro-M':'Small memory','IST-DAS-1.75bpw':'Smallest','IST-DAS-2.00bpw':'Balanced','IST-DAS-2.25bpw':'Best quality','ISTA-DAS-Coder':'ISTA-DAS Coder','SQ-64':'Flagship','SQ-96':'High quality','SQ-128':'Highest quality','SQ-20':'Lossless','SQ-15':'Flagship','SQ-10':'Compact',Q4_K_M_MTP_Q8_0:'Full model',Q4_K_M_MTP_Q8_0_Prune25:'Less RAM'} as Record<string,string>)[model]??model);}
export const catalogVersionLabel=(version:CatalogVersion)=>{if(version.custom&&version.displayName)return version.displayName;if(version.localProfile)return version.model;if(version.sourceFamily===NEMOCHONK_FAMILY&&(/^CHiPS-/i.test(version.model)||isNemochonkGsqrcoModel(version.model)||/^GSQ-RCO-/i.test(version.model)))return nemochonkVersionLabel(version.model);if(version.sourceFamily===GLIMMER_FAMILY)return glimmerVersionLabel(version.model);if(version.sourceFamily===QWEN4_FAMILY&&qwen4GgufBuildOf(version.model))return QWEN4_GGUF_TITLES[qwen4GgufBuildOf(version.model) as string];if(version.sourceFamily===INKLING_FAMILY&&/^GSQ-RCO-/i.test(version.model))return `GSQ-RCO · ${version.model.replace(/^GSQ-RCO-/i,'')}`;if(isDsv41Family({family:version.sourceFamily}))return /^IQ2_XXS-1214$/i.test(version.model)?'GSQ-RCO · IQ2_XXS (1214 Uncensored)':/^IQ[123]_/i.test(version.model)?`GSQ-RCO · ${version.model}`:version.model;if(version.sourceFamily===INKLING_FAMILY&&/^UD-/i.test(version.model))return `${tr('Unsloth')} · ${version.model}`;if(version.sourceFamily===INKLING_FAMILY&&/^Unbound-v3\.1-/i.test(version.model))return 'Unbound v3.1 · '+version.model.replace(/^Unbound-v3\.1-/i,'');if(version.sourceFamily===INKLING_FAMILY&&/^Cyber-/i.test(version.model))return 'Cyber · '+version.model.replace(/^Cyber-/i,'');const label=nativeVersionLabel(version.model);return [tr(version.edition),label===version.model&&version.edition?'':label].filter(Boolean).join(' · ');};
/**
 * Models whose picture files Load fetches by itself (strata_control/pictures.py): the Flash-Next GGUF families, which share the original's reader (Swift has its own file).
 * NVFP4 packs and Qwen3.6 keep the installer for their pictures. With these the Load of a model that is on this computer never runs the installer again just
 * because the picture files are missing.
 */
export const PICTURE_FETCH_FAMILIES = ['qwen', 'coder', 'unsloth', 'gyro', 'swift', 'hy4-flash', 'inkling-2-mini', 'ling-3.2-air', 'nemochonk', 'qwen4-35b-a3b', 'glimmer', 'deepseek41'];
export const fetchesPictures = (version: { sourceFamily?: string } | undefined, packaged: boolean | undefined) => !!version && packaged === true && PICTURE_FETCH_FAMILIES.includes(version.sourceFamily ?? '');
/** The one line that says how a version differs from its neighbours (the three NVFP4 versions); empty for the rest. */
export const versionNote=(model:string)=>{const nv=nvfp4Version(model);return nv?tr(nv.note):'';};
/** Whether a display group has a KV-format choice (the Models screen's "Context memory"): Qwen3.6-35B-A3B has none, its engine path ignores --kv and
 *  setup records no format for it, so the select is not shown there (#5919, owner's decision). Every other group keeps it. */
/** Inkling-2-Mini display order: primary 3 builds first (SQ-20, GSQ-RCO IQ3_S, UD-Q4_K_XL), then remaining Strata packs (SQ-15, SQ-10) folded under More versions; legacy quants only while installed, last. */
const INKLING_ORDER=['SQ-20','GSQ-RCO-IQ3_S','UD-Q4_K_XL','SQ-15','SQ-10','Unbound-v3.1-IQ3_S','Unbound-v3.1-IQ3_XXS','Unbound-v3.1-Q2_K_XL','Unbound-v3.1-IQ2_S','Cyber-AP-Q3_K_XL','Cyber-IQ4_NL','Cyber-Q6_K','Cyber-Q8_0'];
export const INKLING_PRIMARY_MODELS=['SQ-20','GSQ-RCO-IQ3_S','UD-Q4_K_XL'] as const;
export const isInklingPrimary=(model:string)=>INKLING_PRIMARY_MODELS.includes(String(model).toUpperCase() as typeof INKLING_PRIMARY_MODELS[number]);
export const inklingRank=(model:string,offered?:boolean)=>{if(offered===false)return 20;const i=INKLING_ORDER.findIndex(x=>x.toUpperCase()===String(model).toUpperCase());return i>=0?i:/^SQ-/i.test(model)?5:(/^GSQ-/i.test(model)||/^Unbound-v3\.1-/i.test(model)||/^Cyber-/i.test(model))?6:7;};
export function orderInklingSizes<T extends {model:string;offered?:boolean;installed?:boolean;custom?:boolean}>(sizes:T[]):T[]{const rank=(s:T)=>s.custom?10:inklingRank(s.model,s.offered);/* the person's own builds come after the official ones */return sizes.filter(s=>s.offered!==false||s.installed).map((s,i)=>({s,i})).sort((a,b)=>rank(a.s)-rank(b.s)||a.i-b.i).map(x=>x.s);}
const HY4_ORDER=['SQ-128','SQ-96','SQ-64'];
export const hy4Rank=(model:string)=>{const i=HY4_ORDER.indexOf(String(model).toUpperCase());return i>=0?i:/^SQ-/i.test(model)?5:7;};
export function orderHy4Sizes<T extends {model:string;custom?:boolean}>(sizes:T[]):T[]{const rank=(s:T)=>s.custom?10:hy4Rank(s.model);return sizes.map((s,i)=>({s,i})).sort((a,b)=>rank(a.s)-rank(b.s)||a.i-b.i).map(x=>x.s);}
export function orderQwen36Sizes<T extends {model:string;sourceFamily?:string;custom?:boolean}>(sizes:T[]):T[]{
 const rank=(s:T)=>{if(s.custom)return 10;if(s.sourceFamily===ORNITH_FAMILY)return 2;return /^UD-Q4_K_XL$/i.test(s.model)?0:1;};
 return sizes.map((s,i)=>({s,i})).sort((a,b)=>rank(a.s)-rank(b.s)||a.i-b.i).map(x=>x.s);
}
export const hasKvChoice=(group?:string)=>group!=='qwen3.6'&&group!==ORNITH_FAMILY&&group!==NEMOCHONK_FAMILY&&group!==MUSE_GLIMMER_FAMILY&&!isNativeStrataFamily(group);
/** Ornith-1.5-35B-A3B (setup.py OWN_PATH_FAMILIES['ornith'], the Qwen3.6 engine path): listed inside Qwen3.6-35B-A3B's version dropdown after Qwen3.6's own quants (with UD-Q4_K_XL first). */
export const ORNITH_FAMILY='ornith';
const isOrnithFamily=(family:{family:string;title?:string})=>family.family===ORNITH_FAMILY||/ornith/i.test(family.title??'');
/** Tencent Hy4-Flash (setup.py HY4_FAMILIES, its own engine program): a display group of its own; SQ-128 is the first recommended option, followed by SQ-96 and SQ-64. */
export const HY4_FAMILY='hy4-flash';
/** Thinking Machines Inkling-2-Mini (setup.py INKLING_FAMILIES, its own shape engine strata-inkling). */
export const INKLING_FAMILY='inkling-2-mini';
/** inclusionAI Ling-3.2-Air (setup.py LING32_FAMILIES, its own shape engine strata-ling32): one build, SQ-96. */
export const LING_FAMILY='ling-3.2-air';
/** NemoChonk-Nano-95B-A7B (terminal/setup.py NEMOCHONK_FAMILIES): a display group of its own, listed as unavailable until a Strata engine runs it. */
export const NEMOCHONK_FAMILY='nemochonk';
/** Meta Muse-Glimmer 1.5 30B (setup.py GLIMMER_FAMILIES, its own shape engine strata-glimmer): GSQ-RCO IQ2_XS..IQ3_S + Unsloth + Meta GGUFs. */
export const GLIMMER_FAMILY=GLIMMER_FAMILY_ID;
/** DeepSeek-V4.1-Flash-1214 (setup.py DSV41_FAMILIES, its own shape engine strata-dsv41): GSQ-RCO IQ1_S / IQ1_M / IQ2_XXS (1.50–2.00 bpw) 5-shard GGUF + Engram + DSpark-3 + Vision. */
export const DSV41_FAMILY=DSV41_FAMILY_ID;
/** The conversation sizes NemoChonk-Nano-95B-A7B offers (nemochonk_family.CONTEXTS, server/nemochonk.mjs): 4K up to 1M; the DSA K/V cache costs 5 KB a token and grows with the conversation. */
export const NEMOCHONK_CONTEXTS:readonly number[]=Object.freeze([4096,8192,16384,32768,65536,131072,262144,524288,1048576]);
export const GLIMMER_CONTEXTS:readonly number[]=Object.freeze([4096,8192,16384,32768,65536,131072,262144,524288,1048576]);
/** Muse-Glimmer 1.5 30B (terminal/setup.py MUSE_GLIMMER_FAMILIES): a display group of its own, listed as unavailable until a serving path is distributed. */
export const MUSE_GLIMMER_FAMILY='muse-glimmer';
export const isDsv41Family=(family:{family?:string;title?:string})=>/^(?:dsv41|deepseek41|deepseek[-_]?v4\.?1)/i.test(family.family??'')||/deepseek[-_ ]?v4\.?1/i.test(family.title??'');
/** The groups that run on their own native `.strata` program (host: server/native-strata.mjs): Hy4-Flash, Inkling-2-Mini, Ling-3.2-Air, Qwen4-35B-A3B. */
export const isNativeStrataFamily=(group?:string)=>group===HY4_FAMILY||group===INKLING_FAMILY||group===LING_FAMILY||group===QWEN4_FAMILY||group===NEMOCHONK_FAMILY||group===GLIMMER_FAMILY;
/** Display groups are distinct from the engine's installation family IDs. */
export function nativeCatalogModels(families:NativeFamily[],installed?:readonly CustomRow[]|{installed?:{models?:readonly CustomRow[]|null}|null;servingPolicies?:Record<string,{id?:string}|undefined>}|null):CatalogModel[]{
 // The person's own builds (installed rows with custom:true) are versions of their parent model, listed after the official ones.
 const official=officialCatalogModels(families);
 // Older callers pass the host snapshot; current screens pass its model rows directly.
 const state=installed && 'installed' in installed ? installed : null;
 const rows=state ? state.installed?.models : installed;
 // An SC117 profile is the same Inkling build on the person's own engine: a local version beside the official SQ row.
 const inkling=official.find(group=>group.family===INKLING_FAMILY);
 if(state&&inkling)for(const quant of ['10','15','20']){
  const id=`inkling-2-mini-sc117-sq-${quant}`,profile=state.installed?.models?.find(model=>model.model===id),original=inkling.sizes.find(size=>size.model===`SQ-${quant}`);
  if(!profile||!original||state.servingPolicies?.[id]?.id!=='inkling2_loop')continue;
  const row=profile as CustomRow&{visionEnabled?:boolean;visionPrepared?:boolean};
  inkling.sizes.push({...original,id,model:`SC117 SQ-${quant}`,edition:'SC117',installed:row.ready===true,images:row.visionEnabled===true,imagesCapable:row.visionPrepared===true,needsNewerEngine:false,localProfile:true});
 }
 return official.length && Array.isArray(rows)?withCustomBuilds(official,rows):official;
}
function officialCatalogModels(families:NativeFamily[]):CatalogModel[]{
 if(!families.length)return[];
 const groups:CatalogModel[]=[{family:'qwen3.8',title:'Qwen3.8-Flash-Next',about:'',experimental:false,images:false,sizes:[]},{family:'qwen3.6',title:'Qwen3.6-35B-A3B',about:'',experimental:false,images:false,sizes:[]}];
 for(const family of families){
  if(isNativeStrataFamily(family.family)){
   const availability=family.family!==NEMOCHONK_FAMILY||family.available===undefined?{}:family.available
    ?{available:true}
    :{available:false,unavailable_reason:family.unavailable_reason??'No Strata engine runs this model yet'};
   const ordered=family.family===GLIMMER_FAMILY?orderGlimmerSizes(family.sizes):family.family===INKLING_FAMILY?orderInklingSizes(family.sizes):family.family===NEMOCHONK_FAMILY?orderNemochonkSizes(family.sizes):family.family===LING_FAMILY?family.sizes:family.family===QWEN4_FAMILY?orderQwen4Sizes(family.sizes):orderHy4Sizes(family.sizes);groups.push({family:family.family,title:family.title,about:family.about??'',experimental:false,images:family.images,...availability,sizes:ordered.map(size=>({...size,sourceFamily:family.family,edition:family.family===GLIMMER_FAMILY?(/^CHiPS-/i.test(size.model)?'Kujirachan CHiPS':/^GSQ-RCO-/i.test(size.model)?'GSQ-RCO':/^INT4-Q4_K$/i.test(size.model)?'Meta':'Unsloth'):family.family===NEMOCHONK_FAMILY?(/^CHiPS-/i.test(size.model)?'Kujirachan CHiPS':(isNemochonkGsqrcoModel(size.model)||/^GSQ-RCO-/i.test(size.model))?'ISTA-DASLab GSQ-RCO':''):family.family===INKLING_FAMILY?(/^UD-/i.test(size.model)?'Unsloth':/^GSQ-RCO-/i.test(size.model)?'GSQ-RCO':/^Unbound-v3\.1-/i.test(size.model)?'Unbound':/^Cyber-/i.test(size.model)?'Cyber':''):family.family===QWEN4_FAMILY?'':size.format==='gguf'?'GGUF · NVIDIA':'',images:family.images}))});continue;}
  if(isDsv41Family(family)){groups.push({family:family.family,title:family.title||'DeepSeek-V4.1-Flash',about:family.about??'',experimental:false,images:family.images,available:family.available,unavailable_reason:family.unavailable_reason,sizes:family.sizes.map(size=>({...size,sourceFamily:family.family,edition:/^IQ[123]_/i.test(size.model)?'GSQ-RCO':'',images:family.images}))});continue;}
 if(family.family===MUSE_GLIMMER_FAMILY){groups.push({family:family.family,title:family.title,about:family.about??'',experimental:false,images:false,...(family.available===false?{available:false,unavailable_reason:family.unavailable_reason??'No Strata engine serves this model yet'}:{available:true}),sizes:family.sizes.map(size=>({...size,sourceFamily:family.family,edition:'',images:false}))});continue;}
  if(family.feed){groups.push({family:family.family,title:family.title,about:family.about??'',experimental:false,images:family.images,available:family.available,unavailable_reason:family.unavailable_reason,feed:true,sizes:family.sizes.map(size=>({...size,sourceFamily:family.family,edition:'',images:family.images}))});continue;}
  if(isOrnithFamily(family)){groups[1].images ||= family.images;groups[1].sizes.push(...family.sizes.map(size=>({...size,sourceFamily:family.family,edition:'Ornith',images:family.images})));continue;}
  // Qwen4-35B-A3B (Uncensored) runs on its own q4_lite shape engine and keeps qwen4_family's KV
  // choices, so it is neither a native-strata family nor a Qwen3.6 quant pack. Its title also
  // contains "35B-A3B", which the classifier below would fold into the Qwen3.6 group, hiding
  // Qwen4 from the Models family menu. Give it its own display group (the upstream id) before that classifier.
  if(/qwen4/i.test(family.family+' '+family.title)){groups.push({family:QWEN4_FAMILY,title:family.title,about:family.about??'',experimental:false,images:family.images,available:family.available,unavailable_reason:family.unavailable_reason,sizes:family.sizes.map(size=>({...size,sourceFamily:family.family,edition:'',images:family.images}))});continue;}
  const target=/qwen3[._-]?6|35b[-_]?a3b/i.test(family.title+' '+family.family)?groups[1]:['qwen','swift','coder','unsloth','gyro'].includes(family.family)||/qwen3[._-]?8|flash.next/i.test(family.title)?groups[0]:undefined;
  if(!target)continue;
  const edition=target===groups[0]?({swift:'Swift 1.5',coder:'Coder',unsloth:'Unsloth',gyro:'Gyro'} as Record<string,string>)[family.family]??'':'';
  target.images ||= family.images;
  target.sizes.push(...family.sizes.map(size=>({...size,sourceFamily:family.family,edition,images:family.images})));
 }
 groups[1].sizes=orderQwen36Sizes(groups[1].sizes);
 return groups;
}

/** Where the first-run model step starts: a version already on this computer and ready (the recommended one if it is among them), else the catalog's recommendation. Null when neither is in the list (the caller then keeps its own fallback). */
export function startingChoice(families:CatalogModel[],readyIds:string[],pick?:{family?:string|null;model?:string|null}|null):{family:string;size:string}|null{
 const ready=new Set(readyIds);
 const recommended=pick?.family&&pick.model?families.flatMap(f=>f.sizes.filter(s=>s.model===pick.model&&(s.sourceFamily===pick.family||f.family===pick.family)).map(s=>({family:f.family,size:s.id}))):[];
 const have=recommended.find(r=>ready.has(r.size))??families.flatMap(f=>f.sizes.filter(s=>ready.has(s.id)).map(s=>({family:f.family,size:s.id})))[0];
 return have??recommended[0]??null;
}

/** Inkling's ordinary choices, plus 16K steps across 64K-128K (131,072) and a custom saved size. */
export function sc117Contexts(saved?: number): number[] {
  const sizes = [8192, 16384, 32768, 49152, 65536, 81920, 98304, 114688, 131072, 262144];
  if (saved && !sizes.includes(saved)) sizes.push(saved);
  return sizes.sort((a, b) => a - b);
}
