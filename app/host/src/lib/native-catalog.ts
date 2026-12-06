import type {NativeFamily,NativeSize,NativeState} from './native';
import {tr} from './i18n';
import {nvfp4Version} from './native-names';
import {withCustomBuilds} from './custom-models';
export interface CatalogVersion extends NativeSize{sourceFamily:string;edition:string;images:boolean;localProfile?:true}
export interface CatalogModel extends Omit<NativeFamily,'sizes'>{sizes:CatalogVersion[]}
export function nativeVersionLabel(model:string){const nv=nvfp4Version(model);if(nv)return tr(nv.name);return tr(({Q2_0:'Fastest',IQ2_XS:'Compact',IQ3_XXS:'Balanced',IQ3_S:'High quality',IQ1_M:'Coding','Gyro-S':'Smallest','Gyro-M':'Small memory','IST-DAS-1.75bpw':'Smallest','IST-DAS-2.00bpw':'Balanced','IST-DAS-2.25bpw':'Best quality','ISTA-DAS-Coder':'ISTA-DAS Coder','SQ-64':'Flagship','SQ-96':'High quality','SQ-128':'Highest quality','SQ-20':'Lossless','SQ-15':'Flagship','SQ-10':'Compact',Q4_K_MTP_Q8_0:'Full model',Q4_K_MTP_Q8_0_Prune25:'Less RAM'} as Record<string,string>)[model]??model);}
export const catalogVersionLabel=(version:CatalogVersion)=>{if(version.custom&&version.displayName)return version.displayName;if(version.localProfile)return version.model;if(version.sourceFamily===INKLING_FAMILY&&/^UD-/i.test(version.model))return `${tr('Unsloth')} · ${version.model}`;if(version.sourceFamily===INKLING_FAMILY&&/^Unbound-v3\.1-/i.test(version.model))return 'Unbound v3.1 · '+version.model.replace(/^Unbound-v3\.1-/i,'');if(version.sourceFamily===INKLING_FAMILY&&/^Cyber-/i.test(version.model))return 'Cyber · '+version.model.replace(/^Cyber-/i,'');if(version.sourceFamily===INKLING_FAMILY&&/^GSQ-RCO-/i.test(version.model))return 'GSQ-RCO · '+version.model.replace(/^GSQ-RCO-/i,'');const label=nativeVersionLabel(version.model);return [tr(version.edition),label===version.model&&version.edition?'':label].filter(Boolean).join(' · ');};
/**
 * Models whose picture files Load fetches by itself (strata_control/pictures.py): the Flash-Next GGUF families, which share the original's reader (Swift has its own file).
 * NVFP4 packs, Qwen3.6 and DeepSeek keep the installer for their pictures. With these the Load of a model that is on this computer never runs the installer again just
 * because the picture files are missing.
 */
export const PICTURE_FETCH_FAMILIES = ['qwen', 'coder', 'unsloth', 'gyro', 'swift', 'hy4-flash', 'inkling-2-mini', 'ling-3.2-air'];
export const fetchesPictures = (version: { sourceFamily?: string; multi_file?: boolean } | undefined, packaged: boolean | undefined) => !!version && packaged === true && !version.multi_file && PICTURE_FETCH_FAMILIES.includes(version.sourceFamily ?? '');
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
export const hasKvChoice=(group?:string)=>group!=='qwen3.6'&&group!==ORNITH_FAMILY&&!isNativeStrataFamily(group);
/** Ornith-1.5-35B-A3B (setup.py OWN_PATH_FAMILIES['ornith'], the Qwen3.6 engine path): listed inside Qwen3.6-35B-A3B's version dropdown after Qwen3.6's own quants (with UD-Q4_K_XL first). */
export const ORNITH_FAMILY='ornith';
const isOrnithFamily=(family:{family:string;title?:string})=>family.family===ORNITH_FAMILY||/ornith/i.test(family.title??'');
/** Tencent Hy4-Flash (setup.py HY4_FAMILIES, its own engine program): a display group of its own; SQ-128 is the first recommended option, followed by SQ-96 and SQ-64. */
export const HY4_FAMILY='hy4-flash';
/** Thinking Machines Inkling-2-Mini (setup.py INKLING_FAMILIES, its own shape engine strata-inkling). */
export const INKLING_FAMILY='inkling-2-mini';
/** inclusionAI Ling-3.2-Air (setup.py LING32_FAMILIES, its own shape engine strata-ling32): one build, SQ-96. */
export const LING_FAMILY='ling-3.2-air';
/** The groups that run on their own native `.strata` program (host: server/native-strata.mjs): Hy4-Flash, Inkling-2-Mini, Ling-3.2-Air. */
export const isNativeStrataFamily=(group?:string)=>group===HY4_FAMILY||group===INKLING_FAMILY||group===LING_FAMILY;
/** Inkling's ordinary choices, plus 16K steps across 64K-128K (131,072) and a custom saved size. */
export function sc117Contexts(saved?: number): number[] {
 const sizes = [8192, 16384, 32768, 49152, 65536, 81920, 98304, 114688, 131072, 262144];
 if (saved && !sizes.includes(saved)) sizes.push(saved);
 return sizes.sort((a, b) => a - b);
}
/** Display groups are distinct from the engine's installation family IDs. */
export function nativeCatalogModels(families:NativeFamily[], state?:Pick<NativeState,'installed'|'servingPolicies'>|null):CatalogModel[]{
 if(!families.length)return[];
 const groups:CatalogModel[]=[{family:'qwen3.8',title:'Qwen3.8-Flash-Next',about:'',experimental:false,images:false,sizes:[]},{family:'qwen3.6',title:'Qwen3.6-35B-A3B',about:'',experimental:false,images:false,sizes:[]}];
 const ornith:CatalogModel={family:ORNITH_FAMILY,title:'Ornith-1.5-35B-A3B',about:'',experimental:false,images:false,sizes:[]};
 for(const family of families){
  if(isNativeStrataFamily(family.family)){groups.push({family:family.family,title:family.title,about:family.about??'',experimental:false,images:family.images,available:family.available,unavailable_reason:family.unavailable_reason,sizes:(family.family===INKLING_FAMILY?orderInklingSizes(family.sizes):family.family===LING_FAMILY?family.sizes:orderHy4Sizes(family.sizes)).map(size=>({...size,sourceFamily:family.family,edition:family.family===INKLING_FAMILY?(/^UD-/i.test(size.model)?'Unsloth':/^Unbound-v3\.1-/i.test(size.model)?'Unbound':/^Cyber-/i.test(size.model)?'Cyber':/^GSQ-RCO-/i.test(size.model)?'GSQ-RCO':''):size.format==='gguf'?'GGUF · NVIDIA':'',images:family.images}))});continue;}
  if(family.feed){groups.push({family:family.family,title:family.title,about:family.about??'',experimental:false,images:family.images,available:family.available,unavailable_reason:family.unavailable_reason,feed:true,sizes:family.sizes.map(size=>({...size,sourceFamily:family.family,edition:'',images:family.images}))});continue;}
  if(isOrnithFamily(family)){ornith.images ||= family.images;ornith.sizes.push(...family.sizes.map(size=>({...size,sourceFamily:family.family,edition:'',images:family.images})));continue;}
  if(family.family==='deepseek41'){const sizes=family.sizes.filter(size=>!/^UD-Q8/i.test(size.model));if(sizes.length)groups.push({family:'deepseek41',title:family.title||'DeepSeek-V4.1-Flash',available:family.available,unavailable_reason:family.unavailable_reason,about:family.about??'',experimental:false,images:sizes.some(size=>size.images!==false),sizes:sizes.map(size=>({...size,sourceFamily:family.family,edition:'',images:size.images!==false}))});continue;}
  const target=/qwen3[._-]?6|35b[-_]?a3b/i.test(family.title+' '+family.family)?groups[1]:['qwen','swift','coder','unsloth','gyro'].includes(family.family)||/qwen3[._-]?8|flash.next/i.test(family.title)?groups[0]:undefined;
  // Qwen4-35B-A3B (Uncensored) runs on its own q4_lite shape engine and keeps qwen4_family's KV
  // choices, so it is neither a native-strata family nor a Qwen3.6 quant pack. Its title also
  // contains "35B-A3B", which the classifier above would fold into the Qwen3.6 group, hiding
  // Qwen4 from the Models family menu. Give it its own display group before that classifier.
  if(/qwen4/i.test(family.family+' '+family.title)){groups.push({family:family.family,title:family.title,about:family.about??'',experimental:false,images:family.images,available:family.available,unavailable_reason:family.unavailable_reason,sizes:family.sizes.map(size=>({...size,sourceFamily:family.family,edition:'',images:family.images}))});continue;}
  if(!target)continue;
  const edition=target===groups[0]?({swift:'Swift 1.5',coder:'Coder',unsloth:'Unsloth',gyro:'Gyro'} as Record<string,string>)[family.family]??'':'';
  target.images ||= family.images;
  target.sizes.push(...family.sizes.map(size=>({...size,sourceFamily:family.family,edition,images:family.images})));
 }
 groups[1].sizes=orderQwen36Sizes(groups[1].sizes);
 const inkling=groups.find(group=>group.family===INKLING_FAMILY);
 if(inkling){
  for(const quant of ['10','15','20']){
   const id=`inkling-2-mini-sc117-sq-${quant}`;
   const profile=state?.installed?.models.find(model=>model.model===id);
   const original=inkling.sizes.find(size=>size.model===`SQ-${quant}`);
   if(!profile||!original||state?.servingPolicies?.[id]?.id!=='inkling2_loop')continue;
   inkling.sizes.push({...original,id,model:`SC117 SQ-${quant}`,edition:'SC117',
    installed:profile.ready,images:profile.visionEnabled===true,imagesCapable:profile.visionPrepared===true,
    needsNewerEngine:false,localProfile:true});
  }
 }
 if(ornith.sizes.length)groups.splice(2,0,ornith);
 return withCustomBuilds(groups,state?.installed?.models);
}

/** Where the first-run model step starts: a version already on this computer and ready (the recommended one if it is among them), else the catalog's recommendation. Null when neither is in the list (the caller then keeps its own fallback). */
export function startingChoice(families:CatalogModel[],readyIds:string[],pick?:{family?:string|null;model?:string|null}|null):{family:string;size:string}|null{
 const ready=new Set(readyIds);
 const recommended=pick?.family&&pick.model?families.flatMap(f=>f.sizes.filter(s=>s.model===pick.model&&(s.sourceFamily===pick.family||f.family===pick.family)).map(s=>({family:f.family,size:s.id}))):[];
 const have=recommended.find(r=>ready.has(r.size))??families.flatMap(f=>f.sizes.filter(s=>ready.has(s.id)).map(s=>({family:f.family,size:s.id})))[0];
 return have??recommended[0]??null;
}
