import type {NativeFamily,NativeSize} from './native';
import {tr} from './i18n';
import {nvfp4Version} from './native-names';
import {QWEN4_FAMILY,QWEN4_GGUF_TITLES,qwen4GgufBuildOf,orderQwen4Sizes} from './qwen4';
import {GLIMMER_FAMILY_ID,orderGlimmerSizes,glimmerVersionLabel} from './glimmer-catalog';
import {nemochonkVersionLabel,orderNemochonkSizes,isNemochonkGsqrcoModel} from './nemochonk-catalog';
import {DSV41_FAMILY_ID,orderDsv41Sizes,dsv41VersionLabel} from './dsv41-catalog';
import {withCustomBuilds,type CustomRow} from './custom-models';
export interface CatalogVersion extends NativeSize{sourceFamily:string;edition:string;images:boolean}
export interface CatalogModel extends Omit<NativeFamily,'sizes'>{sizes:CatalogVersion[]}
export const HY4_GSQ_RCO_MODELS = ['GSQ-RCO-IQ2_XXS', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-Q2_K_XL', 'GSQ-RCO-Q3_K_S'] as const;
export const HY4_XYLOLABS_MODELS = ['IQ2_M', 'IQ3_XXS', 'IQ3_S', 'IQ4_XS'] as const;
export const HY4_GSQ_RCO_META = {
  'GSQ-RCO-IQ2_XXS': { file: 'Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf', bytes: 44_406_053_824, bpw: '2.25', trunkGb: 44.4, engramGb: 126.7, label: 'GSQ-RCO · IQ2_XXS', badge: 'Smallest GGUF', hint: '2.25 bpw · 44.4 GB trunk + shared 126.7 GB BF16 Engram · Q8 DFly2.1' },
  'GSQ-RCO-IQ2_S': { file: 'Hy4.1-flash-GSQ-RCO-IQ2_S.gguf', bytes: 54_102_711_232, bpw: '2.75', trunkGb: 54.1, engramGb: 126.7, label: 'GSQ-RCO · IQ2_S', badge: 'Compact GSQ-RCO', hint: '2.75 bpw · 54.1 GB trunk + shared 126.7 GB BF16 Engram · Q8 DFly2.1' },
  'GSQ-RCO-Q2_K_XL': { file: 'Hy4.1-flash-GSQ-RCO-Q2_K_XL.gguf', bytes: 58_929_880_000, bpw: '3.00', trunkGb: 58.9, engramGb: 126.7, label: 'GSQ-RCO · Q2_K_XL', badge: 'Balanced GSQ-RCO', hint: '3.00 bpw · 58.9 GB trunk + shared 126.7 GB BF16 Engram · Q8 DFly2.1' },
  'GSQ-RCO-Q3_K_S': { file: 'Hy4.1-flash-GSQ-RCO-Q3_K_S.gguf', bytes: 68_667_235_264, bpw: '3.50', trunkGb: 68.7, engramGb: 126.7, label: 'GSQ-RCO · Q3_K_S', badge: 'Smartest GSQ-RCO', hint: '3.50 bpw · 68.7 GB trunk + shared 126.7 GB BF16 Engram · Q8 DFly2.1' },
} as const;
const HY4_GSQ_ALIAS_MAP: Record<string, keyof typeof HY4_GSQ_RCO_META> = {
  'GSQ-RCO-IQ2_XXS': 'GSQ-RCO-IQ2_XXS', 'GSQ-RCO-2.25': 'GSQ-RCO-IQ2_XXS',
  'GSQ-RCO-IQ2_S': 'GSQ-RCO-IQ2_S', 'GSQ-RCO-2.75': 'GSQ-RCO-IQ2_S',
  'GSQ-RCO-Q2_K_XL': 'GSQ-RCO-Q2_K_XL', 'GSQ-RCO-Q3_K_XXS': 'GSQ-RCO-Q2_K_XL', 'GSQ-RCO-3.0': 'GSQ-RCO-Q2_K_XL',
  'GSQ-RCO-Q3_K_S': 'GSQ-RCO-Q3_K_S', 'GSQ-RCO-Q3_K': 'GSQ-RCO-Q3_K_S', 'GSQ-RCO-3.5': 'GSQ-RCO-Q3_K_S',
};
export const isHy4GsqrcoModel = (model: string | null | undefined): boolean =>
  !!model && String(model).toUpperCase() in HY4_GSQ_ALIAS_MAP;
export const isHy4XylolabsModel = (model: string | null | undefined): boolean =>
  !!model && (HY4_XYLOLABS_MODELS as readonly string[]).includes(String(model).toUpperCase());
export const hy4VersionBadge = (model: string | null | undefined): string | null => {
  if (!model) return null;
  const key = HY4_GSQ_ALIAS_MAP[String(model).toUpperCase()];
  return key ? HY4_GSQ_RCO_META[key].badge : null;
};
export const hy4VersionHint = (model: string | null | undefined): string | null => {
  if (!model) return null;
  const key = HY4_GSQ_ALIAS_MAP[String(model).toUpperCase()];
  if (key) return HY4_GSQ_RCO_META[key].hint;
  const up = String(model).toUpperCase();
  if (up === 'IQ2_M') return 'Xylolabs 2.5-bit · 52.4 GiB trunk + 33.2 GiB IQ4_NL Engram';
  if (up === 'IQ3_XXS') return 'Xylolabs 3-bit compact · 60.4 GiB trunk + 33.2 GiB IQ4_NL Engram';
  if (up === 'IQ3_S') return 'Xylolabs 3-bit fast · 67.3 GiB trunk + 33.2 GiB IQ4_NL Engram';
  if (up === 'IQ4_XS') return 'Xylolabs 4-bit normal · 81.0 GiB trunk + 33.2 GiB IQ4_NL Engram';
  return null;
};
export const hy4VersionLabel = (model: string): string => {
  const key = HY4_GSQ_ALIAS_MAP[String(model).toUpperCase()];
  if (key) return HY4_GSQ_RCO_META[key].label;
  if (isHy4XylolabsModel(model)) return `Xylolabs · ${model}`;
  return model;
};
export function nativeVersionLabel(model:string){const nv=nvfp4Version(model);if(nv)return tr(nv.name);return tr(({Q2_0:'Fastest',IQ2_XS:'Compact',IQ3_XXS:'Balanced',IQ3_S:'High quality',IQ1_M:'Coding','Gyro-S':'Smallest','Gyro-M':'Small memory','SQ-64':'Flagship','SQ-96':'High quality','SQ-128':'Highest quality','SQ-20':'Lossless','SQ-15':'Flagship','SQ-10':'Compact',IQ2_CH:'Compact',IQ2_AH:'Balanced',Q4_K_M:'Full quality',Q4_K_M_MTP_Q8_0:'Full model',Q4_K_M_MTP_Q8_0_Prune25:'Less RAM'} as Record<string,string>)[model]??model);}
export const catalogVersionLabel=(version:CatalogVersion)=>{if(version.custom&&version.displayName)return version.displayName;if(version.sourceFamily===DSV41_FAMILY)return dsv41VersionLabel(version.model);if(version.sourceFamily===GLIMMER_FAMILY)return glimmerVersionLabel(version.model);if(version.sourceFamily===NEMOCHONK_FAMILY&&(/^CHiPS-/i.test(version.model)||isNemochonkGsqrcoModel(version.model)||/^GSQ-RCO-/i.test(version.model)))return nemochonkVersionLabel(version.model);if(version.sourceFamily===HY4_FAMILY&&(isHy4GsqrcoModel(version.model)||isHy4XylolabsModel(version.model)))return hy4VersionLabel(version.model);if(version.sourceFamily===QWEN4_FAMILY&&qwen4GgufBuildOf(version.model))return QWEN4_GGUF_TITLES[qwen4GgufBuildOf(version.model) as string];if(version.sourceFamily===INKLING_FAMILY&&/^UD-/i.test(version.model))return version.model;if(version.sourceFamily===INKLING_FAMILY&&/^GSQ-RCO-/i.test(version.model))return `GSQ-RCO · ${version.model.replace(/^GSQ-RCO-/i,'')}`;const label=nativeVersionLabel(version.model);return [tr(version.edition),label===version.model&&version.edition?'':label].filter(Boolean).join(' · ');};
/**
 * Models whose picture files Load fetches by itself (strata_control/pictures.py): the Flash-Next GGUF families, which share the original's reader (Swift has its own file).
 * NVFP4 packs and Qwen3.6 keep the installer for their pictures. With these the Load of a model that is on this computer never runs the installer again just
 * because the picture files are missing.
 */
export const PICTURE_FETCH_FAMILIES = ['qwen', 'coder', 'unsloth', 'gyro', 'swift', 'hy4-flash', 'inkling-2-mini', 'ling-3.2-air', 'nemochonk', 'qwen4-35b-a3b', 'glimmer', 'deepseek41'];
export const fetchesPictures = (version: { sourceFamily?: string } | undefined, packaged: boolean | undefined) => !!version && packaged === true && PICTURE_FETCH_FAMILIES.includes(version.sourceFamily ?? '');
/** Honest quant quality notes for Hy4.1-Flash GGUF tiers (ISTA-DASLab GSQ-RCO, AngelSlim, and Xylolabs). */
const HY41_VERSION_NOTES: Record<string, string> = {
  'GSQ-RCO-IQ2_XXS': 'ISTA-DASLab GSQ-RCO 2.25 bpw (44.4 GB trunk + shared 126.7 GB BF16 Engram downloaded once, Q8 DFly2.1, CPU Vision < 22 GB / GPU >= 22 GB).',
  'GSQ-RCO-IQ2_S': 'ISTA-DASLab GSQ-RCO 2.75 bpw (54.1 GB trunk + shared 126.7 GB BF16 Engram downloaded once, Q8 DFly2.1, CPU Vision < 22 GB / GPU >= 22 GB).',
  'GSQ-RCO-Q2_K_XL': 'ISTA-DASLab GSQ-RCO 3.00 bpw (58.9 GB trunk + shared 126.7 GB BF16 Engram downloaded once, Q8 DFly2.1, CPU Vision < 22 GB / GPU >= 22 GB).',
  'GSQ-RCO-Q3_K_S': 'ISTA-DASLab GSQ-RCO 3.50 bpw (68.7 GB trunk + shared 126.7 GB BF16 Engram downloaded once, Q8 DFly2.1, CPU Vision < 22 GB / GPU >= 22 GB).',
  Q4_K_M: 'Closest to BF16 full quality (97.8 + 59.0 GiB). Best on 128 GB+ RAM / unified memory.',
  IQ2_AH: 'Compact balanced tier (66.7 + 59.0 GiB): stronger fidelity than IQ2_CH for 64–96 GB Macs and 24–32 GB GPUs.',
  IQ2_CH: 'Compact tier (58.4 + 59.0 GiB): smallest AngelSlim footprint for 12–24 GB GPUs with 64 GB RAM.',
  IQ2_M: 'Xylolabs 2.5-bit (52.4 + 33.2 GiB IQ4_NL Engram): compact mixed quant for 64 GB RAM + 16 GB VRAM.',
  IQ3_XXS: 'Xylolabs 3-bit compact (60.4 + 33.2 GiB IQ4_NL Engram): fits 64 GB RAM + 24 GB VRAM split.',
  IQ3_S: 'Xylolabs 3-bit fast (67.3 + 33.2 GiB IQ4_NL Engram): strong speed/quality balance for 64 GB RAM + 32 GB VRAM.',
  IQ4_XS: 'Xylolabs 4-bit normal (81.0 + 33.2 GiB IQ4_NL Engram): near-BF16 normal quality tier for 96 GB+ RAM.',
};
/** Quant names shared with other families (e.g. Qwen3.8-Flash-Next IQ3_S/IQ3_XXS): only emit Hy4.1 notes when family === HY4_FAMILY. */
const HY41_AMBIGUOUS_NOTES = new Set(['IQ2_M', 'IQ3_XXS', 'IQ3_S', 'IQ4_XS']);
/** The one line that says how a version differs from its neighbours (NVFP4 and Hy4.1-Flash GGUF tiers); empty for the rest. */
export const versionNote=(model:string,family?:string)=>{const nv=nvfp4Version(model);if(nv)return tr(nv.note);if(family&&family!==HY4_FAMILY)return '';const canon=HY4_GSQ_ALIAS_MAP[String(model).toUpperCase()];const key=canon??model;if(!family&&HY41_AMBIGUOUS_NOTES.has(key))return '';return HY41_VERSION_NOTES[key]??'';};
/** Whether a display group has a KV-format choice (the Models screen's "Context memory"): Qwen3.6-35B-A3B has none, its engine path ignores --kv and
 *  setup records no format for it, so the select is not shown there (#5919, owner's decision). Every other group keeps it. */
/** Inkling-2-Mini display order: primary 3 builds first (SQ-20, GSQ-RCO IQ3_S, UD-Q4_K_XL), then remaining Strata packs (SQ-15, SQ-10) folded under More versions; legacy quants only while installed, last. */
const INKLING_ORDER=['SQ-20','GSQ-RCO-IQ3_S','UD-Q4_K_XL','SQ-15','SQ-10'];
export const INKLING_PRIMARY_MODELS=['SQ-20','GSQ-RCO-IQ3_S','UD-Q4_K_XL'] as const;
export const isInklingPrimary=(model:string)=>INKLING_PRIMARY_MODELS.includes(String(model).toUpperCase() as typeof INKLING_PRIMARY_MODELS[number]);
export const inklingRank=(model:string,offered?:boolean)=>{if(offered===false)return 20;const i=INKLING_ORDER.indexOf(String(model).toUpperCase());return i>=0?i:/^SQ-/i.test(model)?5:/^GSQ-/i.test(model)?6:7;};
export function orderInklingSizes<T extends {model:string;offered?:boolean;installed?:boolean;custom?:boolean}>(sizes:T[]):T[]{const rank=(s:T)=>s.custom?10:inklingRank(s.model,s.offered);/* the person's own builds come after the official ones */return sizes.filter(s=>s.offered!==false||s.installed).map((s,i)=>({s,i})).sort((a,b)=>rank(a.s)-rank(b.s)||a.i-b.i).map(x=>x.s);}
const HY4_ORDER=['GSQ-RCO-IQ2_XXS','GSQ-RCO-IQ2_S','GSQ-RCO-Q2_K_XL','GSQ-RCO-Q3_K_S','IQ2_CH','IQ2_AH','Q4_K_M','IQ2_M','IQ3_XXS','IQ3_S','IQ4_XS','SQ-128','SQ-96','SQ-64'];
export const hy4Rank=(model:string)=>{const up=String(model).toUpperCase();const canon=HY4_GSQ_ALIAS_MAP[up]??up;const i=HY4_ORDER.indexOf(canon);return i>=0?i:/^SQ-/i.test(model)?14:15;};
export function orderHy4Sizes<T extends {model:string;offered?:boolean;installed?:boolean;custom?:boolean}>(sizes:T[]):T[]{const rank=(s:T)=>s.custom?20:hy4Rank(s.model);return sizes.filter(s=>s.offered!==false||s.installed).map((s,i)=>({s,i})).sort((a,b)=>rank(a.s)-rank(b.s)||a.i-b.i).map(x=>x.s);}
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
/** Mistral 5 NemoChonk-Nano-95B-A7B (setup.py NEMOCHONK_FAMILIES, its own shape engine strata-nemochonk): two builds, Ultra and Compact, with the DMTP5 and Vision shards. */
export const NEMOCHONK_FAMILY='nemochonk';
/** Meta Muse-Glimmer 1.5 30B (setup.py GLIMMER_FAMILIES, its own shape engine strata-glimmer): GSQ-RCO IQ2_XS..IQ3_S + Unsloth + Meta GGUFs. */
export const GLIMMER_FAMILY=GLIMMER_FAMILY_ID;
/** DeepSeek-V4.1-Flash-1214 (setup.py DSV41_FAMILIES, its own shape engine strata-dsv41): GSQ-RCO IQ1_S / IQ1_M / IQ2_XXS (1.50–2.00 bpw) 5-shard GGUF + Engram + DSpark-3 + Vision. */
export const DSV41_FAMILY=DSV41_FAMILY_ID;
export const HY4_CONTEXTS:readonly number[]=Object.freeze([4096,8192,32768,65536,131072,262144,524288,1048576]);
export const HY4_PARALLEL_CHOICES:readonly number[]=Object.freeze([1,2,4,8]);
/** The conversation sizes NemoChonk-Nano-95B-A7B offers (nemochonk_family.CONTEXTS, server/nemochonk.mjs): 4K up to 1M; the DSA K/V cache costs 5 KB a token and grows with the conversation. */
export const NEMOCHONK_CONTEXTS:readonly number[]=Object.freeze([4096,8192,16384,32768,65536,131072,262144,524288,1048576]);
export const GLIMMER_CONTEXTS:readonly number[]=Object.freeze([4096,8192,16384,32768,65536,131072,262144,524288,1048576]);
export const DSV41_CONTEXTS:readonly number[]=Object.freeze([4096,8192,16384,32768,65536,131072,262144,524288,1048576]);
/** The groups that run on their own native program (host: server/native-strata.mjs): Hy4-Flash, Inkling-2-Mini, Ling-3.2-Air, Qwen4-35B-A3B, NemoChonk-Nano-95B-A7B, Muse-Glimmer 1.5, DeepSeek-V4.1-Flash-1214. */
export const isNativeStrataFamily=(group?:string)=>group===HY4_FAMILY||group===INKLING_FAMILY||group===LING_FAMILY||group===QWEN4_FAMILY||group===NEMOCHONK_FAMILY||group===GLIMMER_FAMILY||group===DSV41_FAMILY;
/** Exact Discover catalog order and clean display names for the 9 primary model families. */
export const DISCOVER_MODEL_ORDER: readonly string[] = [
  QWEN4_FAMILY,
  'qwen3.8',
  NEMOCHONK_FAMILY,
  HY4_FAMILY,
  DSV41_FAMILY,
  GLIMMER_FAMILY,
  LING_FAMILY,
  INKLING_FAMILY,
  'qwen3.6',
];
export const DISCOVER_MODEL_TITLES: Readonly<Record<string, string>> = Object.freeze({
  [QWEN4_FAMILY]: 'Qwen4 35B',
  'qwen3.8': 'Qwen3.8 Flash Next',
  [NEMOCHONK_FAMILY]: 'Mistral 5 NemoChonk Nano',
  [HY4_FAMILY]: 'Hy4.1 Flash',
  [DSV41_FAMILY]: 'DeepSeek V4.1 Flash 1214',
  [GLIMMER_FAMILY]: 'Muse Glimmer 1.5',
  [LING_FAMILY]: 'Ling 3.2 Air',
  [INKLING_FAMILY]: 'Inkling 2 Mini',
  'qwen3.6': 'Qwen3.6 35B',
});
export function displayModelTitle(family?: string | null, fallback?: string | null): string {
  if (family && DISCOVER_MODEL_TITLES[family]) return DISCOVER_MODEL_TITLES[family];
  return (fallback || family || '').trim();
}
export function discoverModelRank(family?: string | null): number {
  if (!family) return 99;
  const idx = DISCOVER_MODEL_ORDER.indexOf(family);
  return idx >= 0 ? idx : 99;
}
/** Display groups are distinct from the engine's installation family IDs. */
export function nativeCatalogModels(families:NativeFamily[],installed?:readonly CustomRow[]|null):CatalogModel[]{
 // The person's own builds (installed rows with custom:true) are versions of their parent model, listed after the official ones.
 const official=officialCatalogModels(families);
 return official.length?withCustomBuilds(official,installed):official;
}
function officialCatalogModels(families:NativeFamily[]):CatalogModel[]{
 if(!families.length)return[];
 const groups:CatalogModel[]=[{family:'qwen3.8',title:'Qwen3.8-Flash-Next',about:'',experimental:false,images:false,sizes:[]},{family:'qwen3.6',title:'Qwen3.6-35B-A3B',about:'',experimental:false,images:false,sizes:[]}];
 for(const family of families){
  if(isNativeStrataFamily(family.family)){const ordered=family.family===DSV41_FAMILY?orderDsv41Sizes(family.sizes):family.family===GLIMMER_FAMILY?orderGlimmerSizes(family.sizes):family.family===INKLING_FAMILY?orderInklingSizes(family.sizes):family.family===NEMOCHONK_FAMILY?orderNemochonkSizes(family.sizes):family.family===LING_FAMILY?family.sizes:family.family===QWEN4_FAMILY?orderQwen4Sizes(family.sizes):orderHy4Sizes(family.sizes);groups.push({family:family.family,title:family.title,about:family.about??'',experimental:false,images:family.images,sizes:ordered.map(size=>({...size,sourceFamily:family.family,edition:family.family===DSV41_FAMILY?'GSQ-RCO':family.family===GLIMMER_FAMILY?(/^Ora-/i.test(size.model)?'Ora Computing':/CHiPS-/i.test(size.model)?'Kujirachan CHiPS':/^GSQ-RCO-/i.test(size.model)?'GSQ-RCO':/^INT4-Q4_K$/i.test(size.model)?'Meta':'Unsloth'):family.family===NEMOCHONK_FAMILY?(/^CHiPS-/i.test(size.model)?'Kujirachan CHiPS':(isNemochonkGsqrcoModel(size.model)||/^GSQ-RCO-/i.test(size.model))?'ISTA-DASLab GSQ-RCO':''):family.family===INKLING_FAMILY?(/^UD-/i.test(size.model)?'Unsloth':/^GSQ-RCO-/i.test(size.model)?'GSQ-RCO':''):family.family===QWEN4_FAMILY?'':family.family===HY4_FAMILY?(isHy4GsqrcoModel(size.model)?'ISTA-DASLab GSQ-RCO':isHy4XylolabsModel(size.model)?'Xylolabs':size.format==='gguf'?'GGUF':''):size.format==='gguf'?'GGUF':'',images:family.images}))});continue;}
  if(family.feed){groups.push({family:family.family,title:family.title,about:family.about??'',experimental:false,images:family.images,available:family.available,unavailable_reason:family.unavailable_reason,feed:true,sizes:family.sizes.map(size=>({...size,sourceFamily:family.family,edition:'',images:family.images}))});continue;}
  if(isOrnithFamily(family)){groups[1].images ||= family.images;groups[1].sizes.push(...family.sizes.map(size=>({...size,sourceFamily:family.family,edition:'Ornith',images:family.images})));continue;}
  // Source IDs survive localized titles and renamed packs, including NVIDIA conversions.
  const target=['qwen','swift','coder','unsloth','gyro','nvfp4'].includes(family.family)?groups[0]:
    family.family==='qwen36'||/qwen3[._-]?6|35b[-_]?a3b/i.test(family.title+' '+family.family)?groups[1]:
    /qwen3[._-]?8|flash.next/i.test(family.title)?groups[0]:undefined;
  if(!target)continue;
  const edition=target===groups[0]?({swift:'Swift 1.5',coder:'Coder',unsloth:'Unsloth',gyro:'Gyro'} as Record<string,string>)[family.family]??'':'';
  target.images ||= family.images;
  target.sizes.push(...family.sizes.map(size=>({...size,sourceFamily:family.family,edition,images:family.images})));
 }
 groups[1].sizes=orderQwen36Sizes(groups[1].sizes);
 return groups;
}
