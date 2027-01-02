/** Prepared vision files stay in the source config; activation belongs to a loaded instance. */
import { isNativeStrata, isNativeStrataFamily, nativeStrataVisionShard } from './native-strata.mjs';
import { isQwen4, qwen4StandaloneHost, qwen4ModelArg, QWEN4_STRATA_VISION_BACKENDS } from './qwen4.mjs';

/** A Qwen4 run on the program `strata` (the UD GGUF builds, a .strata tier on a Mac): the reader is the run config's "vision" section (strata-vision + the mmproj), not a `--vision <shard>` argument. */
export const qwen4ReadsWithASection=config=>isQwen4(config)&&!qwen4StandaloneHost(qwen4ModelArg(config)??config?.model_name,config?.backend);

export function runtimeVision(config,requested){
 const mode=requested??(config.ui_vision_enabled===false?'no':config.ui_vision_device);
 if(mode!==undefined&&!['yes','no','cpu','gpu'].includes(mode))throw new Error('Choose whether to enable picture reading.');
 if(qwen4ReadsWithASection(config)){   // never a refusal: no section means no pictures for this start
  if(mode==='no'||!config.vision)return undefined;
  const base=(()=>{
   const v=config.vision;
   // A22 (#7947): Qwen4 GGUF defaults to 1,024 picture tokens; upgrade setup's old 300 default once, keep any other value.
   if(v.image_token_budget===undefined&&(v.max_tokens===undefined||v.max_tokens===300))return {...v,max_tokens:1024};
   return v;
  })();
  if(mode==='cpu'&&base.cpu_exe){const {cpu_exe,...rest}=base;return {...rest,exe:cpu_exe,gpu:false};}
  return {...base,...(mode==='cpu'?{gpu:false}:mode==='gpu'?{gpu:true}:{})};
 }
 if(isNativeStrata(config)){   // Hy4-Flash, Inkling-2-Mini, Ling-3.2-Air, Qwen4-35B-A3B and NemoChonk-Nano-95B-A7B pass `--vision <shard.strata>` in their args; there is no separate vision section
  /* Qwen4: pictures asked for where the engine reads none (a .strata tier on NVIDIA / AMD, a GGUF without its reader) are a no-op, never a refusal: Control drops the flag at the start. The other native families need their shard. */
  if(mode&&mode!=='no'&&!nativeStrataVisionShard(config)&&!isQwen4(config))throw new Error('Prepare this model’s vision files before enabling picture reading.');
  return undefined;
 }
 if(mode==='no')return undefined;
 if(mode===undefined)return config.vision;
 if(!config.vision)throw new Error('Prepare this model’s vision files before enabling picture reading.');
 if(mode==='cpu'&&config.vision.cpu_exe){const {cpu_exe,...rest}=config.vision;return {...rest,exe:cpu_exe,gpu:false};} // AMD: the CPU reader program, not the HIP one with the GPU hidden
 return {...config.vision,...(mode==='cpu'?{gpu:false}:mode==='gpu'?{gpu:true}:{})};
}

/**
 * The catalog with each picture-capable size marked as ready (`images`) or not (`imagesCapable` stays true either way). The Qwen engines
 * read pictures with a separate program (strata-vision) that has to sit in the engine folder; Hy4-Flash, Inkling-2-Mini, Ling-3.2-Air and Qwen4-35B-A3B read pictures inside their runners.
 */
export function markPictures(catalog,visionReader){
 if(!catalog||!Array.isArray(catalog.families))return catalog;
 return {...catalog,families:catalog.families.map(f=>{
  const builtin=isNativeStrataFamily(f.family);
  /* A .strata tier reads pictures only where the released engine does it, measured (QWEN4_STRATA_VISION_BACKENDS: cuda only; hip reads pictures but costs the card its experts at start, see qwen4.mjs): Control's `images` says the engine has the reader, this says the app may turn it on for that make of card. A Mac and the GGUF builds are not in the list (they read through their own path). */
  const blockedBackend=s=>{if(f.family!=='qwen4-35b-a3b'||!['compact','balanced','ultra'].includes(String(s.model??'').toLowerCase()))return false;const b=String(s.qwen4?.backend??'').toLowerCase();return !!b&&b!=='metal'&&QWEN4_STRATA_VISION_BACKENDS[b]!==true&&!(b==='hip'&&s.qwen4?.main_route===true);};   /* AMD-ONE 0.2.33: an AMD tier that runs on the main strata (the catalog's qwen4.main_route) reads pictures without the start-time reserve: allowed (qwen4MainRouteConfig) */
  const ready=(s)=>!!s.images&&(builtin||visionReader===true)&&!(f.family==='qwen4-35b-a3b'&&s.qwen4?.engine_images===false)&&!blockedBackend(s);   // Qwen4: only when the engine says it reads pictures (images=1): the catalog's qwen4.engine_images
  const sizes=(f.sizes??[]).map(s=>({...s,imagesCapable:!!s.images,images:ready(s)}));
  return {...f,imagesCapable:!!f.images,images:sizes.length?sizes.some(s=>s.images):!!f.images&&(builtin||visionReader===true),sizes};
 })};
}
