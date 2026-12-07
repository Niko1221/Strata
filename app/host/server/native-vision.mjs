/** Prepared vision files stay in the source config; activation belongs to a loaded instance. */
import { isNativeStrata, isNativeStrataFamily, nativeStrataVisionShard } from './native-strata.mjs';
import { isQwen4, qwen4StandaloneHost, qwen4ModelArg } from './qwen4.mjs';

/** A Qwen4 run on the program `strata` (the UD GGUF builds, a .strata tier on a Mac): the reader is the run config's "vision" section (strata-vision + the mmproj), not a `--vision <shard>` argument. */
export const qwen4ReadsWithASection=config=>isQwen4(config)&&!qwen4StandaloneHost(qwen4ModelArg(config)??config?.model_name,config?.backend);

export function runtimeVision(config,requested){
 const mode=requested??(config.ui_vision_enabled===false?'no':config.ui_vision_device);
 if(mode!==undefined&&!['yes','no','cpu','gpu'].includes(mode))throw new Error('Choose whether to enable picture reading.');
 if(qwen4ReadsWithASection(config)){   // never a refusal: no section means no pictures for this start
  if(mode==='no'||!config.vision)return undefined;
  if(mode==='cpu'&&config.vision.cpu_exe){const {cpu_exe,...rest}=config.vision;return {...rest,exe:cpu_exe,gpu:false};}
  return {...config.vision,...(mode==='cpu'?{gpu:false}:mode==='gpu'?{gpu:true}:{})};
 }
 if(isNativeStrata(config)){   // Hy4-Flash, Inkling-2-Mini, Ling-3.2-Air and Qwen4-35B-A3B pass `--vision <shard.strata>` in their args; there is no separate vision section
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
  const ready=(s)=>!!s.images&&(builtin||visionReader===true)&&!(f.family==='qwen4-35b-a3b'&&s.qwen4?.engine_images===false);   // Qwen4: only when the engine says it reads pictures (images=1): the catalog's qwen4.engine_images
  const sizes=(f.sizes??[]).map(s=>({...s,imagesCapable:!!s.images,images:ready(s)}));
  return {...f,imagesCapable:!!f.images,images:sizes.length?sizes.some(s=>s.images):!!f.images&&(builtin||visionReader===true),sizes};
 })};
}
