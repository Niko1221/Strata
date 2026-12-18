/** Local GGUF references. Adding/removing a reference never copies or deletes the user's weights. */
import { accessSync, closeSync, constants, mkdirSync, openSync, readSync, readdirSync, readFileSync, realpathSync, renameSync, statSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { basename, dirname, extname, isAbsolute, join } from 'node:path';
import { homedir } from 'node:os';
import { readGGUF } from './gguf.mjs';
const NATIVE_MOE_ARCHITECTURES=new Set(['qwen2moe','qwen3moe','qwen35moe','qwen4exp','mixtral','deepseek2','llama4','inkling2','inkling2_loop','hy4','hy4flash']);
/** Architectures only Strata's own engines run (the other names above are also read by the llama-server / custom-moe routes): their GGUF metadata keys can differ, so a missing size key falls back to a plain default instead of refusing a file the engine reads. */
const ENGINE_ARCHITECTURES=new Set(['qwen4exp','qwen35moe','inkling2','inkling2_loop','hy4','hy4flash']);
const STRATA_MAGIC=Buffer.from([0x53,0x54,0x52,0x41,0x54,0x41,0x00,0x01]);
export const STRATA_MIN_BYTES=32;
/** A name the person sees: printable characters only, no path separators, at most 160 characters. */
export const cleanLabel=value=>String(value??'').replace(/[\x00-\x1f\x7f\\/]/g,' ').replace(/\s+/g,' ').trim().slice(0,160);
const QUANTS={0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',7:'Q8_0',8:'Q5_0',9:'Q5_1',10:'Q2_K',11:'Q3_K_S',12:'Q3_K_M',13:'Q3_K_L',14:'Q4_K_S',15:'Q4_K_M',16:'Q5_K_S',17:'Q5_K_M',18:'Q6_K',19:'IQ2_XXS',20:'IQ2_XS',21:'Q2_K_S',22:'IQ3_XS',23:'IQ3_XXS',24:'IQ1_S',25:'IQ4_NL',26:'IQ3_S',27:'IQ3_M',28:'IQ2_S',29:'IQ2_M',30:'IQ4_XS',31:'IQ1_M',32:'BF16'};
const clean=value=>String(value??'').replace(/[\x00-\x1f\x7f]/g,' ').trim().slice(0,160);
function fullPath(input){if(typeof input!=='string'||!input.trim()||input.includes('\0'))throw new Error('Choose a model file or enter its full path.');const path=input.trim().replace(/^~(?=$|[\\/])/,homedir());if(!isAbsolute(path))throw new Error('Enter a full path.');try{return realpathSync(path);}catch{throw new Error('This file or folder is unavailable. Check its location and permissions.');}}
export function browseLocalModels(input){
 const directory=fullPath(input);if(!statSync(directory).isDirectory())throw new Error('Choose a folder to browse.');
 const entries=readdirSync(directory,{withFileTypes:true}).filter(e=>!e.name.startsWith('.')).map(e=>{try{const path=join(directory,e.name),s=statSync(path);if(s.isDirectory())return {name:e.name,path,kind:'folder'};if(s.isFile()&&['.gguf','.strata'].includes(extname(e.name).toLowerCase()))return {name:e.name,path,kind:'model',bytes:s.size};}catch{}return null;}).filter(Boolean).sort((a,b)=>(a.kind==='folder'?0:1)-(b.kind==='folder'?0:1)||a.name.localeCompare(b.name));
 return {directory,parent:dirname(directory)===directory?null:dirname(directory),entries:entries.slice(0,1000),truncated:entries.length>1000};
}
export function inspectLocalModel(input){
 let file=fullPath(input);if(extname(file).toLowerCase()==='.strata')return inspectStrataFile(file);
 if(extname(file).toLowerCase()!=='.gguf')throw new Error('Select a .strata or .gguf model file. Folders and adapters cannot be loaded as a chat model.');
 if(/^mmproj/i.test(basename(file)))throw new Error('This is a picture reader (mmproj), not a model. Choose the model’s own .gguf file; a model that reads pictures needs its reader in the same folder.');
 if(!statSync(file).isFile())throw new Error('Select the model’s .gguf file, rather than its folder.');
 accessSync(file,constants.R_OK);
 let selected=readGGUF(file);const split=basename(file).match(/^(.*)-(\d{5})-of-(\d{5})\.gguf$/i);
 const declared=selected.metadata['split.count']??1;
 if(declared>1||split){
  if(!split||Number(split[3])!==declared)throw new Error('Split GGUF filenames must include 00001-of-000NN and match their metadata.');
  file=join(dirname(file),`${split[1]}-00001-of-${split[3]}.gguf`);
  try{selected=readGGUF(file);}catch{throw new Error('The first shard is missing or invalid. Keep all model shards in the same folder.');}
 }
 const m=selected.metadata,arch=m['general.architecture'];
 if(!arch||typeof arch!=='string')throw new Error('This GGUF file is missing general.architecture metadata and cannot be loaded safely.');
 const nativeSupported=ENGINE_ARCHITECTURES.has(arch)||NATIVE_MOE_ARCHITECTURES.has(arch);
 if(m['general.type']&&m['general.type']!=='model')throw new Error('This is an adapter or auxiliary file. Choose the full model GGUF (or attach it as a LoRA adapter).');
 if(!m['tokenizer.ggml.model']||!m['tokenizer.ggml.tokens']?.count)throw new Error('This GGUF does not include its tokenizer. Choose the full model, not an adapter. A picture reader (mmproj) goes next to its model, not in its place.');
 const integer=(key,min,max,engineDefault)=>{const value=m[key];if(value===undefined&&engineDefault!==undefined&&ENGINE_ARCHITECTURES.has(arch))return engineDefault;if(!Number.isInteger(value)||value<min||value>max)throw new Error(`Missing or invalid ${key} metadata. This model cannot be configured safely.`);return value;};
 const context=integer(`${arch}.context_length`,1024,100_000_000,32768),layers=integer(`${arch}.block_count`,1,4096,1),embedding=integer(`${arch}.embedding_length`,1,1_000_000,1024),heads=integer(`${arch}.attention.head_count`,1,8192,8);
 const kvHeads=m[`${arch}.attention.head_count_kv`]??heads,keyLength=m[`${arch}.attention.key_length`]??embedding/heads,valueLength=m[`${arch}.attention.value_length`]??keyLength,experts=m[`${arch}.expert_count`]??0;
 if(![kvHeads,keyLength,valueLength].every(n=>Number.isInteger(n)&&n>=1&&n<=1_000_000)||!Number.isInteger(experts)||experts<0||experts>100_000)throw new Error('This model has invalid attention or expert metadata.');
 const count=m['split.count']??1;if(!Number.isInteger(count)||count<1||count>256)throw new Error('This split model has an unsupported number of shards.');
 const files=[],names=[];let totalTensors=0,parameters=0;
 for(let i=0;i<count;i++){
  const path=count===1?file:join(dirname(file),`${split[1]}-${String(i+1).padStart(5,'0')}-of-${split[3]}.gguf`);
  let info;try{info=i===0?selected:readGGUF(path);}catch(e){throw new Error(`${basename(path)}: ${e.message} Keep every shard in the same folder.`);}
  if(count>1&&((info.metadata['split.no']!==i)||(info.metadata['split.count']!==count)||(info.metadata['split.tensors.count']!==m['split.tensors.count'])))throw new Error('The model shards do not form a matching set. Re-download the missing or mismatched shard.');
  if(info.metadata['general.architecture']&&info.metadata['general.architecture']!==arch)throw new Error('These shards declare different architectures.');
  files.push({path:realpathSync(path),bytes:info.size,mtimeMs:info.mtimeMs,ctimeMs:info.ctimeMs});names.push(basename(path));totalTensors+=info.tensorCount;parameters+=info.parameters;
 }
 if(totalTensors<1||count>1&&totalTensors!==m['split.tensors.count'])throw new Error('This model is missing tensors or model shards.');
 const bytes=files.reduce((sum,f)=>sum+f.bytes,0),name=clean(m['general.name'])||basename(file).replace(/-00001-of-\d{5}/,'').replace(/\.gguf$/i,''),quant=QUANTS[m['general.file_type']]??'GGUF';
 const id=`local-${createHash('sha256').update(file).digest('hex').slice(0,24)}`,gb=bytes/1024**3;
 const local={path:file,files,architecture:arch,nativeSupported,recommendedBackend:nativeSupported?'native':'llama_cpp',isMoe:experts>0,hasChatTemplate:!!m['tokenizer.chat_template'],contextLength:context,shards:count,metadataSignature:createHash('sha256').update(JSON.stringify(m)).digest('hex')};
 const variant={id,name,family:'Local models',quant,label:`${name} · ${quant}`,params:parameters>=1e9?`${(parameters/1e9).toFixed(1)}B`:`${Math.round(parameters/1e6)}M`,blurb:'Local model. Engine compatibility is checked when loading.',role:'option',tier:'local',ramClass:{minGb:gb+2,maxGb:gb+6,label:'From GGUF metadata'},diskGb:gb,downloadGb:0,contextMax:Math.min(context,1048576),layerCount:layers,experts,kvKbPerToken:layers*kvHeads*(keyLength+valueLength)/1024,hasDraft:false,kvModes:['INT8','FP16'],tags:['local'],source:{repo:'local',file:basename(file),bytes},local};
 return {variant,files:names,warnings:[...(local.hasChatTemplate?[]:['No chat template was declared. Response formatting depends on the engine.']),'Memory is estimated from metadata; engine support and actual allocation are checked when loading.']};
}
/** The name a person gives a custom build (sent to setup as --custom-label): a short printable string, never a path. Empty or not a string: undefined. */
export function customLabel(value){
 if(typeof value!=='string')return undefined;
 const label=value.replace(/[\x00-\x1f\x7f\\/:*?"<>|]/g,' ').replace(/^[-\s.]+/,'').replace(/\s+/g,' ').trim().slice(0,80).trim();
 return label||undefined;
}
/** A local .strata file: only its 8-byte magic and its size are read (no tensor parse; Strata's engine reads the manifest when it loads). */
function inspectStrataFile(file){
 const stat=statSync(file);if(!stat.isFile())throw new Error('Select the model’s .strata file, rather than its folder.');
 if(/vision|engram/i.test(basename(file)))throw new Error('This is a picture reader or helper shard, not a model. Choose the model’s own .strata file; Strata finds helper files next to it.');
 accessSync(file,constants.R_OK);
 if(stat.size<STRATA_MIN_BYTES)throw new Error('This .strata file is empty or cut short.');
 const head=Buffer.alloc(STRATA_MAGIC.length),fd=openSync(file,'r');try{readSync(fd,head,0,head.length,0);}finally{closeSync(fd);}
 if(!head.equals(STRATA_MAGIC))throw new Error('This file does not begin with a STRATA header. Choose a complete .strata model file.');
 const name=cleanLabel(basename(file).replace(/\.strata$/i,''))||'Local model',id=`local-${createHash('sha256').update(file).digest('hex').slice(0,24)}`,gb=stat.size/1024**3;
 const local={path:file,files:[{path:file,bytes:stat.size,mtimeMs:stat.mtimeMs,ctimeMs:stat.ctimeMs}],architecture:'strata',hasChatTemplate:false,contextLength:32768,shards:1,metadataSignature:createHash('sha256').update(`${stat.size}:${basename(file)}`).digest('hex')};
 const variant={id,name,family:'Local models',quant:'STRATA',label:`${name} · STRATA`,params:'',blurb:'Local model file. Engine compatibility is checked when loading.',role:'option',tier:'local',ramClass:{minGb:gb+2,maxGb:gb+6,label:'From the file size'},diskGb:gb,downloadGb:0,contextMax:32768,layerCount:1,experts:0,kvKbPerToken:0,hasDraft:false,kvModes:['INT8','FP16'],tags:['local'],source:{repo:'local',file:basename(file),bytes:stat.size},local};
 return {variant,files:[basename(file)],warnings:['Memory is estimated from the file size; engine support and actual allocation are checked when loading.']};
}
export function createLocalModels(dataDir){
 mkdirSync(dataDir,{recursive:true});const file=join(dataDir,'local-models.json');let records=[];
 try{const saved=JSON.parse(readFileSync(file,'utf8'));if(Array.isArray(saved.models))records=saved.models.filter(v=>v?.id?.startsWith('local-')&&v.local?.files?.length&&isAbsolute(v.local.path));}catch{}
 const persist=next=>{const temp=file+'.tmp';writeFileSync(temp,JSON.stringify({schema:1,models:next},null,2));renameSync(temp,file);records=next;};
 return {list:()=>structuredClone(records),add:preview=>{const v=preview.variant;const previous=records.find(row=>row.id===v.id);persist([...records.filter(row=>row.id!==v.id),{...v,importedAt:previous?.importedAt??new Date().toISOString()}]);return v;},remove:id=>persist(records.filter(v=>v.id!==id)),ready:v=>v.local.files.every(f=>{try{const s=statSync(f.path);return s.isFile()&&s.size===f.bytes&&s.mtimeMs===f.mtimeMs&&s.ctimeMs===f.ctimeMs;}catch{return false;}})};
}
