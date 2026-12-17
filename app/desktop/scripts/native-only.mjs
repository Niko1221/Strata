import {readFileSync,lstatSync} from 'node:fs';
import {join,relative} from 'node:path';
import {files,sha256} from '../../host/scripts/release-integrity.mjs';
import {checkLane} from './windows-engine.mjs';

export function nativeProfile(args,env=process.env){
  if(![undefined,'0','1'].includes(env.STRATA_NATIVE_ONLY))throw Error('Invalid STRATA_NATIVE_ONLY');
  const enabled=args.includes('--native-only')||env.STRATA_NATIVE_ONLY==='1';
  if(enabled&&(args.includes('--legacy-composite')||env.STRATA_NATIVE_ONLY==='0'||
    Object.keys(env).some(k=>/^STRATA_(?:PRISM|LLAMA|GGML|LOCAL_BACKEND|Q38_(?:DENSE|PREVIEW)_COMPONENT|PREVIEW_COMPONENT)/i.test(k)&&env[k])))
    throw Error('Conflicting native-only runtime selection');
  return enabled;
}
const forbidden=/ggml|llama(?:[._-]?cpp|[._-]?server|[._-]?cli|\.dll)|libllama|local-backends|prismml|turboquant|fetchcontent|externalproject|https?:\/\//i;
export function auditNative(folder,m,record,pin){
  if(lstatSync(folder).isSymbolicLink())throw Error('Linked native-only root');
  const payload=files(folder,()=>false);
  for(const file of payload){
    const name=relative(folder,file).replaceAll('\\','/');
    if(forbidden.test(name)||!(/^(?:engine-component\.json|native-build\.json|strata(?:-[\w-]+)?\.exe|(?:msvcp140(?:_atomic_wait)?|vcruntime140(?:_1)?)\.dll|(?:cudart|cublas(?:lt)?)64_13\.dll)$/i.test(name)||
      /^(?:(?:notices|licenses)\/[\w.-]+\.(?:md|txt|json)|(?:license|notice|copying)s?(?:\.(?:md|txt|json))?)$/i.test(name)))
      throw Error('Unexpected native-only payload: '+name);
    if(/\.(exe|dll)$/i.test(name)){
      const data=readFileSync(file);
      if(data.toString('ascii',0,2)!=='MZ'||forbiddenBinary(data))throw Error('Unsupported or GGML/llama binary: '+name);
    }
  }
  const {recipe}=record;
  if(forbidden.test(JSON.stringify([recipe,m.features,m.dependencies,m.runtime,m.download]))||
     recipe?.externalDependencies!==false||recipe?.autoAcquire!==false||recipe?.nativeOnly!==true)
    throw Error('Missing native-only recipe or external/acquired dependency');
  checkLane(m,recipe,'cuda13');
  // A reviewed out-of-band digest binds the entire manifest, including native-build.json.
  const proof=record.linkProvenance;
  if(!/^[a-f0-9]{64}$/.test(pin??'')||pin!==sha256(join(folder,'engine-component.json'))||
     !m.files.some(f=>f.path==='native-build.json'&&f.sha256===sha256(join(folder,f.path)))||
     proof?.complete!==true||proof.ggml!==false||proof.llamaCpp!==false||
     !Array.isArray(proof.inputs)||!proof.inputs.length||forbidden.test(JSON.stringify(proof.inputs))||
     proof.inputs.some(x=>!x?.name||!/^[a-f0-9]{64}$/.test(x.sha256)))
    throw Error('Reviewed native-only manifest and static link provenance required');
}
function forbiddenBinary(data){
  // Reject import names and common delayed-load strings; not evidence of static absence.
  const pattern=/ggml(?:[._-]|\x00)|llama(?:[._-]?cpp|[._-]?server|\.dll|_backend|_model_load)|libllama/i;
  for(let i=0;i<data.length;i+=1048576){
    const chunk=data.subarray(i,i+1048576+64);
    if(pattern.test(chunk.toString('latin1'))||pattern.test(chunk.toString('utf16le'))||pattern.test(chunk.subarray(1).toString('utf16le')))return true;
  }
  return false;
}
