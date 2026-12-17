import { openSync, closeSync, fstatSync, readSync, realpathSync, lstatSync } from 'node:fs';
import { isAbsolute, resolve } from 'node:path';
import { createHash } from 'node:crypto';
import { projectionModelReason, probeRefusalProjection } from './refusal-projection.mjs';

export const steeringDefault = Object.freeze({enabled:false,path:'',mode:'project',scale:1,start:1,end:1});
const fail = message => { throw new Error(`Activation steering: ${message}`); };
export function validateSteering(v) {
  if (!v || typeof v !== 'object' || Array.isArray(v) || Object.keys(v).some(k => !Object.hasOwn(steeringDefault,k)) ||
      typeof v.enabled !== 'boolean' || typeof v.path !== 'string' || v.path.length > 4096 || /[\x00-\x1f\x7f,]/.test(v.path) ||
      !['project','add'].includes(v.mode) || !Number.isFinite(v.scale) || !Number.isFinite(Math.fround(v.scale)) || Math.fround(v.scale) === 0 ||
      !Number.isSafeInteger(v.start) || !Number.isSafeInteger(v.end) || v.start < 1 || v.end < v.start || v.end > 262144) fail('invalid settings, scale or layer range.');
  if (v.enabled && (!isAbsolute(v.path) || !/\.gguf$/i.test(v.path) || /^[\\/]{2}/.test(v.path) || v.path.replace(/^[a-z]:/i,'').includes(':') || (process.platform==='win32' && !/^[a-z]:[\\/]/i.test(v.path)))) fail('choose an absolute local GGUF file.');
  return {...v};
}

// Only accept bounded, scalar-metadata GGUFs with distinct, aligned F32 rows.
function parseVector(b,v,width,last) {
  let pos=0;
  function check(ok) { if (!ok) fail('invalid or incompatible GGUF control vector.'); }
  function take(n) { check(Number.isSafeInteger(n) && n>=0 && pos+n<=b.length); pos+=n; return pos-n; }
  const u32=()=>b.readUInt32LE(take(4)), u64=()=>Number(b.readBigUInt64LE(take(8)));
  function str(){const n=u64();check(n<=4096);return b.toString('utf8',take(n),pos);}
  check(u32()===0x46554747 && [2,3].includes(u32()));
  const count=u64(), keys=u64(), meta=new Map();
  check(count>=1 && count<=last && keys<=256);
  for(let i=0;i<keys;i++) {
    const k=str(), t=u32(); check(!meta.has(k));
    if(t===8)meta.set(k,str());
    else if(t===4 || t===5)meta.set(k,u32());
    else {take([1,1,2,2,4,4,4,1,null,null,8,8,8][t]??-1);meta.set(k,null);}
  }
  check(meta.get('general.architecture')==='controlvector');
  const align=meta.has('general.alignment')?meta.get('general.alignment'):32;
  check(align>=8 && align<=4096 && !(align&(align-1)));
  const rows=new Map();
  for(let i=0;i<count;i++) {
    const layer=Number(/^direction\.([1-9]\d*)$/.exec(str())?.[1]);
    check(layer<=last && !rows.has(layer) && u32()===1 && u64()===width && u32()===0);
    rows.set(layer,u64());
  }
  const base=Math.ceil(pos/align)*align;
  let previous=0;
  for(const offset of [...rows.values()].sort((a,b)=>a-b)) {
    check(offset>=previous && offset%align===0 && base+offset+width*4<=b.length);
    previous=offset+width*4;
    let norm=0;
    for(let j=0;j<width;j++) {const x=b.readFloatLE(base+offset+j*4); norm+=x*x;}
    check(norm>0 && Number.isFinite(Math.fround(norm)) && Number.isFinite(Math.fround(Math.sqrt(norm)*v.scale)));
  }
  for(let i=v.start;i<=v.end;i++)check(rows.has(i));
}
function vectorDigest(v,width,last) {
  const path=resolve(v.path);
  if(!lstatSync(path).isFile() || realpathSync(path)!==path)fail('expected a regular local GGUF, not a link.');
  const fd=openSync(path,'r');
  try {
    const info=fstatSync(fd);
    if(!info.isFile() || info.size<24 || info.size>8*1024*1024)fail('invalid GGUF size.');
    const b=Buffer.alloc(info.size);
    if(readSync(fd,b,0,b.length,0)!==b.length)fail('truncated GGUF.');
    parseVector(b,v,width,last);
    return createHash('sha256').update(b).digest('hex');
  } finally {closeSync(fd);}
}
export const steeringArgs=v=>['--control-vector-scaled',`${resolve(v.path)}:${v.scale}`,'--control-vector-layer-range',String(v.start),String(v.end),'--cvec-mode',v.mode,'--cvec-dir','per-layer'];
import { spawnSync } from 'node:child_process';
import { dirname } from 'node:path';
import { denseRunConfig } from './q38-dense-contract.mjs';
import { q36FileSha256 } from './q36-run-contract.mjs';

// Dense reports geometry in --inspect; its --help does NOT promise the legacy request switch.
export function probeDenseSteering(exe,cfg,{run=spawnSync,hash=q36FileSha256}={}) {
  try {
    const before=hash(exe);
    if(!before)return null;
    const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>['PATH','SYSTEMROOT','WINDIR','LD_LIBRARY_PATH','CUDA_PATH'].includes(k.toUpperCase())));
    function query(args) {
      const out=run(exe,args,{env,cwd:dirname(exe),windowsHide:true,timeout:5000,maxBuffer:65536,encoding:'utf8'});
      return out.status===0 && !out.error ? `${out.stdout??''}\n${out.stderr??''}` : '';
    }
    const help=query(['--help']);
    if(!/^strata-q38 own-native CUDA\s/m.test(help) || !/--control-vector-scaled FILE:SCALE --control-vector-layer-range START END \(1-based inclusive, default: all trunk layers\) --cvec-mode project\|add --cvec-dir per-layer(?:\s|$)/.test(help) || !help.includes('--inspect') || !help.includes('--serve'))return null;
    const {args}=denseRunConfig(cfg), model=args[args.indexOf('--model')+1];
    if(!/\.gguf$/i.test(model)||/^[\\/]{2}/.test(model)||!lstatSync(model).isFile()||realpathSync(model)!==resolve(model))return null;
    const info=query(['--model',model,'--inspect']);
    const match=/^GGUF own-native qwen35 dense profile=(q38-9b|q38-27b) layers=(\d+) tensors=\d+ hidden=(\d+) .* nextn=[01] /m.exec(info);
    if(!match || hash(exe)!==before)return null;
    const [maxLayer,width]=match[1]==='q38-9b'?[32,4096]:[64,5120];
    return +match[2]===maxLayer && +match[3]===width ? {maxLayer,width} : null;
  } catch {return null;}
}
// A new engine paired with old Control would otherwise fail after the current model was stopped.
export function denseAdapterAccepts(control,cfg) {
  if(!control?.python || !control.dir)return false;
  const script=`import sys,json
sys.path.insert(0,sys.argv[1])
from strata_control.qwen38_dense import arguments
cfg=json.load(sys.stdin)
if arguments(cfg)[-9:] != cfg['args'][-9:]: sys.exit(1)`;
  try {
    const run=denseRunConfig(cfg);
    const v=cfg.activation_steering?.enabled?cfg.activation_steering:{...steeringDefault,enabled:true,path:run.args[run.args.indexOf('--model')+1]};
    const args=[...run.args,...steeringArgs(v)];
    const input=JSON.stringify({arch:cfg.arch,native_runner:cfg.native_runner,backend:cfg.backend,activation_steering:v,args,args_written:args});
    const result=spawnSync(control.python,['-I','-B','-c',script,control.dir],{cwd:control.dir,input,timeout:3000,maxBuffer:65536,windowsHide:true});
    return !result.error && result.status===0;
  } catch {return false;}
}
export function steeringView(cfg,{policy,family,exe,probe=probeRefusalProjection,denseProbe=probeDenseSteering,adapter}) {
  const dense=policy.id==='q38dense' && cfg.arch==='qwen38_dense';
  let reason=dense?null:projectionModelReason(cfg,{policy,family,backend:cfg.backend});
  if(dense && (cfg.backend!=='cuda'||cfg.native_runner!=='qwen38_dense'))reason='Dense steering requires the managed CUDA runner.';
  if(!reason && (cfg.refusal_direction_removal || cfg.refusal_projection || [cfg.args,cfg.user_args].some(list=>Array.isArray(list)&&list.some(a=>/^--(?:control-vector|cvec)(?:-|=|$)/.test(a))))) reason='Turn off the preset and remove manual control-vector arguments first.';
  if(!reason && (!exe || (cfg.exe && cfg.exe!=='component:strata-engine' && cfg.exe!==exe) || (!dense && !probe(exe)?.project)))reason='The selected engine has not verified control-vector support.';
  const shape=reason?null:dense?denseProbe(exe,cfg):{maxLayer:47,width:2560};
  if(!shape && !reason)reason='Dense CLI or GGUF geometry is not verified.';
  if(dense && shape && adapter && !denseAdapterAccepts(adapter,cfg))reason='Installed Dense Control cannot pass the steering arguments to this engine.';
  return {supported:!reason,reason,...shape};
}
export function admitSteering(cfg,ctx) {
  if(cfg.activation_steering===undefined)return;
  const v=validateSteering(cfg.activation_steering);
  if(!v.enabled)return;
  const view=steeringView(cfg,ctx);
  if(!view.supported)fail(view.reason);
  if(v.end>view.maxLayer)fail('layer range exceeds the trunk.');
  return vectorDigest(v,view.width,view.maxLayer);
}
