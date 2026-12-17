import {openSync,closeSync,fstatSync,readSync,statSync} from 'node:fs';
import {randomUUID} from 'node:crypto';
import {join} from 'node:path';
import {prepareQ36Launch,observeQ36Runtime} from './q36-run-contract.mjs';
import {pushEngineLogChunk} from './q36-startup-events.mjs';
import {USER_KEY} from './native-user-args.mjs';

// Only the transient launch copy gets normalized. The saved model settings remain editable.
export function projectQ36Launch(cfg,policy,privacyRequired) {
  const {kvCapability,memoryCapability}=policy;
  const binarySha256=memoryCapability?.binarySha256 ?? kvCapability?.binarySha256 ?? null;
  const prepared=prepareQ36Launch({args:cfg.args??[],userArgs:cfg[USER_KEY]??[],privacyRequired,
    binarySha256,kvCapability,memoryCapability,requested:{memoryMode:cfg.q36_memory,
      cacheTypeK:cfg.cache_type_k,cacheTypeV:cfg.cache_type_v,spin8Mode:cfg.spin8_mode,
      context:cfg.max_context??undefined,mtp:cfg.mtp===false?0:undefined,parallel:cfg.parallel??undefined}});
  if(!prepared.ok)throw Object.assign(new Error(prepared.error.message),{code:prepared.error.code});
  cfg.arch=policy.runtimeArch;
  cfg.args=prepared.argv;
  cfg.q36_run=prepared.contract;
  // Generic Control cannot represent FP32. Its negotiated value lives in argv and the contract.
  for(const key of ['cache_type_k','cache_type_v'])if(cfg[key]==='f32')delete cfg[key];
}

export function bindQ36Launch(cfg,id,work) {
  cfg.log=join(work,`${id}.engine.log`);
  cfg.q36_run={...cfg.q36_run,runId:id,generation:randomUUID(),
    observed:{status:'unobserved',generation:null,processId:null,prefill:null}};
}

export function followQ36(cfg,instance,job,emit,interval) {
  instance.q36Run=structuredClone(cfg.q36_run);
  let current={launchGeneration:cfg.q36_run.generation};
  return watchQ36EngineLog(cfg.log,chunk=>{
    const previous=current;
    current=pushEngineLogChunk(previous,chunk);
    instance.q36Startup=current.startup;
    instance.q36Detail=current.detail;
    instance.q36LastCompletedDetail=current.lastCompletedDetail;
    if(previous.child?.generation!==current.child?.generation){
      instance.q36Run={...instance.q36Run,effective:{...instance.q36Run.planned},observed:{status:'unobserved'}};
      instance.context=instance.q36Run.planned.context??null;
      instance.parallel=instance.q36Run.planned.parallel??null;
    }
    instance.q36Run=observeQ36Runtime(instance.q36Run,current);
    if(instance.q36Run.observed?.context!=null)instance.context=instance.q36Run.observed.context;
    if(instance.q36Run.observed?.parallel!=null)instance.parallel=instance.q36Run.observed.parallel;
    if(!current.moved)return;
    if(current.phase&&instance.status==='loading')instance.phase=current.phase;
    if(current.sentence&&job.state==='running')job.summary=current.sentence;
    emit();
  },Number.isFinite(interval)&&interval>=20?interval:200);
}

function watchQ36EngineLog(logPath, onChunk, pollMs) {
  if (typeof logPath !== 'string' || !logPath) return () => {};
  let offset = 0;
  try { offset = statSync(logPath).size; } catch { offset = 0; }
  let stopped = false;
  const tick = () => {
    if (stopped) return;
    let fd;
    try { fd = openSync(logPath, 'r'); } catch { return; }
    try {
      const size = fstatSync(fd).size;
      if (size < offset) offset = 0;
      if (size <= offset) return;
      const len = Math.min(size - offset, 1 << 20);
      const buf = Buffer.alloc(len);
      const n = readSync(fd, buf, 0, len, offset);
      if (n <= 0) return;
      offset += n;
      onChunk(buf.subarray(0, n).toString('utf8'));
    } catch { /* a start is not failed because the engine log could not be read this tick */ }
    finally { try { closeSync(fd); } catch { /* already closed */ } }
  };
  const timer = setInterval(tick, pollMs);
  timer.unref?.();
  const stop = () => { stopped = true; clearInterval(timer); };
  stop.flush = tick;
  return stop;
}
