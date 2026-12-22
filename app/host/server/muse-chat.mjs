import { spawn } from 'node:child_process';
import { dirname, join } from 'node:path';
import { createInterface } from 'node:readline';
import { modelArgs, placementArgs, busy, dsv41, workerEnv } from './muse-bench.mjs';

let current;
let failed;
export const status = () => current?.info ?? failed ?? null;
export const active = () => !!current;

export function stop() {
  failed = null;
  const job = current;
  if (!job || job.info.phase === 'stopping') return;
  job.info.phase = 'stopping';
  clearInterval(job.timer);
  job.child.stdin.end();
  job.pending?.reject(Error('Muse stopped'));
  job.pending = null;
  job.force = setTimeout(() => job.child.kill(), 15000);
  job.force.unref();
}

export function start(key, {local, chosen, qsa, ctx}, launch = spawn) {
  if (current || busy()) throw Error('Muse unavailable');
  const contextMax = Number.isSafeInteger(ctx) && ctx >= 1024 && ctx <= 1048576
    ? ctx : (Number.isSafeInteger(Number(local?.STRATA_MUSE_CTX)) && Number(local.STRATA_MUSE_CTX) >= 1024 ? Number(local.STRATA_MUSE_CTX) : 8224);
  const args = ['-I','-B',join(dirname(local.STRATA_MUSE_SCRIPT),'muse_chat.py'),'serve',
    ...(key === dsv41 ? ['--engine',local.STRATA_MUSE_ENGINE] : []),
    ...modelArgs(key, local, qsa), ...placementArgs(local, chosen, key)];
  const child = launch(local.STRATA_MUSE_PYTHON,args,{env:workerEnv(key,local),windowsHide:true});
  const detail = (key.includes('-julietta') ? ' · Julietta 4/4' : '') + (key.endsWith('-draft') ? ' · Julietta draft' : '');
  const model = key === dsv41 ? 'DeepSeek V4.1 Flash · 1214' : key.startsWith('moe4-q8_0') ? 'Muse-Glimmer 1.5 30B · MoE-4 Q8_0 · isichan-ai' + detail
    : 'Muse-Glimmer 30B · ' + key;
  const info = {key,cards:chosen,phase:'loading',turns:0,ctx:contextMax};
  const job = current = {child,info,model,ctx:contextMax};
  failed = null;
  function fail() {
    if (current !== job || info.phase === 'stopping') return;
    stop();
    failed = {key,cards:chosen,phase:'error',turns:0};
  }
  child.stderr.resume();
  child.stdin.on('error',fail);
  child.on('error',fail);
  child.once('close',()=>{
    fail();
    clearTimeout(job.force);
    clearInterval(job.timer);
    if (current === job) current = null;
  });
  const started = Date.now();
  job.timer = setInterval(()=>{
    if (info.phase === 'loading' && Date.now()-started > 900000) fail();
    if (info.phase === 'ready' && !job.polling) {
      job.polling = true;
      child.stdin.write('{"action":"status"}\n');
    }
  },2500);
  createInterface({input:child.stdout}).on('line',line=>{
    if (current !== job || info.phase === 'stopping') return;
    try {
      const frame = JSON.parse(line);
      if (frame.type === 'ready' || frame.type === 'status') {
        if (!Number.isSafeInteger(frame.pid) || (info.pid && frame.pid !== info.pid) ||
            frame.cards.length !== chosen.length || chosen.some((c,i)=>c.bus !== frame.cards[i].bus)) return fail();
        info.cards = chosen.map((c,i)=>({...frame.cards[i],...c}));
        info.pid = frame.pid;
        if (frame.type === 'ready') info.phase = 'ready';
        job.polling = false;
      } else if (job.pending) {
        if (frame.type === 'delta') return job.pending.send(frame);
        if (frame.type === 'done') {
          info.turns = frame.turns;
          info.last = frame;
          job.pending.send({...frame,contextMax:job.ctx,contextTokens:frame.tokensIn+frame.tokensOut,
            promptTps:frame.prefillTps,usageSource:'reported'});
          job.pending.resolve();
        } else job.pending.reject(Error(frame.message || 'Muse error'));
        job.pending = null;
        info.phase = 'ready';
      }
    } catch { fail(); }
  });
}

export async function chat(pid,messages,send,signal) {
  const job = current;
  if (!job || job.info.pid !== pid || job.info.phase !== 'ready' || signal.aborted)
    throw Error('Museの常駐状態を確認してください。');
  job.info.phase = 'generating';
  const abort = ()=>{ if (current === job && job.pending) stop(); };
  signal.addEventListener('abort',abort,{once:true});
  try {
    send({type:'start',model:job.model,contextMax:job.ctx,demo:false});
    await new Promise((resolve,reject)=>{
      job.pending = {send,resolve,reject};
      job.child.stdin.write(JSON.stringify({messages})+'\n');
    });
  } finally {
    signal.removeEventListener('abort',abort);
    if (job.info.phase === 'generating') job.info.phase = 'ready';
  }
}
