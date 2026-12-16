import {createHash} from 'node:crypto';
import {createReadStream} from 'node:fs';
import {isAbsolute} from 'node:path';
import {admitSteering} from './activation-steering.mjs';

// Reviewed native reports only. Never accept reports from GUI, presets or run JSON.
// rc-auto-kl/measured.json contains synthetic_identity observations, not product data.
const nativeReports = Object.freeze([]);
const grid = [0.03125,0.0625,0.125,0.25,0.5,0.75,1];
const digest = v => typeof v === 'string' && /^[a-f0-9]{64}$/.test(v);
const pass = n => Number.isFinite(n) && n > 0 && n <= 0.015;
function observed(row, ids, vocab) {
  if (!Array.isArray(ids) || !ids.length || !ids.every(n=>Number.isSafeInteger(n)&&n>=0&&n<vocab) ||
      row?.vocab!==vocab || !Array.isArray(row.per_token) || row.per_token.length!==ids.length ||
      !row.per_token.every(n=>Number.isFinite(n)&&n>=0)) return false;
  const mean=row.per_token.reduce((a,b)=>a+b,0)/ids.length;
  return Number.isFinite(mean) && Number.isFinite(row.mean) && Math.abs(row.mean-mean)<=1e-12 && pass(mean)===pass(row.mean);
}
export function verifiedScale(report, expected) {
  const k=report?.key, e=report?.evidence;
  if (!k || k.source!=='native' || !['text','code'].includes(k.mode) || !Number.isSafeInteger(k.vocab) || k.vocab<2 ||
      !/^\d+:\d+$/.test(k.layer) || !['model','vector','engine','fit_input','validation_input'].every(f=>digest(k[f])) ||
      k.fit_input===k.validation_input || !['model','vector','engine','mode','layer','vocab','fit_input','validation_input'].every(f=>expected[f]===k[f]) ||
      report.status!=='native_pass' || e?.model_kind!=='native' || e.metric!=='full_vocab_mean_kl' ||
      JSON.stringify(e.train)===JSON.stringify(e.valid) || !Array.isArray(e.grid) || e.grid.length!==grid.length) return 0;
  let best=0;
  for (const [i,row] of e.grid.entries()) {
    if (row?.alpha!==grid[i] || !observed(row,e.train,k.vocab)) return 0;
    if (pass(row.mean)) best=row.alpha;
  }
  // One holdout check, never back off to a smaller candidate on failure.
  return best && [e.candidate,e.alpha,report.alpha,report.product_alpha].every(n=>n===best) &&
    observed(e.validation,e.valid,k.vocab) && pass(e.validation.mean) && report.validation===e.validation.mean ? best : 0;
}
async function sha(path) {
  if (!isAbsolute(path) || /^[\\/]{2}/.test(path)) throw Error('Not a local file');
  const h=createHash('sha256');
  for await (const chunk of createReadStream(path)) h.update(chunk);
  return h.digest('hex');
}
export function manual(cfg) {
  return Object.hasOwn(cfg,'activation_steering') || !!cfg.refusal_direction_removal || !!cfg.refusal_projection ||
    [cfg.args,cfg.user_args].some(a=>Array.isArray(a)&&a.some(x=>/^--(?:control-vector|cvec)(?:-|=|$)/.test(x)));
}
export async function resolveAuto(cfg,ctx,effective) {
  if (manual(cfg)) return {mode:'manual',note:null};
  const off=(mode,why)=>({mode,note:`Auto steering ${mode??''} OFF: ${why}`});
  try {
    const result=await effective();
    const mode=result?.steering_mode;
    if (!result?.applied) return {mode:null,note:null};
    if (result.ok!==true || result.applied!==true || result.state!=='fresh' || !result.steering_model || !['text','code'].includes(mode))
      return off(null,'no verified preset mode');
    const rows=nativeReports.filter(r=>r.modelName===cfg.model_name && r.key.mode===mode);
    if (rows.length!==1) return off(mode,'no matching native full-vocabulary KL calibration');
    const r=rows[0], args=cfg.args??[], files=args.flatMap((x,i)=>['--model','--native'].includes(x)?[args[i+1]]:[]);
    if (files.length!==1 || !/\.gguf$/i.test(files[0]) || /-\d+-of-\d+\.gguf$/i.test(files[0])) return off(mode,'model identity unavailable');
    const expected={...r.pins,mode,model:await sha(files[0]),engine:await sha(ctx.exe),vector:await sha(r.path),layer:`${r.start}:${r.end}`};
    const scale=verifiedScale(r,expected);
    if (!scale) return off(mode,'calibration rejected');
    const value={enabled:true,mode:'project',path:r.path,start:r.start,end:r.end,scale};
    if (admitSteering({...cfg,activation_steering:value},ctx)!==expected.vector) return off(mode,'vector mismatch');
    return {mode,value,note:`Auto steering ${mode}: ${scale}`};
  } catch { return off(null,'preset or calibration unavailable'); }
}
