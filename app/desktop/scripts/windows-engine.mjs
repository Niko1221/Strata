import {execFileSync,spawnSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {dirname,join,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

const self=fileURLToPath(import.meta.url);
const legacy='strata-q4-lite.exe';
export function aliases(m,recipe){
  // Byte equality alone doesn't prove argv[0] or model semantics.
  const old=m.files.find(f=>f.path===legacy);
  const main=m.files.find(f=>f.path===m.entrypoint);
  if(m.entrypoint!=='strata.exe'||m.shape!=='q4_lite'||m.backend!=='cuda'||
     !['strata_on_main','strata_q4s_tier'].every(x=>m.features?.includes(x))||
     recipe?.compatibleAliases?.[legacy]!==m.entrypoint||!main||
     (old&&old.sha256!==main.sha256))return {};
  return {[legacy]:m.entrypoint};
}
export function checkLane(m,recipe,lane){
  const toolkit='13.5';
  const archs=String(recipe?.cudaArchs).split(';').map(x=>'sm_'+x);
  if(lane!=='cuda13'||m.platform!=='windows-x86_64'||m.backend!=='cuda'||
     m.variant!==lane||recipe?.cudaToolkit!==toolkit||!Array.isArray(m.archs)||
     !m.archs.length||m.archs.length!==archs.length||new Set(m.archs).size!==archs.length||
     !m.archs.every(x=>archs.includes(x))||
     !archs.every(x=>/^sm_\d{2,3}$/.test(x)&&Number(x.slice(3))>=75)||
     !/^strata(?:-[\w-]+)?\.exe$/.test(m.entrypoint))throw Error('Invalid CUDA lane: '+lane);
  const paths=m.files.map(f=>f.path.toLowerCase());
  if(new Set(paths).size!==paths.length||paths.some(x=>x.includes(':')||x.includes('\\')||x.startsWith('local-backends/')))
    throw Error('Ambiguous or composite native component');
  const dlls=paths.filter(x=>/^(cudart|cublas(?:lt)?)64_\d+\.dll$/.test(x));
  const major=lane.slice(4);
  if(!dlls.includes(`cudart64_${major}.dll`)||paths.some(x=>/\/(?:cudart|cublas(?:lt)?)64_\d+\.dll$/.test(x))||dlls.some(x=>!x.endsWith(`_${major}.dll`)))throw Error('Missing or mixed CUDA DLLs');
}
export function selectGPU(rows,uuid){
  const matches=rows.trim().split(/\r?\n/).map(line=>line.split(',').map(x=>x.trim())).filter(([id])=>!uuid||id===uuid);
  if(matches.length!==1)throw Error('Select one GPU with STRATA_GPU_UUID');
  const [id,cc,driver]=matches[0];
  if(!/^GPU-[\da-f-]+$/i.test(id)||!/^\d{1,2}\.\d$/.test(cc)||!/^\d+\.\d+$/.test(driver))throw Error('Invalid GPU probe');
  const sm=cc.replace('.','');
  if(sm==='70')throw Error('Windows V100/sm_70: use a separate external OSS runtime');
  if(Number(sm)<75)throw Error('Unsupported GPU');
  return {id,arch:'sm_'+sm,lane:'cuda13',driver};
}
export function program(m,gpu,name){
  const min=m.min_driver?.nvidia;
  if(gpu.lane!=='cuda13'||!m.archs.includes(gpu.arch)||m.variant!==gpu.lane||!/^\d+\.\d+$/.test(min)||
     gpu.driver.localeCompare(min,'en',{numeric:true})<0)throw Error('Unsupported architecture or driver');
  if(name===m.entrypoint||m.aliases?.[name]===m.entrypoint)return m.entrypoint;
  if(name===legacy&&m.shape==='q4_lite'&&m.files.some(f=>f.path===legacy))return legacy;
  throw Error('Incompatible engine name');
}
if(process.argv[1]&&resolve(process.argv[1])===self){
  const {verifyEngine,sha256}=await import('./release-integrity.mjs');
  const root=dirname(self),json=path=>JSON.parse(readFileSync(path,'utf8'));
  const index=json(join(root,'STAGED.json'));
  if(index.cudaToolkit!=='13.5'||Object.keys(index.components).join()!=='cuda13')throw Error('Expected CUDA 13.5 only');
  const rows=execFileSync(join(process.env.SystemRoot,'System32','nvidia-smi.exe'),
    ['--query-gpu=uuid,compute_cap,driver_version','--format=csv,noheader'],{encoding:'utf8',timeout:10000});
  const mask=process.env.CUDA_VISIBLE_DEVICES;
  if(mask!==undefined&&(!mask||(process.env.STRATA_GPU_UUID&&process.env.STRATA_GPU_UUID!==mask)))throw Error('Conflicting or hidden GPU');
  const gpu=selectGPU(rows,process.env.STRATA_GPU_UUID||mask);
  const dir=join(root,gpu.lane);
  if(sha256(join(dir,'engine-component.json'))!==index.components[gpu.lane])throw Error('Component changed');
  const m=verifyEngine(dir,index.version,index.id);
  checkLane(m,json(join(dir,'native-build.json')).recipe,gpu.lane);
  const args=process.argv.slice(2);
  const name=args[0]==='--program'?(args.shift(),args.shift()):m.entrypoint;
  const exe=program(m,gpu,name);
  const child=spawnSync(join(dir,exe),args,{stdio:'inherit',env:{...process.env,
    ...(index.profile==='native-only'?{STRATA_NATIVE_ONLY:'1',STRATA_NO_ACQUIRE:'1'}:{}),CUDA_VISIBLE_DEVICES:gpu.id,
    PATH:[dir,join(process.env.SystemRoot,'System32'),process.env.SystemRoot].join(';')}});
  if(child.error)throw child.error;
  process.exitCode=child.status??1;
}
