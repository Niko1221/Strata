import test from 'node:test';
import assert from 'node:assert/strict';
import {existsSync,mkdirSync,mkdtempSync,writeFileSync,readFileSync,rmSync} from 'node:fs';
import {join,resolve} from 'node:path';
import {tmpdir} from 'node:os';
import {spawnSync} from 'node:child_process';
import {aliases,checkLane,program,selectGPU} from './windows-engine.mjs';
import {nativeSources,verifyEngine,sha256} from '../../host/scripts/release-integrity.mjs';
const old='strata-q4-lite.exe',main='strata.exe';
function fixture(volta){
 const lane=volta?'cuda12':'cuda13';
 const recipe={cudaArchs:volta?'70':'120;130',cudaToolkit:volta?'12.8':'13.5',compatibleAliases:{[old]:main}};
 const m={id:'strata-q4-lite',shape:'q4_lite',variant:lane,platform:'windows-x86_64',backend:'cuda',entrypoint:main,
   features:['strata_on_main','strata_q4s_tier'],min_driver:{nvidia:'600.00'},archs:volta?['sm_70']:['sm_120','sm_130'],
   files:[main,old,'native-build.json',`cudart64_${lane.slice(4)}.dll`].map(path=>({path,sha256:'same'}))};
 return {m,recipe,lane};
}
test('no alias across bytes, geometry or CLI contracts',()=>{
 const {m,recipe}=fixture(false);
 assert.equal(aliases(m,recipe)[old],main);
 for(const other of [{shape:'q4_mid'},{features:[]},{backend:'hip'}])assert.deepEqual(aliases({...m,...other},recipe),{});
 assert.deepEqual(aliases(m,{}),{});
 m.files[1].sha256='different';assert.deepEqual(aliases(m,recipe),{});
});
test('exact GPU selection; no fallback on mixed, missing, old driver or unsupported GPU',()=>{
 const rows='GPU-a, 7.0, 600.01\nGPU-b, 13.0, 601.01';
 assert.throws(()=>selectGPU(rows));assert.throws(()=>selectGPU(rows,'GPU-c'));
 assert.throws(()=>selectGPU(rows,'GPU-a'),/external OSS/);
 const v100=fixture(true);
 assert.throws(()=>checkLane(v100.m,v100.recipe,v100.lane));
 {
  const {m,recipe,lane}=fixture(false),gpu=selectGPU(rows,'GPU-b');
  assert.throws(()=>program(m,selectGPU('GPU-a, 7.5, 601.01'),main));
  assert.equal(program({...m,archs:['sm_75']},selectGPU('GPU-a, 7.5, 601.01'),main),main);
  checkLane(m,recipe,lane);assert.equal(gpu.lane,lane);
  assert.equal(program({...m,aliases:aliases(m,recipe)},gpu,old),main);
  assert.equal(program(m,gpu,old),old);
  assert.throws(()=>program({...m,files:[]},gpu,old));
  for(const other of [{arch:'sm_90'},{driver:'599.99'}])assert.throws(()=>program(m,{...gpu,...other},main));
  assert.throws(()=>checkLane(m,{...recipe,cudaToolkit:'13.3'},lane));
  assert.throws(()=>checkLane({...m,files:[]},recipe,lane));
  assert.throws(()=>checkLane({...m,files:[...m.files,{path:'cublas64_12.dll'}]},recipe,lane));
 }
});
test('default CUDA 13.5 stage rejects V100 component, verifies sources, detects altered payloads',t=>{
 const root=resolve(import.meta.dirname,'../../..'),engine=join(root,'engine');
 const version=/project\(strata VERSION ([\d.]+)/.exec(readFileSync(join(engine,'CMakeLists.txt'),'utf8'))[1];
 const tmp=mkdtempSync(join(tmpdir(),'strata-modern-'));t.after(()=>rmSync(tmp,{recursive:true,force:true}));
 const sources=nativeSources(engine),out=join(tmp,'out');
 for(const volta of [true,false]){
  const {m,recipe,lane}=fixture(volta),dir=join(tmp,lane);mkdirSync(dir);
  m.version=version;
  for(const f of m.files){
   const data=f.path==='native-build.json'?JSON.stringify({version,entrypoint:main,recipe,sources,sha256:sha256(join(dir,main))}):lane;
   writeFileSync(join(dir,f.path),data);f.bytes=Buffer.byteLength(data);f.sha256=sha256(join(dir,f.path));
  }
  writeFileSync(join(dir,'engine-component.json'),JSON.stringify(m));
 }
 const stage=(lane,...extra)=>spawnSync(process.execPath,[join(import.meta.dirname,'stage-engine-components.mjs'),out,'--native-component',join(tmp,lane),...extra],{encoding:'utf8'});
 assert.match(stage('cuda13','--v100-component',join(tmp,'cuda12')).stderr,/external OSS/);
 assert.match(stage('cuda12').stderr,/Invalid CUDA lane/);
 assert.equal(existsSync(out),false);
 const run=stage('cuda13');
 assert.equal(run.status,0,run.stderr);
 const report=JSON.parse(readFileSync(join(out,'STAGED.json'),'utf8'));
 assert.deepEqual(Object.keys(report.components),['cuda13']);
 assert.equal(report.cudaToolkit,'13.5');assert.equal(existsSync(join(out,'cuda12')),false);
 {
  const lane='cuda13';
  const dir=join(out,lane),verify=()=>verifyEngine(dir,version,'strata-q4-lite');
  assert.throws(()=>verifyEngine(dir,version));
  const m=verify();assert.equal(m.aliases[old],main);assert.equal(m.files.length,3);
  assert.equal(readFileSync(join(dir,main),'utf8'),lane);
  writeFileSync(join(dir,main),'changed');assert.throws(verify,/Changed engine/);
 }
});
