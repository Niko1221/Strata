import test from 'node:test';
import assert from 'node:assert/strict';
import {copyFileSync,mkdirSync,mkdtempSync,realpathSync,rmSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {checkNativeConfig,linkPlan,linkEvidence} from '../../../tools/build_hakua_engine.mjs';
import {sha256} from '../scripts/release-integrity.mjs';

test('the native release rejects unpinned, acquired, foreign or alternate builds',()=>{
  const commit='1'.repeat(40);
  const recipe={STRATA_BUILD_ID:commit,CMAKE_GENERATOR:'Ninja',CMAKE_BUILD_TYPE:'Release',
    CMAKE_CUDA_ARCHITECTURES:'86-real;120-real',STRATA_GEOMETRY:'flash_next'};
  for(const key of ['PORTABLE','ENABLE_CUDA','NATIVE_EXPERTS','OWN_CPU_QUANT','BUILD_HY4_FLASH',
    'ENABLE_Q38','BUILD_DSV41','BUILD_MUSE_GLIMMER','BUILD_NEMOCHONK','UNIFIED_FAMILIES'])recipe['STRATA_'+key]='ON';
  for(const key of ['BUILD_TESTS','BUILD_CONVERSATION_TESTS','CUDA_RUBIN_DIST'])recipe['STRATA_'+key]='OFF';
  const check=(changes={})=>checkNativeConfig(key=>({...recipe,...changes})[key],commit);
  assert.deepEqual(check(),['86','120']);
  for(const override of [{STRATA_BUILD_ID:'2'.repeat(40)},{STRATA_BUILD_TESTS:'ON'},{STRATA_OWN_CPU_QUANT:'OFF'},
    {STRATA_UNIFIED_FAMILIES:'OFF'},
    {STRATA_GGML_DIR:'foreign'},{CMAKE_CUDA_ARCHITECTURES:'86-real;120-real;120-virtual'},
    {CMAKE_CUDA_COMPILER_LAUNCHER:'other'},{CMAKE_EXE_LINKER_FLAGS:'/DEFAULTLIB:custom.lib'},{STRATA_MMQ:'ON'}])
    assert.throws(()=>check(override));
});

test('actual link capture must match the unified Ninja inputs and SDK bytes',t=>{
  const root=realpathSync(mkdtempSync(join(tmpdir(),'hakua-link-test-')));
  t.after(()=>rmSync(root,{recursive:true,force:true}));
  const [build,toolkit,sdk,repro]=['build','CUDA toolkit','Windows SDK','link repro'].map(name=>join(root,name));
  for(const dir of [build,toolkit,sdk,repro])mkdirSync(dir);
  const graph=['strata.exe:','  input: CXX_EXECUTABLE_LINKER__strata_Release'];
  for(const name of ['generate.cpp.obj','strata_engine.lib','strata_quant.lib','strata_pf_own.lib','strata_hy4_flash.lib',
    'strata_dsv41.lib','strata_q38.lib','strata_muse_glimmer.lib','strata_nemochonk.lib',
    'strata_ling32.lib','strata_hy4.lib','strata_inkling.lib','strata_inkling_core.lib','strata_inkling_cuda.lib',
    'strata_inkling_ep_cuda.lib','strata_inkling_cuda_sm120.lib','strata_ergo.lib','strata_ergo_cuda.lib','strata_zstd_dec.lib',
    'cudart.lib','cublas.lib','kernel32.lib']){
    const owner=name.startsWith('cu')?toolkit:name==='kernel32.lib'?sdk:build;
    const file=join(owner,name);
    writeFileSync(file,'test input '+name);
    copyFileSync(file,join(repro,name));
    if(owner!==sdk)graph.push(name.endsWith('.obj')?'    '+name:'    | '+(owner===toolkit?file:name));
  }
  graph.push('    || strata_quant.lib','    || order-only.lib','  outputs:','    strata');
  const plan=linkPlan(build,toolkit,graph.join('\r\n'));
  for(const name of ['strata_ling32.lib','strata_hy4.lib','strata_inkling_cuda.lib','strata_ergo_cuda.lib','strata_zstd_dec.lib']){
    const incomplete=graph.filter(row=>!row.endsWith(name)).join('\r\n');
    assert.throws(()=>linkPlan(build,toolkit,incomplete),/Missing unified link input/);
  }
  const check=()=>linkEvidence(repro,plan,[sdk],toolkit);
  assert.throws(check,/response file/);
  const rsp=join(repro,'link.rsp');
  writeFileSync(rsp,'/OUT:strata.exe llama.lib','utf16le');
  assert.throws(check,/Disallowed/);
  writeFileSync(rsp,'/OUT:strata.exe','utf16le');
  const result=check();
  assert.equal(result.inputs.length,22);
  assert.equal(result.inputs.find(x=>x.name.endsWith('strata_engine.lib')).sha256,sha256(join(build,'strata_engine.lib')));
  writeFileSync(join(repro,'other.lib'),'other');
  assert.throws(check,/Unexpected/);
  rmSync(join(repro,'other.lib'));
  writeFileSync(join(repro,'strata_engine.lib'),'changed');
  assert.throws(check,/Changed/);
  rmSync(join(repro,'strata_engine.lib'));
  assert.throws(check,/did not capture/);
});
