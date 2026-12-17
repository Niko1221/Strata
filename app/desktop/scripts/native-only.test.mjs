import test from 'node:test';
import assert from 'node:assert/strict';
import {existsSync,mkdirSync,mkdtempSync,writeFileSync,readFileSync,rmSync} from 'node:fs';
import {join,resolve} from 'node:path';
import {tmpdir} from 'node:os';
import {spawnSync} from 'node:child_process';
import {auditNative,nativeProfile} from './native-only.mjs';
import {sha256} from '../../host/scripts/release-integrity.mjs';
test('explicit profile never falls back to legacy or external runtimes',()=>{
 assert.equal(nativeProfile([],{}),false);
 assert.equal(nativeProfile([],{STRATA_NATIVE_ONLY:'1'}),true);
 assert.throws(()=>nativeProfile(['--native-only','--legacy-composite'],{}));
 assert.throws(()=>nativeProfile(['--native-only'],{STRATA_PRISM_DUAL_ROOT:'x'}));
});
test('payload, acquisition and static provenance gates',ctx=>{
 const dir=mkdtempSync(join(tmpdir(),'native-audit-'));
 ctx.after(()=>rmSync(dir,{recursive:true,force:true}));
 const build=join(dir,'native-build.json'),manifest=join(dir,'engine-component.json');
 const recipe={cudaArchs:'120',cudaToolkit:'13.5',nativeOnly:true,autoAcquire:false,externalDependencies:false};
 const record={recipe,linkProvenance:{complete:true,ggml:false,llamaCpp:false,inputs:[{name:'native.obj',sha256:'a'.repeat(64)}]}};
 const m={entrypoint:'strata.exe',platform:'windows-x86_64',backend:'cuda',archs:['sm_120'],variant:'cuda13'};
 function check(pin){
  writeFileSync(build,JSON.stringify(record));
  m.files=['native-build.json','strata.exe','cudart64_13.dll'].map(path=>({path,sha256:sha256(join(dir,path))}));
  writeFileSync(manifest,JSON.stringify(m));
  auditNative(dir,m,record,pin??sha256(manifest));
 }
 const exe=join(dir,'strata.exe');
 writeFileSync(exe,'MZfixture');writeFileSync(join(dir,'cudart64_13.dll'),'MZfixture');
 check();assert.throws(()=>check('0'.repeat(64)),/provenance/);
 record.linkProvenance.complete=false;assert.throws(()=>check(),/provenance/);record.linkProvenance.complete=true;
 for(const key of ['autoAcquire','externalDependencies']){recipe[key]=true;assert.throws(()=>check(),/dependency/);recipe[key]=false;}
 recipe.ggml={mode:'vendored'};assert.throws(()=>check(),/dependency/);delete recipe.ggml;
 // GGUF keys and diagnostics legitimately carry ggml text; the no-ggml claim is the link provenance.
 writeFileSync(exe,'MZllama.dll');check();
 record.linkProvenance.llamaCpp=true;assert.throws(()=>check(),/provenance/);record.linkProvenance.llamaCpp=false;
 writeFileSync(exe,'MZfixture');writeFileSync(join(dir,'ggml.dll'),'');assert.throws(()=>check(),/payload/);
});
