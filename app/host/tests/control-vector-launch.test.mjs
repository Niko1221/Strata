import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,rmSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {denseRunConfig} from '../server/q38-dense-contract.mjs';
import {vectorIdentity,splitVector} from '../server/control-vector.mjs';

test('off, project, add, range and replaced vector have distinct identities', async t => {
  const cwd=mkdtempSync(join(tmpdir(),'vec-'));
  t.after(()=>rmSync(cwd,{recursive:true,force:true}));
  const file=join(cwd,'side car.gguf');writeFileSync(file,'first');
  const base={arch:'qwen38_dense',args:['--model',join(cwd,'model.gguf')]};
  const cfg=(mode='project',end='1',scale='-1')=>({...base,user_args:['--control-vector-scaled',`${file}:${scale}`,'--control-vector-layer-range','1',end,'--cvec-mode',mode]});
  const key=c=>vectorIdentity(c,denseRunConfig(c),'q38dense',cwd);
  assert.equal(await key(base),'');
  assert.deepEqual(denseRunConfig(cfg()).args.slice(-7),cfg().user_args);
  const ids=await Promise.all([cfg(),cfg('add'),cfg('project','2'),cfg('project','1','1')].map(key));
  writeFileSync(file,'other');ids.push(await key(cfg()));
  assert.equal(new Set(ids).size,5);
  await assert.rejects(vectorIdentity(cfg(),cfg(),'q36',cwd));
  await assert.rejects(vectorIdentity(cfg(),base,'q38',cwd));
  assert.throws(()=>splitVector(cfg('project','0').user_args));
  assert.throws(()=>splitVector(cfg('project','1','NaN').user_args));
});
