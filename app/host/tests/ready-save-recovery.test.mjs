import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {nativeFixture,finishJob} from './helpers/native-fixture.mjs';

test('READY reports an unreadable concurrent edit without replacing it or failing the launch',async()=>{
 const f=nativeFixture();
 try{
  await f.control.refresh(true);
  f.setHealthWait(true);
  const job=f.control.operation('load',{model:'iq2_xs',kv:'fp16'});
  for(let i=0;i<400&&!f.hasPendingHealth();i++)await new Promise(resolve=>setTimeout(resolve,10));
  assert.equal(f.hasPendingHealth(),true);
  const path=join(f.repo,'strata-iq2_xs.json');
  const unfinished='{"drafting":';
  writeFileSync(path,unfinished);
  f.releaseHealth();
  assert.equal((await finishJob(f.control,job.id)).state,'done');
  const [instance]=f.control.state().instances;
  assert.equal(instance.status,'ready');
  assert.equal(instance.configSave.status,'failed');
  assert.equal(readFileSync(path,'utf8'),unfinished);
 }finally{f.releaseHealth();await f.cleanup();}
});
