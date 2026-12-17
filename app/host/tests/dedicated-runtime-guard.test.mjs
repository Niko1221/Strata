import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import {writeFileSync,readFileSync} from 'node:fs';
import {join} from 'node:path';
import {nativeFixture} from './helpers/native-fixture.mjs';

test('a generic executable cannot replace the dedicated engine between listing and load',async()=>{
 const f=nativeFixture({packaged:true});
 try{
  const path=join(f.repo,'strata-iq2_xs.json');
  const exe=join(f.repo,'strata-dsv41.exe');
  writeFileSync(exe,'inert fixture');
  const config={arch:'deepseek41',exe,args:['--max-context','256']};
  writeFileSync(path,JSON.stringify(config));
  await f.control.refresh(true);
  assert.equal(f.control.state().installed.models[0].runtime.available,true);
  const changed=JSON.stringify({...config,exe:process.execPath});
  writeFileSync(path,changed);
  assert.throws(()=>f.control.operation('load',{model:'iq2_xs'}),/dedicated DeepSeek engine/);
  assert.equal(f.control.state().jobs.length,0);
  assert.deepEqual(f.effects,[]);
  assert.equal(readFileSync(path,'utf8'),changed);
 }finally{await f.cleanup();}
});
