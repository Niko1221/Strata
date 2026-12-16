import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,rmSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {createNativeControl} from '../server/native-control.mjs';

test('the running build must equal the recorded update target, not just differ from the old build',async()=>{
  const directory=mkdtempSync(join(tmpdir(),'strata-target-'));
  const prior=process.env.STRATA_APP_VERSION;
  let native;
  try {
    process.env.STRATA_APP_VERSION='0.2.4';
    const records=['0.2.3','0.2.4',null].map((appUpdateTo,i)=>({
      id:`target-${i}`,kind:'update-strata',state:'running',appUpdateFrom:'0.2.2',appUpdateTo,
    }));
    writeFileSync(join(directory,'native-jobs.json'),JSON.stringify(records));
    native=createNativeControl({directory,defaultRepo:directory,spawnProcess(){throw new Error('unexpected process');}});
    const jobs=native.state().jobs;
    assert.deepEqual(records.map(r=>jobs.find(j=>j.id===r.id)?.state),['error','done','error']);
  }finally{
    if(prior===undefined)delete process.env.STRATA_APP_VERSION;else process.env.STRATA_APP_VERSION=prior;
    await native?.close();
    rmSync(directory,{recursive:true,force:true});
  }
});
