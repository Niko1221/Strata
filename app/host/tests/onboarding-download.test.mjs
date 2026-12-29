import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {transform} from 'esbuild';
const {code}=await transform(await readFile(new URL('../src/lib/onboarding-download.ts',import.meta.url),'utf8'),{loader:'ts',format:'esm'});
const {onboardingError}=await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
test('storage errors expose needed/free space without paths or command flags',()=>{
 for(const location of ['/Users/name/Documents/Private','D:\\private\\weights']){
  const result=onboardingError(`Not enough free disk space for Q2_0: about 75 GB needed at ${location}, 18 GB free; choose data_dir (e.g. D:\\Strata-data)`);
  assert.equal(result.storage,true);assert.equal(result.message,'This model needs about 75 GB. You have 18 GB free.');
  assert.equal(JSON.stringify(result).includes(location),false);assert.equal(JSON.stringify(result).includes('data_dir'),false);
 }
 assert.equal(onboardingError('ENOSPC: write failed at /secret').message,'There isn’t enough free space to download this model.');
 assert.equal(onboardingError('Network unavailable').message,'Network unavailable');
});
