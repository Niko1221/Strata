import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,rmSync,writeFileSync,readFileSync,mkdirSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {stageIrodori,verifyIrodori} from './stage-irodori.mjs';

function scratch(t) {
  const p=mkdtempSync(join(tmpdir(),'iro-test-'));
  t.after(()=>rmSync(p,{recursive:true,force:true}));
  return p;
}
test('reject extra models and voices even before hashing',t=>{
  const p=scratch(t);
  mkdirSync(join(p,'bin'));
  for(const name of ['LICENSE','NOTICE.md','SOURCE.json','bin/irodori-cpu-worker.exe','bin/irodori-cpu-say.exe']) writeFileSync(join(p,name),'');
  for(const name of ['model.gguf','bin/ref.wav','voice.ogg','bin/model.safetensors']) {
    writeFileSync(join(p,name),'');
    assert.throws(()=>verifyIrodori(p),/Unexpected Irodori contents/);
    rmSync(join(p,name));
  }
  assert.throws(()=>verifyIrodori(p),/ledger/);
  writeFileSync(join(p,'SOURCE.json'),readFileSync(new URL('./irodori-source.json',import.meta.url)));
  assert.throws(()=>verifyIrodori(p),/SHA256 mismatch/);
});
const {IRO_SOURCE,IRO_BUILD}=process.env;
test('stage pinned binaries twice and reject tampering',{skip:!IRO_SOURCE||!IRO_BUILD},t=>{
  const h=scratch(t),p=join(h,'irodori-cpu');
  stageIrodori(IRO_SOURCE,IRO_BUILD,h);
  stageIrodori(IRO_SOURCE,IRO_BUILD,h);
  verifyIrodori(p);
  for(const name of ['LICENSE','NOTICE.md','SOURCE.json','bin/irodori-cpu-worker.exe','bin/irodori-cpu-say.exe']) {
    const path=join(p,name),bytes=readFileSync(path);
    writeFileSync(path,'tampered');
    assert.throws(()=>verifyIrodori(p),/ledger|SHA256 mismatch/);
    writeFileSync(path,bytes);
  }
});
