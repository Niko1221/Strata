import test from 'node:test';
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {mkdtempSync,rmSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {runPdd} from '../server/irodori-pdd.mjs';
import {speechInput,readAloudSettings} from '../server/speech.mjs';

const ready = {type:'ready',protocol:4,model:{name:'Irodori-TTS-v5-Small-PDD-4step',sample_rate:48000}};
function simulate(first,seq=0) {
  return runPdd('local.gguf','こんにちは\nテスト',AbortSignal.timeout(5000),(_,args,opts)=>{
    assert.deepEqual(args,['worker','local.gguf','--threads','2','--precision','int8','--low-memory']);
    return spawn(process.execPath,['-e',`
      console.log(JSON.stringify(${JSON.stringify(first)}));
      process.stdin.once('data',line=>{
        const {id,steps,type,text,voice}=JSON.parse(line);
        if (id!=='1'||steps!==4||voice!=='none'||type!=='synthesize'||text!=='こんにちは\\nテスト') process.exit(2);
        console.log(JSON.stringify({type:'chunk',id,seq:${seq},pcm:'AQACAA=='}));
        console.log(JSON.stringify({type:'end',id,samples:2,stop:'complete'}));
      });`],opts);
  });
}
test('PDD JSONL v4 to mono WAV',async()=>{
  const audio=await simulate(ready);
  assert.equal(audio.readUInt32LE(24),48000);
  assert.equal(audio.subarray(44).toString('hex'),'01000200');
});
test('PDD fails closed on fatal, wrong protocol or sequence',async()=>{
  await assert.rejects(simulate({type:'fatal'}),/startup failed/);
  await assert.rejects(simulate({...ready,protocol:3}),/JSONL v4/);
  await assert.rejects(simulate(ready,1),/invalid chunk/);
});
test('PDD settings survive reload; no remote model or arbitrary engine',t=>{
  const dir=mkdtempSync(join(tmpdir(),'pdd-test-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const model=join(dir,'model.gguf');writeFileSync(model,'GGUF');
  const prefs=readAloudSettings(dir).save({enabled:true,engine:'pdd',model});
  assert.deepEqual(readAloudSettings(dir).get(),prefs);
  assert.ok(speechInput({...prefs,text:'test'}).pdd);
  assert.throws(()=>speechInput({...prefs,text:'test',model:'https://example.org/test.gguf'}));
  assert.throws(()=>speechInput({...prefs,text:'test',engine:'other'}));
});
