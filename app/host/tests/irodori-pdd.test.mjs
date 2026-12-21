import test from 'node:test';
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {mkdtempSync,readFileSync,rmSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {PDD_VERSION,PDD_WORKER_SHA256,runPdd} from '../server/irodori-pdd.mjs';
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

test('Irodori detection never sends the environment path to the UI or stores it in settings', t => {
  const dir=mkdtempSync(join(tmpdir(),'irodori-profile-'));
  const before=process.env.STRATA_IRODORI_MODEL;
  t.after(()=>{
    if (before===undefined) delete process.env.STRATA_IRODORI_MODEL;
    else process.env.STRATA_IRODORI_MODEL=before;
    rmSync(dir,{recursive:true,force:true});
  });
  const model=join(dir,'日本語.gguf'), other=join(dir,'別の声.gguf');
  writeFileSync(model,'GGUF'); writeFileSync(other,'GGUF');
  const settings=readAloudSettings(dir);
  const request={engine:'pdd',model:'',text:'おはようございます。'};
  for(const path of ['', 'relative.gguf','https://example.com/test.gguf','//server/voice.gguf']) {
    process.env.STRATA_IRODORI_MODEL=path;
    assert.equal(settings.irodori().modelConfigured,false);
    assert.throws(()=>speechInput(request));
  }
  process.env.STRATA_IRODORI_MODEL=model;
  const status=settings.irodori();
  assert.deepEqual(Object.keys(status).sort(),['available','modelConfigured','version']);
  assert.equal(status.version,PDD_VERSION);
  assert.equal(status.modelConfigured,true);
  assert.equal(typeof status.available,'boolean');
  const prefs=settings.save({...request,enabled:true,voiceFile:'unrelated.wav'});
  assert.deepEqual(prefs,{engine:'pdd',model:'',enabled:true,voice:'none',language:'',voiceFile:''});
  assert.deepEqual(speechInput({...prefs,text:request.text}).args,[model]);
  assert.deepEqual(speechInput({...request,model:other}).args,[other]);
  assert.throws(()=>speechInput({...request,model:'https://example.com/model.gguf'}));
  const saved=readFileSync(join(dir,'read-aloud.json'),'utf8');
  for (const data of [model,request.text,'unrelated.wav']) assert.ok(!saved.includes(data));
  rmSync(model);
  assert.equal(settings.irodori().modelConfigured,false);
  assert.equal(settings.save({enabled:false}).enabled,false);
});

test('an explicit missing or v4.1 MF model pauses read-aloud until the user applies a replacement', t => {
  const dir=mkdtempSync(join(tmpdir(),'irodori-legacy-'));
  const previous=process.env.STRATA_IRODORI_MODEL;
  t.after(()=>{
    if (previous===undefined) delete process.env.STRATA_IRODORI_MODEL;
    else process.env.STRATA_IRODORI_MODEL=previous;
    rmSync(dir,{recursive:true,force:true});
  });
  const old=join(dir,'Irodori-TTS-866M-MF-v4.1-Q8_0.gguf');
  const configured=join(dir,'Irodori-TTS-1.3B-PDD-4step-v5-Q8_0.gguf');
  const file=join(dir,'read-aloud.json');
  const saved={enabled:true,engine:'pdd',model:old,voice:'none'};
  writeFileSync(file,JSON.stringify(saved));
  writeFileSync(configured,'GGUF');
  process.env.STRATA_IRODORI_MODEL=configured;
  const prefs=readAloudSettings(dir);
  assert.equal(prefs.irodori().modelConfigured,true);
  assert.equal(prefs.get().unavailable,'model');
  assert.throws(()=>speechInput({...saved,text:'test'}),e=>!e.message.includes(dir) && !e.message.includes('ENOENT'));
  writeFileSync(old,'GGUF');
  assert.equal(prefs.get().unavailable,'pdd');
  assert.throws(()=>prefs.save(saved),/v5 .*PDD/);
  assert.equal(readFileSync(file,'utf8'),JSON.stringify(saved));
  assert.equal(prefs.save({...saved,model:''}).model,'');
  assert.equal(prefs.get().unavailable,undefined);
  assert.deepEqual(speechInput({...prefs.get(),text:'test'}).args,[configured]);
});

test('Irodori worker matches the reviewed Windows bundle', () => {
  const source=JSON.parse(readFileSync(new URL('../../desktop/scripts/irodori-source.json',import.meta.url)));
  assert.equal(source.sha256['bin/irodori-cpu-worker.exe'],PDD_WORKER_SHA256);
});
