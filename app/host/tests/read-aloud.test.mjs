import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,rmSync,readFileSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {build} from 'esbuild';
import {readAloudSettings,speechInput} from '../server/speech.mjs';

test('read-aloud starts disabled and can be disabled with an offline drive', t=>{
  const dir=mkdtempSync(join(tmpdir(),'strata-voice-test-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const prefs=readAloudSettings(dir);
  assert.deepEqual(prefs.get(),{enabled:false});
  const model=join(dir,'irodori.gguf'),voiceFile=join(dir,'reference.voice.gguf');
  const options={model,voiceFile,voice:'speaker',language:'',enabled:true};
  assert.throws(()=>prefs.save(options));
  writeFileSync(model,'test');
  writeFileSync(voiceFile,'test');
  prefs.save({...options,text:'do not save'});
  assert.deepEqual(readAloudSettings(dir).get(),options);
  assert.ok(!readFileSync(join(dir,'read-aloud.json'),'utf8').includes('do not save'));
  const {args}=speechInput({...prefs.get(),text:'Hello'});
  assert.ok(args.includes('--add-voice'));
  assert.ok(args.includes('speaker='+voiceFile));
  rmSync(voiceFile);
  assert.equal(prefs.save({enabled:false}).enabled,false);
});

test('read-aloud skips hidden thinking, links and fenced code, and keeps surrogate pairs intact',async()=>{
  const result=await build({entryPoints:['src/lib/read-aloud.ts'],bundle:true,write:false,format:'cjs',platform:'node'});
  const module={exports:{}};
  Function('module','exports',result.outputFiles[0].text)(module,module.exports);
  const {speechChunks}=module.exports;
  assert.deepEqual(speechChunks('<think>hidden</think> [声](https://example.org) \x60\x60\x60js\nsecret\n\x60\x60\x60'),['声']);
  const text='あ'.repeat(219)+'🌸'.repeat(240);
  const parts=speechChunks(text);
  assert.ok(parts.length>1 && parts.every(s=>s.isWellFormed() && s.length<=221));
  assert.equal(parts.join(''),text);
});
