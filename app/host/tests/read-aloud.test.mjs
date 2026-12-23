import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdtempSync,rmSync,readFileSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {build} from 'esbuild';
import {encodeReadAloudAudio,readAloudSettings,speechInput,SPEECH_SHA256,SPEECH_SOURCE_SHA256,verifySpeechBundle} from '../server/speech.mjs';

test('speech runtime uses the signed source revision and rejects an unpinned directory', async t => {
  const source = JSON.parse(readFileSync(new URL('../../desktop/scripts/speech-source.json', import.meta.url)));
  const canonical = JSON.stringify(source, null, 2) + '\n';
  assert.equal(createHash('sha256').update(canonical).digest('hex'), SPEECH_SOURCE_SHA256);
  assert.equal(source.sha256, SPEECH_SHA256);
  assert.match(source.commit, /^[0-9a-f]{40}$/);
  assert.match(source.libraries['speech.dll'], /^[0-9a-f]{64}$/);
  const dir = mkdtempSync(join(tmpdir(), 'strata-speech-test-'));
  t.after(() => rmSync(dir, {recursive:true, force:true}));
  const exe = join(dir, 'speech.exe');
  writeFileSync(exe, 'fake');
  writeFileSync(join(dir, 'SOURCE.json'), '{"libraries":{}}');
  assert.equal(await verifySpeechBundle(exe), false);
  writeFileSync(join(dir, 'SOURCE.json'), canonical);
  assert.equal(await verifySpeechBundle(exe), false);
  writeFileSync(join(dir, 'unexpected.DLL'), 'unreviewed');
  assert.equal(await verifySpeechBundle(exe), false);
});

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
  assert.deepEqual(prefs.get(),{...options,unavailable:'voice'});
  assert.equal(prefs.save({enabled:false}).enabled,false);
});

async function readAloudModule() {
  const result=await build({entryPoints:['src/lib/read-aloud.ts'],bundle:true,write:false,format:'cjs',platform:'node'});
  const module={exports:{}};
  Function('module','exports',result.outputFiles[0].text)(module,module.exports);
  return module.exports;
}

test('read-aloud pauses for unavailable files and ignores legacy path errors in chat',async()=>{
  const {canReadAloud,missingSpeechFile}=await readAloudModule();
  const pdd={enabled:true,engine:'pdd',model:'',irodori:{available:true,modelConfigured:true}};
  assert.equal(canReadAloud(pdd),true);
  assert.equal(canReadAloud({...pdd,unavailable:'model',model:'missing.gguf'}),false);
  assert.equal(canReadAloud({...pdd,unavailable:'pdd',model:'old.gguf'}),false);
  assert.equal(canReadAloud({...pdd,irodori:{available:false,modelConfigured:true}}),false);
  assert.equal(canReadAloud({enabled:true,model:'tts.gguf',voice:'speaker',unavailable:'voice'}),false);
  assert.equal(missingSpeechFile('ENOENT: no such file or directory'),true);
  assert.equal(missingSpeechFile('Choose an existing local model or voice file in Speech settings.'),true);
  assert.equal(missingSpeechFile('Speech synthesis failed.'),false);
});

test('encodeReadAloudAudio prefers Ogg or falls back to WAVE', async () => {
  const wav = Buffer.alloc(44);
  wav.write('RIFF', 0);
  wav.writeUInt32LE(36, 4);
  wav.write('WAVE', 8);
  const prev = process.env.STRATA_FFMPEG;
  process.env.STRATA_FFMPEG = join(tmpdir(), 'strata-missing-ffmpeg.exe');
  try {
    const {bytes, contentType} = await encodeReadAloudAudio(wav, AbortSignal.timeout(10_000));
    assert.equal(contentType, 'audio/wav');
    assert.deepEqual(bytes, wav);
  } finally {
    if (prev === undefined) delete process.env.STRATA_FFMPEG;
    else process.env.STRATA_FFMPEG = prev;
  }
});

test('read-aloud skips hidden thinking, links and fenced code, and keeps surrogate pairs intact',async()=>{
  const {speechChunks}=await readAloudModule();
  assert.deepEqual(speechChunks('<think>hidden</think> [声](https://example.org) \x60\x60\x60js\nsecret\n\x60\x60\x60'),['声']);
  const text='あ'.repeat(219)+'🌸'.repeat(240);
  const parts=speechChunks(text);
  assert.ok(parts.length>1 && parts.every(s=>s.isWellFormed() && s.length<=221));
  assert.equal(parts.join(''),text);
});
