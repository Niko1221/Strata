/** Only an explicitly selected local TTS file can be loaded. No model acquisition or shared server. */
import { createHash, randomUUID } from 'node:crypto';
import {runPdd} from './irodori-pdd.mjs';
import { spawn } from 'node:child_process';
import { existsSync, readFileSync, realpathSync, renameSync, statSync, writeFileSync, unlinkSync } from 'node:fs';
import { mkdtemp, readFile, rm, stat } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { isAbsolute, join, resolve } from 'node:path';

export const SPEECH_SHA256 = 'ee706dccb4173dc5fb9f09cc8a52dde87f2f0a1b680aaf12bf82a4caaa6df620';
export const findSpeech = () => ['../../harness', '../../desktop/src-tauri/resources/harness']
  .map(dir => resolve(import.meta.dirname, dir, 'speech/speech.exe')).find(existsSync);

function localFile(value, suffix) {
  if (typeof value !== 'string' || !isAbsolute(value) || /^[\\/]{2}|[\0\r\n]/.test(value) || !suffix.test(value))
    throw new Error('Choose a local file with a full path.');
  const path = realpathSync(value);
  if (/^[\\/]{2}/.test(path) || !statSync(path).isFile() || !suffix.test(path)) throw new Error('Choose a local file.');
  return path;
}
export function speechInput({engine, model, text, voice, language, voiceFile}) {
  if (typeof text !== 'string' || !text.trim() || text.includes('\0') || text.length > 2000)
    throw new Error('Enter 1 to 2000 characters.');
  if (engine==='pdd') return {pdd:true,args:[localFile(model,/\.gguf$/i)],text:text.trim()};
  if (engine && engine!=='speech') throw new Error('Unknown speech engine.');
  if (typeof voice !== 'string' || !/^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$/.test(voice)) throw new Error('Invalid speaker name.');
  const args = ['tts',localFile(model,/\.gguf$/i),'--device','cpu','--threads','4','--voice',voice];
  if (voiceFile) args.push('--add-voice', voice + '=' + localFile(voiceFile,/\.(voice\.gguf|wav)$/i));
  if (language) {
    if (typeof language !== 'string' || !/^[A-Za-z][A-Za-z0-9-]{0,15}$/.test(language)) throw new Error('Invalid language tag.');
    args.push('--language',language);
  }
  return {args,text:text.trim()+'\n'};
}

/** Per-profile settings. Never store the spoken text or the recording in chat history. */
export function readAloudSettings(directory) {
  const path = join(directory, 'read-aloud.json');
  function get() {
    if (!existsSync(path)) return {enabled:false};
    const {engine,enabled,model,voice,language,voiceFile} = JSON.parse(readFileSync(path,'utf8'));
    return {...(engine==='pdd'?{engine}:{}),enabled:enabled===true,model,voice,language,voiceFile};
  }
  function save(input) {
    const enabled = input.enabled === true;
    // Turning the feature off must still work if a removable model drive is missing.
    let next = {...get(),enabled:false};
    if (enabled) {
      const {engine,model,voice,language='',voiceFile=''} = input;
      speechInput({engine,model,voice,language,voiceFile,text:'check'});
      next = engine==='pdd' ? {enabled,engine,model,voice:'none',language:'',voiceFile:''} : {enabled,model,voice,language,voiceFile};
    }
    const temp = path + '.' + randomUUID() + '.tmp';
    writeFileSync(temp, JSON.stringify(next), {flag:'wx',mode:0o600});
    try { renameSync(temp,path); } catch (err) { unlinkSync(temp); throw err; }
    return next;
  }
  return {get,save};
}

export function createSpeech() {
  let running;
  async function synthesize(input, signal) {
    if (running) throw new Error('Another speech request is running.');
    const {args,text,pdd} = speechInput(input);
    const binary = pdd ? undefined : findSpeech();
    if (!pdd && (!binary || createHash('sha256').update(readFileSync(binary)).digest('hex') !== SPEECH_SHA256))
      throw new Error('Reinstall the Windows speech.cpp bundle.');
    const controller = new AbortController();
    const stop = AbortSignal.any([controller.signal,signal,AbortSignal.timeout(600_000)]);
    running = controller;
    let dir;
    try {
      if (pdd) return await runPdd(args[0],text,stop);
      dir = await mkdtemp(join(tmpdir(),'strata-tts-'));
      const wav = join(dir,'speech.wav');
      stop.throwIfAborted();
      await new Promise((done,fail) => {
        const child = spawn(binary,[...args,'-o',wav],{cwd:dir,windowsHide:true,stdio:['pipe','ignore','pipe']});
        let detail = '';
        const abort = () => child.kill();
        stop.addEventListener('abort',abort,{once:true});
        child.stderr.setEncoding('utf8').on('data', data => { detail = (detail + data).slice(-500); });
        child.stdin.on('error',() => {});
        child.on('error',fail);
        child.on('close',code => {
          stop.removeEventListener('abort',abort);
          if (stop.aborted) fail(stop.reason);
          else if (code !== 0) fail(new Error(detail.trim() || 'Speech synthesis failed.'));
          else done();
        });
        child.stdin.end(text,'utf8');
      });
      const {size} = await stat(wav);
      if (size <= 44 || size > 64 * 1024 * 1024) throw new Error('Invalid audio size.');
      const bytes = await readFile(wav);
      if (bytes.toString('ascii',0,4)!=='RIFF' || bytes.toString('ascii',8,12)!=='WAVE') throw new Error('Invalid WAVE audio.');
      return bytes;
    } finally {
      running = undefined;
      if (dir) await rm(dir,{recursive:true,force:true,maxRetries:3});
    }
  }
  return {synthesize,stop:() => running?.abort()};
}