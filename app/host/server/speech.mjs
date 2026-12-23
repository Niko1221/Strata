/** Only an explicitly selected local TTS file can be loaded. No model acquisition or shared server. */
import { createHash, randomUUID } from 'node:crypto';
import {findPddWorker, PDD_VERSION, runPdd} from './irodori-pdd.mjs';
import { spawn } from 'node:child_process';
import { createReadStream, existsSync, readFileSync, realpathSync, renameSync, statSync, writeFileSync, unlinkSync } from 'node:fs';
import { lstat, mkdtemp, readFile, readdir, rm, stat } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { basename, dirname, isAbsolute, join, resolve } from 'node:path';

export const SPEECH_SHA256 = '2c8a1399d440f9d442f7177f0d5c8f7617f84362de9bcd2f684d16215706a7c9';
export const SPEECH_SOURCE_SHA256 = '7c2121887b9fcad5269fdf3e6f0578278915565c2ddabaec49195fc4009c5bad';
export const findSpeech = () => ['../../harness', '../../desktop/src-tauri/resources/harness']
  .map(dir => resolve(import.meta.dirname, dir, 'speech/speech.exe')).find(existsSync);

/** The Windows release loads its CPU backends dynamically. Pin the manifest before using any file names. */
export async function verifySpeechBundle(binary, signal) {
  if (!binary) return false;
  const dir = dirname(binary);
  const manifest = join(dir, 'SOURCE.json');
  const meta = await lstat(manifest);
  if (!meta.isFile() || meta.size > 65536) return false;
  const raw = await readFile(manifest, {signal});
  if (createHash('sha256').update(raw).digest('hex') !== SPEECH_SOURCE_SHA256) return false;
  const source = JSON.parse(raw);
  if (source.sha256 !== SPEECH_SHA256) return false;
  const files = {'speech.exe': SPEECH_SHA256, ...source.libraries};
  for (const name of await readdir(dir)) {
    if (/\.(dll|exe)$/i.test(name) && !Object.hasOwn(files, name)) return false;
  }
  for (const [name, expected] of Object.entries(files)) {
    const path = join(dir, name);
    if (!(await lstat(path)).isFile()) return false;
    const digest = createHash('sha256');
    for await (const chunk of createReadStream(path, {signal})) digest.update(chunk);
    if (digest.digest('hex') !== expected) return false;
  }
  return true;
}

function localFile(value, suffix) {
  if (typeof value !== 'string' || !isAbsolute(value) || /^[\\/]{2}|[\0\r\n]/.test(value) || !suffix.test(value))
    throw new Error('Choose a local file with a full path.');
  try {
    const path = realpathSync(value);
    if (!/^[\\/]{2}/.test(path) && suffix.test(path) && statSync(path).isFile()) return path;
  } catch { /* Missing drives and stale settings must not expose absolute paths in chat. */ }
  throw new Error('Choose an existing local model or voice file in Speech settings.');
}
const pddRequired = 'Choose an Irodori-TTS v5 Small PDD 4step GGUF. The 866M MF v4.1 model is incompatible.';
function pddModel(model) {
  const path = model === '' || model === undefined ? process.env.STRATA_IRODORI_MODEL : model;
  const file = localFile(path, /\.gguf$/i);
  // Recognize the old distribution name without opening any weights. The worker
  // still checks the loaded model's name for custom filenames.
  if (/^irodori-tts-866m-mf-v4\.1(?:-[\w.-]+)?\.gguf$/i.test(basename(file))) throw new Error(pddRequired);
  return file;
}

function irodori() {
  let modelConfigured = false;
  try { modelConfigured = Boolean(pddModel()); } catch { /* Optional, local path only. */ }
  return {available: Boolean(findPddWorker()), version: PDD_VERSION, modelConfigured};
}

export function speechInput({engine, model, text, voice, language, voiceFile}) {
  if (typeof text !== 'string' || !text.trim() || text.includes('\0') || text.length > 2000)
    throw new Error('Enter 1 to 2000 characters.');
  if (engine==='pdd') return {pdd:true,args:[pddModel(model)],text:text.trim()};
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
  function saved() {
    if (!existsSync(path)) return {enabled:false};
    const {engine,enabled,model,voice,language,voiceFile} = JSON.parse(readFileSync(path,'utf8'));
    return {...(engine==='pdd'?{engine}:{}),enabled:enabled===true,model,voice,language,voiceFile};
  }
  function get() {
    const prefs = saved();
    if (!prefs.enabled) return prefs;
    // A missing explicit model must never switch the user to a different voice.
    try {
      if (prefs.engine==='pdd') pddModel(prefs.model);
      else localFile(prefs.model,/\.gguf$/i);
    } catch (err) { return {...prefs,unavailable:err.message===pddRequired?'pdd':'model'}; }
    if (prefs.engine!=='pdd' && prefs.voiceFile) {
      try { localFile(prefs.voiceFile,/\.(voice\.gguf|wav)$/i); }
      catch { return {...prefs,unavailable:'voice'}; }
    }
    return prefs;
  }
  function save(input) {
    const enabled = input.enabled === true;
    // Turning the feature off must still work if a removable model drive is missing.
    let next = {...saved(),enabled:false};
    if (enabled) {
      const {engine,model,voice,language='',voiceFile=''} = input;
      speechInput({engine,model,voice,language,voiceFile,text:'check'});
      next = engine==='pdd' ? {enabled,engine,model:model ?? '',voice:'none',language:'',voiceFile:''} : {enabled,model,voice,language,voiceFile};
    }
    const temp = path + '.' + randomUUID() + '.tmp';
    writeFileSync(temp, JSON.stringify(next), {flag:'wx',mode:0o600});
    try { renameSync(temp,path); } catch (err) { unlinkSync(temp); throw err; }
    return next;
  }
  return {get,save,irodori};
}

export function createSpeech() {
  let running;
  async function synthesize(input, signal) {
    if (running) throw new Error('Another speech request is running.');
    const {args,text,pdd} = speechInput(input);
    const binary = pdd ? undefined : findSpeech();
    const controller = new AbortController();
    const stop = AbortSignal.any([controller.signal,signal,AbortSignal.timeout(600_000)]);
    running = controller;
    let dir;
    try {
      if (pdd) return await runPdd(args[0],text,stop);
      const verified = await verifySpeechBundle(binary, stop).catch(() => false);
      stop.throwIfAborted();
      if (!verified) throw new Error('Reinstall the Windows speech.cpp bundle.');
      dir = await mkdtemp(join(tmpdir(),'strata-tts-'));
      const wav = join(dir,'speech.wav');
      stop.throwIfAborted();
      await new Promise((done,fail) => {
        const env = {...process.env, SPEECH_NO_UPDATE_CHECK: '1'};
        for (const key of Object.keys(env)) {
          if (/^GGML_BACKEND_(PATH|DIR)$/i.test(key)) delete env[key];
        }
        const child = spawn(binary,[...args,'-o',wav],{cwd:dir,env,windowsHide:true,stdio:['pipe','ignore','pipe']});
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

function ffmpegBinary() {
  const from = process.env.STRATA_FFMPEG;
  if (typeof from === 'string' && from && existsSync(from)) return from;
  return 'ffmpeg';
}

/** In-app read-aloud: Ogg Opus when ffmpeg is available; otherwise the synthesized WAVE. */
export async function encodeReadAloudAudio(wav, signal) {
  if (!(wav instanceof Buffer) || wav.length < 44) throw new Error('Invalid WAVE audio.');
  signal?.throwIfAborted?.();
  if (process.env.STRATA_TTS_WAV === '1') return {bytes: wav, contentType: 'audio/wav'};
  const bin = ffmpegBinary();
  return new Promise(resolve => {
    const child = spawn(bin,
      ['-nostdin', '-hide_banner', '-loglevel', 'error', '-i', 'pipe:0', '-f', 'ogg', '-c:a', 'libopus', '-b:a', '48k', 'pipe:1'],
      {windowsHide: true, stdio: ['pipe', 'pipe', 'pipe']});
    const chunks = [];
    const finish = (out) => {
      signal?.removeEventListener?.('abort', onAbort);
      resolve(out);
    };
    const onAbort = () => {
      try { child.kill(); } catch { /* already exited */ }
      finish({bytes: wav, contentType: 'audio/wav'});
    };
    signal?.addEventListener?.('abort', onAbort, {once: true});
    child.stdout.on('data', chunk => chunks.push(chunk));
    child.on('error', () => finish({bytes: wav, contentType: 'audio/wav'}));
    child.on('close', code => {
      if (code === 0) {
        const ogg = Buffer.concat(chunks);
        if (ogg.length > 4 && ogg.toString('ascii', 0, 4) === 'OggS') return finish({bytes: ogg, contentType: 'audio/ogg'});
      }
      finish({bytes: wav, contentType: 'audio/wav'});
    });
    child.stdin.end(wav);
  });
}
