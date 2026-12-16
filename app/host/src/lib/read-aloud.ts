import {useEffect, useRef, useState} from 'react';
import {api, synthesizeSpeech} from './client';

export const readAloudPath = '/api/speech/read-aloud';
export type ReadAloud = {enabled:boolean;engine?:'speech'|'pdd';model?:string;voice?:string;voiceFile?:string;language?:string};

// Speak only the visible answer. Preserve Unicode characters at chunk boundaries.
export function speechChunks(text:string): string[] {
  const plain = text.replace(/<think>[\s\S]*?(?:<\/think>|$)/gi,'')
    .replace(/\x60\x60\x60[\s\S]*?(?:\x60\x60\x60|$)/g,'')
    .replace(/!?\[([^\]]*)\]\([^)]+\)/g,'$1').replace(/https?:\/\/\S+/g,'')
    .replace(/[\x60*_#>]/g,'').replace(/\s+/g,' ').trim();
  const parts:string[] = [];
  let part = '';
  for (const ch of plain) {
    part += ch;
    if (part.length >= 220 || (part.length >= 60 && /[。！？.!?]/.test(ch))) {
      parts.push(part.trim()); part='';
    }
  }
  if (part.trim()) parts.push(part.trim());
  return parts;
}

function play(blob:Blob, signal:AbortSignal) {
  signal.throwIfAborted();
  const url = URL.createObjectURL(blob);
  const audio = new Audio(url);
  let abort: () => void;
  return new Promise<void>((resolve,reject) => {
    abort = () => reject(signal.reason);
    signal.addEventListener('abort',abort,{once:true});
    audio.onended = () => resolve();
    audio.onerror = () => reject(new Error('Audio playback failed.'));
    audio.play().catch(reject);
  }).finally(()=>{signal.removeEventListener('abort',abort); audio.pause(); URL.revokeObjectURL(url);});
}

export function useReadAloud(scope:string|undefined) {
  const active = useRef<AbortController|null>(null);
  const [reading,setReading] = useState(false);
  const [problem,setProblem] = useState('');
  function stop() { active.current?.abort(); }
  useEffect(()=>{ setProblem(''); return stop; }, [scope]);
  async function speak(text:string) {
    stop();
    const task = new AbortController();
    active.current = task;
    setProblem('');
    try {
      const prefs = await api.get<ReadAloud>(readAloudPath,task.signal);
      if (!prefs.enabled || !prefs.model || !prefs.voice) return;
      setReading(true);
      for (const part of speechChunks(text)) {
        task.signal.throwIfAborted();
        const audio = await synthesizeSpeech({engine:prefs.engine??'speech',model:prefs.model,voice:prefs.voice,voiceFile:prefs.voiceFile??'',
          language:prefs.language??'',text:part},task.signal);
        await play(audio,task.signal);
      }
    } catch (error) {
      if (!task.signal.aborted) setProblem(error instanceof Error ? error.message : String(error));
    } finally {
      if (active.current===task) {active.current=null;setReading(false);}
    }
  }
  return {speak,stop,reading,problem};
}