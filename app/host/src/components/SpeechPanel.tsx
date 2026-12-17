import {useEffect, useRef, useState} from 'react';
import {readAloudPath, type ReadAloud} from '../lib/read-aloud';
import {api, synthesizeSpeech} from '../lib/client';
import {tr} from '../lib/i18n';
import type {LocalModelFolder} from '../lib/types';
import {Btn, Icon} from './ui';

export function SpeechPanel() {
  const [engine,setEngine] = useState<'speech'|'pdd'>('speech');
  const [model,setModel] = useState(''), [voice,setVoice] = useState('ono_anna');
  const [language,setLanguage] = useState('ja'), [voiceFile,setVoiceFile] = useState('');
  const [text,setText] = useState(''), [url,setUrl] = useState('');
  const [folder,setFolder] = useState<LocalModelFolder | null>(null);
  const [pending,setPending] = useState(false), [error,setError] = useState('');
  const [enabled,setEnabled] = useState(false), [saving,setSaving] = useState(true);
  useEffect(() => {
    const task=new AbortController();
    api.get<ReadAloud>(readAloudPath,task.signal).then(prefs=>{
      if (task.signal.aborted) return;
      setEnabled(prefs.enabled);
      if(prefs.model) {setEngine(prefs.engine??'speech');setModel(prefs.model);setVoice(prefs.voice??'speaker');setVoiceFile(prefs.voiceFile??'');setLanguage(prefs.language??'');}
    }).catch(e=>{if(!task.signal.aborted)setError(String(e));}).finally(()=>{if(!task.signal.aborted)setSaving(false);});
    return ()=>task.abort();
  },[]);
  async function readReplies(next:boolean) {
    setSaving(true);setError('');
    try {
      const prefs=await api.post<ReadAloud>(readAloudPath,{enabled:next,engine,model:model.trim(),voice:voice.trim(),voiceFile:voiceFile.trim(),language:language.trim()});
      setEnabled(prefs.enabled);
    } catch(e) {setError(String(e));} finally {setSaving(false);}
  }
  const active = useRef<AbortController | null>(null);
  useEffect(() => () => { active.current?.abort(); },[]);
  useEffect(() => () => { if (url) URL.revokeObjectURL(url); },[url]);

  async function browse(directory?:string) {
    try {
      setError('');
      setFolder(await api.get<LocalModelFolder>('/api/local-models/browse' + (directory ? '?directory=' + encodeURIComponent(directory) : '')));
    } catch(e) { setError(String(e)); }
  }
  async function generate() {
    if (active.current) return;
    const task = new AbortController();
    active.current = task;
    setPending(true); setError(''); setUrl('');
    try {
      const wav = await synthesizeSpeech({engine,model:model.trim(),voice:voice.trim(),voiceFile:voiceFile.trim(),language:language.trim(),text},task.signal);
      if (!task.signal.aborted) setUrl(URL.createObjectURL(wav));
    } catch(e) {
      if (!task.signal.aborted) setError(e instanceof Error ? e.message : String(e));
    } finally { active.current=null; setPending(false); }
  }
  return <div className="speech-panel">
    <select className="st-input" aria-label="TTS engine" disabled={pending || saving} value={engine}
      onChange={e=>setEngine(e.target.value==='pdd'?'pdd':'speech')}>
      <option value="speech">speech.cpp v0.19.0 · CPU</option>
      <option value="pdd">Irodori PDD · CPU · 4 steps · voice: none</option>
    </select>
    {engine==='speech' && <p className="small muted">{tr('Run speech.cpp on CPU with a local TTS GGUF. No model is downloaded.')}</p>}
    <div className="speech-path">
      <label>{tr('TTS model')}<input className="st-input" disabled={pending} value={model} placeholder={engine==='pdd'?'Irodori-TTS-1.3B-PDD-4step-v5-Q8_0.gguf':'Qwen3-TTS.gguf'} onChange={e=>setModel(e.target.value)}/></label>
      <Btn icon="folder" disabled={pending} onClick={()=>folder ? setFolder(null) : void browse()}>{tr(folder?'Close':'Browse')}</Btn>
    </div>
    {folder && <div className="local-model-browser">
      <div className="local-model-browser__navigation"><div>
        {folder.shortcuts.map(s=><Btn key={s.path} size="sm" disabled={pending} onClick={()=>void browse(s.path)}>{tr(s.name)}</Btn>)}
      </div><Btn size="sm" disabled={!folder.parent || pending} onClick={()=>void browse(folder.parent!)}>{tr('Up a folder')}</Btn></div>
      <small className="muted">{folder.directory}</small>
      <div className="local-model-browser__list">
        {folder.entries.filter(e=>e.kind==='folder'||/\.gguf$/i.test(e.name)).map(entry=>
          <button type="button" className="local-model-file" key={entry.path} disabled={pending} onClick={()=>{
            if(entry.kind==='folder')void browse(entry.path);
            else {setModel(entry.path);setFolder(null);}
          }}><Icon name={entry.kind==='folder'?'folder':'model-file'} size={16}/><span>{entry.name}</span></button>)}
      </div>
    </div>}
    {engine==='speech' && <><div className="speech-options">
      <label>{tr('Voice')}<input className="st-input" disabled={pending} value={voice} onChange={e=>setVoice(e.target.value)}/></label>
      <label>{tr('Language')}<input className="st-input" disabled={pending} value={language} placeholder={tr('Model default')} onChange={e=>setLanguage(e.target.value)}/></label>
    </div>
    <label>{tr('Voice file for Irodori or Drama 3')}<input className="st-input" disabled={pending} value={voiceFile}
      placeholder=".voice.gguf / .wav" onChange={e=>{setVoiceFile(e.target.value);if(e.target.value && !voiceFile){setLanguage('');setVoice('speaker');}}}/></label>
    </>}
    <div className="speech-actions">
      <label><input type="checkbox" checked={enabled} disabled={saving || (!enabled && !model.trim())}
        onChange={event=>void readReplies(event.target.checked)}/>{tr('Read local replies aloud')}</label>
      {enabled && <Btn size="sm" disabled={saving || !model.trim()} onClick={()=>void readReplies(true)}>{tr('Apply voice settings')}</Btn>}
    </div>
    <label>{tr('Text to speak')}<textarea className="st-input" disabled={pending} rows={3} maxLength={2000} value={text} onChange={e=>setText(e.target.value)}/></label>
    <div className="speech-actions">{pending ? <><span role="status">{tr('Generating audio…')}</span><Btn onClick={()=>active.current?.abort()}>{tr('Cancel')}</Btn></> :
      <Btn variant="primary" disabled={!model.trim() || (engine==='speech' && !voice.trim()) || !text.trim()} onClick={()=>void generate()}>{tr('Generate audio')}</Btn>}
      {url && <><audio controls src={url}/><a download="speech.wav" href={url}>{tr('Save WAV')}</a></>}
    </div>
    {error && <p className="inline-error small" role="alert">{error}</p>}
  </div>;
}