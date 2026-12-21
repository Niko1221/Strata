import {useEffect, useRef, useState} from 'react';
import {missingSpeechFile, readAloudPath, type ReadAloud} from '../lib/read-aloud';
import {api, synthesizeSpeech} from '../lib/client';
import {currentLanguage, tr} from '../lib/i18n';
import type {LocalModelFolder} from '../lib/types';
import {Btn, Icon} from './ui';

export function SpeechPanel() {
  const [engine,setEngine] = useState<'speech'|'pdd'>('speech');
  const [speechModel,setSpeechModel] = useState(''), [pddModel,setPddModel] = useState('');
  const [irodori,setIrodori] = useState<ReadAloud['irodori']>();
  const [missing,setMissing] = useState<ReadAloud['unavailable']>();
  const [voice,setVoice] = useState('ono_anna');
  const [language,setLanguage] = useState('ja'), [voiceFile,setVoiceFile] = useState('');
  const [text,setText] = useState(''), [url,setUrl] = useState('');
  const [folder,setFolder] = useState<LocalModelFolder | null>(null);
  const [pending,setPending] = useState(false), [error,setError] = useState('');
  const [enabled,setEnabled] = useState(false), [saving,setSaving] = useState(true);
  const ja = currentLanguage()==='ja';
  const pdd = engine==='pdd';
  const pddHint = ja ? 'Irodori-TTS v5 Small PDD 4step の GGUF を選んでください。旧版の 866M MF v4.1 は使えません。'
    : 'Choose an Irodori-TTS v5 Small PDD 4step GGUF. This engine cannot use 866M MF v4.1.';
  const model = pdd ? pddModel : speechModel;
  const setModel = pdd ? setPddModel : setSpeechModel;
  const ready = pdd ? irodori?.available && (model.trim() || irodori.modelConfigured) : model.trim() && voice.trim();
  function voiceSettings() {
    return {engine, model:model.trim(), voice:pdd?'none':voice.trim(),
      voiceFile:pdd?'':voiceFile.trim(), language:pdd?'':language.trim()};
  }
  function showError(cause:unknown) {
    const message = cause instanceof Error ? cause.message : String(cause);
    if (message.startsWith('Choose an Irodori-TTS v5 Small PDD')) return setError(pddHint);
    setError(missingSpeechFile(message)
      ? (ja?'手元にあるモデルまたは音声ファイルを選び直してください。':'Choose an existing local model or voice file.')
      : message);
  }
  useEffect(() => {
    const task=new AbortController();
    api.get<ReadAloud>(readAloudPath,task.signal).then(prefs=>{
      if (task.signal.aborted) return;
      setEnabled(prefs.enabled);
      setIrodori(prefs.irodori);
      setMissing(prefs.unavailable);
      if (prefs.engine==='pdd') {
        setEngine('pdd'); setPddModel(prefs.model??'');
      } else if (prefs.model) {
        setSpeechModel(prefs.model); setVoice(prefs.voice??'speaker');
        setVoiceFile(prefs.voiceFile??''); setLanguage(prefs.language??'');
      }
    }).catch(e=>{if(!task.signal.aborted)showError(e);}).finally(()=>{if(!task.signal.aborted)setSaving(false);});
    return ()=>task.abort();
  },[]);
  async function readReplies(next:boolean) {
    setSaving(true);setError('');
    try {
      const prefs=await api.post<ReadAloud>(readAloudPath,{enabled:next,...voiceSettings()});
      setEnabled(prefs.enabled);
      setMissing(prefs.unavailable);
    } catch(e) {showError(e);} finally {setSaving(false);}
  }
  const active = useRef<AbortController | null>(null);
  useEffect(() => () => { active.current?.abort(); },[]);
  useEffect(() => () => { if (url) URL.revokeObjectURL(url); },[url]);

  async function browse(directory?:string) {
    try {
      setError('');
      setFolder(await api.get<LocalModelFolder>('/api/local-models/browse' + (directory ? '?directory=' + encodeURIComponent(directory) : '')));
    } catch(e) { showError(e); }
  }
  async function generate() {
    if (active.current) return;
    const task = new AbortController();
    active.current = task;
    setPending(true); setError(''); setUrl('');
    try {
      const wav = await synthesizeSpeech({...voiceSettings(),text},task.signal);
      if (!task.signal.aborted) setUrl(URL.createObjectURL(wav));
    } catch(e) {
      if (!task.signal.aborted) showError(e);
    } finally { active.current=null; setPending(false); }
  }
  return <div className="speech-panel">
    {missing && <div className="small" role="status">
      <p>{missing==='pdd'
        ? (ja?'保存したモデルが PDD に対応していないため、読み上げを休止しています。':'Read-aloud is paused because the saved model is incompatible with PDD.')
        : missing==='voice'
        ? (ja?'保存した音声ファイルが見つからないため、読み上げを休止しています。':'Read-aloud is paused because the saved voice file is unavailable.')
        : (ja?'保存したモデルが見つからないため、読み上げを休止しています。':'Read-aloud is paused because the saved model is unavailable.')}
        {' '}{pdd && missing!=='voice' ? pddHint+' ' : ''}{ja?'ファイルを選んだ後、音声設定を適用してください。':'After selecting the file, apply the voice settings.'}</p>
      {pdd && irodori?.available && irodori.modelConfigured && model.trim() &&
        <Btn size="sm" disabled={pending || saving} onClick={()=>{setPddModel('');setError('');}}>
          {ja?'設定済みの Irodori モデルを選ぶ':'Use the configured Irodori model'}
        </Btn>}
    </div>}
    <select className="st-input" aria-label={ja?'音声合成エンジン':'TTS engine'} disabled={pending || saving} value={engine}
      onChange={e=>{setEngine(e.target.value==='pdd'?'pdd':'speech');setFolder(null);setError('');setUrl('');}}>
      <option value="speech">speech.cpp v0.20.0 · CPU</option>
      <option value="pdd">Irodori TTS Windows · PDD · CPU {irodori?.version && 'v'+irodori.version}</option>
    </select>
    {engine==='speech' && <p className="small muted">{tr('Run speech.cpp on CPU with a local TTS GGUF. No model is downloaded.')}</p>}
    {pdd && <div className="small muted" role="status">
      <p>{ja?'日本語をローカルの CPU で合成します。PDD 4ステップの標準音声を使い、参照音声は使いません。'
        :'Generate Japanese speech locally on the CPU with the four-step PDD model and its default voice.'}</p>
      {!irodori?.available
        ? (ja?'Windows x64 用の Irodori を確認できません。自動でインストールすることはありません。'
          :'The verified Windows x64 worker is unavailable. Nothing will be installed automatically.')
        : irodori.modelConfigured
          ? (ja?'エンジンとモデルの設定を検出しました。空欄で設定済みのモデルを使います。'
            :'Windows worker and local model path detected. Leave the field blank to use the configured model.')
          : (ja?'エンジンを確認しました。手元の Irodori-TTS v5 Small PDD 4step GGUF を選んでください。モデルの自動取得は行いません。'
            :'Windows worker detected. Select a local Irodori-TTS v5 Small PDD 4step GGUF. No model is downloaded.')}
    </div>}
    {(!pdd || irodori?.available) && <>
    <div className="speech-path">
      <label>{tr('TTS model')}<input className="st-input" disabled={pending} value={model} placeholder={pdd?(irodori?.modelConfigured?'STRATA_IRODORI_MODEL':'Irodori-TTS-1.3B-PDD-4step-v5-Q8_0.gguf'):'Qwen3-TTS.gguf'} onChange={e=>setModel(e.target.value)}/></label>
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
    </>}
    {engine==='speech' && <><div className="speech-options">
      <label>{tr('Voice')}<input className="st-input" disabled={pending} value={voice} onChange={e=>setVoice(e.target.value)}/></label>
      <label>{tr('Language')}<input className="st-input" disabled={pending} value={language} placeholder={tr('Model default')} onChange={e=>setLanguage(e.target.value)}/></label>
    </div>
    <label>{tr('Voice file for Irodori or Drama 3')}<input className="st-input" disabled={pending} value={voiceFile}
      placeholder=".voice.gguf / .wav" onChange={e=>{setVoiceFile(e.target.value);if(e.target.value && !voiceFile){setLanguage('');setVoice('speaker');}}}/></label>
    </>}
    <div className="speech-actions">
      <label><input type="checkbox" checked={enabled} disabled={saving || (!enabled && !ready)}
        onChange={event=>void readReplies(event.target.checked)}/>{tr('Read local replies aloud')}</label>
      {enabled && <Btn size="sm" disabled={saving || !ready} onClick={()=>void readReplies(true)}>{tr('Apply voice settings')}</Btn>}
    </div>
    {(!pdd || irodori?.available) && <>
    <label>{tr('Text to speak')}<textarea className="st-input" disabled={pending} rows={3} maxLength={2000} value={text} onChange={e=>setText(e.target.value)}/></label>
    <div className="speech-actions">{pending ? <><span role="status">{tr('Generating audio…')}</span><Btn onClick={()=>active.current?.abort()}>{tr('Cancel')}</Btn></> :
      <Btn variant="primary" disabled={!ready || !text.trim()} onClick={()=>void generate()}>{tr('Generate audio')}</Btn>}
      {url && <><audio controls src={url}/><a download="speech.wav" href={url}>{tr('Save WAV')}</a></>}
    </div>
    </>}
    {error && <p className="inline-error small" role="alert">{error}</p>}
  </div>;
}
