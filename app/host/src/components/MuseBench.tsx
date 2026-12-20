import { Btn, Select } from './ui';
import { useKept } from '../lib/kept-state';
import { go, newSession, selectRemoteModel, setChatPreferences } from '../lib/store';
import { useMuseChat, phaseName, museControl, museLabel, museText as t, runMuse, useMuseRun, type MuseCard } from '../lib/muse-run';

export function MuseStatus() {
  const run = useMuseRun();
  const chat = useMuseChat();
  if (chat) return <div className="stack" role="status">
    <strong>Muse-Glimmer · {museLabel(chat.key)} · {phaseName(chat)} {chat.pid && ' · PID '+chat.pid}</strong>
    {chat.cards.map((c,i)=><small key={c.bus ?? c.index}>{i===chat.cards.length-1 ? t("メイン","Main") : t("ヘルパー","Helper")} · GPU {c.index+1} · {c.name} · {c.bus} {c.memoryMiB && ' · '+c.memoryMiB+' MiB · '+c.utilizationPct+'% · '+c.temperatureC+'°C'}</small>)}
    {chat.last && <small>{chat.turns} {t('ターン','turns')} · {t('プリフィル','Prefill')} {chat.last.prefillTps} tok/s · {t('デコード','Decode')} {chat.last.tps} tok/s</small>}
    {chat.phase==='error' && <p className="inline-error">{t('GPUとモデルの設定を確認してください。','Check GPU and model settings.')}</p>}
  </div>;
  if (!run) return null;
  const r = run.result;
  return <div className="stack" role="status" aria-live="polite">
    <strong>Muse-Glimmer 1.5 30B · {museLabel(run.key)} · {run.busy ? t('読み込み・推論中','Running') : run.error ? t('実行失敗','Failed') : t('実行完了','Completed')}</strong>
    <div className="small muted">{run.cards.map(c => 'GPU ' + (c.index+1) + ' · ' + c.name + (c.bus ? ' ('+c.bus+')' : '')).join(' → ')}</div>
    {run.error && <p className="inline-error">{t('GPUの選択、空きメモリ、モデルとQSAの設定を確認してください。','Check GPU selection, free memory, model and QSA settings.')}</p>}
    {r && <><div className="small num">{t('プリフィル','Prefill')} {r.prefill_tps ?? '—'} tok/s　{t('デコード','Decode')} {r.decode_tps ?? '—'} tok/s</div>
      {r.text !== undefined ? <p style={{whiteSpace:'pre-wrap',overflowWrap:'anywhere'}}>{r.text}</p> : <small>{t('出力トークンID','Token IDs')}　{r.tokens.join(', ')}</small>}</>}
  </div>;
}

export function MuseBench({ options, cards, expert, blocked, onMonitor }: {
  options:string[]; cards:MuseCard[]; expert:boolean; blocked:boolean; onMonitor:()=>void;
}) {
  const run = useMuseRun();
  const [chosen, choose] = useKept('muse.variant','moe4');
  const [prompt, setPrompt] = useKept('muse.prompt','');
  const [qsa, setQsa] = useKept('muse.qsa',true);
  const [only, setOnly] = useKept('muse.only',false);
  const [ram, setRam] = useKept('muse.ram','');
  const [vram, setVram] = useKept('muse.vram','');
  const key = options.includes(chosen) ? chosen : options[0];
  const chat = useMuseChat();
  const busy = !!run?.busy || blocked || !!chat;
  const valid = (s:string) => !s || (/^[1-9]\d*$/.test(s) && Number(s) <= 1048576);
  const budgetOk = valid(vram) && (only || valid(ram));
  const gpuOk = cards.length >= 1 && cards.length <= 2;
  return <div className="stack">
    <label className="input-field"><span>{t('バージョン','Version')}</span>
      <Select ariaLabel={t('Museのバージョン','Muse version')} value={key} disabled={busy}
        options={options.map(value => ({value,label:museLabel(value)}))} onChange={choose}/></label>
    {key === 'julietta' && <small>{t('第1層だけ3つのエキスパートを使う研究機能です。','Experimental three-expert routing on layer 0 only.')}</small>}
    {!gpuOk && <p className="inline-error">{t('NVIDIA GPUを1枚または2枚選んでください。','Select one or two NVIDIA GPUs.')}</p>}
    {expert && <section className="stack" id="native-expert-settings">
      <h2 className="h4">{t('上級設定','Expert settings')}</h2>
      {[[t('QSAインデックスを使用','Use QSA index'),qsa,setQsa],[t('重みをVRAMに常駐','Keep weights in VRAM'),only,setOnly]].map(([label,value,set]) =>
        <label key={String(label)} className="native-toggle"><strong>{String(label)}</strong>
          <button className="st-toggle" role="switch" disabled={busy} aria-checked={!!value} aria-label={String(label)}
            onClick={() => (set as (v:boolean)=>void)(!value)}/></label>)}
      <div className="native-field-grid">
        <label className="input-field"><span>{t('VRAM上限','VRAM budget')} (MiB)</span><input className="st-input" type="number" min="1" disabled={busy} value={vram} placeholder={t('自動','Automatic')} onChange={e=>setVram(e.target.value)}/></label>
        <label className="input-field"><span>{t('RAM上限','RAM budget')} (MiB)</span><input className="st-input" type="number" min="1" disabled={busy || only} value={ram} placeholder={only ? '—' : t('既定値','Default')} onChange={e=>setRam(e.target.value)}/></label>
      </div>
      {!budgetOk && <small className="inline-error">{t('上限は1〜1048576の整数で入力してください。','Enter 1–1048576 MiB.')}</small>}
    </section>}
    <small>{t('常駐中はローカルの通常チャットでMuseを使います。テキスト専用、出力は最大128トークンです。','Resident Muse handles local text chats. Up to 128 output tokens.')}</small>
    <div className="native-model-actions">
      {chat ? <><Btn disabled={chat.phase==='stopping'} onClick={()=>void museControl('stop')}>{t('停止して解放','Unload')}</Btn>
        <Btn variant="primary" disabled={chat.phase!=='ready'} onClick={()=>{
          const s=newSession(); selectRemoteModel(null); setChatPreferences(s.id,{remoteModel:null,agent:false,useTools:false}); go('chat',s.id);
        }}>{t('チャットを開く','Open chat')}</Btn></> :
        <Btn variant="primary" disabled={busy || !key || !gpuOk || !budgetOk} onClick={()=>void museControl('start',key,{cards,qsa,vramOnly:only,ram:ram ? Number(ram):null,vram:vram ? Number(vram):null})}>{t('読み込んで常駐','Load for chat')}</Btn>}
    </div>
    <label className="input-field"><span>{t('テキスト補完（任意）','Text completion (optional)')}</span>
      <textarea className="st-input" rows={3} style={{height:'auto',resize:'vertical'}} value={prompt} maxLength={12000} disabled={busy}
        onChange={e=>setPrompt(e.target.value)} placeholder={t('空欄でベンチマークを実行','Leave empty for the benchmark')}/></label>
    <small className="muted">{prompt ? t('入力は最大8192トークン、出力は32トークンです。','Up to 8192 input tokens and 32 output tokens.') : t('入力2トークン、出力4トークンの動作確認です。','Quick check with two input and four output tokens.')}</small>
    <div className="native-model-actions"><Btn onClick={onMonitor}>{t('モニター','Monitor')}</Btn>
      <Btn variant="primary" disabled={busy || !key || !gpuOk || !budgetOk}
        onClick={()=>void runMuse(key,prompt,{cards,qsa,vramOnly:only,ram:ram ? Number(ram):null,vram:vram ? Number(vram):null})}>
        {run?.busy ? t('実行中…','Running…') : museLabel(key)+t('を実行',' · Run')}</Btn></div>
    <MuseStatus/>
  </div>;
}
