import { useEffect, useState } from 'react';
import { api } from '../lib/client';
import { Btn, Select } from './ui';
import { useKept } from '../lib/kept-state';
import { DSV41, museVariant, Q8_BOTH, Q8_DRAFT, Q8_ROUTE } from '../lib/muse-variant';
import { go, newSession, selectRemoteModel, setChatPreferences } from '../lib/store';
import { useMuseChat, phaseName, museControl, museLabel, museTitle, museText as t, runMuse, useMuseRun, type MuseCard } from '../lib/muse-run';

function draftHelp(key: string) {
  if (key === Q8_DRAFT || key === Q8_BOTH) return t('Q8_0 と同じ語彙の提案ファイル、GPU とメモリの設定を確認してください。',
    'Check that the draft uses the Q8_0 vocabulary, then check the GPUs and memory limits.');
  return t('Julietta の提案ファイルと GPU を確認してください。SM 86 または SM 120 の CUDA GPU で、重み全体を VRAM に置く必要があります。',
    'Check the Julietta draft file and GPU. All weights must fit in VRAM on SM 86 or SM 120 CUDA GPUs.');
}

const MUSE_CONTEXTS: readonly number[] = [4096, 8192, 8224, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];
function formatCtxShort(ctx: number) {
  if (ctx >= 1048576 && ctx % 1048576 === 0) return `${ctx / 1048576}M`;
  return ctx >= 1024 && ctx % 1024 === 0 ? `${ctx / 1024}K` : String(ctx);
}
function formatCtxLabel(ctx: number) {
  if (ctx === 8224) return t('8K (8224 · 既定)', '8K (8224 · default)');
  if (ctx >= 1048576 && ctx % 1048576 === 0) return `${ctx / 1048576}M (${ctx.toLocaleString()})`;
  return ctx >= 1024 && ctx % 1024 === 0 ? `${ctx / 1024}K (${ctx.toLocaleString()})` : String(ctx);
}

export function MuseStatus() {
  const run = useMuseRun();
  const chat = useMuseChat();
  if (chat) return <div className="stack" role="status">
    <strong>{museTitle(chat.key)} · {phaseName(chat)}{chat.ctx ? ` · CTX ${formatCtxShort(chat.ctx)}` : ''}{chat.pid && ' · PID '+chat.pid}</strong>
    {chat.cards.map((c,i)=><small key={c.bus ?? c.index}>{i===chat.cards.length-1 ? t("メイン","Main") : t("ヘルパー","Helper")} · GPU {c.index+1} · {c.name} · {c.bus} {c.memoryMiB && ' · '+c.memoryMiB+' MiB · '+c.utilizationPct+'% · '+c.temperatureC+'°C'}</small>)}
    {chat.last && <small>{chat.turns} {t('ターン','turns')} · {t('プリフィル','Prefill')} {chat.last.prefillTps} tok/s · {t('デコード','Decode')} {chat.last.tps} tok/s</small>}
    {chat.phase==='error' && <p className="inline-error">{chat.key === DSV41 ? t('DeepSeek のパック、トークナイザー、GPU の設定を確認してください。','Check the DeepSeek pack, tokenizer and GPUs.') : chat.key.endsWith('-draft') ? draftHelp(chat.key) : t('GPUとモデルの設定を確認してください。','Check GPU and model settings.')}</p>}
  </div>;
  if (!run) return null;
  const r = run.result;
  return <div className="stack" role="status" aria-live="polite">
    <strong>{museTitle(run.key)} · {run.busy ? t('読み込み・推論中','Running') : run.error ? t('実行失敗','Failed') : t('実行完了','Completed')}</strong>
    <div className="small muted">{run.cards.map(c => 'GPU ' + (c.index+1) + ' · ' + c.name + (c.bus ? ' ('+c.bus+')' : '')).join(' → ')}</div>
    {run.error && <p className="inline-error">{run.key === DSV41 ? t('DeepSeek のパックとGPUを確認してください。','Check the DeepSeek pack and GPUs.') : run.key.endsWith('-draft') ? draftHelp(run.key) : t('GPUの選択、空きメモリ、モデルとQSAの設定を確認してください。','Check GPU selection, free memory, model and QSA settings.')}</p>}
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
  const regularQsa = useKept('muse.qsa',true);
  const q8Qsa = useKept('muse.qsa.q8_0',true);
  const [only, setOnly] = useKept('muse.only',false);
  const [ram, setRam] = useKept('muse.ram','');
  const [vram, setVram] = useKept('muse.vram','');
  const [ctx, setCtx] = useKept<number>('muse.ctx', 8224);
  const [propose, setDraft] = useKept('muse.draft',false);
  const {variants, variant, q8, routed, available, draft, key} = museVariant(options, chosen, propose);
  const [qsa, setQsa] = q8 ? q8Qsa : regularQsa;
  const deepseek = variant === DSV41;
  const [pack, setPack] = useState<{loadable:boolean; missing:number; short:number} | 'error' | null>(null);
  const [attempt, setAttempt] = useState(0);
  const safeCtx = MUSE_CONTEXTS.includes(ctx) ? ctx : 8224;
  const selection = deepseek ? {cards,qsa:false,vramOnly:false,ram:null,vram:null,ctx:safeCtx} : { cards, qsa, vramOnly:only, ram:!only && ram ? Number(ram) : null, vram:vram ? Number(vram) : null, ctx:safeCtx };
  const chat = useMuseChat();
  const busy = !!run?.busy || blocked || !!chat;
  useEffect(() => {
    setPack(null);
    if (!deepseek || busy) return;
    const request = new AbortController();
    api.post<{loadable:boolean; missing:number; short:number}>('/api/muse/dsv41/info', {}, request.signal)
      .then(result => { if (!request.signal.aborted) setPack(result); })
      .catch(() => { if (!request.signal.aborted) setPack('error'); });
    return () => request.abort();
  }, [deepseek, attempt, busy]);
  const valid = (s:string) => !s || (/^[1-9]\d*$/.test(s) && Number(s) <= 1048576);
  const budgetOk = deepseek || (valid(vram) && (only || valid(ram)));
  const gpuOk = cards.length >= 1 && cards.length <= 2;
  const canRun = !busy && gpuOk && budgetOk && options.includes(key) && (!deepseek || (pack !== null && pack !== 'error' && pack.loadable));
  const draftLabel = t('Julietta で次のトークンを提案','Propose tokens with Julietta');
  return <div className="stack">
    <label className="input-field"><span>{t('バージョン','Version')}</span>
      <Select ariaLabel={t('Museのバージョン','Muse version')} value={variant} disabled={busy}
        options={variants.map(value => ({value,label:museLabel(value)}))} onChange={value=>{choose(value);setDraft(false);}}/></label>
    <label className="input-field"><span>{t('コンテキスト長 (CTX)','Context length (CTX)')}</span>
      <Select ariaLabel={t('Museのコンテキスト長','Muse context length')} value={String(safeCtx)} disabled={busy}
        options={MUSE_CONTEXTS.map(value => ({value:String(value),label:formatCtxLabel(value)}))}
        onChange={value=>setCtx(Number(value))}/></label>
    {deepseek && <div className="stack">
      <small>{t('統合エンジンで DeepSeek V4.1 Flash 1214 の専用パックと語彙を使います。Muse 用の QSA と Julietta は適用されません。',
        'The integrated engine uses the DeepSeek V4.1 Flash 1214 pack and tokenizer. Muse QSA and Julietta settings do not apply.')}</small>
      {!busy && <div role="status" className="small">
        {!pack ? t('パックの構成を確認しています…','Checking pack files…') :
          pack === 'error' ? t('パック情報を取得できません。エンジンと設定先を確認してください。','Cannot inspect the pack. Check the engine and configured path.') :
          pack.loadable ? t('必要なファイルを確認しました。','Required files found.') :
          t(`読み込み不可。見つからないファイル ${pack.missing} 件、サイズ不足 ${pack.short} 件。パックとトークナイザーを確認してください。`,
            `Cannot load. Missing files ${pack.missing}, incomplete files ${pack.short}. Check the pack and tokenizer.`)}
      </div>}
      {!busy && pack && <div><Btn onClick={()=>setAttempt(n=>n+1)}>{t('ファイルを再確認','Recheck files')}</Btn></div>}
    </div>}
    {variant === 'julietta' && <small>{t('第1層だけ3つのエキスパートを使う研究機能です。','Experimental three-expert routing on layer 0 only.')}</small>}
    {variant === Q8_ROUTE && <small>{t('Julietta が第1層の処理順を決めます。4つのエキスパートをすべて使います。',
      'Julietta orders all four experts in layer 0. Every expert runs.')}</small>}
    {q8 && <small>{t('QSA は既定でオンです。Q8_0 の重みが VRAM に収まらない場合は、上級設定で RAM の上限を指定できます。',
      'QSA is on by default. If Q8_0 exceeds VRAM, set the RAM limit in Expert settings.')}</small>}
    {!gpuOk && <p className="inline-error">{t('NVIDIA GPUを1枚または2枚選んでください。','Select one or two NVIDIA GPUs.')}</p>}
    {!deepseek && (expert || draft) && <section className="stack" id="native-expert-settings">
      <h2 className="h4">{t('上級設定','Expert settings')}</h2>
      <div className="stack">
        <label className="native-toggle"><strong>{draftLabel}</strong>
          <button className="st-toggle" role="switch" disabled={busy || (!available && !draft)}
            aria-checked={draft} aria-label={draftLabel} aria-describedby="muse-draft-help" onClick={()=>{choose(variant);setDraft(!draft);}}/></label>
        <small id="muse-draft-help" className={draft && !available ? 'inline-error' : 'muted'}>
          {routed && !q8 ? t('Julietta Top-3 とトークン提案は同時に使えません。','Token proposals cannot be combined with Julietta Top-3.')
            : q8 && !available ? t('Q8_0 と同じ語彙を確認した提案ファイルの絶対パスを STRATA_MUSE_JULIETTA_Q8_DRAFT に設定してください。',
              'Set STRATA_MUSE_JULIETTA_Q8_DRAFT to the absolute path of a draft verified for the Q8_0 vocabulary.')
            : q8 && routed ? t('4つすべてのエキスパートを使いながら、Julietta のトークン提案も併用できます。',
              'Use Julietta token proposals while all four experts remain active.')
            : q8 ? t('同じ語彙の Julietta がトークンを提案し、Q8_0 が各候補を貪欲法で検証します。',
              'Julietta proposes tokens using the same vocabulary. Q8_0 verifies them with greedy decoding.')
            : !available ? t('ホストの STRATA_MUSE_JULIETTA_DRAFT に提案ファイルの絶対パスを設定してください。',
              'Set STRATA_MUSE_JULIETTA_DRAFT on the host to the absolute path of the draft file.')
            : t('Muse が提案を検証します。設定済みの Engram も使えます。SM 86 または SM 120 の GPU に全重みが収まる必要があります。',
              'Muse verifies each proposal, including an optional Engram reader. All weights must fit in VRAM on SM 86 or SM 120 GPUs.')}
        </small>
      </div>
      {expert && <>{[[t('QSAインデックスを使用','Use QSA index'),qsa,setQsa],[t('重みをVRAMに常駐','Keep weights in VRAM'),only,setOnly]].map(([label,value,set]) =>
        <label key={String(label)} className="native-toggle"><strong>{String(label)}</strong>
          <button className="st-toggle" role="switch" disabled={busy} aria-checked={!!value} aria-label={String(label)}
            onClick={() => (set as (v:boolean)=>void)(!value)}/></label>)}
      <div className="native-field-grid">
        <label className="input-field"><span>{t('VRAM上限','VRAM budget')} (MiB)</span><input className="st-input" type="number" min="1" disabled={busy} value={vram} placeholder={t('自動','Automatic')} onChange={e=>setVram(e.target.value)}/></label>
        <label className="input-field"><span>{t('RAM上限','RAM budget')} (MiB)</span><input className="st-input" type="number" min="1" disabled={busy || only} value={ram} placeholder={only ? '—' : t('既定値','Default')} onChange={e=>setRam(e.target.value)}/></label>
      </div>
      {!budgetOk && <small className="inline-error">{t('上限は1〜1048576の整数で入力してください。','Enter 1–1048576 MiB.')}</small>}
      </>}
    </section>}
    <small>{t('常駐中のモデルを通常チャットで使います。テキスト専用、出力は最大128トークンです。','The resident model handles local text chats. Up to 128 output tokens.')}</small>
    <div className="native-model-actions">
      {chat ? <><Btn disabled={chat.phase==='stopping'} onClick={()=>void museControl('stop')}>{t('停止して解放','Unload')}</Btn>
        <Btn variant="primary" disabled={chat.phase!=='ready'} onClick={()=>{
          const s=newSession(); selectRemoteModel(null); setChatPreferences(s.id,{remoteModel:null,agent:false,useTools:false}); go('chat',s.id);
        }}>{t('チャットを開く','Open chat')}</Btn></> :
        <Btn variant="primary" disabled={!canRun} onClick={()=>void museControl('start',key,selection)}>{t('読み込んで常駐','Load for chat')}</Btn>}
    </div>
    <label className="input-field"><span>{t('テキスト補完（任意）','Text completion (optional)')}</span>
      <textarea className="st-input" rows={3} style={{height:'auto',resize:'vertical'}} value={prompt} maxLength={12000} disabled={busy}
        onChange={e=>setPrompt(e.target.value)} placeholder={t('空欄でベンチマークを実行','Leave empty for the benchmark')}/></label>
    <small className="muted">{prompt ? t(`入力は最大${Math.max(1, safeCtx - 32)}トークン、出力は32トークンです。`, `Up to ${Math.max(1, safeCtx - 32)} input tokens and 32 output tokens.`) : t('入力2トークン、出力4トークンの動作確認です。','Quick check with two input and four output tokens.')}</small>
    <div className="native-model-actions"><Btn onClick={onMonitor}>{t('モニター','Monitor')}</Btn>
      <Btn variant="primary" disabled={!canRun}
        onClick={()=>void runMuse(key,prompt,selection)}>
        {run?.busy ? t('実行中…','Running…') : museLabel(key)+t('を実行',' · Run')}</Btn></div>
    <MuseStatus/>
  </div>;
}
