import { tr } from '../lib/i18n';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { Icon, type IconName } from './ui';
import { contextTokens } from '../lib/experience';
import { ContextRing } from './ContextRing';
import { Popover } from './Popover';
import { chatMetrics, compactTokens, elapsed } from '../lib/chat-metrics';
import { useStore } from '../lib/store';
import { chosenRemote } from '../lib/composer-model';
import { Num } from './Num';
import { refreshNative, useNative } from '../lib/native';
import type { Session } from '../lib/types';
import { api } from '../lib/client';
import { roomBeforeSummary, type CompactionModel } from '../lib/compaction-room';
function Chip({ icon, visual, label, live, title, children }: {
    icon?: IconName;
    /** The same words with the number as a moving element (the plain `label` stays for assistive technology). */
    live?: ReactNode;
    visual?: ReactNode;
    label: string;
    title: string;
    children: ReactNode;
}) {
    const [open, setOpen] = useState(false);
    const ref = useRef<HTMLButtonElement>(null);
    return <><button ref={ref} className="telemetry__chip" aria-label={tr("{0} \u2014 show details", [title])} aria-description={tr(label)} aria-haspopup="dialog" aria-expanded={open} onClick={() => setOpen(v => !v)}>{tr(visual ?? (icon ? <Icon name={icon} size={14}/> : null))}{live ?? tr(label)}</button>{tr(open ? <Popover anchor={ref.current} title={tr(title)} onClose={() => setOpen(false)} above>{tr(children)}</Popover> : null)}</>;
}
function Row({ label, value }: {
    label: string;
    value: ReactNode;
}) { return <div className="telepop__row"><span className="telepop__label">{tr(label)}</span><span className="telepop__value num">{tr(value)}</span></div>; }
export function ChatTelemetry({ session }: {
    session: Session | null;
}) {
    const monitor = useStore(s => s.monitor);
    const hardware = useStore(s => s.hardware);
    const engine = useStore(s => s.engine);
    // The context shown is the one the loaded model runs with (the engine's own --max-context), not a catalog or settings default.
    const native = useNative();
    const running = native?.instances.find(i => i.id === native.defaultId && i.status === 'ready') ?? native?.instances.find(i => i.status === 'ready');
    const runningContext = running ? Number(running.metrics?.engine?.max_context) || running.context || undefined : undefined;
    // While a reply is being written the durations keep counting once a second; the readings come from the Monitor's own stream.
    const [now, setNow] = useState(() => Date.now());
    const working = !!session?.messages.some(x => x.streaming);
    useEffect(() => { if (!working) return; setNow(Date.now()); const t = setInterval(() => setNow(Date.now()), 1000); return () => clearInterval(t); }, [working]);
    const remoteContext = useStore(s => chosenRemote(s.providers, s.remoteModel)?.model.contextMax);
    const m = chatMetrics(session, monitor, runningContext ?? (engine ? contextTokens(engine.beginner.contextLength) : undefined), now, remoteContext);
    // #5091: where the assistant starts summarising older messages by itself, from the host (the figure the agent decides on), shown beside the room left.
    const [compaction, setCompaction] = useState<CompactionModel | null>(null);
    useEffect(() => {
        let alive = true;
        api.get<{ model?: CompactionModel | null }>('/api/agent/compaction').then(v => { if (alive) setCompaction(v?.model ?? null); }).catch(() => { if (alive) setCompaction(null); });
        return () => { alive = false; };
    }, [m.max]);
    // The host's figure is for the local model that answers now; a chat on a cloud or API model is summarised by that route's own rules, so it gets no row.
    const remoteChat = session?.messages.filter(x => x.role === 'assistant').at(-1)?.remoteModel === true;
    const room = roomBeforeSummary(m.used, m.max, remoteChat ? null : compaction);
    const speed = m.speed;
    if (!m.hasReplies)
        return null;
    const int = (n: number) => String(Math.round(n));
    const PLACE = '';
    /** A translated sentence with its number as a moving element: the words around the number keep the language's own order. */
    const around = (template: string, before: string, node: ReactNode, after = '') => { const [head, tail = ''] = tr(template, [before, PLACE, after]).split(PLACE); return <>{head}{node}{tail}</>; };
    const approx = m.estimated ? tr('≈ ') : tr('');
    const dur = (n: number) => elapsed(n);
    // Use the catalogued template for both labels; inferring a template from
    // another template can treat its literal placeholders as captured values.
    const lastReply = m.streaming ? tr('') : tr(' · last reply');
    const liveSpeed = around('{0}{1} tok/s{2}', approx, <Num value={speed} format={int}/>, lastReply);
    const hw = monitor?.hardware;
    const nhw = running?.metrics?.hardware;
    const toGb = (b: unknown) => (typeof b === 'number' && Number.isFinite(b) && b >= 0 ? b / 1024 ** 3 : null);
    const cpuLoad = (typeof nhw?.cpu_pct === 'number' ? nhw.cpu_pct : typeof nhw?.cpu === 'number' ? nhw.cpu : null) ?? hw?.cpuLoad ?? null;
    const gpuLoad = (typeof nhw?.gpu_util === 'number' ? nhw.gpu_util : null) ?? hw?.gpuLoad ?? null;
    const vramUsedGb = toGb(nhw?.gpu_mem_used) ?? hw?.vramUsedGb ?? null;
    const vramTotalGb = toGb(nhw?.gpu_mem_total) || hw?.vramTotalGb || hardware?.accelerator?.usableVramGb || 0;
    const ramUsedGb = toGb(nhw?.ram_used) ?? hw?.ramUsedGb ?? hardware?.memory?.usedGb ?? null;
    const ramTotalGb = toGb(nhw?.ram_total) || hw?.ramTotalGb || hardware?.memory?.totalGb || 0;
    const gpuTempC = (typeof nhw?.gpu_temp === 'number' ? nhw.gpu_temp : null) ?? hw?.gpuTempC ?? null;
    const hasSystemMetrics = cpuLoad !== null || gpuLoad !== null || vramUsedGb !== null || vramTotalGb > 0 || ramUsedGb !== null || ramTotalGb > 0;
    const fmtGb = (used: number | null, total: number) => used !== null && total > 0 ? `${used.toFixed(1)}/${Math.round(total)} GB` : total > 0 ? `${Math.round(total)} GB` : tr('—');
    const cpuChip = cpuLoad !== null ? `${Math.round(cpuLoad)}%` : tr('—');
    const gpuChip = gpuLoad !== null ? `${Math.round(gpuLoad)}%` : tr('—');
    const vramChip = fmtGb(vramUsedGb, vramTotalGb);
    const ramChip = fmtGb(ramUsedGb, ramTotalGb);
    return <div className="telemetry xs muted" aria-label={tr("Chat statistics")}>
    <Chip icon="gauge" label={tr("{0}{1} tok/s{2}", [approx, speed === null ? tr('—') : Math.round(speed), lastReply])} live={liveSpeed} title={tr("Session statistics")}>{tr(m.estimated ? <p className="xs muted">{tr("Live estimate from response length and elapsed time. Final usage comes from the engine.")}</p> : null)}<Row label={tr("Thinking time")} value={<Num value={m.thinkMs} format={dur}/>}/><Row label={tr("Writing time")} value={<Num value={m.writeMs} format={dur}/>}/><Row label={tr("Tool time")} value={<Num value={m.toolMs} format={dur}/>}/><Row label={tr("Average time to first token")} value={m.ttft === null ? tr('Not reported') : <Num value={m.ttft} format={dur}/>}/><Row label={tr("Latest response speed")} value={speed === null ? tr('Not reported') : <>{<Num value={speed} format={int}/>}{tr(' tokens/s')}</>}/><Row label={tr("Prompt reading")} value={m.promptSpeed === null ? tr('Not reported') : <>{<Num value={m.promptSpeed} format={int}/>}{tr(' tokens/s')}</>}/><Row label={tr("Turns / tool calls")} value={<><Num value={m.turns} format={int}/> / <Num value={m.steps} format={int}/></>}/></Chip>
    <Chip icon="memory" label={tr("{0}{1} total tokens", [approx, compactTokens(m.total)])} live={around("{0}{1} total tokens", approx, <Num value={m.total} format={compactTokens}/>)} title={tr("Token usage")}><Row label={tr("Total in this chat")} value={<Num value={m.total} format={compactTokens}/>}/><Row label={tr("Input tokens")} value={<Num value={m.input} format={compactTokens}/>}/><Row label={tr("Output tokens")} value={<Num value={m.output} format={compactTokens}/>}/></Chip>
    <Chip visual={<ContextRing percent={m.pct}/>} label={tr(m.pct === null ? '—' : `${Math.round(m.pct)}% of context`)} live={m.pct === null ? undefined : <><Num value={m.pct} format={int}/>{tr('% of context')}</>} title={tr("Context length")}><Row label={tr("Context used")} value={m.pct === null ? tr('Not reported') : <><Num value={m.pct} format={int}/>%</>}/><div className="context-meter" role="meter" aria-label={tr("Context window used")} aria-valuemin={0} aria-valuemax={100} aria-valuenow={m.pct ?? undefined}><span style={{ width: `${m.pct ?? 0}%` }}/></div><Row label={tr("Current context")} value={<Num value={m.used} format={compactTokens}/>}/><Row label={tr("Context limit")} value={<Num value={m.max} format={compactTokens}/>}/><Row label={tr("Space remaining")} value={m.used !== null && m.max !== null ? <Num value={Math.max(0, m.max - m.used)} format={compactTokens}/> : '—'}/>{tr(room !== null ? <Row label={tr("Room left before older messages are summarized")} value={<Num value={room} format={compactTokens}/>}/> : null)}</Chip>
    {tr(hasSystemMetrics ? <Chip icon="activity" label={tr("CPU {0} · GPU {1} · VRAM {2} · RAM {3}", [cpuChip, gpuChip, vramChip, ramChip])} title={tr("System load")}><Row label={tr("CPU load")} value={cpuLoad === null ? tr('Not reported') : `${Math.round(cpuLoad)}%`}/><Row label={tr("GPU load")} value={gpuLoad === null ? tr('Not reported') : `${Math.round(gpuLoad)}%`}/><Row label={tr("VRAM used")} value={vramUsedGb !== null && vramTotalGb > 0 ? `${vramUsedGb.toFixed(1)} / ${vramTotalGb.toFixed(1)} GB` : vramTotalGb > 0 ? `${vramTotalGb.toFixed(1)} GB` : tr('Not reported')}/><Row label={tr("System RAM")} value={ramUsedGb !== null && ramTotalGb > 0 ? `${ramUsedGb.toFixed(1)} / ${ramTotalGb.toFixed(1)} GB` : ramTotalGb > 0 ? `${ramTotalGb.toFixed(1)} GB` : tr('Not reported')}/>{tr(gpuTempC !== null ? <Row label={tr("GPU temperature")} value={`${Math.round(gpuTempC)}°C`}/> : null)}</Chip> : null)}
  </div>;
}

export function HeaderContextMeter({ session }: { session: Session | null }) {
    const [open, setOpen] = useState(false);
    const ref = useRef<HTMLButtonElement>(null);
    const monitor = useStore(s => s.monitor);
    const hardware = useStore(s => s.hardware);
    const engine = useStore(s => s.engine);
    const native = useNative();
    const running = native?.instances.find(i => i.id === native.defaultId && i.status === 'ready') ?? native?.instances.find(i => i.status === 'ready');
    const runningContext = running ? Number(running.metrics?.engine?.max_context) || running.context || undefined : undefined;
    const [now, setNow] = useState(() => Date.now());
    const working = !!session?.messages.some(x => x.streaming);
    useEffect(() => {
        if (!working) return;
        setNow(Date.now());
        const t = setInterval(() => {
            setNow(Date.now());
        }, 1000);
        return () => clearInterval(t);
    }, [working]);
    useEffect(() => {
        if (!open) return;
        void refreshNative();
        if (!working) return;
        const t = setInterval(() => {
            void refreshNative();
        }, 700);
        return () => clearInterval(t);
    }, [open, working]);
    const remoteContext = useStore(s => chosenRemote(s.providers, s.remoteModel)?.model.contextMax);
    const m = chatMetrics(session, monitor, runningContext ?? (engine ? contextTokens(engine.beginner.contextLength) : undefined), now, remoteContext);
    if (m.max === null && !m.hasReplies)
        return null;
    const int = (n: number) => String(Math.round(n));
    const fmtTps = (n: number) => (n >= 100 ? String(Math.round(n)) : n.toFixed(1));
    const dur = (n: number) => elapsed(n);
    const fmtCompact = (n: number | null) => n === null ? '0' : compactTokens(n);
    const usedVal = m.used ?? m.total ?? 0;
    const pct = m.max ? Math.min(100, Math.max(0, (100 * usedVal) / m.max)) : 0;
    const tone = pct >= 90 ? 'danger' : pct >= 75 ? 'warn' : 'good';
    const readout = m.max ? `${fmtCompact(usedVal)} / ${fmtCompact(m.max)}` : fmtCompact(usedVal);

    const rawLive = running?.metrics?.live;
    const lastReq = running?.metrics?.requests?.[0];
    const isReadingLive = working && (rawLive?.state === 'reading' || monitor?.phase === 'reading');
    const isGeneratingLive = working && (rawLive?.state === 'generating' || monitor?.phase === 'generating' || monitor?.phase === 'thinking');
    const lastReqPpts = lastReq && Number(lastReq.prompt_ms) > 0
        ? (Math.max(0, (Number(lastReq.prompt_tokens ?? 0) - Number(lastReq.reused ?? 0))) || Number(lastReq.prompt_tokens ?? 0)) / (Number(lastReq.prompt_ms) / 1000)
        : null;
    const liveDecodeTps: number | null =
        isGeneratingLive && Number(rawLive?.tok_s) > 0
            ? Number(rawLive.tok_s)
            : working && (m.speed ?? 0) > 0
                ? m.speed
                : m.hasReplies && (m.speed ?? 0) > 0
                    ? m.speed
                    : Number(lastReq?.decode_tok_s) > 0
                        ? Number(lastReq.decode_tok_s)
                        : null;
    const livePromptTps: number | null =
        isReadingLive && Number(rawLive?.prefill_tok_s_mean) > 0
            ? Number(rawLive.prefill_tok_s_mean)
            : working && (monitor?.promptTps ?? 0) > 0
                ? monitor!.promptTps
                : (m.promptSpeed ?? 0) > 0
                    ? m.promptSpeed
                    : lastReqPpts && lastReqPpts > 0
                        ? lastReqPpts
                        : null;
    const showSpeeds = working || liveDecodeTps !== null || livePromptTps !== null;

    const hw = monitor?.hardware;
    const nhw = running?.metrics?.hardware;
    const toGb = (b: unknown) => (typeof b === 'number' && Number.isFinite(b) && b >= 0 ? b / 1024 ** 3 : null);
    const cpuLoad = (typeof nhw?.cpu_pct === 'number' ? nhw.cpu_pct : typeof nhw?.cpu === 'number' ? nhw.cpu : null) ?? hw?.cpuLoad ?? null;
    const gpuLoad = (typeof nhw?.gpu_util === 'number' ? nhw.gpu_util : null) ?? hw?.gpuLoad ?? null;
    const vramUsedGb = toGb(nhw?.gpu_mem_used) ?? hw?.vramUsedGb ?? null;
    const vramTotalGb = toGb(nhw?.gpu_mem_total) || hw?.vramTotalGb || hardware?.accelerator?.usableVramGb || 0;
    const ramUsedGb = toGb(nhw?.ram_used) ?? hw?.ramUsedGb ?? hardware?.memory?.usedGb ?? null;
    const ramTotalGb = toGb(nhw?.ram_total) || hw?.ramTotalGb || hardware?.memory?.totalGb || 0;
    const gpuTempC = (typeof nhw?.gpu_temp === 'number' ? nhw.gpu_temp : null) ?? hw?.gpuTempC ?? null;
    const vramPct = vramUsedGb !== null && vramTotalGb > 0 ? Math.min(100, Math.max(0, (100 * vramUsedGb) / vramTotalGb)) : null;
    const ramPct = ramUsedGb !== null && ramTotalGb > 0 ? Math.min(100, Math.max(0, (100 * ramUsedGb) / ramTotalGb)) : null;
    return <>
      <button
        ref={ref}
        type="button"
        className="header-context-meter"
        data-tone={tone}
        data-live={working || undefined}
        aria-label={tr("{0} \u2014 show details", [tr("Context length")])}
        aria-haspopup="dialog"
        aria-expanded={open}
        title={tr("Context length")}
        onClick={() => setOpen(v => !v)}
      >
        {showSpeeds ? (
          <span className="header-speed-group">
            {liveDecodeTps !== null ? (
              <span className="header-speed-item" data-active={isGeneratingLive || undefined}>
                <Num value={liveDecodeTps} format={fmtTps}/>{' tok/s'}
              </span>
            ) : null}
            {liveDecodeTps !== null && livePromptTps !== null ? <span className="header-speed-sep" aria-hidden="true">·</span> : null}
            {livePromptTps !== null ? (
              <span className="header-speed-item" data-active={isReadingLive || undefined}>
                <Num value={livePromptTps} format={int}/>{' ppts'}
              </span>
            ) : null}
            <span className="header-speed-divider" aria-hidden="true"/>
          </span>
        ) : null}
        <span className="header-context-meter__nums">{readout}</span>
        {m.max ? (
          <span className="header-context-meter__track" aria-hidden="true">
            <i style={{ width: `${usedVal > 0 ? Math.max(14, pct) : 14}%` }} data-empty={usedVal === 0 || undefined}/>
          </span>
        ) : null}
      </button>
      {tr(open ? (
        <Popover anchor={ref.current} title={tr("Context length")} width={312} onClose={() => setOpen(false)}>
          <div className="ctx-pop-hero">
            <div className="ctx-pop-hero__head">
              <span className="ctx-pop-hero__usage">
                <strong><Num value={usedVal} format={compactTokens}/></strong>
                {m.max !== null ? <span className="ctx-pop-hero__max">{' / '}<Num value={m.max} format={compactTokens}/></span> : null}
              </span>
              <span className="ctx-pop-hero__pct">
                {m.pct === null ? (m.max ? `${Math.round(pct)}%` : tr('Not reported')) : <><Num value={m.pct} format={int}/>%</>}
              </span>
            </div>
            <div className="context-meter" data-tone={tone} role="meter" aria-label={tr("Context window used")} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pct)}>
              <span style={{ width: `${usedVal > 0 ? Math.max(2, pct) : 0}%` }}/>
            </div>
          </div>
          {tr(m.hasReplies ? (
            <div className="ctx-pop-tiles">
              <div className="ctx-pop-tile">
                <span className="ctx-pop-tile__label">{tr("Thinking time")}</span>
                <strong className="ctx-pop-tile__val"><Num value={m.thinkMs} format={dur}/></strong>
              </div>
              <div className="ctx-pop-tile">
                <span className="ctx-pop-tile__label">{tr("Writing time")}</span>
                <strong className="ctx-pop-tile__val"><Num value={m.writeMs} format={dur}/></strong>
              </div>
            </div>
          ) : null)}
          <div className="telepop__group ctx-pop-system">
            <div className="telepop__subhead">{tr("System load")}</div>
            <div className="ctx-pop-tiles">
              <div className="ctx-pop-tile">
                <span className="ctx-pop-tile__label">{tr("GPU load")}</span>
                <strong className="ctx-pop-tile__val">
                  {gpuLoad === null ? tr('Not reported') : `${Math.round(gpuLoad)}%`}
                  {gpuTempC !== null ? <small className="ctx-pop-tile__sub">{' · '}{Math.round(gpuTempC)}°C</small> : null}
                </strong>
              </div>
              <div className="ctx-pop-tile">
                <span className="ctx-pop-tile__label">{tr("CPU load")}</span>
                <strong className="ctx-pop-tile__val">{cpuLoad === null ? tr('Not reported') : `${Math.round(cpuLoad)}%`}</strong>
              </div>
            </div>
            <div className="ctx-pop-bars">
              <div className="ctx-pop-bar">
                <div className="ctx-pop-bar__head">
                  <span>{tr("VRAM used")}</span>
                  <strong>{vramUsedGb !== null && vramTotalGb > 0 ? `${vramUsedGb.toFixed(1)} / ${vramTotalGb.toFixed(1)} GB` : vramTotalGb > 0 ? `${vramTotalGb.toFixed(1)} GB` : tr('Not reported')}</strong>
                </div>
                {vramPct !== null ? <div className="ctx-pop-bar__track" aria-hidden="true"><i style={{ width: `${Math.max(3, vramPct)}%` }}/></div> : null}
              </div>
              <div className="ctx-pop-bar">
                <div className="ctx-pop-bar__head">
                  <span>{tr("System RAM")}</span>
                  <strong>{ramUsedGb !== null && ramTotalGb > 0 ? `${ramUsedGb.toFixed(1)} / ${ramTotalGb.toFixed(1)} GB` : ramTotalGb > 0 ? `${ramTotalGb.toFixed(1)} GB` : tr('Not reported')}</strong>
                </div>
                {ramPct !== null ? <div className="ctx-pop-bar__track" aria-hidden="true"><i style={{ width: `${Math.max(3, ramPct)}%` }}/></div> : null}
              </div>
            </div>
          </div>
        </Popover>
      ) : null)}
    </>;
}
