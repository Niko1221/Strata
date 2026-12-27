import { useEffect, useState, useSyncExternalStore } from 'react';
import { useRemoteHealth } from '../lib/remote-health';
import { remoteReadiness } from '../lib/composer-model';
import { chatInstance, instanceReady, localModelStatus, noModelNotice } from '../lib/no-model';
import { statusWords, useLiveStatus } from '../lib/live-status';
import { tr } from '../lib/i18n';
import { Icon } from './ui';
import { contextTokens } from '../lib/experience';
import { chatMetrics, compactTokens, lastChatReply, matchesTurn } from '../lib/chat-metrics';
import { useStore } from '../lib/store';
import { Num } from './Num';
import { nativeState, subscribeNative } from '../lib/native';
import type { Session } from '../lib/types';

export const formatSpeed = (n: number) => n >= 100 ? String(Math.round(n)) : n.toFixed(1);
export const formatPrompt = (n: number) => String(Math.round(n));

// Select primitive snapshots. Idle headers do not subscribe to the full sensor
// history, start polling, or total up every message when the engine updates.
function currentWindow() {
  const native = nativeState();
  const running = chatInstance(native);
  return running && instanceReady(running) ? Number(running.metrics?.engine?.max_context) || running.context || 0 : null;
}
const localStatus = () => localModelStatus(nativeState());

export function useChatReadout(session: Session | null) {
  const loaded = useStore(s => !!s.library?.loaded);
  const api = useStore(s => remoteReadiness(s.providers, s.remoteModel, s.providersLoading));
  const remote = !!api;
  const selection = useStore(s => s.remoteModel);
  const observed = useRemoteHealth(selection);
  const configured = useStore(s => s.engine?.beginner.contextLength);
  const running = useSyncExternalStore(subscribeNative, currentWindow);
  const local = useSyncExternalStore(subscribeNative, localStatus);
  const last = lastChatReply(session);
  const working = !!last?.streaming;
  const frame = useLiveStatus(working ? session?.id : null, last?.requestId);
  const [, tick] = useState(0);
  useEffect(() => {
    if (!working) return;
    const id = setInterval(() => tick(n => n + 1), 1000);
    return () => clearInterval(id);
  }, [working]);
  const now = Date.now();
  const awaitingAnswer = useStore(s => !!(working && session && s.agentAsks[session.id]?.length));
  const waiting = frame?.phase === 'approval' || awaitingAnswer || (working && last?.tools?.some(t => t.state === 'proposed'));
  const attributed = useStore(s => working && matchesTurn(session, s.monitor) ? s.monitor : null);
  const max = (last ? last.remoteModel : remote) ? undefined : running || (configured ? contextTokens(configured) : undefined);
  const m = chatMetrics(session, attributed, max, now, false);
  const health = observed?.health ?? 'selected';
  const ready = remote ? api === true && health === 'available' : local ? local === 'Model ready' : loaded;
  // The host may be reachable throughout an idle unload. Prefer actual
  // generation events over a residency poll still catching up to the request.
  const loading = working && !last.remoteModel && (local === 'Unloaded · Loads on send' || local === 'Loading model…') &&
    (!frame || frame.phase === 'starting' || frame.phase === 'waiting');
  const engineProgress = attributed && (attributed.queue?.running ?? 0) <= 1 &&
    attributed.telemetry?.throughput !== 'unavailable' &&
    (attributed.phase === 'reading' ? attributed.promptTps > 0 :
      ['thinking', 'generating'].includes(attributed.phase) && attributed.outputTps > 0);
  const progressAt = Math.max(last?.progressAt ?? 0, frame?.receivedAt ?? 0,
    engineProgress ? attributed?.sampledAt ?? 0 : 0, Date.parse(last?.at ?? '') || 0);
  const silent = working && !waiting && progressAt ? Math.floor((now - progressAt) / 1000) : 0;
  const stalled = silent >= 45;
  if (waiting || stalled || loading) { m.speed = null; m.promptSpeed = null; }
  const status = waiting ? 'Waiting for you' : working
    ? stalled ? tr('No new output for {0}s', [silent])
      : loading ? 'Loading model…'
      : frame?.phase === 'thinking' ? 'Thinking'
      : frame?.phase === 'answering' ? 'Writing'
      : frame?.code === 'reading-prompt' ? 'Reading prompt'
      : frame && frame.code !== 'model-working' ? statusWords(frame) || 'Working'
      : attributed?.phase === 'reading' ? 'Reading prompt' : 'Working'
    : api === true ? health === 'missing' ? 'Model unavailable' : health === 'unavailable' ? 'Server unavailable' : health === 'checking' ? 'Checking connection…'
      : health === 'available' ? 'Model available' : 'Model selected'
    : ready ? 'Model ready' : remote ? noModelNotice(null, { remote: api })!.title : local ?? 'No model loaded';
  return { m, last, ready, status, frame, stalled, now, remote: last ? !!last.remoteModel : remote, attributed };
}

interface MeterProps {
  session: Session | null;
  open: boolean;
  inline: boolean;
  pinned: boolean;
  onToggle: (trigger: HTMLButtonElement) => void;
}

export function HeaderContextMeter({ session, open, inline, pinned, onToggle }: MeterProps) {
  const { m, last, ready, status, remote } = useChatReadout(session);
  const pct = m.pct ?? 0;
  const tone = pct >= 90 ? 'danger' : pct >= 75 ? 'warn' : 'good';
  const used = m.used != null ? compactTokens(m.used) : last ? '—' : '0';
  const readout = m.max && (last || !remote) ? `${used} / ${compactTokens(m.max)}` : used;
  const liveDecodeTps = m.speed;
  const livePromptTps = m.promptSpeed;
  const reading = status === 'Reading prompt';
  const waiting = status === 'Waiting for you';
  const approx = m.speedEstimated ? '≈' : '';
  const speedLabel = (!m.streaming && !ready && !remote) || status === 'Model unavailable' || status === 'Server unavailable' || status === 'Checking connection…' ? '' : [
    liveDecodeTps && tr('{0} tokens per second', [approx + formatSpeed(liveDecodeTps)]),
    livePromptTps && tr('{0} prompt tokens per second', [formatPrompt(livePromptTps)]),
  ].filter(Boolean).join(' · ');
  const title = [tr('Performance'), speedLabel && !m.streaming ? tr('Last reply') : tr(status),
    speedLabel, tr('Context length'), readout].filter(Boolean).join(' · ');
  return <button type="button" className="header-context-meter"
    data-tone={tone} data-live={m.streaming || undefined}
    aria-label={title} aria-expanded={open} aria-controls={open ? 'chat-performance' : undefined}
    aria-haspopup={inline ? undefined : 'dialog'} title={title} onClick={e => onToggle(e.currentTarget)}>
    {speedLabel ? <span className="header-speed-group" key={last?.id} dir="ltr">
      {!m.streaming && <span className="header-speed-last">{tr('Last')}</span>}
      {liveDecodeTps !== null && <span className="header-speed-item" data-active={m.streaming && !reading && !waiting || undefined}>
        {approx}<Num value={liveDecodeTps} format={formatSpeed}/>{' tok/s'}
      </span>}
      {liveDecodeTps !== null && livePromptTps !== null && <span className="header-speed-sep" aria-hidden="true">·</span>}
      {livePromptTps !== null && <span className="header-speed-item" data-active={reading || undefined}>
        <Num value={livePromptTps} format={formatPrompt}/>{' ppts'}
      </span>}
    </span> : <>
      <span className="model-state-dot" data-ready={ready || undefined} aria-hidden="true"/>
      <span className="model-state-label">{tr(status)}</span>
    </>}
    {pinned && ready && <span className="header-context-meter__nums" dir="ltr">{readout}</span>}
    {tone !== 'good' && <strong className="model-state-warning">{Math.round(pct)}%</strong>}
    <Icon name="panel" size={16}/>
  </button>;
}
