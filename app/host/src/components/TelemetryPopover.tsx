import { useEffect, useState, useSyncExternalStore } from 'react';
import { useRemoteHealth } from '../lib/remote-health';
import { remoteReadiness } from '../lib/composer-model';
import { chatInstance, instanceReady, localModelStatus, noModelNotice } from '../lib/no-model';
import { statusWords, useLiveStatus } from '../lib/live-status';
import { extractNativePrefill, type LivePrefillInfo } from '../lib/live-prefill';
import { tr } from '../lib/i18n';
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
const EMPTY_SESSIONS: readonly Session[] = [];

export function applyPrefillToMetrics<T extends { promptSpeed: number | null; used: number | null; max: number | null | undefined; pct: number | null }>(
  m: T,
  prefill: Pick<LivePrefillInfo, 'kind' | 'tokPerSec' | 'contextUsed' | 'liveContext'> | null,
): T {
  if (!prefill || prefill.kind === 'queued') return m;
  if (prefill.tokPerSec && prefill.tokPerSec > 0) {
    m.promptSpeed = m.promptSpeed ?? prefill.tokPerSec;
  }
  if (prefill.contextUsed !== null && prefill.contextUsed > 0 && (prefill.liveContext || m.used === null)) {
    m.used = prefill.contextUsed;
    m.pct = m.max ? Math.min(100, 100 * m.used / m.max) : null;
  }
  return m;
}

export function useChatReadout(session: Session | null) {
  const loaded = useStore(s => !!s.library?.loaded);
  const api = useStore(s => remoteReadiness(s.providers, s.remoteModel, s.providersLoading));
  const remote = !!api;
  const selection = useStore(s => s.remoteModel);
  const observed = useRemoteHealth(selection);
  const configured = useStore(s => s.engine?.beginner.contextLength);
  const native = useSyncExternalStore(subscribeNative, nativeState);
  const running = useSyncExternalStore(subscribeNative, currentWindow);
  const local = useSyncExternalStore(subscribeNative, localStatus);
  const last = lastChatReply(session);
  const working = !!last?.streaming;
  const allSessions = useStore(s => working ? s.sessions : EMPTY_SESSIONS);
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
  const prefill = working ? extractNativePrefill(native, session, allSessions, now) : null;
  applyPrefillToMetrics(m, prefill);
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
  const prefillActive = prefill?.kind === 'reading' || prefill?.kind === 'queued' || prefill?.kind === 'busy';
  const hasReceivedOutput = !!(
    last?.content?.trim() ||
    last?.reasoning?.trim() ||
    (last?.tokens ?? 0) > 0 ||
    last?.tools?.some(t => t.state === 'done' || t.state === 'running')
  );
  const toolRunning = frame?.phase === 'tool' || !!last?.tools?.some(t => t.state === 'running');
  const progressAt = Math.max(
    last?.progressAt ?? 0,
    frame?.receivedAt ?? 0,
    engineProgress ? attributed?.sampledAt ?? 0 : 0,
    prefillActive ? prefill?.sampledAt ?? now : 0,
    Date.parse(last?.at ?? '') || 0,
  );
  const silent = working && !waiting && progressAt ? Math.floor((now - progressAt) / 1000) : 0;
  // Never flash a stall warning during prefill/TTFT, while queued behind another local prompt,
  // while a tool is running, or while Serve is actively reading/generating.
  const stalled = working && !waiting && !loading && hasReceivedOutput && !toolRunning && !prefillActive && silent >= 90;
  if (waiting || stalled || loading) { m.speed = null; m.promptSpeed = null; }
  const readingPrefill = prefill?.kind === 'reading';
  const queuedLocal = prefill?.kind === 'queued';
  const awaitingFirstToken = working && !waiting && !loading && !hasReceivedOutput && !queuedLocal;
  const status = waiting ? 'Waiting for you' : working
    ? stalled ? tr('No new output for {0}s', [silent])
      : loading ? 'Loading model…'
      : queuedLocal ? 'Queued · waiting for model…'
      : readingPrefill ? 'Reading prompt'
      : frame?.phase === 'thinking' ? 'Thinking'
      : frame?.phase === 'answering' ? 'Writing'
      : frame?.code === 'reading-prompt' || awaitingFirstToken ? 'Reading prompt'
      : frame && frame.code !== 'model-working' ? statusWords(frame) || 'Working'
      : attributed?.phase === 'reading' ? 'Reading prompt' : 'Working'
    : api === true ? health === 'missing' ? 'Model unavailable' : health === 'unavailable' ? 'Server unavailable' : health === 'checking' ? 'Checking connection…'
      : health === 'available' ? 'Model available' : 'Model selected'
    : ready ? 'Model ready' : remote ? noModelNotice(null, { remote: api })!.title : local ?? 'No model loaded';
  return { m, last, ready, status, frame, stalled, now, remote: last ? !!last.remoteModel : remote, attributed, prefill };
}

interface MeterProps {
  session: Session | null;
  open: boolean;
  inline: boolean;
  pinned: boolean;
  onToggle: (trigger: HTMLButtonElement) => void;
}

export function HeaderContextMeter({ session, open, inline, pinned, onToggle }: MeterProps) {
  const { m, last, ready, status, remote, stalled, prefill } = useChatReadout(session);
  const pct = m.pct ?? 0;
  const tone = pct >= 90 ? 'danger' : pct >= 75 ? 'warn' : 'good';
  const used = m.used != null ? compactTokens(m.used) : last ? '—' : '0';
  const readout = m.max && (last || !remote) ? `${used} / ${compactTokens(m.max)}` : used;
  const liveDecodeTps = m.speed;
  const livePromptTps = m.promptSpeed;
  const reading = status === 'Reading prompt';
  const queued = prefill?.kind === 'queued';
  const waiting = status === 'Waiting for you';
  const prefillPct = reading && prefill?.kind === 'reading' && prefill.pct !== null ? prefill.pct : null;
  const approx = m.speedEstimated ? '≈' : '';
  const speedLabel = (!m.streaming && !ready && !remote) || queued || stalled || status === 'Model unavailable' || status === 'Server unavailable' || status === 'Checking connection…' ? '' : [
    liveDecodeTps && !reading && tr('{0} tokens per second', [approx + formatSpeed(liveDecodeTps)]),
    livePromptTps && tr('{0} prompt tokens per second', [formatPrompt(livePromptTps)]),
  ].filter(Boolean).join(' · ');
  const title = [tr('Performance'), speedLabel && !m.streaming ? tr('Last reply') : tr(status),
    prefillPct !== null ? `${prefillPct}%` : '',
    speedLabel, tr('Context length'), readout].filter(Boolean).join(' · ');
  const statusDisplay = reading && prefillPct !== null ? `${tr('Reading prompt')} · ${prefillPct}%` : tr(status);
  return <button type="button" className="header-context-meter"
    data-tone={tone} data-live={m.streaming || undefined}
    aria-label={title} aria-expanded={open} aria-controls={open ? 'chat-performance' : undefined}
    aria-haspopup={inline ? undefined : 'dialog'} title={title} onClick={e => onToggle(e.currentTarget)}>
    {speedLabel ? <span className="header-speed-group" key={last?.id} dir="ltr">
      {liveDecodeTps !== null && !reading ? <span className="header-speed-item" data-active={m.streaming && !waiting || undefined}>
        <Num value={liveDecodeTps} format={formatSpeed}/>{' tok/s'}
      </span> : livePromptTps !== null ? <span className="header-speed-item" data-active={reading || undefined}>
        <Num value={livePromptTps} format={formatPrompt}/>{' ppts'}{prefillPct !== null ? ` · ${prefillPct}%` : ''}
      </span> : null}
    </span> : <>
      <span className="model-state-dot" data-ready={ready && !stalled && !queued || undefined} data-stalled={stalled || undefined} data-busy={reading || queued || undefined} aria-hidden="true"/>
      <span className="model-state-label">{statusDisplay}</span>
    </>}
    {pinned && ready && <span className="header-context-meter__nums" dir="ltr">{readout}</span>}
    {tone !== 'good' && <strong className="model-state-warning">{Math.round(pct)}%</strong>}
  </button>;
}
