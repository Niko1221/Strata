import { tr } from '../lib/i18n';
import { formatTurnElapsed, statusWords } from '../lib/live-status';
import { useStore } from '../lib/store';
import { formatPrompt, formatSpeed, useChatReadout } from './TelemetryPopover';

/** A quiet line during generation. Cumulative counts live in Performance. */
export function StatusLine({ sessionId, requestId, showingDraft = false }: { sessionId: string | null; requestId?: string; showingDraft?: boolean }) {
  const session = useStore(s => s.sessions.find(chat => chat.id === sessionId) ?? null);
  const { last, m, frame, stalled, status, now } = useChatReadout(session);
  if (!last?.streaming || last.requestId !== requestId) return null;
  const startedAt = Date.parse(last.at) || now;
  const draftHasLabel = showingDraft && frame?.code === 'preparing-tool' && !!frame.args?.target &&
    last.drafts?.some(d => d.target === frame.args?.target && d.name === frame.args?.tool);
  const metricsOnly = !stalled && (draftHasLabel || (last.content.trim() && frame?.phase === 'answering'));
  const label = status === 'Reading prompt' ? tr('Reading your message…')
    : status === 'Working' ? tr('Waiting for the model…')
    : frame && (status === 'Thinking' || status === 'Writing') ? statusWords(frame) : tr(status);
  const speed = status === 'Reading prompt' && m.promptSpeed ? formatPrompt(m.promptSpeed) + ' ppts'
    : m.speed ? (m.speedEstimated ? '≈' : '') + formatSpeed(m.speed) + ' tok/s' : '';
  if (metricsOnly && !speed && !last.content && now - startedAt < 3000) return null;
  return (
    <div className="live-status" data-phase={frame?.phase ?? 'waiting'} data-stalled={stalled || undefined} aria-live="off">
      {!metricsOnly && <><span className="live-status__pulse" aria-hidden="true"><i/><i/></span>
        <span className="live-status__verb" role="status" title={label}>{label}</span></>}
      {speed && <span className="live-status__speed live-status__tokens" dir="ltr">{speed}</span>}
      {(last.content || now - startedAt >= 3000) && <span className="live-status__time">{formatTurnElapsed(startedAt, now)}</span>}
    </div>
  );
}
