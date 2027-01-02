import { localeTag, tr } from '../lib/i18n';
import { formatTurnElapsed, statusWords } from '../lib/live-status';
import { useStore } from '../lib/store';
import { useChatReadout } from './TelemetryPopover';

const fmtCount = (n: number) => Math.round(n).toLocaleString(localeTag());

/**
 * Quiet inline turn progress & elapsed timer row.
 * Live decode tok/s already lives in the top-right header pill, so this row displays only active phase
 * feedback (prefill progress bar, queued state, stall notice) and quiet elapsed time.
 */
export function StatusLine({
  sessionId,
  requestId,
  showingDraft = false,
  hasActiveStage = false,
  hasLiveWork = false,
  hasLiveHeader = false,
}: {
  sessionId: string | null;
  requestId?: string;
  showingDraft?: boolean;
  hasActiveStage?: boolean;
  hasLiveWork?: boolean;
  hasLiveHeader?: boolean;
}) {
  const session = useStore(s => s.sessions.find(chat => chat.id === sessionId) ?? null);
  const { last, frame, stalled, status, now, prefill } = useChatReadout(session);
  if (!last?.streaming || last.requestId !== requestId) return null;
  const startedAt = Date.parse(last.at) || now;
  const draftHasLabel = showingDraft && frame?.code === 'preparing-tool' && !!frame.args?.target &&
    last.drafts?.some(d => d.target === frame.args?.target && d.name === frame.args?.tool);
  const isReadingPrefill = prefill?.kind === 'reading';
  const isQueued = prefill?.kind === 'queued';
  // When ReasoningBlock or StageChecklist is already displaying live turn status + elapsed time,
  // avoid flickering StatusLine in and out across rapid thinking <-> tool <-> writing transitions
  // unless an essential prefill progress bar, queue notice, or stall alert needs to be shown.
  if (hasLiveHeader && !isReadingPrefill && !isQueued && !stalled) return null;
  // If an active tool is already displayed inline in StageChecklist and we are not prefilling/queued/stalled, avoid duplicating it.
  if (hasActiveStage && !isReadingPrefill && !isQueued && !stalled && frame?.phase === 'tool') return null;
  const hasPrefillCounts = isReadingPrefill && prefill.total !== null && prefill.total > 0;
  const passiveInterStep = hasLiveWork && !stalled && !isReadingPrefill && !isQueued &&
    (frame?.code === 'model-working' || status === 'Working');
  const timeOnly = !stalled && !isReadingPrefill && !isQueued && (
    showingDraft || draftHasLabel || passiveInterStep || (last.content.trim() && frame?.phase === 'answering')
  );
  const prefillCountText = hasPrefillCounts
    ? prefill.pct !== null
      ? tr('{0} / {1} tokens ({2}%)', [fmtCount(prefill.done ?? 0), fmtCount(prefill.total!), prefill.pct])
      : tr('{0} / {1} tokens', [fmtCount(prefill.done ?? 0), fmtCount(prefill.total!)])
    : '';
  const label = isQueued ? tr('Queued · waiting for model…')
    : isReadingPrefill ? (hasPrefillCounts ? tr('Reading prompt') : tr('Reading prompt…'))
    : status === 'Reading prompt' ? tr('Reading prompt…')
    : status === 'Working' ? tr('Waiting for the model…')
    : frame && (status === 'Thinking' || status === 'Writing') ? statusWords(frame) : tr(status);
  const showElapsed = !!(showingDraft || last.content || isReadingPrefill || isQueued || now - startedAt >= 2000);
  if (timeOnly && !showElapsed && !prefillCountText) return null;
  const phaseAttr = isQueued ? 'queued' : isReadingPrefill ? 'reading' : (frame?.phase ?? 'waiting');
  return (
    <div className="live-status" data-phase={phaseAttr} data-stalled={stalled || undefined} aria-live="off">
      <div className="live-status__row">
        {!timeOnly && <><span className="live-status__pulse" aria-hidden="true"><i/><i/></span>
          <span className="live-status__verb" role="status" title={label}>{label}</span></>}
        {prefillCountText && <span className="live-status__detail live-status__tokens" dir="ltr">{prefillCountText}</span>}
        {showElapsed && <span className="live-status__time">{formatTurnElapsed(startedAt, now)}</span>}
      </div>
      {hasPrefillCounts && <div className="live-status__bar" role="progressbar" aria-label={tr('Reading prompt')}
        aria-valuemin={0} aria-valuemax={100} aria-valuenow={prefill.pct ?? 0}>
        <span className="live-status__bar-fill" style={{ width: `${Math.max(2, prefill.pct ?? 0)}%` }}/>
      </div>}
    </div>
  );
}
