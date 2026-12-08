import { useEffect, useMemo, useState } from 'react';
import { tr } from '../lib/i18n';
import { deriveStages, formatStageDuration, type StageSummary } from '../lib/stage-checklist';
import { Icon } from './ui';

export { deriveStages, formatStageDuration, type StageSummary };

export function StageChecklist({ summary, streaming, startedAt, finishedDurationMs }: {
  summary: StageSummary;
  streaming: boolean;
  startedAt: number;
  finishedDurationMs?: number;
}) {
  const [open, setOpen] = useState(streaming);
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    setOpen(streaming);
  }, [streaming]);

  useEffect(() => {
    if (!streaming) return;
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, [streaming]);

  const total = summary.items.length;
  const stageNum = summary.activeIndex >= 0 ? summary.activeIndex + 1 : Math.min(total, summary.doneCount + (streaming ? 1 : 0));
  const ratio = useMemo(() => (total > 0 ? Math.min(1, Math.max(0.06, (summary.doneCount + (streaming && summary.activeIndex >= 0 ? 0.35 : 0)) / total)) : 0), [summary.doneCount, summary.activeIndex, streaming, total]);
  const elapsedMs = streaming ? Math.max(0, now - startedAt) : (finishedDurationMs ?? 0);

  return (
    <details className="stage-card" open={open} data-live={streaming || undefined} onToggle={e => setOpen((e.currentTarget as HTMLDetailsElement).open)}>
      <summary className="stage-card__head">
        {streaming ? <span className="stage-card__pulse" aria-hidden="true" /> : <Icon name="check" size={14} className="stage-card__done-icon" />}
        <span className="stage-card__badge">
          {streaming
            ? tr('Stage {0} of {1}', [stageNum, total])
            : tr('Completed {0} stages', [total])}
        </span>
        {streaming && summary.activeTitle ? <span className="stage-card__current">{summary.activeTitle}</span> : null}
        {elapsedMs >= 1000 ? <span className="stage-card__time">{formatStageDuration(elapsedMs)}</span> : null}
        <Icon name="chevron" size={12} className="stage-card__chev" />
      </summary>
      <div className="stage-card__bar" aria-hidden="true">
        <div className="stage-card__fill" style={{ transform: `scaleX(${ratio.toFixed(3)})` }} />
      </div>
      <ol className="stage-card__list">
        {summary.items.map((item, idx) => (
          <li key={item.id} className="stage-card__item" data-state={item.state}>
            <span className="stage-card__marker" aria-hidden="true">
              {item.state === 'done' ? <Icon name="check" size={12} /> : item.state === 'active' ? <span className="stage-card__dot" /> : <span className="stage-card__ring" />}
            </span>
            <span className="stage-card__num">{idx + 1}.</span>
            <span className="stage-card__title">{item.title}</span>
            {item.durationMs ? <span className="stage-card__dur">{formatStageDuration(item.durationMs)}</span> : null}
          </li>
        ))}
      </ol>
    </details>
  );
}
