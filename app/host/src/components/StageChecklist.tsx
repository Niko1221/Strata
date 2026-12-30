import { useEffect, useState, type ReactNode } from 'react';
import { tr } from '../lib/i18n';
import { deriveStages, stageHeading, formatStageDuration, type StageSummary } from '../lib/stage-checklist';
import { Plusminus } from './Deliverables';
import { Icon } from './ui';

export { deriveStages, formatStageDuration, type StageSummary };

export function StageChecklist({ summary, streaming, startedAt, finishedDurationMs, children }: {
  summary: StageSummary;
  streaming: boolean;
  startedAt?: number;
  finishedDurationMs?: number;
  children?: ReactNode;
}) {
  const complete = !summary.stopped && !summary.declined && !summary.failed && summary.doneCount === summary.items.length;
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!streaming || !startedAt) return undefined;
    setNow(Date.now());
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, [streaming, startedAt]);

  const elapsedMs = streaming && startedAt ? Math.max(0, now - startedAt) : finishedDurationMs;
  const heading = stageHeading(summary, { streaming, durationMs: finishedDurationMs });
  const showTrailingTime = streaming
    ? !!(elapsedMs && elapsedMs >= 1000)
    : !!(finishedDurationMs && finishedDurationMs >= 1000 && !complete);
  const stepBadge = streaming && summary.activeTitle && summary.items.length > 1
    ? tr('{0} steps', [summary.items.length])
    : null;
  const states = { active: 'In progress', pending: 'Pending', done: 'Done', unknown: 'Unconfirmed',
    stopped: 'Stopped', declined: 'Declined', failed: 'Failed' };

  return (
    <details className="stage-card" data-live={streaming || undefined}
      onKeyDown={e => {
        if (e.key !== 'Escape' || !e.currentTarget.open) return;
        e.preventDefault();
        e.stopPropagation();
        e.currentTarget.open = false;
        e.currentTarget.querySelector('summary')?.focus();
      }}>
      <summary className="stage-card__head">
        {streaming ? <span className="stage-card__live-dot" aria-hidden="true"/>
          : <Icon name={complete ? 'check' : 'layers'} size={14} className="stage-card__icon"/>}
        <span className="stage-card__badge" title={heading} aria-live="polite">{heading}</span>
        {stepBadge && <span className="stage-card__count">{stepBadge}</span>}
        {showTrailingTime && elapsedMs && <span className="stage-card__time">{formatStageDuration(elapsedMs)}</span>}
        <Icon name="chevron" size={12} className="stage-card__chev" />
      </summary>
      <div className="stage-card__body">
      <ol className="stage-card__list">
        {summary.items.map(item => (
          <li key={item.id} className="stage-card__item" data-state={item.state}>
            <span className="stage-card__marker" aria-hidden="true">
              {item.state === 'active' ? <span className="stage-card__dot" />
                : item.state === 'failed' || item.state === 'declined' ? <Icon name="x" size={12} />
                : item.state === 'pending' ? <span className="stage-card__ring" />
                : item.icon ? <Icon name={item.icon} size={12} />
                : <Icon name="check" size={12} />}
            </span>
            {item.verb ? (
              <span className="stage-card__step" title={item.fullTarget || item.title}>
                <span className="stage-card__verb">{item.verb}</span>
                {item.target && <span className="stage-card__target">{item.target}</span>}
              </span>
            ) : (
              <span className="stage-card__title" title={item.fullTarget || item.title}>{item.title}</span>
            )}
            {(item.added || item.removed) ? <Plusminus added={item.added ?? 0} removed={item.removed ?? 0}/> : null}
            <span className={item.state === 'done' || item.state === 'active' ? 'sr-only' : 'stage-card__outcome'}>{tr(states[item.state])}</span>
            {item.durationMs ? <span className="stage-card__dur">{formatStageDuration(item.durationMs)}</span> : null}
          </li>
        ))}
      </ol>
      {children}
      </div>
    </details>
  );
}
