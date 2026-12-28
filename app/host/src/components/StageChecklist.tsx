import type { ReactNode } from 'react';
import { tr } from '../lib/i18n';
import { deriveStages, stageLabel, formatStageDuration, type StageSummary } from '../lib/stage-checklist';
import { Icon } from './ui';

export { deriveStages, formatStageDuration, type StageSummary };

export function StageChecklist({ summary, streaming, finishedDurationMs, children }: {
  summary: StageSummary;
  streaming: boolean;
  finishedDurationMs?: number;
  children?: ReactNode;
}) {
  const complete = !summary.stopped && !summary.declined && !summary.failed && summary.doneCount === summary.items.length;
  const label = stageLabel(summary);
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
        <Icon name={complete ? 'check' : 'layers'} size={15}/>
        <span className="stage-card__badge" aria-live="polite">{label}</span>
        {/* under a finished reply: a command that still runs in the background */}
        {summary.activeTitle && <span className="stage-card__current" title={summary.activeTitle} aria-live="polite">{summary.activeTitle}</span>}
        {!!finishedDurationMs && finishedDurationMs >= 1000 && <span className="stage-card__time">{formatStageDuration(finishedDurationMs)}</span>}
        <Icon name="chevron" size={12} className="stage-card__chev" />
      </summary>
      <div className="stage-card__body">
      <ol className="stage-card__list">
        {summary.items.map((item, idx) => (
          <li key={item.id} className="stage-card__item" data-state={item.state}>
            <span className="stage-card__marker" aria-hidden="true">
              {item.state === 'done' ? <Icon name="check" size={12} /> : item.state === 'active' ? <span className="stage-card__dot" /> : <span className="stage-card__ring" />}
            </span>
            <span className="stage-card__num">{idx + 1}.</span>
            <span className="stage-card__title">{item.title}</span>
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
