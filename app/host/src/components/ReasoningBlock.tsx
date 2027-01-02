import { useEffect, useMemo, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import type { ChatMessage } from '../lib/types';
import { atBottom, EMPTY_REASONING_PROGRESS, extractReasoningSteps, thoughtDuration } from '../lib/reasoning';
import { formatStepDuration, meaningfulWorkSteps, stepWords, type WorkLogStep } from '../lib/work-log';
import { Icon } from './ui';

/**
 * Fixed-width, non-jumping reasoning bar with calm stepwise milestone feedback while thinking.
 * Chevron & elapsed timer stay pinned to the right edge so the toggle never shifts horizontally.
 */
export function ReasoningBlock({
  message,
  workSteps,
  hasStageChecklist = false,
}: {
  message: ChatMessage;
  workSteps?: WorkLogStep[];
  hasStageChecklist?: boolean;
}) {
  const text = message.reasoning ?? '';
  const body = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const [stick, setStick] = useState(true);
  const streaming = !!message.streaming;
  const thinking = streaming && message.reasoningStartedAt !== undefined;
  const startMs = message.reasoningStartedAt ?? (message.at ? Date.parse(message.at) : NaN);
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!thinking || !Number.isFinite(startMs)) return undefined;
    setNow(Date.now());
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [thinking, startMs]);
  useEffect(() => { if (open && stick && body.current) body.current.scrollTop = body.current.scrollHeight; }, [text, open, stick]);
  useEffect(() => { if (open) { setStick(true); requestAnimationFrame(() => { if (body.current) body.current.scrollTop = body.current.scrollHeight; }); } }, [open]);

  const needsProgress = thinking || (streaming && !open);
  const progress = useMemo(
    () => (needsProgress ? extractReasoningSteps(text) : EMPTY_REASONING_PROGRESS),
    [needsProgress, text],
  );
  const liveTook = thinking && Number.isFinite(startMs) ? thoughtDuration((message.reasoningMs ?? 0) + Math.max(0, now - startMs)) : null;
  const took = thoughtDuration(message.reasoningMs);
  const label = thinking
    ? (progress.current ? tr('Thinking · {0}', [progress.current]) : tr('Thinking…'))
    : (took ? tr('Thought for {0}', [took]) : tr('Reasoning'));
  const paragraphs = open ? text.split(/\r?\n\s*\r?\n/).map(p => p.trim()).filter(Boolean) : [];
  const actionSteps = useMemo(() => meaningfulWorkSteps(workSteps), [workSteps]);
  // Keep up to 3 distinct major structural milestones mounted monotonically across the entire streaming turn
  // (never unmounting/remounting during brief tool/writing gaps, and never duplicating `progress.current`).
  const recentSteps = streaming && !open && progress.previewSteps.length > 0 ? progress.previewSteps : [];

  return (
    <div className="rz-wrap" data-live={thinking || undefined} data-open={open || undefined}>
      <details
        className="rz"
        open={open}
        data-live={thinking || undefined}
        data-streaming={message.streaming || undefined}
        onToggle={e => setOpen(e.currentTarget.open)}
      >
        <summary className="rz__head">
          <span className="rz__main">
            <span className="rz__icon" aria-hidden="true"><Icon name="thinking" size={13}/></span>
            <span className="rz__label" title={label}>{label}</span>
          </span>
          <span className="rz__right">
            {!thinking && !message.streaming && !hasStageChecklist && actionSteps.length > 0 ? (
              <span className="rz__steps">{tr(actionSteps.length === 1 ? '1 step' : '{0} steps', [actionSteps.length])}</span>
            ) : null}
            {liveTook ? <span className="rz__time">{liveTook}</span> : null}
            <Icon name="chevron" size={12} className="rz__chev"/>
          </span>
        </summary>
        <div className="rz__panel">
          {open && !hasStageChecklist && actionSteps.length > 0 ? (
            <ol className="rz__steplist">
              {tr(actionSteps.map(step => (
                <li key={step.key} className="rz__stepitem">
                  <Icon name={step.icon} size={12}/>
                  <span>{stepWords(step)}</span>
                  {step.badge ? <code className="rz__stepbadge">{tr(step.badge)}</code> : null}
                  {step.durationMs ? <span className="rz__stepdur">{formatStepDuration(step.durationMs)}</span> : null}
                </li>
              )))}
            </ol>
          ) : null}
          {open ? (
            <div className="rz__body" ref={body} tabIndex={0} aria-label={tr('Model reasoning')} onScroll={e => setStick(atBottom(e.currentTarget))}>
              {paragraphs.length > 1 ? paragraphs.map((para, idx) => <p className="rz__para" key={idx}>{para}</p>) : text}
            </div>
          ) : null}
          {open && thinking && !stick ? <button type="button" className="rz__jump" onClick={() => { setStick(true); }}><Icon name="chevron" size={11}/>{tr('Jump to latest')}</button> : null}
        </div>
      </details>
      {recentSteps.length > 0 ? (
        <ol className="rz__live-preview" data-thinking={thinking || undefined} onClick={() => setOpen(true)} aria-label={tr('Thinking…')}>
          {recentSteps.map((step, idx) => {
            const isCurrent = thinking && progress.previewHasActive && idx === recentSteps.length - 1;
            return (
              <li key={`${idx}-${step}`} className="rz__live-step" data-current={isCurrent || undefined}>
                <span className="rz__live-marker" aria-hidden="true">
                  {isCurrent ? <span className="rz__live-dot"/> : <Icon name="check" size={11}/>}
                </span>
                <span className="rz__live-step-text" title={step}>{step}</span>
              </li>
            );
          })}
        </ol>
      ) : null}
    </div>
  );
}
