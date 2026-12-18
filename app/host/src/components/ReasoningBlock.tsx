import { useEffect, useRef, useState } from 'react';
import { tr, localeTag } from '../lib/i18n';
import type { ChatMessage } from '../lib/types';
import { atBottom, lastReasoningLine, thoughtDuration } from '../lib/reasoning';
import { formatStepDuration, groupConsecutiveSteps, hasMeaningfulWorkSteps, type WorkLogStep } from '../lib/work-log';
import { clockTime, cx } from '../lib/format';
import { Icon } from './ui';

/**
 * Unified quiet reasoning & progress trace above the assistant's answer (Antigravity style):
 * one calm borderless inline row ("Thinking… · 4s ›" while live, "Thought for 9s ›" or "Thought for 24s › · 3 steps" when finished).
 */
export function ReasoningBlock({
  message,
  workSteps,
  totalDurationMs,
  readable,
}: {
  message: ChatMessage;
  workSteps?: WorkLogStep[];
  totalDurationMs?: number;
  /** Readable work log (Settings > Reading & focus): step times, grouped steps and slow marks. */
  readable?: boolean;
}) {
  const text = message.reasoning ?? '';
  const body = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const [stick, setStick] = useState(true);
  const thinking = !!message.streaming && message.reasoningMs === undefined && !message.content;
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

  const liveTook = thinking && Number.isFinite(startMs) ? thoughtDuration(Math.max(0, now - startMs)) : null;
  const fallbackMs = message.reasoningMs ?? (totalDurationMs && totalDurationMs >= 1000 ? totalDurationMs : undefined);
  const took = thoughtDuration(fallbackMs);
  const label = thinking ? lastReasoningLine(text) || tr('Thinking…') : took ? tr('Thought for {0}', [took]) : tr('Reasoning');
  const paragraphs = open ? text.split(/\r?\n\s*\r?\n/).map(p => p.trim()).filter(Boolean) : [];
  const actionSteps = hasMeaningfulWorkSteps(workSteps)
    ? (workSteps ?? []).filter(s => s.kind !== 'start' && s.kind !== 'done' && s.kind !== 'think' && !/^(?:read|reading) your message$/i.test(s.title.trim()))
    : [];
  // Readable work log: fold runs of the same kind into one counted row, so a long sequence reads as a line.
  const displaySteps = readable ? groupConsecutiveSteps(actionSteps) : actionSteps;

  return <details className="rz" open={open} data-live={thinking || undefined} data-streaming={message.streaming || undefined} data-readable={readable || undefined} onToggle={e => setOpen(e.currentTarget.open)}>
    <summary>
      <span className="rz__icon" aria-hidden="true"><Icon name="thinking" size={13}/></span>
      <span className="rz__label">{label}</span>
      {liveTook ? <span className="rz__time">{liveTook}</span> : null}
      <Icon name="chevron" size={12} className="rz__chev"/>
      {!thinking && actionSteps.length > 0 ? (
        <span className="rz__steps">{tr(actionSteps.length === 1 ? '1 step' : '{0} steps', [actionSteps.length])}</span>
      ) : null}
    </summary>
    <div className="rz__panel">
      {open && actionSteps.length > 0 ? (
        <ol className="rz__steplist">
          {tr(displaySteps.map(step => (
            <li key={step.key} className="rz__stepitem">
              <Icon name={step.icon} size={12}/>
              <span className="rz__steptitle">{tr(step.title)}</span>
              {readable && step.count !== undefined && step.count > 1 ? <span className="rz__stepcount">×{step.count}</span> : null}
              {step.badge ? <code className="rz__stepbadge">{tr(step.badge)}</code> : null}
              {readable && step.at !== undefined ? <span className="rz__stepat" title={new Date(step.at).toLocaleString(localeTag())}>{clockTime(step.at)}</span> : null}
              {step.durationMs ? <span className={cx('rz__stepdur', readable && step.slow && 'rz__stepdur--slow')}>{formatStepDuration(step.durationMs)}</span> : null}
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
  </details>;
}
