import { useEffect, useId, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import type { ChatMessage } from '../lib/types';
import { atBottom, lastReasoningLine, thoughtDuration } from '../lib/reasoning';
import { formatStepDuration, hasMeaningfulWorkSteps, type WorkLogStep } from '../lib/work-log';
import { Btn, Icon } from './ui';

/**
 * Unified quiet reasoning & progress trace above the assistant's answer (Antigravity style):
 * one calm borderless inline row ("Thinking… · 4s ›" while live, "Thought for 9s ›" or "Thought for 24s › · 3 steps" when finished).
 */
export function ReasoningBlock({
  message,
  workSteps,
  totalDurationMs,
}: {
  message: ChatMessage;
  workSteps?: WorkLogStep[];
  totalDurationMs?: number;
}) {
  const text = message.reasoning ?? '';
  const body = useRef<HTMLDivElement>(null);
  const content = useRef<HTMLDivElement>(null);
  const bodyId = useId();
  const [open, setOpen] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const [overflows, setOverflows] = useState(false);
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
  useEffect(() => {
    const pane = body.current;
    const inner = content.current;
    if (!open || expanded || !pane || !inner) return;
    const observer = new ResizeObserver(() => setOverflows(pane.scrollHeight > pane.clientHeight));
    observer.observe(pane);
    observer.observe(inner);
    return () => observer.disconnect();
  }, [open, expanded]);
  useEffect(() => { if (open && stick && body.current) body.current.scrollTop = body.current.scrollHeight; }, [text, open, stick, expanded]);
  useEffect(() => { if (open) { setStick(true); requestAnimationFrame(() => { if (body.current) body.current.scrollTop = body.current.scrollHeight; }); } }, [open]);

  const liveTook = thinking && Number.isFinite(startMs) ? thoughtDuration(Math.max(0, now - startMs)) : null;
  const fallbackMs = message.reasoningMs ?? (totalDurationMs && totalDurationMs >= 1000 ? totalDurationMs : undefined);
  const took = thoughtDuration(fallbackMs);
  const label = thinking ? lastReasoningLine(text) || tr('Thinking…') : took ? tr('Thought for {0}', [took]) : tr('Reasoning');
  const paragraphs = open ? text.split(/\r?\n\s*\r?\n/).map(p => p.trim()).filter(Boolean) : [];
  const actionSteps = hasMeaningfulWorkSteps(workSteps)
    ? (workSteps ?? []).filter(s => s.kind !== 'start' && s.kind !== 'done' && s.kind !== 'think' && !/^(?:read|reading) your message$/i.test(s.title.trim()))
    : [];

  return <details className="rz" open={open} data-live={thinking || undefined} data-streaming={message.streaming || undefined} onToggle={e => {
    setOpen(e.currentTarget.open);
    if (!e.currentTarget.open) { setExpanded(false); setOverflows(false); }
  }}>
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
          {tr(actionSteps.map(step => (
            <li key={step.key} className="rz__stepitem">
              <Icon name={step.icon} size={12}/>
              <span>{tr(step.title)}</span>
              {step.badge ? <code className="rz__stepbadge">{tr(step.badge)}</code> : null}
              {step.durationMs ? <span className="rz__stepdur">{formatStepDuration(step.durationMs)}</span> : null}
            </li>
          )))}
        </ol>
      ) : null}
      {open ? (
        <div id={bodyId} className="rz__body" ref={body} data-expanded={expanded || undefined} tabIndex={0} aria-label={tr('Model reasoning')} onScroll={e => setStick(atBottom(e.currentTarget))}>
          <div ref={content}>{paragraphs.length > 1 ? paragraphs.map((para, idx) => <p className="rz__para" key={idx}>{para}</p>) : text}</div>
        </div>
      ) : null}
      {open && thinking && !stick ? <button type="button" className="rz__jump" onClick={() => { setStick(true); }}><Icon name="chevron" size={11}/>{tr('Jump to latest')}</button> : null}
    </div>
    {open && (overflows || expanded) ? (
      <Btn size="sm" variant="ghost" className="rz__size" aria-controls={bodyId} aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
        {tr(expanded ? 'Less' : 'More')}
      </Btn>
    ) : null}
  </details>;
}
