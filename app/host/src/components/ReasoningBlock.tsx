import { useEffect, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import type { ChatMessage } from '../lib/types';
import { atBottom, lastReasoningLine, thoughtDuration } from '../lib/reasoning';
import { Icon } from './ui';

/**
 * The model's reasoning as one quiet line above its answer. Closed by default: while it reasons the line shows what it is thinking about,
 * afterwards "Thought for 38s". Opened, it is a short muted box that follows the newest line unless the person scrolls up.
 */
export function ReasoningBlock({ message }: { message: ChatMessage }) {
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
  const took = thoughtDuration(message.reasoningMs);
  const label = thinking ? lastReasoningLine(text) || tr('Thinking…') : took ? tr('Thought for {0}', [took]) : tr('Reasoning');
  const paragraphs = text.split(/\r?\n\s*\r?\n/).map(p => p.trim()).filter(Boolean);
  return <details className="rz" open={open} data-live={thinking || undefined} data-streaming={message.streaming || undefined} onToggle={e => setOpen(e.currentTarget.open)}>
    <summary><span className="rz__icon"><Icon name="thinking" size={14}/></span><span className="rz__label">{label}</span>{liveTook ? <span className="rz__time">{liveTook}</span> : null}<Icon name="chevron" size={12} className="rz__chev"/></summary>
    <div className="rz__panel">
      <div className="rz__body" ref={body} tabIndex={0} aria-label={tr('Model reasoning')} onScroll={e => setStick(atBottom(e.currentTarget))}>
        {paragraphs.length > 1 ? paragraphs.map((para, idx) => <p className="rz__para" key={idx}>{para}</p>) : text}
      </div>
      {open && thinking && !stick ? <button type="button" className="rz__jump" onClick={() => { setStick(true); }}><Icon name="chevron" size={11}/>{tr('Jump to latest')}</button> : null}
    </div>
  </details>;
}
