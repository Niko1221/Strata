import { useLayoutEffect, useRef, useState, type MouseEvent, type ReactNode } from 'react';
import { tr } from '../lib/i18n';
import { isLikelyLongPrompt, PROMPT_COLLAPSE_LINES, shouldCollapseHeight } from '../lib/collapsible-prompt';
import { Icon } from './ui';

/**
 * Clamps long user prompts to ~6 visible lines with a seamless bottom fade and one-click Show more / Show less toggle.
 * Short prompts (<= 6 lines) render untouched with zero toggle clutter.
 */
export function CollapsiblePrompt({ text, children }: { text: string; children: ReactNode }) {
  const [expanded, setExpanded] = useState(false);
  const [collapsible, setCollapsible] = useState(() => isLikelyLongPrompt(text, PROMPT_COLLAPSE_LINES));
  const contentRef = useRef<HTMLDivElement>(null);

  useLayoutEffect(() => {
    const el = contentRef.current;
    if (!el) return;
    const measure = () => {
      if (el.scrollHeight <= 0 && el.clientHeight <= 0) return;
      const style = getComputedStyle(el);
      const parsedLine = parseFloat(style.lineHeight);
      const parsedFont = parseFloat(style.fontSize) || 17;
      const lineHeight = Number.isFinite(parsedLine) && parsedLine > 0 ? parsedLine : parsedFont * 1.52;
      setCollapsible(shouldCollapseHeight(el.scrollHeight, lineHeight, PROMPT_COLLAPSE_LINES));
    };
    measure();
    if (typeof ResizeObserver === 'undefined') return undefined;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [text]);

  const handleContentClick = (e: MouseEvent<HTMLDivElement>) => {
    if (!collapsible || expanded) return;
    const target = e.target instanceof Element ? e.target : null;
    if (target?.closest('a, button, input, textarea, summary')) return;
    if (window.getSelection()?.toString().trim()) return;
    setExpanded(true);
  };

  if (!collapsible) return <>{children}</>;

  return (
    <div className="st-prompt-body" data-collapsible="true" data-expanded={expanded || undefined}>
      <div className="st-prompt-body__content" ref={contentRef} onClick={handleContentClick}>
        {children}
      </div>
      <button
        type="button"
        className="st-prompt-toggle"
        aria-expanded={expanded}
        onClick={() => setExpanded(v => !v)}
      >
        <span>{tr(expanded ? 'Show less' : 'Show more')}</span>
        <Icon name="chevron" size={13} className="st-prompt-toggle__chev" />
      </button>
    </div>
  );
}
