import { useCallback, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore, type RefObject } from 'react';
import { flushSync } from 'react-dom';
import { getHistoryJump, observeHistoryJump, type HistoryJump } from './chat-history';
import { messagePageAt, messageRange, PAGE_STEP } from './chat-page';
import type { Session } from './types';

const JUMP = 'strata:message-jump';
export function jumpToMessage(id: string) {
  window.dispatchEvent(new CustomEvent(JUMP, { detail: id }));
}

type Cursor = { owner: string; hit: HistoryJump | null; first: number | null; full?: boolean };
type Anchor = { owner: string; id: string; y: number; focus: boolean };

function rowFor(view: HTMLElement, id: string) {
  return view.querySelector<HTMLElement>('.st-msg[data-message-id="' + CSS.escape(id) + '"]');
}

/** Keep all model input and export data intact. Only the visible conversation
 * gets a range, with an explicit unpaged fallback for native Find and selection. */
export function useMessagePage(session: Session | null, view: RefObject<HTMLElement | null>, pinned: RefObject<boolean>) {
  const owner = session?.id ?? '';
  const count = session?.messages.length ?? 0;
  const hit = useSyncExternalStore(observeHistoryJump, getHistoryJump);
  const target = hit?.sessionId === owner ? hit.messages[hit.index] : undefined;
  const saved = useRef(new Map<string, number>());
  const [cursor, setCursor] = useState<Cursor>();
  const anchor = useRef<Anchor | null>(null);
  const here = cursor?.owner === owner && (!target || cursor.hit === hit);
  const first = here ? cursor.first : target ? messagePageAt(session!.messages.findIndex(m => m.id === target)) : saved.current.get(owner) ?? null;
  const full = !!session?.showcase || (here && !!cursor.full);
  const page = messageRange(count, first, full);
  const { start, end, newer } = page;
  const latest = useRef({ owner, hit, newer, full });
  latest.current = { owner, hit, newer, full };
  const last = useCallback(() => {
    const current = latest.current;
    if (current.newer) setCursor({ ...current, first: null });
    saved.current.delete(current.owner);
    return current.newer;
  }, []);
  const remember = () => {
    if (newer || full) saved.current.set(owner, start);
    else saved.current.delete(owner);
  };

  const shift = (step: number | 'all', keyboard = false) => {
    const el = view.current;
    if (!el || !session) return;
    const rect = el.getBoundingClientRect();
    const rows = [...el.querySelectorAll<HTMLElement>('.st-msg[data-message-id]')];
    const visible = rows.find(row => row.getBoundingClientRect().bottom > rect.top + 10) ?? rows.at(-1);
    const selection = window.getSelection();
    const selected = selection && !selection.isCollapsed && selection.anchorNode && el.contains(selection.anchorNode);
    const expand = step === 'all' || !!selected;
    const next = expand ? 0 : start + step;
    // The overlap is identical on each side. Restore by message, not by an
    // estimate of row heights (code, images and disclosures can all resize).
    if (visible) anchor.current = { owner, id: visible.dataset.messageId!, y: visible.getBoundingClientRect().top - rect.top, focus: keyboard };
    pinned.current = false;
    setCursor({ owner, hit, first: next, full: expand });
  };
  useLayoutEffect(() => {
    const el = view.current;
    const previous = anchor.current;
    anchor.current = null;
    if (!el) return;
    if (previous?.owner === owner) {
      const row = rowFor(el, previous.id);
      if (!row) return;
      const rect = el.getBoundingClientRect();
      el.scrollTop += (row.getBoundingClientRect().top - rect.top - previous.y) / (rect.height / el.clientHeight || 1);
      if (previous.focus) {
        row.tabIndex = -1;
        row.focus({ preventScroll: true });
      }
      // The WebView may replace a placeholder height on the following paint.
      const savedTop = el.scrollTop;
      const frame = requestAnimationFrame(() => {
        if (!row.isConnected || Math.abs(el.scrollTop - savedTop) > 3) return;
        const bounds = el.getBoundingClientRect();
        el.scrollTop += (row.getBoundingClientRect().top - bounds.top - previous.y) / (bounds.height / el.clientHeight || 1);
      });
      return () => cancelAnimationFrame(frame);
    } else if (pinned.current && !newer) el.scrollTop = el.scrollHeight;
  }, [owner, start, end, full, newer, pinned, view]);

  const source = useRef(session);
  source.current = session;
  const unpage = useRef(shift);
  unpage.current = shift;
  useEffect(() => {
    const show = (event: Event) => {
      const id = (event as CustomEvent<string>).detail;
      const el = view.current;
      if (!id || !el) return;
      const current = latest.current;
      const index = source.current?.messages.findIndex(row => row.id === id) ?? -1;
      if (index < 0) return;
      pinned.current = false;
      if (!rowFor(el,id)) setCursor({ owner: current.owner, hit: current.hit, first: messagePageAt(index) });
      requestAnimationFrame(() => {
        if (latest.current.owner !== current.owner) return;
        const row = rowFor(el,id);
        if (!row) return;
        row.tabIndex = -1;
        row.focus({ preventScroll: true });
        row.scrollIntoView({ block: 'center', behavior: 'instant' });
      });
    };
    const find = (e: KeyboardEvent) => {
      if (!(e.ctrlKey || e.metaKey) || e.altKey || e.shiftKey || e.key.toLowerCase() !== 'f' || e.defaultPrevented ||
          (e.target instanceof Element && e.target.closest('[role=dialog]')) || latest.current.full) return;
      // The WebView starts its native text scan immediately after keydown.
      flushSync(() => unpage.current('all'));
    };
    window.addEventListener(JUMP, show);
    window.addEventListener('keydown', find);
    return () => { window.removeEventListener(JUMP, show); window.removeEventListener('keydown', find); };
  }, [view, pinned]);

  return { ...page, full, last, shift, remember,
    olderRows: Math.min(start, PAGE_STEP), newerRows: Math.min(count - end, PAGE_STEP) };
}
