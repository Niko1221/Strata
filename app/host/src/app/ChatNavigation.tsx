import { createContext, useContext, useEffect, useSyncExternalStore, type RefObject } from 'react';
import { Icon, IconBtn } from '../components/ui';
import { tr } from '../lib/i18n';
import { useAppMode } from '../lib/app-mode';
import { runCommand } from '../lib/commands';
import { focusChatComposer } from '../lib/composer-focus';
import { getHistoryJump, observeHistoryJump, openChatHistory, setHistoryJump } from '../lib/chat-history';
import { useStore } from '../lib/store';

export const SidebarMode = createContext<'visible' | 'hidden' | 'overlay'>('visible');

/** WebKit and Chromium can leave visibility hidden for the first animation
 * frame of an opening rail. Retry while the target is present and unfocused. */
export function focusNavigation(selector: string) {
  let tries = 0;
  function attempt() {
    const active = document.activeElement;
    if (active !== document.body && !active?.closest('.nav[inert]')) return;
    const target = document.querySelector<HTMLElement>(selector);
    if (!target || target.closest('[inert]')) return;
    target.focus({preventScroll:true});
    if (document.activeElement !== target && ++tries < 24) requestAnimationFrame(attempt);
  }
  requestAnimationFrame(attempt);
}

/** Every screen owns its opener in its own header. No floating strip over the content. */
export function SidebarOpener({ chat = false }: { chat?: boolean }) {
  const mode = useContext(SidebarMode);
  const appMode = useAppMode();
  const customChrome = appMode.mode === 'window' && appMode.customChrome === true;
  if (mode === 'visible') return null;
  if (customChrome) {
    return chat ? <div className="sidebar-opener">
      <IconBtn name="new-chat" title={tr('New chat')} onClick={() => { (document.activeElement as HTMLElement | null)?.blur?.(); runCommand('new'); requestAnimationFrame(() => focusChatComposer(document)); }}/>
    </div> : null;
  }
  const overlay = mode === 'overlay';
  return <div className="sidebar-opener">
    <button className="st-btn st-btn--icon" title={tr('Show sidebar')} aria-label={tr('Show sidebar')}
      aria-controls="app-sidebar" aria-haspopup={overlay ? 'dialog' : undefined}
      onClick={() => {
        runCommand('sidebar');
        if (!overlay) focusNavigation('.nav__collapse');
      }}><Icon name="panel" size={19}/></button>
    {chat && <IconBtn name="new-chat" title={tr('New chat')} onClick={() => { (document.activeElement as HTMLElement | null)?.blur?.(); runCommand('new'); requestAnimationFrame(() => focusChatComposer(document)); }}/>}
  </div>;
}

export function ChatNavigation({ title }: { title: string }) {
  const result = useSyncExternalStore(observeHistoryJump, getHistoryJump);
  const sessionId = useStore(s => s.activeSession);
  const hit = result?.sessionId === sessionId ? result : null;
  function search() { openChatHistory('', hit?.view); }
  return <>
    <SidebarOpener chat/>
    <h1 title={title}>
      <button className="chat-history-trigger" aria-haspopup="dialog"
        title={tr(hit ? 'Return to search' : 'Search chats')}
        aria-label={tr(hit ? '{0} · Return to search' : '{0} · Search chats', [title])} onClick={search}>
        {hit && <><Icon name="search" size={15}/><span className="chat-search-back">{tr('Return to search')}</span></>}<span>{title}</span><Icon name="chevron" size={13}/>
      </button>
    </h1>
    {hit && <span className="chat-match-tools">
      {hit.messages.length > 1 && <>
        <IconBtn name="chevron" title={tr('Previous matching message')} onClick={() => setHistoryJump({...hit, index: (hit.index + hit.messages.length - 1) % hit.messages.length})}/>
        <span role="status">{hit.index+1}/{hit.messages.length}</span>
        <IconBtn name="chevron" title={tr('Next matching message')} onClick={() => setHistoryJump({...hit, index: (hit.index + 1) % hit.messages.length})}/>
      </>}
      <IconBtn name="x" title={tr('Close search highlights')} onClick={() => setHistoryJump(null)}/>
    </span>}
  </>;
}

// Use CSS highlights where available, without rewriting the Markdown or breaking copy.
function highlight(message: HTMLElement, term: string) {
  if (!CSS.highlights || typeof Highlight === 'undefined') return;
  const walker = document.createTreeWalker(message, NodeFilter.SHOW_TEXT);
  const ranges = new Highlight();
  const needle = term.trim().toLowerCase();
  if (!needle) return;
  while (walker.nextNode() && ranges.size < 100) {
    const node = walker.currentNode;
    const raw = node.nodeValue ?? '';
    const text = raw.toLowerCase();
    if (text.length !== raw.length) continue;
    let offset = text.indexOf(needle);
    while (offset >= 0 && ranges.size < 100) {
      const range = new Range();
      range.setStart(node, offset);
      range.setEnd(node, offset + needle.length);
      ranges.add(range);
      offset = text.indexOf(needle, offset + needle.length);
    }
  }
  if (!ranges.size) return;
  CSS.highlights.set('chat-history', ranges);
  // A match inside collapsed details can have bounds even while it is hidden.
  for (const range of ranges) {
    if (!(range instanceof Range)) continue;
    if (range.startContainer.parentElement?.checkVisibility?.({ checkVisibilityCSS: true }) === false) continue;
    const bounds = range.getBoundingClientRect();
    if (bounds.width && bounds.height) return bounds;
  }
}

export function useHistoryJump(
  sessionId: string | null | undefined,
  scroller: RefObject<HTMLElement | null>,
  pinned: RefObject<boolean>,
  readerInput: RefObject<number>,
) {
  const hit = useSyncExternalStore(observeHistoryJump, getHistoryJump);
  useEffect(() => {
    const scroll = scroller.current;
    if (!hit || !scroll || hit.sessionId !== sessionId) return;
    const id = hit.messages[hit.index];
    let row: HTMLElement | null = null;
    const frame = requestAnimationFrame(() => {
      if (hit.view.filter === 'Drafts' && getHistoryJump() === hit) {
        const active = document.activeElement;
        if (active === document.body || active?.closest('.nav-search-open, .sidebar-opener, .chat-history-trigger')) {
          document.querySelector<HTMLTextAreaElement>('.main textarea[rows="1"]:not(:disabled)')?.focus({preventScroll:true});
        }
      }
      if (!id) return; // A title-only match still has a route back to search.
      row = scroll.querySelector<HTMLElement>('.st-msg[data-message-id="' + CSS.escape(id) + '"]');
      if (!row) {
        setHistoryJump(null);
        return;
      }
      pinned.current = false;
      readerInput.current = Date.now();
      row.classList.add('history-target');
      row.scrollIntoView({ block: 'center', behavior: 'instant' });
      const bounds = highlight(row, hit.view.query);
      if (bounds) {
        row.classList.add('history-text-match');
        const viewport = scroll.getBoundingClientRect();
        if (bounds.top < viewport.top + 80 || bounds.bottom > viewport.bottom - 20) {
          scroll.scrollTop += (bounds.top - viewport.top - viewport.height * .4) * scroll.clientHeight / viewport.height;
        }
      }
      if (!document.activeElement?.closest('.chat-match-tools')) {
        row.tabIndex = -1;
        row.focus({ preventScroll: true });
      }
    });
    const back = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented || event.isComposing || event.keyCode === 229) return;
      if (!(event.target as Element)?.closest('.main') || (event.target as Element).closest('textarea,input,select,[contenteditable=true],[role=dialog]')) return;
      event.preventDefault();
      openChatHistory('', hit.view);
    };
    document.addEventListener('keydown', back);
    return () => {
      cancelAnimationFrame(frame);
      row?.classList.remove('history-target', 'history-text-match');
      row?.removeAttribute('tabindex');
      CSS.highlights?.delete('chat-history');
      document.removeEventListener('keydown', back);
    };
  }, [sessionId, hit, scroller, pinned, readerInput]);
}
