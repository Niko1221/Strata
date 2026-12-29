import type { ChatMessage, Session } from './types';

export type ChatFilter = 'All' | 'Drafts' | 'Working' | 'Unread' | 'Archived' | 'Trash';
export type HistoryView = { query: string; filter: ChatFilter; workspace: string; selectedId?: string };
export const historyEvent = 'strata:chat-history';

export function openChatHistory(query = '', restore?: HistoryView) {
  const detail: HistoryView = restore ?? { query, filter: 'All', workspace: '' };
  window.dispatchEvent(new CustomEvent(historyEvent, { detail }));
}

export type HistoryMatch = { messageId: string; excerpt: string };

function excerpt(text: string, start: number, length: number) {
  const from = Math.max(0, start - 34);
  const to = Math.min(text.length, start + length + 72);
  return (from ? '…' : '') + text.slice(from, to).replace(/[\r\n\t]/g, ' ') + (to < text.length ? '…' : '');
}

function fileMatch(msg: ChatMessage, query: string) {
  const matches = (name: string) => name?.toLowerCase().includes(query);
  return msg.attachments?.find(f => matches(f.name))?.name
      ?? msg.artifacts?.find(a => matches(a.title))?.title
      ?? msg.photos?.find(p => matches(p.name))?.name
      ?? msg.deliverables?.find(f => matches(f.name))?.name
      ?? msg.media?.find(m => matches(m.title))?.title;
}

/** One hit per message. Search results need only the first. On selection find the rest
 * for stepping in that one conversation. Retain the previous cross-message phrase match. */
export function historyMatches(session: Pick<Session, 'title' | 'messages'>, term: string, firstOnly = false) {
  const query = term.trim().toLowerCase();
  const matches: HistoryMatch[] = [];
  if (!query) return matches;
  const phrase = query.includes(' ');
  let tail = phrase ? session.title.slice(-query.length) : '';
  for (const msg of session.messages) {
    const text = (msg.content || '').slice(msg.attachments?.length ? msg.promptOffset ?? 0 : 0);
    const index = text.toLowerCase().indexOf(query);
    let sample = index >= 0 ? excerpt(text, index, query.length) : fileMatch(msg, query);
    if (phrase) {
      const boundary = tail + ' ' + text.slice(0, query.length);
      const offset = boundary.toLowerCase().indexOf(query);
      if (!sample && offset >= 0 && offset < tail.length && offset + query.length > tail.length + 1) sample = boundary;
      tail = text.length >= query.length ? text.slice(-query.length) : (tail + ' ' + text).slice(-query.length);
    }
    if (sample) {
      matches.push({ messageId: msg.id, excerpt: sample });
      if (firstOnly) break;
    }
  }
  return matches;
}

export type HistoryJump = { sessionId: string; view: HistoryView; messages: string[]; index: number };
// The jump can outlive the history dialog, including while returning from another screen.
// Keep only IDs, never message bodies. The chat consumes this after restoring its scroll.
let jump: HistoryJump | null = null;
const listeners = new Set<() => void>();
export const getHistoryJump = () => jump;
export function observeHistoryJump(fn: () => void) {
  listeners.add(fn);
  return () => { listeners.delete(fn); };
}
export function setHistoryJump(next: HistoryJump | null) {
  if (jump === next) return;
  jump = next;
  for (const notify of listeners) notify();
}
