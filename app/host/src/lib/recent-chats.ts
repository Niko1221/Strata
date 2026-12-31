import type { Session } from './types';

/** The time a chat was last used, as text that sorts: a missing or odd value is empty, which sorts last (a damaged or older chat file must never take the page down). */
const activityOf = (session: Session) => (typeof session?.updatedAt === 'string' ? session.updatedAt : '');

export function recentChats(sessions: Session[], activeId?: string | null) {
  // Keep the five newest non-active chats plus the current one in activity order.
  // Insert after equal timestamps to preserve the same stable shortcut positions.
  const ordered: Session[] = [];
  let hasCurrent = false;
  for (const session of sessions) {
    if (!session || session.archived || session.trashedAt) continue;
    const current = session.id === activeId;
    const date = activityOf(session);
    let at = ordered.length;
    while (at && activityOf(ordered[at - 1]).localeCompare(date) < 0) at--;
    if (!current && at === ordered.length && ordered.length >= (hasCurrent ? 6 : 5)) continue;
    ordered.splice(at, 0, session);
    hasCurrent ||= current;
    if (ordered.length > (hasCurrent ? 6 : 5)) {
      ordered.splice(ordered.at(-1)?.id === activeId ? -2 : -1, 1);
    }
  }
  return ordered;
}

export function recentChatDescription(session: Session) {
  const messages = Array.isArray(session?.messages) ? session.messages.filter(message => !!message && typeof message === 'object') : [];
  const message = messages.filter(message => message.role === 'user').at(-1) ?? messages.at(-1);
  if (!message && session?.unloaded) return (session.title || '').trim();
  const text = (typeof message?.content === 'string' ? message.content : '').replace(/\s+/g, ' ').trim() || 'No messages yet';
  return text.length > 160 ? `${text.slice(0, 157).trimEnd()}…` : text;
}
