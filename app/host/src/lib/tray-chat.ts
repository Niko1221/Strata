import type { ChatMessage, Session, Workspace } from './types';
import { workspaceIdForSession } from './session-workspace';

function completion(m: ChatMessage) {
  if (m.role !== 'assistant' || m.local || m.demo || m.example || m.interrupted || m.stopped || m.error ||
      m.streaming || m.completedAt === null || !m.content?.trim()) return 0;
  // Older chats store start and elapsed time. Never use a rename/read timestamp.
  const time = m.completedAt ?? (Date.parse(m.at) + (m.durationMs ?? 0));
  return Number.isFinite(time) ? time : 0;
}

type Library = { activeWorkspace: string | null; sessions: Session[]; workspaces: Workspace[] };
export function latestFinishedAt(messages: ChatMessage[]) {
  for (let i = messages.length - 1; i >= 0; --i) {
    const time = completion(messages[i]);
    if (time) return time;
  }
  return 0;
}

export function latestFinishedChat({ activeWorkspace, sessions, workspaces }: Library) {
  if (!activeWorkspace) return '';
  let latest = '', when = 0;
  for (const chat of sessions) {
    if (chat.archived || chat.trashedAt || chat.showcase || workspaceIdForSession(workspaces, chat) !== activeWorkspace) continue;
    const time = chat.summary?.latestFinishedAt ?? latestFinishedAt(chat.summary?.boardMessages ?? chat.messages);
    if (time > when) { latest = chat.id; when = time; }
  }
  return latest;
}
