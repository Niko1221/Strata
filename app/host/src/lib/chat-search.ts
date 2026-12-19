import type { ChatMessage } from './types';

/**
 * The messages of a conversation whose text holds the query (case-insensitive), in chat order. An empty or blank query matches nothing, so
 * the search starts quiet. Only the message text is searched; tool calls and files are not part of this finding.
 */
export function searchMessages(messages: ChatMessage[], query: string): string[] {
  const q = query.trim().toLowerCase();
  if (!q) return [];
  const ids: string[] = [];
  for (const m of messages) {
    if (typeof m.content === 'string' && m.content.toLowerCase().includes(q)) ids.push(m.id);
  }
  return ids;
}