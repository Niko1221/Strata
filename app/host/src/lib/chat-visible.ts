import type { ChatMessage } from './types';

/** Without a trusted boundary, prefer the existing file preview to exposing file contents. */
export function visiblePrompt(m: Pick<ChatMessage, 'content' | 'promptOffset' | 'attachments'>, reply?: string) {
  if (!m.attachments?.length) return reply ?? m.content;
  const start = m.promptOffset;
  if (start === undefined || !Number.isSafeInteger(start) || start <= 0 || start > m.content.length ||
      m.attachments.some(a => a.end !== undefined && a.end > start)) return '';
  return m.content.slice(start);
}

export function visibleAnswer(m: Pick<ChatMessage, 'content' | 'blocks' | 'finalTextAt'>) {
  if (m.finalTextAt && m.finalTextAt > 0 && m.content.slice(m.finalTextAt).trim()) return m.content.slice(m.finalTextAt);
  const last = m.blocks?.at(-1);
  if (last?.kind === 'text' && last.text.trim() && m.blocks?.some(b => b.kind === 'group')) return last.text;
  return m.content;
}
