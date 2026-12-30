/** Portable Unicode-safe Markdown export for active chat sessions. */
import { tidyAnswer } from './answer-text';
import type { Session } from './types';

export function markdownFilename(title: string): string {
  const safe = title.replace(/[^\p{L}\p{N}._-]+/gu, '-').replace(/^-+|-+$/g, '').slice(0, 80);
  return `${safe || 'chat'}.md`;
}

export function sessionMarkdown(
  session: Session,
  renderContent: (m: Session['messages'][number]) => string = m => (m.role === 'assistant' ? tidyAnswer(m.content) : m.content),
): string {
  const parts: string[] = [`# ${session.title || 'Chat'}`];
  for (const m of session.messages) {
    const roleHeading = m.role === 'user' ? 'User' : m.role === 'assistant' ? (m.local ? 'Note' : 'Assistant') : 'System';
    const body = renderContent(m);
    const chunks: string[] = [`## ${roleHeading}`];
    if (m.reasoning?.trim()) {
      chunks.push(`<details>\n<summary>Reasoning</summary>\n\n${m.reasoning.trim()}\n\n</details>`);
    }
    if (body?.trim()) {
      chunks.push(body);
    } else if (m.error?.trim()) {
      chunks.push(`> ${m.error.trim()}`);
    }
    parts.push(chunks.join('\n\n'));
  }
  return parts.join('\n\n');
}

export function downloadSessionMarkdown(session: Session, text = sessionMarkdown(session)) {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/markdown;charset=utf-8' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = markdownFilename(session.title);
  document.body.append(link);
  link.click();
  link.remove();
  // Keep the Blob alive until browsers have started consuming the download.
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
