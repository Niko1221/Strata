/**
 * Clean up an LLM-generated short title for a new conversation:
 * removes reasoning blocks, markdown, surrounding quotes, and trailing punctuation,
 * then caps length on a word boundary.
 */
export function cleanGeneratedTitle(raw) {
  let text = String(raw ?? '')
    .replace(/<think>[\s\S]*?<\/think>/gi, ' ')
    .replace(/<think>[\s\S]*$/gi, ' ')
    .trim();
  const firstLine = text.split(/\r?\n/).map(s => s.trim()).find(Boolean) ?? '';
  text = firstLine
    .replace(/^["'`“”‘’*#:\-\s]+/, '')
    .replace(/["'`“”‘’.,:;!?\s]+$/, '')
    .replace(/\s+/g, ' ')
    .trim();
  if (!text) return null;
  if (text.length <= 60) return text;
  const cut = text.slice(0, 60).replace(/\s+\S*$/, '').trim();
  return cut || text.slice(0, 60).trim();
}

export function buildTitleMessages(prompt, answer) {
  return [
    {
      role: 'system',
      content: 'Write a very short 3 to 6 word title for this conversation. Output only the title text without quotes, markdown, or trailing punctuation.',
    },
    {
      role: 'user',
      content: `User: ${String(prompt ?? '').slice(0, 500)}\nAssistant: ${String(answer ?? '').slice(0, 500)}`.toWellFormed(),
    },
  ];
}
