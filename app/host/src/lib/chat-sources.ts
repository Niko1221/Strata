import { inlineParts, splitLinks } from './autolink';
import { closesFence, openFence, type MarkdownFence } from './markdown-fence';
import type { ToolCall } from './types';

export type SourceState = 'Opened' | 'Failed' | 'Declined' | 'Redirected' | 'Unconfirmed';

function page(raw: unknown) {
  if (typeof raw !== 'string') return;
  try {
    const url = new URL(raw);
    if (!['https:', 'http:'].includes(url.protocol) || url.username || url.password) return;
    url.hash = '';
    return url.href;
  } catch { return; }
}

/** A search result or a model-written link alone cannot demonstrate access.
 * Keep fragments on the same document, but never merge paths, hosts or queries. */
function citedPages(text: string) {
  const cited = new Set<string>();
  let fence: MarkdownFence | null = null;
  for (const line of text.split('\n')) {
    if (fence) {
      if (closesFence(line, fence)) fence = null;
      continue;
    }
    fence = openFence(line);
    if (fence || !/https?:\/\//i.test(line)) continue;
    for (const [i, part] of inlineParts(line).entries()) {
      // Rendered code spans, images and emphasized text do not produce citation links.
      if (i % 2) {
        const url = page(/^\[[^\]]+\]\(([^)]+)\)$/.exec(part)?.[1]);
        if (url) cited.add(url);
      } else {
        for (const piece of splitLinks(part)) {
          const url = page(piece.href);
          if (url) cited.add(url);
        }
      }
    }
  }
  return cited;
}

export function sourceEvidence(text: string, tools?: readonly ToolCall[]) {
  if (!tools?.some(t => !t.superseded && (t.name === 'web_fetch' || t.name === 'web_search'))) return [];
  const sources = new Map<string,SourceState>();
  for (const t of tools) {
    if (t.name !== 'web_fetch' || t.superseded) continue;
    const url = page(t.args?.url);
    if (!url) continue;
    const result = t.result?.trim() ?? '';
    const redirect = /^(?:redirect(?:ed)?\s*(?:to)?|final url)\s*:?\s*(https?:\/\/\S+)/im.exec(result);
    const failed = /^(?:error\b|(?:http(?:\/\S+)?|status)\s*:?\s*[45]\d\d\b)/i.test(result);
    const state: SourceState = t.state === 'denied' ? 'Declined' : t.state === 'error' || failed ? 'Failed'
      : t.state !== 'done' || !result || result === '(no output)' ? 'Unconfirmed'
      : (redirect && page(redirect[1]) !== url) || /^HTTP(?:\/\S+)?\s+3\d\d\b/i.test(result) ? 'Redirected' : 'Opened';
    if (sources.get(url) !== 'Opened') sources.set(url,state);
  }
  const cited = citedPages(text);
  for (const url of cited) if (!sources.has(url)) sources.set(url,'Unconfirmed');
  return [...sources].map(([url,state]) => ({url,state,cited:cited.has(url)}));
}

/** Other visits remain inspectable but never lend an unrelated citation a successful status. */
export function webSummary(text: string, tools?: readonly ToolCall[]) {
  const all = sourceEvidence(text, tools);
  if (!all.length) return null;
  const cited = all.filter(s => s.cited);
  const primary = cited.length ? cited : all;
  const other = cited.length ? all.filter(s => !s.cited) : [];
  return { primary, other, cited: !!cited.length, opened: primary.filter(s => s.state === 'Opened').length };
}
