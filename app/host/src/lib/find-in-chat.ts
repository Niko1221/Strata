/**
 * In-chat text search (#9694): searches visible text inside the open chat,
 * matching across inline formatting (bold, code, links, syntax spans) and
 * staying in sync as folded <details> blocks open or close.
 */
export const FIND_EVENT = 'strata:find-in-chat';
export const FIND_HIGHLIGHT_ALL = 'strata-find';
export const FIND_HIGHLIGHT_CURRENT = 'strata-find-active';

export interface TextPiece<N = Text> {
  text: string;
  node: N;
}

export interface SegmentMatch<N = Text> {
  startNode: N;
  startOffset: number;
  endNode: N;
  endOffset: number;
}

const SKIP_TAGS = new Set(['SCRIPT', 'STYLE', 'NOSCRIPT', 'TEMPLATE', 'SVG']);
const BLOCK_TAGS = new Set([
  'ADDRESS', 'ARTICLE', 'ASIDE', 'BLOCKQUOTE', 'DD', 'DETAILS', 'DIV', 'DL', 'DT',
  'FIGCAPTION', 'FIGURE', 'FOOTER', 'FORM', 'H1', 'H2', 'H3', 'H4', 'H5', 'H6',
  'HEADER', 'HR', 'LI', 'MAIN', 'NAV', 'OL', 'P', 'PRE', 'SECTION', 'SUMMARY',
  'TABLE', 'TBODY', 'TD', 'TFOOT', 'TH', 'THEAD', 'TR', 'UL',
]);
const SKIP_SELECTOR = '.chat-page, .st-msg__actions, .codeblock__head, .findbar, .quote-selection, .rz__jump, button.copybtn';

export function wrapIndex(index: number, delta: number, total: number): number {
  if (total <= 0) return -1;
  const base = index < 0 || index >= total ? (delta >= 0 ? -1 : 0) : index;
  return ((base + delta) % total + total) % total;
}

/**
 * Find all case-insensitive non-overlapping matches of `query` across contiguous
 * inline text pieces (e.g. plain text + <strong> + <code> inside one paragraph).
 * Safely handles Unicode characters whose lowercase form changes UTF-16 length.
 */
export function findInSegments<N>(pieces: readonly TextPiece<N>[], query: string): SegmentMatch<N>[] {
  const needle = query.toLowerCase();
  if (!needle || !pieces.length) return [];

  // Map each lowercase code unit back to its source piece index and UTF-16 offset.
  let combinedLower = '';
  const mapPiece: number[] = [];
  const mapOffset: number[] = [];
  const mapEndOffset: number[] = [];

  for (let p = 0; p < pieces.length; p++) {
    const raw = pieces[p].text;
    if (!raw) continue;
    const lower = raw.toLowerCase();
    if (lower.length === raw.length) {
      combinedLower += lower;
      for (let i = 0; i < raw.length; i++) {
        mapPiece.push(p);
        mapOffset.push(i);
        mapEndOffset.push(i + 1);
      }
    } else {
      for (let i = 0; i < raw.length; i++) {
        const ch = raw[i];
        const chLower = ch.toLowerCase();
        combinedLower += chLower;
        for (let k = 0; k < chLower.length; k++) {
          mapPiece.push(p);
          mapOffset.push(i);
          mapEndOffset.push(i + 1);
        }
      }
    }
  }

  if (!combinedLower || needle.length > combinedLower.length) return [];
  const matches: SegmentMatch<N>[] = [];
  let at = 0;
  while (at <= combinedLower.length - needle.length) {
    const idx = combinedLower.indexOf(needle, at);
    if (idx < 0) break;
    const last = idx + needle.length - 1;
    matches.push({
      startNode: pieces[mapPiece[idx]].node,
      startOffset: mapOffset[idx],
      endNode: pieces[mapPiece[last]].node,
      endOffset: mapEndOffset[last],
    });
    at = idx + needle.length;
  }
  return matches;
}

function isSkippedElement(el: Element): boolean {
  if (SKIP_TAGS.has(el.tagName)) return true;
  if (el.hasAttribute('hidden') || el.getAttribute('aria-hidden') === 'true') return true;
  if (typeof el.matches === 'function' && el.matches(SKIP_SELECTOR)) return true;
  return false;
}

/**
 * Walk `root` and group visible text nodes by block boundaries.
 * Text inside a closed <details> body (outside its direct <summary>) is excluded
 * so folded reasoning/work blocks aren't counted until opened.
 */
export function collectVisibleTextGroups(root: Element): TextPiece<Text>[][] {
  const groups: TextPiece<Text>[][] = [];
  let current: TextPiece<Text>[] = [];

  const flush = () => {
    if (current.length) {
      groups.push(current);
      current = [];
    }
  };

  const walk = (node: Node) => {
    if (node.nodeType === 3 /* Node.TEXT_NODE */) {
      const text = node.nodeValue ?? '';
      if (text) current.push({ text, node: node as Text });
      return;
    }
    if (node.nodeType !== 1 /* Node.ELEMENT_NODE */) return;
    const el = node as Element;
    if (el !== root && isSkippedElement(el)) return;

    const isBlock = el !== root && BLOCK_TAGS.has(el.tagName);
    if (isBlock) flush();

    if (el.tagName === 'DETAILS' && !(el as HTMLDetailsElement).open) {
      for (const child of Array.from(el.childNodes)) {
        if (child.nodeType === 1 && (child as Element).tagName === 'SUMMARY') {
          walk(child);
        }
      }
      if (isBlock) flush();
      return;
    }

    if (el.tagName === 'BR') {
      flush();
      return;
    }

    for (const child of Array.from(el.childNodes)) {
      walk(child);
    }
    if (isBlock) flush();
  };

  walk(root);
  flush();
  return groups;
}

export function findChatMatches(root: Element | null, query: string): Range[] {
  const trimmed = query.trim();
  if (!root || !trimmed) return [];
  const doc = root.ownerDocument;
  if (!doc || typeof doc.createRange !== 'function') return [];

  const groups = collectVisibleTextGroups(root);
  const ranges: Range[] = [];
  for (const group of groups) {
    for (const hit of findInSegments(group, trimmed)) {
      try {
        const range = doc.createRange();
        range.setStart(hit.startNode, hit.startOffset);
        range.setEnd(hit.endNode, hit.endOffset);
        ranges.push(range);
      } catch {
        // Ignore stale or detached node offsets during rapid streaming updates.
      }
    }
  }
  return ranges;
}

type HighlightRegistryLike = {
  set(name: string, value: unknown): void;
  delete(name: string): void;
};

function highlightRegistry(): HighlightRegistryLike | null {
  const css = (globalThis as { CSS?: { highlights?: HighlightRegistryLike } }).CSS;
  return css && css.highlights && typeof (globalThis as { Highlight?: unknown }).Highlight === 'function'
    ? css.highlights
    : null;
}

export function clearFindHighlights(): void {
  const reg = highlightRegistry();
  if (!reg) return;
  reg.delete(FIND_HIGHLIGHT_ALL);
  reg.delete(FIND_HIGHLIGHT_CURRENT);
}

export function applyFindHighlights(ranges: readonly Range[], activeIndex: number): void {
  const reg = highlightRegistry();
  if (!reg) return;
  const HighlightCtor = (globalThis as unknown as { Highlight: new (...items: Range[]) => unknown }).Highlight;
  if (!ranges.length) {
    reg.delete(FIND_HIGHLIGHT_ALL);
    reg.delete(FIND_HIGHLIGHT_CURRENT);
    return;
  }
  reg.set(FIND_HIGHLIGHT_ALL, new HighlightCtor(...ranges));
  const active = activeIndex >= 0 && activeIndex < ranges.length ? ranges[activeIndex] : null;
  if (active) reg.set(FIND_HIGHLIGHT_CURRENT, new HighlightCtor(active));
  else reg.delete(FIND_HIGHLIGHT_CURRENT);
}
