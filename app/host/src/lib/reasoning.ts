const cleanReasoningLine = (l: string) => l.replace(/^[\s>*#\-•\d.]+/, '').replace(/[*_`]/g, '').replace(/([a-z])\.([A-Z])/g, '$1. $2').trim();

/** The newest line of the model's reasoning, trimmed for one compact row (while it is still reasoning, the row shows what it is thinking about). */
export function lastReasoningLine(text: string | undefined, max = 110): string {
  const src = String(text ?? '');
  /* Scanned from the end: this row is redrawn on every token flush while the model thinks, and splitting the
     whole reasoning text — every line cleaned by three regexes — to read its last line was O(length) per flush.
     Lines that clean to nothing (a lone marker, an empty line) are skipped, as the split-and-filter version did. */
  let end = src.length;
  let line = '';
  while (end > 0) {
    const nl = src.lastIndexOf('\n', end - 1);
    let candidate = src.slice(nl + 1, end);
    if (candidate.endsWith('\r')) candidate = candidate.slice(0, -1);
    const cleaned = cleanReasoningLine(candidate);
    if (cleaned) { line = cleaned; break; }
    if (nl < 0) break;
    end = nl;
  }
  return line.length > max ? `${line.slice(0, max - 1)}…` : line;
}

/** "38s", "1m 04s": how long the model reasoned. null when it is too short to be worth saying. */
export function thoughtDuration(ms: number | undefined): string | null {
  if (typeof ms !== 'number' || !Number.isFinite(ms) || ms < 1000) return null;
  const total = Math.round(ms / 1000);
  return total < 60 ? `${total}s` : `${Math.floor(total / 60)}m ${String(total % 60).padStart(2, '0')}s`;
}

/** Is a scrolling box at its bottom (within a few pixels)? Reasoning sticks to the bottom only while the person has not scrolled up. */
export function atBottom(el: { scrollHeight: number; scrollTop: number; clientHeight: number }, slack = 24): boolean {
  return el.scrollHeight - el.scrollTop - el.clientHeight <= slack;
}
