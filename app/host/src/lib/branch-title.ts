/**
 * Clean branch naming (#8594, #11428):
 * Strips trailing "(branch)" and numbered "(2)", "(3)"... suffixes (1–3 digits so years like "(2026)" stay intact),
 * then returns "<Base> (2)", "<Base> (3)", etc., strictly above any existing sibling number.
 */
export function baseBranchTitle(title: string): string {
  const raw = title.trim();
  if (!raw) return 'New conversation';
  let base = raw;
  for (;;) {
    const next = base.replace(/\s+\((?:branch|[2-9]|[1-9]\d{1,2})\)$/i, '').trim();
    if (next === base || !next) break;
    base = next;
  }
  return base || raw;
}

export function nextBranchTitle(sourceTitle: string, existingTitles: Iterable<string>): string {
  const base = baseBranchTitle(sourceTitle);
  const lowerBase = base.toLowerCase();
  const escaped = lowerBase.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const siblingRe = new RegExp(`^${escaped}\\s+\\(([2-9]|[1-9]\\d{1,2})\\)$`, 'i');
  let max = 1;
  for (const raw of existingTitles) {
    if (typeof raw !== 'string') continue;
    const match = siblingRe.exec(raw.trim());
    if (match) {
      const n = Number(match[1]);
      if (Number.isFinite(n) && n > max) max = n;
    }
  }
  return `${base} (${max + 1})`;
}
