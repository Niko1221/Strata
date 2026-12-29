/** Overlap keeps a visible reading anchor in both adjacent pages. */
export const PAGE_ROWS = 96;
export const PAGE_STEP = PAGE_ROWS / 2;

export function messageRange(total: number, first: number | null, full = false) {
  const max = Math.max(0, total - PAGE_ROWS);
  const start = full ? 0 : Math.max(0, Math.min(first ?? max, max));
  const end = full ? total : Math.min(total, start + PAGE_ROWS);
  return { start, end, older: start > 0, newer: end < total };
}

export function messagePageAt(index: number) {
  return index < 0 ? null : Math.max(0, index - PAGE_STEP);
}
