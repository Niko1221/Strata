/** Pure layout/text thresholds for collapsible long user message bubbles. */
export const PROMPT_COLLAPSE_LINES = 6;
export const PROMPT_COLLAPSE_TOLERANCE_PX = 8;

/**
 * Deterministic initial estimate (also used for SSR/non-layout environments) of whether a user prompt
 * is long enough to start collapsed to ~6 lines. Short prompts stay untouched with zero toggle clutter.
 */
export function isLikelyLongPrompt(text: string | undefined | null, maxLines = PROMPT_COLLAPSE_LINES): boolean {
  const value = String(text ?? '').trim();
  if (!value) return false;
  const lines = value.split(/\r?\n/);
  if (lines.length > maxLines) return true;
  // Estimate wrapped lines (~72 chars per line in a 780px chat column).
  let estimated = 0;
  for (const line of lines) {
    estimated += Math.max(1, Math.ceil(line.length / 72));
    if (estimated > maxLines) return true;
  }
  return false;
}

/** True when rendered content height materially exceeds `maxLines` of line-height. */
export function shouldCollapseHeight(
  scrollHeight: number,
  lineHeight: number,
  maxLines = PROMPT_COLLAPSE_LINES,
  tolerancePx = PROMPT_COLLAPSE_TOLERANCE_PX,
): boolean {
  if (!Number.isFinite(scrollHeight) || !Number.isFinite(lineHeight) || lineHeight <= 0) return false;
  return scrollHeight > Math.ceil(lineHeight * maxLines) + tolerancePx;
}
