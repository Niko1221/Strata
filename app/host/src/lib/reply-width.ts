/**
 * #5066: how wide the text of an answer may run. Comfortable is what the app always did (56ch, about 66 characters a line); Wide is about 72ch, the top of the
 * 45-75 band the stylesheet aims at; Full width lets the text fill the column the way tables and code already do. The choice sets `data-measure` on the page
 * root, and the stylesheet moves its one token, --st-measure, so Focus reading (which sizes its column from the same token) follows it too.
 */
export type ReplyWidth = 'comfortable' | 'wide' | 'full';
export const REPLY_WIDTHS: readonly ReplyWidth[] = ['comfortable', 'wide', 'full'];
export const DEFAULT_REPLY_WIDTH: ReplyWidth = 'comfortable';
export const validReplyWidth = (value: unknown): ReplyWidth => REPLY_WIDTHS.includes(value as ReplyWidth) ? value as ReplyWidth : DEFAULT_REPLY_WIDTH;

/** The width a chat actually uses: its own choice while the toolbar toggle is on, otherwise the global setting. Both are sanitized. */
export function effectiveReplyWidth(global: ReplyWidth, chat: unknown, toggle: boolean): ReplyWidth {
  const fallback = validReplyWidth(global);
  if (!toggle || !REPLY_WIDTHS.includes(chat as ReplyWidth)) return fallback;
  return validReplyWidth(chat);
}

/** The next width in the cycle Comfortable -> Wide -> Full width -> Comfortable. */
export function nextReplyWidth(current: ReplyWidth): ReplyWidth {
  return REPLY_WIDTHS[(REPLY_WIDTHS.indexOf(validReplyWidth(current)) + 1) % REPLY_WIDTHS.length];
}

/** English source label for a width; call sites pass it through tr(). */
export function replyWidthLabel(width: ReplyWidth): 'Comfortable' | 'Wide' | 'Full width' {
  switch (width) {
    case 'wide': return 'Wide';
    case 'full': return 'Full width';
    default: return 'Comfortable';
  }
}
