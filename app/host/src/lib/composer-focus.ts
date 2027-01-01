/**
 * Restores keyboard focus to the Chat composer when the window regains focus
 * (e.g., Alt+Tab on Windows WebView2) so typing Space never activates the
 * sidebar "New chat" button (.nav-new) and spawns empty chats (#12255).
 */

const OPEN_OVERLAY_SELECTOR = [
  '[role="dialog"]:not([inert]):not([hidden])',
  '[role="alertdialog"]:not([inert]):not([hidden])',
  '[role="menu"]:not([inert]):not([hidden])',
  '[role="listbox"]:not([inert]):not([hidden])',
  '.dialog-backdrop:not([hidden])',
  '.dialog-surface:not([hidden])',
  '.palette:not([hidden])',
].join(', ');

const EDITABLE_SELECTOR = 'textarea, input, select, [contenteditable="true"], [contenteditable=""], [role="textbox"]';
const RESTORABLE_CHROME_SELECTOR = '.nav-new, .nav, .titlebar, .main__head, .sidebar-opener';

export function findChatComposer(doc: Document | null | undefined): HTMLTextAreaElement | null {
  if (!doc) return null;
  const el = doc.querySelector<HTMLTextAreaElement>('.main .st-composer textarea:not(:disabled)')
    ?? doc.querySelector<HTMLTextAreaElement>('.st-composer textarea:not(:disabled)');
  if (!el) return null;
  if (el.closest?.('[inert], [hidden], [aria-hidden="true"]')) return null;
  return el;
}

export function hasOpenOverlay(doc: Document | null | undefined): boolean {
  if (!doc) return false;
  const matches = doc.querySelectorAll<HTMLElement>(OPEN_OVERLAY_SELECTOR);
  for (const node of matches) {
    if (node.closest?.('[inert], [hidden]')) continue;
    return true;
  }
  return false;
}

export function shouldRestoreComposerFocus(doc: Document | null | undefined, active?: Element | null): boolean {
  if (!doc || doc.hidden) return false;
  if (hasOpenOverlay(doc)) return false;
  const composer = findChatComposer(doc);
  if (!composer) return false;
  const focused = active !== undefined ? active : doc.activeElement;
  if (!focused || focused === doc.body || focused === doc.documentElement) return true;
  if (focused === composer) return false;
  if (focused.matches?.(EDITABLE_SELECTOR)) return false;
  if (focused.closest?.(RESTORABLE_CHROME_SELECTOR)) return true;
  return false;
}

export function restoreChatComposerFocus(doc: Document | null | undefined): boolean {
  if (!shouldRestoreComposerFocus(doc)) return false;
  const composer = findChatComposer(doc);
  if (!composer) return false;
  composer.focus({ preventScroll: true });
  return true;
}

export function focusChatComposer(doc: Document | null | undefined): boolean {
  if (!doc || doc.hidden || hasOpenOverlay(doc)) return false;
  const composer = findChatComposer(doc);
  if (!composer) return false;
  composer.focus({ preventScroll: true });
  return true;
}
