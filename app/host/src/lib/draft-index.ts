/** Per-window composer index. No host requests, storage writes or transcript snippets.
 * Reuse the live strings until their drafts clear. On first read restore only
 * draft keys, independently of how many conversations are in the library. */
const prefix = 'strata.chat-draft.';
const drafts = new Map<string, string>();
// Recovery cards only need to know when their own draft diverges.
const edits = new Map<string, Set<() => void>>();
export function observeDraftText(id: string, fn: () => void) {
  const subs = edits.get(id) ?? new Set();
  edits.set(id, subs);
  subs.add(fn);
  return () => { subs.delete(fn); if (!subs.size) edits.delete(id); };
}

const listeners = new Set<() => void>();
let restored = false;

function owner(key: string) {
  const id = key.startsWith(prefix) ? key.slice(prefix.length) : '';
  return id === 'new' || id.startsWith('new.') ? '' : id;
}

function restore() {
  if (restored) return;
  restored = true;
  try {
    for (let i = 0; i < sessionStorage.length; i++) {
      const key = sessionStorage.key(i);
      if (!key) continue;
      const id = owner(key);
      if (!id) continue;
      const value = sessionStorage.getItem(key);
      if (value?.trim()) drafts.set(id, value);
    }
  } catch { /* In-memory edits remain available when storage is disabled. */ }
}

export function trackDraft(key: string, value: string) {
  const id = owner(key);
  if (!id) return;
  restore();
  const had = drafts.has(id);
  if (/\S/.test(value)) drafts.set(id, value);
  else drafts.delete(id);
  edits.get(id)?.forEach(fn => fn());
  if (had !== drafts.has(id)) listeners.forEach(fn => fn());
}

export function observeDrafts(fn: () => void) {
  listeners.add(fn);
  return () => { listeners.delete(fn); };
}

export function draftText(id: string) {
  restore();
  return drafts.get(id) ?? '';
}
