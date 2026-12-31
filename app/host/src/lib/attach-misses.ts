/** A confirmed absent turn is unlikely to reappear on the next reload.
 * Live and wake notifications always bypass this short, per-window cache. */
const key = 'strata.attach-misses.v1';
const misses = new Map<string, number>();
const ttl = 60_000;
try {
  const rows = JSON.parse(sessionStorage.getItem(key) || '[]');
  for (const [id, at] of rows.slice(-64))
    if (typeof id === 'string' && Number.isFinite(at)) misses.set(id, at);
} catch { /* An empty cache only costs another read. */ }

function identity(chat: string, request: string) {
  return JSON.stringify([chat, request]);
}

export function recentlyAbsent(chat: string, request: string) {
  const at = misses.get(identity(chat, request));
  const now = Date.now();
  return at !== undefined && now >= at && now - at < ttl;
}

export function recordAbsent(chat: string, request: string) {
  const id = identity(chat, request);
  misses.delete(id);
  misses.set(id, Date.now());
  if (misses.size > 64) misses.delete(misses.keys().next().value!);
}

export function saveAbsent() {
  if (!misses.size) return;
  try { sessionStorage.setItem(key, JSON.stringify([...misses])); } catch { /* Optional. */ }
}
