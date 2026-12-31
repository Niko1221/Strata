import type { Session } from './types';

/**
 * Saving the chats: by the app host, as files (owner decision 11-04; #5192, #3604, #3603).
 *
 * The chats used to live in the browser's localStorage, which holds about 5 MB for a whole origin. To fit, the writer first cut
 * long fields and dropped old messages and chats (#5192), and after that fix a full storage meant chats that could not be saved
 * at all. Now the host keeps one file per chat in the profile's data folder (server/chat-store.mjs) and the page only sends the
 * chats that changed. The write side keeps the rules of the renderer-memory fix (#3604, #3603):
 *
 *  1. Coalesce: the newest state wins and at most one save happens per `delayMs`. The caller flushes when a turn ends or the
 *     page goes away.
 *  2. Only the chats that changed are serialised again (a chat is replaced by a new object when it changes, the store never
 *     mutates), so the previous JSON of every other chat is reused by object identity, and only those are sent.
 *
 * And, new with the files:
 *  - A chat is sent exactly as it is (JSON.stringify of the chat): no clipping, no dropped messages or chats.
 *  - A save the host refuses (disk full, no permission) or cannot be asked (the host is not answering) leaves the chat whole in
 *    memory and marked unsaved; it is tried again at the next change and on a timer, and the failure is reported through
 *    `onResult` so the caller can say so and offer the unsaved chats (`unsaved()`, `exportSessions`).
 *  - Only an explicit deletion removes a chat on the host. A snapshot may be incomplete while chats are loading.
 *  - The writer does not save before `enable()` (the first read of the host's chats has to land first, so an older copy in the
 *    page never replaces a newer file).
 *
 * The browser's old storage is read once for the move to files (`readBrowserSessions`) and is never written or emptied again:
 * it stays as a fallback for one release.
 */

/** The old whole-list entry of the released versions (0.2.10 and before). */
export const LEGACY_SESSIONS_KEY = 'strata.sessions.v1';
/** The order of the chats in the short-lived per-chat browser layout (this branch before the files). */
export const SESSION_INDEX_KEY = 'strata.sessions.v2';
/** One chat per entry in that layout: this prefix plus the chat id. */
export const SESSION_KEY_PREFIX = 'strata.session.v2.';
/** Set when the browser's chats were handed to the host. After it, the host's files are the only truth. */
export const HOST_FLAG_KEY = 'strata.chats.host.v1';
/** Chats that were not yet on the host when the page went away (a last-moment copy, taken back at the next start). */
export const PENDING_KEY = 'strata.chats.pending.v1';
const READ_PREFIX = 'strata.read.v1.';

/** Reading a conversation is local metadata. It grants no right to publish a transcript. */
export function withReadMarker(s: Session): Session {
  try {
    const at = localStorage.getItem(READ_PREFIX + s.id);
    if (at && at > (s.lastReadAt ?? '') && at <= s.updatedAt) return { ...s, lastReadAt: at };
  } catch { /* browser storage may be unavailable */ }
  return s;
}

/** The part of `Storage` that is read from. */
export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
  key(index: number): string | null;
  readonly length: number;
}

/** The JSON text sent for one chat: the chat exactly as it is. */
export function serializeSession(session: Session): string {
  return JSON.stringify(session);
}

/** The chats as one JSON text, for keeping a copy by hand when they cannot be saved. */
export function exportSessions(sessions: Session[]): string {
  return JSON.stringify(sessions);
}

/* ------------------------------------------------------------- the browser's old storage (read only) */

function readIndex(storage: StorageLike): string[] {
  try {
    const raw = storage.getItem(SESSION_INDEX_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as { ids?: unknown };
    return Array.isArray(parsed.ids) ? parsed.ids.filter((id): id is string => typeof id === 'string') : [];
  } catch {
    return [];
  }
}

/**
 * Every chat in the browser's storage, from both layouts: one entry per chat (strata.session.v2.<id>) and the old whole list
 * (strata.sessions.v1). Where a chat is in both, the per-chat entry wins. Nothing is written, moved or removed.
 */
export function readBrowserSessions(storage: StorageLike): { sessions: Session[]; damaged: string[] } {
  const damaged: string[] = [];
  const found = new Map<string, Session>();
  try {
    const raw = storage.getItem(LEGACY_SESSIONS_KEY);
    if (raw !== null) {
      const parsed = JSON.parse(raw) as unknown;
      if (Array.isArray(parsed)) {
        parsed.forEach((entry, n) => {
          if (!entry || typeof entry !== 'object' || Array.isArray(entry)) { damaged.push(LEGACY_SESSIONS_KEY); return; }
          const s = entry as Session;
          const id = typeof s.id === 'string' && s.id ? s.id : `legacy_${n}`;
          found.set(id, id === s.id ? s : { ...s, id });
        });
      } else damaged.push(LEGACY_SESSIONS_KEY);
    }
  } catch { damaged.push(LEGACY_SESSIONS_KEY); }
  try {
    const keys: string[] = [];
    for (let i = 0; i < storage.length; i++) {
      const key = storage.key(i);
      if (key && key.startsWith(SESSION_KEY_PREFIX)) keys.push(key);
    }
    for (const key of keys) {
      try {
        const parsed = JSON.parse(storage.getItem(key) ?? 'null') as Session | null;
        if (parsed && typeof parsed === 'object' && typeof parsed.id === 'string' && parsed.id && key === SESSION_KEY_PREFIX + parsed.id) found.set(parsed.id, parsed);
        else damaged.push(key);
      } catch { damaged.push(key); }
    }
  } catch { /* storage not readable: nothing to load */ }
  const rank = new Map(readIndex(storage).map((id, i) => [id, i]));
  const sessions = [...found.values()].sort((a, b) => {
    const ra = rank.get(a.id), rb = rank.get(b.id);
    if (ra !== undefined && rb !== undefined) return ra - rb;
    if (ra !== undefined) return -1;
    if (rb !== undefined) return 1;
    return String(b.createdAt ?? '') < String(a.createdAt ?? '') ? -1 : 1;
  });
  return { sessions, damaged };
}

/* ------------------------------------------------------------- the host */

export class TransportError extends Error {
  constructor(message: string, readonly status: number, readonly code: string | undefined, readonly network = false) { super(message); this.name = 'TransportError'; }
}

export type LibrarySummary = Omit<Session, 'messages' | 'summary'> & NonNullable<Session['summary']>;
export interface HostChatEntry {
  summary?: LibrarySummary;
  id: string;
  rev: number;
  createdAt?: string | null;
  updatedAt?: string | null;
  bytes?: number;
  size?: number;
  title?: string;
  defaultTitle?: boolean;
  archived?: boolean;
  archivedAt?: string | null;
  pinned?: boolean;
  workspace?: string | null;
  workspaceId?: string | null;
  lastReadAt?: string | null;
  messageCount?: number;
}

export interface HostChatSearchMatch extends HostChatEntry {
  matchedIn?: 'title' | 'content';
  snippet?: string;
}

export interface HostChatSearchResult {
  query: string;
  ids: string[];
  matches: HostChatSearchMatch[];
  total: number;
}

/** What the page asks of the host about chats (chat-sync.ts makes the real one; a test passes a fake). */
export interface ChatTransport {
  incremental?(): boolean;
  list(recovery?: boolean): Promise<{ incremental?: boolean; deleted?: string[]; chats: HostChatEntry[]; damaged?: string[]; newer?: string[]; conflicts?: string[]; unreadable?: string[] }>;
  get(id: string): Promise<{ rev: number; session: Session } | null>;
  put(id: string, text: string, baseRev: number | null, opts?: { durable?: boolean; delta?: boolean; operationId?: string }): Promise<{ rev: number; conflict: boolean; preservedCheckpoint?: boolean }>;
  remove(id: string, baseRev?: number): Promise<void | { orphans?: string[] }>;
  trash?(id: string, baseRev: number, restore: boolean): Promise<{ rev: number; trashedAt: string | null }>;
  search?(query: string, opts?: { limit?: number; includeArchived?: boolean; workspaceId?: string; workspace?: string }): Promise<HostChatSearchResult>;
  importMany(sessions: Session[]): Promise<{ imported: string[]; skipped: string[]; failed: { id: string; error: string; code?: string }[] }>;
}

/** A row without its messages. Hard guard (#11424): it is never written, never kept as a last-moment copy and never counts as changed. */
export const isStub = (s: Session): boolean => !!(s.summary || s.unloaded);

export type FailureReason = 'disk-full' | 'permission' | 'offline' | 'other' | 'conflict';

export interface SaveFailure {
  id: string;
  deleted?: boolean;
  reason: FailureReason;
  message: string;
}

export interface SaveResult {
  ok: boolean;
  failed: SaveFailure[];
  /** How many chats were saved by this pass. */
  written: number;
  deleted: number;
}

export function failureReason(error: unknown): FailureReason {
  const e = error as Partial<TransportError> | null;
  if (e && e.name === 'TransportError') {
    if (e.code === 'bad-token' || e.network || e.status === 0 || e.status === 502 || e.status === 503 || e.status === 504) return 'offline';
    if (e.code === 'disk-full' || e.status === 507) return 'disk-full';
    if (e.code === 'permission' || e.status === 403) return 'permission';
    if (e.code === 'chat-conflict' || e.code === 'chat-deleted') return 'conflict';
  }
  return 'other';
}

export interface SessionWriterOptions {
  transport: ChatTransport;
  delayMs?: number;
  /**
   * #5923: a scheduled save (a reply being written) waits long enough that the chats it rewrites average at most this many bytes a second;
   * never less than delayMs, never more than maxDelayMs. A turn's end and the page going away still save at once (flush).
   */
  bytesPerSecond?: number;
  maxDelayMs?: number;
  /** After a pass with failures the unsaved chats are tried again after this long. */
  retryMs?: number;
  /** Counts a serialisation of one chat; for tests. */
  onSerialize?: (session: Session) => void;
  /** Called after every pass, with what was saved and which chats the host did not take. */
  onResult?: (result: SaveResult) => void;
  /** Initial base revisions for conflict detection. */
  known?: Iterable<[string, number]>;
  /** Start saving at once. The page leaves it off until the host's chats have been read. */
  enabled?: boolean;
}

export interface SessionFingerprint {
  fp: string;
  chars: number;
}

/** Fast deterministic 128-bit content fingerprint + UTF-16 character length, so multi-MB session JSON strings are never pinned in RAM. */
export function sessionFingerprint(text: string): SessionFingerprint {
  let h1 = 0xdeadbeef ^ text.length;
  let h2 = 0x41c6ce57 ^ text.length;
  let h3 = 0x811c9dc5;
  let h4 = 0x9e3779b9;
  for (let i = 0; i < text.length; i++) {
    const ch = text.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 2654435761);
    h2 = Math.imul(h2 ^ ch, 1597334677);
    h3 = Math.imul(h3 ^ ch, 16777619);
    h4 = Math.imul(h4 + ch, 2246822519) ^ (h4 >>> 13);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  h3 = Math.imul(h3 ^ (h3 >>> 16), 0x85ebca6b);
  h4 = Math.imul(h4 ^ (h4 >>> 15), 0xc2b2ae35);
  const hex = (n: number) => (n >>> 0).toString(16).padStart(8, '0');
  return { fp: `${hex(h1)}${hex(h2)}${hex(h3)}${hex(h4)}`, chars: text.length };
}

function sameFingerprint(a: SessionFingerprint | undefined, b: SessionFingerprint): boolean {
  return !!a && a.chars === b.chars && a.fp === b.fp;
}

/** Remove migrated v1/v2 browser-storage chat entries once host file ownership (HOST_FLAG_KEY === '1') is confirmed. */
export function purgeMigratedBrowserSessions(storage: StorageLike): number {
  try {
    if (storage.getItem(HOST_FLAG_KEY) !== '1') return 0;
    const keys: string[] = [];
    if (storage.getItem(LEGACY_SESSIONS_KEY) !== null) keys.push(LEGACY_SESSIONS_KEY);
    if (storage.getItem(SESSION_INDEX_KEY) !== null) keys.push(SESSION_INDEX_KEY);
    for (let i = 0; i < storage.length; i++) {
      const key = storage.key(i);
      if (key && key.startsWith(SESSION_KEY_PREFIX)) keys.push(key);
    }
    // A previous launch may already have set the host flag. A transfer
    // receipt for a readable chat says nothing about a malformed sibling.
    if (!keys.length) return 0;
    const damaged = new Set(readBrowserSessions(storage).damaged);
    if (damaged.size) damaged.add(SESSION_INDEX_KEY);
    let count = 0;
    for (const key of keys) {
      if (damaged.has(key)) continue;
      storage.removeItem(key);
      count++;
    }
    return count;
  } catch {
    return 0;
  }
}

export function createSessionWriter(options: SessionWriterOptions) {
  const transport = options.transport;
  const delayMs = options.delayMs ?? 1_000;
  const retryMs = options.retryMs ?? 8_000;
  const bytesPerSecond = options.bytesPerSecond ?? 64 * 1024;
  const maxDelayMs = Math.max(delayMs, options.maxDelayMs ?? 5_000);
  let scheduled: Session[] = [];
  let enabled = options.enabled ?? true;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let retryTimer: ReturnType<typeof setTimeout> | null = null;
  let pending: Session[] | null = null;
  let lastSessions: Session[] = [];
  let running: Promise<SaveResult> | null = null;
  let rerun = false;
  let rerunDurable = false;
  let lastResult: SaveResult = { ok: true, failed: [], written: 0, deleted: 0 };
  let failures = 0;
  // Chat object -> compact fingerprint metadata. WeakMap: forgotten with its object, zero multi-MB JSON strings pinned.
  const cache = new WeakMap<Session, SessionFingerprint>();
  // Compact fingerprint of each chat as the host last confirmed it (or as it was read from the host).
  const sent = new Map<string, SessionFingerprint>();
  const revs = new Map<string, number>(options.known ?? []);
  const removals = new Map<string, ((result: void | { orphans?: string[] }) => void) | undefined>();
  const failedIds = new Set<string>();
  // Read-only followers render live output but never publish another window's turn.
  const suspended = new Set<string>();
  const conflicts = new Map<string, SaveFailure>();

  // Immutable snapshots let a streaming update skip all unchanged messages.
  const baseline = new Map<string, Session>();
  const lastDelta = new Map<string, number>();
  // A read-only follower may be ahead of the durable revision. A repaired
  // legacy row can also differ from the original message positions. Neither
  // is a prefix we can safely reuse, even though neither needs an autosave.
  const unverified = new Set<string>();
  const receipts = new Map<string, { id: string; rev: number; text: string; snapshot: Session }>();
  // A chat that was only marked as read counts as the chat it was made from, also when the mark was set while its save was on the way.
  const unread = new WeakMap<Session, Session>();
  const content = (s: Session) => unread.get(s) ?? s;
  const dirty = (s: Session) => {
    if (isStub(s) || suspended.has(s.id)) return false;
    if (!transport.incremental?.()) return !sameFingerprint(sent.get(s.id), metaOf(s));
    const saved = baseline.get(s.id);
    return !saved || content(saved) !== content(s);
  };

  function forget(id: string) {
    baseline.delete(id); lastDelta.delete(id); receipts.delete(id); unverified.delete(id);
    revs.delete(id); sent.delete(id); failedIds.delete(id); conflicts.delete(id);
  }

  const metaOf = (s: Session): SessionFingerprint => {
    let meta = cache.get(s);
    if (meta === undefined) {
      options.onSerialize?.(s);
      meta = sessionFingerprint(serializeSession(s));
      cache.set(s, meta);
    }
    return meta;
  };

  async function pass(durable = true): Promise<SaveResult> {
    const sessions = pending;
    pending = null;
    if (!sessions) return lastResult;
    lastSessions = sessions;
    const failed: SaveFailure[] = [];
    let written = 0, deleted = 0;

    // Serialize explicit removals with in-flight PUTs. Keep failed deletes queued for the next retry.
    for (const [id, onSuccess] of [...removals]) {
      let removal;
      try { removal = await transport.remove(id, revs.get(id) ?? 0); }
      catch (error) {
        const failure = { id, deleted: true, reason: failureReason(error), message: error instanceof Error ? error.message : String(error) };
        if (failure.reason === 'conflict') {
          removals.delete(id);
          forget(id);
          conflicts.set(id, failure);
        } else failed.push(failure);
        continue;
      }
      removals.delete(id); forget(id); deleted++;
      try { localStorage.removeItem(READ_PREFIX + id); } catch { /* optional local metadata */ }
      onSuccess?.(removal);
    }
    for (const s of sessions) {
      if (isStub(s)) continue;
      if (pending !== null && !transport.incremental?.()) break;
      // Superseded rows can wait. Unchanged rows still get a turn to save.
      if (pending && !(pending as Session[]).includes(s)) continue;
      if (suspended.has(s.id) || conflicts.has(s.id) || removals.has(s.id)) continue;
      if (transport.incremental?.()) {
        if (!dirty(s) && !receipts.has(s.id)) continue;
        if (!lastSessions.includes(s)) continue;   // adopted in a newer form since this pass began
        try {
          // A lost acknowledgement must be resolved even if more text has
          // arrived. Retry the original operation before diffing newer text.
          do {
            let op = receipts.get(s.id);
            if (!op) {
              const { messages, ...meta } = s;
              const old = unverified.has(s.id) ? undefined : baseline.get(s.id)?.messages;
              let from = 0;
              while (old && from < old.length && from < messages.length && old[from] === messages[from]) from++;
              options.onSerialize?.(s);
              op = { id: crypto.randomUUID(), rev: revs.get(s.id) ?? 0, snapshot: s,
                text: JSON.stringify({ meta, from, messages: messages.slice(from) }) };
              receipts.set(s.id, op);
            }
            const result = await transport.put(s.id, op.text, op.rev, { durable, delta: true, operationId: op.id });
            if (result.conflict) throw new TransportError('Another window changed this conversation.', 409, 'chat-conflict');
            receipts.delete(s.id);
            baseline.set(s.id, op.snapshot);
            lastDelta.set(s.id, op.text.length);
            // A late pagehide receipt can acknowledge the text while keeping
            // the host row streaming for reconnect. The next edit must also
            // send that row, even if it only appends a follow-up.
            if (result.preservedCheckpoint) unverified.add(s.id);
            else unverified.delete(s.id);
            revs.set(s.id, result.rev);
            failedIds.delete(s.id);
            written++;
          } while (dirty(s));
        } catch (error) {
          failedIds.add(s.id);
          const failure = { id: s.id, reason: failureReason(error), message: error instanceof Error ? error.message : String(error) };
          if (failure.reason === 'conflict') {
            // The worker cannot reconstruct a stale delta after another editor
            // changes its prefix. Give it the complete losing version once,
            // still fenced by the original revision, for Compare versions.
            if ((error as TransportError).code === 'chat-conflict' && JSON.parse(receipts.get(s.id)?.text ?? '{}').from > 0) {
              try { await transport.put(s.id, serializeSession(s), revs.get(s.id) ?? 0); }
              catch { /* a retained conflict also responds with 409 */ }
            }
            conflicts.set(s.id, failure);
          } else failed.push(failure);
        }
        continue;
      }
      let meta = cache.get(s);
      let text: string | undefined;
      if (meta === undefined) {
        options.onSerialize?.(s);
        text = serializeSession(s);
        meta = sessionFingerprint(text);
        cache.set(s, meta);
      }
      if (sameFingerprint(sent.get(s.id), meta)) { failedIds.delete(s.id); continue; }
      text ??= serializeSession(s);
      try {
        // Zero permits creation only. A stale copy must never replace a newer transcript.
        const saved = await transport.put(s.id, text, revs.get(s.id) ?? 0, durable ? undefined : { durable: false });
        if (saved.conflict) throw new TransportError('Another window changed this conversation.', 409, 'chat-conflict');
        revs.set(s.id, saved.rev); sent.set(s.id, meta); cache.set(s, meta); failedIds.delete(s.id);
        written++;
      } catch (error) {
        // The host keeps the last good file of this chat; the chat stays whole in memory and is tried again.
        failedIds.add(s.id);
        const failure = { id: s.id, reason: failureReason(error), message: error instanceof Error ? error.message : String(error) };
        if (failure.reason === 'conflict') conflicts.set(s.id, failure);
        else failed.push(failure);
      }
    }
    const retry = failed.length > 0;
    failed.push(...conflicts.values());
    lastResult = { ok: failedIds.size === 0 && failed.length === 0, failed, written, deleted };
    if (retryTimer !== null) { clearTimeout(retryTimer); retryTimer = null; }
    if (retry) {
      // Tried again, a little later each time (up to a minute); the timer never keeps a closing page or process alive.
      failures = Math.min(failures + 1, 6);
      retryTimer = setTimeout(() => { retryTimer = null; if (pending === null) pending = lastSessions; void flush(); }, Math.min(retryMs * 2 ** (failures - 1), 60_000));
      (retryTimer as unknown as { unref?: () => void }).unref?.();
    } else failures = 0;
    if (pending === null) options.onResult?.(lastResult);
    return lastResult;
  }

  const flush = ({ durable = true }: { durable?: boolean } = {}): Promise<SaveResult> => {
    if (timer !== null) { clearTimeout(timer); timer = null; }
    if (!enabled) return Promise.resolve(lastResult);
    // Nothing new, but a chat the host refused earlier: a flush tries it again.
    if (running) { rerun = true; rerunDurable = rerunDurable || durable; return running; }
    if (pending === null && (failedIds.size || removals.size)) pending = lastSessions;
    running = Promise.resolve().then(async () => {
      try {
        let result = lastResult;
        let nextDurable = durable;
        do {
          const runDurable = nextDurable || rerunDurable;
          rerun = false;
          rerunDurable = false;
          nextDurable = false;
          result = await pass(runDurable);
        } while (rerun || (pending !== null && (durable || timer === null)) || rerunDurable);
        return result;
      } finally {
        // Clear ownership in the same microtask as the final loop check. Otherwise a
        // new flush can join a finished pass and lose its pending checkpoint.
        running = null;
      }
    });
    return running;
  };

  /**
   * #5923: each save rewrites a changed chat whole, so a reply streamed into a 1 MB chat wrote about 1 MB a second, growing with the chat. The
   * wait before a scheduled save grows with the size of the chats that changed (their last saved size): a small chat still saves within a
   * second; a chat of about 330 KB or more every 5 s (at most 5 s of a streaming reply to lose if the app crashes; a turn's end saves at once).
   */
  const delayFor = (sessions: Session[]): number => {
    const before = new Map(scheduled.map(s => [s.id, s] as const));
    let bytes = 0;
    for (const s of sessions) if (!isStub(s) && before.get(s.id) !== s) bytes += lastDelta.get(s.id) ?? sent.get(s.id)?.chars ?? 0;
    return Math.max(delayMs, Math.min(maxDelayMs, Math.round((bytes / bytesPerSecond) * 1000)));
  };
  const schedule = (sessions: Session[]) => {
    const wait = timer === null ? delayFor(sessions) : 0;
    scheduled = sessions;
    pending = suspended.size ? sessions.filter(s => !suspended.has(s.id)) : sessions;
    if (enabled && timer === null) timer = setTimeout(() => { timer = null; void flush({ durable: false }); }, wait);
  };

  return {
    schedule,
    /** Queue a user-requested deletion together with the next snapshot. */
    queueDelete(id: string, onSuccess?: (result: void | { orphans?: string[] }) => void) { removals.set(id, onSuccess); },
    deleting: (id: string) => removals.has(id),
    flush,
    hasPending: () => pending !== null || running !== null || failedIds.size > 0 || removals.size > 0,
    /** Start saving (the host's chats have been read). Whatever was scheduled meanwhile is saved now. */
    enable() { enabled = true; if (pending !== null) void flush(); },
    /** The chats whose newest state is not on the host. */
    unsaved: (): Session[] => (pending ?? lastSessions).filter(s => !isStub(s) && !suspended.has(s.id) && failedIds.has(s.id)),
    suspend(id: string, value: boolean) {
      if (!value) { suspended.delete(id); return; }
      suspended.add(id);
      if (pending) pending = pending.filter(s => s.id !== id);
      lastSessions = lastSessions.filter(s => s.id !== id);
    },
    markRead(s: Session, at: string): Session {
      // Mark only what was visible, even when a newer revision is about to arrive.
      const lastReadAt = s.updatedAt < at ? s.updatedAt : at;
      if (s.lastReadAt && s.lastReadAt >= lastReadAt) return s;
      try {
        const key = READ_PREFIX + s.id;
        if ((localStorage.getItem(key) ?? '') < lastReadAt) localStorage.setItem(key, lastReadAt);
      } catch { /* an in-memory marker still works */ }
      const next = { ...s, lastReadAt };
      unread.set(next, content(s));
      // Reuse a cached fingerprint without serializing an entire chat just for a read marker.
      const prior = cache.get(s);
      if (prior) cache.set(next, prior);
      return next;
    },
    /** A chat that was read from the host (or arrived from another window): its fingerprint and revision are what the host has. */
    canEvict(id: string) { return !unverified.has(id) && !receipts.has(id); },
    adopt(session: Session, rev: number | null, source: Session | null = session) {
      if (isStub(session)) sent.delete(session.id);
      if (isStub(session) || transport.incremental?.()) {
        if (source !== session) {
          if (!source || source.messages.length !== session.messages.length ||
              source.messages.some((m,i) => !m || m.id !== session.messages[i].id || !!m.streaming !== !!session.messages[i].streaming))
            unverified.add(session.id);
          else unverified.delete(session.id);
        } else if (isStub(session)) unverified.delete(session.id);
        if (isStub(session)) baseline.delete(session.id);
        else baseline.set(session.id, session);
        receipts.delete(session.id);
        const replace = (s: Session) => s.id === session.id ? session : s;
        if (scheduled.length) scheduled = scheduled.map(replace);
        if (lastSessions.length) lastSessions = lastSessions.map(replace);
        if (pending) pending = pending.map(replace);
      } else sent.set(session.id, metaOf(session));
      if (rev === null) revs.delete(session.id); else revs.set(session.id, rev);
      failedIds.delete(session.id);
      conflicts.delete(session.id);
    },
    /** Record a host chat that is shown by its index row only. Its revision is known, its content is not. */
    markUnloaded(id: string, rev: number | null = null) {
      baseline.delete(id); receipts.delete(id); unverified.delete(id);
      sent.delete(id); failedIds.delete(id);
      if (rev !== null) revs.set(id, rev);
    },
    /** This chat was taken as saved without being on the host: the next save sends it whole. */
    resave(id: string) { baseline.delete(id); sent.delete(id); },
    /** A chat the host no longer has (removed from another window). */
    forget,
    /** A newly imported file always starts at revision 1. Never guess a later revision from the index. */
    imported(id: string) { if (!revs.has(id)) revs.set(id, 1); },
    /** A last-moment recovery is unsaved, but must be based on the revision its writer actually saw. */
    recover(id: string, baseRev: number) { forget(id); revs.set(id, baseRev); },
    rev: (id: string) => revs.get(id) ?? 0,
    /** Compact fingerprint metadata currently recorded for a confirmed chat id (never retains full JSON). */
    sentInfo: (id: string): SessionFingerprint | null => sent.get(id) ?? null,
    /** True when the page holds a newer state of this chat than the host has (scheduled, in flight or refused). */
    dirty,
    notOnHost(sessions = pending ?? lastSessions): Session[] {
      return sessions.filter(dirty);
    },
  };
}
