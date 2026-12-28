import { sameInterruptedSnapshot } from '../../server/interrupted-snapshot.mjs';
import type { Session } from './types';
import {
  HOST_FLAG_KEY, PENDING_KEY, TransportError, isStub, readBrowserSessions, withReadMarker,
  type ChatTransport, type HostChatEntry, type HostChatSearchResult, type StorageLike,
} from './session-persist';

/**
 * The page's side of the chat files on the host (server/chat-store.mjs): the HTTP transport, the first read at start (with the move of
 * the browser's old chats to the host), the last-moment copy for a page that goes away, and the merge of what another window saved.
 */

const BASE = () => (globalThis as { __STRATA_HOST__?: string }).__STRATA_HOST__ ?? '';
/** Names this window to the host, so the event of its own save is not mistaken for another window's. */
export const WINDOW_ID = `w_${Math.random().toString(36).slice(2, 10)}${Date.now().toString(36).slice(-4)}`;

const validRevision = (rev: number) => Number.isSafeInteger(rev) && rev > 0;

export async function searchLibrary(term: string, signal: AbortSignal) {
  const response = await fetch(BASE() + '/api/chats/search', {
    method: 'POST', signal, body: JSON.stringify({ term }),
    headers: { 'x-strata-client': 'ui', 'x-strata-library': '2', 'content-type': 'application/json' },
  });
  if (!response.ok) throw new Error('Search unavailable');
  const data = await response.json() as { matches: Array<{ id: string; rev: number; messageId: string; excerpt: string }> };
  return new Map(data.matches.map(hit => [hit.id, hit]));
}

export function libraryRow(entry: HostChatEntry): Session | null {
  if (!entry.summary || entry.summary.id !== entry.id || typeof entry.summary.title !== 'string'
      || typeof entry.summary.createdAt !== 'string' || typeof entry.summary.updatedAt !== 'string') return null;
  const { messageCount, photoIds, preview, needsRecovery, boardMessages, latestFinishedAt, ...meta } = entry.summary;
  if (!Number.isSafeInteger(messageCount) || !Array.isArray(photoIds)) return null;
  return withReadMarker({ ...meta, messages: [], unloaded: true, summary: { revision: entry.rev, messageCount, photoIds, preview, needsRecovery, boardMessages, latestFinishedAt } });
}

/** Startup memory budget for a host that lists chats without summaries (#11424): the newest chats up to this stored size load at once,
 * older ones show by title and load when they are opened. */
export const DEFAULT_HYDRATE_MAX_BYTES = 32 * 1024 * 1024;

const entryBytes = (entry: HostChatEntry): number => {
  const value = entry.bytes ?? entry.size ?? 0;
  return Number.isFinite(value) && value > 0 ? value : 0;
};

/** A row made from the host's index alone. It shares every guard of a library row; `partial` says that its pictures are not known. */
export function sessionStubFromEntry(entry: HostChatEntry): Session {
  const updatedAt = entry.updatedAt ?? entry.createdAt ?? new Date(0).toISOString();
  const bytes = entryBytes(entry);
  return withReadMarker({
    id: entry.id,
    title: typeof entry.title === 'string' && entry.title ? entry.title : 'New conversation',
    ...(entry.defaultTitle !== undefined ? { defaultTitle: entry.defaultTitle } : {}),
    createdAt: entry.createdAt ?? updatedAt,
    updatedAt,
    messages: [],
    workspace: typeof entry.workspace === 'string' ? entry.workspace : '',
    ...(entry.workspaceId !== undefined ? { workspaceId: entry.workspaceId } : {}),
    tokensIn: 0,
    tokensOut: 0,
    ...(entry.pinned ? { pinned: true } : {}),
    ...(entry.archived ? { archived: true } : {}),
    ...(entry.archivedAt ? { archivedAt: entry.archivedAt } : {}),
    ...(entry.lastReadAt ? { lastReadAt: entry.lastReadAt } : {}),
    ...(typeof entry.messageCount === 'number' ? { messageCount: entry.messageCount } : {}),
    ...(bytes ? { storedBytes: bytes } : {}),
    unloaded: true,
    summary: { revision: entry.rev, messageCount: entry.messageCount ?? 0, photoIds: [], preview: '', needsRecovery: false, partial: true },
  });
}

/** The chats to read at once within `maxBytes`: the wanted ones, then pinned, then the newest. Archived chats wait until they are opened. */
export function selectEntriesToHydrate(entries: HostChatEntry[], maxBytes: number, priorityIds: Iterable<string> = []): HostChatEntry[] {
  if (!Number.isFinite(maxBytes) || maxBytes < 0) return entries;
  const priority = new Set(priorityIds);
  const chosen = entries.filter(e => priority.has(e.id));
  let used = chosen.reduce((sum, e) => sum + entryBytes(e), 0);
  const ranked = entries.filter(e => !priority.has(e.id)).sort((a, b) => Number(!!b.pinned) - Number(!!a.pinned)
    || String(b.updatedAt ?? b.createdAt ?? '').localeCompare(String(a.updatedAt ?? a.createdAt ?? ''))
    || a.id.localeCompare(b.id));
  for (const entry of ranked) {
    const size = entryBytes(entry);
    if (entry.archived || used + size > maxBytes) continue;
    chosen.push(entry);
    used += size;
  }
  return chosen;
}

export function createHttpTransport(fetchImpl: typeof fetch = (...args) => fetch(...args)): ChatTransport {
  let incremental = false;
  const headers = (extra: Record<string, string> = {}) => ({ 'x-strata-client': 'ui', 'x-strata-window': WINDOW_ID, 'x-strata-library': '2', ...extra });
  async function call(method: string, path: string, init: { body?: string; headers?: Record<string, string> } = {}): Promise<Response> {
    let res: Response;
    // A hung read must eventually release its worker and expose Retry. Never abort a write on this timer.
    const signal = method === 'GET' && typeof AbortSignal !== 'undefined' ? AbortSignal.timeout?.(20_000) : undefined;
    try { res = await fetchImpl(`${BASE()}${path}`, { method, headers: headers(init.headers), body: init.body, signal }); }
    catch (e) { throw new TransportError(e instanceof Error ? e.message : 'The host did not answer.', 0, 'offline', true); }
    if (res.ok) return res;
    let code: string | undefined, message = `Request failed (${res.status})`;
    try { const data = await res.json() as { error?: string; code?: string }; code = data.code; if (data.error) message = data.error; } catch { /* no body */ }
    throw new TransportError(message, res.status, code);
  }
  return {
    incremental: () => incremental,
    async list(recovery = false) {
      const data = await (await call('GET', recovery ? '/api/chats?recovery=1' : '/api/chats')).json() as Awaited<ReturnType<ChatTransport['list']>>;
      if (!Array.isArray(data?.chats)) throw new TransportError('Invalid chat list.', 502, 'bad-chat-list');
      // One id is one row. A repeated entry cannot start competing reads or lower the revision we require.
      incremental = data.incremental === true;
      const rows = new Map<string, HostChatEntry>();
      const unreadable = new Set<string>();
      for (const entry of data.chats) {
        if (typeof entry?.id !== 'string' || !entry.id || !validRevision(entry.rev)) {
          // A nameless row still warrants a Retry notice but must never become a request.
          unreadable.add(typeof entry?.id === 'string' ? entry.id : '');
          continue;
        }
        if ((rows.get(entry.id)?.rev ?? 0) < entry.rev) rows.set(entry.id, entry);
      }
      return { ...data, chats: rows.size === data.chats.length ? data.chats : [...rows.values()],
        unreadable: [...unreadable].filter(id => !rows.has(id)) };
    },
    async get(id) {
      try {
        const data = await (await call('GET', `/api/chats/${encodeURIComponent(id)}`)).json() as { rev: number; session: Session };
        if (data.session?.id !== id) throw new TransportError('The conversation does not match the requested ID.', 409, 'bad-chat');
        if (!validRevision(data.rev)) throw new TransportError('Invalid conversation revision.', 502, 'bad-chat');
        return { rev: data.rev, session: withReadMarker(data.session) };
      } catch (e) {
        // A missing route (including an HTML 404 from a proxy) is not evidence that a chat was deleted.
        if (e instanceof TransportError && e.status === 404 && e.code === 'not-found') return null;
        throw e;
      }
    },
    async put(id, text, baseRev, opts) {
      const res = await call('PUT', `/api/chats/${encodeURIComponent(id)}`, { body: text, headers: { 'content-type': 'application/json', ...(opts?.delta ? { 'x-strata-delta': '1', 'x-strata-operation-id': opts.operationId! } : {}), ...(baseRev !== null ? { 'x-strata-base-rev': String(baseRev) } : {}), ...(opts?.durable === false ? { 'x-strata-save-mode': 'checkpoint' } : {}) } });
      const data = await res.json() as { id?: string; rev: number; conflict?: boolean; preservedCheckpoint?: boolean };
      if (!validRevision(data?.rev) || (data.id !== undefined && data.id !== id))
        throw new TransportError('The chat save could not be confirmed.', 500, 'bad-chat-receipt');
      return { rev: data.rev, conflict: data.conflict === true,
        ...(data.preservedCheckpoint === true ? { preservedCheckpoint: true } : {}) };
    },
    async remove(id, baseRev = 0) {
      const response = await call('DELETE', `/api/chats/${encodeURIComponent(id)}`, { headers: { 'x-strata-base-rev': String(baseRev) } });
      if (response.status !== 204) return response.json();
    },
    async trash(id, baseRev, restore) {
      const response = await call('POST', '/api/chats/trash', {
        headers: { 'content-type': 'application/json', 'x-strata-base-rev': String(baseRev) },
        body: JSON.stringify({ sessionId: id, restore }),
      });
      const result = await response.json();
      if (!validRevision(result.rev) || (restore ? result.trashedAt !== null : !Number.isFinite(Date.parse(result.trashedAt))))
        throw new TransportError('The chat change could not be confirmed.', 500, 'bad-chat-receipt');
      return result;
    },
    async search(query, opts = {}) {
      const q = query.trim();
      if (!q) return { query: '', ids: [], matches: [], total: 0 };
      const params = new URLSearchParams({ q });
      if (opts.limit !== undefined) params.set('limit', String(opts.limit));
      if (opts.includeArchived !== undefined) params.set('includeArchived', opts.includeArchived ? '1' : '0');
      if (opts.workspaceId) params.set('workspaceId', opts.workspaceId);
      if (opts.workspace) params.set('workspace', opts.workspace);
      return await (await call('GET', `/api/chats/search?${params}`)).json() as HostChatSearchResult;
    },
    async importMany(sessions) {
      const res = await call('POST', '/api/chats/import', { body: JSON.stringify({ sessions }), headers: { 'content-type': 'application/json' } });
      return await res.json() as { imported: string[]; skipped: string[]; failed: { id: string; error: string; code?: string }[] };
    },
  };
}

export interface HydrateResult {
  /** The chats to show: the host's, newest first, with this page's own newer ones kept. */
  sessions: Session[];
  /** Revisions of the host copies actually accepted, never of unsaved local edits. */
  revs: Map<string, number>;
  /** Clear this exact recovery copy only once the writer has saved it. */
  pending?: string | null;
  /** The host could not be asked: `sessions` is what the page had, nothing was moved. */
  offline: boolean;
  /** Chats moved from the browser's storage to the host this time. */
  moved: number;
  /** Chats the host refused during the move (disk full / permission) or could not be read; they stay in the browser. */
  failed: { id: string; error: string; code?: string }[];
  /** Chats that came back from the last-moment copy because the host's version was older. */
  recovered: string[];
  /** Base revisions belonging to the pending copies, even if the host has since moved on. */
  recoveryBases: Map<string, number>;
  /** IDs with an unreadable or missing response. Restore the rest of the list and offer a retry. */
  readFailures: string[];
  damagedBrowser?: string[];
  /** Chats with stored conflict copies, available on demand. */
  conflicts: string[];
  /** The chat files the host has a name for but cannot read (a hand-edited file, a truncated one, a format from a later release).
   *  They have no entries to show, so the page lists the ids and lets the person delete one (#5421). */
  damaged: string[];
  /** Chats saved by a newer Strata: shown with a note to update, never offered for deletion (#5421 review). */
  newer: string[];
}

/** By name, so it holds across two copies of this module (a bundle per test file). */
const isTransportError = (e: unknown): boolean => e instanceof TransportError || (e as { name?: string } | null)?.name === 'TransportError';
const newer = (a?: string | null, b?: string | null) => String(a ?? '') > String(b ?? '');

type PriorityRead = { entry: HostChatEntry; show: (session: Session, rev: number) => void };

/** Read a batch of chats from the host, a few at a time. */
async function readAll(transport: ChatTransport, entries: HostChatEntry[], failures: string[], priority?: PriorityRead): Promise<Map<string, { rev: number; session: Session }>> {
  const out = new Map<string, { rev: number; session: Session }>();
  const read = async ({ id, rev }: HostChatEntry) => {
    try {
      const got = await transport.get(id);
      if (got?.session?.id === id && got.rev >= rev) { out.set(id, got); return; }
    } catch { /* a bad file or an interrupted read cannot invalidate unrelated chats */ }
    failures.push(id);
  };
  if (priority) {
    await read(priority.entry);
    const first = out.get(priority.entry.id);
    if (first) priority.show(first.session, first.rev);
  }
  let next = 0;
  const worker = async () => {
    for (;;) {
      const entry = entries[next++];
      if (!entry) return;
      if (entry.id !== priority?.entry.id) await read(entry);
    }
  };
  await Promise.all(Array.from({ length: Math.min(4, entries.length) }, worker));
  return out;
}

/**
 * The first read of the host's chats at start. Before the host has ever been given the browser's chats (no flag), they are handed over
 * (the host takes the ones it does not have, in one request) and the flag is set; the browser's copy is left untouched. When the host
 * cannot be asked the page keeps what it has and the writer stays off.
 */
export async function hydrateChats(opts: {
  transport: ChatTransport;
  browser: StorageLike;
  /** The chats in memory now (the browser's copy at start, or what this window already holds). */
  current: Session[];
  /** A cold start may publish a known target while the other chat bodies load. */
  priority?: { id?: string; show: (session: Session, rev: number) => void; showBlank?: () => void };
  /** A chat that must not be replaced from the host (a turn is running in it). */
  isLive?: (id: string) => boolean;
  /** Whether a chat in memory has changes the host does not have yet. */
  isDirty?: (session: Session) => boolean;
  /** Deleted while a read or a failed handover was outstanding. */
  isDeleted?: (id: string) => boolean;
  /** Only this window's successful imports establish a base for edits made while history is loading. */
  onImported?: (id: string) => void;
  /** The startup budget for a host that lists chats without summaries, and the chats to read first. */
  maxBytes?: number;
  priorityIds?: Iterable<string>;
  /** For tests: this window's name, the clock and the wait while another window moves the browser's chats. */
  windowId?: string;
  now?: () => number;
  sleep?: (ms: number) => Promise<void>;
}): Promise<HydrateResult> {
  const { transport, browser } = opts;
  const isLive = opts.isLive ?? (() => false);
  const isDirty = opts.isDirty ?? (() => false);
  let moved = 0;
  const failed: HydrateResult['failed'] = [];
  const owner = opts.windowId ?? WINDOW_ID;
  const now = opts.now ?? Date.now;
  const sleep = opts.sleep ?? ((ms: number) => new Promise<void>(r => setTimeout(r, ms)));
  try {
    const pendingRows = readPending(browser).sessions;
    const recovery = pendingRows.length > 0;
    let list = await transport.list(recovery);
    // Read after the list: two windows opened together both see "not moved" before either has finished (#5422).
    let damagedBrowser: string[] = [];
    let move = claimHandover(browser, owner, now());
    while (move === 'theirs') {
      // Another window is moving the browser's chats now: wait for it, then read what it moved. A claim it never finishes
      // (the window closed) runs out and this window moves them; one it gave up (the host refused a chat) is taken over at once.
      await sleep(HANDOVER_POLL_MS);
      move = claimHandover(browser, owner, now());
      if (move === 'done') list = await transport.list(recovery);
    }
    if (move === 'mine') {
      const mine = readFlag(browser);
      try {
        const local = readBrowserSessions(browser);
        damagedBrowser = local.damaged;
        const old = local.sessions.filter(s => !opts.isDeleted?.(s.id));
        if (old.length) {
          const result = await transport.importMany(old);
          moved = result.imported.length;
          for (const id of result.imported) opts.onImported?.(id);
          failed.push(...result.failed);
          list = await transport.list(recovery);
        }
      } catch (e) {
        releaseHandover(browser, mine);
        throw e;
      }
      // Done only when nothing was refused: a disk-full move is tried again at the next start.
      if (failed.length || damagedBrowser.length) releaseHandover(browser, mine);
      else { try { browser.setItem(HOST_FLAG_KEY, '1'); } catch { /* the flag is a courtesy; the host skips what it has */ } }
    }
    // Never bypass local conflict resolution or last-moment recovery. Fetch the
    // requested chat once and merge it into the same revision-aware result.
    let priority: PriorityRead | undefined;
    if (opts.priority && !opts.current.length && list.chats.length > 12) {
      let pending = true;
      try { pending = !!browser.getItem(PENDING_KEY); } catch { /* use full hydration */ }
      // Only a requested or resumed conversation may own the composer. Loading
      // an arbitrary first row here used to replace new drafts at 13+ chats.
      const requested = opts.priority.id;
      if (!requested && !pending) opts.priority.showBlank?.();
      const entry = requested && list.chats.find(e => e.id === requested);
      if (!pending && entry && !opts.isDeleted?.(entry.id)) {
        priority = { entry, show: (session, rev) => { if (!isLive(entry.id)) opts.priority?.show(session, rev); } };
      }
    }
    const readFailures = [...(list.unreadable ?? [])];
    const rows = new Map<string, { rev: number; session: Session }>();
    const required = new Set(opts.current.map(s => s.id));
    for (const row of pendingRows) {
      required.add(row.id);
      if (row.__strataSourceId) required.add(row.__strataSourceId);
    }
    if (opts.priority?.id) required.add(opts.priority.id);
    const bodies = list.incremental ? list.chats.filter(entry => {
      const row = libraryRow(entry);
      if (!row || row.summary?.needsRecovery || required.has(entry.id) || isLive(entry.id)) return true;
      rows.set(entry.id, { rev: entry.rev, session: row });
      return false;
    }) : selectEntriesToHydrate(list.chats, opts.maxBytes ?? DEFAULT_HYDRATE_MAX_BYTES,
      [...required, ...(opts.priorityIds ?? []), ...list.chats.filter(e => isLive(e.id)).map(e => e.id)]);
    if (!list.incremental) {
      const wanted = new Set(bodies.map(e => e.id));
      for (const entry of list.chats) if (!wanted.has(entry.id)) rows.set(entry.id, { rev: entry.rev, session: sessionStubFromEntry(entry) });
    }
    const fromHost = await readAll(transport, bodies, readFailures, priority);
    for (const [id, row] of rows) fromHost.set(id, row);
    const revs = new Map<string, number>();
    const mine = new Map(opts.current.map(s => [s.id, s]));
    const merged: Session[] = [];
    for (const entry of list.chats) {
      const remote = fromHost.get(entry.id);
      const local = mine.get(entry.id);
      if (local && (!remote || isLive(entry.id) || isDirty(local) || newer(local.updatedAt, remote.session.updatedAt))) {
        merged.push(local);
      } else if (remote) {
        revs.set(entry.id, remote.rev);
        merged.push(remote.session);
      }
      mine.delete(entry.id);
    }
    // Chats only this page has (made while the host was being read): kept, and saved when the writer starts.
    const sessions = [...mine.values(), ...merged];
    const recovered = takeLastMomentCopy(browser, sessions, revs, new Set(list.deleted ?? []));
    return { sessions: recovered.sessions, revs, pending: recovered.pending, offline: false, moved, failed, recovered: recovered.ids,
      recoveryBases: recovered.bases, readFailures, damagedBrowser, conflicts: list.conflicts ?? [], damaged: list.damaged ?? [], newer: list.newer ?? [] };
  } catch (e) {
    if (isTransportError(e)) return { sessions: opts.current, revs: new Map(), offline: true, moved, failed, recovered: [],
      recoveryBases: new Map(), readFailures: [], conflicts: [], damaged: [], newer: [] };
    throw e;
  }
}

/* ---------------------------------------------------------- one window moves the browser's chats */

/** How long one window's claim on the move holds; after that another window takes it over (the first one closed mid-move). */
export const HANDOVER_LEASE_MS = 30_000;
const HANDOVER_POLL_MS = 250;
const CLAIM = 'claim:';

function readFlag(browser: StorageLike): string | null {
  try { return browser.getItem(HOST_FLAG_KEY); } catch { return null; }
}

/**
 * Who moves the browser's chats to the host: 'done' (moved before), 'mine' (this window, now) or 'theirs' (another window that
 * claimed it moments ago). The claim is the flag itself ("claim:<window>:<time>"), written before the move and read back, so two
 * windows opened together do not both send the whole archive (#5422). Storage that cannot be read or written moves as before
 * (the host skips what it has).
 */
export function claimHandover(browser: StorageLike, owner: string, now: number): 'done' | 'mine' | 'theirs' {
  const v = readFlag(browser);
  if (v === '1') return 'done';
  if (v?.startsWith(CLAIM)) {
    const at = Number(v.slice(v.lastIndexOf(':') + 1));
    const who = v.slice(CLAIM.length, v.lastIndexOf(':'));
    if (who !== owner && Number.isFinite(at) && now - at < HANDOVER_LEASE_MS && now >= at) return 'theirs';
  }
  const mine = `${CLAIM}${owner}:${now}`;
  try { browser.setItem(HOST_FLAG_KEY, mine); } catch { return 'mine'; }
  const back = readFlag(browser);
  if (back === mine) return 'mine';
  if (back === '1') return 'done';
  // Only another window's claim, written between our write and our read, makes this window wait. A write that is not kept at all
  // (the read gives nothing, or not a claim) is storage that cannot be used: move as before. Waiting on it never ended - the poll
  // below found no claim to run out, wrote again, and read nothing again, every 250 ms (11-16: a test's storage stub that drops
  // writes hung host-test on every OS).
  return back?.startsWith(CLAIM) ? 'theirs' : 'mine';
}

/** Gives the move back (a refused chat, the host gone) so it is tried again; never clears another window's claim or a finished move. */
function releaseHandover(browser: StorageLike, mine: string | null) {
  try { if (mine && mine.startsWith(CLAIM) && browser.getItem(HOST_FLAG_KEY) === mine) browser.removeItem(HOST_FLAG_KEY); } catch { /* best effort */ }
}

/* ---------------------------------------------------------- the last-moment copy */

type PendingChat = Session & { __strataBaseRev?: number; __strataWriter?: string; __strataSourceId?: string };

/** The page is going away with chats the host has not confirmed: keep them (best effort, may not fit) for the next start. */
export function keepLastMomentCopy(storage: StorageLike, sessions: Session[], revision?: (id: string) => number,
  detach?: (source: Session, id?: string) => Session): boolean {
  sessions = sessions.filter(s => !isStub(s));
  try {
    if (!sessions.length) { storage.removeItem(PENDING_KEY); return true; }
    // A previous page or another window may still have unconfirmed chats here.
    const saved = readPending(storage).sessions;
    const copies = new Map(saved.map(s => [s.id, s]));
    const branches = new Map(saved.filter(s => s.__strataSourceId && s.__strataWriter === WINDOW_ID)
      .map(s => [s.__strataSourceId, s.id]));
    for (const s of sessions) {
      const old = copies.get(s.id);
      const base = revision?.(s.id);
      // Separate conversations can diverge from the same revision while the
      // host is down. Keep the second as an independent, inert recovery.
      // Repeated visibilitychange/pagehide events must reuse that same id.
      const branch = branches.get(s.id);
      if (detach && (branch || (old && old.__strataWriter !== WINDOW_ID &&
          hasUnseenMessages(s, old) && hasUnseenMessages(old, s)))) {
        const copy = detach(s, branch);
        copies.set(copy.id, { ...copy, __strataWriter: WINDOW_ID, __strataSourceId: s.id });
        continue;
      }
      if (old && (newer(old.updatedAt, s.updatedAt)
        || (old.updatedAt === s.updatedAt && (old.__strataBaseRev ?? 0) > (base ?? 0)))) continue;
      copies.set(s.id, { ...s, __strataBaseRev: base || undefined, __strataWriter: detach ? WINDOW_ID : undefined });
    }
    storage.setItem(PENDING_KEY, JSON.stringify([...copies.values()]));
    return true;
  } catch { return false; }
}

function readPending(storage: StorageLike) {
  try {
    const pending = storage.getItem(PENDING_KEY);
    const parsed: unknown = pending && JSON.parse(pending);
    if (Array.isArray(parsed)) return { pending, sessions: parsed.filter((s): s is PendingChat => !!s && typeof s.id === 'string' && !isStub(s)) };
  } catch { /* unavailable or damaged copy */ }
  return { pending: null, sessions: [] };
}

/** A later host edit may be a different answer. A partial reply that the
 * host subsequently finished, however, has no missing text to recover. */
function hasUnseenMessages(copy: Session, host: Session) {
  return Array.isArray(copy.messages) && copy.messages.some((m, i) => {
    const saved = host.messages?.[i];
    if (!m || typeof m.content !== 'string') return false;
    if (!saved || saved.id !== m.id || saved.role !== m.role) return true;
    return saved.content !== m.content &&
      !(m.role === 'assistant' && typeof saved.content === 'string' && saved.content.startsWith(m.content));
  });
}

/** Leave the recovery copy on disk until the corresponding save succeeds. */
export function takeLastMomentCopy(storage: StorageLike, sessions: Session[], revs: Map<string, number>, deleted: ReadonlySet<string> = new Set()) {
  const { sessions: kept, pending } = readPending(storage);
  const bases = new Map<string, number>();
  if (!kept.length) return { sessions, ids: [], pending, bases };
  const byId = new Map(sessions.map(s => [s.id, s]));
  const ids: string[] = [];
  for (const { __strataBaseRev: base, __strataWriter, __strataSourceId: source, ...copy } of kept) {
    // Never let an earlier offline checkpoint undo an explicit deletion.
    if (deleted.has(copy.id.toLowerCase()) || (source && deleted.has(source.toLowerCase()))) continue;
    // A final write might have reached disk after pagehide. Do not duplicate it.
    if (source) {
      const original = sessions.find(s => s.id === source);
      if (original && !hasUnseenMessages(copy, original)) continue;
    }
    const have = byId.get(copy.id);
    // A disconnect can advance the departing page's clock after the host
    // already committed the same partial answer. Reconnect on its saved rev.
    if (have && base !== undefined && (revs.get(copy.id) ?? 0) >= base &&
        sameInterruptedSnapshot(copy, have)) continue;
    // Pin, rename and archive do not change the message timestamp. An unchanged host revision is their safe base.
    const sameBase = base !== undefined && revs.get(copy.id) === base && have?.updatedAt === copy.updatedAt;
    // Carry the stale base to the writer so Compare versions keeps both
    // branches. Wall-clock order cannot establish which messages survived.
    if (!have || sameBase || newer(copy.updatedAt, have.updatedAt) ||
        ((revs.get(copy.id) ?? 0) > (base ?? 0) && hasUnseenMessages(copy, have))) {
      byId.set(copy.id, copy); revs.delete(copy.id); ids.push(copy.id);
      bases.set(copy.id, base ?? 0);
    }
  }
  return { sessions: ids.length ? [...byId.values()] : sessions, ids, pending, bases };
}
