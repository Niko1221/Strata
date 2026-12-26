/**
 * The chats, saved by the host as files (owner decision 11-04: the browser's 5 MB storage limit is gone).
 *
 *   <data folder>/chats/index.json         { v: 1, chats: [{ id, rev, createdAt, updatedAt, bytes, title }] }
 *   <data folder>/chats/<id>.json          { "v": 1, "rev": N, "savedAt": ISO, "session": { ...the chat exactly as the page sent it... } }
 *   <data folder>/chats/conflicts/         the version a later save displaced when two windows saved the same chat from an older copy
 *
 * - One file per chat. A save writes a temporary file next to it, flushes it and renames it over the chat: a crash or a full disk
 *   in the middle leaves the older file whole. Temporary files left by a crash are removed at the next start.
 * - `rev` counts the saves of a chat. A save that names a `baseRev` older than the stored one (a second window saved first) is still
 *   written, but the version it displaces is kept in conflicts/ first, so nothing is lost.
 * - The index is a derived list. At start it is rebuilt from the chat files, which own their revisions even if the last index write
 *   failed; a file that cannot be read is reported and left exactly as it is.
 * - Nothing is cut: the chat is stored byte for byte as received (a text splice, no re-serialising).
 * - Owner-only: the folder is created private (POSIX 0700 and files 0600; on Windows the folder gets a protected ACL that its files
 *   inherit), the same level as the rest of the profile.
 */
import { mkdirSync, readdirSync, readFileSync, statSync, unlinkSync } from 'node:fs';
import { open, readFile, rename, unlink, mkdir, copyFile, readdir } from 'node:fs/promises';
import { join } from 'node:path';

export const CHAT_FORMAT = 1;
const ID = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/;
const RESERVED = /^(con|prn|aux|nul|com\d|lpt\d|index|import|conflicts|search)(\.|$)/i;
const KEEP_CONFLICTS = 5;
const MAX_SEARCH_LIMIT = 200;
const DEFAULT_SEARCH_LIMIT = 50;

export class ChatStoreError extends Error {
  constructor(message, status, code) { super(message); this.status = status; this.code = code; }
}

/** The disk operations, replaceable in tests to make a disk full, a permission failure or a crash in the middle of a write. */
export const realIo = {
  async writeFile(path, text, { sync = true } = {}) {
    const handle = await open(path, 'w', 0o600);
    try { await handle.writeFile(text, 'utf8'); if (sync !== false) await handle.sync(); } finally { await handle.close(); }
  },
  rename, unlink, copyFile, readFile, readdir, mkdir,
};

export const validChatId = id => typeof id === 'string' && ID.test(id) && !RESERVED.test(id);

/** Map a failed disk operation to what the page is told: a full disk and a refused write are different words for the same "not saved". */
export function storeFailure(error) {
  if (error instanceof ChatStoreError) return error;
  const code = error?.code;
  if (code === 'ENOSPC' || code === 'EDQUOT' || code === 'EFBIG') return new ChatStoreError('The disk is full.', 507, 'disk-full');
  if (code === 'EACCES' || code === 'EPERM' || code === 'EROFS') return new ChatStoreError('Strata may not write its chat folder.', 403, 'permission');
  return new ChatStoreError(error?.message ?? 'The chat could not be written.', 500, code ?? 'write-failed');
}

export function createChatStore({ dir, io = realIo, privateDir = () => {}, now = () => new Date(), resolveWorkspaceId = null }) {
  const root = join(dir, 'chats');
  const conflictsDir = join(root, 'conflicts');
  mkdirSync(root, { recursive: true, mode: 0o700 });
  try { privateDir(root); } catch { /* the folder is inside the profile; the tighter ACL is best effort */ }
  let tmpCount = 0;
  let index = new Map();   // id -> entry
  let indexDirty = false;
  const damaged = new Set();
  const newer = new Set();   // chats saved by a newer Strata (format above CHAT_FORMAT): listed, never deleted or overwritten (#5421 review)
  const NEWER_TEXT = 'This chat was saved by a newer version of Strata. Update Strata to open it.';

  const fileOf = id => join(root, `${id}.json`);
  const deltaFileOf = id => join(root, `${id}.delta.json`);
  const bytesOf = text => Buffer.byteLength(text, 'utf8');
  const workspaceIdOf = (session) => {
    if (typeof session?.workspaceId === 'string' && session.workspaceId) return session.workspaceId;
    const ws = typeof session?.workspace === 'string' ? session.workspace : '';
    if (typeof resolveWorkspaceId === 'function') return resolveWorkspaceId(ws) ?? null;
    return null;
  };
  const entryOf = (id, rev, session, bytes) => ({
    id,
    rev,
    createdAt: session?.createdAt ?? null,
    updatedAt: session?.updatedAt ?? null,
    bytes,
    title: typeof session?.title === 'string' ? session.title.slice(0, 200) : '',
    defaultTitle: session?.defaultTitle === true,
    archived: Boolean(session?.archived),
    archivedAt: typeof session?.archivedAt === 'string' ? session.archivedAt : null,
    pinned: Boolean(session?.pinned),
    workspace: typeof session?.workspace === 'string' ? session.workspace : '',
    workspaceId: workspaceIdOf(session),
    lastReadAt: typeof session?.lastReadAt === 'string' ? session.lastReadAt : null,
    messageCount: Array.isArray(session?.messages) ? session.messages.length : 0,
  });
  const hasRichIndexFields = e =>
    !!e
    && typeof e === 'object'
    && Number.isFinite(e.rev)
    && typeof e.archived === 'boolean'
    && typeof e.pinned === 'boolean'
    && typeof e.workspace === 'string'
    && Object.hasOwn(e, 'workspaceId');

  // A chain, so saves of one host never overlap: the file, the index and the conflicts folder change one save at a time.
  let chain = Promise.resolve();
  const queue = work => { const run = chain.then(work, work); chain = run.catch(() => {}); return run; };

  function loadSync() {
    // Temporary files from a write that never finished.
    let names = [];
    try { names = readdirSync(root); } catch { /* empty */ }
    for (const name of names) if (/\.tmp-\d+-\d+$/.test(name)) { try { unlinkSync(join(root, name)); } catch { /* left */ } }
    const files = names
      .filter(n => n.endsWith('.json') && n !== 'index.json' && !n.endsWith('.delta.json') && !/\.tmp-/.test(n))
      .map(n => n.slice(0, -5))
      .filter(validChatId);
    const map = new Map();
    // A chat rename can succeed before its index write fails or the host exits. Even a valid index can be behind for an existing id:
    // recover from the chat envelope so the next save cannot reuse a revision or miss an older window's conflict. Such a chat file is
    // never older than the index (the index is written after the chat), so an index entry is still used for a file that is older than
    // the index and has the size the index recorded: a start reads only the chats saved since (#5359 review: no full read of a large history).
    // Older index.json files missing archived/pinned/workspace/workspaceId are rebuilt once from the chat files (#11424).
    let saved = null, indexMs = -1;
    let rebuiltAny = false;
    try {
      const path = join(root, 'index.json');
      const parsed = JSON.parse(readFileSync(path, 'utf8'));
      if (parsed?.v === CHAT_FORMAT && Array.isArray(parsed.chats)) { saved = new Map(parsed.chats.filter(e => e && validChatId(e.id)).map(e => [e.id, e])); indexMs = statSync(path).mtimeMs; }
    } catch { /* every chat is read below */ }
    for (const id of files) {
      const known = saved?.get(id);
      if (hasRichIndexFields(known)) {
        try { const st = statSync(fileOf(id)); if (st.mtimeMs <= indexMs && st.size === known.bytes) { map.set(id, known); continue; } } catch { /* read below */ }
      }
      rebuiltAny = true;
      try {
        const parsed = JSON.parse(readFileSync(fileOf(id), 'utf8'));
        // A chat saved by a newer Strata (a higher format) is not damaged: it is kept apart, never offered for deletion, never overwritten.
        if (Number.isInteger(parsed?.v) && parsed.v > CHAT_FORMAT) { newer.add(id); continue; }
        if (parsed?.v !== CHAT_FORMAT || !parsed.session || parsed.session.id !== id) throw new Error('not a chat file');
        map.set(id, entryOf(id, Number(parsed.rev) || 1, parsed.session, statSync(fileOf(id)).size));
      } catch { damaged.add(id); }
    }
    index = map;
    if (rebuiltAny && map.size > 0) {
      indexDirty = true;
      void queue(async () => { if (indexDirty) await writeIndex(); });
    }
  }
  loadSync();

  async function writeAtomic(path, text, { sync = true } = {}) {
    const temp = `${path}.tmp-${process.pid}-${++tmpCount}`;
    try {
      await io.writeFile(temp, text, { sync });
      for (let attempt = 0; ; attempt++) {
        try { await io.rename(temp, path); break; }
        catch (e) { if (attempt >= 5 || !['EPERM', 'EBUSY', 'EACCES'].includes(e?.code)) throw e; await new Promise(r => setTimeout(r, 40 * (attempt + 1))); }   // an antivirus scan holds the file for a moment on Windows
      }
    } catch (e) {
      try { await io.unlink(temp); } catch { /* nothing to remove */ }
      throw e;
    }
  }

  async function writeIndex() {
    indexDirty = false;
    const list = [...index.values()];
    try { await writeAtomic(join(root, 'index.json'), JSON.stringify({ v: CHAT_FORMAT, savedAt: now().toISOString(), chats: list }), { sync: true }); }
    catch { indexDirty = true; /* only a list: it is rebuilt from the files when it does not match */ }
  }

  async function keepDisplaced(id, rev) {
    try {
      await io.mkdir(conflictsDir, { recursive: true });
      await io.copyFile(fileOf(id), join(conflictsDir, `${id}.rev${rev}.json`));
      const mine = (await io.readdir(conflictsDir)).filter(n => n.startsWith(`${id}.rev`)).sort((a, b) => Number(a.match(/rev(\d+)/)?.[1]) - Number(b.match(/rev(\d+)/)?.[1]));
      for (const old of mine.slice(0, Math.max(0, mine.length - KEEP_CONFLICTS))) { try { await io.unlink(join(conflictsDir, old)); } catch { /* left */ } }
    } catch (e) {
      throw storeFailure(e);   // not saved rather than saved over the only copy of the other window's work
    }
  }

  async function removeDelta(id) {
    try { await io.unlink(deltaFileOf(id)); } catch (e) { if (e?.code !== 'ENOENT') { /* best effort */ } }
  }

  async function readWithDelta(id) {
    const raw = await io.readFile(fileOf(id), 'utf8');
    let deltaRaw = null;
    try { deltaRaw = await io.readFile(deltaFileOf(id), 'utf8'); } catch (e) { if (e?.code !== 'ENOENT') deltaRaw = null; }
    if (!deltaRaw) return raw;
    try {
      const delta = JSON.parse(deltaRaw);
      if (delta?.v !== CHAT_FORMAT || !delta.message || typeof delta.message !== 'object') return raw;
      const parsed = JSON.parse(raw);
      if (!parsed?.session || Number(delta.baseRev) !== Number(parsed.rev)) return raw;
      const messages = Array.isArray(parsed.session.messages) ? [...parsed.session.messages] : [];
      const at = typeof delta.message.id === 'string' ? messages.findIndex(m => m?.id === delta.message.id) : -1;
      if (at >= 0) messages[at] = delta.message;
      else messages.push(delta.message);
      parsed.session = {
        ...parsed.session,
        messages,
        ...(typeof delta.updatedAt === 'string' ? { updatedAt: delta.updatedAt } : {}),
        ...(Number.isFinite(delta.tokensIn) ? { tokensIn: delta.tokensIn } : {}),
        ...(Number.isFinite(delta.tokensOut) ? { tokensOut: delta.tokensOut } : {}),
        ...(typeof delta.title === 'string' ? { title: delta.title } : {}),
      };
      return JSON.stringify(parsed);
    } catch {
      return raw;
    }
  }

  function extractSnippet(text, indexAt, needleLen) {
    const start = Math.max(0, indexAt - 48);
    const end = Math.min(text.length, indexAt + needleLen + 96);
    const slice = text.slice(start, end).replace(/\s+/g, ' ').trim();
    return `${start > 0 ? '…' : ''}${slice}${end < text.length ? '…' : ''}`;
  }

  return {
    root,
    /** The chats, newest first. Optional { limit, offset } paginates metadata for large chat folders (#11424). */
    list({ limit = null, offset = 0 } = {}) {
      const all = [...index.values()].sort((a, b) => String(b.createdAt ?? '').localeCompare(String(a.createdAt ?? '')) || a.id.localeCompare(b.id));
      const start = Number.isInteger(offset) && offset > 0 ? offset : 0;
      if (Number.isInteger(limit) && limit >= 0) {
        return { v: CHAT_FORMAT, total: all.length, offset: start, limit, chats: all.slice(start, start + limit), damaged: [...damaged], newer: [...newer] };
      }
      return { v: CHAT_FORMAT, chats: all, damaged: [...damaged], newer: [...newer] };
    },
    has: id => index.has(id),
    rev: id => index.get(id)?.rev ?? 0,
    /** The stored file text of a chat ({"v","rev","savedAt","session"}), merging any streaming delta side-file, or null. */
    async read(id) {
      if (!validChatId(id) || !index.has(id)) return null;
      try { return await readWithDelta(id); }
      catch (e) { if (e?.code === 'ENOENT') { index.delete(id); return null; } throw storeFailure(e); }
    },
    /**
     * Save one streaming message checkpoint in a tiny side file (`<id>.delta.json`) keyed to the chat's current revision (#7435).
     * Avoids rewriting multi-MB chat files during generation; merged on `read()` after a crash and removed on full `save()`.
     */
    saveMessageDelta(id, { baseRev = null, message, updatedAt = null, tokensIn = null, tokensOut = null, title = null } = {}) {
      if (!validChatId(id)) return Promise.reject(new ChatStoreError('That is not a chat id.', 400, 'bad-id'));
      if (newer.has(id)) return Promise.reject(new ChatStoreError(NEWER_TEXT, 409, 'newer-format'));
      if (!message || typeof message !== 'object' || Array.isArray(message) || typeof message.id !== 'string' || !message.id) {
        return Promise.reject(new ChatStoreError('A message object with an id is required.', 400, 'bad-message'));
      }
      return queue(async () => {
        const current = index.get(id);
        if (!current) throw new ChatStoreError('No such chat.', 404, 'not-found');
        const rev = Number.isInteger(baseRev) ? baseRev : current.rev;
        if (rev !== current.rev) throw new ChatStoreError('The chat revision changed before this checkpoint.', 409, 'stale-rev');
        const payload = {
          v: CHAT_FORMAT,
          baseRev: rev,
          savedAt: now().toISOString(),
          message,
          ...(typeof updatedAt === 'string' ? { updatedAt } : {}),
          ...(Number.isFinite(tokensIn) ? { tokensIn } : {}),
          ...(Number.isFinite(tokensOut) ? { tokensOut } : {}),
          ...(typeof title === 'string' ? { title } : {}),
        };
        const text = JSON.stringify(payload);
        try { await writeAtomic(deltaFileOf(id), text, { sync: false }); } catch (e) { throw storeFailure(e); }
        if (typeof updatedAt === 'string' || typeof title === 'string') {
          index.set(id, {
            ...current,
            ...(typeof updatedAt === 'string' ? { updatedAt } : {}),
            ...(typeof title === 'string' ? { title: title.slice(0, 200) } : {}),
          });
          indexDirty = true;
        }
        return { id, rev, baseRev: rev, bytes: bytesOf(text), delta: true };
      });
    },
    /**
     * Host-side search across all chats without loading every chat into renderer memory (#11424).
     * Title hits resolve from the in-memory index with zero disk reads; content hits stream one file at a time.
     */
    async search(queryOrOpts, maybeOpts = {}) {
      const opts = queryOrOpts && typeof queryOrOpts === 'object' ? queryOrOpts : { query: queryOrOpts, ...maybeOpts };
      const { query = '', limit = DEFAULT_SEARCH_LIMIT, includeArchived = true, workspaceId = null, workspace = null, resolveEntryWorkspaceId = null } = opts;
      const q = String(query ?? '').trim();
      if (!q) return { query: '', ids: [], matches: [], total: 0, truncated: false };
      const needle = q.toLowerCase();
      const max = Math.max(1, Math.min(MAX_SEARCH_LIMIT, Number.isInteger(limit) ? limit : DEFAULT_SEARCH_LIMIT));
      const candidates = [...index.values()].sort((a, b) =>
        Number(Boolean(b.pinned)) - Number(Boolean(a.pinned))
        || String(b.updatedAt ?? b.createdAt ?? '').localeCompare(String(a.updatedAt ?? a.createdAt ?? ''))
        || a.id.localeCompare(b.id)
      );
      const matches = [];
      let truncated = false;
      for (const rawEntry of candidates) {
        if (!includeArchived && rawEntry.archived) continue;
        const resolvedWsId = typeof resolveEntryWorkspaceId === 'function' ? (resolveEntryWorkspaceId(rawEntry) ?? rawEntry.workspaceId ?? null) : (rawEntry.workspaceId ?? null);
        if (workspaceId && resolvedWsId !== workspaceId) continue;
        if (workspace && rawEntry.workspace !== workspace) continue;
        const entry = { ...rawEntry, workspaceId: resolvedWsId };
        const title = String(entry.title ?? '');
        if (title.toLowerCase().includes(needle)) {
          if (matches.length >= max) { truncated = true; break; }
          matches.push({ ...entry, matchedIn: 'title', snippet: title });
          continue;
        }
        let rawText = null;
        try { rawText = await readWithDelta(entry.id); } catch { continue; }
        if (!rawText) continue;
        // Fast pre-check on raw JSON text before JSON.parse avoids parsing multi-MB chats that cannot match.
        if (!rawText.toLowerCase().includes(needle)) continue;
        let parsed = null;
        try { parsed = JSON.parse(rawText); } catch { continue; }
        const msgs = Array.isArray(parsed?.session?.messages) ? parsed.session.messages : [];
        let snippet = null;
        for (const m of msgs) {
          const content = typeof m?.content === 'string' ? m.content : '';
          if (!content) continue;
          const idx = content.toLowerCase().indexOf(needle);
          if (idx >= 0) { snippet = extractSnippet(content, idx, needle.length); break; }
        }
        if (snippet !== null) {
          if (matches.length >= max) { truncated = true; break; }
          matches.push({ ...entry, matchedIn: 'content', snippet });
        }
      }
      return { query: q, ids: matches.map(m => m.id), matches, total: matches.length, truncated };
    },
    /**
     * Save one chat. `sessionText` is the chat's JSON as the page wrote it. Resolves { id, rev, bytes, conflict }.
     * Rejects with a ChatStoreError (status 400 for a chat that is not a chat or an unloaded stub, 507 disk full, 403 refused, 500 other): nothing was changed.
     */
    save(id, sessionText, { baseRev = null, durable = true } = {}) {
      if (!validChatId(id)) return Promise.reject(new ChatStoreError('That is not a chat id.', 400, 'bad-id'));
      if (newer.has(id)) return Promise.reject(new ChatStoreError(NEWER_TEXT, 409, 'newer-format'));
      let session;
      try { session = JSON.parse(sessionText); } catch { return Promise.reject(new ChatStoreError('The chat must be JSON.', 400, 'bad-json')); }
      if (!session || typeof session !== 'object' || Array.isArray(session) || session.id !== id) return Promise.reject(new ChatStoreError('The chat does not match its id.', 400, 'bad-chat'));
      if (session.unloaded === true || session.partial === true) return Promise.reject(new ChatStoreError('Unloaded chat metadata cannot overwrite a stored chat.', 400, 'unloaded-stub'));
      const body = sessionText.trim();
      return queue(async () => {
        const current = index.get(id);
        const rev = (current?.rev ?? 0) + 1;
        let conflict = false;
        if (current && baseRev !== null && Number(baseRev) !== current.rev) { conflict = true; await keepDisplaced(id, current.rev); }
        const text = `{"v":${CHAT_FORMAT},"rev":${rev},"savedAt":${JSON.stringify(now().toISOString())},"session":${body}}`;
        const sync = durable !== false;
        try { await writeAtomic(fileOf(id), text, { sync }); } catch (e) { throw storeFailure(e); }
        await removeDelta(id);
        const bytes = bytesOf(text);
        index.set(id, entryOf(id, rev, session, bytes));
        damaged.delete(id);
        // Periodic streaming checkpoints skip fsync and defer index.json rewrites when the chat is already indexed (#7435).
        if (!sync && current) indexDirty = true;
        else await writeIndex();
        return { id, rev, bytes, conflict };
      });
    },
    /** Delete a chat (the person deleted it). A chat that is not there is already gone. */
    remove(id) {
      if (!validChatId(id)) return Promise.reject(new ChatStoreError('That is not a chat id.', 400, 'bad-id'));
      if (newer.has(id)) return Promise.reject(new ChatStoreError(NEWER_TEXT, 409, 'newer-format'));
      return queue(async () => {
        try { await io.unlink(fileOf(id)); } catch (e) { if (e?.code !== 'ENOENT') throw storeFailure(e); }
        await removeDelta(id);
        try {
          const prefix = `${id}.rev`;
          const conflictNames = await io.readdir(conflictsDir);
          for (const name of conflictNames) {
            if (name.startsWith(prefix) && /^\d+\.json$/.test(name.slice(prefix.length))) {
              try { await io.unlink(join(conflictsDir, name)); } catch { /* already gone */ }
            }
          }
        } catch (e) {
          if (e?.code !== 'ENOENT') { /* best effort cleanup */ }
        }
        const had = index.delete(id);
        // A chat the start-up read could not parse is in `damaged`, never in `index`: its file is now gone,
        // so the list must forget it too, or the page keeps showing an id with nothing behind it (#5421).
        damaged.delete(id);
        await writeIndex();
        return { id, removed: had };
      });
    },
    /** Chats from the browser's old storage: every one the host does not have yet is saved; the ones it has are left alone. */
    async importMany(sessions) {
      const imported = [], skipped = [], failed = [];
      for (const session of Array.isArray(sessions) ? sessions : []) {
        const id = session?.id;
        if (!validChatId(id)) { failed.push({ id: String(id ?? ''), error: 'not a chat id' }); continue; }
        if (index.has(id)) { skipped.push(id); continue; }
        try { await this.save(id, JSON.stringify(session)); imported.push(id); }
        catch (e) { failed.push({ id, error: e.message, code: e.code }); if (e.code === 'disk-full') break; }
      }
      return { imported, skipped, failed };
    },
    /** Persist any deferred index metadata updates before shutdown. */
    flushIndex: () => queue(async () => { if (indexDirty) await writeIndex(); }),
    /** Wait until every save queued so far is on disk (tests, shutdown). */
    idle: () => chain,
  };
}

/**
 * Drain any in-flight HTTP chat saves and then wait for chatStore's write queue to flush to disk,
 * bounded by `timeoutMs` so host shutdown never drops the last edit or hangs indefinitely (#6661).
 */
export async function drainChatStore(chatStore, { inFlight = [], timeoutMs = 5000 } = {}) {
  const limit = Number.isFinite(timeoutMs) && timeoutMs > 0 ? Math.floor(timeoutMs) : 5000;
  let timer;
  const wait = (async () => {
    const active = [...inFlight];
    if (active.length) await Promise.allSettled(active);
    if (chatStore && typeof chatStore.flushIndex === 'function') await chatStore.flushIndex();
    if (chatStore && typeof chatStore.idle === 'function') await chatStore.idle();
    return true;
  })();
  const timedOut = new Promise(resolve => {
    timer = setTimeout(() => resolve(false), limit);
    timer.unref?.();
  });
  try {
    const drained = await Promise.race([wait, timedOut]);
    return { drained };
  } finally {
    clearTimeout(timer);
  }
}
