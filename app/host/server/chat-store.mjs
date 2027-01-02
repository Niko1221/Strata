/**
 * The chats, saved by the host as files (owner decision 11-04: the browser's 5 MB storage limit is gone).
 *
 *   <data folder>/chats/index.json         { v: 1, chats: [{ id, rev, createdAt, updatedAt, bytes, title }] }
 *   <data folder>/chats/<id>.json          { "v": 1, "rev": N, "savedAt": ISO, "session": { ...the chat exactly as the page sent it... } }
 *   <data folder>/chats/conflicts/         earlier displaced revisions and rejected edits from stale windows
 *   <data folder>/chats/.deleted/          empty markers prevent a delayed save or import from reviving a deleted id
 *
 * - One file per chat. A save writes a temporary file next to it, flushes it and renames it over the chat: a crash or a full disk
 *   in the middle leaves the older file whole. A complete replacement interrupted just before rename can be recovered at restart.
 * - A save or delete naming a stale revision is refused. Rejected edits can be reviewed and copied into a new conversation.
 * - The index is a derived list. At start it is rebuilt from the chat files, which own their revisions even if the last index write
 *   failed; a file that cannot be read is reported and left exactly as it is.
 * - Nothing is cut: the chat is stored byte for byte as received (a text splice, no re-serialising).
 * - Owner-only: the folder is created private (POSIX 0700 and files 0600; on Windows the folder gets a protected ACL that its files
 *   inherit), the same level as the rest of the profile.
 */
import { closeSync, fsyncSync, lstatSync, mkdirSync, openSync, readdirSync, readFileSync, renameSync, statSync, unlinkSync } from 'node:fs';
import { access, open, readFile, rename, unlink, mkdir } from 'node:fs/promises';
import { dirname, join } from 'node:path';

export const CHAT_FORMAT = 1;
const ID = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/;
const RESERVED = /^(con|prn|aux|nul|com\d|lpt\d|index|import|conflicts|search)(\.|$)/i;
const KEEP_CONFLICTS = 5;
const MAX_SEARCH_LIMIT = 200;
const DEFAULT_SEARCH_LIMIT = 50;
const VERSION_FILE = /^(.+)\.(rev\d+|rejected-\d+-\d+)\.json$/;
const TEMP_FILE = /^(.+)\.json\.tmp-(\d+)-\d+$/;
const writing = new Set();
const conflict = () => new ChatStoreError('This conversation changed in another window.', 409, 'chat-conflict');

export class ChatStoreError extends Error {
  constructor(message, status, code) { super(message); this.status = status; this.code = code; }
}

// File sync protects the bytes. On filesystems that support it, a directory
// sync also commits the name change. Node cannot open Windows directories for sync.
const unsupportedDirectorySync = e => ['EINVAL', 'EISDIR', 'ENOTSUP', 'EOPNOTSUPP', 'ENOSYS'].includes(e?.code);
export async function syncDirectory(dir) {
  if (process.platform === 'win32') return;
  let handle;
  try { handle = await open(dir, 'r'); await handle.sync(); }
  catch (e) { if (!unsupportedDirectorySync(e)) throw e; }
  finally { await handle?.close(); }
}

function flushSync(path, directory = false) {
  if (directory && process.platform === 'win32') return;
  let fd;
  try { fd = openSync(path, directory ? 'r' : 'r+'); fsyncSync(fd); }
  catch (e) { if (!directory || !unsupportedDirectorySync(e)) throw e; }
  finally { if (fd !== undefined) closeSync(fd); }
}

// A second host can start, read the same profile and only then discover that
// the first is still serving. Leave its in-progress writes alone.
function activeWriter(path, pid) {
  if (pid === process.pid) return writing.has(path);
  if (!Number.isSafeInteger(pid) || pid <= 0 || pid > 0x7fffffff) return false;
  try { process.kill(pid, 0); return true; } catch (e) { return e.code !== 'ESRCH'; }
}

const fileIdentity = st => `${st.dev}:${st.ino || st.birthtimeMs}`;

/** The disk operations, replaceable in tests to make a disk full, a permission failure or a crash in the middle of a write. */
export const realIo = {
  async writeFile(path, text, { sync = true, identify = false } = {}) {
    const handle = await open(path, 'wx', 0o600);
    try {
      await handle.writeFile(text, 'utf8');
      if (sync) await handle.sync();
      if (identify) return fileIdentity(await handle.stat());
    } finally { await handle.close(); }
  },
  rename, unlink, readFile, mkdir, syncDirectory,
};

export const validChatId = id => typeof id === 'string' && ID.test(id) && !RESERVED.test(id);

/** Map a failed disk operation to what the page is told: a full disk and a refused write are different words for the same "not saved". */
export function storeFailure(error) {
  if (error instanceof ChatStoreError) return error;
  const code = error?.code;
  if (code === 'ENOSPC' || code === 'EDQUOT' || code === 'EFBIG') return new ChatStoreError('The disk is full.', 507, 'disk-full');
  if (code === 'EACCES' || code === 'EPERM' || code === 'EROFS') return new ChatStoreError('Strata is not allowed to write in its chat folder.', 403, 'permission');
  if (code === 'too-big') return new ChatStoreError(error.message, 413, code);
  return new ChatStoreError(error?.message ?? 'The chat could not be written.', 500, code ?? 'write-failed');
}

/**
 * A chat file with its streaming checkpoint (`<id>.delta.json`, #7435) in it. The checkpoint counts only for the revision it was written on.
 * `merged`: the message is in the text now; `stale`: a later full save already holds it; `unreadable`: the checkpoint says nothing that can be used.
 */
export function mergeMessageDelta(raw, deltaRaw) {
  try {
    const delta = JSON.parse(deltaRaw);
    if (delta?.v !== CHAT_FORMAT || !delta.message || typeof delta.message !== 'object') return { text: raw, state: 'unreadable' };
    const parsed = JSON.parse(raw);
    if (!parsed?.session) return { text: raw, state: 'unreadable' };
    if (Number(delta.baseRev) !== Number(parsed.rev)) return { text: raw, state: Number(delta.baseRev) < Number(parsed.rev) ? 'stale' : 'unreadable' };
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
    return { text: JSON.stringify(parsed), state: 'merged' };
  } catch {
    return { text: raw, state: 'unreadable' };
  }
}

export function createChatStore({ dir, io = realIo, privateDir = () => {}, now = () => new Date(), resolveWorkspaceId = null, onSaved, upgradeIndex = true }) {
  const root = join(dir, 'chats');
  const conflictsDir = join(root, 'conflicts');
  const deletedDir = join(root, '.deleted');
  const marker = id => join(deletedDir, id);
  const exists = async path => {
    try { await access(path); return true; }
    catch (e) { if (e.code === 'ENOENT') return false; throw storeFailure(e); }
  };
  const versions = new Map();   // id -> validated version tokens, never user-supplied paths
  mkdirSync(root, { recursive: true, mode: 0o700 });
  try { privateDir(root); } catch { /* the folder is inside the profile; the tighter ACL is best effort */ }
  let tmpCount = 0;
  let index = new Map();   // id -> entry
  const identities = new Map();   // internal index hints, never sent to the renderer
  let indexDirty = false;
  let firstCommit = true;
  const damaged = new Set();
  const newer = new Set();   // chats saved by a newer Strata (format above CHAT_FORMAT): listed, never deleted or overwritten (#5421 review)
  const NEWER_TEXT = 'This chat was saved by a newer version of Strata. Update Strata to open it.';

  const fileOf = id => join(root, `${id}.json`);
  const deltaFileOf = id => join(root, `${id}.delta.json`);
  const versionFile = (id, token) => join(conflictsDir, `${id}.${token}.json`);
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
  const confirmed = (id, session, rev, bytes) => {
    try { onSaved?.(id, session, rev); } catch { /* cleanup must not invalidate a committed transcript */ }
    return { id, rev, bytes, conflict: false };
  };

  // A chain, so saves of one host never overlap: the file, the index and the conflicts folder change one save at a time.
  let chain = Promise.resolve();
  const queue = work => { const run = chain.then(work, work); chain = run.catch(() => {}); return run; };

  function loadSync() {
    try {
      for (const name of readdirSync(conflictsDir)) {
        const parts = VERSION_FILE.exec(name);
        if (parts && validChatId(parts[1])) remember(parts[1], parts[2]);
      }
    } catch { /* a missing or inaccessible backup directory must not hide current chats */ }
    let names = [];
    try { names = readdirSync(root); } catch { /* empty */ }
    const files = names.filter(n => n.endsWith('.json') && n !== 'index.json' && !n.endsWith('.delta.json')).map(n => n.slice(0, -5)).filter(validChatId);
    const map = new Map();
    // A chat rename can succeed before its index write fails or the host exits. Even a valid index can be behind for an existing id:
    // recover from the chat envelope so the next save cannot reuse a revision or miss an older window's conflict. Such a chat file is
    // usually newer than the index. Also check file identity so a clock rollback and same-size replacement cannot reuse the old revision.
    // Older indexes have no identity, so check the change time as well. Unchanged chats still skip the full read (#5359).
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
      if (hasRichIndexFields(known) && Number.isSafeInteger(known.rev) && known.rev > 0) {
        try {
          const st = statSync(fileOf(id)), key = fileIdentity(st);
          if (st.mtimeMs < indexMs && st.size === known.bytes && (known.fileId ? known.fileId === key : st.ctimeMs < indexMs)) {
            const { fileId, ...entry } = known;
            identities.set(id, key);
            map.set(id, entry);
            continue;
          }
        } catch { /* read below */ }
      }
      rebuiltAny = true;
      try {
        const parsed = JSON.parse(readFileSync(fileOf(id), 'utf8'));
        // A chat saved by a newer Strata (a higher format) is not damaged: it is kept apart, never offered for deletion, never overwritten.
        if (Number.isInteger(parsed?.v) && parsed.v > CHAT_FORMAT) { newer.add(id); continue; }
        if (parsed?.v !== CHAT_FORMAT || !parsed.session || parsed.session.id !== id) throw new Error('not a chat file');
        const st = statSync(fileOf(id));
        identities.set(id, fileIdentity(st));
        map.set(id, entryOf(id, Number(parsed.rev) || 1, parsed.session, st.size));
      } catch { damaged.add(id); }
    }
    index = map;
    if (upgradeIndex && rebuiltAny && map.size > 0) {
      indexDirty = true;
      void queue(async () => { if (indexDirty) await writeIndex(); });
    }
    for (const name of names) {
      const match = TEMP_FILE.exec(name);
      if (!match) continue;
      const path = join(root, name);
      if (!activeWriter(path, Number(match[2]))) {
        try { recoverTemp(path, match[1]); } catch { /* inaccessible or busy: preserve both files for a later start */ }
      }
    }
  }

  // A hard stop can land between writing the complete snapshot and renaming it.
  // Only an immediate successor that preserves the old transcript may replace it.
  function recoverTemp(path, id) {
    if (id === 'index') return unlinkSync(path);
    if (!validChatId(id) || !lstatSync(path).isFile()) return;
    let data;
    try { data = JSON.parse(readFileSync(path, 'utf8')); }
    catch (e) { if (e instanceof SyntaxError) return unlinkSync(path); throw e; }
    if (data?.v !== CHAT_FORMAT) return;
    const { session, rev } = data;
    if (session?.id !== id || !Array.isArray(session.messages) || !Number.isSafeInteger(rev) || rev < 1) return unlinkSync(path);
    try { lstatSync(marker(id)); return unlinkSync(path); } catch (e) { if (e.code !== 'ENOENT') throw e; }
    if (damaged.has(id) || newer.has(id)) return;
    const current = index.get(id);
    if (current && rev <= current.rev) return unlinkSync(path);
    if (rev !== (current?.rev ?? 0) + 1) return;
    if (current) {
      const old = JSON.parse(readFileSync(fileOf(id), 'utf8'));
      if (old.v !== CHAT_FORMAT || old.session?.id !== id || old.rev !== current.rev || !Array.isArray(old.session.messages)) return;
      const diverged = old.session.messages.some((m, i) => {
        const proposed = session.messages[i];
        return !m || !proposed || proposed.id !== m.id || proposed.role !== m.role ||
          (m.content !== proposed.content && !(m.streaming && typeof proposed.content === 'string' && proposed.content.startsWith(m.content)));
      });
      if (diverged) {
        // The interrupted edit might be a branch. Make it available in Compare versions.
        const token = `rejected-${Date.now()}-${++tmpCount}`;
        mkdirSync(conflictsDir, { recursive: true, mode: 0o700 });
        flushSync(path);
        renameSync(path, versionFile(id, token));
        remember(id, token);
        flushSync(conflictsDir, true);
        flushSync(root, true);
        return;
      }
    } else {
      // On case-insensitive volumes the same path can belong to a different id.
      try { lstatSync(fileOf(id)); return; } catch (e) { if (e.code !== 'ENOENT') throw e; }
    }
    flushSync(path);
    const st = statSync(path);
    renameSync(path, fileOf(id));
    identities.set(id, fileIdentity(st));
    index.set(id, entryOf(id, rev, session, st.size));
    indexDirty = true;
    flushSync(root, true);
  }
  loadSync();

  async function writeAtomic(path, text, { identify = false } = {}) {
    const temp = `${path}.tmp-${process.pid}-${++tmpCount}`;
    writing.add(temp);
    try {
      const identity = await io.writeFile(temp, text, { sync: true, identify });
      for (let attempt = 0; ; attempt++) {
        try { await io.rename(temp, path); break; }
        catch (e) { if (attempt >= 5 || !['EPERM', 'EBUSY', 'EACCES'].includes(e?.code)) throw e; await new Promise(r => setTimeout(r, 40 * (attempt + 1))); }   // an antivirus scan holds the file for a moment on Windows
      }
      return identity;
    } catch (e) {
      if (e.code !== 'EEXIST') try { await io.unlink(temp); } catch { /* nothing to remove */ }
      throw e;
    } finally { writing.delete(temp); }
  }

  async function commitDirectory(folder = root) {
    try {
      if (folder !== root) await io.syncDirectory(folder);
      await io.syncDirectory(root);
      if (firstCommit) { await io.syncDirectory(dirname(root)); firstCommit = false; }
    } catch (e) { throw storeFailure(e); }
  }

  async function writeIndex() {
    indexDirty = false;
    const list = [...index.values()].map(entry => ({ ...entry, fileId: identities.get(entry.id) }));
    try { await writeAtomic(join(root, 'index.json'), JSON.stringify({ v: CHAT_FORMAT, savedAt: now().toISOString(), chats: list })); }
    catch { indexDirty = true; /* only a list: it is rebuilt from the files when it does not match */ }
  }

  function remember(id, token) {
    if (!versions.has(id)) versions.set(id, new Set());
    versions.get(id).add(token);
  }

  async function readVersion(id, token) {
    if (!index.has(id) || !versions.get(id)?.has(token)) return null;
    try {
      const data = JSON.parse(await io.readFile(versionFile(id, token), 'utf8'));
      if (data?.v !== CHAT_FORMAT || data.session?.id !== id || !Array.isArray(data.session.messages)) return null;
      return { session: data.session, rev: Number(data.rev) || 0, savedAt: typeof data.savedAt === 'string' ? data.savedAt : '' };
    } catch { return null; }
  }

  async function keepRejected(id, baseRev, body) {
    const token = `rejected-${Date.now()}-${++tmpCount}`;
    await io.mkdir(conflictsDir, { recursive: true, mode: 0o700 });
    await writeAtomic(versionFile(id, token), `{"v":${CHAT_FORMAT},"rev":${baseRev},"savedAt":${JSON.stringify(now().toISOString())},"session":${body}}`);
    remember(id, token);
    await commitDirectory(conflictsDir);
    // Keep old displaced revisions independently. A stale client's retries must never evict those files.
    const tokens = [...versions.get(id)].filter(t => t.startsWith('rejected-')).sort((a, b) => b.localeCompare(a, 'en', { numeric: true }));
    for (const old of tokens.slice(KEEP_CONFLICTS)) {
      try { await io.unlink(versionFile(id, old)); versions.get(id).delete(old); } catch { /* retry at the next conflict */ }
    }
  }

  async function removeDelta(id) {
    try { await io.unlink(deltaFileOf(id)); } catch (e) { if (e?.code !== 'ENOENT') { /* best effort */ } }
  }

  async function readWithDelta(id) {
    const raw = await io.readFile(fileOf(id), 'utf8');
    let deltaRaw = null;
    try { deltaRaw = await io.readFile(deltaFileOf(id), 'utf8'); } catch (e) { if (e?.code !== 'ENOENT') deltaRaw = null; }
    return deltaRaw ? mergeMessageDelta(raw, deltaRaw).text : raw;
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
      return { v: CHAT_FORMAT, chats: all, damaged: [...damaged], newer: [...newer], conflicts: [...versions.keys()].filter(id => index.has(id)) };
    },
    readVersion,
    async listVersions(id) {
      const result = [];
      for (const token of versions.get(id) ?? []) {
        const stored = await readVersion(id, token);
        if (!stored) continue;
        const { session, rev, savedAt } = stored;
        result.push({ token, rev, savedAt, kind: token.startsWith('rev') ? 'previous' : 'rejected',
          title: typeof session.title === 'string' ? session.title.slice(0, 200) : '', messages: session.messages.length });
      }
      return result.sort((a, b) => b.savedAt.localeCompare(a.savedAt));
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
     * A failed directory sync after rename leaves an unconfirmed revision. An identical retry can confirm it without writing it again.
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
        if (damaged.has(id)) throw new ChatStoreError('The saved chat cannot be read. Save this copy separately.', 409, 'chat-conflict');
        if (!current) {
          if (Number(baseRev) > 0 || await exists(marker(id))) throw new ChatStoreError('This conversation was deleted.', 409, 'chat-deleted');
          // A case-insensitive filesystem can alias an ID to a different known chat.
          if (await exists(fileOf(id))) throw conflict();
        }
        if (current && baseRev !== null && Number(baseRev) !== current.rev) {
          // A network error may have lost the receipt for a successful save. A byte-identical retry is safe to acknowledge.
          const previous = await io.readFile(fileOf(id), 'utf8');
          if (previous.endsWith(`"session":${body}}`)) {
            await commitDirectory();
            if (indexDirty && durable) await writeIndex();
            return confirmed(id, session, current.rev, current.bytes);
          }
          try { await keepRejected(id, Number(baseRev) || 0, body); } catch { /* the client keeps its unsaved edit */ }
          throw conflict();
        }
        const text = `{"v":${CHAT_FORMAT},"rev":${rev},"savedAt":${JSON.stringify(now().toISOString())},"session":${body}}`;
        // Even a checkpoint replaces the only good transcript. Sync its bytes
        // before rename, and the folder after rename, before acknowledging it.
        let identity;
        try { identity = await writeAtomic(fileOf(id), text, { identify: true }); } catch (e) { throw storeFailure(e); }
        await removeDelta(id);
        const bytes = bytesOf(text);
        index.set(id, entryOf(id, rev, session, bytes));
        identities.set(id, identity);
        damaged.delete(id);
        indexDirty = true;
        await commitDirectory();
        // Still defer the large, derived index for existing streaming chats (#7435).
        if (durable || !current) await writeIndex();
        return confirmed(id, session, rev, bytes);
      });
    },
    /** Delete a chat (the person deleted it). A chat that is not there is already gone. */
    remove(id, { baseRev = null } = {}) {
      if (!validChatId(id)) return Promise.reject(new ChatStoreError('That is not a chat id.', 400, 'bad-id'));
      if (newer.has(id)) return Promise.reject(new ChatStoreError(NEWER_TEXT, 409, 'newer-format'));
      return queue(async () => {
        const current = index.get(id);
        if (current && baseRev !== null && Number(baseRev) !== current.rev) throw conflict();
        if (!current && !damaged.has(id) && await exists(fileOf(id))) throw conflict();
        if (!await exists(marker(id))) {
          // The marker contains no title, messages or other personal data. A failed unlink leaves the live chat authoritative.
          try {
            await io.mkdir(deletedDir, { recursive: true, mode: 0o700 });
            await writeAtomic(marker(id), '');
          } catch (e) { throw storeFailure(e); }
        }
        // The deletion marker must survive a crash before removing the file.
        await commitDirectory(deletedDir);
        try { await io.unlink(fileOf(id)); } catch (e) { if (e?.code !== 'ENOENT') throw storeFailure(e); }
        await removeDelta(id);
        const had = index.delete(id);
        identities.delete(id);
        damaged.delete(id);
        indexDirty = true;
        await commitDirectory();
        for (const token of versions.get(id) ?? []) {
          try { await io.unlink(versionFile(id, token)); } catch { /* best effort cleanup */ }
        }
        versions.delete(id);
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
        try { await this.save(id, JSON.stringify(session), { baseRev: 0 }); imported.push(id); }
        catch (e) {
          if (e.code === 'chat-deleted' || (e.code === 'chat-conflict' && index.has(id))) { skipped.push(id); continue; }
          failed.push({ id, error: e.message, code: e.code });
          if (e.code === 'disk-full') break;
        }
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
