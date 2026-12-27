/**
 * What a turn made: files (deliverables) and compact activity lines.
 *
 * DeliverableTracker. Takes a quick look at the chat's folder when a turn starts, then reports every file the turn created or changed as a
 * `deliverable` frame: { path (inside the folder), abs, name, type, status, size, lines, added, removed }. A file the agent wrote with its
 * file tools is reported as soon as the tool is done; files made some other way (a script, a build) are found by a sweep when the turn ends.
 *
 * ActivityGroups. Consecutive tool cards between two pieces of assistant text are one group, shown by the page as one compact line the way
 * Claude does ("Ran 2 commands, read a file +225 -0"). The group frame carries the counts per kind, the files and the diff stat, and is
 * sent again as it grows (same id) and closed when text follows.
 */

import { closeSync, constants, openSync, readSync, readdirSync, realpathSync, statSync } from 'node:fs';
import { basename, dirname, extname, isAbsolute, join, relative, resolve, sep } from 'node:path';

const SKIP_DIR = /^(?:\.|node_modules$|__pycache__$|\$)/;
const MAX_FILES = 4000, MAX_TEXT = 200_000, MAX_TOTAL = 24_000_000, BUDGET_MS = 1500;

const TYPES = {
  html: ['html', 'htm'], markdown: ['md', 'markdown'], pdf: ['pdf'], csv: ['csv', 'tsv'],
  image: ['png', 'jpg', 'jpeg', 'gif', 'webp', 'svg', 'bmp', 'ico'],
  code: ['js', 'mjs', 'cjs', 'ts', 'tsx', 'jsx', 'py', 'rs', 'go', 'java', 'c', 'h', 'cpp', 'cs', 'sh', 'ps1', 'bat', 'css', 'json', 'yaml', 'yml', 'toml', 'xml', 'sql', 'rb', 'php', 'swift', 'kt'],
  text: ['txt', 'log', 'ini', 'cfg'],
};
export function fileType(path) {
  const ext = extname(String(path)).slice(1).toLowerCase();
  for (const [type, list] of Object.entries(TYPES)) if (list.includes(ext)) return type;
  return 'other';
}
const isTextual = type => ['html', 'markdown', 'csv', 'code', 'text'].includes(type);

const linesOf = text => (text === '' ? [] : text.replace(/\r\n/g, '\n').replace(/\n$/, '').split('\n'));
/** Lines added and removed between two versions (a count of lines that are in one and not the other; order is not compared). */
export function lineDelta(before, after) {
  const bag = new Map();
  for (const l of before) bag.set(l, (bag.get(l) ?? 0) + 1);
  let added = 0;
  for (const l of after) { const n = bag.get(l) ?? 0; if (n > 0) bag.set(l, n - 1); else added += 1; }
  let removed = 0; for (const n of bag.values()) removed += n;
  return { added, removed };
}

/** A file made or changed this long before the turn started still counts (clock rounding on some file systems). */
const START_SLACK_MS = 2000;
const same = process.platform === 'win32' || process.platform === 'darwin' ? p => p.toLowerCase() : p => p;
/** True when `child` is `parent` or inside it. */
export function isWithin(parent, child) {
  const rel = relative(same(resolve(parent)), same(resolve(child)));
  return rel === '' || (!rel.startsWith('..') && !isAbsolute(rel));
}

// A script has no per-file receipt. During concurrent turns suppress inferred
// changes only within the shared subtree, even after the first turn has ended.
// Explicit writes are reported directly, never used to attribute later rewrites.
function canonical(path) {
  try { return realpathSync.native(path); } catch { return resolve(path); }
}
export class FolderClaims {
  #turns = new Map();
  begin(root, owner) {
    const path = canonical(root);
    const shared = new Set();
    for (const other of this.#turns.values()) {
      const common = isWithin(path, other.path) ? other.path : isWithin(other.path, path) ? path : null;
      if (common) {
        other.shared.add(common);
        shared.add(common);
      }
    }
    this.#turns.set(owner, { path, shared });
  }
  end(root, owner) { this.#turns.delete(owner); }
  overlapped(root, owner, rel = '') {
    const turn = this.#turns.get(owner);
    if (!turn?.shared.size) return false;
    const full = resolve(turn.path, rel);
    for (const shared of turn.shared) if (isWithin(shared, full)) return true;
    return false;
  }
}

export class DeliverableTracker {
  /**
   * `exclude`: folders that are never searched when they lie inside the chat's folder (the app, the engine and its components, AppData,
   * temp). `forbid`: folders the chat's own folder must not be, or be inside (the app, the engine and its components): then nothing is
   * tracked at all. The turn only reports files the turn itself wrote: an explicit file-tool call, or (for scripts) a file whose modified
   * or creation time is after the turn started.
   */
  constructor(root, { now = Date.now, exclude = [], forbid = [], claims = null, owner = null } = {}) {
    this.root = root ? resolve(root) : null;
    this.claims = claims; this.owner = owner;
    this.now = now;
    if (this.root && forbid.filter(Boolean).some(p => isWithin(p, this.root))) this.root = null;
    // only the folders that lie inside the chat's folder matter for the search
    this.exclude = this.root ? [...exclude, ...forbid].filter(Boolean).map(p => resolve(p)).filter(p => p !== this.root && isWithin(this.root, p)) : [];
    this.startedAt = Date.now();
    this.before = new Map();   // compact bytes, split only changed files into lines
    this.bytes = 0;
    this.outputs = new Map();
    this.truncated = false;
  }

  #snapshotting = false;
  /** A folder inside the chat's folder that is never searched. */
  #excluded(full) { return this.exclude.some(p => isWithin(p, full)); }

  #walk(fn) {
    if (!this.root) return;
    const t0 = this.now(); let count = 0;
    const walk = dir => {
      let entries; try { entries = readdirSync(dir, { withFileTypes: true }); } catch { if (this.#snapshotting) this.snapshotTruncated = true; return; }
      for (const e of entries) {
        if (count >= MAX_FILES || this.now() - t0 > BUDGET_MS) { this.truncated = true; if (this.#snapshotting) this.snapshotTruncated = true; return; }
        const full = join(dir, e.name);
        if (e.isDirectory()) { if (!SKIP_DIR.test(e.name) && !this.#excluded(full)) walk(full); }
        else if (e.isFile()) { count += 1; fn(full); }
      }
    };
    walk(this.root);
  }

  #read(full, size, type) {
    if (!isTextual(type) || size > MAX_TEXT || this.bytes + size > MAX_TOTAL) return null;
    let fd;
    try {
      // Never let a concurrently growing log defeat the byte limit.
      fd = openSync(full, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_NONBLOCK ?? 0));
      const buf = Buffer.allocUnsafeSlow(size);
      let offset = 0;
      while (offset < size) {
        const n = readSync(fd, buf, offset, size - offset, offset);
        if (!n) return null;
        offset += n;
      }
      if (buf.subarray(0, 2048).includes(0)) return null;
      this.bytes += size;
      return buf;
    } catch { return null; }
    finally { if (fd !== undefined) closeSync(fd); }
  }

  /** Remember what the folder holds now. */
  snapshot() {
    this.outputs.clear(); this.before.clear(); this.bytes = 0; this.startedAt = Date.now(); this.snapshotTruncated = false; this.#snapshotting = true;
    this.#walk(full => {
      let st; try { st = statSync(full); } catch { return; }
      const rel = relative(this.root, full).split(sep).join('/');
      this.before.set(rel, { size: st.size, mtimeMs: st.mtimeMs, ctimeMs: st.ctimeMs, data: this.#read(full, st.size, fileType(rel)) });
    });
    this.#snapshotting = false;
  }

  /** The deliverable for one path now, compared with the snapshot (and the last report), or null when nothing changed. */
  check(rawPath, { explicit = false } = {}) {
    if (!this.root) return null;
    const full = resolve(this.root, String(rawPath ?? ''));
    const rel = relative(this.root, full).split(sep).join('/');
    if (!rel || rel.startsWith('..') || isAbsolute(rel) || rel.split('/').some(seg => SKIP_DIR.test(seg)) || this.#excluded(dirname(full))) return null;
    if (!explicit && this.claims?.overlapped(this.root, this.owner, rel)) return null;
    let st;
    try {
      st = statSync(full);
      if (!st.isFile()) return null;
      // Directory walks already skip links. Explicit tool arguments can name
      // a symlink or a linked ancestor that the walk never visited.
      if (same(realpathSync.native(full)) !== same(resolve(canonical(this.root), rel))) return null;
    } catch { return null; }
    const old = this.before.get(rel);
    const unchanged = old?.size === st.size && old.mtimeMs === st.mtimeMs && old.ctimeMs === st.ctimeMs;
    if (unchanged && (!explicit || !old.data)) return null;
    const type = fileType(rel);
    this.bytes -= old?.data?.length ?? 0;
    const data = this.#read(full, st.size, type);
    this.before.set(rel, { size: st.size, mtimeMs: st.mtimeMs, ctimeMs: st.ctimeMs, data });
    if (data && old?.data?.equals(data)) return null;
    const lines = data ? linesOf(data.toString('utf8')) : null;
    let added = null, removed = null;
    if (lines && (!old || old.data)) {
      ({ added, removed } = lineDelta(old ? linesOf(old.data.toString('utf8')) : [], lines));
    }
    const file = { type: 'deliverable', path: rel, abs: full, name: basename(rel), kind: type, status: old ? 'changed' : 'created', size: st.size, lines: lines ? lines.length : null, added, removed };
    const prior = this.outputs.get(rel);
    if (prior) this.outputs.delete(rel); // Rewrites move to the end of the replay order.
    this.outputs.set(rel, prior ? { ...file, status: prior.status,
      added: (prior.added ?? 0) + (added ?? 0), removed: (prior.removed ?? 0) + (removed ?? 0) } : file);
    return file;
  }

  // A later tool may remove a temporary output or replace it with a directory
  // or link. Keep historical steps, but never offer the stale file as a result.
  withdrawn() {
    const gone = [];
    if (!this.outputs.size) return gone;
    const root = canonical(this.root);
    for (const [path, { abs }] of this.outputs) {
      try {
        if (same(realpathSync.native(abs)) === same(resolve(root, path)) && statSync(abs).isFile()) continue;
      } catch (e) {
        if (!['ENOENT', 'ENOTDIR', 'ELOOP'].includes(e.code)) continue;
      }
      this.outputs.delete(path);
      gone.push({ type: 'deliverable-removed', path, abs });
    }
    return gone;
  }

  /**
   * Files the tools did not announce (a script wrote them): what was made or changed since the snapshot and not yet reported. A file only
   * counts when its modified or creation time is after the turn started, so a folder the snapshot could not finish (it stops after
   * MAX_FILES files or BUDGET_MS) never turns the rest of the folder into "new files" (the 308 CUDA headers of the QA report).
   */
  sweep() {
    if (!this.root || this.claims?.overlapped(this.root, this.owner)) return [];
    const out = [];
    const since = this.startedAt - START_SLACK_MS;
    this.#walk(full => {
      let st; try { st = statSync(full); } catch { return; }
      // modified during the turn; or created during it (a copy that kept its old modified time), which is only certain when the first look saw the whole folder
      const fresh = st.mtimeMs >= since || (!this.snapshotTruncated && (st.birthtimeMs || 0) >= since);
      if (!fresh) return;
      const rel = relative(this.root, full).split(sep).join('/');
      const prev = this.before.get(rel);
      if (prev?.size === st.size && prev.mtimeMs === st.mtimeMs && prev.ctimeMs === st.ctimeMs) return;
      const d = this.check(rel); if (d) out.push(d);
    });
    return out;
  }
}

const KIND_OF = name => {
  const s = String(name ?? '');
  if (s === 'pwsh' || s === 'bash' || s.startsWith('mcp__strata-commands__') || s.startsWith('mcp__strata-admin__')) return 'command';
  if (s === 'read' || s === 'read_image' || s.startsWith('mcp__strata-instructions__')) return 'read';
  if (s === 'write' || s === 'edit') return 'edit';
  if (s === 'glob' || s === 'grep' || s === 'mcp__strata-memory__workspace_search' || s === 'mcp__strata-memory__memory_recall' || s === 'mcp__strata-memory__memory_search' || s === 'mcp__strata-memory__memory_list') return 'search';
  if (s === 'web_fetch' || s === 'web_search') return 'web';
  if (s.startsWith('mcp__browser__') || s.startsWith('mcp__strata-visual-browser__')) return 'browser';
  if (s === 'subagent') return 'helper';
  return 'other';
};
const NOUN = { command: ['command', 'commands'], read: ['file', 'files'], edit: ['file', 'files'], search: ['search', 'searches'], web: ['web page', 'web pages'], browser: ['browser step', 'browser steps'], helper: ['helper', 'helpers'], other: ['tool', 'tools'] };
const VERB = { command: ['Ran', 'ran'], read: ['Read', 'read'], edit: ['Edited', 'edited'], search: ['Searched', 'searched'], web: ['Looked up', 'looked up'], browser: ['Used the browser for', 'used the browser for'], helper: ['Started', 'started'], other: ['Used', 'used'] };
const ORDER = ['command', 'read', 'edit', 'search', 'web', 'browser', 'helper', 'other'];
const count = (n, [one, many]) => `${n === 1 ? 'a' : n} ${n === 1 ? one : many}`;

/** "Ran 2 commands, read a file +225 -0" */
export function groupLine(counts, added, removed) {
  const parts = ORDER.filter(k => counts[k] > 0).map((k, i) => `${VERB[k][i === 0 ? 0 : 1]} ${count(counts[k], NOUN[k])}`);
  if (counts.failed) parts.push(`${counts.failed} failed`);
  if (!parts.length) return '';
  const text = parts.join(', ');
  return (added || removed) ? `${text} +${added ?? 0} −${removed ?? 0}` : text;
}

export class ActivityGroups {
  constructor({ emit }) { this.emit = emit; this.seq = 0; this.current = null; this.seen = new Set(); }
  #open() { if (!this.current) this.current = { id: `g${++this.seq}`, counts: {}, files: new Map(), added: 0, removed: 0, tools: 0 }; return this.current; }
  #send(closed) {
    const g = this.current; if (!g) return;
    const files = [...g.files.values()];
    this.emit({ type: 'activity-group', id: g.id, closed, counts: { ...g.counts }, files, added: g.added, removed: g.removed, tools: g.tools, line: groupLine(g.counts, g.added, g.removed) });
  }
  /** A tool card frame (every state change). Counted once, when it is done or has failed. */
  card(tool, deliverable = null) {
    if (!tool || !['done', 'error', 'denied'].includes(tool.state)) return;
    if (tool.name === 'todo_write' || tool.name === 'present' || tool.name === 'mcp__strata-memory__memory_remember') return;
    if ((tool.name === 'read' || tool.name === 'read_image') && /[/\\]chat-(?:uploads?|photos?|images?)[/\\]/i.test(String(tool.args?.file_path ?? tool.args?.path ?? ''))) return;
    if (tool.superseded) {
      // Only a successful retry of the same call can supersede an error. Historical groups remain chronological.
      if (this.current?.failures?.delete(tool.id)) {
        if (!--this.current.counts.failed) delete this.current.counts.failed;
        this.#send(false);
      }
      return;
    }
    if (this.seen.has(tool.id)) { if (deliverable) this.#file(deliverable, true); return; }
    this.seen.add(tool.id);
    if (tool.state === 'denied') return;
    const g = this.#open();
    // A failed write is never evidence that a file was edited, even if a different call did succeed.
    const kind = tool.state === 'error' ? 'failed' : KIND_OF(tool.name);
    if (kind === 'failed') (g.failures ??= new Set()).add(tool.id);
    g.counts[kind] = (g.counts[kind] ?? 0) + 1; g.tools += 1;
    if (deliverable) this.#file(deliverable, false);
    this.#send(false);
  }
  #file(d, resend) {
    const g = this.#open(); const prev = g.files.get(d.path);
    if (prev) { g.added += (d.added ?? 0) - (prev.added ?? 0); g.removed += (d.removed ?? 0) - (prev.removed ?? 0); } else { g.added += d.added ?? 0; g.removed += d.removed ?? 0; }
    g.files.set(d.path, { path: d.path, name: d.name, kind: d.kind, status: d.status, added: d.added, removed: d.removed });
    if (resend) this.#send(false);
  }
  /** A file a script made: part of the group it was made in, without counting a tool. */
  // The closing frame publishes all script outputs at once. Sending a growing
  // file array for every entry makes large builds quadratic.
  addFile(d) { this.#file(d, false); }
  /** Assistant text ends the group. */
  text() { if (this.current) { this.#send(true); this.current = null; } }
  end() { this.text(); }
}
