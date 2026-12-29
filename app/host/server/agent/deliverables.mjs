/** What a turn made. DeliverableTracker looks at the chat's folder when a turn starts and reports every file the turn made, changed or deleted: after a file tool at
 *  once, what a script did by a sweep after each command (not in a folder too big for one look) and at the end of the turn.
 *  ActivityGroups makes one line of the tool cards between two pieces of text ("Ran 2 commands, read a file +225 -0"), sent again under its id as it grows. */

import { createHash } from 'node:crypto';
import { closeSync, constants, openSync, readSync, readdirSync, realpathSync, statSync } from 'node:fs';
import { basename, dirname, extname, isAbsolute, join, relative, resolve, sep } from 'node:path';

const SKIP_DIR = /^(?:\.|node_modules$|__pycache__$|\$)/;
const MAX_FILES = 4000, MAX_TEXT = 200_000, MAX_TOTAL = 24_000_000, BUDGET_MS = 1500;

const TYPES = {
  html: ['html', 'htm'], markdown: ['md', 'mdx', 'markdown'], pdf: ['pdf'], csv: ['csv', 'tsv'],
  image: ['png', 'jpg', 'jpeg', 'gif', 'webp', 'svg', 'bmp', 'ico'],
  code: [
    'js', 'mjs', 'cjs', 'ts', 'tsx', 'jsx', 'mts', 'cts', 'py', 'pyi', 'rs', 'go', 'java',
    'c', 'h', 'cc', 'cpp', 'cxx', 'hh', 'hpp', 'hxx', 'cu', 'cuh', 'inl', 'ipp',
    'cs', 'sh', 'bash', 'zsh', 'ps1', 'bat', 'cmd',
    'css', 'scss', 'less', 'sass', 'vue', 'svelte', 'astro',
    'json', 'jsonc', 'jsonl', 'yaml', 'yml', 'toml', 'xml', 'sql', 'graphql', 'gql', 'prisma',
    'rb', 'php', 'swift', 'kt', 'kts', 'dart', 'scala', 'r', 'jl', 'ex', 'exs', 'erl', 'hs', 'clj', 'groovy', 'gradle',
    'cmake', 'metal', 'hlsl', 'glsl', 'wgsl', 'proto', 'zig', 'lua', 'dockerfile', 'makefile', 'mk', 'tf', 'nix',
  ],
  text: ['txt', 'log', 'ini', 'cfg', 'conf', 'env', 'rst'],
};
export function fileType(path) {
  const name = basename(String(path)).toLowerCase();
  if (name === 'dockerfile' || name === 'makefile' || name === 'gnumakefile' || name === 'cmakelists.txt') return 'code';
  const ext = extname(name).slice(1);
  for (const [type, list] of Object.entries(TYPES)) if (list.includes(ext)) return type;
  return 'other';
}
const isTextual = type => ['html', 'markdown', 'csv', 'code', 'text'].includes(type);

const hashOf = data => createHash('sha256').update(data).digest('base64');
const linesOf = text => (text === '' ? [] : text.replace(/\r\n/g, '\n').replace(/\n$/, '').split('\n'));
/** Lines that are in one version and not in the other; their order does not count. */
export function lineDelta(before, after) {
  const bag = new Map();
  for (const l of before) bag.set(l, (bag.get(l) ?? 0) + 1);
  let added = 0;
  for (const l of after) { const n = bag.get(l) ?? 0; if (n > 0) bag.set(l, n - 1); else added += 1; }
  let removed = 0; for (const n of bag.values()) removed += n;
  return { added, removed };
}

/** Some file systems round the time of a file. */
const START_SLACK_MS = 2000;
const same = process.platform === 'win32' || process.platform === 'darwin' ? p => p.toLowerCase() : p => p;
/** True when `child` is `parent` or inside it. */
export function isWithin(parent, child) {
  const rel = relative(same(resolve(parent)), same(resolve(child)));
  return rel === '' || (!rel.startsWith('..') && !isAbsolute(rel));
}

// A script has no receipt for each file. While two turns work in the same folder, what a sweep finds there belongs to nobody, also after one of them has ended.
// What a file tool wrote is reported directly.
function canonical(path) {
  try { return realpathSync.native(path); } catch { return resolve(path); }
}
export class FolderClaims {
  #turns = new Map();
  begin(root, owner, rebase = null) {
    const path = canonical(root);
    const shared = new Set();
    for (const other of this.#turns.values()) {
      const common = isWithin(path, other.path) ? other.path : isWithin(other.path, path) ? path : null;
      if (common) {
        other.shared.add(common);
        shared.add(common);
      }
    }
    this.#turns.set(owner, { path, shared, rebase });
  }
  end(root, owner) {
    this.#turns.delete(owner);
    // Alone again: a new baseline. What changed until now stays unassigned.
    for (const [who, turn] of this.#turns) {
      if (!turn.shared.size || !turn.rebase || this.busy(turn.path, who)) continue;
      try { turn.rebase(rel => [...turn.shared].some(p => isWithin(p, resolve(turn.path, rel)))); turn.shared.clear(); } catch { /* the old baseline and the claim stay */ }
    }
  }
  /** A turn of another chat works in this folder, inside it or around it. */
  busy(root, owner) {
    const path = canonical(root);
    return [...this.#turns].some(([who, o]) => who !== owner && (isWithin(path, o.path) || isWithin(o.path, path)));
  }
  overlapped(root, owner, rel = '') {
    const turn = this.#turns.get(owner);
    if (!turn?.shared.size) return false;
    const full = resolve(turn.path, rel);
    for (const shared of turn.shared) if (isWithin(shared, full)) return true;
    return false;
  }
}

const unchanged = (old, st) => old?.size === st.size && old.mtimeMs === st.mtimeMs && old.ctimeMs === st.ctimeMs;

export class DeliverableTracker {
  /** `exclude`: folders that are never searched (the app, the engine and its components, AppData, temp).
   *  `forbid`: when the chat's own folder is one of these or lies in one, nothing is tracked. */
  constructor(root, { now = Date.now, exclude = [], forbid = [], claims = null, owner = null } = {}) {
    this.root = root ? resolve(root) : null;
    this.claims = claims; this.owner = owner;
    this.now = now;
    if (this.root && forbid.filter(Boolean).some(p => isWithin(p, this.root))) this.root = null;
    this.exclude = this.root ? [...exclude, ...forbid].filter(Boolean).map(p => resolve(p)).filter(p => p !== this.root && isWithin(this.root, p)) : [];
    this.startedAt = Date.now();
    this.before = new Map();   // bytes; split into lines only when a file changed
    this.bytes = 0;
    this.outputs = new Map();
    this.first = new Map();    // path -> hash of the text before this turn's first change
    this.presented = new Set();
    this.runs = null;          // when tools worked: [from, to]. null: nobody said, so every change counts
    this.truncated = false;
  }

  #snapshotting = false;
  #excluded(full) { return this.exclude.some(p => isWithin(p, full)); }

  #rel(full) { return relative(this.root, full).split(sep).join('/'); }
  #known(rel, full, st) { const data = this.#read(full, st.size, fileType(rel)); this.before.set(rel, { size: st.size, mtimeMs: st.mtimeMs, ctimeMs: st.ctimeMs, data }); return data; }

  #walk(fn, maxFiles = Infinity) {
    if (!this.root) return;
    const t0 = this.now(); let count = 0;
    const outOfBudget = () => {
      if (count < maxFiles && this.now() - t0 <= BUDGET_MS) return false;
      this.truncated = true;
      if (this.#snapshotting) this.snapshotTruncated = true;
      return true;
    };
    const walk = dir => {
      let entries; try { entries = readdirSync(dir, { withFileTypes: true }); } catch { if (this.#snapshotting) this.snapshotTruncated = true; return; }
      // Check files here before a large subtree can exhaust the shared budget (#11915).
      const folders = [];
      for (const e of entries) {
        if (outOfBudget()) return;
        const full = join(dir, e.name);
        if (e.isDirectory()) { if (!SKIP_DIR.test(e.name) && !this.#excluded(full)) folders.push(full); }
        else if (e.isFile()) { count += 1; fn(full); }
      }
      for (const folder of folders) {
        if (outOfBudget()) return;
        walk(folder);
      }
    };
    walk(this.root);
  }

  #read(full, size, type) {
    if (!isTextual(type) || size > MAX_TEXT || this.bytes + size > MAX_TOTAL) return null;
    let fd;
    try {
      // A log that grows meanwhile does not pass the limit.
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

  /** A tool worked from `from` until now. With these times a sweep leaves out what the person saved in between. */
  ran(from = this.startedAt) { (this.runs ??= []).push([from, Date.now()]); }

  /** What the folder holds now, or go on from the tracker of a turn whose background command worked on after its end. */
  snapshot(earlier = null) {
    for (const rel of this.outputs.keys()) if (!this.presented.has(rel)) this.outputs.delete(rel);   // shown before the first change: stays
    this.first.clear(); this.runs = null;
    if (earlier) {
      for (const key of ['before', 'bytes', 'startedAt', 'snapshotTruncated']) this[key] = earlier[key];
      for (const [rel, { status }] of earlier.outputs) if (status === 'deleted') this.#forget(rel);   // it was named
      return;
    }
    this.before.clear(); this.bytes = 0; this.startedAt = Date.now(); this.snapshotTruncated = false; this.#snapshotting = true;
    this.#walk(full => {
      let st; try { st = statSync(full); } catch { return; }
      this.#known(this.#rel(full), full, st);
    }, MAX_FILES);
    this.#snapshotting = false;
  }

  /** What another tracker reported is known here too, also when its folder lies inside this one or around it. */
  learn(other) {
    if (!this.root) return;
    for (const [path, { abs, status }] of other.outputs) {
      const now = other.before.get(path), rel = this.#rel(abs);
      if (!now || !isWithin(this.root, abs) || dirname(rel).split('/').some(seg => seg !== '.' && SKIP_DIR.test(seg)) || this.#excluded(dirname(abs))) continue;
      this.#forget(rel);
      if (status !== 'deleted') { this.before.set(rel, now); this.bytes += now.data?.length ?? 0; }
    }
  }

  #forget(rel) { this.bytes -= this.before.get(rel)?.data?.length ?? 0; this.before.delete(rel); }

  #gone(rel) {
    try { statSync(join(this.root, rel)); return false; } catch (e) { return e.code === 'ENOENT' || e.code === 'ENOTDIR'; }
  }

  /** The path as the disk spells it (a.md for A.MD), or null for a link or a file behind one. */
  #real(rel, full) {
    const root = canonical(this.root), real = realpathSync.native(full);
    return same(real) === same(resolve(root, rel)) ? relative(root, real).split(sep).join('/') : null;
  }

  /** Take what the shared part of the folder holds now as known. */
  rebase(inShared) {
    for (const rel of [...this.before.keys()]) if (inShared(rel) && this.#gone(rel)) this.#forget(rel);
    this.#walk(full => {
      const rel = this.#rel(full);
      if (!inShared(rel)) return;
      let st; try { st = statSync(full); } catch { return; }
      const old = this.before.get(rel);
      if (unchanged(old, st)) return;
      this.bytes -= old?.data?.length ?? 0;
      this.#known(rel, full, st);
    });
  }

  /** One path against the snapshot and the last report, or null when nothing changed. */
  check(rawPath, { explicit = false } = {}) {
    if (!this.root) return null;
    let full = resolve(this.root, String(rawPath ?? ''));
    let rel = this.#rel(full);
    if (!rel || rel.startsWith('..') || isAbsolute(rel) || rel.split('/').slice(0, explicit ? -1 : undefined).some(seg => SKIP_DIR.test(seg)) || this.#excluded(dirname(full))) return null;
    if (!explicit && this.claims?.overlapped(this.root, this.owner, rel)) return null;
    let st;
    try {
      st = statSync(full);
      if (!st.isFile()) return null;
      // A tool's argument can name a link, which the walk never visits.
      rel = this.#real(rel, full);
      if (!rel) return null;
      full = join(this.root, rel);
    } catch { return null; }
    const old = this.before.get(rel);
    if (unchanged(old, st) && (!explicit || !old.data)) return null;
    const type = fileType(rel);
    this.bytes -= old?.data?.length ?? 0;
    const data = this.#known(rel, full, st);
    if (data && old?.data?.equals(data)) return null;
    if (old?.data && !this.first.has(rel)) this.first.set(rel, hashOf(old.data));
    if (!explicit && data && this.first.get(rel) === hashOf(data)) return null;
    const lines = data ? linesOf(data.toString('utf8')) : null;
    let added = null, removed = null;
    // The snapshot stopped early and did not see every file: the birth time tells an old one from a new one.
    const unseen = !old && this.snapshotTruncated && st.birthtimeMs > 0 && st.birthtimeMs < this.startedAt - START_SLACK_MS;
    if (lines && !unseen && (!old || old.data)) {
      ({ added, removed } = lineDelta(old ? linesOf(old.data.toString('utf8')) : [], lines));
    }
    const file = { type: 'deliverable', path: rel, abs: full, name: basename(rel), kind: type, status: old || unseen ? 'changed' : 'created', size: st.size, lines: lines ? lines.length : null, added, removed };
    let prior = this.outputs.get(rel);
    if (prior) this.outputs.delete(rel); // the newest last
    if (prior?.status === 'deleted') prior = null;   // made again: a change of the old file
    this.outputs.set(rel, prior ? { ...file, status: prior.status,
      added: (prior.added ?? 0) + (added ?? 0), removed: (prior.removed ?? 0) + (removed ?? 0) } : file);
    return file;
  }

  /** A file the assistant shows without having changed it (the present tool). */
  shown(rawPath) {
    if (!this.root) return null;
    let full = resolve(this.root, String(rawPath ?? '')), rel = this.#rel(full);
    if (!rel || rel.startsWith('..') || isAbsolute(rel) || this.#excluded(dirname(full))) return null;
    try {
      const st = statSync(full);
      rel = this.#real(rel, full);
      if (!st.isFile() || !rel) return null;
      full = join(this.root, rel);
      const file = { type: 'deliverable', path: rel, abs: full, name: basename(rel), kind: fileType(rel), status: this.outputs.get(rel)?.status ?? 'changed', size: st.size, lines: null, added: 0, removed: 0 };
      if (!this.outputs.has(rel)) this.outputs.set(rel, file);
      this.presented.add(rel);
      return file;
    } catch { return null; }
  }

  #restored(rel, abs) {
    if (!this.first.has(rel) || this.presented.has(rel) || this.outputs.get(rel).status !== 'changed') return false;
    const size = statSync(abs).size, data = this.#read(abs, size, fileType(rel));
    if (data) this.bytes -= size;
    return !!data && this.first.get(rel) === hashOf(data);
  }

  // A result that a later tool deleted, or replaced by a folder or a link, is not offered any more.
  withdrawn() {
    const gone = [];
    if (!this.outputs.size) return gone;
    const root = canonical(this.root);
    for (const [path, { abs, status }] of this.outputs) {
      try {
        if (status !== 'deleted' && same(realpathSync.native(abs)) === same(resolve(root, path)) && statSync(abs).isFile() && !this.#restored(path, abs)) continue;
        if (status === 'deleted' && this.#gone(path)) continue;
      } catch (e) {
        if (!['ENOENT', 'ENOTDIR', 'ELOOP'].includes(e.code)) continue;
      }
      this.outputs.delete(path);
      if (status === 'created') this.#forget(path);   // it was never there before the turn: no deleted file either
      gone.push({ type: 'deliverable-removed', path, abs });
    }
    return gone;
  }

  /** What no tool announced. A file counts only when its times lie after the start of the turn, so that a folder too big for the snapshot does not turn into new files.
   *  With the times of the tools (ran) an old file counts only when one worked at that moment. A new file counts from the first command on: that can leave a program running. */
  sweep() {
    if (!this.root || this.claims?.overlapped(this.root, this.owner)) return [];
    const out = [];
    const since = this.startedAt - START_SLACK_MS;
    const worked = (times, later = false) => !this.runs || times.some(t => this.runs.some(([from, to]) => t >= from - START_SLACK_MS && (later || t <= to + 50)));
    const seen = new Set();
    this.#walk(full => {
      const rel = this.#rel(full);
      seen.add(rel);
      let st; try { st = statSync(full); } catch { return; }
      // Changed in the turn; made in it (a copy keeps its old time of change), sure only when the snapshot saw everything; or not there before at all (moved here).
      const prev = this.before.get(rel), added = !prev && !this.snapshotTruncated;
      if (!(added || st.mtimeMs >= since || (!this.snapshotTruncated && (st.birthtimeMs || 0) >= since))) return;
      if (unchanged(prev, st)) return;
      const times = [st.mtimeMs, st.ctimeMs, ...(prev ? [] : [st.birthtimeMs]), ...(added ? this.#foldersOf(rel).map(f => f.ctimeMs) : [])];
      if (!worked(times, added)) return;
      const d = this.check(rel); if (d) out.push(d);
    });
    for (const [rel, old] of this.before) {
      if (seen.has(rel) || this.outputs.get(rel)?.status === 'deleted' || this.claims?.overlapped(this.root, this.owner, rel) || !this.#gone(rel)) continue;
      if (!worked([this.#goneAt(rel, old)])) continue;
      const file = { type: 'deliverable', path: rel, abs: join(this.root, rel), name: basename(rel), kind: fileType(rel), status: 'deleted', size: old.size, lines: null, added: 0, removed: 0 };
      this.outputs.set(rel, file); out.push(file);
    }
    return out;
  }

  /** A deleted file has no times. The folder that held it changed last when it went; the first look counts. */
  #goneAt(rel, old) { return old.goneAt ??= this.#foldersOf(rel, true)[0]?.mtimeMs ?? 0; }
  /** Before a command that waited for a yes: its own work changes the times of the folders. */
  noteGone() { for (const [rel, old] of this.before) if (this.#gone(rel)) this.#goneAt(rel, old); }

  /** The folders between a file and the chat's folder that are there, the nearest first; `top`: that folder too. */
  #foldersOf(rel, top = false) {
    const found = [];
    for (let dir = dirname(rel); ; dir = dirname(dir)) {
      if (dir === '.' && !top) return found;
      try { found.push(statSync(join(this.root, dir))); } catch { /* it is gone as well */ }
      if (dir === '.') return found;
    }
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

export function groupLine(counts, added, removed) {
  const parts = ORDER.filter(k => counts[k] > 0).map((k, i) => `${VERB[k][i === 0 ? 0 : 1]} ${count(counts[k], NOUN[k])}`);
  if (counts.failed) parts.push(`${counts.failed} failed`);
  if (!parts.length) return '';
  const text = parts.join(', ');
  return (added || removed) ? `${text} +${added ?? 0} −${removed ?? 0}` : text;
}

export class ActivityGroups {
  constructor({ emit, root = '' }) { this.emit = emit; this.root = root ?? ''; this.seq = 0; this.current = null; this.seen = new Set(); }
  #open() { if (!this.current) this.current = { id: `g${++this.seq}`, counts: {}, counted: new Set(), files: new Map(), added: 0, removed: 0, tools: 0 }; return this.current; }
  #send(closed) {
    const g = this.current; if (!g) return;
    const files = [...g.files.values()];
    this.emit({ type: 'activity-group', id: g.id, closed, counts: { ...g.counts }, files, added: g.added, removed: g.removed, tools: g.tools, line: groupLine(g.counts, g.added, g.removed) });
  }
  /** Counted once, when it is done or has failed. */
  card(tool, deliverable = null) {
    if (!tool || !['done', 'error', 'denied'].includes(tool.state)) return;
    if (tool.name === 'todo_write' || tool.name === 'present' || tool.name === 'mcp__strata-memory__memory_remember') return;
    if ((tool.name === 'read' || tool.name === 'read_image') && /[/\\]chat-(?:uploads?|photos?|images?)[/\\]/i.test(String(tool.args?.file_path ?? tool.args?.path ?? ''))) return;
    if (tool.superseded) {
      if (this.current?.failures?.delete(tool.id)) {
        if (!--this.current.counts.failed) delete this.current.counts.failed;
        this.#send(false);
      }
      return;
    }
    if (this.seen.has(tool.id)) { if (deliverable) this.#file(deliverable, true); return; }
    this.seen.add(tool.id);
    if (tool.state === 'denied' || /(?:^Error|\nDetails): tool call aborted/.test(tool.result)) return;   // refused or stopped: neither done nor failed
    const g = this.#open();
    // A failed write edited nothing.
    const kind = tool.state === 'error' ? 'failed' : KIND_OF(tool.name);
    if (kind === 'failed') (g.failures ??= new Set()).add(tool.id);
    // "Edited 2 files" counts files, not edits.
    const path = ['read', 'edit'].includes(kind) && (tool.args?.file_path ?? tool.args?.path ?? deliverable?.path), key = path && kind + ' ' + same(resolve(this.root, String(path)));
    if (!key || !g.counted.has(key)) g.counts[kind] = (g.counts[kind] ?? 0) + 1;
    if (key) g.counted.add(key);
    g.tools += 1;
    if (deliverable) this.#file(deliverable, false);
    this.#send(false);
  }
  #file(d, resend) {
    const g = this.#open(); const prev = g.files.get(d.path);
    // A report holds the lines since the one before it.
    g.added += d.added ?? 0; g.removed += d.removed ?? 0;
    const sum = (a, b) => (a == null && b == null ? null : (a ?? 0) + (b ?? 0));
    g.files.set(d.path, { path: d.path, name: d.name, kind: d.kind, status: prev?.status ?? d.status, added: sum(prev?.added, d.added), removed: sum(prev?.removed, d.removed) });
    if (resend) this.#send(false);
  }
  /** A file a script made belongs to the group of that moment. */
  // Not sent now: the closing frame has them all. A growing list for every file of a big build is quadratic.
  addFile(d) { if (d.status !== 'deleted') this.#file(d, false); }   // a line of files to open
  text() { if (this.current) { this.#send(true); this.current = null; } }
  end() { this.text(); }
}
