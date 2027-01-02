/**
 * Strata Cognitive Memory Store (Tier 2 Episodic & Procedural Memory).
 *
 * Backed by Node's built-in `node:sqlite` (WAL + FTS5 BM25) with 256-dim L2-normalized Int8
 * semantic feature-hashed embeddings, Reciprocal Rank Fusion (RRF), file-citation staleness
 * verification, deduplication, and explicitly approved workspace rules.
 */
import { createHash, randomUUID } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, statSync } from 'node:fs';
import { isAbsolute, join, resolve } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { isDamaged, setAsideRows } from './agent/request-receipts.mjs';
import { untilWritable } from './atomic-file.mjs';

const VECTOR_DIM = 256;
const RRF_K = 60;
const MAX_MEMORIES_PER_SCOPE = 500;
/** Of one rule in the first message of a chat, so that the others have room: its share, but never less than the first number. */
const ENTRY = [240, 900];
const TITLE_LIMIT = 160;
// Old 'auto' and 'tool' rows predate consent. Keep them available for local review
// only. They must never compete for model recall, even through lexical search.
const confirmed = row => row.source === 'user' || row.source === 'approved-tool';
const VALID_SCOPES = new Set(['workspace', 'global']);
const VALID_KINDS = new Set(['convention', 'architecture', 'decision', 'bugfix', 'preference', 'fact']);

/** Domain concept groups so semantic paraphrases map onto shared latent dimensions alongside n-grams. */
const SYNONYM_CONCEPTS = [
  ['error', 'err', 'exception', 'failure', 'fault', 'code', 'prefix'],
  ['convention', 'rule', 'standard', 'style', 'naming', 'policy', 'must', 'always'],
  ['cache', 'lru', 'ttl', 'expire', 'expiry', 'evict', 'eviction', 'stale'],
  ['test', 'spec', 'verify', 'check', 'assert', 'fuzz', 'invariant', 'pytest'],
  ['auth', 'token', 'key', 'secret', 'bearer', 'permission', 'credential'],
  ['memory', 'remember', 'recall', 'persist', 'session', 'history', 'context'],
  ['review', 'audit', 'inspect', 'bug', 'defect', 'leak', 'boundary'],
  ['build', 'compile', 'bundle', 'package', 'deploy', 'release'],
  ['database', 'sqlite', 'sql', 'query', 'index', 'schema', 'table'],
  ['ui', 'sidebar', 'modal', 'button', 'header', 'theme', 'dark', 'light', 'css'],
];

const CONCEPT_LOOKUP = new Map();
SYNONYM_CONCEPTS.forEach((group, idx) => {
  for (const word of group) CONCEPT_LOOKUP.set(word, `concept:${idx}`);
});

export function normalizeWorkspaceKey(workspacePath) {
  if (typeof workspacePath !== 'string' || !workspacePath) return '';
  // POSIX treats backslashes and trailing spaces as literal filename bytes.
  const path = resolve(workspacePath);
  return process.platform === 'win32' ? path.replace(/\\/g, '/').toLowerCase() : path;
}

// Older stores used a lossy index key. It is a lookup hint only. Check the
// stored path as well, even for replacement, capacity and bulk removal.
const sameWorkspace = 'workspace_key IN (?, ?) AND workspace_path_key(workspace_path) = ?';
function workspaceKeys(key) {
  const legacy = key.trim().replace(/\\/g, '/').replace(/\/+$/, '');
  return [key, legacy, key];
}

function tokenize(text) {
  return String(text ?? '')
    .toLowerCase()
    .match(/[\p{L}\p{N}_]{2,}/gu) ?? [];
}

function lightStem(word) {
  if (word.length <= 4) return word;
  return word
    .replace(/(?:ing|tion|sion|ment|ness|able|ible)$/u, '')
    .replace(/(?:ies)$/u, 'y')
    .replace(/(?:es|ed|s)$/u, '');
}

function hashFeature(feature, seed = 0) {
  let h = (0x811c9dc5 ^ seed) >>> 0;
  for (let i = 0; i < feature.length; i++) {
    h ^= feature.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h;
}

/**
 * Deterministic 256-dim L2-normalized Int8 semantic embedding combining words, stems,
 * word bigrams, character 4-grams (for identifiers like `ERR_STRATA_KV_` / `ttl_lru`),
 * and domain concept clusters.
 */
export function embedTextInt8(text) {
  const accum = new Float32Array(VECTOR_DIM);
  const words = tokenize(text);
  const add = (feat, weight) => {
    const h1 = hashFeature(feat, 17);
    const h2 = hashFeature(feat, 131);
    const idx = h1 % VECTOR_DIM;
    const sign = (h2 & 1) === 0 ? 1 : -1;
    accum[idx] += sign * weight;
  };

  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    add(`w:${w}`, 2.0);
    const stem = lightStem(w);
    if (stem !== w) add(`s:${stem}`, 1.4);
    const concept = CONCEPT_LOOKUP.get(w) ?? CONCEPT_LOOKUP.get(stem);
    if (concept) add(concept, 1.8);
    if (i + 1 < words.length) add(`bi:${stem}_${lightStem(words[i + 1])}`, 1.2);
    if (w.length >= 4) {
      for (let j = 0; j <= Math.min(w.length - 4, 20); j++) {
        add(`g:${w.slice(j, j + 4)}`, 0.55);
      }
    }
  }

  let normSq = 0;
  for (let i = 0; i < VECTOR_DIM; i++) normSq += accum[i] * accum[i];
  const out = new Int8Array(VECTOR_DIM);
  if (normSq <= 1e-9) return out;
  const invNorm = 127 / Math.sqrt(normSq);
  for (let i = 0; i < VECTOR_DIM; i++) {
    out[i] = Math.max(-127, Math.min(127, Math.round(accum[i] * invNorm)));
  }
  return out;
}

export function cosineInt8(a, b) {
  if (!a || !b || a.length !== VECTOR_DIM || b.length !== VECTOR_DIM) return 0;
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < VECTOR_DIM; i++) {
    const va = a[i], vb = b[i];
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  if (na === 0 || nb === 0) return 0;
  return dot / Math.sqrt(na * nb);
}

function toFtsQuery(query) {
  const terms = [...new Set(tokenize(query).filter(t => t.length >= 2))].slice(0, 16);
  if (!terms.length) return '';
  return terms.map(t => `"${t}"*`).join(' OR ');
}

function snapshotFileCitation(filePath, workspacePath) {
  const raw = String(filePath ?? '').trim();
  if (!raw) return null;
  const full = isAbsolute(raw) ? raw : workspacePath ? resolve(workspacePath, raw) : null;
  if (!full || !existsSync(full)) return { path: raw, mtimeMs: null, size: null, hash: null };
  try {
    const st = statSync(full);
    if (!st.isFile()) return { path: raw, mtimeMs: null, size: null, hash: null };
    const hash = st.size <= 262144
      ? createHash('sha256').update(readFileSync(full)).digest('hex').slice(0, 16)
      : null;
    return { path: raw, mtimeMs: Math.round(st.mtimeMs), size: st.size, hash };
  } catch {
    return { path: raw, mtimeMs: null, size: null, hash: null };
  }
}

function verifyCitations(citedFiles, workspacePath) {
  if (!Array.isArray(citedFiles) || !citedFiles.length) return { stale: false, staleFiles: [] };
  const staleFiles = [];
  for (const cite of citedFiles) {
    if (!cite?.path) continue;
    const full = isAbsolute(cite.path) ? cite.path : workspacePath ? resolve(workspacePath, cite.path) : null;
    if (!full) continue;
    try {
      if (!existsSync(full)) {
        if (cite.mtimeMs !== null) staleFiles.push(`${cite.path} (deleted)`);
        continue;
      }
      const st = statSync(full);
      if (!st.isFile()) continue;
      if (cite.hash && st.size <= 262144) {
        const nowHash = createHash('sha256').update(readFileSync(full)).digest('hex').slice(0, 16);
        if (nowHash !== cite.hash) staleFiles.push(`${cite.path} (modified)`);
      } else if (cite.size !== null && st.size !== cite.size) {
        staleFiles.push(`${cite.path} (modified)`);
      }
    } catch { /* ignore unreadable path */ }
  }
  return { stale: staleFiles.length > 0, staleFiles };
}

/**
 * Renders a cognitive-memory store result (remember()) into the tool text the model receives:
 * action, memory identity, and one line per truncated field. Facts only — behavioral
 * guidance lives in AGENTS.md, not in this message.
 */
export function memoryToolResult(out) {
  const truncationNotice = (out.discarded || []).map(t =>
    `Memory ${t.field} exceeded char limit (${t.limit}), ${t.dropped} chars dropped.`).join('\n');
  return { text: `${out.action === 'updated' ? 'Updated' : 'Saved'} memory [${out.memory.id}] (${out.memory.kind}, ${out.memory.scope}): ${out.memory.title}${truncationNotice ? `\n${truncationNotice}` : ''}` };
}

export function createCognitiveMemoryStore({ dataDir }) {
  const memoryDir = join(dataDir, 'memory');
  const dbPath = join(memoryDir, 'cognitive.db');
  let db = null;
  let stmts = null;

  const ensureDb = () => stmts ?? open();
  /** Damaged notes, or a damaged search table beside whole ones, would refuse every note for ever: the notes that can still be read go into a new file. */
  const mending = work => (...args) => {
    try { return work(...args); } catch (e) { if (!stmts) close(); if (!isDamaged(e) && !/^invalid fts5/.test(e.message)) throw e; }
    close();
    const rows = setAsideRows(dbPath, 'memories'), { stmtInsertFts } = open();
    for (const row of rows) try {
      db.prepare(`INSERT INTO memories(${Object.keys(row)}) VALUES (${Object.keys(row).map(() => '?')})`).run(...Object.values(row));
      stmtInsertFts.run(row.id, row.title, row.content, JSON.parse(row.tags_json).join(' '), row.kind);
    } catch { /* a damaged row */ }
    return work(...args);
  };

  function open() {
    mkdirSync(memoryDir, { recursive: true });
    untilWritable(dbPath);
    db = new DatabaseSync(dbPath);
    db.function('workspace_path_key', normalizeWorkspaceKey);
    const existed = Boolean(db.prepare("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'memories'").get());
    const schemaVersion = Number(db.prepare('PRAGMA user_version').get()?.user_version ?? 0);
    db.exec(`
      PRAGMA journal_mode = WAL;
      PRAGMA synchronous = NORMAL;
      CREATE TABLE IF NOT EXISTS memories (
        id TEXT PRIMARY KEY,
        scope TEXT NOT NULL,
        workspace_key TEXT NOT NULL,
        workspace_path TEXT NOT NULL,
        kind TEXT NOT NULL,
        title TEXT NOT NULL,
        content TEXT NOT NULL,
        tags_json TEXT NOT NULL DEFAULT '[]',
        citations_json TEXT NOT NULL DEFAULT '[]',
        source TEXT NOT NULL DEFAULT 'tool',
        embedding BLOB NOT NULL,
        use_count INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
      );
      CREATE INDEX IF NOT EXISTS idx_memories_scope_ws ON memories(scope, workspace_key);
      CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
        id UNINDEXED,
        title,
        content,
        tags,
        kind
      );
    `);
    // One-time upgrade migration (#12350, #12749): databases created before schema v1 stored
    // assistant-saved rules with source = 'tool' or 'auto'. Promote those pre-upgrade rows to
    // 'approved-tool' so existing user rules remain visible after upgrading, while brand-new
    // schema v1 databases still treat manually unconfirmed rows as review-only.
    if (schemaVersion < 1) {
      if (existed) {
        db.exec("UPDATE memories SET source = 'approved-tool' WHERE source IN ('tool', 'auto')");
      }
      db.exec('PRAGMA user_version = 1');
    }
    stmts = {
      stmtInsert: db.prepare(`
        INSERT INTO memories (id, scope, workspace_key, workspace_path, kind, title, content, tags_json, citations_json, source, embedding, use_count, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
      `),
      stmtUpdate: db.prepare(`
        UPDATE memories
        SET kind = ?, title = ?, content = ?, tags_json = ?, citations_json = ?, source = ?, embedding = ?, updated_at = ?
        WHERE id = ?
      `),
      stmtDelete: db.prepare(`DELETE FROM memories WHERE id = ?`),
      stmtDeleteFts: db.prepare(`DELETE FROM memories_fts WHERE id = ?`),
      stmtInsertFts: db.prepare(`INSERT INTO memories_fts (id, title, content, tags, kind) VALUES (?, ?, ?, ?, ?)`),
      stmtById: db.prepare(`SELECT * FROM memories WHERE id = ?`),
      stmtCandidates: db.prepare(`
        SELECT * FROM memories
        WHERE (scope = 'global' AND workspace_key = '' AND workspace_path = '')
           OR (scope = 'workspace' AND workspace_path <> '' AND ${sameWorkspace})
        ORDER BY updated_at DESC
      `),
      stmtBumpUse: db.prepare(`UPDATE memories SET use_count = use_count + 1 WHERE id = ?`),
      stmtScopeRows: db.prepare(`
        SELECT id, updated_at FROM memories WHERE scope = ? AND ${sameWorkspace}
      `),
    };
    return stmts;
  }

  const hasDb = () => Boolean(db) || existsSync(dbPath);

  function hydrateRow(row, workspacePath = null) {
    if (!row) return null;
    let tags = [], citedFiles = [];
    try { tags = JSON.parse(row.tags_json); } catch { tags = []; }
    try { citedFiles = JSON.parse(row.citations_json); } catch { citedFiles = []; }
    const check = verifyCitations(citedFiles, workspacePath || row.workspace_path);
    return {
      id: row.id,
      scope: row.scope,
      workspacePath: row.workspace_path || null,
      kind: row.kind,
      title: row.title,
      content: row.content,
      tags,
      citedFiles: citedFiles.map(c => c.path),
      stale: check.stale,
      staleFiles: check.staleFiles,
      source: row.source,
      confirmed: confirmed(row),
      useCount: row.use_count,
      createdAt: row.created_at,
      updatedAt: row.updated_at,
    };
  }

  function write(action) {
    ensureDb();
    db.exec('BEGIN IMMEDIATE');
    try {
      const result = action();
      db.exec('COMMIT');
      return result;
    } catch (error) {
      try { db.exec('ROLLBACK'); } catch { /* SQLite has ended it already, as it does for a damaged file: the first error counts */ }
      throw error;
    }
  }

  function remember(options) {
    if (!confirmed(options)) throw new Error('Review and approve this rule before saving it.');
    return write(() => save(options));
  }

  function save({
    title, content, kind = 'fact', scope = 'workspace', workspacePath = '',
    tags = [], citedFiles = [], source, replaceId, expectedUpdate,
  }) {
    const cleanContent = String(content ?? '').trim();
    if (!cleanContent || cleanContent.length > 4000) throw new Error('Use 1 to 4,000 characters for this rule.');
    const { stmtScopeRows, stmtUpdate, stmtDeleteFts, stmtInsertFts, stmtById, stmtInsert } = ensureDb();
    const rawTitle = String(title ?? cleanContent.split(/\r?\n/)[0] ?? 'Note').trim();
    const cleanTitle = rawTitle.slice(0, TITLE_LIMIT) || 'Note';
    const discarded = title != null && rawTitle.length > TITLE_LIMIT ? [{ field: 'title', limit: TITLE_LIMIT, dropped: rawTitle.length - TITLE_LIMIT }] : [];
    const wsKey = scope === 'workspace' ? normalizeWorkspaceKey(workspacePath) : '';
    if (!VALID_SCOPES.has(scope) || (scope === 'workspace' && !wsKey) || (scope === 'global' && source !== 'user'))
      throw new Error('Choose a valid scope for this rule.');
    const normKind = VALID_KINDS.has(kind) ? kind : 'fact';
    const cleanTags = Array.isArray(tags) ? [...new Set(tags.map(t => String(t ?? '').trim().slice(0, 48)).filter(Boolean))].slice(0, 12) : [];
    const citations = Array.isArray(citedFiles)
      ? citedFiles.map(f => snapshotFileCitation(typeof f === 'string' ? f : f?.path, workspacePath)).filter(Boolean).slice(0, 12)
      : [];

    const combinedText = `${cleanTitle}\n${cleanContent}\n${cleanTags.join(' ')}`;
    const vec = embedTextInt8(combinedText);
    const vecBuf = Buffer.from(vec.buffer, vec.byteOffset, vec.byteLength);
    // Never let a similar rule, a matching title or an unreviewed candidate
    // change an existing note. Updates target the exact version the person saw.
    const existing = stmtScopeRows.all(scope, ...workspaceKeys(wsKey));
    if (replaceId) {
      const prior = existing.find(row => row.id === replaceId);
      if (!prior || prior.updated_at !== expectedUpdate || source !== 'user')
        throw new Error('This rule changed. Reopen the workspace rules and review it again.');
      const now = new Date(Math.max(Date.now(), Date.parse(prior.updated_at) + 1)).toISOString();
      stmtUpdate.run(normKind, cleanTitle, cleanContent, JSON.stringify(cleanTags), JSON.stringify(citations), source, vecBuf, now, prior.id);
      stmtDeleteFts.run(prior.id);
      stmtInsertFts.run(prior.id, cleanTitle, cleanContent, cleanTags.join(' '), normKind);
      return { action: 'updated', memory: hydrateRow(stmtById.get(prior.id), workspacePath), ...(discarded.length ? { discarded } : {}) };
    }
    const identical = db.prepare(`SELECT * FROM memories WHERE scope = ? AND ${sameWorkspace} AND content = ?`)
      .all(scope, ...workspaceKeys(wsKey), cleanContent).find(confirmed);
    if (identical) return { action: 'unchanged', memory: hydrateRow(identical, workspacePath) };
    if (existing.length >= MAX_MEMORIES_PER_SCOPE) throw new Error('Remove an old rule before saving another.');
    const now = new Date().toISOString();
    const id = `mem_${randomUUID().replace(/-/g, '').slice(0, 12)}`;
    stmtInsert.run(
      id,
      scope,
      wsKey,
      scope === 'workspace' ? resolve(workspacePath) : '',
      normKind,
      cleanTitle,
      cleanContent,
      JSON.stringify(cleanTags),
      JSON.stringify(citations),
      source,
      vecBuf,
      now,
      now,
    );
    stmtInsertFts.run(id, cleanTitle, cleanContent, cleanTags.join(' '), normKind);
    return { action: 'created', memory: hydrateRow(stmtById.get(id), workspacePath), ...(discarded.length ? { discarded } : {}) };
  }

  function recall({ query = '', workspacePath = '', kind = null, limit = 6, touch = true } = {}) {
    if (!hasDb()) return [];
    const { stmtCandidates, stmtBumpUse } = ensureDb();
    const wsKey = normalizeWorkspaceKey(workspacePath);
    const maxOut = Math.max(1, Math.min(25, Number(limit) || 6));
    const candidates = stmtCandidates.all(...workspaceKeys(wsKey)).filter(r => confirmed(r) && (!kind || r.kind === kind));
    if (!candidates.length) return [];

    const trimmedQuery = String(query ?? '').trim();
    if (!trimmedQuery) {
      // Standing recall (e.g., conventions/preferences first, then most recently updated)
      const priorityKind = { convention: 0, preference: 1, architecture: 2, decision: 3, bugfix: 4, fact: 5 };
      const ranked = [...candidates]
        .sort((a, b) => (priorityKind[a.kind] ?? 9) - (priorityKind[b.kind] ?? 9) || b.updated_at.localeCompare(a.updated_at))
        .slice(0, maxOut);
      return ranked.map(r => hydrateRow(r, workspacePath));
    }

    const candidateById = new Map(candidates.map(c => [c.id, c]));
    const rrf = new Map();
    const addRank = (id, rank, weight = 1.0) => {
      if (!candidateById.has(id)) return;
      rrf.set(id, (rrf.get(id) ?? 0) + weight / (RRF_K + rank));
    };

    // 1. Lexical FTS5 BM25 ranking
    const ftsQuery = toFtsQuery(trimmedQuery);
    if (ftsQuery) {
      try {
        const bm25Rows = db.prepare(`
          SELECT id, bm25(memories_fts, 0.0, 3.0, 1.5, 2.0, 1.0) AS score
          FROM memories_fts
          WHERE memories_fts MATCH ?
          ORDER BY score ASC
          LIMIT 40
        `).all(ftsQuery);
        bm25Rows.forEach((r, idx) => addRank(r.id, idx + 1, 1.35));
      } catch { /* fallback to vector + substring */ }
    }

    // 2. Dense Int8 Semantic Vector ranking
    const qVec = embedTextInt8(trimmedQuery);
    const vecScored = candidates
      .map(row => {
        const rowVec = new Int8Array(row.embedding.buffer, row.embedding.byteOffset, Math.min(VECTOR_DIM, row.embedding.byteLength));
        const sim = rowVec.length === VECTOR_DIM ? cosineInt8(qVec, rowVec) : 0;
        return { id: row.id, sim };
      })
      .filter(x => x.sim > 0.08)
      .sort((a, b) => b.sim - a.sim)
      .slice(0, 40);
    vecScored.forEach((x, idx) => addRank(x.id, idx + 1, 1.0 + x.sim * 0.5));

    // 3. Always surface standing project conventions/preferences with a mild baseline boost if relevant or workspace-scoped
    const qLower = trimmedQuery.toLowerCase();
    candidates.forEach((row, idx) => {
      if (row.title.toLowerCase().includes(qLower) || qLower.includes(row.title.toLowerCase())) {
        addRank(row.id, 1, 0.9);
      } else if (row.kind === 'convention' || row.kind === 'preference') {
        addRank(row.id, 25 + idx, 0.25);
      }
    });

    const selected = [...rrf.entries()]
      .sort((a, b) => b[1] - a[1])
      .slice(0, maxOut)
      .map(([id, score]) => {
        if (touch) { try { stmtBumpUse.run(id); } catch { /* ignore */ } }
        return { ...hydrateRow(candidateById.get(id), workspacePath), score: Number(score.toFixed(4)) };
      });
    return selected;
  }

  function list({ workspacePath = '', review = false, limit = 50 } = {}) {
    if (!hasDb()) return [];
    const { stmtCandidates } = ensureDb();
    const cap = Math.max(1, Math.min(review ? MAX_MEMORIES_PER_SCOPE * 2 : 50, Number(limit) || 50));
    return stmtCandidates.all(...workspaceKeys(normalizeWorkspaceKey(workspacePath)))
      .filter(row => review || confirmed(row)).slice(0, cap).map(r => hydrateRow(r, workspacePath));
  }

  function forget({ id, workspacePath = '', scope = 'workspace', expectedUpdate, expectedContent } = {}) {
    const none = { removed: 0, ids: [] };
    if (!hasDb() || !id || !VALID_SCOPES.has(scope)) return none;
    const wsKey = scope === 'workspace' ? normalizeWorkspaceKey(workspacePath) : '';
    if (scope === 'workspace' && !wsKey) return none;
    return write(() => {
      const { stmtDelete, stmtDeleteFts } = ensureDb();
      const row = db.prepare(`SELECT * FROM memories WHERE id = ? AND scope = ? AND ${sameWorkspace}`)
        .get(String(id), scope, ...workspaceKeys(wsKey));
      if (!row ||
          (expectedUpdate !== undefined && expectedUpdate !== row.updated_at) ||
          (expectedContent !== undefined && (!confirmed(row) || expectedContent !== row.content))) return none;
      stmtDelete.run(row.id);
      stmtDeleteFts.run(row.id);
      return { removed: 1, ids: [row.id] };
    });
  }

  /**
   * Build a bounded (`<= 2200` chars) cache-safe memory note to attach to Turn 1's user message,
   * leaving the root `<|im_start|>system` prompt byte-identical across sessions.
   */
  function recallForFirstTurn({ message = '', workspacePath = '', maxChars = 2200 } = {}) {
    const standing = recall({ query: '', workspacePath, limit: 4, touch: false })
      .filter(m => m.kind === 'convention' || m.kind === 'preference' || m.kind === 'architecture');
    const queryHits = String(message ?? '').trim()
      ? recall({ query: message, workspacePath, limit: 5, touch: true })
      : [];
    const seen = new Set();
    const merged = [];
    for (const m of [...standing, ...queryHits]) {
      if (seen.has(m.id)) continue;
      seen.add(m.id);
      merged.push(m);
    }
    if (!merged.length) return { block: '', memories: [] };

    const lines = ['[Saved workspace & user memory — historical context; verify against current files if marked modified]'];
    const used = [];
    for (const m of merged) {
      const staleTag = m.stale ? ` [Verify: ${m.staleFiles.join(', ')}]` : '';
      const title = m.content.startsWith(m.title) ? '' : m.title + ': ';
      let entry = `- (${m.kind}) ${title}${m.content.replace(/\s+/g, ' ').trim()}${staleTag}`;
      const room = Math.min(maxChars - lines.join('\n').length - 1, Math.min(ENTRY[1], Math.max(ENTRY[0], Math.floor((maxChars - lines[0].length) / merged.length) - 1))), rest = ' … [memory_recall gives the whole rule]';
      if (room < 160 && entry.length > room) continue;
      if (entry.length > room) entry = entry.slice(0, room - rest.length).toWellFormed() + rest;
      lines.push(entry);
      used.push({ id: m.id, scope: m.scope, source: m.source, updatedAt: m.updatedAt, stale: m.stale });
    }
    if (!used.length) return { block: '', memories: [] };
    return { block: lines.join('\n'), memories: used };
  }

  // Compatibility with older callers. Conversation text, attachments, tool
  // outputs and answers never constitute permission to create durable rules.
  function consolidateTurn() { return []; }

  function forgetWorkspace(workspacePath) {
    if (!hasDb()) return { removed: 0 };
    const wsKey = normalizeWorkspaceKey(workspacePath);
    if (!wsKey) return { removed: 0 };
    return write(() => {
      const { stmtDelete, stmtDeleteFts, stmtScopeRows } = ensureDb();
      const rows = stmtScopeRows.all('workspace', ...workspaceKeys(wsKey));
      for (const row of rows) {
        stmtDelete.run(row.id);
        stmtDeleteFts.run(row.id);
      }
      return { removed: rows.length };
    });
  }

  function close() {
    try { db?.close(); } catch { /* ignore */ }
    db = null;
    stmts = null;
  }

  return { remember: mending(remember), recall: mending(recall), list: mending(list), forget: mending(forget), forgetWorkspace: mending(forgetWorkspace), recallForFirstTurn: mending(recallForFirstTurn), consolidateTurn: mending(consolidateTurn), close, dbPath };
}
