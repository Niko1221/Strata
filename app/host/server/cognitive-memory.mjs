/**
 * Strata Cognitive Memory Store (Tier 2 Episodic & Procedural Memory).
 *
 * Backed by Node's built-in `node:sqlite` (WAL + FTS5 BM25) with 256-dim L2-normalized Int8
 * semantic feature-hashed embeddings, Reciprocal Rank Fusion (RRF), file-citation staleness
 * verification, deduplication, and post-turn procedural/episodic auto-consolidation.
 */
import { createHash, randomUUID } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, statSync } from 'node:fs';
import { isAbsolute, join, resolve } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

const VECTOR_DIM = 256;
const RRF_K = 60;
const MAX_MEMORIES_PER_SCOPE = 500;
const CONTENT_LIMIT = 4000;
const TITLE_LIMIT = 160;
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
  if (!workspacePath || typeof workspacePath !== 'string' || !workspacePath.trim()) return '';
  const resolved = resolve(workspacePath.trim()).replace(/\\/g, '/').replace(/\/+$/, '');
  return process.platform === 'win32' ? resolved.toLowerCase() : resolved;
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
  const terms = [...new Set(tokenize(query).map(t => t.replace(/[^a-z0-9_]/gi, '')).filter(t => t.length >= 2))].slice(0, 16);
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

  function ensureDb() {
    if (db && stmts) return stmts;
    mkdirSync(memoryDir, { recursive: true });
    db = new DatabaseSync(dbPath);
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
        WHERE scope = 'global' OR (scope = 'workspace' AND workspace_key = ?)
        ORDER BY updated_at DESC
      `),
      stmtAll: db.prepare(`SELECT * FROM memories ORDER BY updated_at DESC LIMIT ?`),
      stmtBumpUse: db.prepare(`UPDATE memories SET use_count = use_count + 1 WHERE id = ?`),
      stmtScopeRows: db.prepare(`
        SELECT id, source, use_count, updated_at FROM memories
        WHERE scope = ? AND workspace_key = ?
        ORDER BY CASE WHEN source = 'auto' THEN 0 ELSE 1 END ASC, use_count ASC, updated_at ASC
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
      useCount: row.use_count,
      createdAt: row.created_at,
      updatedAt: row.updated_at,
    };
  }

  function enforceCap(scope, wsKey) {
    const { stmtScopeRows, stmtDelete, stmtDeleteFts } = ensureDb();
    const rows = stmtScopeRows.all(scope, wsKey);
    if (rows.length <= MAX_MEMORIES_PER_SCOPE) return;
    const excess = rows.length - MAX_MEMORIES_PER_SCOPE;
    for (let i = 0; i < excess; i++) {
      stmtDelete.run(rows[i].id);
      stmtDeleteFts.run(rows[i].id);
    }
  }

  function remember({
    title,
    content,
    kind = 'fact',
    scope = 'workspace',
    workspacePath = '',
    tags = [],
    citedFiles = [],
    source = 'tool',
  }) {
    const trimmedContent = String(content ?? '').trim();
    const cleanContent = trimmedContent.slice(0, CONTENT_LIMIT);
    if (!cleanContent) throw new Error('Memory content cannot be empty.');
    const { stmtCandidates, stmtUpdate, stmtDeleteFts, stmtInsertFts, stmtById, stmtInsert } = ensureDb();
    const rawTitle = String(title ?? cleanContent.split(/\r?\n/)[0] ?? 'Note').trim();
    const cleanTitle = rawTitle.slice(0, TITLE_LIMIT) || 'Note';
    const discarded = [];
    if (trimmedContent.length > cleanContent.length) discarded.push({ field: 'content', limit: CONTENT_LIMIT, dropped: trimmedContent.length - cleanContent.length });
    if (rawTitle.length > cleanTitle.length) discarded.push({ field: 'title', limit: TITLE_LIMIT, dropped: rawTitle.length - cleanTitle.length });
    const normScope = VALID_SCOPES.has(scope) ? scope : (workspacePath ? 'workspace' : 'global');
    const wsKey = normScope === 'workspace' ? normalizeWorkspaceKey(workspacePath) : '';
    const finalScope = normScope === 'workspace' && !wsKey ? 'global' : normScope;
    const normKind = VALID_KINDS.has(kind) ? kind : 'fact';
    const cleanTags = Array.isArray(tags) ? [...new Set(tags.map(t => String(t ?? '').trim().slice(0, 48)).filter(Boolean))].slice(0, 12) : [];
    const citations = Array.isArray(citedFiles)
      ? citedFiles.map(f => snapshotFileCitation(typeof f === 'string' ? f : f?.path, workspacePath)).filter(Boolean).slice(0, 12)
      : [];

    const combinedText = `${cleanTitle}\n${cleanContent}\n${cleanTags.join(' ')}`;
    const vec = embedTextInt8(combinedText);
    const vecBuf = Buffer.from(vec.buffer, vec.byteOffset, vec.byteLength);
    const now = new Date().toISOString();

    // Deduplicate identical title or near-identical vector in the same scope+workspace.
    // Stored titles/content were truncated at save time, so a match that only holds after
    // truncating the incoming value may be a different memory whose prefix happens to agree.
    // Rather than silently overwriting it, refuse the save — unless the other dimension
    // confirms it is genuinely the same memory (exact title, or identical content).
    const existing = stmtCandidates.all(wsKey).filter(r => r.scope === finalScope && r.workspace_key === wsKey);
    let duplicate = null;
    let clobberRow = null;
    let clobberBy = null;
    for (const row of existing) {
      const rowVec = new Int8Array(row.embedding.buffer, row.embedding.byteOffset, Math.min(VECTOR_DIM, row.embedding.byteLength));
      const contentExact = trimmedContent.toLowerCase() === row.content.trim().toLowerCase();
      if (row.title.toLowerCase() === cleanTitle.toLowerCase()) {
        if (rawTitle.toLowerCase() === row.title.toLowerCase() || contentExact) { duplicate = row; break; }
        if (!clobberRow) { clobberRow = row; clobberBy = 'title'; }
        continue;
      }
      if (contentExact) { duplicate = row; break; }
      if (cleanContent.toLowerCase() === row.content.trim().toLowerCase()) {
        if (!clobberRow) { clobberRow = row; clobberBy = 'content'; }
        continue;
      }
      if (rowVec.length === VECTOR_DIM && cosineInt8(vec, rowVec) >= 0.94) { duplicate = row; break; }
    }
    if (!duplicate && clobberRow) {
      const shown = clobberRow.title.length > 72 ? `${clobberRow.title.slice(0, 72)}…` : clobberRow.title;
      throw new Error(clobberBy === 'title'
        ? `Memory not saved: its title matches [${clobberRow.id}] ("${shown}") only after truncating to ${TITLE_LIMIT} characters, and the content differs, so saving would overwrite a different memory. Re-save with that memory's exact title to update it, or use a distinct title to save a new one.`
        : `Memory not saved: its content matches [${clobberRow.id}] ("${shown}") in the first ${CONTENT_LIMIT} characters only, so saving would overwrite it. Re-save with that memory's exact title to update it, or change the content's opening to save a new one.`);
    }

    if (duplicate) {
      const mergedSource = duplicate.source === 'user' || source === 'user' ? 'user' : source === 'tool' ? 'tool' : duplicate.source;
      stmtUpdate.run(normKind, cleanTitle, cleanContent, JSON.stringify(cleanTags), JSON.stringify(citations), mergedSource, vecBuf, now, duplicate.id);
      stmtDeleteFts.run(duplicate.id);
      stmtInsertFts.run(duplicate.id, cleanTitle, cleanContent, cleanTags.join(' '), normKind);
      return { action: 'updated', memory: hydrateRow(stmtById.get(duplicate.id), workspacePath), ...(discarded.length ? { discarded } : {}) };
    }

    const id = `mem_${randomUUID().replace(/-/g, '').slice(0, 12)}`;
    stmtInsert.run(
      id,
      finalScope,
      wsKey,
      finalScope === 'workspace' ? String(workspacePath ?? '').trim() : '',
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
    enforceCap(finalScope, wsKey);
    return { action: 'created', memory: hydrateRow(stmtById.get(id), workspacePath), ...(discarded.length ? { discarded } : {}) };
  }

  function recall({ query = '', workspacePath = '', kind = null, limit = 6, touch = true } = {}) {
    if (!hasDb()) return [];
    const { stmtCandidates, stmtBumpUse } = ensureDb();
    const wsKey = normalizeWorkspaceKey(workspacePath);
    const maxOut = Math.max(1, Math.min(25, Number(limit) || 6));
    const candidates = stmtCandidates.all(wsKey).filter(r => !kind || r.kind === kind);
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

  function list({ workspacePath = '', includeAllWorkspaces = false, limit = 50 } = {}) {
    if (!hasDb()) return [];
    const { stmtAll, stmtCandidates } = ensureDb();
    const cap = Math.max(1, Math.min(200, Number(limit) || 50));
    if (includeAllWorkspaces) return stmtAll.all(cap).map(r => hydrateRow(r, workspacePath));
    const wsKey = normalizeWorkspaceKey(workspacePath);
    return stmtCandidates.all(wsKey).slice(0, cap).map(r => hydrateRow(r, workspacePath));
  }

  function forget({ id = null, query = null, workspacePath = '' } = {}) {
    if (!hasDb()) return { removed: 0, ids: [] };
    const { stmtById, stmtDelete, stmtDeleteFts } = ensureDb();
    if (id) {
      const existing = stmtById.get(String(id));
      if (!existing) return { removed: 0, ids: [] };
      stmtDelete.run(existing.id);
      stmtDeleteFts.run(existing.id);
      return { removed: 1, ids: [existing.id] };
    }
    if (query && String(query).trim()) {
      const hits = recall({ query, workspacePath, limit: 1, touch: false });
      if (!hits.length) return { removed: 0, ids: [] };
      stmtDelete.run(hits[0].id);
      stmtDeleteFts.run(hits[0].id);
      return { removed: 1, ids: [hits[0].id] };
    }
    return { removed: 0, ids: [] };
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
      const entry = `- (${m.kind}) ${m.title}: ${m.content.replace(/\s+/g, ' ').trim()}${staleTag}`;
      if (lines.join('\n').length + entry.length + 1 > maxChars) break;
      lines.push(entry);
      used.push({ id: m.id, title: m.title, kind: m.kind, stale: m.stale });
    }
    if (!used.length) return { block: '', memories: [] };
    return { block: lines.join('\n'), memories: used };
  }

  /**
   * Asynchronous post-turn procedural & episodic auto-consolidator:
   *  1. Captures explicit durable conventions/preferences stated by the user even when the model didn't call `memory_remember`.
   *  2. Captures verified multi-step bugfix/RSI resolutions (e.g. failed check -> edit -> green check) with file citations.
   */
  function consolidateTurn({ userMessage = '', assistantAnswer = '', tools = [], workspacePath = '' } = {}) {
    const saved = [];
    const msg = String(userMessage ?? '').trim();
    if (msg && msg.length <= 2000 && !msg.startsWith('SCRIPT:')) {
      const conventionPatterns = [
        /(?:remember(?:\s+(?:our|this|the))?\s+(?:project\s+)?convention|project\s+convention|naming\s+convention|coding\s+rule)\s*[:\-–]?\s*([^\r\n]{8,280})/i,
        /\b(?:from now on|in this (?:repo|project|workspace),?\s+always|all\s+[a-z0-9_-]+\s+(?:codes?|names?|files?|functions?)\s+must\s+(?:start|end|use)\b)([^\r\n]{4,240})/i,
      ];
      for (const re of conventionPatterns) {
        const m = re.exec(msg);
        if (m) {
          const ruleText = m[0].replace(/^remember\s+(?:that\s+)?/i, '').trim().slice(0, 320);
          const alreadyCalledMemory = Array.isArray(tools) && tools.some(t => String(t?.name ?? '').includes('memory_remember'));
          if (!alreadyCalledMemory && ruleText.length >= 12) {
            const title = ruleText.slice(0, 72).replace(/[.:;,\s]+$/, '');
            const res = remember({
              title,
              content: ruleText,
              kind: 'convention',
              scope: workspacePath ? 'workspace' : 'global',
              workspacePath,
              source: 'auto',
            });
            saved.push(res.memory);
          }
          break;
        }
      }
    }

    // Episodic RSI / bugfix consolidation: if the turn modified files AND ran shell verification cleanly after >= 4 tool steps
    if (Array.isArray(tools) && tools.length >= 4 && workspacePath) {
      const editedFiles = [...new Set(
        tools
          .filter(t => (t?.name === 'edit' || t?.name === 'write') && t?.state === 'done' && t?.preview)
          .map(t => String(t.preview).trim())
          .filter(Boolean),
      )];
      const ranShellOk = tools.some(t => (t?.name === 'pwsh' || t?.name === 'bash') && t?.state === 'done');
      const answerSummary = String(assistantAnswer ?? '').trim();
      if (editedFiles.length > 0 && ranShellOk && answerSummary.length >= 24 && /(?:fixed|pass|resolved|added|updated|verified)/i.test(answerSummary)) {
        const firstSentence = answerSummary.replace(/\s+/g, ' ').slice(0, 260);
        const res = remember({
          title: `Updated ${editedFiles.slice(0, 2).join(', ')}`,
          content: firstSentence,
          kind: 'bugfix',
          scope: 'workspace',
          workspacePath,
          citedFiles: editedFiles.slice(0, 6),
          source: 'auto',
        });
        saved.push(res.memory);
      }
    }
    return saved;
  }

  function forgetWorkspace(workspacePath) {
    if (!hasDb()) return { removed: 0 };
    const wsKey = normalizeWorkspaceKey(workspacePath);
    if (!wsKey) return { removed: 0 };
    const { stmtDelete, stmtDeleteFts } = ensureDb();
    const rows = db.prepare(`SELECT id FROM memories WHERE scope = 'workspace' AND workspace_key = ?`).all(wsKey);
    if (!rows.length) return { removed: 0 };
    db.exec('BEGIN');
    try {
      for (const row of rows) {
        stmtDelete.run(row.id);
        stmtDeleteFts.run(row.id);
      }
      db.exec('COMMIT');
    } catch (err) {
      try { db.exec('ROLLBACK'); } catch { /* ignore */ }
      throw err;
    }
    return { removed: rows.length };
  }

  function close() {
    try { db?.close(); } catch { /* ignore */ }
    db = null;
    stmts = null;
  }

  return { remember, recall, list, forget, forgetWorkspace, recallForFirstTurn, consolidateTurn, close, dbPath };
}
