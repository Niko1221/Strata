/**
 * Strata Hybrid Workspace Code & Symbol Index (Tier 1 Retrieval).
 *
 * Indexes workspace source & documentation files into `<dataDir>/memory/workspaces/ws_<hash>_v2.db`
 * (never polluting the user's git tree). Combines:
 *   1. Exact / prefix AST-lite Symbol Graph matching (`symbols` table)
 *   2. Lexical SQLite FTS5 BM25 ranking (`chunks_fts` table)
 *   3. Dense 256-dim Int8 Semantic Vector similarity (`chunks` table)
 * fused via Reciprocal Rank Fusion (RRF) with contextual `File | Scope | Lines` provenance headers.
 */
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync } from 'node:fs';
import { basename, extname, join, relative, resolve } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { cosineInt8, embedTextInt8, normalizeWorkspaceKey } from './cognitive-memory.mjs';
import { closes } from './agent/closed-places.mjs';

const VECTOR_DIM = 256;
const RRF_K = 60;
const MAX_FILES = 20_000;
const MAX_FILE_BYTES = 512 * 1024;
const CHUNK_LINES = 45;
const CHUNK_OVERLAP = 6;
const MAX_CHUNK_CHARS = 3200;
const SCHEMA = 2;   // it stands in the name of the file: another version of the app has its own and is not disturbed

const SKIP_DIRS = new Set([
  '.git', '.hg', '.svn', 'node_modules', 'dist', 'build', 'out', 'target',
  '.next', '.nuxt', '.svelte-kit', '.turbo', '.cache', '.venv', 'venv',
  '__pycache__', '.pytest_cache', '.mypy_cache', 'coverage', 'vendor',
]);

const INDEXABLE_EXTS = new Set([
  '.js', '.mjs', '.cjs', '.ts', '.tsx', '.jsx', '.py', '.pyi',
  '.c', '.cc', '.cpp', '.cxx', '.h', '.hh', '.hpp', '.cu', '.cuh', '.metal',
  '.rs', '.go', '.java', '.kt', '.swift', '.cs', '.rb', '.php', '.lua',
  '.sh', '.ps1', '.sql', '.graphql', '.proto', '.toml', '.yaml', '.yml',
  '.json', '.md', '.mdx', '.txt', '.css', '.html',
]);

/** Files that usually hold secrets, as grep leaves them out (harness-search-partial.mjs). The others of that list have no ending that is indexed. */
const SECRET_FILE = /^(?:\.env(?:rc|s)?(?:[^a-z].*)?|\.credentials.*|id_(?:rsa|dsa|ecdsa|ed25519).*)$/i;

const SYMBOL_PATTERNS = [
  { kind: 'class', re: /^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?(?:class|struct|interface|enum|trait)\s+([A-Za-z_][A-Za-z0-9_]*)/ },
  { kind: 'function', re: /^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?(?:function\*?|def|fn|func)\s+([A-Za-z_][A-Za-z0-9_]*)/ },
  { kind: 'const', re: /^\s*export\s+(?:const|let|var|type)\s+([A-Za-z_][A-Za-z0-9_]*)/ },
  { kind: 'method', re: /^\s*(?:async\s+|static\s+|public\s+|private\s+|protected\s+)*([A-Za-z_][A-Za-z0-9_]*)\s*\([^;]*\)\s*\{/ },
  { kind: 'heading', re: /^#{1,3}\s+(.+?)\s*$/ },
];

const RESERVED_METHOD_NAMES = new Set(['if', 'for', 'while', 'switch', 'catch', 'return', 'sizeof']);

function normalizePathCheck(p) {
  return String(p ?? '').replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase();
}

function isBlockedPath(absPath, blockedFolders = []) {
  if (!Array.isArray(blockedFolders) || !blockedFolders.length) return false;
  const norm = normalizePathCheck(absPath);
  for (const entry of blockedFolders) {
    const forms = Array.isArray(entry?.forms) ? entry.forms : typeof entry === 'string' ? [entry] : entry?.path ? [entry.path] : [];
    for (const f of forms) {
      const b = normalizePathCheck(f);
      // A file with saved keys (`keys`): also under every name that starts like it, and under another spelling of its folder.
      if (b && (norm === b || norm.startsWith(entry?.keys ? b : b + '/'))) return true;
      if (b && entry?.keys && basename(norm).startsWith(basename(b)) && closes(entry, absPath)) return true;
    }
  }
  return false;
}

export function extractSymbolsAndScopes(relPath, lines) {
  const isMarkdown = /\.mdx?$/i.test(relPath);
  const symbols = [];
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (!line || line.length > 240) continue;
    for (const { kind, re } of SYMBOL_PATTERNS) {
      if (kind === 'heading' && !isMarkdown) continue;
      if (kind !== 'heading' && isMarkdown) continue;
      const m = re.exec(line);
      if (!m) continue;
      const name = m[1].trim().slice(0, 100);
      if (!name || RESERVED_METHOD_NAMES.has(name)) continue;
      symbols.push({ name, kind, line: i + 1 });
      break;
    }
  }
  return symbols;
}

export function chunkSourceFile(relPath, content) {
  const lines = String(content ?? '').split(/\r?\n/);
  const symbols = extractSymbolsAndScopes(relPath, lines);
  const chunks = [];
  if (!lines.length || !content.trim()) return { symbols, chunks };

  for (let start = 0; start < lines.length;) {
    let end = Math.min(lines.length, start + CHUNK_LINES);
    if (end < lines.length) {
      // Snap chunk break to a blank line or symbol boundary near the end of the window
      for (let probe = end; probe > start + Math.floor(CHUNK_LINES * 0.6); probe--) {
        if (!lines[probe - 1].trim()) { end = probe; break; }
      }
    }
    // a chunk ends where its text is full, so the header never names a line that is not shown
    let chars = 0, fit = start;
    while (fit < end && (fit === start || chars + lines[fit].length + 1 <= MAX_CHUNK_CHARS)) chars += lines[fit++].length + 1;
    end = fit;
    const startLine = start + 1;
    const endLine = end;
    let activeScope = '';
    for (let s = symbols.length - 1; s >= 0; s--) {
      if (symbols[s].line <= endLine) {
        activeScope = `${symbols[s].kind} ${symbols[s].name}`;
        break;
      }
    }
    const body = lines.slice(start, end).join('\n').trim();
    if (body) {
      const header = `File: ${relPath}${activeScope ? ` | Scope: ${activeScope}` : ''} | Lines: L${startLine}-L${endLine}${body.length > MAX_CHUNK_CHARS ? ` (line cut after ${MAX_CHUNK_CHARS} characters)` : ''}`;
      chunks.push({
        relPath,
        scope: activeScope,
        startLine,
        endLine,
        header,
        body: body.slice(0, MAX_CHUNK_CHARS),
      });
    }
    if (end >= lines.length) break;
    start = end - start > 2 * CHUNK_OVERLAP ? end - CHUNK_OVERLAP : end;
  }
  return { symbols, chunks };
}

/** SQLITE_CORRUPT and SQLITE_NOTADB, with their finer codes. */
const damaged = e => [11, 26].includes(e?.errcode & 255);

/** Runs a job of small steps to its end. */
function whole(steps) {
  let step;
  do step = steps.next(); while (!step.done);
  return step.value;
}

function toFtsQuery(query) {
  const terms = [...new Set((String(query ?? '').toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) ?? [])
    .filter(t => t.length >= 2))].slice(0, 16);
  if (!terms.length) return '';
  return terms.map(t => `"${t}"*`).join(' OR ');
}

export function createWorkspaceIndexManager({ dataDir, maxOpenDbs = 4 }) {
  const rootDir = join(dataDir, 'memory', 'workspaces');
  const openDbs = new Map(), busy = new Set();
  const walks = new Map();   // folder -> a search for its files that ran out of time; the next one goes on there
  const dbLimit = Math.max(1, Number(maxOpenDbs) || 4);

  /** Two names: the index, and the one of 0.2, which is of no use here. 0.2 makes its own again. */
  function dbPathsForKey(wsKey) {
    const hash = createHash('sha256').update(wsKey).digest('hex').slice(0, 16);
    return [join(rootDir, `ws_${hash}_v${SCHEMA}.db`), join(rootDir, `ws_${hash}.db`)];
  }

  function openWorkspaceDb(workspacePath) {
    const wsKey = normalizeWorkspaceKey(workspacePath);
    if (!wsKey) throw new Error('A valid workspace folder is required for workspace_search.');
    const cached = openDbs.get(wsKey);
    if (cached) {
      openDbs.delete(wsKey);
      openDbs.set(wsKey, cached);
      return cached;
    }

    mkdirSync(rootDir, { recursive: true });
    for (const [key, { db }] of openDbs) {
      if (openDbs.size < dbLimit) break;
      if (busy.has(key)) continue;   // a search of that folder is between two steps
      openDbs.delete(key);
      try { db.close(); } catch { /* ignore */ }
    }

    const [dbPath, old] = dbPathsForKey(wsKey);
    try { for (const suffix of ['', '-wal', '-shm']) rmSync(old + suffix, { force: true }); } catch { /* 0.2 is open: it stays */ }
    const start = () => {
      const db = new DatabaseSync(dbPath);
      try { createTables(db); return db; } catch (e) { try { db.close(); } catch { /* ignore */ } throw e; }
    };
    let db;
    try { db = start(); } catch (e) {
      if (!damaged(e)) throw e;
      try { for (const suffix of ['', '-wal', '-shm']) rmSync(dbPath + suffix, { force: true }); }
      catch { throw Object.assign(e, { errcode: 11 }); }   // another program holds the file
      db = start();
    }
    openDbs.set(wsKey, { db });
    return { db };
  }

  function createTables(db) {
    db.exec(`
      PRAGMA journal_mode = WAL;
      PRAGMA synchronous = NORMAL;
      CREATE TABLE IF NOT EXISTS files (
        rel_path TEXT PRIMARY KEY,
        mtime_ms INTEGER NOT NULL,
        size INTEGER NOT NULL,
        sha256 TEXT NOT NULL
      );
      CREATE TABLE IF NOT EXISTS symbols (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        rel_path TEXT NOT NULL,
        name TEXT NOT NULL,
        name_lower TEXT NOT NULL,
        kind TEXT NOT NULL,
        line INTEGER NOT NULL
      );
      CREATE INDEX IF NOT EXISTS idx_symbols_lower ON symbols(name_lower);
      CREATE INDEX IF NOT EXISTS idx_symbols_path ON symbols(rel_path);
      CREATE TABLE IF NOT EXISTS chunks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        rel_path TEXT NOT NULL,
        scope TEXT NOT NULL,
        start_line INTEGER NOT NULL,
        end_line INTEGER NOT NULL,
        header TEXT NOT NULL,
        body TEXT NOT NULL,
        embedding BLOB NOT NULL
      );
      CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(rel_path);
      CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
        rel_path,
        scope,
        body
      );
    `);
  }

  function* walkWorkspace(rootPath, blockedFolders, cancelled, until) {
    const rule = JSON.stringify(blockedFolders);
    for (const [key, w] of walks) if (Date.now() - w.time > 600_000) walks.delete(key);
    const old = walks.get(rootPath);
    walks.delete(rootPath);
    const { found, queue, at } = old?.rule === rule ? old : { found: Object.assign([], { left: [[], []] }), queue: [[rootPath, 0]], at: 0 };
    const before = found.length;
    found.cut = false;
    const miss = (path, file) => { const names = found.left[file ? 1 : 0], name = relative(rootPath, path).replace(/\\/g, '/') || '.'; if (names.length < 4) names.push(name); };   // folders first
    const walk = (dir, depth, rest) => {
      if (depth > 32) return miss(dir);
      if (isBlockedPath(dir, blockedFolders)) return;
      let entries;
      try { entries = rest ?? readdirSync(dir, { withFileTypes: true }); } catch { return miss(dir); }
      let taken = 0;
      for (const [at, entry] of entries.entries()) {
        if (taken >= 50) { queue.push([dir, depth, entries.slice(at)]); break; }
        if (found.length >= MAX_FILES) { miss(dir); break; }
        const name = entry.name;
        if (name.startsWith('.') && entry.isDirectory()) continue;
        const full = join(dir, name);
        if (isBlockedPath(full, blockedFolders)) continue;
        if (entry.isDirectory()) {
          if (SKIP_DIRS.has(name)) continue;
          queue.push([full, depth + 1]);
        } else if (entry.isFile()) {
          const ext = extname(name).toLowerCase();
          if (!INDEXABLE_EXTS.has(ext) || SECRET_FILE.test(name)) continue;
          try {
            const st = statSync(full);
            if (!st.size) continue;
            if (st.size > MAX_FILE_BYTES) { miss(full, true); continue; }
            const rel = relative(rootPath, full).replace(/\\/g, '/');
            if (!rel || rel.startsWith('..')) continue;
            taken++; found.push({ full, rel, mtimeMs: Math.round(st.mtimeMs), size: st.size });
          } catch { miss(full, true); }
        }
      }
    };
    for (let i = at; i < queue.length; i++) {
      if (cancelled?.()) throw new Error('Search cancelled.');
      if (Date.now() > until) { found.cut = true; walks.set(rootPath, { found, queue, at: i, rule, time: Date.now() }); return found; }
      walk(...queue[i]);
      yield;
    }
    // What an earlier search has found may have changed since: looked at again, as far as the time goes.
    for (let i = 0; i < before && !(Date.now() > until); i++) {
      if (cancelled?.()) throw new Error('Search cancelled.');
      try { const st = statSync(found[i].full); found[i].mtimeMs = Math.round(st.mtimeMs); found[i].size = st.size; } catch { /* gone: the next walk drops it */ }
      if (i % 50 === 49) yield;
    }
    return found;
  }

  /** Reads what is new or changed. After `until` it stops and keeps what it has: `unfinished`, and the next search goes on from there. */
  function* syncSteps(workspacePath, { blockedFolders = [], cancelled, until = Infinity } = {}) {
    const rootPath = resolve(workspacePath);
    if (!existsSync(rootPath)) return { indexedFiles: 0, updatedFiles: 0, totalChunks: 0 };
    const { db } = openWorkspaceDb(rootPath);
    const diskFiles = yield* walkWorkspace(rootPath, blockedFolders, cancelled, Date.now() + (until - Date.now()) * 0.6);
    const existingRows = db.prepare('SELECT rel_path, mtime_ms, size, sha256 FROM files').all();
    const existingMap = new Map(existingRows.map(r => [r.rel_path, r]));
    const seenPaths = new Set(diskFiles.map(f => f.rel));

    const stmtDelFile = db.prepare('DELETE FROM files WHERE rel_path = ?');
    const stmtDelSyms = db.prepare('DELETE FROM symbols WHERE rel_path = ?');
    const stmtGetChunkIds = db.prepare('SELECT id FROM chunks WHERE rel_path = ?');
    const stmtDelChunkFts = db.prepare('DELETE FROM chunks_fts WHERE rowid = ?');
    const stmtDelChunks = db.prepare('DELETE FROM chunks WHERE rel_path = ?');
    const stmtUpsertFile = db.prepare('INSERT OR REPLACE INTO files (rel_path, mtime_ms, size, sha256) VALUES (?, ?, ?, ?)');
    const stmtInsSym = db.prepare('INSERT INTO symbols (rel_path, name, name_lower, kind, line) VALUES (?, ?, ?, ?, ?)');
    const stmtInsChunk = db.prepare('INSERT INTO chunks (rel_path, scope, start_line, end_line, header, body, embedding) VALUES (?, ?, ?, ?, ?, ?, ?)');
    const stmtInsFts = db.prepare('INSERT INTO chunks_fts (rowid, rel_path, scope, body) VALUES (?, ?, ?, ?)');

    const dropFileChunks = rel => {
      for (const r of stmtGetChunkIds.all(rel)) stmtDelChunkFts.run(r.id);
      stmtDelChunks.run(rel);
      stmtDelSyms.run(rel);
    };
    const dropFile = rel => { dropFileChunks(rel); stmtDelFile.run(rel); updatedFiles++; };

    const unread = [];   // of this run only: the lists of the walk go on in the next search
    let updatedFiles = 0, committed = Date.now(), late = false;
    /** Before each file. False: the time is over. */
    const goesOn = () => {
      if (cancelled?.()) throw new Error('Search cancelled.');
      if (Date.now() - committed > 1000) { db.exec('COMMIT; BEGIN'); committed = Date.now(); }   // a first index that was ended goes on from here
      if (Date.now() > until) late = true;
      return !late;
    };
    db.exec('BEGIN');
    try {
      // What is gone or changed comes before what is new: an answer from an unfinished index shows no old text.
      for (const { rel_path: rel } of diskFiles.cut ? [] : existingRows) {
        if (seenPaths.has(rel)) continue;
        if (!goesOn()) break;
        dropFile(rel);
        yield;
      }
      for (const file of [...diskFiles.filter(f => existingMap.has(f.rel)), ...diskFiles.filter(f => !existingMap.has(f.rel))]) {
        const prev = existingMap.get(file.rel);
        if (prev && prev.mtime_ms === file.mtimeMs && prev.size === file.size) continue;
        if (!goesOn()) break;
        yield;

        let buf;
        try { buf = readFileSync(file.full); } catch { if (prev) dropFile(file.rel); unread.push(file.rel); continue; }
        if (buf.includes(0)) { if (prev) dropFile(file.rel); continue; } // skip binary files disguised with text extensions
        const sha = createHash('sha256').update(buf).digest('hex').slice(0, 24);
        if (prev && prev.sha256 === sha) {
          stmtUpsertFile.run(file.rel, file.mtimeMs, file.size, sha);
          continue;
        }

        dropFileChunks(file.rel);
        const content = buf.toString('utf8');
        const { symbols, chunks } = chunkSourceFile(file.rel, content);
        stmtUpsertFile.run(file.rel, file.mtimeMs, file.size, sha);
        for (const sym of symbols) {
          stmtInsSym.run(file.rel, sym.name, sym.name.toLowerCase(), sym.kind, sym.line);
        }
        for (const ch of chunks) {
          const vec = embedTextInt8(`${ch.header}\n${ch.body}`);
          const vecBuf = Buffer.from(vec.buffer, vec.byteOffset, vec.byteLength);
          const info = stmtInsChunk.run(ch.relPath, ch.scope, ch.startLine, ch.endLine, ch.header, ch.body, vecBuf);
          stmtInsFts.run(Number(info.lastInsertRowid), ch.relPath, ch.scope, ch.body);
        }
        updatedFiles++;
      }
      db.exec('COMMIT');
    } catch (err) {
      try { db.exec('ROLLBACK'); } catch { /* ignore */ }
      throw err;
    }

    const left = [...diskFiles.left.flat(), ...unread];
    const count = table => Number(db.prepare(`SELECT COUNT(*) AS c FROM ${table}`).get()?.c ?? 0);
    return { indexedFiles: count('files'), foundFiles: diskFiles.length, updatedFiles, totalChunks: count('chunks'), partial: left.length > 0, left: left.slice(0, 4), unfinished: late || diskFiles.cut };
  }

  /** One search in small steps, so that the worker can serve other folders in between. Damage that shows only here: the index is removed and built again, once. */
  function* searchSteps(args) {
    const key = normalizeWorkspaceKey(resolve(args.workspacePath));
    busy.add(key);
    try {
      try { return yield* searchOnce(args); } catch (e) { if (!damaged(e)) throw e; }
      removeWorkspace(resolve(args.workspacePath));
      return yield* searchOnce(args);
    } catch (e) {
      throw damaged(e) ? new Error('The search index of this folder is damaged and could not be built again. Use grep and glob here.') : e;
    } finally { busy.delete(key); }
  }

  function* searchOnce({ workspacePath, query, pathFilter = null, limit = 6, blockedFolders = [], cancelled, until }) {
    const trimmed = String(query ?? '').trim();
    if (!trimmed) throw new Error('Enter a search query for workspace_search.');
    const rootPath = resolve(workspacePath);
    if (isBlockedPath(rootPath, blockedFolders)) {
      throw new Error('This folder is blocked in Settings → Tools.');
    }
    if (!existsSync(rootPath)) throw new Error('The workspace folder is missing.');
    if (cancelled?.()) throw new Error('Search cancelled.');
    const stats = yield* syncSteps(rootPath, { blockedFolders, cancelled, until });
    const { db } = openWorkspaceDb(rootPath);
    const maxOut = Math.max(1, Math.min(20, Number(limit) || 6));
    const filterNorm = pathFilter ? String(pathFilter).replace(/\\/g, '/').toLowerCase() : null;

    // Phase 1: lightweight metadata + Int8 embeddings only (no header/body strings loaded into V8)
    const allChunks = filterNorm
      ? db.prepare('SELECT id, rel_path, scope, start_line, end_line, embedding FROM chunks WHERE instr(lower(rel_path), ?) > 0').all(filterNorm)
      : db.prepare('SELECT id, rel_path, scope, start_line, end_line, embedding FROM chunks').all();
    // After damage that swaps pages these can be rows of another table, and SQLite reports nothing. No other table has so many columns.
    if (allChunks.some(c => !(c.embedding instanceof Uint8Array))) throw Object.assign(new Error('damaged rows'), { errcode: 11 });
    const validChunks = allChunks.filter(c => !isBlockedPath(join(rootPath, c.rel_path), blockedFolders));
    if (!validChunks.length) return { stats, results: [] };

    const chunkById = new Map(validChunks.map(c => [c.id, c]));
    const rrf = new Map();
    const addRank = (id, rank, weight = 1.0) => {
      if (!chunkById.has(id)) return;
      rrf.set(id, (rrf.get(id) ?? 0) + weight / (RRF_K + rank));
    };

    // 1. Symbol-Graph Exact & Prefix Match Boost
    const queryTokens = (trimmed.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) ?? []).slice(0, 8);
    if (queryTokens.length) {
      for (const tok of queryTokens) {
        yield;
        const symHits = db.prepare(`SELECT rel_path, name, kind, line FROM symbols WHERE (name_lower = ? OR name_lower LIKE ? ESCAPE '!') AND (? IS NULL OR instr(lower(rel_path), ?) > 0) ORDER BY name_lower <> ? LIMIT 25`)
          .all(tok, `${tok.replace(/_/g, '!_')}%`, filterNorm, filterNorm, tok);
        symHits.forEach((sym, sIdx) => {
          const exact = sym.name.toLowerCase() === tok;
          for (const ch of validChunks) {
            if (ch.rel_path === sym.rel_path && sym.line >= ch.start_line && sym.line <= ch.end_line) {
              addRank(ch.id, sIdx + 1, exact ? 1.8 : 1.1);
            }
          }
        });
      }
    }

    // 2. Lexical FTS5 BM25 Ranking
    const ftsQuery = toFtsQuery(trimmed);
    if (ftsQuery) {
      try {
        const ftsRows = db.prepare(`
          SELECT chunks_fts.rowid AS chunk_id, bm25(chunks_fts, 2.5, 2.0, 1.0) AS score
          FROM chunks_fts
          WHERE chunks_fts MATCH ? AND (? IS NULL OR instr(lower(rel_path), ?) > 0)
          ORDER BY score ASC
          LIMIT 60
        `).all(ftsQuery, filterNorm, filterNorm);
        ftsRows.forEach((r, idx) => addRank(Number(r.chunk_id), idx + 1, 1.4));
      } catch (e) { if (damaged(e)) throw e; /* else fallback to vector */ }
    }

    // 3. Dense 256-dim Int8 Semantic Vector Ranking
    const qVec = embedTextInt8(trimmed);
    const near = [];
    for (const [i, ch] of validChunks.entries()) {
      if (i % 1000 === 0) yield;
      if (cancelled?.()) throw new Error('Search cancelled.');
      const cVec = new Int8Array(ch.embedding.buffer, ch.embedding.byteOffset, Math.min(VECTOR_DIM, ch.embedding.byteLength));
      const sim = cVec.length === VECTOR_DIM ? cosineInt8(qVec, cVec) : 0;
      if (sim > 0.08) near.push({ id: ch.id, sim });
    }
    const vecRanked = near
      .sort((a, b) => b.sim - a.sim)
      .slice(0, 60);
    vecRanked.forEach((x, idx) => addRank(x.id, idx + 1, 1.0 + x.sim * 0.5));

    // 4. Filename match boost
    const qLower = trimmed.toLowerCase();
    validChunks.forEach(ch => {
      if (ch.rel_path.toLowerCase().includes(qLower) || queryTokens.some(t => t.length >= 4 && ch.rel_path.toLowerCase().includes(t))) {
        addRank(ch.id, 3, 0.75);
      }
    });

    // Deduplicate excessive chunks from the same file (at most 2 per file unless filtered)
    const perFile = new Map();
    const winners = [];
    for (const [id, score] of [...rrf.entries()].sort((a, b) => b[1] - a[1])) {
      const ch = chunkById.get(id);
      const count = perFile.get(ch.rel_path) ?? 0;
      if (!filterNorm && count >= 2) continue;
      if (!existsSync(join(rootPath, ch.rel_path))) continue;   // deleted, and an unfinished index has not seen it yet
      perFile.set(ch.rel_path, count + 1);
      winners.push({ id, score, ch });
      if (winners.length >= maxOut) break;
    }
    if (!winners.length) return { stats, results: [] };

    // Phase 2: hydrate header, body, end_line ONLY for the winning <= maxOut chunks
    const placeholders = winners.map(() => '?').join(', ');
    const hydratedRows = db.prepare(`SELECT id, end_line, header, body FROM chunks WHERE id IN (${placeholders})`)
      .all(...winners.map(w => w.id));
    const hydratedById = new Map(hydratedRows.map(r => [r.id, r]));

    const results = [];
    for (const { id, score, ch } of winners) {
      const full = hydratedById.get(id);
      if (!full) continue;
      results.push({
        file: ch.rel_path,
        scope: ch.scope || null,
        startLine: ch.start_line,
        endLine: full.end_line,
        header: full.header,
        score: Number(score.toFixed(4)),
        snippet: full.body,
      });
    }
    return { stats, results };
  }

  function removeWorkspace(workspacePath) {
    const wsKey = normalizeWorkspaceKey(workspacePath);
    if (!wsKey) return false;
    const cached = openDbs.get(wsKey);
    if (cached) {
      openDbs.delete(wsKey);
      try { cached.db.close(); } catch { /* ignore */ }
    }
    let removed = false;
    for (const target of dbPathsForKey(wsKey).flatMap(path => [path, path + '-wal', path + '-shm'])) {
      if (existsSync(target)) {
        try { rmSync(target, { force: true }); removed = true; } catch { /* ignore */ }
      }
    }
    return removed;
  }

  function close() {
    for (const { db } of openDbs.values()) {
      try { db.close(); } catch { /* ignore */ }
    }
    openDbs.clear();
  }

  return { syncWorkspace: (path, options) => whole(syncSteps(path, options)), searchWorkspace: args => whole(searchSteps(args)), searchSteps, removeWorkspace, close, _openCount: () => openDbs.size };
}
