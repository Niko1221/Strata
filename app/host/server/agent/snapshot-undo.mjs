/**
 * Cleanroom MIT 14-day auto-snapshot undo store for agent file edits.
 *
 * Before an agent overwrites or edits an existing file, snapshotFile() saves a
 * SHA-256 deduplicated copy under <temp>/strata-snapshots (or STRATA_SNAPSHOTS_DIR)
 * with lazy hourly pruning of entries older than 14 days.
 */
import { createHash } from 'node:crypto';
import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  renameSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, join, resolve, sep } from 'node:path';

export const DEFAULT_MAX_AGE_MS = 14 * 24 * 60 * 60 * 1000;
export const MAX_SNAPSHOT_BYTES = 20 * 1024 * 1024;
const PRUNE_INTERVAL_MS = 60 * 60 * 1000;
const SAFE_ID_RE = /^[A-Za-z0-9._-]+$/;

const lastPruneByRoot = new Map();

export function defaultSnapshotRoot() {
  return process.env.STRATA_SNAPSHOTS_DIR || join(tmpdir(), 'strata-snapshots');
}

function normalizePathKey(p) {
  const r = resolve(String(p));
  return process.platform === 'win32' ? r.toLowerCase() : r;
}

function safeUnlink(path) {
  try {
    unlinkSync(path);
  } catch (err) {
    if (err?.code !== 'ENOENT' && err?.code !== 'ENOTDIR') {
      // Ignore best-effort cleanup errors.
    }
  }
}

function writeAtomic(targetPath, data) {
  const dir = dirname(targetPath);
  mkdirSync(dir, { recursive: true });
  const tmpPath = join(dir, `.strata-snap-${process.pid}-${Date.now()}-${Math.random().toString(16).slice(2)}.tmp`);
  try {
    writeFileSync(tmpPath, data);
    renameSync(tmpPath, targetPath);
  } catch (err) {
    safeUnlink(tmpPath);
    if (err?.code === 'EXDEV') {
      writeFileSync(targetPath, data);
      return;
    }
    throw err;
  }
}

function isInsideRoot(root, candidate) {
  const base = resolve(root);
  const full = resolve(candidate);
  if (process.platform === 'win32') {
    const b = base.toLowerCase();
    const f = full.toLowerCase();
    return f === b || f.startsWith(b.endsWith(sep) ? b : b + sep);
  }
  return full === base || full.startsWith(base.endsWith(sep) ? base : base + sep);
}

/**
 * Remove expired snapshot metadata and data files (plus orphaned files older than maxAgeMs).
 */
export function pruneSnapshots({
  root = defaultSnapshotRoot(),
  now = Date.now(),
  maxAgeMs = DEFAULT_MAX_AGE_MS,
} = {}) {
  if (!existsSync(root)) return { removed: 0 };
  let entries;
  try {
    entries = readdirSync(root, { withFileTypes: true });
  } catch {
    return { removed: 0 };
  }

  let removed = 0;
  const referenced = new Set();

  for (const entry of entries) {
    if (!entry.isFile() || !entry.name.endsWith('.meta.json')) continue;
    const metaPath = join(root, entry.name);
    try {
      const meta = JSON.parse(readFileSync(metaPath, 'utf8'));
      const snapName = `${meta.id}.snap`;
      const snapPath = join(root, snapName);
      const createdAt = Number(meta.createdAt);
      if (!Number.isFinite(createdAt) || now - createdAt > maxAgeMs) {
        safeUnlink(metaPath);
        if (isInsideRoot(root, snapPath)) safeUnlink(snapPath);
        removed++;
      } else {
        referenced.add(snapName);
      }
    } catch {
      try {
        if (now - statSync(metaPath).mtimeMs > maxAgeMs) {
          safeUnlink(metaPath);
          removed++;
        }
      } catch {
        // Skip unreadable entries.
      }
    }
  }

  for (const entry of entries) {
    if (!entry.isFile() || entry.name.endsWith('.meta.json') || referenced.has(entry.name)) continue;
    const full = join(root, entry.name);
    try {
      if (now - statSync(full).mtimeMs > maxAgeMs) {
        safeUnlink(full);
        removed++;
      }
    } catch {
      // Skip unreadable entries.
    }
  }

  lastPruneByRoot.set(resolve(root), now);
  return { removed };
}

/**
 * List valid saved snapshots, optionally filtered to a single original file path.
 */
export function listSnapshots({
  root = defaultSnapshotRoot(),
  filePath = null,
  limit = 50,
} = {}) {
  if (!existsSync(root)) return [];
  const filterKey = filePath ? normalizePathKey(filePath) : null;
  const cap = Math.max(1, Math.min(200, Math.floor(Number(limit) || 50)));
  let entries;
  try {
    entries = readdirSync(root, { withFileTypes: true });
  } catch {
    return [];
  }

  const out = [];
  for (const entry of entries) {
    if (!entry.isFile() || !entry.name.endsWith('.meta.json')) continue;
    try {
      const meta = JSON.parse(readFileSync(join(root, entry.name), 'utf8'));
      if (!meta || typeof meta.id !== 'string' || !SAFE_ID_RE.test(meta.id)) continue;
      const snapPath = join(root, `${meta.id}.snap`);
      if (!isInsideRoot(root, snapPath) || !existsSync(snapPath)) continue;
      if (filterKey && normalizePathKey(meta.originalPath) !== filterKey) continue;
      out.push(meta);
    } catch {
      // Ignore corrupt metadata entries.
    }
  }

  out.sort((a, b) => Number(b.createdAt) - Number(a.createdAt));
  return out.slice(0, cap);
}

/**
 * Save a SHA-256 deduplicated snapshot of an existing regular file before overwrite/edit.
 * Never throws; returns metadata object or null if skipped/failed.
 */
export function snapshotFile(
  filePath,
  {
    root = defaultSnapshotRoot(),
    reason = 'edit',
    now = Date.now(),
    maxAgeMs = DEFAULT_MAX_AGE_MS,
    forcePrune = false,
  } = {},
) {
  try {
    if (typeof filePath !== 'string' || !filePath.trim()) return null;
    const absPath = resolve(filePath);
    if (!existsSync(absPath)) return null;
    const st = statSync(absPath);
    if (!st.isFile() || st.size > MAX_SNAPSHOT_BYTES) return null;

    const bytes = readFileSync(absPath);
    const sha256 = createHash('sha256').update(bytes).digest('hex');

    // Deduplicate against the newest existing snapshot for this exact file.
    const latest = listSnapshots({ root, filePath: absPath, limit: 1 })[0];
    if (latest && latest.sha256 === sha256) {
      return latest;
    }

    mkdirSync(root, { recursive: true });
    const rawBase = basename(absPath).replace(/[^A-Za-z0-9._-]/g, '_');
    const safeBase = (rawBase || 'file').slice(0, 48);
    const id = `${now}-${sha256.slice(0, 8)}-${safeBase}`;
    const snapPath = join(root, `${id}.snap`);
    const metaPath = join(root, `${id}.meta.json`);
    const meta = {
      id,
      originalPath: absPath,
      sha256,
      sizeBytes: bytes.length,
      reason: String(reason || 'edit').slice(0, 32),
      createdAt: Number(now),
    };

    writeAtomic(snapPath, bytes);
    writeAtomic(metaPath, JSON.stringify(meta, null, 2));

    const rootKey = resolve(root);
    const lastPrune = lastPruneByRoot.get(rootKey) ?? 0;
    if (forcePrune || now - lastPrune >= PRUNE_INTERVAL_MS) {
      pruneSnapshots({ root, now, maxAgeMs });
    }

    return meta;
  } catch {
    return null;
  }
}

/**
 * Restore a snapshot by ID. Takes a pre-restore snapshot of the current file so restore is undoable.
 */
export function restoreSnapshot(
  id,
  { root = defaultSnapshotRoot(), now = Date.now() } = {},
) {
  if (typeof id !== 'string' || !id || !SAFE_ID_RE.test(id)) {
    throw Object.assign(new Error('Invalid snapshot id.'), { status: 400 });
  }
  const metaPath = join(root, `${id}.meta.json`);
  const snapPath = join(root, `${id}.snap`);
  if (!isInsideRoot(root, metaPath) || !isInsideRoot(root, snapPath)) {
    throw Object.assign(new Error('Snapshot path is outside the snapshot store.'), { status: 404 });
  }
  if (!existsSync(metaPath) || !existsSync(snapPath)) {
    throw Object.assign(new Error(`Snapshot "${id}" was not found.`), { status: 404 });
  }

  let meta;
  try {
    meta = JSON.parse(readFileSync(metaPath, 'utf8'));
  } catch {
    throw Object.assign(new Error(`Snapshot "${id}" metadata is unreadable.`), { status: 404 });
  }
  if (!meta?.originalPath || typeof meta.originalPath !== 'string') {
    throw Object.assign(new Error(`Snapshot "${id}" has no original file path.`), { status: 404 });
  }

  const backup = snapshotFile(meta.originalPath, { root, reason: 'pre-restore', now });
  const bytes = readFileSync(snapPath);
  writeAtomic(meta.originalPath, bytes);

  return {
    ok: true,
    id,
    restoredPath: meta.originalPath,
    backupId: backup?.id ?? null,
    sizeBytes: bytes.length,
  };
}
