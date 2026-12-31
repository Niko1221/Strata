import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  DEFAULT_MAX_AGE_MS,
  listSnapshots,
  pruneSnapshots,
  restoreSnapshot,
  snapshotFile,
} from '../server/agent/snapshot-undo.mjs';

function makeTemp() {
  const base = mkdtempSync(join(tmpdir(), 'strata-snap-test-'));
  const root = join(base, 'snapshots');
  const work = join(base, 'work');
  mkdirSync(work, { recursive: true });
  return { base, root, work };
}

test('snapshotFile deduplicates identical content and captures new versions', () => {
  const { base, root, work } = makeTemp();
  try {
    const file = join(work, 'notes.txt');
    writeFileSync(file, 'v1 content', 'utf8');

    const s1 = snapshotFile(file, { root, reason: 'edit', now: 1_000_000 });
    assert.ok(s1 && s1.id);
    assert.equal(s1.sizeBytes, 10);

    // Same content -> deduplicated (no duplicate snapshot created).
    const s1Dup = snapshotFile(file, { root, reason: 'write', now: 1_001_000 });
    assert.equal(s1Dup.id, s1.id);
    assert.equal(listSnapshots({ root, filePath: file }).length, 1);

    // Changed content -> new snapshot created.
    writeFileSync(file, 'v2 content updated', 'utf8');
    const s2 = snapshotFile(file, { root, reason: 'edit', now: 1_002_000 });
    assert.notEqual(s2.id, s1.id);
    const list = listSnapshots({ root, filePath: file });
    assert.equal(list.length, 2);
    assert.equal(list[0].id, s2.id);
    assert.equal(list[1].id, s1.id);
  } finally {
    rmSync(base, { recursive: true, force: true });
  }
});

test('restoreSnapshot restores bytes and saves a pre-restore backup', () => {
  const { base, root, work } = makeTemp();
  try {
    const file = join(work, 'config.json');
    writeFileSync(file, '{"a":1}', 'utf8');
    const snap = snapshotFile(file, { root, reason: 'edit', now: 2_000_000 });

    writeFileSync(file, '{"a":999}', 'utf8');
    const result = restoreSnapshot(snap.id, { root, now: 2_005_000 });
    assert.equal(result.ok, true);
    assert.equal(readFileSync(file, 'utf8'), '{"a":1}');
    assert.ok(result.backupId);

    // Undo the restore using backupId.
    const undo = restoreSnapshot(result.backupId, { root, now: 2_010_000 });
    assert.equal(undo.ok, true);
    assert.equal(readFileSync(file, 'utf8'), '{"a":999}');
  } finally {
    rmSync(base, { recursive: true, force: true });
  }
});

test('restoreSnapshot rejects traversal IDs and missing snapshots', () => {
  const { base, root } = makeTemp();
  try {
    assert.throws(() => restoreSnapshot('../evil', { root }), err => err.status === 400);
    assert.throws(() => restoreSnapshot('a/b', { root }), err => err.status === 400);
    assert.throws(() => restoreSnapshot('does-not-exist', { root }), err => err.status === 404);
  } finally {
    rmSync(base, { recursive: true, force: true });
  }
});

test('pruneSnapshots removes entries and orphaned files older than 14 days', () => {
  const { base, root, work } = makeTemp();
  try {
    const file = join(work, 'old.txt');
    writeFileSync(file, 'old', 'utf8');
    const now = 10_000_000_000;
    const oldSnap = snapshotFile(file, { root, now: now - DEFAULT_MAX_AGE_MS - 1000 });
    writeFileSync(file, 'fresh', 'utf8');
    const freshSnap = snapshotFile(file, { root, now: now - 1000 });

    const orphan = join(root, 'orphan.snap');
    writeFileSync(orphan, 'orphan', 'utf8');
    const oldDate = new Date(now - DEFAULT_MAX_AGE_MS - 5000);
    utimesSync(orphan, oldDate, oldDate);

    const pruned = pruneSnapshots({ root, now, maxAgeMs: DEFAULT_MAX_AGE_MS });
    assert.equal(pruned.removed, 2);
    assert.equal(existsSync(join(root, `${oldSnap.id}.meta.json`)), false);
    assert.equal(existsSync(orphan), false);
    assert.equal(existsSync(join(root, `${freshSnap.id}.meta.json`)), true);
  } finally {
    rmSync(base, { recursive: true, force: true });
  }
});

test('snapshotFile skips missing files and directories cleanly', () => {
  const { base, root, work } = makeTemp();
  try {
    assert.equal(snapshotFile(join(work, 'missing.txt'), { root }), null);
    assert.equal(snapshotFile(work, { root }), null);
  } finally {
    rmSync(base, { recursive: true, force: true });
  }
});
