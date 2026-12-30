// Session persistence patch (strata-session-link-eperm-v1):
// On POSIX mounts that disallow hard links (9p/WSL, FAT/exFAT, some NFS/SMB shares), fs.link() throws EPERM/ENOTSUP/EXDEV.
// The patch falls back cleanly to atomic fs.rename() while preserving exclusive-creation collision checks.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, linkSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { rename } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { HARNESS_SESSION_LINK_PATCH, patchStagedHarnessSessionLink, patchedSessionLinkSource } from '../../desktop/scripts/harness-session-link.mjs';

const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const original = readFileSync(new URL('./fixtures/dsh-session-persistence-jsonl-0.2.1-alpha.3-index.js.fixture', import.meta.url), 'utf8').replaceAll('\r\n', '\n');

test('the pinned session-persistence-jsonl source matches and patches cleanly once', t => {
  assert.equal(sha256(Buffer.from(original)), HARNESS_SESSION_LINK_PATCH.beforeSha256);
  const patched = patchedSessionLinkSource(original);
  assert.throws(() => patchedSessionLinkSource(patched), /expected exactly one/, 'a second application refuses');
  assert.match(patched, /STRATA_LINK_FALLBACK_CODES/);

  const root = mkdtempSync(join(tmpdir(), 'strata-session-link-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const file = join(root, HARNESS_SESSION_LINK_PATCH.file);
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(file, original);
  writeFileSync(join(root, 'node_modules', '@deepseek-ai', 'dsh-session-persistence-jsonl', 'package.json'), JSON.stringify({ name: HARNESS_SESSION_LINK_PATCH.package, version: HARNESS_SESSION_LINK_PATCH.version }));
  const provenance = patchStagedHarnessSessionLink(root);
  assert.equal(provenance.afterSha256, sha256(readFileSync(file)));
  assert.throws(() => patchStagedHarnessSessionLink(root), /unexpected lib\/index\.js SHA-256/);
});

test('publishCurrentExclusive falls back to atomic rename when link() throws EPERM/ENOTSUP/EXDEV and still detects collisions', async t => {
  const patched = patchedSessionLinkSource(original);
  const start = patched.indexOf('async function publishCurrentExclusive(');
  const end = patched.indexOf('function asError(', start);
  assert.ok(start > 0 && end > start);
  const fnSource = patched.slice(start, end);
  const publishCurrentExclusive = new Function(
    'STRATA_LINK_FALLBACK_CODES', 'isEEXIST', 'dirname', 'syncDirectory', 'rename',
    `${fnSource}\nreturn publishCurrentExclusive;`
  )(new Set(['EPERM', 'ENOTSUP', 'EOPNOTSUPP', 'EXDEV']), e => e?.code === 'EEXIST', dirname, async () => {}, rename);

  const dir = mkdtempSync(join(tmpdir(), 'strata-link-eperm-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));

  for (const code of ['EPERM', 'ENOTSUP', 'EOPNOTSUPP', 'EXDEV']) {
    const staged = join(dir, `staged-${code}.tmp`);
    const target = join(dir, `target-${code}.jsonl`);
    writeFileSync(staged, `hello-${code}`);
    const internals = {
      platform: 'linux',
      fs: {
        link: async () => { throw Object.assign(new Error(`${code}: link not permitted`), { code }); },
        lstat: async p => {
          if (!existsSync(p)) throw Object.assign(new Error('ENOENT'), { code: 'ENOENT' });
          return { isFile: () => true };
        },
        rename,
      },
    };
    const ok = await publishCurrentExclusive(staged, target, internals);
    assert.equal(ok, true, `${code} falls back to rename`);
    assert.equal(readFileSync(target, 'utf8'), `hello-${code}`);
    assert.equal(existsSync(staged), false, 'staged temp moved into place');

    // Existing target must still return false (collision) instead of overwriting!
    const staged2 = join(dir, `staged2-${code}.tmp`);
    writeFileSync(staged2, 'should-not-overwrite');
    const collided = await publishCurrentExclusive(staged2, target, internals);
    assert.equal(collided, false, `${code} detects existing target collision`);
    assert.equal(readFileSync(target, 'utf8'), `hello-${code}`, 'existing file is untouched');
  }

  // Non-fallback error (e.g. ENOSPC) still propagates!
  const stagedErr = join(dir, 'staged-enospc.tmp');
  writeFileSync(stagedErr, 'x');
  await assert.rejects(
    publishCurrentExclusive(stagedErr, join(dir, 'target-enospc.jsonl'), {
      platform: 'linux',
      fs: { link: async () => { throw Object.assign(new Error('no space'), { code: 'ENOSPC' }); }, lstat: async () => {}, rename },
    }),
    /no space/
  );
});

test('materializePosix fallback catches EPERM and renames atomically after rejectExistingLog', async t => {
  const patched = patchedSessionLinkSource(original);
  const start = patched.indexOf('\tasync materializePosix(');
  const end = patched.indexOf('\t/* v8 ignore stop */', start);
  assert.ok(start > 0 && end > start);
  const methodSrc = patched.slice(start, end);
  assert.match(methodSrc, /STRATA_LINK_FALLBACK_CODES\.has\(error\.code\)/);
  assert.match(methodSrc, /await this\.rejectExistingLog\(finalPath, id\);\s+await rename\(tmp, finalPath\);/);

  // Execute the extracted materializePosix body against a failing link() -> EPERM
  const dir = mkdtempSync(join(tmpdir(), 'strata-mat-eperm-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const finalPath = join(dir, 'session.jsonl');
  const tmpFile = join(dir, 'session.tmp');
  let rejected = 0, removed = [];
  const runMat = new Function(
    'STRATA_LINK_FALLBACK_CODES', 'dirname', 'mkdir', 'link', 'rename', 'rm', 'onReject',
    `return class {
      constructor() { this.root = ${JSON.stringify(dir)}; }
      async syncDirPosix() {}
      async rejectExistingLog() { onReject(); }
      async writeSyncedTempFile(_p, content) { return ${JSON.stringify(tmpFile)}; }
      ${methodSrc}
    };`
  )(
    new Set(['EPERM', 'ENOTSUP', 'EOPNOTSUPP', 'EXDEV']),
    dirname,
    async () => {},
    async () => { throw Object.assign(new Error('EPERM: link'), { code: 'EPERM' }); },
    rename,
    async p => { removed.push(p); },
    () => { rejected++; },
  );
  writeFileSync(tmpFile, '{"v":4}\n');
  const inst = new runMat();
  await inst.materializePosix(dir, dir, finalPath, 'sess-1', '{"v":4}\n');
  assert.equal(readFileSync(finalPath, 'utf8'), '{"v":4}\n');
  assert.equal(rejected, 2, 'rejectExistingLog checked before write and again before rename fallback');
});
