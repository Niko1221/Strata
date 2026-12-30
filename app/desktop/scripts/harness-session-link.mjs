/**
 * Fallback from POSIX `fs.link()` to atomic `fs.rename()` on filesystems where hard links return
 * `EPERM` / `ENOTSUP` / `EOPNOTSUPP` / `EXDEV` (9p/WSL mounts, FAT/exFAT, some NFS/SMB shares).
 * Preserves exclusive-creation semantics by checking target absence before renaming.
 */
import { patchStagedFile, patchedSource } from './harness-patch.mjs';

export const HARNESS_SESSION_LINK_PATCH = Object.freeze({
  id: 'strata-session-link-eperm-v1',
  package: '@deepseek-ai/dsh-session-persistence-jsonl',
  version: '0.2.1-alpha.3',
  file: 'node_modules/@deepseek-ai/dsh-session-persistence-jsonl/lib/index.js',
  beforeSha256: '973dd78679b2661d6f492343bc22b124ae958aa597d3b36c698a2c650f909984',
});

const IMPORT_OLD = 'import { link, lstat, mkdir, mkdtemp, open, readFile, readdir, realpath, rm, stat, truncate } from "node:fs/promises";';
const IMPORT_NEW = 'import { link, lstat, mkdir, mkdtemp, open, readFile, readdir, realpath, rename, rm, stat, truncate } from "node:fs/promises";\nconst STRATA_LINK_FALLBACK_CODES = new Set(["EPERM", "ENOTSUP", "EOPNOTSUPP", "EXDEV"]);';

const PUBLISH_OLD = `\ttry {
\t\tawait internals.fs.link(staged, currentPath);
\t} catch (error) {
\t\t/* v8 ignore else -- a non-collision filesystem error propagates unchanged. */
\t\tif (isEEXIST(error)) return false;
\t\t/* v8 ignore next -- the filesystem error is already complete. */
\t\tthrow error;
\t}`;

const PUBLISH_NEW = `\ttry {
\t\tawait internals.fs.link(staged, currentPath);
\t} catch (error) {
\t\t/* v8 ignore else -- a non-collision filesystem error propagates unchanged. */
\t\tif (isEEXIST(error)) return false;
\t\tif (error && STRATA_LINK_FALLBACK_CODES.has(error.code)) {
\t\t\ttry {
\t\t\t\tawait internals.fs.lstat(currentPath);
\t\t\t\treturn false;
\t\t\t} catch (statError) {
\t\t\t\tif (statError?.code !== "ENOENT") throw statError;
\t\t\t}
\t\t\tawait (internals.fs.rename ?? rename)(staged, currentPath);
\t\t\tawait syncDirectory(dirname(currentPath), internals);
\t\t\treturn true;
\t\t}
\t\t/* v8 ignore next -- the filesystem error is already complete. */
\t\tthrow error;
\t}`;

const MATERIALIZE_OLD = `\t\tlet linked = false;
\t\ttry {
\t\t\tawait link(tmp, finalPath);
\t\t\tlinked = true;
\t\t} finally {
\t\t\t/* v8 ignore next -- link failure is the TOCTOU/IO race guarded above; not reachable in test */
\t\t\tif (!linked) await rm(tmp, { force: true });
\t\t}`;

const MATERIALIZE_NEW = `\t\tlet linked = false;
\t\ttry {
\t\t\tawait link(tmp, finalPath);
\t\t\tlinked = true;
\t\t} catch (error) {
\t\t\tif (error && STRATA_LINK_FALLBACK_CODES.has(error.code)) {
\t\t\t\tawait this.rejectExistingLog(finalPath, id);
\t\t\t\tawait rename(tmp, finalPath);
\t\t\t\tlinked = true;
\t\t\t} else {
\t\t\t\tthrow error;
\t\t\t}
\t\t} finally {
\t\t\t/* v8 ignore next -- link failure is the TOCTOU/IO race guarded above; not reachable in test */
\t\t\tif (!linked) await rm(tmp, { force: true });
\t\t}`;

const EDITS = [
  [IMPORT_OLD, IMPORT_NEW],
  [PUBLISH_OLD, PUBLISH_NEW],
  [MATERIALIZE_OLD, MATERIALIZE_NEW],
];

export const patchedSessionLinkSource = source => patchedSource('session-link', EDITS, source);

/** Returns the BUNDLE.json entry. */
export const patchStagedHarnessSessionLink = stagedRoot => patchStagedFile('session-link', HARNESS_SESSION_LINK_PATCH, EDITS, stagedRoot);
