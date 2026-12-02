/** Explicit local overrides. Reading never creates a folder or adopts legacy files. */
import { createHash, randomUUID } from 'node:crypto';
import { constants, closeSync, fchmodSync, fstatSync, fsyncSync, lstatSync, mkdirSync, openSync, readSync, realpathSync, renameSync, unlinkSync, writeFileSync } from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';
import { makePrivateDir } from './private-file.mjs';

export const MAX_DOCUMENT_BYTES = 64 * 1024;
export const DOCUMENT_NAMES = Object.freeze(['SOUL.md', 'MEMORY.md']);

export class MemoryDocumentError extends Error {
  constructor(message, status, code) { super(message); this.status = status; this.code = code; }
}
const fail = (message, status = 403, code = 'unsafe-document') => { throw new MemoryDocumentError(message, status, code); };
const comparable = path => process.platform === 'win32' ? path.toLowerCase() : path;
const missing = name => ({ name, exists: false, revision: null, content: '' });
const revisionOf = bytes => createHash('sha256').update(bytes).digest('hex');
const configuredBases = new Map();

function diskFailure(error) {
  if (error instanceof MemoryDocumentError) return error;
  if (['ENOSPC', 'EDQUOT', 'EFBIG'].includes(error?.code)) return new MemoryDocumentError('The disk is full. The document was not saved.', 507, 'disk-full');
  if (['EACCES', 'EPERM', 'EROFS', 'ELOOP'].includes(error?.code)) return new MemoryDocumentError('Strata cannot safely access this document.', 403, 'permission');
  return new MemoryDocumentError('The local document could not be read or saved.', 500, 'document-io');
}
function validName(name) {
  if (!DOCUMENT_NAMES.includes(name)) fail('Choose SOUL.md or MEMORY.md.', 404, 'unknown-document');
}
function regularFile(stat) {
  if (!stat.isFile() || stat.isSymbolicLink() || stat.nlink !== 1) fail('The document must be an ordinary file, without links.');
}
function directory(path) {
  let stat;
  try { stat = lstatSync(path); } catch (error) { if (error.code === 'ENOENT') return false; throw error; }
  if (!stat.isDirectory() || stat.isSymbolicLink() || comparable(realpathSync(path)) !== comparable(resolve(path))) {
    fail('The document folder must be an ordinary local folder, without links.');
  }
  return true;
}
function textOf(bytes) {
  let text;
  try { text = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(bytes); }
  catch { fail('The document must contain valid UTF-8 text.', 422, 'invalid-document'); }
  if (text.includes('\0')) fail('The document must contain text, without null bytes.', 422, 'invalid-document');
  return text;
}

// The operator-configured profile may live below a legitimate relocated/symlinked parent.
// Pin that trusted base once; only the managed folder and its document children refuse links.
function actualBase(dataDir) {
  let candidate = resolve(dataDir);
  const key = comparable(candidate);
  if (configuredBases.has(key)) return configuredBases.get(key);
  const suffix = [];
  for (;;) {
    try {
      const base = resolve(realpathSync(candidate), ...suffix);
      configuredBases.set(key, base);
      return base;
    }
    catch (error) {
      if (error.code !== 'ENOENT') throw diskFailure(error);
      const parent = dirname(candidate);
      if (parent === candidate) fail('The document data folder is unavailable.');
      suffix.unshift(basename(candidate));
      candidate = parent;
    }
  }
}

export function createMemoryDocumentStore({ dataDir, privateDir = makePrivateDir }) {
  if (typeof dataDir !== 'string' || !dataDir) throw new TypeError('A data directory is required.');
  const base = actualBase(dataDir), root = join(base, 'memory-documents');

  function checkRoot(create = false) {
    if (!directory(base)) {
      if (!create) return false;
      let ancestor = dirname(base);
      while (!directory(ancestor)) {
        const parent = dirname(ancestor);
        if (parent === ancestor) fail('The document data folder is unavailable.');
        ancestor = parent;
      }
      mkdirSync(base, { recursive: true, mode: 0o700 });
      directory(base);
    }
    if (!directory(root)) {
      if (!create) return false;
      mkdirSync(root, { mode: 0o700 });
      directory(root);
    }
    // Retry the privacy step even when a prior failed attempt left the folder behind.
    if (create) privateDir(root);
    return true;
  }

  function get(name) {
    validName(name);
    let fd;
    try {
      if (!checkRoot()) return missing(name);
      const path = join(root, name);
      let initial;
      try { initial = lstatSync(path); } catch (error) { if (error.code === 'ENOENT') return missing(name); throw error; }
      regularFile(initial);
      if (initial.size > MAX_DOCUMENT_BYTES) fail('The document is larger than 64 KiB.', 413, 'document-too-large');
      fd = openSync(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
      const opened = fstatSync(fd);
      regularFile(opened);
      if (opened.dev !== initial.dev || opened.ino !== initial.ino) fail('The document changed. Reload it before editing.', 409, 'revision-conflict');
      const buffer = Buffer.alloc(MAX_DOCUMENT_BYTES + 1);
      let size = 0, count;
      while (size < buffer.length && (count = readSync(fd, buffer, size, buffer.length - size, size)) > 0) size += count;
      if (size > MAX_DOCUMENT_BYTES) fail('The document is larger than 64 KiB.', 413, 'document-too-large');
      const after = fstatSync(fd);
      const current = lstatSync(path);
      regularFile(current);
      checkRoot();
      if (current.dev !== opened.dev || current.ino !== opened.ino || after.size !== size || after.mtimeMs !== opened.mtimeMs) {
        fail('The document changed. Reload it before editing.', 409, 'revision-conflict');
      }
      const bytes = buffer.subarray(0, size);
      return { name, exists: true, revision: revisionOf(bytes), content: textOf(bytes) };
    } catch (error) { throw diskFailure(error); }
    finally { if (fd !== undefined) closeSync(fd); }
  }

  function assertRevision(name, revision, deleting = false) {
    if ((revision !== null || deleting) && (typeof revision !== 'string' || !/^[a-f0-9]{64}$/.test(revision))) {
      fail('Use the revision returned when you opened the document.', 400, 'invalid-revision');
    }
    if (get(name).revision !== revision) fail('The document changed. Reload it before editing.', 409, 'revision-conflict');
  }
  function put(name, body) {
    validName(name);
    if (!body || typeof body !== 'object' || Array.isArray(body) || typeof body.content !== 'string' ||
        !Object.hasOwn(body, 'revision') || Object.keys(body).some(key => !['content', 'revision'].includes(key))) {
      fail('Provide document content and its revision.', 400, 'invalid-document');
    }
    const bytes = Buffer.from(body.content, 'utf8');
    if (bytes.length > MAX_DOCUMENT_BYTES) fail('The document is larger than 64 KiB.', 413, 'document-too-large');
    if (textOf(bytes) !== body.content) fail('The document must contain valid Unicode text.', 400, 'invalid-document');
    let temporary;
    try {
      assertRevision(name, body.revision);
      checkRoot(true);
      temporary = join(root, `.${name}.tmp-${randomUUID()}`);
      const fd = openSync(temporary, 'wx', 0o600);
      try {
        if (process.platform !== 'win32') fchmodSync(fd, 0o600);
        writeFileSync(fd, bytes);
        fsyncSync(fd);
      } finally { closeSync(fd); }
      // All mutation is synchronous: another window's request cannot interleave these checks.
      assertRevision(name, body.revision);
      const path = join(root, name);
      renameSync(temporary, path);
      temporary = undefined;
      return get(name);
    } catch (error) { throw diskFailure(error); }
    finally { if (temporary) { try { unlinkSync(temporary); } catch { /* only this write's temporary file */ } } }
  }
  function remove(name, body) {
    validName(name);
    if (!body || typeof body !== 'object' || Array.isArray(body) || Object.keys(body).some(key => key !== 'revision')) {
      fail('Provide the revision of the document to delete.', 400, 'invalid-revision');
    }
    try {
      assertRevision(name, body.revision, true);
      unlinkSync(join(root, name));
      return missing(name);
    } catch (error) { throw diskFailure(error); }
  }
  return { get, put, remove };
}

/** null means no managed override; an explicitly saved empty document remains an override. */
export function readManagedDocument(dataDir, name) {
  const result = createMemoryDocumentStore({ dataDir }).get(name);
  return result.exists ? result.content : null;
}
