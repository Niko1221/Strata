/**
 * The person's own rules for every answer (#5084): one plain-text file, `<data>/agent/home/person-rules.md`.
 *
 * In agent mode plugins/strata-rules.mjs puts them into the system prompt. (Up to 0.2.1 the file was called AGENTS.md there, and the Harness
 * dropped it first when a project's own files were large.) The plain chat paths (the local model and an API connection) get the same text
 * through `promptBlock()`. Empty or missing rules add nothing at all, so the system prompt stays byte-identical to the one without this feature and the engine's prompt cache is unaffected.
 *
 * Writes carry the revision the editor read: a save over a file another window changed since is refused (409), never merged silently.
 */
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, statSync } from 'node:fs';
import { basename, join } from 'node:path';
import { atStart, renameRetry, replaceFile, retryLocked, setAside, tell } from './atomic-file.mjs';

/** The Harness plugin's own limit (preset.mjs: agent-instructions maxBytes 65536); the editor keeps to it so agent mode reads all of it. */
export const RULES_MAX_BYTES = 65536;

export class RulesError extends Error {
  constructor(message, status, code) { super(message); this.status = status; this.code = code; }
}

const revisionOf = text => createHash('sha256').update(text, 'utf8').digest('hex').slice(0, 16);

const names = dataDir => ['person-rules.md', 'AGENTS.md'].map(name => join(dataDir, 'agent', 'home', name));
/** Rules that no longer count are kept as .before; a second one gets the time into its name, so none is ever written over. */
function putAside(file, forMs) {
  const kept = file + '.before' + (existsSync(file + '.before') ? '-' + Date.now() : '');
  renameRetry(file, kept, forMs);
  return kept;
}
/**
 * The file with the rules. An AGENTS.md beside it is the copy that rulesBack left. When they differ, somebody went back to 0.2.1 for a while: the newer
 * one counts, the other is put aside and the person is told. Zero bytes are damage of the disk.
 */
export function rulesFile(dataDir) {
  const [file, old] = names(dataDir);
  let kept;
  try {
    atStart(() => {
      const hurt = [file, old].filter(f => existsSync(f) && readFileSync(f).includes(0)), whole = [file, old].some(f => existsSync(f) && !hurt.includes(f));
      for (const f of hurt) setAside(f, undefined, 0, undefined, whole ? 'copy' : undefined);
      if (!existsSync(old)) return;
      if (existsSync(file)) {
        const [now, then] = [file, old].map(f => readFileSync(f, 'utf8'));
        if (now !== then) {
          const newer = statSync(old).mtimeMs > statSync(file).mtimeMs, aside = putAside(newer ? file : old, 0);
          if ((newer ? now : then).trim()) kept = aside;
          if (!newer) return;
        }
      }
      renameRetry(old, file, 0);
    });
  } catch { /* held by another program: the next start moves it. It never stops the host. */ }
  if (kept) tell({ kind: 'rules', file: basename(file), kept });
  return existsSync(file) || !existsSync(old) ? file : old;   // until it is moved the Harness still reads the old name
}
/** At the end of the app, when the Harness is gone: 0.2.1 reads only the old name, so somebody who goes back finds a copy there. */
export function rulesBack(dataDir) {
  const [file, old] = names(dataDir);
  if (!existsSync(file)) return;
  if (existsSync(old) && !readFileSync(old).equals(readFileSync(file))) putAside(old);
  replaceFile(old, readFileSync(file));
}

export function createUserRules({ file }) {
  let cache = null; // { mtimeMs, size, text }

  const held = () => new RulesError('Another program is using the file with your rules. Wait a moment, then try again.', 503, 'file-held');
  /** A file that cannot be read is not an empty one: it throws, so that no rule is saved over the others. */
  function current() {
    try {
      return retryLocked(() => {
        const st = statSync(file);
        if (cache?.mtimeMs !== st.mtimeMs || cache.size !== st.size) cache = { mtimeMs: st.mtimeMs, size: st.size, text: readFileSync(file, 'utf8').replace(/^\uFEFF/, '') };
        return cache.text;
      });
    } catch (e) { if (e.code !== 'ENOENT') throw held(); cache = null; return ''; }
  }

  /** What the editor shows, and the revision a save must name. */
  function read() {
    const text = current();
    return { text, revision: revisionOf(text), bytes: Buffer.byteLength(text, 'utf8'), maxBytes: RULES_MAX_BYTES, path: file };
  }

  /** Save the editor's text. `revision` is the one `read()` gave; a different file on disk now means another window saved first. */
  function write(text, revision) {
    if (typeof text !== 'string') throw new RulesError('The rules must be text.', 400, 'bad-text');
    const normalized = text.replace(/\r\n?/g, '\n');
    if (Buffer.byteLength(normalized, 'utf8') > RULES_MAX_BYTES) throw new RulesError('These rules are too long. Make them shorter than 64 KB, then save again.', 413, 'too-long');
    if (revision !== revisionOf(current())) throw new RulesError('The rules were changed in another window. Close this and open them again to see the newest version.', 409, 'changed');
    try { replaceFile(file, normalized); } catch (e) { if (e.code === 'ENOSPC') throw e; throw held(); }
    cache = null;
    return read();
  }

  /** The block the plain chat paths add after Strata's own prompt: '' when there are no rules, so nothing changes then. */
  function promptBlock() {
    let text;
    try { text = current().trim(); } catch (e) { if (!cache) throw e; text = cache.text.trim(); }   // held right now: the rules as last read
    return text ? `The person you are helping set these rules for every answer:\n${text}` : '';
  }

  return { read, write, promptBlock, file };
}
