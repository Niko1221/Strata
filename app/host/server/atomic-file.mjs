// One rule for the small files of the host. They are replaced whole or not at all. A file that another program holds (virus scanner, backup) is
// waited for, then the person is told and nothing is written over it. A damaged file is set aside. A save that fails is tried again until it holds.
import { closeSync, existsSync, mkdirSync, openSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { basename, dirname } from 'node:path';
/** On Windows a rename or a read fails with one of these while another program has the file open. */
export const LOCKED = new Set(['EPERM', 'EACCES', 'EBUSY']);
export const IN_USE = 'Another program is using a file that Strata must write. Wait a moment, then try again.';
const cell = new Int32Array(new SharedArrayBuffer(4));
export function retryLocked(work, forMs = 1000) {
  const end = Date.now() + forMs;
  for (let wait = 10; ; wait = Math.min(wait * 2, 100)) {
    try { return work(); }
    catch (e) { if (process.platform !== 'win32' || !LOCKED.has(e?.code) || Date.now() >= end) throw e; Atomics.wait(cell, 0, 0, wait); }
  }
}
/** A backup program lets others only read a database. SQLite would then open it for reading only, without a word, and it would stay so until Strata ends: it is waited for, then named. */
export function untilWritable(file, forMs = 2000) {
  if (process.platform === 'win32') retryLocked(() => {
    for (const part of ['', '-wal', '-shm']) try { closeSync(openSync(file + part, 'r+')); }
    catch (e) { if (e.code === 'EBUSY') throw Object.assign(e, { message: IN_USE, status: 503 }); }   // the rest does not go away by waiting: SQLite says it
  }, forMs);
}
let patience = 10_000;
/** While the host starts nobody else waits for it, so locked files are waited for up to 10 seconds, all of them together. */
export function atStart(work) {
  const from = Date.now();
  try { return retryLocked(work, patience); } finally { patience = Math.max(1000, patience - (Date.now() - from)); }
}
/** Move a finished temporary file over `to`. */
export const renameRetry = (from, to, forMs) => retryLocked(() => renameSync(from, to), forMs);
const drop = (temp, error) => { try { rmSync(temp, { force: true }); } catch { /* keep the first error */ } throw error; };
/** `prepare(temp)`: what must be true of the new file before it takes the name, for example that only its owner can read it. Waiting does not help when that fails (`unfit`). */
function writeNew(file, text, prepare) {
  const temp = `${file}.new`;
  try { mkdirSync(dirname(file), { recursive: true }); writeFileSync(temp, text, { mode: 0o600, flush: true }); } catch (e) { drop(temp, e); }
  try { prepare?.(temp); } catch (e) { drop(temp, Object.assign(e, { unfit: true })); }
  return temp;
}
export function replaceFile(file, text, { forMs, prepare } = {}) {
  const temp = writeNew(file, text, prepare);
  try { renameRetry(temp, file, forMs); } catch (e) { drop(temp, e); }
}

// ---- what the person is told, once ----
const untold = [];
let deliver = () => false;
export function tell(notice) { if (!deliver(notice)) untold.push(notice); }
/** `fn({ kind: 'damaged' | 'held' | 'unsaved' | 'rules', file, kept?, runs?, rest? })` answers whether a page is open that shows it. Else the next page takes it. */
export function onFileNotice(fn) { deliver = fn; }
export const takeFileNotices = () => untold.splice(0);

/** The parsed file, or null when it does not exist. A file that does not parse, or holds something else, is set aside, never overwritten. */
export function readJsonOrSetAside(file, log = console.error, { wait = retryLocked, parse = JSON.parse, valid = v => v !== null && typeof v === 'object' } = {}) {
  let text;
  try { text = wait(() => readFileSync(file, 'utf8')); } catch (e) { if (e.code === 'ENOENT') return null; throw e; }
  try { const value = parse(text.replace(/^\uFEFF/, '')); if (valid(value)) return value; } catch { /* damaged */ }
  setAside(file, log);
  return null;
}
/** A damaged file gets another name and stays. runs = what could be read of it goes on, with so many open goal lists (goal-rows.mjs). rest: 'part' = its rows that can be read go on, 'again' = it is built again, 'copy' = another copy of it counts. Without all of them the app goes on without it. */
export function setAside(file, log = console.error, forMs, runs, rest) {
  const kept = `${file}.damaged-${Date.now()}`;
  renameRetry(file, kept, forMs);
  log(`[strata] ${file} could not be read. It was kept as ${kept}; Strata ${rest === 'again' ? 'builds it again' : rest === 'copy' ? 'goes on with another copy of it' : rest || runs !== undefined ? 'goes on with what could still be read' : 'goes on without it'}.`);
  tell({ kind: 'damaged', file: basename(file), kept: basename(kept), ...(runs === undefined ? {} : { runs }), ...(rest && { rest }) });
  return kept;
}

// ---- work that a lock or a full disk stopped: again every 2 seconds, and once more when the host ends ----
const late = new Map();
let timer, atExit = false;
function again(forMs) {
  for (const [key, work] of late) try { work(forMs); late.delete(key); } catch { /* next time */ }
  if (!late.size) { clearInterval(timer); timer = undefined; }
}
function later(key, work) {
  late.set(key, work);
  timer ??= setInterval(again, 2000, 0).unref();
  if (!atExit) { atExit = true; process.once('exit', () => again(2000)); }
}
/** Save now, or keep the save: `text()` is asked again each time, so the newest state is written. False: not written yet, and the person was told. */
export function saveOrKeep(file, text, { prepare } = {}) {
  const waiting = late.has(file), temp = `${file}.new`;
  let ready;   // what the finished temporary file holds: while nothing changes a retry only gives it the name
  const work = forMs => {
    const next = text();
    if (ready !== next || !existsSync(temp)) { ready = undefined; writeNew(file, next, prepare); ready = next; }
    renameRetry(temp, file, forMs);
  };
  try { work(waiting ? 0 : 1000); late.delete(file); return true; }
  catch (e) {
    if (e.unfit) throw e;
    if (!waiting) { console.error(`[strata] ${file} could not be saved (${e.code ?? e.message}). It is tried again every 2 seconds.`); tell({ kind: 'unsaved', file: basename(file) }); }
    later(file, work);
    return false;
  }
}

/**
 * A small JSON file that lives in memory. While another program holds it, its content is not known: `get` and `set` throw `held` (a sentence for
 * the person), `known` answers with the empty value, and `onRead` tells when it was read after all.
 */
export function jsonFile(file, { empty, held, valid, prepare, onRead = () => {} }) {
  let value;
  const look = wait => { value = readJsonOrSetAside(file, console.error, { wait, valid }) ?? empty(); };
  const lookAgain = () => { if (value === undefined) { look(work => work()); onRead(); } };
  try { look(atStart); } catch (e) { console.error(`[strata] ${file} could not be read (${e.code ?? e.message}). Nothing is written over it.`); tell({ kind: 'held', file: basename(file) }); later(`read ${file}`, lookAgain); }
  const get = () => { try { lookAgain(); } catch (e) { throw Object.assign(new Error(held), { code: 'file-held', status: 503, cause: e }); } return value; };
  return {
    get, known: () => value ?? empty(),
    set(next) { const before = get(); value = next; try { return saveOrKeep(file, () => JSON.stringify(value, null, 2), { prepare }); } catch (e) { value = before; throw e; } },
  };
}
