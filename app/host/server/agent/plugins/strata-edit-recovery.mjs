import { existsSync, readFileSync, realpathSync, statSync } from 'node:fs';
import { isAbsolute, resolve } from 'node:path';
import { kept } from '../command-texts.mjs';
import { snapshotFile } from '../snapshot-undo.mjs';
import { REMOVED, storedPreview } from './strata-results.mjs';

export const name = 'strata-edit-recovery';
export const inject = ['workingDirectory', 'fs'];

const missingText = /^(?:Error: )?old_string was not found in "([^"\r\n]+)"/u;
const readXmlPath = /<path>([^<\r\n]+)<\/path>\s*<type>file<\/type>/u;
const shownText = /^\n(?:The closest current lines are |new_string is already in the file|"\[saved key removed\]" in old_string)/u;   // what nearest() answers
const guidance = 'Use Read on this file now. If the intended change is already present, verify it. Otherwise build the edit from the current contents and preserve other changes.';

const pathKey = path => {
  let full = resolve(path);
  try { full = realpathSync.native(full); } catch { /* file may not exist yet */ }
  return process.platform === 'win32' ? full.toLowerCase() : full;
};

/** The text of a file. A named pipe is none: reading one never ends, and every chat would wait for it. */
function textOf(file) {
  if (!statSync(file).isFile()) throw new Error('not a regular file');
  return readFileSync(file, 'utf8');
}
/** The same as an edit compares it: without the mark at the start, with plain line ends. */
const plainOf = file => textOf(file).replace(/^\uFEFF/, '').replaceAll('\r\n', '\n');

/** Lines as read counts them: no byte order mark, no line ends, nothing behind the last line end. */
const linesOf = text => { const lines = text.replace(/^\uFEFF/, '').split(/\r?\n|\r$/); if (!lines.at(-1)) lines.pop(); return lines; };

/** A read that shows the file from its first line to its last. A line of the file has its number in front, so none can look like the end. */
const wholeRead = /<content>\n(?:1: [^]*\n\n)?\(End of file - total \d+ lines\)\n<\/content>/;

function batchTexts(text) {
  try { return text.startsWith('[{"range":') ? JSON.parse(text).map(r => r.text) : []; } catch { return []; }
}

const squash = s => s.replace(/^\s*\d+:\s?/, '').replace(/[\u2018\u2019]/g, "'").replace(/[\u201c\u201d]/g, '"').replace(/\s+/g, '');

/** What the file holds now where the missed text was meant to be, or ''. */
export function nearest(file, oldText, newText) {
  try {
    if (statSync(file).size > 2_000_000) return '';
    const text = plainOf(file), lines = text.split('\n'), want = String(oldText).split(/\r?\n/).map(squash);
    while (want.length && !want[0]) want.shift();
    while (want.length && !want.at(-1)) want.pop();
    if (!want.length) return '';
    const flat = lines.map(squash), fresh = String(newText ?? '').replace(/\r\n/g, '\n'), stays = new Set(fresh.split('\n').map(squash));
    const size = Math.min(want.length, 12), closest = not => {
      let best = -1, score = 0;
      for (let i = 0; i < flat.length; i++) {
        let hit = 0;
        for (let k = 0; k < size; k++) if (want[k] && want[k] === flat[i + k]) hit += not?.has(i + k) ? -size : 1;
        if (hit > score) { score = hit; best = i; }
      }
      return [best, score];
    };
    let [best, score] = closest(), done = '';
    // Done already: the new text is there and the lines that it takes away are not. A text like "}" stands everywhere and proves nothing, so
    // short lines count as left only when more than half of them stand together at the closest place.
    const gone = want.map(l => l && !stays.has(l)), near = gone.slice(0, 12), there = near.filter((is, k) => is && best >= 0 && want[k] === flat[best + k]).length;
    const left = there * 2 > near.filter(Boolean).length || want.some((l, k) => gone[k] && l.length >= 8 && flat.includes(l));
    const parts = fresh.trim().length >= 8 && !left ? text.split(fresh) : [];
    if (parts.length > 1) {
      const count = text => text.split('\n').length - 1, taken = new Set(); let line = 0;   // the lines where new_string stands
      for (const part of parts.slice(0, -1)) { line += count(part); for (let k = count(fresh.trimEnd()); k >= 0; k--) taken.add(line + k); line += count(fresh); }
      done = 'new_string is already in the file, at line ' + (count(parts[0]) + 1) + '. If that is the place you meant, verify it instead of editing again.';
      // More than half of the old lines stand at another place too, and no more of them here: the edit may have been meant for that place.
      const [other, hits] = closest(taken);
      if (hits < score || hits * 2 <= want.slice(0, 12).filter(Boolean).length || String(oldText).includes(REMOVED)) return done;
      best = other; done += ' If not:\n';
    }
    if (String(oldText).includes(REMOVED) && !text.includes(REMOVED)) return `"${REMOVED}" in old_string stands for a saved secret that is not shown to you, so the file holds another text there. Use edit on the other lines and leave this line as it is.`;
    if (best < 0) return '';
    return done + 'The closest current lines are (number, tab, text):\n' + lines.slice(best, best + Math.min(want.length, 12)).map((l, k) => `${best + k + 1}\t${l.length > 400 ? l.slice(0, 400) + ' [cut here, the line goes on]' : l}`).join('\n') + '\nCopy old_string exactly from the text after the first tab.';
  } catch { return ''; }
}

/** One walk over the log. `steps`: what this session saw and did of the file since it last saw or wrote all of it (null: never), see viewOf.
 * `missed`: an edit did not find its text and the file was not read or edited since; 'shown' when the answer held the current lines, else 'read'.
 * `changed`, `said`: where in the log its last own change of the file and the last reply of the model stand. */
function historyOf(session, target) {
  const calls = new Map(), here = kept(path => typeof path === 'string' && isAbsolute(path) && pathKey(path) === target); let steps = null, missed = '', changed = -1, said = -1;
  // Only what the model was shown counts: a line that read cut, a hidden key and a shortened read look different in the text, not in meta.
  const look = text => { missed = ''; if (!steps || wholeRead.test(text)) steps = []; steps.push(text); };
  for (const [i, event] of session.log.entries()) {
    const { type, data } = event;
    if (type === 'assistant/message') said = i;
    if (type === 'tool/call') calls.set(data?.callId, data);
    if (type !== 'tool/result' || event.surfaceOp?.op === 'replace') continue;   // the shortened copy of an old result is no new look at the file
    const { meta, message } = data ?? {}, call = calls.get(message?.toolCallId);
    const texts = (Array.isArray(message?.content) ? message.content : []).map(part => part?.text).filter(text => typeof text === 'string');
    if (message?.isError === true) {
      if (call?.name === 'edit' && here(texts.map(text => missingText.exec(text)?.[1]).find(Boolean))) missed = texts.some(text => shownText.test(text)) ? 'shown' : 'read';
    } else if (call?.name === 'read_batch') {
      for (const text of batchTexts(texts[0])) if (here(readXmlPath.exec(text)?.[1])) look(text);
    } else if (['read', 'edit', 'write'].includes(call?.name) && here(meta?.path)) {
      if (call.name === 'read') { look(storedPreview(session, event) ? '' : texts[0] ?? ''); continue; }   // a whole log travels as a preview
      missed = ''; changed = i;
      if (call.name === 'write') steps = [{ call }];
      else (steps ??= []).push({ call, diffs: meta.diffs ?? [] });
    }
  }
  return { steps, missed, changed, said };
}

/** The file as this session believes it is: line number -> text. A line that it was never shown is not in it. */
function viewOf(steps) {
  let view = new Map();
  for (const step of steps) {
    if (typeof step === 'string') for (const row of step.split('\n')) { const number = /^(\d+): /.exec(row); if (number) view.set(Number(number[1]), row.slice(number[0].length)); }
    else if (step.diffs) view = replayed(view, step.call) ?? edited(view, step.diffs);
    else try { view = new Map(linesOf(JSON.parse(step.call.arguments).content).map((line, i) => [i + 1, line])); } catch { /* unreadable: nothing is known */ }
  }
  return view;
}

/** An own edit in the view: the same replacement as on disk. Nothing when the view does not hold the old text, or more than once. */
function replayed(view, call) {
  try {
    const { old_string, new_string } = JSON.parse(call.arguments); let last = 0;
    for (const n of view.keys()) if (n > last) last = n;
    const parts = (Array.from({ length: last }, (_, i) => view.get(i + 1) ?? '\0').join('\n') + '\n').split(old_string.replace(/\r\n/g, '\n'));   // \0: a line that was never shown
    if (parts.length === 2) return new Map(linesOf(parts.join(new_string)).map((line, i) => [i + 1, line]).filter(([, line]) => !line.includes('\0')));
  } catch { /* unreadable arguments: the diff is left */ }
}

/** The same from the diff, for a place that was not shown in full or that somebody else changed. The diff has three lines around each changed place, but no line
 * number: it is where most of its old lines are. */
function edited(view, diffs) {
  const numbers = new Map(diffs.flatMap(d => d.oldText?.split('\n') ?? []).filter(line => line.trim()).map(line => [line, []])), moves = [], next = new Map(); let from = 1, shift = 0;
  for (const [n, line] of view) numbers.get(line)?.push(n);
  for (const { oldText, newText } of diffs) {
    const old = oldText?.split('\n') ?? [], fresh = newText.split('\n'); let place = 0, score = 0;
    for (const start of new Set(old.flatMap((line, k) => (numbers.get(line) ?? []).map(n => n - k)))) {
      if (start < from) continue;
      const hits = old.reduce((sum, line, k) => { const now = view.get(start + k); return sum + (now === undefined ? 0 : now === line ? 1 : -1); }, 0);
      if (hits > score) { place = start; score = hits; }
    }
    if (!place) continue;   // it was never shown
    const left = new Map();
    old.forEach((line, k) => { if (left.has(line)) left.get(line).push(place + k); else left.set(line, [place + k]); });
    const stays = fresh.map(line => left.get(line)?.shift());
    // A new line is known when the lines that go were: an edit may change one word of a line that was never shown in full.
    const known = [...left].every(([line, at]) => at.every(n => view.get(n) === line));
    fresh.forEach((line, k) => { const now = stays[k] ? view.get(stays[k]) : known ? line : undefined; if (now !== undefined) next.set(place + shift + k, now); });
    from = place + old.length; shift += fresh.length - old.length;
    moves.push({ place, from, shift });
  }
  for (const [n, line] of view) { const move = moves.findLast(m => m.place <= n); if (!move) next.set(n, line); else if (n >= move.from) next.set(n + move.shift, line); }
  return next;
}

/** What this write would undo: lines of the file that this session never saw, and lines that were taken out since it saw them. `lines` names each of them, `why`
 * shows the first five. A long one is not cut: half of a saved key would not be recognised and hidden. */
function losses(file, view, content) {
  let now;
  try { now = linesOf(textOf(file)); } catch (error) { return error.code === 'ENOENT' ? { lines: [] } : { lines: ['?'], why: 'This file could not be compared with what you have read.\n' }; }
  const count = lines => { const n = new Map(); for (const line of lines) n.set(line, (n.get(line) ?? 0) + 1); return n; };
  const seen = count(view.values()), stays = count(linesOf(content)), met = new Map(), lost = [], back = []; let unread = 0;
  for (const [i, line] of now.entries()) {
    const n = (met.get(line) ?? 0) + 1;
    met.set(line, n);
    if (n <= (seen.get(line) ?? 0)) continue;
    unread++;
    if (line.trim() && n > (stays.get(line) ?? 0)) lost.push([line, i + 1 + '\t']);
  }
  for (const [line, n] of stays) if (line.trim()) for (let k = met.get(line) ?? 0; k < Math.min(n, seen.get(line) ?? 0); k++) back.push([line, '', k]);
  const show = list => list.slice(0, 5).map(([line, number]) => number + (line.length > 300 ? `(a line of ${line.length} characters)` : line) + '\n').join('') + (list.length > 5 ? `(${list.length - 5} more)\n` : '');
  return { lines: [...lost.map(([line, number]) => '-' + number + line), ...back.map(([line, , copy]) => '+' + copy + '\t' + line)],
    why: (lost.length ? `You have read ${now.length - unread} of the ${now.length} lines of this file as it is now, and this write would drop ${lost.length} that you have not seen in full:\n${show(lost)}` : '')
      + (back.length ? `This write would bring back lines that are no longer in the file (${back.length}):\n${show(back)}` : '') };
}

/** An old_string that stands in the file as often as the call wants it proves that the model has seen that place, for example with a command. Fewer than 3 visible characters prove nothing. */
function provesSeen(file, { old_string: old, replace_all: all } = {}) {
  if (typeof old !== 'string' || old.replace(/\s/g, '').length < 3) return false;
  try {
    const parts = plainOf(file).split(old.replaceAll('\r\n', '\n')).length - 1;
    return parts === 1 || (parts > 1 && all === true);
  } catch { return false; }
}

export function apply(ctx) {
  // The Harness lets an edit through only after a read of the file as it is now. A place that was seen in another way is enough: nothing else in the file changes.
  // The gate asks the same question before it asks the person. A write still needs the read.
  const stale = new WeakSet();   // edits of a file that had changed since its last read
  ctx.on('fs/edit-intent', async (target, exec, next) => {
    let seen, refusal;
    try { seen = await next(); } catch (error) { if (!['FS_NOT_OBSERVED', 'FS_NOT_FOUND'].includes(error?.code)) throw error; refusal = error; }
    if (refusal || seen) {
      const now = await ctx.fs.stat(target, exec?.signal);
      if (now && now.version !== seen?.version && exec?.name === 'edit' && provesSeen(ctx.fs.processPath(target), exec.arguments)) {
        if (seen) stale.add(exec);
        return { version: now.version };
      }
    }
    if (refusal) throw refusal;
    return seen;
  }, { prepend: true });
  const warned = new WeakMap();   // session -> Map(file -> { lines: what the refusals named, at: where the log ended then })
  ctx.on('tools/pre-execute', (exec, next) => {
    const session = exec.agent?.session;
    const file = exec.arguments?.file_path;
    if (!session || !['edit', 'write'].includes(exec.name) || typeof file !== 'string' || !file.trim() || exec.signal.aborted) return next();
    const target = pathKey(resolve(ctx.workingDirectory.get(session), file));
    const { steps, missed, changed, said } = historyOf(session, target);
    if (missed && existsSync(target) && (missed !== 'shown' || exec.name !== 'edit') && !(exec.name === 'edit' && provesSeen(target, exec.arguments))) return { kind: 'deny', reason: 'A previous edit could not find its original text. ' + guidance };
    const { content } = exec.arguments;
    if (exec.name === 'write' && steps && typeof content === 'string') {
      if (!warned.has(session)) warned.set(session, new Map());
      const asked = warned.get(session), before = asked.get(target), told = before?.at > changed ? before : { lines: new Set(), at: -1 };   // an own change of the file ends it
      const { lines, why } = losses(target, viewOf(steps), content);
      // Sent again it is meant so, also with other words, but only for lines that were named and only after the model has read the refusal.
      if (lines.some(line => !told.lines.has(line)) || (lines.length && told.at > said)) {
        asked.set(target, { lines: new Set([...told.lines, ...lines]), at: session.log.length });
        return { kind: 'deny', reason: why + 'Nothing was written. Use edit to change a part, or read the file and keep what is still needed. If the whole file must be replaced, send the same write again.' };
      }
    }
    if (existsSync(target)) {
      snapshotFile(target, { reason: exec.name });
    }
    return next();
  });

  ctx.on('tools/post-execute', async (exec, result, next) => {
    const decision = await next(), more = text => ({ ...decision, content: [...(decision.content ?? result.content), { type: 'text', text: '\n' + text }] });
    if (decision.kind !== 'accept') return decision;
    if (!result.isError && !Object.hasOwn(decision, 'value')) {
      if (stale.has(exec)) return more('The file had changed since you last read it. Only this text was replaced. Read the file again before you rely on its other lines.');
      const line = exec.name === 'write' && exec.arguments?.content, size = typeof line === 'string' && /^[^\r\n]+$/.test(line) ? [...line].length : 0;
      // Asked for "no newline", a model was not sure about it and wrote the same file once more. So the answer says what a file of one line holds.
      if (size) return { ...decision, content: (decision.content ?? result.content).map(part => part.type === 'text' ? { ...part, text: part.text.replace(/^(?:Created|Updated) file$/m, `$& (${size} character${size === 1 ? '' : 's'}, no line break)`) } : part) };
    }
    if (!result.isError) return decision;
    const file = exec.name === 'edit' && !exec.signal.aborted && missingText.exec(result.error?.message)?.[1];
    return file ? more((isAbsolute(file) && nearest(file, exec.arguments?.old_string, exec.arguments?.new_string)) || guidance) : decision;
  });
}
