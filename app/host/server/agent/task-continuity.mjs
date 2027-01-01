/**
 * The note behind a summary: rules of the person, files and tests, skills. It comes from the log of the chat and the chain of its checkpoints, never from the words of a
 * summary. Of the disk only the times of files that the chat has read (certain).
 */
import { randomUUID } from 'node:crypto';
import { testTotals } from './check-runner.mjs';
import { argsOf, isCheck, jobStarted, speaks, textOf } from './goal-proof.mjs';
import { partsOf } from './progress-guard.mjs';
import { detectExternalChanges, extractObservedFile, shortNames } from './plugins/strata-working-memory.mjs';
import { APP_PROMPT } from './tool-fix.mjs';

const MAX_BYTES = 1536;
/** A skill up to this length stays word for word: the note "load it again" made a model start its review anew after every summary. */
const MAX_SKILL = 2000;
const MAX_NODES = 8192;
const marker = 'strata-task-continuity';
const receipts = new Set(['read', 'edit', 'write', 'bash', 'pwsh', 'job_output']);
const historical = 'Earlier records in this chat only. Use only if this work continues. Newer user messages take precedence. No permission is granted. ';
const verify = 'Verify current files and test results before claiming success or retrying.';
const OTHER = 'Other skills, only for a new task that needs one: ';
const human = data => data?.source?.kind === 'user' && typeof data.source.rpcId === 'string' && data.source.rpcId.length > 0 && !APP_PROMPT.test(data.source.rpcId);
const safeJSON = value => JSON.stringify(value).replaceAll('<', '\\u003c').replaceAll('>', '\\u003e');
const normalize = key => key.trim().toLowerCase().replace(/\s+/gu, ' ');

/** What the host writes around the words of the person (agent-bridge.mjs, `prompt`): news of commands, the earlier talk of a branch or a new session, and saved notes. */
const AROUND = /^(?:\[(?:A restart of the assistant cut off|These ended while you were paused)[^]*?\]\n\n)*(?:Earlier in this conversation \(tool results are not shown\):\n[^]*?\n\nCurrent message:\n)?/;
export const NOTES = /\n\n\[Saved workspace & user memory —[^]*$/, personWords = text => text.replace(AROUND, '').replace(NOTES, '');
// The lines of a message of the person that may be rules. A quoted document or an example is none, and no rule is cut in the middle.
function directions(message, visit) {
  if (!human(message)) return;
  const text = personWords(String(message.content?.find(block => block?.type === 'text')?.text ?? ''));
  if (text.startsWith('Earlier in this conversation, before you were given tools:')) return;   // the words of 0.2.x
  let fence = '';
  const prefix = text.slice(0, 8192);
  // Attached texts and the draft stand in one block, and nothing marks the end of an attachment.
  if (/^[ \t]*File:[ \t]/mu.test(prefix)) return;
  const lines = prefix.split(/\r?\n/u);
  if (prefix.length < text.length) lines.pop();
  for (const raw of lines) {
    // A shorter or different marker inside an example does not close it.
    const marker = /^\s*(`{3,}|~{3,})(.*)$/u.exec(raw);
    if (fence) {
      if (marker?.[1].startsWith(fence) && !marker[2].trim()) fence = '';
      continue;
    }
    if (marker) { fence = marker[1]; continue; }
    if (/^(?: {4}|\t|\s*>)/u.test(raw)) continue;
    if (/^\s*<(?:system-reminder|file|attachment|document)\b/iu.test(raw)) break;
    const line = raw.trim().replace(/^[-*]\s+/u, '');
    if (!line) continue;
    // Only a named field is replaced by a later one. Other rules stay word for word, in their order: no guess about what contradicts what.
    if (/^(?:new task|start over|reset task)\s*(?:$|[.:])/iu.test(line)) visit('reset');
    const keyed = /^(?:(?:requirement|constraint|decision|correction)\s*\[([^\]]{1,48})\]|(?:correction:\s*)?(goal|objective|theme|language|framework|output format|target|deadline|budget|platform))\s*:\s*\S/iu.exec(line);
    // A replacement that is too long for the note still ends the older value.
    if (raw.length > 320 || /[<>]/u.test(line)) {
      if (keyed) visit('item', normalize(keyed[1] ?? keyed[2]));
    } else if (keyed) visit('item', normalize(keyed[1] ?? keyed[2]), line);
    else if (/^(?:goal:|new task:|requirement:|constraint:|decision:|correction:|instead[ ,]|actually[ ,]|(?:please\s+)?(?:always|never|keep|preserve|do not|don't|must|avoid|make sure)\s)/iu.test(line)) {
      visit('item', line, line);
    } else visit('plain', line, line.slice(0, 200));
  }
}

/** The named fields (Requirement [x]:, Goal:) that a message sets, and null when it starts a new task. */
function fieldsOf(message) {
  const found = new Set();
  directions(message, (type, key, line) => { if (type === 'reset') found.add(null); else if (type === 'item' && key !== line) found.add(key); });
  return found;
}

/** Of these requests ({ message, text }, oldest first) the ones that still count: none from before the newest "New task:". `left` is the text without
 * the fields that a later message set anew. The field ends with its sentence, a rule may stand behind it. `anew`: it says "New task:" itself. */
export function stillAsked(requests) {
  const replaced = new Set(), open = [];
  for (const request of requests.toReversed()) {
    const { message, text } = request;
    const old = line => [...fieldsOf({ ...message, content: [{ type: 'text', text: line }] })].some(key => replaced.has(key));
    const left = replaced.size ? text.split('\n').flatMap(line => old(line) ? line.replace(/^[^]*?(?:[.!?](?=\s)|[。！？]|$)\s*/u, '') || [] : line).join('\n').trim() : text;
    const fields = fieldsOf(message);
    if (left) open.unshift({ ...request, left, anew: fields.has(null) });
    if (fields.has(null)) break;
    for (const key of fields) replaced.add(key);
  }
  return open;
}

/** The checks in a command, without the folder, the script or the filter around them: cut at its end, a long command showed a run of one test as "python -m unittest". */
function checksOf(name, command) {
  const parts = partsOf(name, command.replace(/\s[12*&]?>{1,2}\s*[\w./\\:~-]+/g, ' ')).list.map(p => (isCheck(p.head, true) ? p.head : p.text));   // without the file that the output goes to
  const runs = parts.filter(part => isCheck(part, true) && !speaks(part)), text = (runs.join('; ') || command).replace(/[\s<>]+/g, ' ').trim();
  return text.length > 120 ? text.slice(0, 119) + '…' : text;
}

/** What is certain about files and tests, or nothing. In its place the word "verify" made the model read every file and run the tests again after each summary. */
export function certain(session) {
  if (!Array.isArray(session.log)) return '';
  const calls = new Map(), files = new Map(), log = session.log.slice(-2048); let run = null;
  for (const { type, data, time, surfaceOp } of log) {
    if (type === 'tool/call') calls.set(data?.callId, data);
    if (type !== 'tool/result' || surfaceOp?.op === 'replace') continue;   // shortened later: what the model saw has its own time
    const call = calls.get(data?.message?.toolCallId), text = textOf(data?.message);
    if (['bash', 'pwsh'].includes(call?.name)) {
      const totals = isCheck(argsOf(call).command, true) ? testTotals(text) : undefined;
      if (totals !== undefined) run = totals?.ran && !jobStarted(text) ? { time, text: `${totals.pass} passed, ${totals.fail} failed`, command: checksOf(call.name, argsOf(call).command) } : null;   // a check whose result is not known makes the one before it old
    }
    const path = data?.message?.isError ? null : extractObservedFile(data)?.path;
    if (!path || /[\r\n<>]/.test(path)) continue;
    const own = ['edit', 'write'].includes(call?.name) ? time : files.get(path)?.own;
    files.delete(path); files.set(path, { own });
  }
  const same = [], changes = detectExternalChanges(log, same), other = new Set(changes.map(c => c.path));
  const names = keep => shortNames([...files].reverse().filter(([path, f]) => keep(path, f)).map(([path]) => path), session.header?.cwd);   // the newest first
  const say = (words, list) => (list ? `${words}: ${list}. ` : '');
  const known = say('Unchanged since you read them', names((path, f) => !f.own && same.includes(path))) + say('Changed by you', names((path, f) => f.own && !other.has(path)))
    + say('Changed since you last read them, by a command or by somebody else', names(path => other.has(path)));
  const later = run && ([...files.values()].some(f => f.own > run.time) || changes.some(c => !(Date.parse(c.mtime) <= run.time)));
  const tests = run ? `Last run of tests (${run.command}): ${run.text}; ${later ? 'files were changed after it' : 'none of these files was changed since'}. ` : '';
  return known ? known + tests + 'Read only the lines that you need for the next change.' : '';
}

/** The newest list of skills that this chat was given. */
const skillList = session => session.log?.findLast(e => e.type === 'user/message' && e.data?.source?.kind === 'skill-catalog')?.data.source.entries;

/** The name of a skill this result loaded, or null. */
function loadedSkill(event, get) {
  const call = event.sourceEventSeqs?.length ? get(event.sourceEventSeqs[0]) : null;
  if (call?.type !== 'tool/call' || call.data?.name !== 'skill' || event.data?.message?.isError !== false) return null;
  try { const name = JSON.parse(call.data.arguments)?.name; return /^[a-z0-9-]{1,64}$/.test(name) ? name : null; } catch { return null; }
}

/** The names of all skills that this chat loaded or the person started with /name. */
const loadedSkills = session => [...new Set((session.log ?? []).map(e => (e.type === 'tool/result' ? loadedSkill(e, seq => session.eventAt(seq)) : e.data?.source?.kind === 'skill-invocation' ? e.data.source.name : null)).filter(Boolean))];

function receipt(event, get) {
  const { data, sourceEventSeqs } = event;
  const callSeq = sourceEventSeqs?.[0];
  if (!Number.isSafeInteger(callSeq) || callSeq < 0 || callSeq >= event.seq) return null;
  const call = get(callSeq);
  if (call?.seq !== callSeq || call.type !== 'tool/call' || !receipts.has(call.data?.name)
      || typeof call.data.callId !== 'string' || call.data.callId !== data?.message?.toolCallId) return null;
  // That a tool returned does not mean that the command succeeded, and its output or the model's words prove nothing.
  const failed = data.message.isError !== false || data.error;
  const row = { seq: event.seq, tool: call.data.name, status: failed ? 'error or interrupted' : 'returned' };
  const meta = data.meta;
  if (!failed && typeof meta?.path === 'string' && meta.path.length <= 180) {
    if (row.tool === 'read' && Array.isArray(meta.lines) && meta.lines.length && Number.isSafeInteger(meta.lines[0]?.number)
        && meta.lines[0].number > 0) {
      return { ...row, file: meta.path, status: 'read', firstLine: meta.lines[0].number, lineCount: meta.lines.length };
    }
    if (['write', 'edit'].includes(row.tool) && Array.isArray(meta.diffs)) {
      if (row.tool === 'write' && meta.operation === 'create') return { ...row, file: meta.path, status: 'created' };
      if (meta.diffs.length && meta.diffs[0]?.path === meta.path) {
        return { ...row, file: meta.path, status: 'changed', hunks: meta.diffs.length };
      }
    }
  }
  if (['read', 'write', 'edit'].includes(row.tool) && typeof call.data.arguments === 'string' && call.data.arguments.length <= 8192) {
    try {
      const file = JSON.parse(call.data.arguments)?.file_path;
      if (typeof file === 'string' && file.length <= 180) row.file = file;
    } catch { /* an unfinished call names no file */ }
  }
  return row;
}

/**
 * The text of the note, or nothing. Newest first through the tree of checkpoints, also after a restart. Only the links of a checkpoint are followed, so an edit or a branch brings no
 * discarded turn back. `skillsNow`: skill -> its text of this moment, null when it is switched off or gone. Without an entry the text that was loaded counts.
 */
export function taskRecord(session, incoming = [], skillsNow = new Map()) {
  if (session?.inheritedEventCount > 0 || !session?.surface?.nodes?.length
      || typeof session.eventAt !== 'function') return '';
  const get = seq => session.eventAt(seq);
  const keys = new Set(), constraints = [], evidence = [], said = [], skills = new Map(), kept = new Set();
  const loaded = (name, content, old) => { if (!old) kept.add(name); else if (!skills.has(name)) skills.set(name, (content ?? []).map(b => b?.text ?? '').join('').trim()); };
  let hidden = 0, behind = false, listed = false;
  let reset = false, previous = '';
  const scan = (message, seq, old) => {
    const rows = [];
    directions(message, (type, key, text) => {
      if (type === 'reset') { rows.length = 0; reset = true; }
      else rows.push({ key, text, plain: type === 'plain' });
    });
    let room = old && rows.length && hidden++ < 3 ? 200 : 0;
    for (const { key, text, plain } of rows.reverse()) {
      if (plain) {
        if (room >= text.length && !keys.has(key)) { keys.add(key); room -= text.length; said.push({ seq, text }); }
        continue;
      }
      if (constraints.length >= 12) break;
      if (keys.has(key)) continue;
      keys.add(key);
      if (old && text) constraints.push({ seq, text });
    }
  };
  for (let i = incoming.length - 1; i >= 0 && !reset; i--) scan(incoming[i], undefined, false);
  const surface = session.surface.nodes;
  const stack = [{ seqs: surface, at: surface.length - 1, before: Infinity }];
  let left = MAX_NODES;
  while (stack.length && !reset && left-- > 0 && (constraints.length < 12 || evidence.length < 3 || skills.size < 5)) {
    const frame = stack.at(-1);
    if (frame.at < 0) { stack.pop(); continue; }
    const index = frame.at--;
    const seq = frame.seqs[index];
    // Both sides of a replacement must name the same messages: from a torn record nothing is recalled.
    if (frame.links && frame.links[index + 2] !== seq) return '';
    if (!Number.isSafeInteger(seq) || seq >= frame.before || seq < 0) continue;
    const event = get(seq);
    if (event?.seq !== seq) continue;
    const data = event.data;
    const old = stack.length > 1;
    if (event.type === 'user/message') {
      if (data?.source?.kind === 'compact-checkpoint') {
        const summarySeq = event.sourceEventSeqs?.[1];
        if (!Number.isSafeInteger(summarySeq) || summarySeq < 0 || summarySeq !== seq - 1) return '';
        const summary = get(summarySeq);
        if (summary?.type !== 'compaction/summary' || !summary.data?.compactionId
            || summary.data.compactionId !== data.source.compactionId || summary.seq !== summarySeq
            || !Array.isArray(summary.data.shadowedSeqs) || event.sourceEventSeqs.length !== summary.data.shadowedSeqs.length + 2) return '';
        const seqs = summary.data.shadowedSeqs;
        behind = true;
        stack.push({ seqs, links: event.sourceEventSeqs, at: seqs.length - 1, before: summary.seq });
      } else if (!old && data?.source?.kind === marker) {
        previous ||= data.content?.[0]?.text ?? '';
      } else {
        listed ||= !old && data?.source?.kind === 'skill-catalog';
        // A skill the person started with /name is a message, not a tool call.
        if (data?.source?.kind === 'skill-invocation' && /^[a-z0-9-]{1,64}$/.test(data.source.name)) loaded(data.source.name, data.content, old);
        scan(data, seq, old);
      }
    } else if (event.type === 'tool/result') {
      const skill = loadedSkill(event, get);
      if (skill) loaded(skill, data.message.content, old);
      const outcome = old && evidence.length < 3 ? receipt(event, get) : null;
      if (outcome) evidence.push(outcome);
    }
  }
  const picked = [];
  const gone = [...skills].map(([name, text]) => [name, skillsNow.has(name) ? skillsNow.get(name) : text]).filter(([name, text]) => !kept.has(name) && text !== null).slice(0, 5), whole = [];
  for (const [name, text] of gone) if (text && text.length <= MAX_SKILL && whole.join('').length + text.length <= MAX_SKILL * 1.5) whole.push(`Skill ${name}, loaded earlier. These are its instructions, do not load it again:\n${text}`);
  const named = gone.map(([name]) => name).filter(name => !whole.some(w => w.startsWith(`Skill ${name},`)));
  if (named.length) said.unshift({ seq: -1, skillsUsedEarlier: named, note: 'Their instructions are no longer above. Load one again with the skill tool only if you need its words.' });
  const facts = behind && !reset ? certain(session) : '', head = historical + (facts || verify);
  const all = behind && !listed && (incoming.findLast(m => m.source?.kind === 'skill-catalog')?.source.entries ?? skillList(session)) || [], list = all.map(s => s.name).filter(name => !kept.has(name) && !gone.some(([known]) => known === name));
  if (all.length) whole.push(OTHER + (list.slice(0, 40).join(', ') || 'none') + (list.length > 40 ? ` and ${list.length - 40} more` : '') + '.');
  let remaining = MAX_BYTES - Buffer.byteLength(historical + verify);   // file names take nothing from the rules of the person
  for (const entry of [...said, ...constraints, ...(facts ? [] : evidence)]) {
    const bytes = Buffer.byteLength(safeJSON(entry)) + 1;
    if (bytes > remaining) continue;
    remaining -= bytes;
    picked.push(entry);
  }
  if (!picked.length && !whole.length && !facts) return '';
  // The newest lines were chosen first. Told in their old order, or an earlier line would look like a correction.
  const text = [head, ...picked.reverse().sort((a, b) => a.seq - b.seq).map(safeJSON), ...whole].join('\n');
  return previous === text ? '' : text;
}

/**
 * A summary takes the list of skills away, so the Harness gives it again as "changed", with the order to call one before acting: that sent the model back to
 * the start. The note names the same skills, so the same list goes out.
 */
function withoutSameList(session, decision) {
  const again = decision.messages?.find(m => m.source?.kind === 'skill-catalog' && m.source.update);
  if (!again || JSON.stringify(again.source.entries) !== JSON.stringify(skillList(session))) return decision;
  const notes = [...decision.messages, ...session.surface.nodes.map(seq => session.eventAt(seq)?.data)].filter(m => m?.source?.kind === marker);
  return notes.some(m => m.content?.[0]?.text?.includes(OTHER)) ? { ...decision, messages: decision.messages.filter(m => m !== again) } : decision;
}

export function taskContinuity(skillText = async () => undefined) {
  const checked = new WeakSet();
  return {
    refresh(session) { checked.delete(session); },
    async preStep({ agent, signal }, next) {
      const decision = await next();
      const session = agent.session;
      if (decision.kind !== 'enter' || signal.aborted) return decision;
      try {
        if (checked.has(session)) return withoutSameList(session, decision);
        const names = loadedSkills(session), texts = await Promise.all(names.map(name => skillText(name, agent, signal).catch(() => undefined)));
        const text = taskRecord(session, decision.messages, new Map(names.map((name, i) => [name, texts[i]]).filter(([, now]) => now !== undefined)));
        if (signal.aborted) return decision;   // stopped meanwhile: the next step needs its note
        checked.add(session);
        const note = { id: randomUUID(), role: 'user', source: { kind: marker, form: 'recall' }, content: [{ type: 'text', text }] };
        return withoutSameList(session, text ? { ...decision, messages: [note, ...decision.messages] } : decision);
      } catch {
        // The normal checkpoint remains authoritative on unknown log formats.
        return decision;
      }
    },
  };
}
