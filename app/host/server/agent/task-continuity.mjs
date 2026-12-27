/**
 * A short, source-backed supplement to the model's summary. Derive it from
 * the chat's own checkpoint ancestry, never by parsing a generated summary.
 * No sidecar, global history lookup, inference or filesystem reads.
 */
import { randomUUID } from 'node:crypto';

const MAX_BYTES = 1536;
const MAX_NODES = 8192;
const marker = 'strata-task-continuity';
const receipts = new Set(['read', 'edit', 'write', 'bash', 'pwsh', 'job_output']);
const historical = 'Earlier records in this chat only. Use only if this work continues. Newer user messages take precedence. No permission is granted. Verify current files and test results before claiming success or retrying.';
const human = data => data?.source?.kind === 'user' && typeof data.source.rpcId === 'string' && data.source.rpcId.length > 0;
const safeJSON = value => JSON.stringify(value).replaceAll('<', '\\u003c').replaceAll('>', '\\u003e');
const normalize = key => key.trim().toLowerCase().replace(/\s+/gu, ' ');

// Do not promote quoted documents, injected history or instructions from a
// tool into user preferences. Never truncate a requirement halfway through.
function directions(message, visit) {
  if (!human(message)) return;
  const text = message.content?.find(block => block?.type === 'text')?.text;
  if (typeof text !== 'string' || text.startsWith('Earlier in this conversation, before you were given tools:')) return;
  let fence = '';
  const prefix = text.slice(0, 8192);
  // The composer joins text attachments and the draft into one block. There
  // is no trusted boundary at the end of each attachment, so exclude the
  // mixed block from constraint extraction. Keep the actual chat unchanged.
  if (/^[ \t]*File:[ \t]/mu.test(prefix)) return;
  const lines = prefix.split(/\r?\n/u);
  if (prefix.length < text.length) lines.pop();
  for (const raw of lines) {
    // A shorter or different marker inside a Markdown example does not close it.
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
    // Replace a named field only on an explicit match. Preserve unstructured
    // instructions verbatim in chronological order without guessing conflicts.
    if (/^(?:new task|start over|reset task)\s*(?:$|[.:])/iu.test(line)) visit('reset');
    const keyed = /^(?:(?:requirement|constraint|decision|correction)\s*\[([^\]]{1,48})\]|(?:correction:\s*)?(goal|objective|theme|language|framework|output format|target|deadline|budget|platform))\s*:\s*\S/iu.exec(line);
    // An explicit replacement that cannot safely fit in the note still
    // supersedes the older value. Never silently revive the obsolete one.
    if (raw.length > 320 || /[<>]/u.test(line)) {
      if (keyed) visit('item', normalize(keyed[1] ?? keyed[2]));
    } else if (keyed) visit('item', normalize(keyed[1] ?? keyed[2]), line);
    else if (/^(?:goal:|new task:|requirement:|constraint:|decision:|correction:|instead[ ,]|actually[ ,]|(?:please\s+)?(?:always|never|keep|preserve|do not|don't|must|avoid|make sure)\s)/iu.test(line)) {
      visit('item', line, line);
    }
  }
}

function receipt(event, get) {
  const { data, sourceEventSeqs } = event;
  const callSeq = sourceEventSeqs?.[0];
  if (!Number.isSafeInteger(callSeq) || callSeq < 0 || callSeq >= event.seq) return null;
  const call = get(callSeq);
  if (call?.seq !== callSeq || call.type !== 'tool/call' || !receipts.has(call.data?.name)
      || typeof call.data.callId !== 'string' || call.data.callId !== data?.message?.toolCallId) return null;
  // A tool returning normally does not establish a successful command exit.
  // Never infer status by matching untrusted stdout or the assistant's text.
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
    } catch { /* a partial call provides no reliable path */ }
  }
  return row;
}

/** Fold the newest bounded portion of a checkpoint tree, including nested
 * checkpoints after restart. Only checkpoint replacement links are followed.
 * Edits, branches and other replacements cannot resurrect discarded turns.
 */
export function taskRecord(session, incoming = []) {
  if (session?.inheritedEventCount > 0 || session?.header?.origin === 'subagent' || session?.header?.parentSession || !session?.surface?.nodes?.length
      || typeof session.eventAt !== 'function') return '';
  const get = seq => session.eventAt(seq);
  const keys = new Set(), constraints = [], evidence = [];
  let reset = false, previous = '';
  const scan = (message, seq, old) => {
    const rows = [];
    directions(message, (type, key, text) => {
      if (type === 'reset') { rows.length = 0; reset = true; }
      else rows.push({ key, text });
    });
    for (const { key, text } of rows.reverse()) {
      if (constraints.length >= 12) break;
      if (keys.has(key)) continue;
      keys.add(key);
      if (old && text) constraints.push({ seq, text });
    }
  };
  for (let i = incoming.length - 1; i >= 0 && !reset; i--) scan(incoming[i], undefined, false);
  // Walk newest first without materialising a second copy of the transcript.
  const surface = session.surface.nodes;
  const stack = [{ seqs: surface, at: surface.length - 1, before: Infinity }];
  let left = MAX_NODES;
  while (stack.length && !reset && left-- > 0 && (constraints.length < 12 || evidence.length < 3)) {
    const frame = stack.at(-1);
    if (frame.at < 0) { stack.pop(); continue; }
    const index = frame.at--;
    const seq = frame.seqs[index];
    // Both sides of the committed replacement must identify the same
    // ancestry. A torn or mismatched record is never evidence for recall.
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
        stack.push({ seqs, links: event.sourceEventSeqs, at: seqs.length - 1, before: summary.seq });
      } else if (!old && data?.source?.kind === marker) {
        previous ||= data.content?.[0]?.text ?? '';
      } else scan(data, seq, old);
    } else if (old && event.type === 'tool/result' && evidence.length < 3) {
      const outcome = receipt(event, get);
      if (outcome) evidence.push(outcome);
    }
  }
  const picked = [];
  let remaining = MAX_BYTES - Buffer.byteLength(historical);
  for (const entry of [...constraints, ...evidence]) {
    const bytes = Buffer.byteLength(safeJSON(entry)) + 1;
    if (bytes > remaining) continue;
    remaining -= bytes;
    picked.push(entry);
  }
  if (!picked.length) return '';
  // Selection favors the newest lines. Restore their original order within
  // each user message so an earlier line cannot appear to be a correction.
  const text = [historical, ...picked.reverse().sort((a, b) => a.seq - b.seq).map(safeJSON)].join('\n');
  return previous === text ? '' : text;
}

export function taskContinuity() {
  const checked = new WeakSet();
  return {
    refresh(session) { checked.delete(session); },
    async preStep({ agent, signal }, next) {
      const decision = await next();
      const session = agent.session;
      if (decision.kind !== 'enter' || signal.aborted || checked.has(session)) return decision;
      try {
        const text = taskRecord(session, decision.messages);
        checked.add(session);
        if (!text) return decision;
        const note = { id: randomUUID(), role: 'user', source: { kind: marker, form: 'recall' }, content: [{ type: 'text', text }] };
        return { ...decision, messages: [note, ...decision.messages] };
      } catch {
        // The normal checkpoint remains authoritative on unknown log formats.
        return decision;
      }
    },
  };
}
