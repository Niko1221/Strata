/**
 * Project long, recognized outputs at the model boundary only. The existing session log
 * remains the single source of evidence, including after a restart. No file paths,
 * provider-chosen call IDs, global result registry or extra copies on disk.
 */
import { createHash } from 'node:crypto';

export const name = 'strata-results';
export const inject = ['tools'];

const RANGE_TOOL = 'result_range';
const MIN_LENGTH = 6144;
const MAX_LENGTH = 256 * 1024;
const MAX_RANGE = 6144;
const ELIGIBLE = new Set(['read', 'bash', 'pwsh', 'job_output', 'glob', 'grep']);
const cache = new WeakMap();

// Bind a short reference to this session and the Harness-generated message identity.
// The only data source on lookup is the active agent's own log.
function reference(sessionId, message) {
  return createHash('sha256').update(sessionId).update('\0').update(message.id).digest('hex').slice(0, 20);
}

function subject(call) {
  if (!ELIGIBLE.has(call?.name)) return;
  if (call.name !== 'read') return call.name;
  // Never abstract a targeted range, source file, or arbitrary document.
  let args;
  try { args = JSON.parse(call.arguments); } catch { return; }
  if (typeof args?.file_path === 'string' && /\.log$/i.test(args.file_path) && args.limit === undefined && args.offset === undefined) return 'read';
}

function resultText(message) {
  if (message?.role !== 'tool' || typeof message.id !== 'string' || !message.id || message.isError || message.content?.length !== 1) return;
  const block = message.content[0];
  if (block?.type !== 'text' || typeof block.text !== 'string') return;
  const text = block.text;
  if (text.length < MIN_LENGTH || text.length > MAX_LENGTH || text.includes('\0')) return;
  // Respect an upstream spill, sandbox denial, incomplete capture or hand-off unchanged.
  if (/Full (?:formatted|grep|sorted) result stored at:|The complete result could not be saved|\[output truncated|\[sandbox:|\[still running|\(Output capped\.|\(Showing lines |\(line truncated to /i.test(text)) return;
  return text;
}

const TEST_LINE = /^(?:PASS|OK|ok \d+|✓|✔|√|✗|✖|×|FAIL(?:ED)?|not ok)\s/;
const BUILD_LINE = /^(?:\[\s*\d+(?:\/\d+|%)\]|Compiling |Building |Bundling |Generating |Downloading |Installing |Processing |npm (?:http|info|verbose) |pnpm |Progress: |Successfully installed )/;
const DIAGNOSTIC = /\b(?:fail(?:ed|ure|ures)?|fatal|err|errors?|panic|assertion|traceback|exception|denied|aborted|cancel(?:ed|led)|killed|timeout|timed out|stopped|stderr|signal|exit code|not ok|mismatch)\b|\b\w+(?:Error|Exception)\b|[✗✖✘✕×❌]|^(?:E\s+|# (?:tests|pass|skip|suites)|\[WARN)/i;
const FAILED_FIELD = /"(?:ok|success|passed)"\s*:\s*false\b|"(?:exit_?code|return_?code)"\s*:\s*-?[1-9]|"(?:status|status_?code)"\s*:\s*"?(?:[45]\d\d\b|fail|error)/i;

/** Deliberately conservative. If the diagnostics alone overflow, keep the full input. */
function preview(text, tool, ref) {
  const rows = text.split('\n');
  if (rows.length < 24 || rows.length > 12000 || rows.some(line => line.length > MAX_RANGE)) return;
  const search = tool === 'grep' || tool === 'glob';
  const shell = tool === 'bash' || tool === 'pwsh' || tool === 'job_output';
  const git = shell && text.startsWith('diff --git ') && /^@@ -[0-9,]+ \+[0-9,]+ @@/m.test(text);
  let jsonRows = 0;
  if (shell && text.trimStart().startsWith('[')) {
    try {
      const records = JSON.parse(text);
      if (Array.isArray(records) && records.length >= 20 &&
          records.every(row => row && typeof row === 'object' && !Array.isArray(row))) jsonRows = records.length;
    } catch { /* Preserve unknown and mixed outputs. */ }
  }
  const keep = new Set();
  const limit = Math.min(5400, text.length * 0.65);
  let selected = 0, inHunk = false;
  const select = i => {
    if (i < 0 || i >= rows.length || keep.has(i)) return;
    keep.add(i);
    selected += rows[i].length + 4;
  };
  let tests = 0, build = 0, diagnostics = 0, files = 0, inserted = 0, removed = 0;
  for (let i = 0; i < rows.length; i++) {
    const raw = rows[i];
    const clean = raw.includes('\x1b') ? raw.replace(/\x1b\[[0-9;]*m/g, '') : raw;
    const line = (tool === 'read' ? clean.replace(/^\d+: /, '') : clean).trim();
    if (git) {
      if (rows[i].startsWith('diff --git ')) { files++; inHunk = false; select(i); }
      if (rows[i].startsWith('@@ ')) inHunk = true;
      if (/^(?:@@ |new file |deleted file |rename |Binary files |[+-](?:>{7}|<{7}|={7}))/.test(rows[i])) select(i);
      if (inHunk && rows[i][0] === '+') inserted++;
      if (inHunk && rows[i][0] === '-') removed++;
    }
    // Native grep groups numbered matches under a path following a blank line.
    // Never leave tail matches attached to a different file's header.
    if (tool === 'grep' && !rows[i - 1] && line && /^Line \d+:/.test(rows[i + 1])) select(i);
    if (TEST_LINE.test(line)) tests++;
    else if (BUILD_LINE.test(line)) build++;
    if ((!search && DIAGNOSTIC.test(line)) || (jsonRows && FAILED_FIELD.test(line))) {
      diagnostics++;
      for (let j = i - (jsonRows ? 3 : 1); j <= i + 3; j++) select(j);
    }
    if (i < (search ? 12 : 4) || i >= rows.length - 6) select(i);
    // A dense failure log can never fit. Stop before sorting and copying it.
    if (selected > limit) return;
  }
  if (!search && !git && !jsonRows && tests + build < Math.max(8, rows.length * 0.3)) return;
  const label = search ? 'Search' : git ? 'Git diff' : jsonRows ? 'JSON array' : tests > build ? 'Test log' : 'Build log';
  const salient = [...keep].sort((a, b) => a - b).map(i => (i + 1) + ' | ' + rows[i]);
  const summary = [
    label + ' preview. ' + (rows.length - keep.size) + ' of ' + rows.length + ' result lines omitted.',
    ...(git ? [files + ' files, +' + inserted + ' / -' + removed + '. Inspect each hunk before reviewing a change.'] : []),
    ...(jsonRows ? [jsonRows + ' records. Excerpts are incomplete JSON.'] : []),
    ...(search ? [] : ['Potential diagnostic lines: ' + diagnostics + '. Exit status unknown unless explicitly reported.']),
    ...salient,
    'For exact original result lines call result_range with ref="' + ref + '" and line (left column).',
  ].join('\n');
  if (summary.length <= limit) return summary;
}

function projection(message, tool, owner) {
  const hit = cache.get(message);
  if (hit?.owner === owner && hit.tool === tool) return hit.value;
  const text = resultText(message);
  const value = text && preview(text, tool, reference(owner, message));
  // The pinned runtime deep-freezes messages. Cache rejected long records too,
  // so a late spill marker isn't scanned again on every follow-up.
  if (message.content?.[0]?.text?.length >= MIN_LENGTH && Object.isFrozen(message) &&
      Object.isFrozen(message.content) && Object.isFrozen(message.content[0])) cache.set(message, { owner, tool, value });
  return value;
}

export function projectResults(options) {
  if (typeof options?.sessionId !== 'string' || !options.sessionId || options.purpose || !Array.isArray(options.messages) ||
      !Array.isArray(options.tools) || !options.tools.some(t => t.name === RANGE_TOOL && !t.deferLoading)) return options;
  // Pair calls in request order. Tool call IDs are provider-supplied and may repeat on later turns.
  const calls = new Map();
  let projected;
  for (const [i, message] of options.messages.entries()) {
    if (message.role === 'assistant') {
      calls.clear();
      if (!Array.isArray(message.content)) continue;
      for (const part of message.content) {
        if (part.type === 'tool-call' && typeof part.id === 'string' && part.id) calls.set(part.id, calls.has(part.id) ? undefined : part);
      }
    }
    if (message.role !== 'tool') continue;
    const call = calls.get(message.toolCallId);
    calls.delete(message.toolCallId);
    const tool = subject(call);
    if (!tool || !options.tools.some(t => t.name === tool)) continue;
    const text = projection(message, tool, options.sessionId);
    if (!text) continue;
    projected ??= options.messages.slice();
    projected[i] = { ...message, content: [{ type: 'text', text }] };
  }
  return projected ? { ...options, messages: projected } : options;
}

const unavailable = () => { throw new Error('Result unavailable in this session. Request fresh evidence if safe.'); };

function originalCall(log, index, firstOwned, id) {
  const links = log[index].sourceEventSeqs;
  if (links !== undefined) {
    // Pinned V4 records the exact source even if the provider reuses a call ID.
    const seq = links?.[0];
    if (!Array.isArray(links) || !Number.isSafeInteger(seq) || seq < firstOwned || seq >= index) return;
    const call = log[seq];
    if (call?.seq === seq && call.type === 'tool/call' && call.data.callId === id) return call.data;
    return;
  }
  // Only an unambiguous match in the same batch can serve an older, unlinked entry.
  let match;
  for (let j = index - 1; j >= firstOwned; j--) {
    const prior = log[j];
    if (prior.type === 'assistant/message') break;
    if (prior.type !== 'tool/call' || prior.data.callId !== id) continue;
    if (match) return;
    match = prior.data;
  }
  return match;
}

function range(args, exec, ctx) {
  const { ref, line, count = 20 } = args ?? {};
  if (typeof ref !== 'string' || !/^[0-9a-f]{20}$/.test(ref) || !Number.isSafeInteger(line) || line < 1 ||
      !Number.isSafeInteger(count) || count < 1 || count > 100) throw new Error('Use a result ref, a positive line and a count from 1 to 100.');
  const session = exec.agent?.session;
  if (!session?.id || !Array.isArray(session.log)) unavailable();
  const log = session.log;
  const firstOwned = session.inheritedEventCount ?? 0;
  for (let i = log.length - 1; i >= firstOwned; i--) {
    const event = log[i];
    if (event.type !== 'tool/result') continue;
    const message = event.data?.message;
    if (!(message?.content?.[0]?.text?.length >= MIN_LENGTH) || !message.id || reference(session.id, message) !== ref) continue;
    const tool = subject(originalCall(log, i, firstOwned, message.toolCallId));
    if (!tool || !ctx.tools.get(tool, exec.agent) || !projection(message, tool, session.id)) unavailable();
    const rows = message.content[0].text.split('\n');
    if (line > rows.length) throw new Error('Requested line exceeds the recorded result length of ' + rows.length + '.');
    const end = Math.min(line - 1 + count, rows.length);
    const slice = rows.slice(line - 1, end).join('\n');
    if (slice.length > MAX_RANGE) throw new Error('Range too large. Request fewer lines.');
    return slice;
  }
  unavailable();
}

export function apply(ctx) {
  ctx.tools.register({
    name: RANGE_TOOL,
    description: 'Read original lines of a tool preview in this session. Line starts at 1. Count defaults to 20, max 100.',
    parameters: { type: 'object', additionalProperties: false, required: ['ref', 'line'],
      properties: { ref: { type: 'string' }, line: { type: 'integer' }, count: { type: 'integer' } } },
    output: { schema: { type: 'string' }, render: (_, text) => [{ type: 'text', text }] },
    isConcurrencySafe: () => true,
    async execute(args, exec) {
      exec.signal.throwIfAborted();
      return range(args, exec, ctx);
    },
  });
}
