/** What a tool result becomes for the model. A long one travels as a preview, made for each request: the session log keeps the original, which result_range reads. */
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, statSync } from 'node:fs';
import { resolve } from 'node:path';
import { countTokens, tokenAt, promptTokensOf } from '../context-budget.mjs';

export const name = 'strata-results';
export const inject = ['tools'];

const RANGE_TOOL = 'result_range';
const MIN_LENGTH = 6144;
const MAX_LENGTH = 256 * 1024;
const MAX_RANGE = 6144;
const SHELL = new Set(['bash', 'pwsh', 'job_output']), ELIGIBLE = new Set([...SHELL, 'read', 'glob', 'grep']);
const cache = new WeakMap();

/** A short name for a result of this session. The id of the call would not do: a provider may give it twice. */
function reference(sessionId, message) {
  return createHash('sha256').update(sessionId).update('\0').update(message.id).digest('hex').slice(0, 20);
}

function subject(call) {
  if (!ELIGIBLE.has(call?.name)) return;
  if (call.name !== 'read') return call.name;
  // Of files only a whole log: no page of it, no source and no document.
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
  // What was spilled, refused, cut or handed over already stays as it is.
  if (/Full (?:formatted|grep|sorted) result stored at:|The complete result could not be saved|\[output truncated|\[sandbox:|\[still running|\(Output capped\.|\(Showing lines |\(line truncated to /i.test(text)) return;
  return text;
}

const TEST_LINE = /^(?:PASS|OK|ok \d+|✓|✔|√|✗|✖|×|FAIL(?:ED)?|not ok|--- (?:PASS|FAIL|SKIP):|=== (?:RUN|PAUSE|CONT)|Passed|Failed|Skipped)\s|\s(?:PASSED|FAILED|SKIPPED)(?:\s+\[\s*\d+%\])?$|\.\.\. (?:ok|FAILED|FAIL|ERROR|ignored|skipped)\b|^\d+\/\d+ Test\s+#\d+:/;
const BUILD_LINE = /^(?:\[\s*\d+(?:\/\d+|%)\]|Compiling |Building |Bundling |Generating |Downloading |Installing |Processing |npm (?:http|info|verbose) |pnpm |Progress: |Successfully installed )/;
const DIAGNOSTIC = /\b(?:fail(?:ed|ure|ures)?|fatal|err|errors?|panic|assertion|traceback|exception|denied|aborted|cancel(?:ed|led)|killed|timeout|timed out|stopped|stderr|signal|exit code|not ok|mismatch)\b|\b\w+(?:Error|Exception)\b|[✗✖✘✕×❌]|^(?:E\s+|# (?:tests|pass|skip|suites)|\[WARN)/i;
const FAILED_FIELD = /"(?:ok|success|passed)"\s*:\s*false\b|"(?:exit_?code|return_?code)"\s*:\s*-?[1-9]|"(?:status|status_?code)"\s*:\s*"?(?:[45]\d\d\b|fail|error)/i;

// The shell patch prints this line itself. It stands behind the last word of a program that ended without a line end.
const PROGRAM = '\\n?\\[a program in this command [^\\]\\n]{1,80}\\]';
const CLOSING = new RegExp(`(?:(?:(?:^|\\n)\\[(?:exit code: -?\\d+|killed by signal: [^\\]\\n]+|timed out after \\d+ms|stopped: [^\\]\\n]+|status: [^\\n]+)\\]|(?:^|\\n)\\[still running after \\d+ms; moved to background job [^\\]\\n]+\\]\\nThe command keeps running [^\\n]*|${PROGRAM})[ \\r]*)+\\s*$`);
// PowerShell ends its line with \r\n, a program with \n. What the command left running, such as a server, can print behind the line and even between the two.
const OWN = new RegExp(`(?:${PROGRAM}\\r\\n){1,2}|(${PROGRAM})((?:[^\\r\\n][^\\n]{0,300}\\n){1,8})\\r(?:\\n|$)`, 'g');
/**
 * The output of a command, and the lines that say how it ended. These always close the result: goal gate, proof, plans, cards and the guard against repeated work read them there.
 * The line of the shell patch may stand anywhere: stderr, notices of the Harness and words of a program that still runs come behind it.
 */
export function splitEnd(text) {
  const close = CLOSING.exec(text.slice(-4000))?.[0] ?? '', body = close ? text.slice(0, -close.length) : text;
  const own = close.includes('[a program in this command ') ? null : [...body.matchAll(OWN)].at(-1);
  const end = ((own ? (own[1] ?? own[0]) + '\n' : '') + close.trim()).trim().replace(/\s*\n/g, '\n');
  return { body: own ? body.slice(0, own.index) + (own.index ? '\n' : '') + (own[2] ?? '') + body.slice(own.index + own[0].length).replace(/\r?\n$/, '') : body, end: end && '\n' + end };
}

/**
 * A background command ends with the exit code of PowerShell, also when a program in it failed: only the output says that. In the detail of the end it
 * reaches those who never see the output: the card, the notice for the model and the goal gate.
 */
function tellEnds(ctx) {
  const settle = ctx.jobs.settle;
  if (typeof settle !== 'function') return;
  ctx.jobs.settle = function (job, outcome, ...rest) {
    let said = null;
    try { said = /\[(a program in this command [^\]\n]+)\]$/.exec(splitEnd(job.ring.readFrom(0).chunks.filter(c => c.channel !== 'stderr').map(c => c.text).join('')).end)?.[1]; } catch { /* another registry: the end alone */ }
    return settle.call(this, job, said ? { ...outcome, detail: outcome.detail ? outcome.detail.replace(/(?=; |$)/, '; ' + said) : said } : outcome, ...rest);
  };
  ctx.on('dispose', () => { ctx.jobs.settle = settle; });
}

const DIFF_FILE = /^diff --(?:git|cc|combined) /;   // the last two: a file of a merge
/** The important rows of a long result, or nothing: then the result stays whole. Without `ref` it does not fit anyway, and the file names of a diff may take all the `room`. */
function preview(full, tool, ref, room = 5400) {
  const shell = SHELL.has(tool), { body: text, end } = shell ? splitEnd(full) : { body: full, end: '' };
  const rows = text.split('\n');
  if (rows.length < 24 || rows.some(line => line.length > MAX_RANGE)) return;
  const search = tool === 'grep' || tool === 'glob';
  const git = shell && DIFF_FILE.test(text) && /^@@+ -[0-9,]+ [-+0-9, ]+ @@/m.test(text);
  if (git && ref && text.length < 24000) return;
  let jsonRows = 0;
  if (shell && text.trimStart().startsWith('[')) {
    try {
      const records = JSON.parse(text);
      if (records.length >= 20 &&
          records.every(row => row && typeof row === 'object' && !Array.isArray(row))) jsonRows = records.length;
    } catch { /* no JSON */ }
  }
  const keep = new Set();
  const limit = Math.min(git ? room : Math.min(room, 5400), text.length * 0.65);
  // Each name stands twice in its row. Once is enough when these rows and a change of each file take too much room; the first and last rows of the diff go then.
  const brief = git && rows.reduce((sum, r) => sum + (DIFF_FILE.test(r) ? r.length + 89 : 0), 700) > Math.min(5400, limit);
  // A name with an umlaut stands in quotes. Of a moved file the new name, unless a folder such as "a b" hides where it begins.
  const show = i => (brief ? rows[i].replace(/^diff --git "?a\/(?:(.+?)"? "?b\/\1|(?!.* "?b\/.* "?b\/).+ "?b\/(.+?))"?\r?$/, '$1$2') : rows[i]);
  let selected = 0, signs = 0;   // the columns for + and - in this hunk: one, in a merge one for each side; none outside
  const select = i => {
    if (i < 0 || i >= rows.length || keep.has(i)) return;
    keep.add(i);
    selected += show(i).length + 4;
  };
  const news = [], marks = [], hunks = [];   // a hunk: which one of its file, its head, its changed rows
  let tests = 0, build = 0, diagnostics = 0, files = 0, inserted = 0, removed = 0, nth = 0;
  for (let i = 0; i < rows.length; i++) {
    const raw = rows[i];
    const clean = raw.includes('\x1b') ? raw.replace(/\x1b\[[0-9;]*m/g, '') : raw;
    const line = (tool === 'read' ? clean.replace(/^\d+: /, '') : clean).trim();
    if (git) {
      if (DIFF_FILE.test(raw)) { signs = 0; files++; nth = 0; select(i); }
      const head = /^@(@+) /.exec(raw);
      if (head) { signs = head[1].length; hunks.push([nth++, i]); }
      if (/^(?:new file |deleted file |(?:rename|copy) from |Binary files |[+-](?:>{7}|<{7}|={7}))/.test(raw)) select(i);
      // Only the place tells a changed line that begins with -- or ++ from the head of a file.
      const sign = /[+-]/.exec(raw.slice(0, signs))?.[0];
      if (sign) { hunks.at(-1).push(i); if (sign === '+') inserted++; else removed++; }
    }
    // grep groups its matches under a path behind an empty line. A match never stands under the path of another file.
    if (tool === 'grep' && !rows[i - 1] && line && /^Line \d+:/.test(rows[i + 1])) { select(i); select(i + 1); }
    if (TEST_LINE.test(line)) tests++;
    else if (BUILD_LINE.test(line)) build++;
    else news.push(i);
    if ((!search && !git && DIAGNOSTIC.test(line)) || (jsonRows && FAILED_FIELD.test(line))) {
      diagnostics++;
      marks.push(i);
      for (let j = i - (jsonRows ? 3 : 1); j <= i + 3; j++) select(j);
    }
    if (!brief && (i < (search ? 12 : 4) || i >= rows.length - 6)) select(i);
    // A dense failure log can never fit.
    if (selected > limit) return;
  }
  if (git) {
    // One change of every file (without the heads of the hunks when not all fit), then of every file its first hunk, its second and so on: the head with two changed lines, then more lines. A head alone tells nothing.
    // Names that fill the room alone: some 3,000 characters more for these changes, else the preview has none.
    const spare = Math.min(5400, limit) - 700, more = Math.max(spare, Math.min(selected + 4 * keep.size + 3000, limit - 700));
    hunks.sort((a, b) => a[0] - b[0]);
    const cost = i => (keep.has(i) ? 0 : rows[i].length + 8), fits = (n, most = spare) => selected + 4 * keep.size + n + 2 < most, first = hunks.filter(h => !h[0] && h.length > 2);   // a diff that was cut may end behind a head
    const heads = fits(first.reduce((n, h) => n + cost(h[1]) + cost(h[2]), 0));
    for (const h of first) if (fits((heads ? cost(h[1]) : 0) + cost(h[2]), more)) { if (heads) select(h[1]); select(h[2]); }
    for (const [from, to] of [[2, 4], [4, 8]]) for (const h of hunks) for (let k = from; k < to && h[k] !== undefined; k++) {
      if (!keep.has(h[1]) && (k > 2 || !fits(cost(h[1]) + cost(h[2])))) break;
      if (k === 2) select(h[1]);
      if (fits(cost(h[k]))) select(h[k]);
    }
  }
  if (!search && !git && !jsonRows) {
    if (tests + build < Math.max(8, rows.length * 0.3)) return;
    // The rest of the room goes to the failure: every row that is neither a test line nor progress, else the rows below each diagnostic, in turn.
    const room = limit - 420, cost = i => keep.has(i) || i >= rows.length ? 0 : rows[i].length + 8, known = new Set(news);
    if (selected + news.reduce((n, i) => n + cost(i), 0) <= room) news.forEach(select);
    else for (let depth = 2; depth <= 60; depth++) for (const i of marks) {
      if (depth <= 9 && /^\s*--- FAIL/.test(rows[i]) && known.has(i - depth) && selected + cost(i - depth) <= room) select(i - depth);
      if (known.has(i + depth) && selected + cost(i + depth) <= room) select(i + depth);
    }
  }
  const label = search ? 'Search' : git ? 'Git diff' : jsonRows ? 'JSON array' : tests > build ? 'Test log' : 'Build log';
  const salient = [...keep].sort((a, b) => a - b).map(i => (i + 1) + ' | ' + show(i));
  const summary = [
    label + ' preview. ' + (rows.length - keep.size) + ' of ' + rows.length + ' result lines omitted.',
    ...(git ? [files + ' files, +' + inserted + ' / -' + removed + '. Inspect each hunk before reviewing a change.'] : []),
    ...(jsonRows ? [jsonRows + ' records. Excerpts are incomplete JSON.'] : []),
    ...(search || git ? [] : ['Potential diagnostic lines: ' + diagnostics + '. Exit status unknown unless explicitly reported.']),
    ...salient,
    ...(ref ? ['For exact original result lines call result_range with ref="' + ref + '" and line (left column).'] : []),
  ].join('\n') + end;
  if (summary.length <= limit) return summary;
}

function projection(message, tool, owner) {
  const hit = cache.get(message);
  if (hit?.owner === owner && hit.tool === tool) return hit.value;
  const text = resultText(message);
  const value = text && preview(text, tool, reference(owner, message));
  // The Harness freezes its messages. A long result without a preview is kept too, or it is searched again for every request.
  if (message.content?.[0]?.text?.length >= MIN_LENGTH && Object.isFrozen(message) &&
      Object.isFrozen(message.content) && Object.isFrozen(message.content[0])) cache.set(message, { owner, tool, value });
  return value;
}

/** The preview that stands in the requests for this result. */
export function storedPreview(session, event) {
  const message = event?.data?.message;
  if (event?.type !== 'tool/result' || session.inheritedEventCount > 0 || !session.id || !Array.isArray(session.log) || !(message?.content?.[0]?.text?.length >= MIN_LENGTH)
      || !session.requestHeader?.()?.tools?.some(t => t.name === RANGE_TOOL && !t.deferLoading)) return;   // the same conditions as projectResults
  const tool = subject(originalCall(session.log, event.seq, 0, message.toolCallId));
  return tool && projection(message, tool, session.id);
}

export function projectResults(options) {
  if (!options?.sessionId || options.purpose || !Array.isArray(options.messages) ||
      !Array.isArray(options.tools) || !options.tools.some(t => t.name === RANGE_TOOL && !t.deferLoading)) return options;
  // Paired in the order of the request: a provider may give the id of a call again in a later turn.
  const calls = new Map();
  let projected;
  for (const [i, message] of options.messages.entries()) {
    if (message.role === 'assistant') {
      calls.clear();
      for (const part of message.content) if (part.type === 'tool-call' && part.id) calls.set(part.id, calls.has(part.id) ? undefined : part);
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
    // The log names the call.
    const seq = links?.[0];
    if (!Array.isArray(links) || !Number.isSafeInteger(seq) || seq < firstOwned || seq >= index) return;
    const call = log[seq];
    if (call?.seq === seq && call.type === 'tool/call' && call.data.callId === id) return call.data;
    return;
  }
  // An older entry without that link: only a call that stands alone in the same batch.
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

const CLOSED = new Set([...ELIGIBLE, 'write', 'edit']);
/** The last state of a line that was redrawn with carriage returns. A return before a line end (also \r\r\n) or at the very end redraws nothing.
 * The search begins only where a line does: from every character of one long line it took minutes, and the whole Harness waited. */
export const redraw = text => text.replace(/(?<![^\n])[^\n]*\r(?=[^\r\n])/g, '');
function ignored(ctx, exec) {
  if (typeof exec.arguments !== 'object' || Array.isArray(exec.arguments)) return '';   // the refusal says so
  const known = CLOSED.has(exec.name) && ctx.tools.get(exec.name, exec.agent)?.parameters?.properties;
  const extra = known ? Object.keys(exec.arguments ?? {}).filter(k => !Object.hasOwn(known, k)) : [];
  return extra.length ? '\n[Ignored, not an argument of ' + exec.name + ': ' + extra.join(', ').slice(0, 200) + '. It has: ' + Object.keys(known).join(', ') + '.' +
    (exec.name === 'grep' && extra.includes('-i') ? ' To ignore upper and lower case start the pattern with (?i).' : '') + ']' : '';
}
function ends(text, budget, tokens) {
  const part = Math.min(budget * 0.4, tokenAt(text, tokens * 0.4)) | 0, back = Math.max(text.length - budget * 0.4, tokenAt(text, countTokens(text) - tokens * 0.4)) | 0;
  // At the end of a line, unless that costs half of the part: a JSON is often one long line.
  const up = text.lastIndexOf('\n', part) + 1, down = text.indexOf('\n', back) + 1;
  const head = text.slice(0, up > part / 2 ? up : part), tail = text.slice(down && down - back < (text.length - back) / 2 ? down : back);
  const middle = text.slice(head.length, text.length - tail.length);
  const errors = middle.split('\n').filter(l => l.length < 400 && DIAGNOSTIC.test(l)).join('\n').slice(0, budget * 0.15);
  return head + '\n[' + middle.length + ' characters omitted' + (errors ? '. Lines in them that look like errors:]\n' + errors.slice(0, tokenAt(errors, tokens * 0.15)) + '\n[end of these lines]' : ']') + '\n' + tail;
}
/** The first matches that fit, each under its file. The last line stays: it says where the Harness keeps the whole result. */
function fitSearch(text, budget) {
  if (text.length <= budget) return text;
  const foot = /\n\n\((?:Full |Showing |The complete )[^\n]*\)$/.exec(text)?.[0] ?? '', room = Math.max(0, budget - foot.length - 130), whole = text.lastIndexOf('\n', room), cut = whole > room / 2 ? whole : room;
  const more = text.slice(cut, text.length - foot.length).split('\n').length - 1;
  return text.slice(0, cut) + (cut === whole ? '' : ' (line truncated)') + (more ? '\n[' + more + ' more lines of this result do not fit. Narrow the pattern or the path to see them.]' : '') + foot;
}
/** The whole lines of a read that fit, and which they are. When not even one fits, its beginning, marked as the tool marks a long line. */
function fitRead(text, budget) {
  const [head, first] = /^<path>[^\n]*<\/path>\n<type>file<\/type>\n<content>\n(\d+): /.exec(text) ?? [];
  if (!first || text.length <= budget) return text;
  const cut = text.lastIndexOf('\n', budget - 130), keep = budget - 175 - head.length, last = Number(/^(\d+): /.exec(text.slice(text.lastIndexOf('\n', cut - 1) + 1, cut))?.[1]);
  if (last) return text.slice(0, cut) + '\n\n(Shortened for this context window. Showing lines ' + first + '-' + last + '. Use offset=' + (last + 1) + ' to continue.)\n</content>';
  return keep > 0 ? fitRead(text.slice(0, head.length + keep) + '... (line truncated to ' + keep + ' chars)' + text.slice(text.indexOf('\n', head.length)), budget) : text;
}
/**
 * The two streams of a shell result. Above 1 MB the shell keeps a stream in a file, and the result holds only its end. Which file, the value of the call and the job say,
 * never the text: a program can print any line. A job drops output earlier, so a stream of it may have no file. A job_output gives only what is new: a job that has printed more than this text shows not all of it.
 */
function streams(ctx, exec, value, text) {
  if (value?.stdout) return ['stdout', 'stderr'].map(name => ({ name, ...value[name], text: redraw(value[name].text) }));
  let truncated = text.includes('[some output was dropped from memory; full output: '), files = [];
  try {
    const { total, spillPaths } = ctx.get('jobs').get(value.jobId ?? value.job.id, exec.agent.id).output;
    truncated ||= !!value.job && total > Buffer.byteLength(value.text);
    if (truncated) files = spillPaths ?? [];
  } catch { /* the job is gone */ }
  const all = '\n' + text;
  const fileOf = name => files.find(f => f.endsWith('-' + name + '.log')), mark = '\n[stderr]\n';
  const at = fileOf('stdout') ? all.indexOf(mark) : all.lastIndexOf(mark);   // when in doubt more goes to the stream without a file: it is saved
  return [['stdout', at < 0 ? text : all.slice(1, at)], ['stderr', at < 0 ? '' : all.slice(at + mark.length)]].map(([name, part]) => ({ name, text: part, truncated, spillPath: fileOf(name) }));
}
/** What an error of the Harness leaves out. */
function wayOn(ctx, exec, text) {
  if (/^(?:bash|pwsh)$/.test(exec.name) && text === 'Error: tool call aborted') return '. What the command did before that stays done.';
  if (exec.name === 'edit' && text.includes('old_string must be a non-empty string')) return '. To make a file or to fill an empty one use write.';
  return exec.name === 'read' && /: binary file$/.test(text) && /\.(?:png|jpe?g|gif|webp)$/i.test(exec.arguments?.file_path) && ctx.tools.get('read_image', exec.agent) ? '. This is a picture: use read_image.' : '';
}
const given = new WeakMap();   // a reply -> what the results of its calls have got: { tokens, calls }
const LEAST = 1500;            // tokens that a long result always gets
/** Runs inside the spill step of the Harness, which calls the other listeners first. `ran`: the calls that were not refused. */
async function fit(ctx, exec, result, next, ran, hide, limits) {
  const decision = await next(), content = decision.content ?? result.content;
  if (decision.kind !== 'accept' || Object.hasOwn(decision, 'value') || exec.parent !== undefined || !(content?.length === 1 || (exec.name === 'read_batch' && content?.length === 2)) || content[0].type !== 'text') return decision;   // read_batch: the second text says what is missing
  const original = content[0].text, session = exec.agent?.session, reply = session?.log?.findLast(e => e.type === 'assistant/message') ?? exec, got = given.get(reply) ?? { tokens: 0, calls: 0 };
  given.set(reply, got); got.calls++;
  // A whole log travels as its preview, when it has one: a page of it would hide the failure. A branch gets no previews.
  const log = exec.name === 'read' && !(session?.inheritedEventCount > 0) && /\.log$/i.test(exec.arguments?.file_path ?? '') && exec.arguments.offset === undefined && exec.arguments.limit === undefined && resultText({ role: 'tool', id: 'log', content });
  const page = exec.name === 'read' && !(log && preview(log, 'read', 'log'));
  let { body: text, end } = SHELL.has(exec.name) ? splitEnd(redraw(original)) : { body: original, end: '' };
  // The text calls every command that ended completed, also one with exit code 7.
  if (exec.name === 'job_list' && result.value?.length) text = result.value.map(j => `${j.id} [${j.kind}] ${j.status}${j.detail ? ', ' + j.detail : ''} \u2014 ${j.label}`).join('\n');
  const search = exec.name === 'grep' || exec.name === 'glob';
  if (session && text.length > LEAST && (exec.name !== 'read' || page)) {
    const route = session.requestHeader?.()?.config;
    const window = (route && (await ctx.get('llm')?.resolveModelInfo(route.provider, route.model).catch(() => null))?.context?.contextWindow) || 128000;
    const limit = limits?.[route?.provider]?.[route?.model], skill = exec.name === 'skill';
    // In tokens a share of the window. In characters at most `most`: 49,000 with the notes stay below the 12,500 tokens (of 4 characters) of dsh-spill-policy, which would put its own line last;
    // up to 40K a read stays below the 8,192 characters of the pruner. A skill gets more, but not more than guardPruner (strata-compaction.mjs) keeps whole: as many characters as a summary starts at tokens.
    const share = page ? 0.15 : skill ? (window > 49152 ? 0.15 : 0.18) : 0.1;
    // The results of one reply share half of the window, in a chat with room no more than is free before a summary: else the next request after many reads is one. One takes half of what is left when each call behind it still gets the least part.
    const usage = reply.data?.usage ?? {}, free = 0.93 * ((limit ?? 0) - promptTokensOf(usage) - (usage.outputTokens ?? 0));
    const behind = Math.max(0, (reply.data?.message?.content?.filter(b => b.type === 'tool-call').length ?? 1) - got.calls), all = free > window / 4 ? Math.min(window / 2, free) : window / 2;
    const tokens = Math.max(LEAST, Math.min(window * share, (all - got.tokens - LEAST * behind) / 2)) - 200, room = tokenAt(text, tokens);
    const most = page ? (window > 40960 ? 61000 : 8000) : skill ? Math.min(49000, limit || 32000) : 49000;
    got.tokens += room < text.length ? tokens : countTokens(text);
    const store = ctx.get('spillStore');
    if (page) text = fitRead(text, Math.min(room, most));
    else if (search) text = fitSearch(text, Math.min(room, most));
    else if (store && Math.min(room, most) < text.length) {
      const save = content => store.saveText({ owner: { sessionId: session.header.id }, source: { kind: 'tool', toolName: exec.name, callId: exec.callId, label: 'result' }, suggestedName: exec.name + '.txt', content }).catch(() => null);
      const whole = text, parts = streams(ctx, exec, result.value, text).filter(s => s.text), kept = parts.filter(s => s.spillPath);
      text = hide(text);   // before the cut, which may go through a key; the file keeps the real text
      const short = preview(text, exec.name, '', Math.min(most - 600, text.length / countTokens(text) * tokens));
      text = short ?? ends(text, most - 600, tokens);
      // A stream without a file is saved, unless all of it stands above.
      const rest = kept.length ? parts.filter(s => !s.spillPath && !text.includes(splitEnd(s.text).body.trim())) : [{ name: 'output', text: whole, truncated: parts.some(s => s.truncated) }];
      const places = kept.length === parts.length ? ['Whole output: ' + kept.map(s => s.spillPath).join(' and ')] : kept.map(s => 'Whole ' + s.name + ': ' + s.spillPath);
      let hint = kept.length ? 'Use read with offset/limit, or grep this path to search within it.' : '';
      for (const s of rest) {
        const saved = await save(s.text);
        places.push(saved ? (s.truncated ? 'The end of the ' : 'Whole ') + s.name + ': ' + saved.locator : 'The whole ' + s.name + ' could not be saved');
        if (saved) hint = saved.retrievalHint;
      }
      if (kept.length && short) hint += ' Above is only the end of the output: its line numbers are not those of the file, and an earlier failure stands only in the file.';
      text += '\n' + places.join('. ') + '.' + (hint && ' ' + hint);
    }
  }
  if (ran.has(exec)) text += ignored(ctx, exec);
  if (result.isError) text += wayOn(ctx, exec, text);
  text = text ? text + end : end.trimStart();
  // Half of an emoji, left by a cut, makes an engine refuse every request with it.
  return text === original ? decision : { ...decision, content: [{ type: 'text', text: text.toWellFormed() }, ...content.slice(1)] };
}

export const REMOVED = '[saved key removed]';
/** Also with escape signs, which a shell or a regular expression takes out again. */
const holdsMark = text => typeof text === 'string' && text.replace(/[\\`]/g, '').includes(REMOVED);
/** Where the Harness (read, grep) and strata-edit-recovery.mjs cut a long line. */
const CUT = /(?=(?: ?\.\.\.)? \(line truncated| \[cut here, )/;
// AUTHOR, KEYCLOAK, SORT_KEY, BYPASS and PASS_THROUGH only contain such a word.
const KEY_WORD = /(?<!(?:\b|_)(?:SORT|PARTITION|PROJECT|UNIQUE|FOREIGN)[_-]?)KEY(?!CLOAK|SPACE|WORD|BOARD|[_-]?VAULT)|TOKEN(?!I[SZ]|S_PER_|_LIMIT$)|SECRET|CREDENTIAL|PASSW|(?<!BY|COM)PASS(?:$|[_\d-](?!THROUGH)|CODE|PHRASE)|PWD(?:$|[_\d-])/i;
const AUTH_WORD = /AUTH(?!OR(?!I[SZ]A))/i;
// The end of a name may say what else the value is (TOKEN_FILE, api_key_env). Who and where (AUTH_USER) say it only beside AUTH: POSTGRES_PASSWORD_SUPERUSER is a password.
const PLAIN_NAME = /(?:NAME|TYPE|METHOD|ENV(?:[_-]?VAR)?|SCOPES?|PREFIX|ALGORITHM|HELPER|PATH|FILE|DIR)$/i;
const AUTH_SETTING = /(?:EMAIL|USER|MODE|LEVEL|REALM|DOMAIN|HOST|PROVIDER|BACKEND|PLUGIN|AUDIENCE|TENANT|SERVER|DATABASE|(?:CLIENT|PROJECT)(?:[_-]?ID)?|APP[_-]?ID|ENVIRONMENT)$/i;
const namesKey = name => !PLAIN_NAME.test(name) && (KEY_WORD.test(name) || (AUTH_WORD.test(name) && !AUTH_SETTING.test(name)));
// Usual defaults that are no secret. The list is decided: no other word, no rule by pattern. strata-local is the app's own placeholder.
const EVERYDAY = new Set('password passwort passwd changeme change-me postgres postgresql admin administrator secret example lm-studio ollama not-needed localhost development default anonymous strata-local'.split(' '));
/** The texts of a saved value that must never be shown. An address, a project name, a folder or a version is no key: the model works with it. */
export const secretParts = (name, value) => partsOf(name, value).filter(v => !EVERYDAY.has(v.toLowerCase()));
/** Known forms of a key inside an address (Alchemy, Telegram, Sentry, tool servers). 32 signs and more must be no word: hexadecimal, or changing between letters, capitals and digits every few signs. The id of a tenant (UUID) and shopdatabase2026dev are none. */
const dense = run => /\d/.test(run) && /[a-z]/i.test(run) && ((run.length >= 32 && /^[0-9a-f]+$/i.test(run)) || (run.match(/[A-Z]*[a-z]+|[A-Z]+|\d+/g).length * 4 >= run.length && (run.length >= 32 || (/[a-z]/.test(run) && /[A-Z]/.test(run)))));
const formsIn = text => [...(text.match(/(?<![a-z0-9])(?:sk-|gh[opsu]_|github_pat_|glpat-|xox[a-z]-|hf_|eyJ)[\w.-]{12,}/g) ?? []), ...(text.match(/[\w-]{32,}/g) ?? []).filter(all => all.match(/[a-z0-9]{10,}/gi)?.some(dense))];
function partsOf(name, value, line = false) {
  // Keys inside an address (?api_key=...) or a connection string (Server=db;Password = ...; or host=db password=...). An empty password= takes nothing from the next setting.
  const inside = [...value.matchAll(/(?:^|[?&;\s])([^=?&;#]{1,60})=(?:\s{1,9}(?!\w+=[^=\s;&]))?("[^"]*"|'[^']*'|[^&;#\s]+)/g)].filter(m => namesKey(m[1].trim())).map(m => m[2].replace(/^["']|["']$/g, '')).filter(v => v.length >= 8);
  if (/^[a-z][a-z0-9+.-]*:\/\//i.test(value)) {
    const each = value.split(/[\s,;|]+(?=[a-z][a-z0-9+.-]*:\/\/)/i); if (each.length > 1) return each.flatMap(v => partsOf(name, v));      // several addresses in one setting
    return [...new Set([/^[^/]+\/\/[^\s/@:]*:([^\s@/]{8,})@/.exec(value)?.[1], ...formsIn(value), ...inside])].filter(Boolean);
  }
  if (value.length < 8 || existsSync(value)) return [];
  // A service account or a list of headers: its names say which values are keys. In API_KEYS={"prod": ...} every field is one.
  if (/^\s*[{[]/.test(value)) try {
    const fields = JSON.parse(value), list = Array.isArray(fields), keys = /(?:KEY|TOKEN|SECRET|PASSWORD)S$/i.test(name);
    const nameOf = k => (list ? name : keys ? name + '_' + k : k === 'value' ? fields.name ?? k : k);
    return [...(namesKey(name) ? [value] : []), ...Object.entries(fields).flatMap(([k, v]) => partsOf(nameOf(k), typeof v === 'string' ? v : JSON.stringify(v)))];
  } catch { /* no JSON */ }
  // Headers as a text ("Authorization: Bearer ..."): each line by its own name.
  const headers = line ? [] : [...value.matchAll(/^[ \t]*([\w-]+): *(\S.*)$/gm)].flatMap(m => partsOf(m[1], m[2].trim(), true));
  // read puts a number before each line: a key of several lines is hidden line by line too.
  if (namesKey(name) || /-----BEGIN [A-Z ]*PRIVATE KEY|^Bearer +\S{8,}$/i.test(value)) return [...new Set([value, ...headers, ...(/^(?:Bearer|Basic|Token) +(\S{8,})$/i.exec(value)?.slice(1) ?? []),
    ...value.split(/\n|\\n/).map(line => line.trim()).filter(line => line.length >= 16 && !line.startsWith('-----'))])];
  const looksLikeOne = /^\S{20,}$/.test(value) && !/^(?:[a-z]:)?[\\/.~]/i.test(value) && value.match(/[a-z0-9]{16,}/gi)?.some(run => /\d/.test(run) && /[a-z]/i.test(run));
  return [...(looksLikeOne ? [value] : []), ...inside, ...headers];
}
/** The same text as JSON holds it, also when the program writes umlauts as \u00e4 or a slash as \/. */
function asWritten(secret) {
  const json = JSON.stringify(secret).slice(1, -1), ascii = json.replace(/[^\x00-\x7f]/g, c => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0'));
  return [secret, ...[json, ascii].flatMap(t => [t, t.replaceAll('/', '\\/')])];
}
/** What the person called each value of a tool server ("GITLAB_TOKEN"): the profile numbers the variables. A value without a name counts as a key. */
export const namesIn = patch => new Map([...patch.matchAll(/"([^"\n]+)": !!js process\.env\.(STRATA_MCP_SECRET_\w+)/g)].map(m => [m[2], m[1]]));
export function savedNames() {
  const at = process.argv.indexOf('--patch') + 1;
  try { return namesIn(at ? readFileSync(process.argv[at], 'utf8') : ''); } catch { return new Map(); }
}

export function apply(ctx, config) {
  ctx.inject?.(['jobs'], tellEnds);
  // A misspelled time limit would block for the full default. A folder that does not exist is reported as a shell that does not exist, and in the background
  // as a job that began. A folder of another computer is not looked at.
  ctx.on?.('tools/pre-execute', (exec, next) => {
    if (exec.name !== 'bash' && exec.name !== 'pwsh' || typeof exec.arguments === 'string') return next();
    const wrong = Object.keys(exec.arguments ?? {}).find(k => /^timeout/i.test(k) && k !== 'timeoutMs'), { workdir } = exec.arguments ?? {}, session = exec.agent?.session;
    if (!wrong && workdir && typeof workdir === 'string' && !/^[\\/]{2}/.test(workdir)) {
      const at = resolve(ctx.get?.('workingDirectory')?.get(session) ?? session?.header?.cwd ?? '.', workdir);
      if (!statSync(at, { throwIfNoEntry: false })?.isDirectory()) return { kind: 'deny', reason: `Nothing was run. There is no folder ${at}, which workdir names.` };
    }
    return wrong ? { kind: 'deny', reason: 'Nothing was run. ' + exec.name + ' has no argument ' + wrong + '. The time limit is timeoutMs, in milliseconds.' } : next();
  });
  const ran = new WeakSet();
  ctx.on?.('tools/execute', (exec, next) => { ran.add(exec); return next(); });
  // A saved key never reaches the model, by whatever way a command found it.
  const names = savedNames();
  const secrets = [...new Set(Object.entries(process.env).filter(([k]) => /^STRATA_(API_KEY_|SEARCH_KEY|MCP_SECRET_)/.test(k)).flatMap(([k, v]) => secretParts(names.get(k) ?? 'KEY', v)).flatMap(asWritten))].sort((a, b) => b.length - a.length);
  // A piece of a key at the cut of a long line goes too: its beginning before the cut, its end where grep shows a line from the middle on.
  const piece = has => { for (const v of secrets) for (let n = v.length - 1; n >= 8; n--) if (has(v, n)) return n; return 0; };
  const hideStart = text => { const n = piece((v, n) => text.endsWith(v.slice(0, n))); return n ? text.slice(0, -n) + REMOVED : text; };
  const hideEnd = (all, head, text) => { const n = piece((v, n) => text.startsWith(v.slice(-n))); return n ? head + REMOVED + text.slice(n) : all; };
  const hide = text => secrets.reduce((t, v) => t.split(v).join(REMOVED), text).split(CUT).map((part, i, all) => (i < all.length - 1 ? hideStart(part) : part)).join('').replace(/^(Line \d+: \.\.\. )(.+)/gm, hideEnd);
  ctx.on?.('tools/post-execute', (exec, result, next) => fit(ctx, exec, result, next, ran, hide, config?.limits));
  // The mark stands for a key: written into a file, by whatever tool, it would destroy that key. Also when no key is saved any more: the chat keeps the mark after the tool server was switched off.
  ctx.on?.('tools/pre-execute', (exec, next) => holdsMark(exec.name === 'write' ? exec.arguments?.content : exec.name === 'edit' ? exec.arguments?.new_string : /^(?:pwsh|bash|mcp__.*)$/.test(exec.name) ? JSON.stringify(exec.arguments) : '')
    ? { kind: 'deny', reason: `Nothing was run or written. "${REMOVED}" in your call stands for a saved secret that is not shown to you. In a file it would replace the real text. Use edit on the other lines and leave this line as it is. A command that needs the key must read it from its file.` } : next());
  // Outermost: what the other listeners add is hidden too.
  if (secrets.length) ctx.on('tools/post-execute', async (exec, result, next) => {
    const decision = await next(), content = decision.content ?? result.content;
    if (decision.kind !== 'accept' || !Array.isArray(content)) return decision;
    const hidden = content.map(b => (b?.type === 'text' ? { ...b, text: hide(b.text) } : b));
    if (hidden.every((b, i) => b?.text === content[i]?.text)) return decision;
    const { value, ...rest } = decision;   // the Harness takes a value or a content, not both
    return { ...rest, content: hidden };
  }, { prepend: true });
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
