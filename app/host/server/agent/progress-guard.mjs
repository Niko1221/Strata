import { createHash } from 'node:crypto';
import { isReadOnlyShell } from './plugins/strata-gate.mjs';
import { searchLimited } from './turn-guard.mjs';

const RECENT_RESULTS = 64;
const REPEATED_RESULT_LIMIT = 4;
const STEPS_WITHOUT_PROGRESS = 12;
const NOTES_ONLY = new Set(['get_goal', 'todo_write']);   // reading the goal or writing a list is not a result
const WAIT_LIMIT_MS = 60 * 60_000;       // a job that says nothing new may be waited for this long,
const WAIT_LIMIT = 120;                  // and this many times
const HELD_MS = 30_000;                  // a turn kept open this long after its last step waited for a command (plugins/strata-hold.mjs)
const SILENT_MS = 15 * 60_000;           // a model server that takes the request and never answers: so long, over all tries of a step
const OWN_SERVER_MS = 60 * 60_000;       // the idle limit of an own server (profile.mjs): it may read for longer, the watchdog knows whether it still works
const SAME_CALL_LIMIT = 40;             // one quick call again and again, whatever it returns
const SAME_CALL_QUICK_MS = 10_000;
const ANSWER_WINDOW = 16_384;
const THINKING_WINDOW = 8192;
const THINKING_CHECK_EVERY = 768;
const TEST_REPORTERS = [
  {
    command: /^node(?:\.exe)?[ \t]+--test(?:[ \t]|$)/i,
    timing: [
      /^([ \t]*[✔✖﹣] .*) \(\d+(?:\.\d+)?ms\)(?=[ \t]*$)/gmu,
      /^([ \t]*(?:(?:#|ℹ) duration_ms|duration_ms:)[ \t]+)\d+(?:\.\d+)?(?=[ \t]*$)/gmu,
    ],
  },
  {
    command: /^(?:pytest(?:\.exe)?|python(?:\.exe)?[ \t]+-m[ \t]+pytest)(?:[ \t]|$)/i,
    timing: [
      /^([ \t]*(?:=+[ \t]+)?\d+ (?:passed|failed|skipped|xfailed|xpassed|errors?|warnings?|deselected)(?:, \d+ (?:passed|failed|skipped|xfailed|xpassed|errors?|warnings?|deselected))* in )\d+(?:\.\d+)?s(?=[ \t=]*$)/gmu,
    ],
  },
  {
    command: /^ctest(?:\.exe)?(?:[ \t]|$)/i,
    timing: [
      /^([ \t]*\d+\/\d+[ \t]+Test[ \t]+#\d+:.*(?:Passed|Failed|Timeout|Not Run)[ \t]+)\d+(?:\.\d+)? sec(?=[ \t]*$)/gmu,
      /^([ \t]*Total Test time \(real\)[ \t]*=[ \t]*)\d+(?:\.\d+)? sec(?=[ \t]*$)/gmu,
    ],
  },
];

/** The signs of a command: redirections that keep nothing (they change neither a file nor the exit code), a line that goes on, an escaped sign, texts, comments, what separates. */
const SIGNS = { bash: /(?<=\s)[12&]?>{1,2}\s*(?:\/dev\/null|&1)(?=$|[\s;|&)])|\\\r?\n|\\[^]|'[^']*'|"(?:[^"\\]|\\[^])*"|(?<![^\s;&|(])#[^\n]*|&&|\|\||[^]/g,
  pwsh: /(?<=\s)[12*]?>{1,2}\s*(?:\$null|&1)(?=$|[\s;|&)])|(?<=\s)`\r?\n|`[^]|'[^']*'|"(?:[^"`]|`[^])*"|(?<![^\s;&|(])#[^\n]*|&&|\|\||[^]/gi };
/** Texts over several lines that a program only gets, such as the message of a commit: "$(cat <<'EOF' ... EOF)" and @' ... '@. Not when a shell or another program gets them to run. */
const TOLD = /\$\(\s*cat\s+<<-?\s*(["']?)(\w+)\1\r?\n([^]{0,4000}?)\n[ \t]*\2\s*\)|@(["'])\r?\n([^]{0,4000}?)\n\4@/g, RUNS = /\b(?:(?:ba|da|z)?sh|eval|iex|invoke-expression|powershell|pwsh|cmd|node|python\d?|xargs)\b/i;
/** What cat or tee writes into a file: "cat > README.md <<'EOF' ... EOF". No program runs it, so its lines are no commands. */
const WRITTEN = /((?:^|[\n;&])\s*(?:tee\b|cat\b(?=[^\n]*>))[^\n|<(]*<<-?\s*(["'\\]?)(\w+)\2[^\n|(]*)\n([^]{0,20000}?)\n[ \t]*\3(?=\s|$)/g;
const withoutWritten = command => (command.includes('<<') ? command.replace(WRITTEN, (all, line, quote, end, body) => (quote || !/\$\(|`/.test(body) ? line : all)) : command);
const withoutTold = command => (!/<<|\n["']@/.test(command) || RUNS.test(command.replace(TOLD, '')) ? command : command.replace(TOLD, (all, quote, end, body, sign, text) => (quote || sign === "'" || !/\$\(|`/.test(body ?? text) ? (end ? 'text' : "''") : all)));
/**
 * The parts of a shell command: { text, sign: what stands in front (; && || or a line end), head and tail: before and behind its first pipe }. `odd`: more than programs one after the other
 * and pipes: a bracket, a file that is written, something beside it, a command inside a text. What such a command does, and what its end tells, is not known.
 */
export function partsOf(name, command) {
  const bash = name === 'bash', whole = withoutTold(withoutWritten(String(command ?? ''))), list = [{ text: '', sign: '' }]; let odd = whole.length > 20_000;
  for (const [s] of whole.slice(0, 20_000).matchAll(bash ? SIGNS.bash : SIGNS.pwsh)) {
    const at = list.at(-1), quoted = s.length > 1 && /^["']/.test(s);
    if (/^(?:;|\n|&&|\|\|)$/.test(s)) { list.push({ text: '', sign: s }); continue; }
    if (s.length > 1 && !quoted && /^(?:#|[12*&]?>|[\\`]\r?\n)/.test(s)) { at.text += ' '; continue; }
    if (s === '|') at.head ??= at.text;
    else if (quoted ? s[0] === '"' && (bash ? /\$\(|`/ : /\$\(/).test(s) : /^["'(){}<>`]$/.test(s) || (s === '&' && (bash || at.text.trim() !== ''))) odd = true;
    at.text += s;
  }
  return { list: list.map(({ text, sign, head }) => ({ text: text.trim(), sign, ...(head !== undefined && { head: head.trim(), tail: text.slice(head.length + 1).trim() }) })).filter(p => p.text), odd };
}
/** Beside a look these change nothing either: a wait, a line of plain text, another folder for the rest of the command. */
const BESIDE = /^(?:(?:start-)?sleep(?:\s+-(?:s|seconds|m|milliseconds))?\s+[\d.]+[smh]?|(?:write-host|cd|chdir|sl|set-location)\s+(?:'[^']*'|"[^"$`]*"|[^\s"'$`-][^\s"'$`]*))$/i;
/** A shell call that only looks at something, or only waits: the gate would let each part of it run in Read only. What it does not know has worked. */
export function onlyLooks(call) {
  if (!['bash', 'pwsh'].includes(call.name) || call.args?.run_in_background) return false;
  const { list, odd } = partsOf(call.name, call.args?.command);
  return !odd && list.length > 0 && list.every(p => BESIDE.test(p.text) || isReadOnlyShell(p.text, call.name));
}
/** A command that sleeps, or waits for a process. A text in quotes is none, unless it is given to another shell. */
const SLEEPS = /(?:^|[;|&({'"\r\n]|(?:\b(?:do|then|else)|\/c)\s)\s*(?:(?:start-sleep|sleep|wait-process|wait-job)(?![\w.-])|timeout(?:\.exe)?\s+\/t\b)/i;
const QUOTED = /(?=['"])(?<!\s(?:-c|-command|\/c)\s+)(?:'[^']*'|"[^"]*")/gi;
/** Two equal results of a long output differ in the file that holds the whole of it (plugins/strata-results.mjs). */
export const withoutFile = text => text.replace(/\n(?:Whole|The end of the) (?:output|stdout|stderr): .*[\\/].*/g, '');

/** Catch a clearly periodic suffix in the model's reasoning, without reading tool drafts or answer text. */
function repeatsPassage(text) {
  const words = text.toLowerCase().replace(/\s+/g, ' ').trim();
  if (words.length < 1500) return false;
  for (let length = 80; length <= 2048 && length * 3 <= words.length; length++) {
    const passage = words.slice(-length);
    if (!words.endsWith(passage.repeat(3)) || !/[\p{L}\p{N}]/u.test(passage)) continue;
    // A sentence said three times is a loop. Equal rows (a map, a table, test data) are a draft until they fill the window.
    if (new Set(passage.match(/\p{L}[\p{L}\p{N}']*/gu)).size >= 10) return true;
    const from = Math.floor(words.length * 0.1);
    if (words.length >= THINKING_WINDOW * 0.9 && words.slice(from + length) === words.slice(from, -length)) return true;
  }
  return false;
}

function canonical(value) {
  if (Array.isArray(value)) return value.map(canonical);
  if (value && typeof value === 'object') {
    return Object.fromEntries(Object.keys(value).sort().map(key => [key, canonical(value[key])]));
  }
  return value;
}

export function argumentsOf(args) {
  if (typeof args !== 'string') return args;
  try { return JSON.parse(args); } catch { return args; }
}

/** Ignore the reporter's timing fields for a standalone test command. Keep
 * output from scripts, monitors and compound shell commands verbatim. */
function testResult(call, content, fileChanges) {
  if (!['bash', 'pwsh'].includes(call.name) || !Array.isArray(content)) return null;
  const command = call.args?.command;
  if (typeof command !== 'string' || /[&;|<>\r\n]/u.test(command)) return null;
  const reporter = TEST_REPORTERS.find(r => r.command.test(command.trim()));
  if (!reporter) return null;
  let changed = false;
  const result = content.map(block => {
    if (block?.type !== 'text' || typeof block.text !== 'string') return block;
    const text = reporter.timing.reduce((value, pattern) => value.replace(pattern, '$1<time>'), block.text);
    if (text === block.text) return block;
    changed = true;
    return { ...block, text };
  });
  if (!changed) return null;
  const { description, ...args } = call.args;
  return [{ ...call, args }, result, fileChanges];
}

function fingerprint(call, message, fileChanges) {
  const content = Array.isArray(message.content) ? message.content.map(b => typeof b?.text === 'string' ? { ...b, text: withoutFile(b.text) } : b) : message.content;
  return createHash('sha256')
    .update(JSON.stringify(canonical([message.isError === true, testResult(call, content, fileChanges) ?? [call, content]])))
    .digest('hex');
}

/** One per agent, observing durable events. Model prose and tool traffic alone do not reset the budget.
 *  New successful results do reset it so a long sequence of distinct reads, edits or tests can finish. */
export class ProgressGuard {
  calls = new Map();
  recent = new Map();
  sinceNew = new Map();
  withoutProgress = 0;
  progressed = false;
  waited = false;
  repeated = false;
  attempt = null;
  thinking = '';
  sinceThinkingCheck = 0;
  fileChanges = 0;
  waits = new Map();   // job id, or 'beside' -> { since, count }: waits that brought nothing new
  silentMs = 0;        // how long the model server left the requests of this step without a word
  commandRuns = () => false;   // does a command of the goal run in the background?
  same = { key: null, count: 0 };
  answer = '';
  asked = '';
  sinceAnswer = 0;
  stepEndedAt = 0;

  newInstruction() {
    this.waits.clear();
    this.recent.clear();
    this.sinceNew.clear();
    this.progress();
  }

  resetThinking() {
    this.attempt = null;
    this.thinking = '';
    this.sinceThinkingCheck = 0;
  }

  /** The PC slept so long: that was no waiting. */
  slept(ms) { for (const wait of this.waits.values()) wait.since = Math.min(Date.now(), wait.since + ms); }

  /** A shell command that sleeps, while a command of the goal runs: that it fails until then is no mistake (agent-bridge.mjs). */
  sleeps(call) { return this.commandRuns() && ['bash', 'pwsh'].includes(call.name) && !call.args?.run_in_background && SLEEPS.test(String(call.args?.command ?? '').replace(QUOTED, 'x')); }

  /** job_output that really waited for a job which still runs and said nothing new, or any call that shows the same again while a command of the goal runs: no result, but no
   *  repeated work either (plugins/strata-hold.mjs makes such calls wait). */
  waiting(call, message, seen) {
    const text = message.content?.at?.(-1)?.text ?? '', job = call.args?.job_id;
    if (call.name === 'job_output' && call.args?.wait === true && (call.args.timeout_ms ?? 30_000) >= 1000 && /\[status: (?:running|stopping)[^\]\n]*\]\s*$/.test(text)) {
      if (!seen && !text.startsWith('(no new output)')) { this.waits.delete(job); return false; }
      return this.mayWait(job);
    }
    if (message.isError || !this.commandRuns()) return false;
    if (!seen) { this.waits.delete('beside'); return false; }
    return this.mayWait('beside');
  }

  mayWait(key) {
    const wait = this.waits.get(key) ?? { since: Date.now(), count: 0 };
    this.waits.set(key, wait);
    return ++wait.count <= WAIT_LIMIT && Date.now() - wait.since < WAIT_LIMIT_MS;
  }

  countSame(call) {
    if (call.name === 'job_output' || this.commandRuns() || Date.now() - call.at > SAME_CALL_QUICK_MS) return;
    const key = JSON.stringify(canonical(call.name === 'write' ? [call.name, call.args?.file_path] : [call.name, call.args]));
    this.same = { key, count: this.same.key === key ? this.same.count + 1 : 1 };
  }

  /** The answer itself: only a long tail that is nothing but one short passage again and again. */
  observeAnswer(text) {
    this.answer = (this.answer + text).slice(-ANSWER_WINDOW); this.sinceAnswer += text.length;
    if (this.answer.length < ANSWER_WINDOW || this.sinceAnswer < 2048) return null;
    this.sinceAnswer = 0;
    const at = this.answer.lastIndexOf(this.answer.slice(-64), this.answer.length - 65), period = this.answer.length - 64 - at;
    return at >= 0 && period <= 768 && /[\p{L}\p{N}]/u.test(this.answer.slice(-period)) && this.answer.slice(period) === this.answer.slice(0, -period)
      && !this.asked.includes(this.answer.slice(-2 * period)) ? 'repeated-answer' : null;
  }

  observeStream(frame) {
    if (frame.type !== 'chunk' || !['reasoning-delta', 'text-delta'].includes(frame.chunk?.type) || !frame.chunk.text) return null;
    if (frame.attemptId !== this.attempt) {
      this.attempt = frame.attemptId;
      this.thinking = '';
      this.sinceThinkingCheck = 0;
      this.answer = '';
      this.sinceAnswer = 0;
    }
    if (frame.chunk.type === 'text-delta') return this.observeAnswer(frame.chunk.text);
    this.thinking = (this.thinking + frame.chunk.text).slice(-THINKING_WINDOW);
    this.sinceThinkingCheck += frame.chunk.text.length;
    if (this.sinceThinkingCheck < THINKING_CHECK_EVERY) return null;
    this.sinceThinkingCheck = 0;
    return repeatsPassage(this.thinking) ? 'repeated-thinking' : null;
  }

  progress() {
    this.progressed = true;
    this.repeated = false;
    this.withoutProgress = 0;
  }

  observe(event) {
    const data = event.data ?? {};
    switch (event.type) {
      case 'tool/call':
        if (data.callId) this.calls.set(data.callId, { name: data.name, args: argumentsOf(data.arguments), at: Date.now() });
        break;
      case 'tool/result': {
        const message = data.message;
        const call = this.calls.get(message?.toolCallId);
        if (!call) break;
        this.calls.delete(message.toolCallId);
        if (NOTES_ONLY.has(call.name)) break;
        // A search the services refused for now is a wait, not a loop.
        if (message.isError && searchLimited(call.name, (message.content ?? []).map(b => b?.text ?? '').join(' '))) { this.waited = true; break; }
        this.countSame(call);
        const key = fingerprint({ name: call.name, args: call.args }, message, this.fileChanges);
        const seen = this.recent.has(key);
        this.recent.delete(key);
        this.recent.set(key, true);
        if (this.recent.size > RECENT_RESULTS) this.recent.delete(this.recent.keys().next().value);
        if (this.waiting(call, message, seen)) { this.waited = true; break; }
        if (!seen && !message.isError) {
          /* #9401: a new successful result is progress, and repeats count again from here. A status check that returns the same answer
             between distinct work (a Unity refresh at steps 15, 34, 37, 48 of 48) is not a loop; A, B, A, B with nothing new still is. */
          this.sinceNew.clear();
          this.sinceNew.set(key, 1);
          if (call.name === 'edit' || call.name === 'write') this.fileChanges++;
          this.progress();
          break;
        }
        const count = (this.sinceNew.get(key) ?? 0) + 1;
        this.sinceNew.set(key, count);
        if (count >= REPEATED_RESULT_LIMIT) this.repeated = true;
        break;
      }
      case 'llm/retry': {
        const idle = /idle timeout(?: after (\d+)ms)?/.exec(data.failure?.message), ms = Number(idle?.[1] ?? 300_000);
        if (!idle || ms >= OWN_SERVER_MS) return null;
        this.silentMs += ms;
        return this.silentMs >= SILENT_MS ? 'silent-model' : null;
      }
      case 'step/end': {
        this.silentMs = 0;
        this.stepEndedAt = Date.now();
        if (this.repeated && !this.progressed) return 'repeated-work';
        if (this.same.count >= SAME_CALL_LIMIT) return 'no-progress';
        if (!this.progressed && !this.waited) this.withoutProgress += 1;
        this.progressed = false;
        this.waited = false;
        this.repeated = false;
        if (this.withoutProgress >= STEPS_WITHOUT_PROGRESS) return 'no-progress';
        break;
      }
      case 'turn/end':
        this.calls.clear();
        // Rounds that wait for a long command look the same each time. They are far apart, so they are no loop.
        if (this.stepEndedAt && Date.now() - this.stepEndedAt >= HELD_MS) { this.withoutProgress = 0; this.sinceNew.clear(); this.same = { key: null, count: 0 }; }
        break;
    }
    return null;
  }
}
