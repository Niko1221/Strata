/** From what the Harness says (`session/follow`: durable events, and `assistant-stream` frames of text, reasoning and usage) to the frames the chat shows. No I/O here. */

import { toolUpdate, TokenCount, fmtTokens } from './status.mjs';
import { askClosed, askFor } from './ask.mjs';
import { FIT_TEXT, fill } from './context-fit.mjs';
import { UsageMeter } from './usage.mjs';
import { isContextOverflow, refusedFor } from './context-budget.mjs';
import { ToolDraft, cutCalls } from './reply-cut.mjs';
import { REFUSED as ADMIN_REFUSED } from './admin-tool-mcp.mjs';
import { jobStarted } from './goal-proof.mjs';
import { BLOCKED_REASON } from './closed-places.mjs';
import { PLAN_ONLY } from './plugins/strata-gate.mjs';
import { PAID_REFUSAL } from './plugins/strata-models.mjs';
import { PICTURES_REFUSED } from '../chat-images.mjs';
import { GUARD_NOTES } from './turn-guard.mjs';

const isShell = name => name === 'pwsh' || name === 'bash';
const SHELL = new Set(['pwsh', 'bash', 'job_kill', 'job_output', 'job_list']);
const WRITE = new Set(['write', 'edit']);
const READ = new Set(['read', 'read_batch', 'find_tools', 'result_range', 'glob', 'grep', 'read_image', 'working_directory', 'todo_write', 'get_goal', 'list_agents', 'skill', 'present']);

/** The tools of helpers have no card: the helpers show as rows, and what these tools answer is not for the person. */
export const NO_CARD = new Set(['subagent', 'subagent_fork', 'send_message', 'interrupt_agent', 'list_agents']);

export function toolScope(name) {
  if (SHELL.has(name)) return 'shell';
  if (WRITE.has(name)) return 'write';
  if (READ.has(name)) return 'read';
  return 'connected';
}

/** On a card the mode refused (Plan, Bypass). The text the model gets would say "the user rejected". */
export const NOT_IN_MODE = 'Not allowed in this mode. Nothing ran.';

const clip = (value, max) => {
  const text = String(value ?? '');
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
};

export function parseArguments(raw) {
  if (raw && typeof raw === 'object') return raw;
  try { const v = JSON.parse(String(raw ?? '{}')); return v && typeof v === 'object' ? v : {}; } catch { return {}; }
}

/** [a sentence, a short detail] for each tool, so that no card shows raw JSON. A tool that is not here (a connected server's) gets a general sentence. */
/** Run as administrator (admin-tool-mcp.mjs), and the line of the reply after a No at the Windows prompt. */
const ADMIN_TOOL_NAME = 'mcp__strata-admin__run_as_administrator';
const ADMIN_REFUSED_LINE = 'Administrator rights were refused at the Windows prompt.';
/** The line of the reply when the gate refused a call that named a blocked folder ({0}: as the person entered it). */
const BLOCKED_LINE = 'Blocked: {0} is in your blocked folders (Settings → Tools).';
/** The line of the reply when a helper of a chat on an own model would have used an online one ({0}). */
const PAID_LINE = 'The online model {0} was not used for this, because this chat runs on your own model. To allow it: Settings → Tools → Helpers on online models.';
const WORDS = {
  __proto__: null,
  'mcp__strata-admin__run_as_administrator': a => ['Runs a command as administrator. Windows asks you first.', a.command],
  'mcp__strata-memory__memory_remember': a => ['Saves a durable note to memory.', a.title ?? a.content],
  'mcp__strata-memory__memory_recall': a => ['Searches saved memory.', a.query ?? a.kind ?? ''],
  'mcp__strata-memory__memory_list': () => ['Lists saved memories.', ''],
  'mcp__strata-memory__memory_forget': a => ['Removes a saved memory.', a.id ?? a.query ?? ''],
  'mcp__strata-memory__workspace_search': a => ['Searches the codebase (hybrid BM25 + semantic + symbols).', a.query],
  read: a => ['Reads a file.', a.file_path ?? a.path],
  read_batch: a => ['Reading file sections', Array.isArray(a.ranges) ? a.ranges.slice(0, 4)
    .map(r => typeof r?.file_path === 'string' ? r.file_path.split(/[\\/]/).at(-1) : '').filter(Boolean).join(', ') : ''],
  find_tools: a => ['Checking available tools', typeof a.query === 'string' ? a.query : ''],
  result_range: () => ['Reading original output', ''],
  glob: a => ['Looks for files by name.', a.pattern],
  grep: a => ['Searches inside files.', a.pattern ?? a.query],
  read_image: a => ['Looks at a picture.', a.file_path ?? a.path],
  working_directory: () => ['Checks which folder it is working in.', ''],
  todo_write: a => ['Updates its to-do list.', Array.isArray(a.todos) ? a.todos.map(t => t?.content ?? t?.title ?? '').filter(Boolean).join('; ') : ''],
  skill: a => ['Uses a saved skill.', a.name ?? a.skill],
  present: a => ['Shows you a result.', Array.isArray(a.files) ? a.files.map(f => String(f?.path ?? '').split(/[\\/]/).pop()).filter(Boolean).join(', ') : a.file_path ?? a.path ?? a.title],
  create_goal: a => ['Sets a goal to work towards.', a.objective],
  update_goal: a => ['Updates the goal.', a.objective ?? a.status ?? ''],
  get_goal: () => ['Checks the current goal.', ''],
  web_fetch: a => ['Opens a web page.', a.url],
  web_search: a => ['Searches the web.', Array.isArray(a.queries) ? a.queries.join('; ') : a.query],
  workflow: a => ['Runs a multi-step plan.', a.description ?? a.name ?? ''],
  ask_user_question: a => ['Asks you a question.', Array.isArray(a.questions) ? a.questions.map(q => q?.question ?? '').filter(Boolean).join(' ') : ''],
  job_list: () => ['Checks the background tasks.', ''],
  job_output: a => ['Reads what a background task printed.', a.job_id ?? a.id],
  job_kill: a => ['Stops a background task.', a.job_id ?? a.id],
  lsp: a => ['Looks up how the code fits together.', a.file_path],
};

/** What a card says: [while it runs, when it worked, when it failed]. The page has these sentences in every language and writes the target beside them. */
const VERBS = {
  __proto__: null,
  write: ['Writing a file', 'Wrote a file', "Couldn't write the file"],
  edit: ['Changing a file', 'Changed a file', "Couldn't change the file"],
  read: ['Reading a file', 'Read a file', "Couldn't read the file"],
  read_batch: ['Reading file sections', 'Read file sections', "Couldn't read all sections"],
  find_tools: ['Checking available tools', 'Checked available tools', "Couldn't check available tools"],
  result_range: ['Reading original output', 'Read original output', "Couldn't read original output"],
  read_image: ['Looking at a picture', 'Looked at a picture', "Couldn't look at the picture"],
  glob: ['Searching for files', 'Searched for files', "Couldn't search for files"],
  grep: ['Searching inside files', 'Searched inside files', "Couldn't search inside files"],
  pwsh: ['Running a command', 'Ran a command', 'The command failed'],
  bash: ['Running a command', 'Ran a command', 'The command failed'],
  web_fetch: ['Opening a web page', 'Opened a web page', "Couldn't open the web page"],
  web_search: ['Searching the web', 'Searched the web', "Couldn't search the web"],
  create_goal: ['Setting the goal', 'Set the goal', "Couldn't set the goal"],
  update_goal: ['Updating the goal', 'Updated the goal', "Couldn't update the goal"],
  get_goal: ['Checking the goal', 'Checked the goal', "Couldn't check the goal"],
  skill: ['Loading your skill', 'Loaded your skill', "Couldn't load the skill"],
  todo_write: ['Updating its to-do list', 'Updated its to-do list', "Couldn't update its to-do list"],
  present: ['Showing you a result', 'Showed you a result', "Couldn't show the result"],
  ask_user_question: ['Asking you a question', 'Asked you a question', "Couldn't ask the question"],
  working_directory: ['Checking the folder', 'Checked the folder', "Couldn't check the folder"],
  job_list: ['Checking background tasks', 'Checked background tasks', "Couldn't check background tasks"],
  job_output: ['Reading a background task', 'Read a background task', "Couldn't read the background task"],
  job_kill: ['Stopping a background task', 'Stopped a background task', "Couldn't stop the background task"],
};
const GENERIC_VERBS = ['Using a tool', 'Used a tool', 'The tool failed'];
/** The tools of the browser. */
const BROWSER_VERBS = {
  browser_search: ['Searching in the browser', 'Searched in the browser', "Couldn't search in the browser"],
  browser_open: ['Opening a page in the browser', 'Opened a page in the browser', "Couldn't open the page"],
  browser_click: ['Clicking on the page', 'Clicked on the page', "Couldn't click on the page"],
  browser_hover: ['Pointing at the page', 'Pointed at the page', "Couldn't point at the page"],
  browser_type: ['Typing on the page', 'Typed on the page', "Couldn't type on the page"],
  browser_press: ['Pressing a key on the page', 'Pressed a key on the page', "Couldn't press the key"],
  browser_scroll: ['Scrolling the page', 'Scrolled the page', "Couldn't scroll the page"],
  browser_set_viewport: ['Resizing browser viewport', 'Resized browser viewport', "Couldn't resize viewport"],
  browser_inspect_design: ['Inspecting page design', 'Inspected page design', "Couldn't inspect page design"],
  browser_update_html: ['Updating live HTML preview', 'Updated live HTML preview', "Couldn't update HTML preview"],
  browser_snapshot: ['Looking at the page', 'Looked at the page', "Couldn't look at the page"],
  browser_evaluate: ['Running a small program on the page', 'Ran a small program on the page', "Couldn't run the program on the page"],
  browser_wait_for: ['Waiting for the page', 'Waited for the page', "Couldn't wait for the page"],
  browser_navigate_back: ['Going back a page', 'Went back a page', "Couldn't go back"],
  browser_tabs: ['Managing browser tabs', 'Managed browser tabs', "Couldn't manage the browser tabs"],
  browser_close: ['Closing the browser page', 'Closed the browser page', "Couldn't close the browser page"],
};
for (const [name, same] of [['navigate', 'open'], ['fill_form', 'type'], ['press_key', 'type'], ['take_screenshot', 'snapshot'], ['run_code', 'evaluate']]) BROWSER_VERBS['browser_' + name] = BROWSER_VERBS['browser_' + same];
const BROWSER_GENERIC = ['Using the browser', 'Used the browser', 'The browser step failed'];
const MEMORY_VERBS = {
  memory_remember: ['Saving to memory', 'Saved to memory', "Couldn't save to memory"],
  memory_recall: ['Recalling memory', 'Recalled memory', "Couldn't recall memory"],
  memory_list: ['Checking saved memory', 'Checked saved memory', "Couldn't check saved memory"],
  memory_forget: ['Removing from memory', 'Removed from memory', "Couldn't remove from memory"],
  workspace_search: ['Searching the codebase', 'Searched the codebase', "Couldn't search the codebase"],
};
const BROWSER_PREFIX = 'mcp__browser__', VISUAL_BROWSER_PREFIX = 'mcp__strata-visual-browser__', MEMORY_PREFIX = 'mcp__strata-memory__', INSTRUCTIONS_PREFIX = 'mcp__strata-instructions__', COMMANDS_PREFIX = 'mcp__strata-commands__';
/** The name of the person's own tool as they wrote it. */
const ownToolName = name => name.replace(/^mcp__strata-(?:instructions|commands)__/, '').replace(/_/g, ' ');
/** The three sentences for a tool, and whether the app knows it by name. */
function verbsFor(name) {
  if (VERBS[name]) return { verbs: VERBS[name], known: true };
  if (name.startsWith(BROWSER_PREFIX)) return { verbs: BROWSER_VERBS[name.slice(BROWSER_PREFIX.length)] ?? BROWSER_GENERIC, known: true };
  if (name.startsWith(VISUAL_BROWSER_PREFIX)) {
    const short = name.slice(VISUAL_BROWSER_PREFIX.length);
    return { verbs: BROWSER_VERBS[short] ?? BROWSER_VERBS[`browser_${short}`] ?? BROWSER_GENERIC, known: true };
  }
  if (name.startsWith(MEMORY_PREFIX)) return { verbs: MEMORY_VERBS[name.slice(MEMORY_PREFIX.length)] ?? GENERIC_VERBS, known: true };
  if (name.startsWith(INSTRUCTIONS_PREFIX)) return { verbs: ['Reading your instructions', 'Read your instructions', "Couldn't read your instructions"], known: true };
  if (name.startsWith(COMMANDS_PREFIX)) return { verbs: ['Running your tool', 'Ran your tool', 'Your tool failed'], known: true };
  return { verbs: GENERIC_VERBS, known: false };
}

export function toolVerb(name, state) {
  const v = verbsFor(name).verbs;
  return state === 'error' ? v[2] : state === 'done' ? v[1] : v[0];
}
/** The fields a card needs, from one tool call. */
export function presentTool({ callId, name, args, reason = null }) {
  const scope = toolScope(name);
  const words = WORDS[name]?.(args);
  const preview = scope === 'shell' && !words ? args.command ?? ''
    : scope === 'write' ? args.file_path ?? args.path ?? args.filePath ?? ''
      : words ? words[1] ?? '' : name.startsWith(INSTRUCTIONS_PREFIX) || name.startsWith(COMMANDS_PREFIX) ? ownToolName(name) : /^mcp__browser__browser_(evaluate|run_code)$/.test(name) ? '' : args.file_path ?? args.path ?? args.pattern ?? args.url ?? args.element ?? args.query ?? args.text ?? args.action ?? (Object.keys(args).length ? JSON.stringify(args) : '');
  const effect = reason ?? (words ? words[0] : scope === 'shell' ? (args.description ?? 'Runs a command in the workspace.')
    : scope === 'write' ? 'Changes a file in the workspace.'
      : scope === 'read' ? 'Reads from the workspace.' : 'Uses a connected tool.');
  return { id: callId, name, args, preview: clip(preview, 600), effect: clip(effect, 400), scope, verb: toolVerb(name, 'running'), target: clip(verbsFor(name).known ? preview : name, 300), ask: askFor(name, args, typeof args.description === 'string' ? args.description : null) };
}

/** The tool and its arguments with the keys in a fixed order: the same for the same call. */
export function callSignature(card) {
  const sorted = value => Array.isArray(value) ? value.map(sorted)
    : value && typeof value === 'object' ? Object.fromEntries(Object.keys(value).sort().map(k => [k, sorted(value[k])])) : value;
  try { return `${card.name}\u0000${JSON.stringify(sorted(card.args ?? {}))}`; } catch { return `${card.name}\u0000?${card.id}`; }
}

/** A tool's failure in plain words, or null when there is nothing better than its own text. */
export function plainToolError(text, name = '') {
  const t = String(text ?? '');
  if (name.startsWith('mcp__') && /econnrefused|econnreset|etimedout|enotfound|fetch failed|not connected|connection closed/i.test(t)) return 'The tool server did not answer. Check that it is running.';
  if (/non-public ip|enotfound|getaddrinfo|web fetch failed|econnrefused|econnreset|etimedout|fetch failed/i.test(t)) return 'That web page could not be opened. Check the address and your internet connection.';
  if (/nobody was asked/i.test(t)) return /outside this chat's folder/.test(t) ? "That file is outside this chat's folder, so it was not changed." : 'The assistant asked this tool in the wrong way. It will usually try again.';
  if (/invalid arguments|missing required property|not a declared property/i.test(t)) return 'The assistant asked this tool in the wrong way. It will usually try again.';
  if (/unknown or no longer available/i.test(t)) return 'That skill is not available.';
  if (/cannot modify|must (?:first )?be read|has not been read|changed since/i.test(t)) return 'The file could not be changed. It may need to be read again first, or it changed in the meantime.';
  if (/sandbox|access denied|permission denied|eacces|eperm/i.test(t)) return 'The computer did not allow this.';
  if (/timed out|timeout/i.test(t)) return 'This took too long and was stopped.';
  if (/does not declare image input|image input/i.test(t)) return 'Picture reading is off for this model. For a local model, turn on Read pictures in Models and load it again. For an online model, open Settings, Models, edit the connection and turn on Read pictures with this model. Or choose a model that reads pictures.';
  if (/extension|not a supported image|cannot read/i.test(t)) return 'This file could not be read.';
  return null;
}

/** The plain sentence first, the tool's own text behind it (the card shows that as Details). */
export function withPlain(raw, name) {
  const plain = plainToolError(raw, name);
  return plain ? `${plain}\n\nDetails: ${raw.replace(/^Error:\s*/, '')}` : raw;
}

/** What a launch that printed nothing proves. */
export const LAUNCHED_TEXT = 'The command finished without an error, so the program was started. Strata cannot confirm that a window or page actually opened.';

/** A command whose whole point is to open something. */
const LAUNCH = /(^|[\s;|&(])(start-process|start|invoke-item|ii|explorer(?:\.exe)?|xdg-open|open|notepad(?:\.exe)?|code)(?=[\s;|&)]|$)/i;

/** A command that printed nothing says so in words. */
export function outcomeText(tool, text, args = {}) {
  if (!isShell(tool)) return text;
  // In the read-only modes PowerShell runs in Constrained Language Mode and complains about the Harness's own line for the encoding. That says nothing about the command.
  text = text.replace(/\r?\n?\[stderr\]\r?\n(?:Cannot create type\. Only core types are supported in this language mode\.[\s\S]*?CannotCreateTypeConstrainedLanguage\s*)+$/, '');
  if (!['', '(no output)'].includes(text.trim())) return text;
  // A start prints nothing when it worked, and also when it did not. "Was opened" would be repeated by the model as a fact.
  return LAUNCH.test(String(args?.command ?? '')) ? LAUNCHED_TEXT : 'The command finished without any error. It printed nothing, so there is nothing more to show.';
}

// One refused file does not fail the whole batch. The model's result stays as it is; the card gets a short view with the failed rows first.
function batchReceipt(message, ranges) {
  const raw = message?.content?.[0]?.text;
  if (!Array.isArray(ranges) || typeof raw !== 'string' || raw.length > 96000) return null;
  let rows;
  try { rows = JSON.parse(raw); } catch { return null; }
  if (!Array.isArray(rows) || rows.length > 4 || !rows.length || rows.length > ranges.length ||
      rows.some((r, i) => r?.range !== i + 1 || typeof r.ok !== 'boolean' || typeof r.text !== 'string')) return null;
  const failed = rows.some(r => !r.ok);
  if (failed) rows.sort((a, b) => Number(a.ok) - Number(b.ok));
  return { failed, text: rows.map(r => `[${r.range}] ${clip(r.text, 960)}`).join('\n') };
}

/** How a foreground command ended, by the last line of the shell tool. null: exit 0, or no shell. `unsure`: a program in it was cut off, nobody knows its result. */
export function shellEnd(name, message) {
  if (!isShell(name)) return null;
  const text = (Array.isArray(message?.content) ? message.content : []).map(p => p?.text ?? '').join('\n').trimEnd().slice(-400);
  const m = /(?:^|\n)\[(?:exit code: (-?\d+)|killed by signal: [^\]\n]+|timed out after \d+ms|stopped: [^\]\n]+|a program in this command (?:ended with exit code (-?\d+)|(was stopped before its end)[^\]\n]*))\]$/.exec(text);
  return m ? { exit: m[1] ?? m[2] ? Number(m[1] ?? m[2]) : null, unsure: !!m[3] } : null;
}

/** The background job a shell call became, or undefined. */
export const backgroundJob = (name, message) => isShell(name) ? jobStarted(message) : undefined;

/** The card of a background command at its end (`job/settled`), by the rules of shellEnd. One that was stopped has not failed, unless a program in it
 *  had failed before (strata-results.mjs, tellEnds, puts that into the detail). */
export function jobEnd({ status, detail }) {
  const inner = /a program in this command (?:ended with exit code (-?\d+)|was stopped before its end)/.exec(detail ?? ''), killed = status === 'killed';
  const own = killed ? undefined : /exit code: (-?\d+)/.exec(detail ?? '')?.[1], exit = Number(own) ? own : inner ? inner[1] : own;
  const unsure = !!inner && !killed && exit === undefined, state = unsure || status === 'failed' || Number(exit ?? 0) ? 'error' : 'done';
  return { state, verb: killed && state === 'done' ? toolVerb('job_kill', 'done') : toolVerb('pwsh', unsure ? 'done' : state), ...(exit ? { exit: Number(exit) } : {}), ...(unsure ? { unsure } : {}), note: `[${status}${detail ? ', ' + detail : ''}]` };
}
/** The same for a command that died with the Harness or with the app. */
export const JOB_LOST = { state: 'error', unsure: true, verb: toolVerb('pwsh', 'done'), note: 'The assistant was closed or restarted before the end of this command was noted, so its result is not known. Look in the folder to see what it did.' };

export function resultText(message) {
  const parts = Array.isArray(message?.content) ? message.content : [];
  const text = parts.map(p => (p?.type === 'text' ? p.text : p?.type ? `[${p.type}]` : '')).join('\n').trim();
  return clip(text || '(no output)', 4000);
}

/** The state of one turn: follow items in, frames out. */
export class TurnProjector {
  /** `policy` never: the Harness refuses an ask by itself, so the card goes from running to denied without buttons that would do nothing.
   *  `catchUp`: a turn that is followed only after it began. A reply that no live frame carried is shown whole. */
  constructor({ startedAt = Date.now(), policy = 'ask', window = 0, catchUp = false } = {}) {
    this.startedAt = startedAt;
    this.catchUp = catchUp;
    this.window = Number(window) || 0;   // the model's window, for the line that says the chat was summarised
    this.summarizing = false;
    this.compactionSummaryTokens = null;
    this.policy = policy;
    this.byPolicy = new Set();       // callIds the approval policy rejected without asking
    this.tools = new Map();          // callId -> { card, calledAt }
    this.usage = new UsageMeter();
    this.firstTextAt = null;
    this.contextTokens = null;       // the LAST request's prompt and reply: what the context holds now
    this.firstTokenAt = null;
    this.streams = new Map();        // attemptId -> { first, last, chunks, chars }: the time a request spent producing
    this.lastStats = 0;
    this.emittedText = new Map();    // attemptId -> chars sent live
    this.gap = '';                   // the empty line before the next reply of this turn
    this.gapSent = null;             // its length, once the attempt that is running has begun after it
    this.ended = null;               // the turn/end reason, once seen
    this.denied = new Set();         // callIds a human or the policy rejected
    this.asked = new Map();          // approval id -> callId
    this.onStatus = null;            // what the assistant is doing now (status.mjs); set by the bridge
    this.reasoning = new TokenCount();
    this.composing = new Map();      // callId -> ToolDraft: a call the model is still writing. Still here when the reply is cut: it was lost
    this.lastOutput = 0;             // tokens the LAST model request produced
    this.running = [];               // callIds of tools that are running, oldest first
    this.jobEnds = new Map();        // background job -> how it ended
  }

  get tokensIn() { return this.usage.input; }
  get tokensOut() { return this.usage.output; }
  get usageSeen() { return this.usage.reported > 0; }

  // From the moment it was queued, not from the start of the request.
  #elapsed(at) { return Math.max(0, at - (this.queuedAt ?? this.startedAt)); }

  accounting(options) {
    const firstTextMs = this.firstTextAt === null ? undefined : this.#elapsed(this.firstTextAt);
    return this.usage.snapshot({ ...options, firstTextMs });
  }

  #context(sample, out) {
    if (!sample) return;
    this.lastOutput = sample.output;
    this.contextTokens = sample.input + sample.output;
    out.push({ type: 'context', contextTokens: this.contextTokens, contextMax: this.window || undefined });
  }

  #status(update) { if (this.onStatus) this.onStatus(update); }

  /** Another tool that still runs is what happens now, else the model works out what to do next. */
  #afterTool() {
    const id = this.running.at(-1);
    const card = id ? this.tools.get(id)?.card : null;
    if (card) this.#status(toolUpdate('tool', 'tool', card.name, card.args, {}, { args: { tool: card.name, verb: card.verb, target: card.target } }));
    else this.#status({ phase: 'waiting', code: 'model-working', text: 'Working out the next step…' });
  }

  /** A call that worked marks earlier FAILED cards of exactly the same call `superseded`, and the page stops drawing them. The same goal reached with other
   *  arguments cannot be told from a new step, so that row stays. */
  #supersede(callId) {
    const done = this.tools.get(callId);
    if (!done || done.card.state !== 'done') return [];
    const key = callSignature(done.card);
    const frames = [];
    for (const [id, entry] of this.tools) {
      if (id === callId || entry.card.state !== 'error' || entry.card.superseded || callSignature(entry.card) !== key) continue;
      if ((entry.calledAt ?? 0) > (done.calledAt ?? 0)) continue;
      const frame = this.#card(id, { superseded: true });
      if (frame) frames.push(frame);
    }
    return frames;
  }

  #card(callId, patch) {
    const entry = this.tools.get(callId);
    if (!entry) return null;
    entry.card = { ...entry.card, ...patch };
    entry.card.verb = patch.verb ?? (entry.card.background ? 'Running in the background' : toolVerb(entry.card.name, entry.card.unsure ? 'done' : entry.card.state));
    return { type: 'agent-tool', tool: entry.card };
  }

  /** The end of a background command, on its card. Only one that ended well makes an earlier failure good, not one that was stopped. */
  #endJob(job) {
    const end = this.jobEnds.get(job), [callId, open] = [...this.tools].find(([, x]) => x.card.background === job) ?? [];
    if (!end || !open) return [];
    const { note, ...patch } = end;
    return [this.#card(callId, { ...patch, background: null, result: `${open.card.result}\n\n${note}` }), ...(end.exit === 0 ? this.#supersede(callId) : [])];
  }

  /* The speed: rolling recent decode rate for live chart samples (so long turns never flatline at a 20-minute cumulative mean),
   *  while decode() still totals all generated tokens over total decode time for the final summary. */
  #produced(attemptId, text, out) {
    const now = Date.now();
    const s = this.streams.get(attemptId) ?? { first: now, last: now, chunks: 0, chars: 0, marks: [{ t: now, tokens: 0 }] };
    s.last = now; s.chunks += 1; s.chars += text.length;
    this.streams.set(attemptId, s);
    if (now - this.lastStats < 400) return;
    const { tokens, seconds } = this.decode();
    if (seconds < 0.5) return;
    const streamTokens = s.chars / Math.max(1, s.chunks) < 8 ? s.chunks : Math.ceil(s.chars / 4);
    const marks = s.marks;
    let anchor = marks[0];
    for (let i = 0; i < marks.length; i++) {
      if (now - marks[i].t <= 2500) { anchor = marks[i]; break; }
      anchor = marks[i];
    }
    const spanMs = now - anchor.t;
    const deltaTokens = streamTokens - anchor.tokens;
    const rate = spanMs >= 350 && deltaTokens > 0 ? deltaTokens / (spanMs / 1000) : tokens / seconds;
    marks.push({ t: now, tokens: streamTokens });
    while (marks.length > 2 && now - marks[1].t > 2500) marks.shift();
    this.lastStats = now;
    out.push({
      type: 'stats',
      elapsedMs: this.#elapsed(now),
      ...(this.firstTokenAt !== null ? { ttftMs: this.#elapsed(this.firstTokenAt) } : {}),
      tokensOut: tokens,
      tps: Number(rate.toFixed(1)),
      source: 'stream',
    });
  }

  decode() {
    let tokens = 0, ms = 0;
    for (const s of this.streams.values()) { tokens += s.chars / Math.max(1, s.chunks) < 8 ? s.chunks : Math.ceil(s.chars / 4); ms += s.last - s.first; }
    return { tokens, seconds: ms / 1000 };
  }

  #say(text) {
    const gap = /^\s/.test(text) ? '' : this.gap;
    if (this.gap) this.gapSent = gap.length;
    this.gap = '';
    return { type: 'delta', text: gap + text };
  }

  /** The request failed and is sent again: forget what it showed. Returns how many characters that was. */
  dropAttempt() {
    const n = ([...this.emittedText.values()].pop() ?? 0) + (this.gapSent ?? 0);
    this.emittedText.clear();
    if (this.gapSent !== null) this.gap = '\n\n';
    this.gapSent = null;
    return n;
  }

  consume(item) {
    const out = [];
    if (item.type === 'assistant-stream') {
      const f = item.frame;
      if (f.type === 'chunk') {
        const c = f.chunk;
        if (c.type === 'text-delta' && c.text) {
          if (this.firstTextAt === null && c.text.trim()) this.firstTextAt = Date.now();
          this.firstTokenAt ??= Date.now();
          this.#produced(f.attemptId, c.text, out);
          this.emittedAny = true;
          this.#status({ phase: 'answering', code: 'answering', text: 'Writing the answer…' });
          this.emittedText.set(f.attemptId, (this.emittedText.get(f.attemptId) ?? 0) + c.text.length);
          out.push(this.#say(c.text));
        } else if (c.type === 'reasoning-delta' && c.text) {
          this.firstTokenAt ??= Date.now();
          this.#produced(f.attemptId, c.text, out);
          // The count is for this request's thinking, not for the whole turn.
          const newAttempt = this.reasoningAttempt !== undefined && this.reasoningAttempt !== null && this.reasoningAttempt !== f.attemptId;
          if (this.reasoningAttempt !== f.attemptId) { this.reasoning = new TokenCount(); this.reasoningAttempt = f.attemptId; }
          this.reasoning.add(c.text);
          const piece = newAttempt && !/^\s*\n/.test(c.text) ? `\n\n${c.text}` : c.text;
          this.#status({ phase: 'thinking', code: 'thinking', text: `Thinking… ${fmtTokens(this.reasoning.tokens)} tokens`, key: 'Thinking… {0} tokens', values: [fmtTokens(this.reasoning.tokens)], tokens: this.reasoning.tokens, args: { tokens: this.reasoning.tokens } });
          out.push({ type: 'reasoning', text: piece });
        } else if (c.type === 'tool-call-delta' && c.id) {
          this.firstTokenAt ??= Date.now();
          // A big file is a long silent part: nothing else arrives until the call is whole.
          const call = this.composing.get(c.id) ?? new ToolDraft(c.id, c.name ?? '');
          if (c.name) call.name = c.name;
          const piece = String(c.argumentsDelta ?? '');
          this.#produced(f.attemptId, piece, out);
          call.add(piece);
          this.composing.set(c.id, call);
          if (call.name && !NO_CARD.has(call.name)) {
            const target = call.target;
            const args = target ? { file_path: target, url: target } : {};
            this.#status(toolUpdate('preparing', 'preparing-tool', call.name, args, { bytes: call.bytes }, { args: { tool: call.name, verb: toolVerb(call.name, 'running'), target: target ?? '', bytes: call.bytes } }));
            // The file as it is written: name, size, the end of its text; five times a second at most.
            const now = Date.now();
            if (now - call.at >= 200) { call.at = now; out.push(call.frame({ scope: toolScope(call.name), verb: toolVerb(call.name, 'running') })); }
          }
        } else if (c.type === 'usage' && c.usage) {
          this.#context(this.usage.live(c.usage), out);
        }
      }
      return out;
    }
    if (item.type !== 'event') return out;
    const e = item.event;
    this.#context(this.usage.event(e), out);
    const d = e.data ?? {};
    // The refusal stands in the result of a call for helpers, or in the notice that a helper or a job ended. One line for each model.
    const told = e.type === 'tool/result' ? (/^(?:workflow|job_output|job_kill)$/.test(this.tools.get(d.message?.toolCallId)?.card.name ?? 'workflow') ? d.message : null) : e.type === 'user/message' && /^(?:subagent-settled|tool-jobs)$/.test(d.source?.kind) ? d : null;
    for (const part of told?.content ?? []) {
      const name = PAID_REFUSAL.exec(part.text ?? '')?.[1];
      if (name && !this.paidSaid?.has(name)) {
        (this.paidSaid ??= new Set()).add(name);
        out.push({ type: 'delta', own: true, text: `\n\n${fill(PAID_LINE, [name])}`, key: PAID_LINE, values: [name], noteReason: 'paid-helper' });
        this.gap = '\n\n';
      }
    }
    switch (e.type) {
      case 'assistant/message': {
        // What the live frames did not carry (a gap in the connection), never twice.
        const live = [...this.emittedText.values()].pop() ?? 0;
        const text = (d.message?.content ?? []).filter(p => p.type === 'text').map(p => p.text).join('');
        if (text.length > live && (live > 0 || this.catchUp)) { if (!live) this.emittedAny = true; out.push(live ? { type: 'delta', text: text.slice(live) } : this.#say(text)); }
        this.emittedText.clear();
        this.gapSent = null;
        if (text.trim()) this.gap = live || this.catchUp ? '\n\n' : '';   // a reply without words changes nothing
        break;
      }
      case 'llm/retry':
        // The calls it was writing come again under the next attempt (its text: dropAttempt).
        out.push(...this.#dropDrafts());
        break;
      case 'plugin:strata/pictures-refused':   // plugins/strata-context.mjs; one line for a turn: a browser may take a picture at every step
        if (!this.picturesSaid) out.push({ type: 'delta', own: true, text: `\n\n${PICTURES_REFUSED}\n\n`, key: PICTURES_REFUSED, values: [], noteReason: 'pictures-refused' });
        this.picturesSaid = true;
        break;
      case 'plugin:strata/mcp-progress':
      case 'mcp/progress': {
        const callId = d.callId ?? this.running.at(-1);
        const entry = callId ? this.tools.get(callId) : null;
        if (!entry) break;
        const prev = entry.card.progress ?? { current: null, total: null, pct: null, message: null, lines: [] };
        const current = Number.isFinite(Number(d.progress ?? d.current)) ? Number(d.progress ?? d.current) : prev.current;
        const total = Number.isFinite(Number(d.total)) && Number(d.total) > 0 ? Number(d.total) : prev.total;
        const pct = current !== null && total !== null && total > 0 ? Math.max(0, Math.min(100, Math.round((current / total) * 100))) : prev.pct;
        const message = typeof d.message === 'string' && d.message.trim() ? clip(d.message, 240) : prev.message;
        const lines = Array.isArray(d.lines)
          ? d.lines.slice(-40).map(l => clip(l, 240))
          : (typeof d.message === 'string' && d.message.trim() ? [...(prev.lines ?? []), clip(d.message, 240)].slice(-40) : (prev.lines ?? []));
        const progress = { current, total, pct, message, lines };
        const frame = this.#card(callId, { progress });
        if (message) {
          this.#status({ phase: 'tool', code: 'mcp-progress', text: pct !== null ? `${message} (${pct}%)` : message, args: { tool: entry.card.name, pct } });
        }
        if (frame) out.push(frame);
        break;
      }
      case 'plugin:strata/mcp-task':
      case 'mcp/task': {
        const callId = d.callId ?? this.running.at(-1);
        const entry = callId ? this.tools.get(callId) : null;
        if (!entry || !d.taskId) break;
        const status = ['working', 'input_required', 'completed', 'failed', 'cancelled'].includes(String(d.status)) ? String(d.status) : 'working';
        const statusMessage = typeof d.statusMessage === 'string' && d.statusMessage.trim() ? clip(d.statusMessage, 240) : null;
        const isTerminal = status === 'completed' || status === 'failed' || status === 'cancelled';
        const mcpTask = {
          taskId: String(d.taskId),
          status,
          statusMessage,
          cancellable: d.cancellable !== false && !isTerminal,
        };
        const patch = { mcpTask };
        if (status === 'cancelled') patch.state = 'denied';
        else if (status === 'failed') patch.state = 'error';
        const frame = this.#card(callId, patch);
        if (statusMessage) {
          this.#status({ phase: 'tool', code: 'mcp-task', text: statusMessage, args: { tool: entry.card.name, taskId: mcpTask.taskId, status } });
        }
        if (frame) out.push(frame);
        break;
      }
      case 'job/settled':
        this.jobEnds.set(d.jobId, jobEnd(d));
        out.push(...this.#endJob(d.jobId));
        break;
      case 'tool/call': {
        if (NO_CARD.has(d.name)) break;
        const args = parseArguments(d.arguments);
        const card = { ...presentTool({ callId: d.callId, name: d.name, args }), state: 'running' };
        this.tools.set(d.callId, { card, calledAt: e.time, seq: e.seq, requestedUnder: this.policy });
        const draft = this.composing.get(d.callId);
        this.composing.delete(d.callId);
        if (draft && draft.bytes > 0 && !NO_CARD.has(d.name)) out.push(draft.frame({ done: true }));
        this.running.push(d.callId);
        this.#status(toolUpdate('tool', 'tool', d.name, args, {}, { args: { tool: d.name, verb: card.verb, target: card.target } }));
        out.push({ type: 'agent-tool', tool: card });
        break;
      }
      case 'approval/asked': {
        if (!d.callId) break;
        this.asked.set(d.id, d.callId);
        // The app itself asks to start the check of a goal (plugins/strata-goal.mjs): no call of the model, the question names the command.
        if (d.callId.startsWith('check-') && !this.tools.has(d.callId)) this.tools.set(d.callId, { card: presentTool({ callId: d.callId, name: d.toolName, args: { command: d.reason } }), calledAt: e.time, seq: e.seq, requestedUnder: this.policy, app: true });
        const entry = this.tools.get(d.callId);
        // The mode can change between the call and its question: what was asked under Ask first stays visible.
        if (this.policy === 'never' && entry?.requestedUnder !== 'ask') break;
        this.#status({ phase: 'approval', code: 'waiting-approval', text: 'Waiting for your answer…', args: { tool: entry?.card.name ?? '' } });
        const frame = this.#card(d.callId, { state: 'proposed', effect: clip(d.reason ?? entry?.card.effect ?? 'Needs your approval.', 400), ...askClosed(d.reason, entry?.card.ask) });
        if (frame) out.push(frame);
        break;
      }
      case 'approval/decided': {
        const callId = this.asked.get(d.id);
        if (callId && this.policy === 'never' && this.tools.get(callId)?.card.state !== 'proposed' && d.outcome !== 'allowed-once') {
          this.byPolicy.add(callId); this.denied.add(callId);
          const frame = this.#card(callId, { state: 'denied', result: NOT_IN_MODE });
          if (frame) out.push(frame);
          break;
        }
        this.#afterTool();
        const frame = callId ? this.decide(callId, d.outcome) : null;
        if (frame) out.push(frame);
        if (frame?.tool.state === 'running' && this.tools.get(callId).app) out.push(this.#card(callId, { state: 'done', result: '' }));      // no result of a call will come
        break;
      }
      case 'tool/result': {
        const callId = d.message?.toolCallId;
        const entry = this.tools.get(callId);
        if (!entry) break;
        this.running = this.running.filter(id => id !== callId);
        this.#afterTool();
        // Plan refused it before it ran: the sentence of the mode.
        if (d.message?.isError === true && resultText(d.message).includes(PLAN_ONLY)) { this.byPolicy.add(callId); this.denied.add(callId); }
        const denied = this.denied.has(callId);
        const batch = entry.card.name === 'read_batch' && !denied && !d.message?.isError
          ? batchReceipt(d.message, entry.card.args?.ranges) : null;
        const ended = d.message?.isError ? null : shellEnd(entry.card.name, d.message);
        const http = entry.card.name === 'web_fetch' ? Number(/^Fetched \S+ \(HTTP (\d{3})\)/.exec(d.message?.content?.[0]?.text ?? '')?.[1]) || null : null;
        const isError = d.message?.isError === true || batch?.failed === true || ended !== null || http >= 400;
        const result = batch?.text ?? resultText(d.message), background = isError || denied ? undefined : backgroundJob(entry.card.name, d.message);
        const frame = this.#card(callId, {
          state: denied ? 'denied' : isError ? 'error' : 'done',
          // On a refused card the model's own text ("the user rejected ...") is not for the person.
          result: this.byPolicy.has(callId) ? NOT_IN_MODE : denied ? (entry.card.result ?? 'Denied. Nothing ran.') : ended || http ? result : isError ? withPlain(result, entry.card.name) : outcomeText(entry.card.name, result, entry.card.args),
          ...(background ? { background } : {}), ...(ended?.unsure ? { unsure: true } : {}),
          ...(ended && ended.exit !== null ? { exit: ended.exit } : {}), ...(http ? { http } : {}),
          durationMs: Math.max(0, (e.time ?? 0) - entry.calledAt),
        });
        if (frame) out.push(frame);
        if (background) out.push(...this.#endJob(background));   // a quick one has ended before this result
        else if (!denied && !isError) out.push(...this.#supersede(callId));
        if (!denied && entry.card.name === ADMIN_TOOL_NAME && result.startsWith(ADMIN_REFUSED)) {
          out.push({ type: 'delta', own: true, text: `\n\n${ADMIN_REFUSED_LINE}\n\n`, key: ADMIN_REFUSED_LINE, values: [], noteReason: 'admin-refused' });
        }
        const blockedAt = result.indexOf(BLOCKED_REASON);
        if (blockedAt >= 0 && !this.blockedSaid?.has(callId)) {
          const shown = /\(([^()]*)\)\s*$/.exec(result.slice(blockedAt + BLOCKED_REASON.length))?.[1] ?? '';
          (this.blockedSaid ??= new Set()).add(callId);
          out.push({ type: 'delta', own: true, text: `\n\n${fill(BLOCKED_LINE, [shown])}\n\n`, key: BLOCKED_LINE, values: [shown], noteReason: 'blocked-folder' });
        }
        break;
      }
      case 'compaction/start':
        this.summarizing = true;
        this.compactionSummaryTokens = null;
        this.#status({ phase: 'compacting', code: 'compacting', text: FIT_TEXT.summarizing, key: FIT_TEXT.summarizing, values: [] });
        break;
      case 'compaction/summary': {
        if (!this.summarizing) break;
        const outTok = Number(d.usage?.outputTokens);
        if (Number.isSafeInteger(outTok) && outTok > 0) {
          this.compactionSummaryTokens = outTok;
        } else {
          const text = typeof d.summary === 'string' ? d.summary
            : typeof d.text === 'string' ? d.text
            : Array.isArray(d.content) ? d.content.map(p => (typeof p?.text === 'string' ? p.text : '')).join('') : '';
          if (text.trim()) this.compactionSummaryTokens = Math.max(1, Math.ceil(text.length / 4));
        }
        break;
      }
      case 'compaction/end':
        if (!this.summarizing) break;
        this.summarizing = false;
        this.#afterTool();
        if (!d.error) {
          const before = this.window > 0 && this.contextTokens ? Math.min(100, Math.round(100 * this.contextTokens / this.window)) : null;
          const text = before === null ? FIT_TEXT.summarizedShort : FIT_TEXT.summarizedWas;
          const values = before === null ? [] : [before];
          const explicitPost = Number(d.postTokens);
          const postTokens = Number.isSafeInteger(explicitPost) && explicitPost > 0 ? explicitPost
            : Number.isSafeInteger(this.compactionSummaryTokens) && this.compactionSummaryTokens > 0 ? this.compactionSummaryTokens
            : null;
          this.compactionSummaryTokens = null;
          this.contextTokens = postTokens;
          out.push({ type: 'delta', own: true, text: '\n\n' + fill(text, values) + '\n\n', key: text, values, noteReason: 'compacted' });
          out.push({ type: 'context', contextTokens: this.contextTokens, contextMax: this.window || undefined, compacted: true });
        } else {
          this.compactionSummaryTokens = null;
        }
        break;
      case 'turn/start':
        // A helper reported back and the parent goes on: a new paragraph.
        this.ended = null;
        this.gap = ''; this.gapSent = null;
        if (this.emittedAny) out.push({ type: 'delta', text: '\n\n' });
        break;
      case 'turn/end':
        this.ended = d.reason ?? { kind: 'completed' };
        break;
      default:
        break;
    }
    return out;
  }

  decide(callId, outcome) {
    if (!this.tools.has(callId)) return null;
    // `approved`: the card says that the person allowed it, not only that it ran.
    if (outcome === 'allowed-once') return this.#card(callId, { state: 'running', approved: true });
    this.denied.add(callId);
    return this.#card(callId, { state: 'denied', result: outcome === 'rejected' ? 'Denied. Nothing ran.' : outcome === 'cancelled' ? 'Cancelled. Nothing ran.' : 'No one could answer this request, so nothing ran.' });
  }

  /** What the model was writing when the length limit cut the reply. */
  cut() {
    return { tokens: this.lastOutput, calls: cutCalls(this.composing.values()) };
  }

  /** The model was asked to carry on: the calls it lost are not pending any more. */
  clearCut() { const frames = this.#dropDrafts(); this.ended = null; return frames; }

  /** Takes the cards of calls that will never be whole off the page. */
  #dropDrafts() {
    const frames = [...this.composing.values()].filter(d => d.bytes > 0 && !NO_CARD.has(d.name)).map(d => d.frame({ done: true, lost: true }));
    this.composing.clear();
    return frames;
  }

  finish(options = {}) {
    const cutInfo = this.ended?.kind === 'max-tokens' ? this.cut() : null;
    const dropped = this.#dropDrafts();
    const terminal = this.#finished(options, cutInfo);
    Object.assign(terminal.at(-1), this.accounting(options));
    return [...dropped, ...terminal];
  }

  #finished({ model, contextMax, engine = null } = {}, cutInfo = null) {
    const reason = this.ended ?? { kind: 'interrupted' };
    const durationMs = this.#elapsed(Date.now());
    const usage = this.usageSeen
      ? { tokensIn: this.tokensIn, tokensOut: this.tokensOut, usageSource: 'reported' }
      : { tokensIn: null, tokensOut: null, usageSource: 'unavailable' };
    const decoded = this.decode();
    const generated = this.usageSeen && this.tokensOut > 0 ? this.tokensOut : decoded.tokens;
    // The engine's own speed where the bridge could read it (what the Monitor shows), else the stream's. A very short reply has almost no span: then the time from its
    // first chunk to now, when no tool ran.
    let tps = null;
    if (engine?.tps > 0) tps = engine.tps;
    else if (generated > 0 && decoded.seconds >= 0.3) tps = Number((generated / decoded.seconds).toFixed(1));
    else if (generated > 0 && this.tools.size === 0 && this.firstTokenAt && Date.now() - this.firstTokenAt >= 50) tps = Number((generated / ((Date.now() - this.firstTokenAt) / 1000)).toFixed(1));
    const promptTps = engine?.promptTps > 0 ? engine.promptTps : null;
    const base = {
      ...(tps ? { source: engine?.tps > 0 ? 'engine' : 'stream' } : {}),
      ...(this.usageSeen && this.usage.readReports === this.usage.requests ? { cachedTokens: this.usage.read } : {}),
      durationMs, ttftMs: this.firstTokenAt === null ? null : this.#elapsed(this.firstTokenAt), model, contextMax, tps, ...(promptTps ? { promptTps } : {}), contextTokens: this.contextTokens };
    const done = more => [{ type: 'done', ...base, ...usage, ...more }];
    switch (reason.kind) {
      case 'completed': return done({ finishReason: 'stop' });
      case 'max-tokens': return done({ finishReason: 'length', cut: cutInfo });
      case 'aborted': return done({ finishReason: 'aborted', cancelled: true });
      case 'error': {
        const raw = String(reason.error?.message ?? ''), full = isContextFailure(reason.error), plain = friendlyFailure(reason.error), words = plain !== clip(raw, 400) && serverWords(reason.error);
        const message = words ? fill('The model server gave an error. It said: “{0}”.', [words]) : plain;
        return [{ type: 'error', message, code: full ? 'CONTEXT_WINDOW_EXCEEDED' : reason.error?.code ?? 'UNKNOWN', ...(full ? { key: FIT_TEXT.full } : {}), ...(raw && message !== raw ? { details: raw } : {}) }];
      }
      case 'blocked':
        return [{ type: 'error', message: 'The assistant stopped, because a rule blocked this reply.', code: 'BLOCKED' }];
      default:
        return [{ type: 'error', message: 'The agent turn was interrupted before it finished.', code: 'INTERRUPTED' }];
    }
  }
}

/** The Harness's baseline for somebody who joins in the middle of a reply (`assistantStream.activeAttempt` of a snapshot), as the live items consume() reads. */
export function baselineItems(baseline, skip = 0) {
  const a = baseline?.activeAttempt;
  if (!a || !Array.isArray(a.stream)) return [];
  let index = 0;
  const out = [];
  const item = chunk => out.push({ type: 'assistant-stream', frame: { type: 'chunk', attemptId: a.attemptId, index, chunk } });
  for (const r of a.stream) {
    if (r?.type === 'chunk' && r.chunk) {
      if (index >= skip) item(r.chunk);
      index++;
      continue;
    }
    const tool = r?.type === 'tool-call-chunks';
    const parts = tool ? r.args : r?.type === 'text-chunks' || r?.type === 'reasoning-chunks' ? r.texts : null;
    if (!Array.isArray(parts)) continue;
    // What is shown already is not made again.
    const start = Math.min(parts.length, Math.max(0, skip - index));
    index += start;
    for (let i = start; i < parts.length; i++, index++) {
      if (tool) item({ type: 'tool-call-delta', index: r.index, id: r.id, ...(i === 0 && r.name ? { name: r.name } : {}), argumentsDelta: parts[i] });
      else item({ type: r.type === 'text-chunks' ? 'text-delta' : 'reasoning-delta', index: r.index, text: parts[i] });
    }
  }
  return out;
}

/** Does the conversation not fit the window (the server's code, or its words)? A refusal of the key, the credit or the rate is something else, also when it names the window. */
export function isContextFailure(failure) {
  return isContextOverflow(failure) || !refusedFor(failure?.message) && /context window|too long for|exceeds the context/i.test(String(failure?.message ?? ''));
}

/** A failure of the model in words the person can act on. */
export function friendlyFailure(failure) {
  const message = String(failure?.message ?? 'The model request failed.');
  if (isContextFailure(failure)) return FIT_TEXT.full;
  const online = PAID_REFUSAL.exec(message)?.[1];
  if (online) return fill(PAID_LINE, [online]);
  if (/ECONNREFUSED|fetch failed|model server could not be reached|^connection error/i.test(message)) return `The model is not reachable. ${clip(message, 200)}`;
  if (failure?.code === 'QUOTA') return 'The account of this model has no credit left. Add credit at the provider, then continue.';
  if (/Local model route unavailable/.test(message)) return 'The local model stopped or reloaded during this turn. Send your message again to continue.';   // llm-shape.mjs (#12866)
  if (/Unknown model route/.test(message)) return 'This API model is no longer available. Choose another model in the chat picker.';   // llm-shape.mjs
  if (/idle timeout/.test(message)) return GUARD_NOTES['silent-model'];
  const said = saidBy(message);
  // Only the number of the answer counts, not one in its text. A 403 with a reason (a country, a limit) and a rate limit are shown with it: both may name the API key.
  if (/^[^{<]{0,40}\b401\b/.test(message) || failure?.code !== 'RATE_LIMIT' && !/^403\b/.test(message) && /credential|api key/i.test(message) || failure?.code === 'AUTH' && said === message) return 'The model rejected the credentials. Check the connection in Settings.';
  return clip(said, 400);
}

/** The words in a server's answer: '400: {"message":"bad request",...}' is "bad request", a page of HTML is its title. What a provider behind OpenRouter said stands below it. */
function saidBy(raw) {
  let body = null; const last = raw.slice(raw.lastIndexOf('\n{') + 1);
  try { body = JSON.parse(/^\d{3}:? (".+")$/s.exec(raw)?.[1] ?? last.slice(last.indexOf('{'), last.lastIndexOf('}') + 1)); } catch { /* plain text */ }
  return [body, body?.message, body?.error?.message, body?.error, body?.detail, body?.detail?.[0]?.msg, /<title>([^<]+)/i.exec(raw)?.[1]].find(x => typeof x === 'string' && x.trim())?.trim() ?? raw;
}

/** What the server itself said, or null when friendlyFailure has a sentence for it. */
export function serverWords(failure) {
  const said = saidBy(String(failure?.message ?? ''));
  return said && friendlyFailure(failure) === clip(said, 400) ? clip(said.trim().replace(/[.\s]+$/, ''), 300) : null;
}
