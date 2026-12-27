/**
 * Pure projections from Harness facts to the frames the chat UI already renders.
 *
 * No I/O here, so the mapping can be tested without an agent. The inputs are the two things a
 * `session/follow` stream carries: durable session events (`tool/call`, `approval/asked`,
 * `tool/result`, `turn/end`, ...) and the process-local `assistant-stream` frames (text and
 * reasoning deltas, usage).
 */

import { toolUpdate, TokenCount, fmtTokens } from './status.mjs';
import { askFor } from './ask.mjs';
import { FIT_TEXT, fill } from './context-fit.mjs';
import { UsageMeter } from './usage.mjs';
import { isContextOverflow } from './context-budget.mjs';
import { ToolDraft, cutCalls } from './reply-cut.mjs';
import { REFUSED as ADMIN_REFUSED } from './admin-tool-mcp.mjs';
import { BLOCKED_REASON } from './plugins/strata-gate.mjs';

const SHELL = new Set(['pwsh', 'bash', 'job_kill', 'job_output', 'job_list']);
const WRITE = new Set(['write', 'edit']);
const READ = new Set(['read', 'read_batch', 'find_tools', 'result_range', 'glob', 'grep', 'read_image', 'working_directory', 'todo_write', 'get_goal', 'list_agents', 'skill', 'present']);

/** Delegation tools have no card: the helper agents show as rows, and the tool's raw reply ("started subagent <id>") is not for the person. */
export const NO_CARD = new Set(['subagent', 'subagent_fork', 'send_message', 'interrupt_agent', 'list_agents']);

export function toolScope(name) {
  if (SHELL.has(name)) return 'shell';
  if (WRITE.has(name)) return 'write';
  if (READ.has(name)) return 'read';
  return 'connected';
}

/** Shown on a card the mode refused (Plan, Bypass): the model's own error text would say "the user rejected". */
export const NOT_IN_MODE = 'Not allowed in this mode. Nothing ran.';

const clip = (value, max) => {
  const text = String(value ?? '');
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
};

export function parseArguments(raw) {
  if (raw && typeof raw === 'object') return raw;
  try { const v = JSON.parse(String(raw ?? '{}')); return v && typeof v === 'object' ? v : {}; } catch { return {}; }
}

/**
 * One plain sentence and one short detail per tool, so a card never shows raw JSON or an internal tool name as its
 * explanation. Unknown tools (a connected MCP server's) fall back to a generic sentence with their arguments.
 */
/** #5968: Run as administrator (admin-tool-mcp.mjs) and the line the reply gets when the person chose No at the Windows prompt. */
const ADMIN_TOOL_NAME = 'mcp__strata-admin__run_as_administrator';
const ADMIN_REFUSED_LINE = 'Administrator rights were refused at the Windows prompt.';
/** #5737: the line the reply gets when the gate refused a call that named a blocked folder ({0}: the folder as the person entered it). */
const BLOCKED_LINE = 'Blocked: {0} is in your blocked folders (Settings → Tools).';
const WORDS = {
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
  present: a => ['Shows you a result.', a.file_path ?? a.path ?? a.title],
  create_goal: a => ['Sets a goal to work towards.', a.objective],
  update_goal: a => ['Updates the goal.', a.objective ?? a.status ?? ''],
  get_goal: () => ['Checks the current goal.', ''],
  web_fetch: a => ['Opens a web page.', a.url],
  web_search: a => ['Searches the web.', Array.isArray(a.queries) ? a.queries.join('; ') : a.query],
  workflow: a => ['Runs a multi-step plan.', a.description ?? a.name ?? ''],
  job_list: () => ['Checks the background tasks.', ''],
  job_output: a => ['Reads what a background task printed.', a.job_id ?? a.id],
  job_kill: a => ['Stops a background task.', a.job_id ?? a.id],
  lsp: a => ['Looks up how the code fits together.', a.file_path],
};

/**
 * What a card says it is doing, in the person's words: [while it runs, when it worked, when it failed]. The UI translates
 * these fixed sentences and writes the target (a file path, the command) beside them, so a row never shows `pwsh · Ran`.
 */
const VERBS = {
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
  working_directory: ['Checking the folder', 'Checked the folder', "Couldn't check the folder"],
  job_list: ['Checking background tasks', 'Checked background tasks', "Couldn't check background tasks"],
  job_output: ['Reading a background task', 'Read a background task', "Couldn't read the background task"],
  job_kill: ['Stopping a background task', 'Stopped a background task', "Couldn't stop the background task"],
};
const GENERIC_VERBS = ['Using a tool', 'Used a tool', 'The tool failed'];
/** The browser tool server's tools (Settings -> Tools): the card says what happened to the page, not the tool's internal name. */
const BROWSER_VERBS = {
  browser_search: ['Searching in the browser', 'Searched in the browser', "Couldn't search in the browser"],
  browser_open: ['Opening a page in the browser', 'Opened a page in the browser', "Couldn't open the page"],
  browser_navigate: ['Opening a page in the browser', 'Opened a page in the browser', "Couldn't open the page"],
  browser_click: ['Clicking on the page', 'Clicked on the page', "Couldn't click on the page"],
  browser_hover: ['Pointing at the page', 'Pointed at the page', "Couldn't point at the page"],
  browser_type: ['Typing on the page', 'Typed on the page', "Couldn't type on the page"],
  browser_fill_form: ['Typing on the page', 'Typed on the page', "Couldn't type on the page"],
  browser_press: ['Pressing a key on the page', 'Pressed a key on the page', "Couldn't press the key"],
  browser_press_key: ['Typing on the page', 'Typed on the page', "Couldn't type on the page"],
  browser_scroll: ['Scrolling the page', 'Scrolled the page', "Couldn't scroll the page"],
  browser_set_viewport: ['Resizing browser viewport', 'Resized browser viewport', "Couldn't resize viewport"],
  browser_inspect_design: ['Inspecting page design', 'Inspected page design', "Couldn't inspect page design"],
  browser_update_html: ['Updating live HTML preview', 'Updated live HTML preview', "Couldn't update HTML preview"],
  browser_snapshot: ['Looking at the page', 'Looked at the page', "Couldn't look at the page"],
  browser_take_screenshot: ['Looking at the page', 'Looked at the page', "Couldn't look at the page"],
  browser_evaluate: ['Running a small program on the page', 'Ran a small program on the page', "Couldn't run the program on the page"],
  browser_run_code: ['Running a small program on the page', 'Ran a small program on the page', "Couldn't run the program on the page"],
  browser_wait_for: ['Waiting for the page', 'Waited for the page', "Couldn't wait for the page"],
  browser_navigate_back: ['Going back a page', 'Went back a page', "Couldn't go back"],
  browser_tabs: ['Managing browser tabs', 'Managed browser tabs', "Couldn't manage the browser tabs"],
  browser_close: ['Closing the browser page', 'Closed the browser page', "Couldn't close the browser page"],
};
const BROWSER_GENERIC = ['Using the browser', 'Used the browser', 'The browser step failed'];
const MEMORY_VERBS = {
  memory_remember: ['Saving to memory', 'Saved to memory', "Couldn't save to memory"],
  memory_recall: ['Recalling memory', 'Recalled memory', "Couldn't recall memory"],
  memory_list: ['Checking saved memory', 'Checked saved memory', "Couldn't check saved memory"],
  memory_forget: ['Removing from memory', 'Removed from memory', "Couldn't remove from memory"],
  workspace_search: ['Searching the codebase', 'Searched the codebase', "Couldn't search the codebase"],
};
const BROWSER_PREFIX = 'mcp__browser__', VISUAL_BROWSER_PREFIX = 'mcp__strata-visual-browser__', MEMORY_PREFIX = 'mcp__strata-memory__', INSTRUCTIONS_PREFIX = 'mcp__strata-instructions__', COMMANDS_PREFIX = 'mcp__strata-commands__';
/** The person's own tool's name as they wrote it (spaces for underscores). */
const ownToolName = name => name.replace(/^mcp__strata-(?:instructions|commands)__/, '').replace(/_/g, ' ');
/** The three sentences (running, worked, failed) for a tool, and whether this is one the app knows by name. */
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

/** The sentence for a card in this state (the first for a running or waiting card). */
export function toolVerb(name, state) {
  const v = verbsFor(name).verbs;
  return state === 'error' ? v[2] : state === 'done' ? v[1] : v[0];
}
/** The ToolCall fields the card needs, from one Harness tool call. */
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

/** The tool and its arguments as one string, keys in a fixed order: two cards with the same signature are the same call (#7184). */
export function callSignature(card) {
  const sorted = value => Array.isArray(value) ? value.map(sorted)
    : value && typeof value === 'object' ? Object.fromEntries(Object.keys(value).sort().map(k => [k, sorted(value[k])])) : value;
  try { return `${card.name}\u0000${JSON.stringify(sorted(card.args ?? {}))}`; } catch { return `${card.name}\u0000?${card.id}`; }
}

/** A tool's failure in plain words, or null when there is nothing better than the original text. */
export function plainToolError(text) {
  const t = String(text ?? '');
  if (/non-public ip|enotfound|getaddrinfo|web fetch failed|econnrefused|econnreset|etimedout|fetch failed/i.test(t)) return 'That web page could not be opened. Check the address and your internet connection.';
  if (/invalid arguments|missing required property|not a declared property/i.test(t)) return 'The assistant asked this tool in the wrong way. It will usually try again.';
  if (/unknown or no longer available/i.test(t)) return 'That skill is not available.';
  if (/cannot modify|must (?:first )?be read|has not been read|changed since/i.test(t)) return 'The file could not be changed. It may need to be read again first, or it changed in the meantime.';
  if (/sandbox|access denied|permission denied|eacces|eperm/i.test(t)) return 'The computer did not allow this.';
  if (/timed out|timeout/i.test(t)) return 'This took too long and was stopped.';
  if (/does not declare image input|image input/i.test(t)) return 'Picture reading is off for this model. Open Models and turn on Read pictures for it (load it again if it is a local model), or choose a model that reads pictures.';
  if (/extension|not a supported image|cannot read/i.test(t)) return 'This file could not be read.';
  return null;
}

/** A failed tool's result: the plain sentence first, the original text after it (the card's disclosure is the Details). */
export function withPlain(raw) {
  const plain = plainToolError(raw);
  return plain ? `${plain}\n\nDetails: ${raw.replace(/^Error:\s*/, '')}` : raw;
}

/** What a launch that printed nothing proves, and no more. */
export const LAUNCHED_TEXT = 'The command finished without an error, so the program was started. Strata cannot confirm that a window or page actually opened.';

/** A command whose whole point is to open something: it has no output to show when it worked. */
const LAUNCH = /(^|[\s;|&(])(start-process|start|invoke-item|ii|explorer(?:\.exe)?|xdg-open|open|notepad(?:\.exe)?|code)(?=[\s;|&)]|$)/i;

/**
 * A command that succeeded and printed nothing says so in words (the card used to show "(no output)" under a "Ran" that could not
 * tell the person whether anything happened). Opening a folder or a window is not something a command can prove it did, so the
 * sentence says only what is known.
 */
export function outcomeText(tool, text, args = {}) {
  if (tool === 'pwsh' || tool === 'bash') {
    // In the read-only modes PowerShell runs in Constrained Language Mode and complains about the Harness's own output-encoding line:
    // noise appended after a command that worked. It says nothing about the command, so it is not shown.
    text = text.replace(/\r?\n?\[stderr\]\r?\n(?:Cannot create type\. Only core types are supported in this language mode\.[\s\S]*?CannotCreateTypeConstrainedLanguage\s*)+$/, '');
    if (!text.trim()) text = '(no output)';
  }
  // Starting a program or opening a folder prints nothing when it worked, and also when it did not (a browser given a file:// address, a
  // program that closed at once). T9 / #3576: the card used to say "was opened", and the model repeated it ("I previewed it in a browser to
  // confirm it renders"). It says what is known: the command returned without an error.
  if ((tool === 'pwsh' || tool === 'bash') && /^\(no output\)$/.test(text.trim()) && LAUNCH.test(String(args?.command ?? ''))) return LAUNCHED_TEXT;
  if ((tool === 'pwsh' || tool === 'bash') && /^\(no output\)$/.test(text.trim())) return 'The command finished without any error. It printed nothing, so there is nothing more to show.';
  return text;
}

// The batch envelope may succeed with an individual permission failure. Keep the model-facing
// result intact. The activity card gets a bounded view with the failed rows first.
function batchReceipt(message, ranges) {
  const raw = message?.content?.[0]?.text;
  if (!Array.isArray(ranges) || typeof raw !== 'string' || raw.length > 96000) return null;
  let rows;
  try { rows = JSON.parse(raw); } catch { return null; }
  if (!Array.isArray(rows) || rows.length > 4 || rows.length !== ranges.length ||
      rows.some((r, i) => r?.range !== i + 1 || typeof r.ok !== 'boolean' || typeof r.text !== 'string')) return null;
  const failed = rows.some(r => !r.ok);
  if (failed) rows.sort((a, b) => Number(a.ok) - Number(b.ok));
  return { failed, text: rows.map(r => `[${r.range}] ${clip(r.text, 960)}`).join('\n') };
}

/** Text of a tool-result message, bounded. */
export function resultText(message) {
  const parts = Array.isArray(message?.content) ? message.content : [];
  const text = parts.map(p => (p?.type === 'text' ? p.text : p?.type ? `[${p.type}]` : '')).join('\n').trim();
  return clip(text || '(no output)', 4000);
}

/**
 * Accumulates one turn's frames. Feed it follow items; it returns the frames to send.
 * It owns the per-turn state (tool cards, usage, text emitted) so the I/O layer stays thin.
 */
export class TurnProjector {
  /**
   * `policy` is the session's approval policy for this turn. Under `never` the Harness rejects an ask by itself, so
   * no question ever reaches the person: the card goes straight from running to denied, without a moment where it
   * offers Approve and Deny buttons that would do nothing.
   * `catchUp` is for a turn followed only after it began (one the Harness started by itself): a committed reply no live frame carried is
   * shown whole, because its stream went by before anyone listened.
   */
  constructor({ startedAt = Date.now(), policy = 'ask', window = 0, catchUp = false } = {}) {
    this.startedAt = startedAt;
    this.catchUp = catchUp;
    this.window = Number(window) || 0;   // the model's window, for the figures in the line that says the chat was summarised
    this.summarizing = false;
    this.policy = policy;
    this.byPolicy = new Set();       // callIds the approval policy rejected without asking
    this.tools = new Map();          // callId -> { card, calledAt }
    this.usage = new UsageMeter();
    this.firstTextAt = null;
    this.contextTokens = null;       // the LAST model request's prompt + reply: what the context holds now (the sums above count every request again)
    this.firstTokenAt = null;
    this.streams = new Map();        // attemptId -> { first, last, chunks, chars }: the time a model request actually spent producing
    this.lastStats = 0;
    this.emittedText = new Map();    // attemptId -> chars sent live
    this.ended = null;               // the turn/end reason, once seen
    this.denied = new Set();         // callIds a human or the policy rejected
    this.asked = new Map();          // approval id -> callId
    this.onStatus = null;            // (update) => void: what the assistant is doing now (status.mjs); set by the bridge
    this.reasoning = new TokenCount();
    this.composing = new Map();      // callId -> ToolDraft: a tool call the model is still writing (still here at a cut reply = it was lost)
    this.lastOutput = 0;             // tokens the LAST model request produced
    this.running = [];               // callIds of tools that are running, oldest first
  }

  get tokensIn() { return this.usage.input; }
  get tokensOut() { return this.usage.output; }
  get usageSeen() { return this.usage.reported > 0; }

  // Wall-clock timings include setup. Engine attribution still uses the later runtime start.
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

  /** After a tool ends: another tool still running is what is happening, otherwise the model is working out what to do next. */
  #afterTool() {
    const id = this.running.at(-1);
    const card = id ? this.tools.get(id)?.card : null;
    if (card) this.#status(toolUpdate('tool', 'tool', card.name, card.args, {}, { args: { tool: card.name, verb: card.verb, target: card.target } }));
    else this.#status({ phase: 'waiting', code: 'model-working', text: 'Working out the next step…' });
  }

  /**
   * #7184: a call that worked marks the earlier FAILED cards of the same tool with the same arguments (this turn) `superseded`, and the page stops
   * drawing them: it said "failed" about a step that later went through (a page that did not open and then opened). Only an identical call counts;
   * the same goal reached by another tool or other arguments cannot be told from a new step without guessing, so that row stays.
   */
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
    entry.card.verb = toolVerb(entry.card.name, entry.card.state);
    return { type: 'agent-tool', tool: entry.card };
  }

  /* The speed shown while a reply streams, and after it: everything the model generated (reasoning and tool calls included) over the time its
     requests spent producing it, not over the whole turn (tool runs and the wait for the prompt are not decoding). One stream per model
     request; tokens are one per streamed chunk, or characters / 4 when a server batches. */
  #produced(attemptId, text, out) {
    const now = Date.now();
    const s = this.streams.get(attemptId) ?? { first: now, last: now, chunks: 0, chars: 0 };
    s.last = now; s.chunks += 1; s.chars += text.length;
    this.streams.set(attemptId, s);
    if (now - this.lastStats < 400) return;
    const { tokens, seconds } = this.decode();
    if (seconds < 0.5) return;
    this.lastStats = now;
    out.push({ type: 'stats', elapsedMs: this.#elapsed(now), tokensOut: tokens, tps: Number((tokens / seconds).toFixed(1)), source: 'stream' });
  }

  decode() {
    let tokens = 0, ms = 0;
    for (const s of this.streams.values()) { tokens += s.chars / Math.max(1, s.chunks) < 8 ? s.chunks : Math.ceil(s.chars / 4); ms += s.last - s.first; }
    return { tokens, seconds: ms / 1000 };
  }

  /** Process one `session/follow` item (event or assistant-stream). Returns frames. */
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
          out.push({ type: 'delta', text: c.text });
        } else if (c.type === 'reasoning-delta' && c.text) {
          this.firstTokenAt ??= Date.now();
          this.#produced(f.attemptId, c.text, out);
          // The count is for the model's current thinking (each model request starts again from zero), not the whole turn.
          const newAttempt = this.reasoningAttempt !== undefined && this.reasoningAttempt !== null && this.reasoningAttempt !== f.attemptId;
          if (this.reasoningAttempt !== f.attemptId) { this.reasoning = new TokenCount(); this.reasoningAttempt = f.attemptId; }
          this.reasoning.add(c.text);
          const piece = newAttempt && !/^\s*\n/.test(c.text) ? `\n\n${c.text}` : c.text;
          this.#status({ phase: 'thinking', code: 'thinking', text: `Thinking… ${fmtTokens(this.reasoning.tokens)} tokens`, key: 'Thinking… {0} tokens', values: [fmtTokens(this.reasoning.tokens)], tokens: this.reasoning.tokens, args: { tokens: this.reasoning.tokens } });
          out.push({ type: 'reasoning', text: piece });
        } else if (c.type === 'tool-call-delta' && c.id) {
          this.firstTokenAt ??= Date.now();
          // The model is writing a tool call. For a big file this is the long silent part: nothing else arrives until it is finished.
          const call = this.composing.get(c.id) ?? new ToolDraft(c.id, c.name ?? '');
          if (c.name) call.name = c.name;
          const piece = String(c.argumentsDelta ?? '');
          // Writing a tool call (a whole file, say) is decoding too: its tokens are in the engine's output count, so its time belongs in the speed.
          this.#produced(f.attemptId, piece, out);
          call.add(piece);
          this.composing.set(c.id, call);
          if (call.name && !NO_CARD.has(call.name)) {
            const target = call.target;
            const args = target ? { file_path: target, url: target } : {};
            this.#status(toolUpdate('preparing', 'preparing-tool', call.name, args, { bytes: call.bytes }, { args: { tool: call.name, verb: toolVerb(call.name, 'running'), target: target ?? '', bytes: call.bytes } }));
            // The live data path of a file being written (AGENT-LOST): the name, a growing size and the tail of the text, at most five times a second.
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
    switch (e.type) {
      case 'assistant/message': {
        // Reconcile a text the live frames did not fully carry (a socket gap), never duplicating it.
        const live = [...this.emittedText.values()].pop() ?? 0;
        const text = (d.message?.content ?? []).filter(p => p.type === 'text').map(p => p.text).join('');
        if (text.length > live && (live > 0 || this.catchUp)) { if (!live) this.emittedAny = true; out.push({ type: 'delta', text: text.slice(live) }); }
        this.emittedText.clear();
        break;
      }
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
        const entry = this.tools.get(d.callId);
        // A permission change can land between the call and its durable
        // question. Keep an existing Manual request visible after a switch.
        if (this.policy === 'never' && entry?.requestedUnder !== 'ask') break;
        this.#status({ phase: 'approval', code: 'waiting-approval', text: 'Waiting for your answer…', args: { tool: entry?.card.name ?? '' } });
        const patch = { state: 'proposed', effect: clip(d.reason ?? entry?.card.effect ?? 'Needs your approval.', 400) };
        const frame = this.#card(d.callId, patch);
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
        break;
      }
      case 'tool/result': {
        const callId = d.message?.toolCallId;
        const entry = this.tools.get(callId);
        if (!entry) break;
        this.running = this.running.filter(id => id !== callId);
        this.#afterTool();
        const denied = this.denied.has(callId);
        const batch = entry.card.name === 'read_batch' && !denied && !d.message?.isError
          ? batchReceipt(d.message, entry.card.args?.ranges) : null;
        const isError = d.message?.isError === true || batch?.failed === true;
        const result = batch?.text ?? resultText(d.message);
        const frame = this.#card(callId, {
          state: denied ? 'denied' : isError ? 'error' : 'done',
          // A card the person (or the mode) refused keeps its plain sentence; the model's own error text ("the user rejected ...") is not for them.
          result: this.byPolicy.has(callId) ? NOT_IN_MODE : denied ? (entry.card.result ?? 'Denied. Nothing ran.') : isError ? withPlain(result) : outcomeText(entry.card.name, result, entry.card.args),
          durationMs: Math.max(0, (e.time ?? 0) - entry.calledAt),
        });
        if (frame) out.push(frame);
        // #7184: the same call failed earlier in this turn and has now worked: the failed row is no longer true
        if (!denied && !isError) out.push(...this.#supersede(callId));
        // #5968: the person chose No at the Windows administrator prompt: one plain line in the reply, in their language
        if (!denied && entry.card.name === ADMIN_TOOL_NAME && result.startsWith(ADMIN_REFUSED)) {
          out.push({ type: 'delta', own: true, text: `\n\n${ADMIN_REFUSED_LINE}`, key: ADMIN_REFUSED_LINE, values: [], noteReason: 'admin-refused' });
        }
        // #5737: the gate refused a call that named a blocked folder: one plain line in the reply that says which folder
        const blockedAt = result.indexOf(BLOCKED_REASON);
        if (blockedAt >= 0 && !this.blockedSaid?.has(callId)) {
          const shown = /\(([^()]*)\)\s*$/.exec(result.slice(blockedAt + BLOCKED_REASON.length))?.[1] ?? '';
          (this.blockedSaid ??= new Set()).add(callId);
          out.push({ type: 'delta', own: true, text: `\n\n${fill(BLOCKED_LINE, [shown])}`, key: BLOCKED_LINE, values: [shown], noteReason: 'blocked-folder' });
        }
        break;
      }
      case 'compaction/start':
        // The Harness is summarising the older messages to make room: say so while it does, and again (once) when it is done.
        this.summarizing = true;
        this.#status({ phase: 'compacting', code: 'compacting', text: FIT_TEXT.summarizing, key: FIT_TEXT.summarizing, values: [] });
        break;
      case 'compaction/end':
        if (!this.summarizing) break;
        this.summarizing = false;
        this.#afterTool();
        if (!d.error) {
          const before = this.window > 0 && this.contextTokens ? Math.min(100, Math.round(100 * this.contextTokens / this.window)) : null;
          const text = before === null ? FIT_TEXT.summarizedShort : FIT_TEXT.summarizedWas;
          const values = before === null ? [] : [before];
          out.push({ type: 'delta', own: true, text: '\n\n' + fill(text, values), key: text, values, noteReason: 'compacted' });
        }
        break;
      case 'turn/start':
        // The parent woke up again (a helper finished and reported back): the message goes on, as a new paragraph.
        this.ended = null;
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

  /** An approval was decided. `outcome` is the Harness vocabulary. */
  decide(callId, outcome) {
    if (!this.tools.has(callId)) return null;
    // `approved` is what lets the card say "Approved" (the user answered) rather than "Ran" (it never asked).
    if (outcome === 'allowed-once') return this.#card(callId, { state: 'running', approved: true });
    this.denied.add(callId);
    return this.#card(callId, { state: 'denied', result: outcome === 'rejected' ? 'Denied. Nothing ran.' : outcome === 'cancelled' ? 'Cancelled. Nothing ran.' : 'No one could answer this request, so nothing ran.' });
  }

  /** A reply the model could not finish (the turn ended on the length limit): what it was writing, so nothing is lost without a word. */
  cut() {
    return { tokens: this.lastOutput, calls: cutCalls(this.composing.values()) };
  }

  /** The agent was asked to carry on: the calls it lost are not pending any more. */
  clearCut() { const frames = this.#dropDrafts(); this.ended = null; return frames; }

  /** Frames that take the writing cards of calls that will never be whole off the page (the reply was cut, or the turn ended). */
  #dropDrafts() {
    const frames = [...this.composing.values()].filter(d => d.bytes > 0 && !NO_CARD.has(d.name)).map(d => d.frame({ done: true, lost: true }));
    this.composing.clear();
    return frames;
  }

  /** The terminal frames for a finished turn. */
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
    // Answer speed, one definition everywhere: all the tokens the model produced over its decode time. The engine's own figures (the ones the
    // Monitor shows) when the bridge could read them; otherwise the stream's own span. A very short reply has almost no span, so its decode time
    // is then the time from its first chunk to the end of the turn (only when no tool ran, so no tool time is in it): the number is still shown.
    let tps = null;
    if (engine?.tps > 0) tps = engine.tps;
    else if (generated > 0 && decoded.seconds >= 0.3) tps = Number((generated / decoded.seconds).toFixed(1));
    else if (generated > 0 && this.tools.size === 0 && this.firstTokenAt && Date.now() - this.firstTokenAt >= 50) tps = Number((generated / ((Date.now() - this.firstTokenAt) / 1000)).toFixed(1));
    const promptTps = engine?.promptTps > 0 ? engine.promptTps : null;
    const base = {
      ...(tps ? { source: engine?.tps > 0 ? 'engine' : 'stream' } : {}),
      ...(this.usageSeen && this.usage.readReports === this.usage.requests ? { cachedTokens: this.usage.read } : {}),
      durationMs, ttftMs: this.firstTokenAt === null ? null : this.#elapsed(this.firstTokenAt), model, contextMax, tps, ...(promptTps ? { promptTps } : {}), contextTokens: this.contextTokens };
    switch (reason.kind) {
      case 'completed':
        return [{ type: 'done', ...base, ...usage, finishReason: 'stop' }];
      case 'max-tokens':
        return [{ type: 'done', ...base, ...usage, finishReason: 'length', cut: cutInfo }];
      case 'aborted':
        return [{ type: 'done', ...base, ...usage, finishReason: 'aborted', cancelled: true }];
      case 'error':
        return [{ type: 'error', message: friendlyFailure(reason.error), code: isContextFailure(reason.error) ? 'CONTEXT_WINDOW_EXCEEDED' : reason.error?.code ?? 'UNKNOWN', ...(isContextFailure(reason.error) ? { key: FIT_TEXT.full, details: String(reason.error?.message ?? '') } : {}) }];
      case 'blocked':
        return [{ type: 'error', message: 'The agent stopped because this turn was blocked by policy.', code: 'BLOCKED' }];
      default:
        return [{ type: 'error', message: 'The agent turn was interrupted before it finished.', code: 'INTERRUPTED' }];
    }
  }
}

/**
 * The reply a follow opened in the middle of: the Harness's reconnect baseline (`assistantStream.activeAttempt` of a `session/follow` snapshot,
 * its compact records) as the live `assistant-stream` items the projector reads, so the text so far is shown and counted before the rest arrives.
 */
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
    // Do not recreate thousands of already displayed tokens on each reconnect.
    const start = Math.min(parts.length, Math.max(0, skip - index));
    index += start;
    for (let i = start; i < parts.length; i++, index++) {
      if (tool) item({ type: 'tool-call-delta', index: r.index, id: r.id, ...(i === 0 && r.name ? { name: r.name } : {}), argumentsDelta: parts[i] });
      else item({ type: r.type === 'text-chunks' ? 'text-delta' : 'reasoning-delta', index: r.index, text: parts[i] });
    }
  }
  return out;
}

/** Whether a failure is the model server saying the conversation does not fit its window (its code, or the engine's own words). */
export function isContextFailure(failure) {
  return isContextOverflow(failure) || /context window|too long for|exceeds the context/i.test(String(failure?.message ?? ''));
}

/** A model-route failure in words a user can act on. */
export function friendlyFailure(failure) {
  const message = String(failure?.message ?? 'The model request failed.');
  if (isContextFailure(failure)) return FIT_TEXT.full;
  if (/ECONNREFUSED|fetch failed|connect/i.test(message)) return `The model is not reachable. ${clip(message, 200)}`;
  if (/401|403|credential|api key/i.test(message)) return 'The model rejected the credentials. Check the connection in Settings.';
  return clip(message, 400);
}
