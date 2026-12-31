/**
 * The Strata approval gate: a small Harness plugin (plain ESM, loaded by absolute path from the profile).
 *
 * The Harness only asks when a tool escalates its sandbox: a blocked attempt first, and the card on the model's second try. In Manual this plugin asks BEFORE a
 * change runs, through the Harness's own approval service: one card for each change, and nothing has run when it appears. It listens to `tools/pre-execute`.
 * Manual runs with the sandbox open, so an approved change can really happen; the approval is the control, and whatever is not proven to only read asks.
 *
 * Helpers. The Harness pins the approval policy of a helper to `never`: its requests are rejected on the spot. The gate writes `ask` into the log of a helper of
 * a Manual chat, so its request reaches the same card. Helpers of the other modes keep `never`.
 *
 * The command `/strata-gate` lets the host confirm that the gate is loaded before a Manual turn starts: without it the sandbox would be open and nobody asking.
 */

import { readFileSync, realpathSync } from 'node:fs';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { approvalVersion } from '../approval-version.mjs';
import { REACHES, TOO_FAR, argumentsOf, blockedDecision, closedPlace, farPath, hiddenIn, idOf, pathForm, reachRefusal, understood } from '../closed-places.mjs';
import { linkFor } from '../goal-link.mjs';
import { EDITS, SHELLS, boxed, mayEdit } from '../goal-rights.mjs';
import { askedByPerson } from '../goal-guards.mjs';
import { BOX_NOTE, FAILED, argsOf, foundNoTest, hidesEnd, isCheck, jobEnd, jobNoticed, jobSettled, jobStarted, textOf } from '../goal-proof.mjs';
import { GIT, SPECS, words } from '../shell-options.mjs';

export const name = 'strata-gate';
export const inject = ['approval', 'permissionPresets', 'sessions', 'tools', 'workingDirectory', 'fs'];

/** The presets of the modes (../profile.mjs, MODE_PRESETS). */
export const MANUAL_PRESET = 'strata-manual', PLAN_PRESET = 'strata-plan';
const BYPASS_PRESET = 'strata-bypass', UNATTENDED_PRESET = 'strata-unattended';
/** The tools a person wrote: instructions, which only hand back text, and commands. */
const LOOK_ONLY_SERVER = 'mcp__strata-instructions__', COMMANDS_SERVER = 'mcp__strata-commands__';
const ADMIN_TOOL = 'mcp__strata-admin__run_as_administrator';
/** The browser tool server and Strata's own browser in the sidebar. Looking at the open page does not ask; acting on it does. */
const BROWSER_SERVER = 'mcp__browser__', VISUAL_BROWSER_SERVER = 'mcp__strata-visual-browser__';
const BROWSER_LOOKING = /^browser_(?:snapshot|take_screenshot|console_messages|network_requests|wait_for)$/;
const VISUAL_BROWSER_LOOKING = new Set(['snapshot', 'inspect_design', 'screenshot', 'console', 'get_text', 'get_url', 'wait']);   // without `browser_`, as visualName gives them
const visualName = tool => tool.slice(VISUAL_BROWSER_SERVER.length).replace(/^browser_/, '');
/** Notes and the workspace index. Reading runs in Plan too; a change always needs the person's yes. */
const MEMORY_SERVER = 'mcp__strata-memory__';
const MEMORY_LOOKING = new Set(['memory_recall', 'memory_list', 'workspace_search']);

/** Tools that cannot change anything on this computer. */
export const READ_ONLY_TOOLS = new Set([
  'read', 'glob', 'grep', 'read_image', 'result_range', 'find_tools', 'read_batch', 'working_directory', 'todo_write', 'skill', 'present', 'lsp',
  'get_goal', 'create_goal', 'update_goal', 'list_agents', 'list_subagent_models', 'job_list', 'job_output',
  'ask_user_question', 'exit_plan_mode', 'finish',
  // the child that these start is governed by this same gate
  'subagent', 'subagent_fork', 'send_message', 'interrupt_agent',
]);

const NUMBER = /^[+-]?\d+[A-Za-z]{0,3}$/;

/**
 * One command's words against its spec (shell-options.mjs): an option that the spec does not know is not understood, so the command asks.
 * @param {{t:string,q:boolean}[]} args the words after the command; q marks a quoted text, which is data and never an option
 */
function argumentsAreSafe(sp, args) {
  const seen = new Set();
  let operands = 0, ended = false;
  const operand = arg => ++operands <= sp.max && (sp.max === Infinity || arg.q || !/[*?[~]/.test(arg.t)) && (!sp.op || sp.op(arg.t));
  const isValue = (arg, numeric) => !!arg && (NUMBER.test(arg.t) || (!numeric && (arg.q || !arg.t.startsWith('-'))));
  for (let i = 0; i < args.length; i++) {
    const { t, q } = args[i];
    if (!q && /^\\+-/.test(t)) return false;   // bash drops the backslash and reads an option
    if (q || ended || t === '-' || t[0] !== '-') { if (!operand(args[i])) return false; continue; }
    if (t === '--') { ended = true; continue; }
    if (t.startsWith('--')) {
      const [, name, eq] = /^--([^=]*)(=?)/.exec(t);
      seen.add(name);
      if (sp.lv.has(name) ? !eq && !isValue(args[++i]) : !sp.l.has(name)) return false;
      continue;
    }
    const named = /^-(\w+)(?::|$)/.exec(t)?.[1].toLowerCase();
    if (sp.ps?.has(named)) { seen.add(named); continue; }
    if (sp.n && /^-\d+$/.test(t)) continue;
    for (let j = 1; j < t.length; j++) {
      const c = t[j], numeric = sp.vn.includes(c), rest = t.slice(j + 1);
      seen.add(c);
      if (sp.f.includes(c)) continue;
      if (sp.o.includes(c)) break;
      if (!numeric && !sp.v.includes(c)) return false;
      if (rest ? numeric && !NUMBER.test(rest) : !isValue(args[++i], numeric)) return false;
      break;
    }
  }
  return !sp.post || sp.post(seen, operands);
}

/** The bare word `version` only where it is a subcommand: `node version` and `python version` run a file of that name. */
const SAFE_VERSION = /^(?:(?:node|python|python3|py|npm|pnpm|git|dotnet|cargo|rustc|go|java|pip|pip3)[ \t]+(?:--version|-v|-version)|(?:npm|pnpm|git|go|cargo)[ \t]+version)$/i;
/** PowerShell reads these as a dash or a quote; the checks below know only the plain ones. */
const LOOKALIKES = /[\x85\u2013-\u2015\u2018-\u201e]/;

/** What can chain, redirect, expand or start something else. (`sh` as a word, not inside an option like `du -sh`.) */
const UNSAFE_SYNTAX = /[;&<>`${}()]|\r|\n|--%|\b(?:invoke|start|new|remove|copy|move|rename|clear|set|push|expand|save|install)-|\b(?:out-file|add-content|iex|curl|wget|sudo|bash|pwsh|powershell|cmd)\b|(?<![-\w])sh(?![-\w])|-(?:exec|delete|execdir)\b/i;

/**
 * The command with a stand-in for every quoted text, or null when it cannot be read safely. What is inside quotes is data (a path like "C:\Users\x\Q&A", a pattern
 * like 'a|b') and must not decide anything. But in double quotes a $ or a backtick expands, and a quote without an end was not understood.
 * `quoted` receives the text inside each quote, in order.
 */
export function maskQuotes(text, quoted, bash = false) {
  let out = '';
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (c !== '"' && c !== "'") { out += c; continue; }
    let end = text.indexOf(c, i + 1);
    // PowerShell writes a quote inside a quoted text by doubling it ('it''s').
    while (end >= 0 && text[end + 1] === c) end = text.indexOf(c, end + 2);
    const inner = text.slice(i + 1, end), glued = /[^\s|]/;
    if (end < 0 || /[\r\n]/.test(inner)) return null; // over a line end a # comment can hide the real quotes
    if (c === '"' && (bash ? /[$`\\]/ : /[$`]/).test(inner)) return null; // in bash \" does not end the text
    // Glued to other characters (--out"put"=f) or with a dash in front it could hide an option: git diff "--output=f" writes a file.
    if (glued.test(text[i - 1] ?? '') || glued.test(text[end + 1] ?? '') || inner.startsWith('-')) return null;
    out += '"_"';
    quoted?.push(inner);
    i = end;
  }
  return out;
}

/** Whether a shell command only reads: one unrecognised word or option and the answer is no. */
export function isReadOnlyShell(command, tool = '') {
  const text = String(command ?? '').trim(), bash = tool === 'bash';
  if (!text || text.length > 600 || LOOKALIKES.test(text)) return false;
  if (SAFE_VERSION.test(text)) return true;
  const quoted = [], masked = maskQuotes(text, quoted, bash);
  if (masked === null || UNSAFE_SYNTAX.test(masked) || (bash ? /\\|(?<!\S)~[^/\s]/ : /(?<!\S)@[a-z_]/i).test(masked)) return false;   // bash drops a "\\", and "~+" is a folder; "@x" is a variable
  const tokens = masked.split('|').map(segment => words(segment).map(w => (w === '"_"' ? { t: quoted.shift(), q: true } : { t: w, q: false })));
  return tokens.every(([first, ...args]) => {
    if (!first || first.q) return false;
    const program = first.t.toLowerCase();   // .\head is a program of this folder, not head
    let sp = SPECS.get(program);
    if (program === 'git') { const sub = args.shift(); sp = !sub?.q && GIT.get(sub?.t); }
    return !!sp && argumentsAreSafe(sp, args);
  }) && understood(tokens, bash);
}

const ask = reason => ({ kind: 'ask', reason }), deny = reason => ({ kind: 'deny', reason });
const clip = (value, max) => {
  const text = String(value ?? '').replace(/\s+/g, ' ').trim();
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
};

/** In Manual the first one in a chat asks; the answer holds for the rest of that chat. */
const WEB_TOOLS = new Set(['web_search', 'web_fetch']);
export const WEB_REFUSAL = 'The person did not allow web access, so nothing was searched or opened. Go on without it and say so.';

/** The question says what is about to leave this computer and where it goes. `provider`: the name of the search service. */
function webDecision(tool, args, provider) {
  if (tool === 'web_fetch') return { ...ask(`The assistant wants to open the web page ${clip(args.url, 200)}. The page's site sees the request.`), web: true };
  const queries = Array.isArray(args.queries) ? args.queries : [args.query ?? args.q];
  const words = clip(queries.filter(q => typeof q === 'string' && q.trim()).join('; '), 160);
  return { ...ask(`The assistant wants to search the web for: ${words}. Search words go to ${provider || 'the search service'}.`), web: true };
}

/** The question for one call in Manual mode, or null when it needs none. @returns {{kind:'ask', reason:string, web?:true}|null} */
export function manualDecision(exec, options = {}) {
  const tool = String(exec.name ?? '');
  const args = argumentsOf(exec);
  if (WEB_TOOLS.has(tool)) return webDecision(tool, args, options.provider);
  if (READ_ONLY_TOOLS.has(tool) || tool.startsWith(LOOK_ONLY_SERVER)) return null;
  if (SHELLS.has(tool)) return isReadOnlyShell(args.command, tool) ? null : ask(`Run a command that may change things: ${clip(args.description || args.command, 160)}`);
  if (tool === 'write') return ask(`Create or replace the file ${clip(args.file_path ?? args.path, 200)}`);
  if (tool === 'edit') return ask(`Change the file ${clip(args.file_path ?? args.path, 200)}`);
  if (tool === 'workflow') return ask(`Run a program that starts helpers: ${clip(args.meta?.description ?? args.meta?.name, 160)}`);
  if (tool === 'job_kill') return ask('Stop a background task');
  if (tool.startsWith(MEMORY_SERVER)) {
    const action = tool.slice(MEMORY_SERVER.length);
    if (MEMORY_LOOKING.has(action)) return null;
    if (action !== 'memory_remember') return ask('Remove this saved rule from this workspace?');
    return ask(args.scope === 'global' ? `Save a note for all your projects: ${clip(args.content, 160)}` : 'Save this rule for future chats in this workspace?');
  }
  if (tool.startsWith(BROWSER_SERVER)) return browserDecision(tool.slice(BROWSER_SERVER.length), args);
  if (tool.startsWith(VISUAL_BROWSER_SERVER)) return visualBrowserDecision(visualName(tool), args);
  if (tool === ADMIN_TOOL) return ask(`Run as administrator (Windows will ask too): ${clip(args.command, 160)}${args.reason ? ` (${clip(args.reason, 120)})` : ''}`);
  if (tool.startsWith(COMMANDS_SERVER)) return ask(`Run your tool “${tool.slice(COMMANDS_SERVER.length).replace(/_/g, ' ')}”${args.cwd ? ` in the folder ${clip(args.cwd, 200)}` : ''}${args.input ? ` with: ${clip(args.input, 120)}` : ''}`);
  if (tool.startsWith('mcp__')) return ask(`Use the connected tool ${tool.split('__').slice(1).join(' / ')}`);
  return ask(`Use the tool ${tool}`);
}
/** ": what", when there is something to name. */
const named = what => (what ? `: ${clip(what, 120)}` : '');

function browserDecision(name, args) {
  if (BROWSER_LOOKING.test(name) || (name === 'browser_tabs' && args.action === 'list')) return null;
  if (name === 'browser_navigate') return ask(`Open the web page ${clip(args.url, 200)}`);
  if (/^browser_(?:click|hover|drag)$/.test(name)) return ask(`Click on the page${named(args.element)}`);
  if (/^browser_(?:type|fill_form|press_key|select_option)$/.test(name)) return ask(`Type into the page${named(args.element)}`);
  if (name === 'browser_file_upload') return ask('Send a file from this computer to the page');
  if (/^browser_(?:evaluate|run_code)$/.test(name)) return ask('Run a small program inside the web page');
  return ask(`Use the browser (${name.replace(/^browser_/, '').replace(/_/g, ' ')})`);
}

function visualBrowserDecision(name, args) {
  if (VISUAL_BROWSER_LOOKING.has(name)) return null;
  const at = args.ref ? '@' + String(args.ref).replace(/^@/, '') : args.target;   // as the page shows it
  if (name === 'open') return ask(args.html && !args.url ? 'Show a page the assistant wrote in the browser' : `Open the web page ${clip(args.url, 200)}`);
  if (name === 'search') return ask(`Search the web for: ${clip(args.query, 160)}`);
  if (name === 'click') return ask(`Click on the page${named(at)}`);
  if (name === 'type' || name === 'fill' || name === 'press') return ask(`Type into the page: ${clip(args.text ?? args.key ?? args.target, 120)}`);
  if (name === 'hover') return ask(`Point at the page${named(at)}`);
  if (name === 'scroll') return ask('Scroll the web page');
  if (name === 'set_viewport') return ask(`Resize the visual browser viewport${args.preset ? ` (${clip(args.preset, 40)})` : ''}`);
  if (name === 'update_html') return ask(args.filePath ? `Create or replace the file ${clip(args.filePath, 200)}` : 'Show a page the assistant wrote in the browser');
  if (name === 'close') return ask('Close the visual browser session');
  return ask(`Use the visual browser (${name.replace(/_/g, ' ')})`);
}

const RESOURCE_TOOLS = new Set(['list_mcp_resources', 'list_mcp_resource_templates', 'read_mcp_resource']);
/** Whether a tool acts in another program, which the sandbox does not hold: a tool server, a command of the person, the browser, a saved note. */
const outsideBox = tool => RESOURCE_TOOLS.has(tool) || (tool.startsWith('mcp__') && !tool.startsWith(LOOK_ONLY_SERVER)
  && !(tool.startsWith(MEMORY_SERVER) && MEMORY_LOOKING.has(tool.slice(MEMORY_SERVER.length))));

/** In the context of the model while the mode holds, and the answer to a change it tries anyway. */
export const PLAN_ONLY = 'This chat is in Read only mode: it only looks and changes nothing, and nobody is asked. Do not try to change anything: write the change into your plan. The person switches this chat to Ask first or Auto to have it done.';
export function planDecision(exec) {
  const tool = String(exec.name ?? '');
  // The sandbox would refuse these too, but it answers "retry with sandbox_permissions" and then "the user rejected it": nobody was asked.
  if (EDITS.has(tool) || (SHELLS.has(tool) && exec.arguments?.sandbox_permissions !== undefined)) return deny(PLAN_ONLY);
  if (!outsideBox(tool) || (tool.startsWith(VISUAL_BROWSER_SERVER) && VISUAL_BROWSER_LOOKING.has(visualName(tool)))) return null;
  return deny(`This tool did not run. ${PLAN_ONLY}`);
}

/** Time-skip works in a copy, and the person decides afterwards what to keep. Nobody is asked, so what the sandbox cannot hold back does not run: it would change
 * the person's real folder or a service at once. The sidebar browser is how a page is checked there. */
export function unattendedDecision(exec) {
  const tool = String(exec.name ?? '');
  if (outsideBox(tool) && !tool.startsWith(VISUAL_BROWSER_SERVER))
    return deny('This work is a trial in a copy of the folder, and this tool acts outside that copy. Nothing ran and nobody was asked. Do it with files in this folder, or go on without it and say so.');
  if (CHANGING.has(tool) && exec.arguments?.sandbox_permissions === 'danger-full-access')
    return deny('This work may only change files in its own folder and in the TEMP folder. Nothing ran and nobody was asked. Send the call again without sandbox_permissions and justification, or go on without it.');
  return null;
}

/** A file that Strata writes again (skill-files.mjs). New files beside it, and folders the person put there, stay. */
export function isSkillCopy(file, root) {
  const path = pathForm(file ?? ''), top = pathForm(root) + '/';
  if (!path.startsWith(top)) return false;
  const [folder, ...rest] = path.slice(top.length).split('/'), name = rest.join('/');
  const list = (at, pick) => { try { return pick(JSON.parse(readFileSync(at, 'utf8'))).map(pathForm); } catch { return []; } };
  if (!list(`${root}/.strata-skills.json`, x => x.folders).includes(folder)) return false;
  return name === 'skill.md' || list(`${root}/${folder}/.strata-copied.json`, x => x).includes(name);
}

const PACKAGED_RULES = /(?:^|[\\/])(?:node_modules|bower_components|vendor|site-packages|\.?venv)[\\/](?:.*[\\/])?(?:AGENTS|CLAUDE)(?:\.local)?\.md$/i;

/** They take a wider sandbox as arguments. No mode has one to give, so the model is not offered the two fields. */
const CHANGING = new Set([...EDITS, ...SHELLS]);

/** What shows that a check did run and found something: a failed comparison, or an error of another kind than the refusal. */
const REAL_ERROR = /AssertionError|ERR_ASSERTION|SyntaxError|^E[ \t]+assert\b|^[ \t]*expect\(|\bAssert\.\w+(?:\(\) Failure| failed\b)|\bassertion\b.{0,200}\bfailed\b|\bFailed asserting that\b|^[ \t]*Expected: .*\n[ \t]*But was: |\bgot .{0,200}, want |\bwant .{0,200}, got |^[ \t]*\w+_test\.go:\d+: (?!.*denied)|^[ \t]*(?:E[ \t]+)?(?!PermissionError)[\w.]{0,80}(?:Error|Exception)(?: \[\w+\])?(?:$|: )(?!.*(?:EPERM|EACCES|denied|WinError 5\b))/m;
/** Python: an error that only followed from the refusal, with its traceback. Node: an error that names the refusal as its cause. */
const FOLLOWED = /((?:EPERM|EACCES|denied|WinError 5\b).*)(?:\n\s*(?:During handling of|The above exception was).*\n\s*Traceback.*\n(?:[ \t].*\n|\n)*.*)+/g;
const CAUSED = /^.*Error(?: \[\w+\])?: .*\n(?:[ \t]+at .*\n)*(?=[ \t]+\[cause\]: .*(?:EPERM|EACCES|denied))/gm;
/** A command that failed only because the closed box starts no second program: the check could not run, which is not the same as a failed check. */
export const couldNotRun = text => /\bspawn(?:Sync)?\b[^\n]{0,300}\b(?:EPERM|EACCES)\b|failed to run: Access is denied|Create(?:Process|Pipe|File)\b[\s\S]{0,400}(?:Access is denied|WinError 5\b|error=5\b)|(?:fork\/exec|start process|Start-Process ?:|Exception calling "Start"|could not execute process)[^\n]{0,400}(?:\s*Caused by:\s*)?Access is denied/.test(text)
  && !REAL_ERROR.test(text.replaceAll('\r', '').replace(FOLLOWED, '$1').replace(CAUSED, ''));   // Windows programs print CR LF, and "." takes no CR

/** What the sandbox adds to a refusal. In a closed box nobody is asked and the retry is refused. */
const RETRY_HINT = /[ \n]?\[sandbox: escalation available[^\]\n]*\]/g;
const unhinted = (b, front = '') => (b?.type === 'text' ? { ...b, text: front + b.text.replace(RETRY_HINT, '') } : b);

/**
 * The last command after the last file change ended with an error: its marker, or null. One in the background counts when it was a check, at the time its end was
 * told; a bad end that nobody has told counts from the moment it came, for the model may be writing its claim. A check that ended well in a way that can hide a red
 * one takes nothing back, but behind it a claim is refused once only: the words at the end of the goal say then what is not known. `closed`: the session runs in the closed box.
 */
export function failedCheck(log, closed = false) {
  const results = new Map(), ends = [], unknown = new Set(); let refused = false;   // ends: the newest first; one of a job is `sure` when its start is found
  const ended = (job, text) => {
    const end = jobEnd(text); if (!end) return;
    if (end.early) unknown.delete(job);   // what was left of the command was stopped later: its check had failed before
    if (end.unknown || (closed && couldNotRun(text))) unknown.add(job);
    const at = ends.findIndex(e => e.job === job), later = at < 0 ? null : ends.splice(at, 1)[0];
    ends.push({ job, text: text + (later?.text ?? ''), mark: later?.mark ?? (end.mark && `${end.mark}, background job ${job}`) });
  };
  for (let i = log.length - 1; i >= 0 && !ends[0]?.sure; i--) {
    const { type, data } = log[i];
    if (type === 'job/settled') {   // only a bad end: a good one can still hide a program that failed, the notice names it
      const text = jobSettled(data); if (jobEnd(text)?.mark && !ends.some(e => e.job === data.jobId)) ended(data.jobId, text);
    } else if (type === 'tool/result') { const m = data?.message; if (m?.toolCallId) results.set(m.toolCallId, m); }
    else if (type === 'user/message' && jobNoticed(data)) ended(jobNoticed(data), textOf(data));
    else if (type === 'goal/change' && data?.operation === 'create') break;
    else if (type === 'tool/call' && results.has(data?.callId)) {
      const m = results.get(data.callId), text = textOf(m);
      if (EDITS.has(data.name)) { if (!m.isError) break; }
      else if (data.name === 'job_output') ended(argsOf(data).job_id, text);
      else if (SHELLS.has(data.name)) {
        const command = argsOf(data).command, job = jobStarted(m);
        if (job) {
          ended(job, text);
          const end = ends.find(e => e.job === job), check = isCheck(command, true); if (!end) continue;
          if (check && !unknown.has(job) && (end.mark || !hidesEnd(data.name, command))) { end.sure = true; continue; }
          ends.splice(ends.indexOf(end), 1);
          if (check && refused && !end.mark) break;
          continue;
        }
        if (closed && couldNotRun(text)) continue;
        const mark = FAILED.exec(text)?.[0].trim().slice(1, -1) ?? null;
        if (!mark && isCheck(command) && foundNoTest(text)) continue;   // a red run stays red, whatever else it says
        if (mark || (!m.isError && !hidesEnd(data.name, command))) ends.push({ sure: true, mark });
        else if (refused) break;   // nothing is known, or it never ran: what was red before stays red
      } else if (data.name === 'update_goal' && m.isError && /The goal is not complete/.test(text)) refused = true;
    }
  }
  return ends.find(e => e.sure)?.mark ?? null;
}

const CHANGED = 'This changed since it was allowed, so nothing ran. Send the call again.';
const MODE_CHANGED = 'The mode of this chat was changed just now, so this call did not run. Make the call again if it is still needed.';
const GONE = 'This did not run, and no tool can run here now: the chat that this work belongs to is closed, or its mode is not known. End with a short answer that says what is done and what is not.';
const FILES_FIRST = 'Nothing was run. Each command waits here until the person allows it, and nobody may be there. Look with read, glob and grep, change files with edit and write. If this command is really needed, send it again: then the person is asked.';

/**
 * True when `file` resolves cleanly inside `root` without escaping via `..`, symlinks,
 * or special files. Uses `approvalVersion` (which rejects every intermediate symlink and
 * verifies real inode containment) plus `realpathSync.native` on existing ancestors.
 */
export function isWithinRealFolder(root, file, cwd = root) {
  if (typeof root !== 'string' || !root.trim() || typeof file !== 'string' || !file.trim() || /[\0-\x1f]/.test(file)) return false;
  const target = resolve(cwd || root, file);
  if (!approvalVersion(root, { name: 'edit', args: { file_path: target } })) return false;
  try {
    const realRoot = realpathSync.native(root);
    let probe = target;
    const tail = [];
    for (;;) {
      try {
        probe = join(realpathSync.native(probe), ...tail);
        break;
      } catch (e) {
        if (e?.code !== 'ENOENT' || dirname(probe) === probe) return false;
        tail.unshift(basename(probe));
        probe = dirname(probe);
      }
    }
    const rel = relative(realRoot, probe);
    return !!rel && !isAbsolute(rel) && rel !== '..' && !rel.startsWith(`..${sep}`);
  } catch {
    return false;
  }
}

/**
 * G-21 (#7541): True ONLY for file write/edit calls whose canonical real path lies strictly inside
 * an explicitly trusted folder AND does not touch any blocked folder. Shell commands, deletes via
 * shell, and connected MCP tools NEVER match. Blocked folders ALWAYS win.
 */
export function isTrustedEditTarget(exec, trusted = [], cwd = null, blocked = []) {
  if (!EDITS.has(exec?.name) || !Array.isArray(trusted) || !trusted.length) return false;
  const args = argumentsOf(exec);
  const file = args.file_path ?? args.path;
  if (typeof file !== 'string' || !file.trim()) return false;
  // Blocked folders ALWAYS win — even a blocked folder nested inside a trusted folder!
  if (Array.isArray(blocked) && blocked.length) {
    const place = closedPlace(exec, blocked, cwd);
    if (place || blockedDecision(exec, blocked, cwd, place)) return false;
  }
  const target = cwd ? resolve(cwd, file) : resolve(file);
  for (const entry of trusted) {
    const root = typeof entry === 'string' ? entry : entry?.shown;
    if (root && isWithinRealFolder(root, target, root)) return true;
  }
  return false;
}

/** `web`: { provider: the name of the search service, skipAsk: the person wants no question }. `blocked`: the closed places at the start; `trusted`: trusted folders for file writes/edits; `settings`: the file that names those of now (tools-settings.mjs, writeToolFile); `chatGrants`: ephemeral host file holding session-scoped "Allow edits in this chat" grants. */
export function apply(ctx, { web = {}, blocked: atStart = [], trusted: trustedAtStart = [], settings, chatGrants, skillCopies } = {}) {
  /** A folder blocked in Settings is closed from the next call on, also in the middle of a reply. One that was unblocked opens with the next start. */
  let added = [], trustedList = Array.isArray(trustedAtStart) ? trustedAtStart : [], webAsks = false;      // webAsks: the person took "without asking" back since the start
  const readSettingsSnapshot = () => {
    if (!settings) return;
    try {
      const parsed = JSON.parse(readFileSync(settings, 'utf8'));
      webAsks = parsed.webWithoutAsking === false;
      if (Array.isArray(parsed.blocked)) added = parsed.blocked.filter(f => !atStart.some(b => b.shown === f.shown));
      if (Array.isArray(parsed.trusted)) trustedList = parsed.trusted;
    } catch { /* as it was last */ }
  };
  const blockedNow = () => { readSettingsSnapshot(); return [...atStart, ...added]; };
  const trustedNow = () => { readSettingsSnapshot(); return trustedList; };
  const chatGrantRevokedAt = new WeakMap();
  const sessionIdOf = session => session?.id ?? session?.header?.id ?? null;
  const hasChatEditGrant = owner => {
    if (!chatGrants || !owner) return false;
    const id = sessionIdOf(owner);
    if (!id) return false;
    try {
      const data = JSON.parse(readFileSync(chatGrants, 'utf8'));
      const grantedAt = Number(data?.grants?.[id]);
      if (!Number.isFinite(grantedAt) || grantedAt <= 0) return false;
      const revokedAt = chatGrantRevokedAt.get(owner) ?? 0;
      return grantedAt > revokedAt;
    } catch { return false; }
  };
  const webAllowed = new WeakSet();
  /** The question already on the screen of a chat: two searches started together share one card. */
  const webAsking = new WeakMap();
  async function askWeb(exec, reason, chat) {
    const { revision } = reviewed.get(exec);   // of the moment in which the mode was read: Plan may have come since then
    let question = webAsking.get(chat);
    if (!question) {
      question = ctx.approval.request({ agent: exec.agent, toolName: exec.name, callId: exec.callId, reason, displayReason: { en: reason }, signal: exec.signal });
      webAsking.set(chat, question);
      const forget = () => { if (webAsking.get(chat) === question) webAsking.delete(chat); };
      question.then(forget, forget);
    }
    const outcome = await question;
    if (revision !== planRevision.get(chat)) return deny(MODE_CHANGED);
    if (outcome === 'allowed-once') { webAllowed.add(chat); return null; }
    if (outcome === 'cancelled') return { kind: 'cancel' };
    return deny(WEB_REFUSAL);
  }

  /** The chat whose mode counts for a helper; null when it is gone. The preset of the helper itself can allow more. */
  const ownerOf = session => {
    for (let depth = 0; session?.header?.origin === 'subagent'; depth++) {
      if (depth >= 32 || !session.header.parentSession) return null;
      session = ctx.sessions.get(session.header.parentSession);
    }
    return session;
  };
  const presetOf = owner => { try { return ctx.permissionPresets.current(owner); } catch { return undefined; } };
  const reviewed = new WeakMap();
  /** Calls of a goal that go without a card (goal-rights.mjs): 'edits', 'check' or 'once'. */
  const free = new WeakMap();
  /** Sessions of goals whose first command that asks was sent back once: measured, the model began each goal with one that only looks. */
  const sentBack = new WeakSet();
  /** The host answers from the row of the run, for each call anew. `use`: the tool starts now, and a single yes is written as used before the answer. No answer: the card. */
  const granted = (exec, agent, owner, use = false) => (agent.session !== owner || !process.send || !String(agent.id).startsWith('session-goal-') ? null
    : linkFor(agent.id, { limit: 10_000 }).tell('grant', { name: exec.name, args: argumentsOf(exec), use }).catch(() => null));
  const planRevision = new WeakMap();
  ctx.on('session/event', (session, event) => {
    if (event.type === 'permission/preset' && event.data.preset === PLAN_PRESET) {
      planRevision.set(session, (planRevision.get(session) ?? 0) + 1);
      webAllowed.delete(session);
      webAsking.delete(session);
      chatGrantRevokedAt.set(session, Date.now());
    }
  });
  // The Harness asks *after* tools/pre-execute. Look again here, between the answer and the call, also for a helper that outlived its parent.
  ctx.tools?.guard(exec => {
    if (!exec.agent || exec.name === 'run_code') return;
    const seen = reviewed.get(exec);
    reviewed.delete(exec);
    if (!seen || ownerOf(exec.agent.session) !== seen.owner || planRevision.get(seen.owner) !== seen.revision) return MODE_CHANGED;
    if (![seen.preset, BYPASS_PRESET].includes(presetOf(seen.owner))) return MODE_CHANGED;
    const grantedKind = free.get(exec);
    if (grantedKind === 'edits' && !mayEdit(seen.owner.header.cwd, exec.arguments?.file_path)) return CHANGED;      // a link can come between the answer and the call
    if (grantedKind === 'chat-edits' && !isWithinRealFolder(seen.owner.header?.cwd, argumentsOf(exec).file_path, folderOf(exec.agent.session))) return CHANGED;
    if (grantedKind === 'trusted-edits' && !isTrustedEditTarget(exec, trustedNow(), folderOf(exec.agent.session), blockedNow())) return CHANGED;
  });

  // Do not offer what no mode can give: an approved write failed because the model asked for a "wider" sandbox.
  ctx.on('system-prompt/assemble', async (_assembly, _context, next) => {
    const assembly = await next();
    for (const tool of assembly.tools ?? []) {
      if (!CHANGING.has(tool.name) || !tool.parameters?.properties?.sandbox_permissions) continue;
      const { sandbox_permissions, justification, ...properties } = tool.parameters.properties;
      tool.parameters = { ...tool.parameters, properties };
      // The part about the Windows sandbox tells the model to "escalate the exact command": true in no mode.
      if (SHELLS.has(tool.name)) tool.description = tool.description?.replace(/ Under the Windows sandbox,[\s\S]*$/, '');
    }
    return assembly;
  });

  const folderOf = session => { try { return ctx.workingDirectory.get(session); } catch { return session?.header?.cwd; } };
  const boxOf = session => { try { return ctx.get('sandboxPolicy')?.resolve({ session })?.mode; } catch { return undefined; } };
  const inBox = session => { const mode = boxOf(session); return !!mode && mode !== 'danger-full-access'; };
  ctx.on('tools/post-execute', async (exec, result, next) => {
    const decision = await next(), content = decision.content ?? result.content;
    if (decision.kind !== 'accept' || !(CHANGING.has(exec.name) || exec.name.startsWith('job_')) || !Array.isArray(content) || !exec.agent) return decision;
    const note = (SHELLS.has(exec.name) || exec.name === 'job_output') && content.some(b => couldNotRun(b?.text ?? ''));
    if ((!note && !content.some(b => b?.text?.includes('[sandbox: escalation available'))) || !inBox(exec.agent.session)) return decision;
    const { value, ...rest } = decision;
    // In front: the last line of the output says how the command ended, and others read it there.
    return { ...rest, content: content.map((b, i) => unhinted(b, note && !i ? BOX_NOTE + '\n' : '')) };
  });
  // The notice that a background command ended carries the same line.
  ctx.on('agent/pre-step', async (event, next) => {
    const decision = await next(), told = m => m.source?.kind === 'tool-jobs';
    if (decision.kind !== 'enter' || !decision.messages.some(told) || !inBox(event.agent.session)) return decision;
    return { ...decision, messages: decision.messages.map(m => (told(m) ? { ...m, content: m.content.map(b => unhinted(b)) } : m)) };
  });

  // A rule file that came with a package is not the person's rule. The Harness looks for one beside every file a tool touched, without a folder (`cwd`); a tool that
  // opens such a file names one and still gets it.
  const chatFolders = new Set(), find = ctx.fs?.resolve;
  if (typeof find === 'function') {
    ctx.fs.resolve = async function (path, options) {
      if (options?.cwd === undefined && [...chatFolders].some(f => { const inside = relative(f, String(path)); return PACKAGED_RULES.test(inside) && !/^\.\./.test(inside) && !isAbsolute(inside); })) throw new Error('a rule file of an installed package is not used');
      return find.call(this, path, options);
    };
    ctx.on('dispose', () => { ctx.fs.resolve = find; });
  }
  /** A call that would fail after a yes, or whose card would show another place than the one it changes, is refused before the question. */
  async function beforeAsking(exec, agent, owner) {
    if (!CHANGING.has(exec.name)) return null;
    const args = argumentsOf(exec);
    const missing = (ctx.tools?.get?.(exec.name, agent)?.parameters?.required ?? []).find(key => typeof args[key] !== 'string');
    if (missing) return `invalid arguments: missing required property "${missing}". Nothing ran and nobody was asked.`;
    const home = owner.header?.cwd, here = folderOf(agent.session);
    if (!home || !here) return null;
    const id = home === here || idOf(home), moved = id !== true && (!id || id !== idOf(here));
    if (SHELLS.has(exec.name)) return moved && !isAbsolute(String(args.workdir ?? ''))
      ? `Nothing ran and nobody was asked. The current directory is not this chat's folder. Send the command again with workdir: ${JSON.stringify(typeof args.workdir === 'string' ? resolve(here, args.workdir) : here)}.` : null;
    const file = args.file_path;
    if (moved && !isAbsolute(file)) return `Nothing ran and nobody was asked. The current directory is not this chat's folder. Send the call again with the full path: ${JSON.stringify(resolve(here, file))}.`;
    // The host cannot bind a yes to such a file (approval-version.mjs), so its answer would always be no.
    if (!approvalVersion(home, { name: exec.name, args })) return `Nothing ran and nobody was asked. ${JSON.stringify(file)} is outside this chat's folder (${home}), is not a file, or goes through a link. Use a file inside that folder, or tell the person to choose the other folder for this chat.`;
    if (!ctx.fs?.resolve) return null;
    try {
      const target = await ctx.fs.resolve(file, { cwd: here, signal: exec.signal });
      if (exec.name === 'edit') await ctx.waterfall('fs/edit-intent', target, exec, () => undefined);
      else if ((await ctx.waterfall('fs/write-intent', target, exec, () => undefined))?.kind === 'createIfAbsent' && await ctx.fs.stat(target, exec.signal))
        return `cannot modify ${JSON.stringify(target.displayPath)}: the file exists and has not been read. Nothing ran and nobody was asked. Read it, then send the call again.`;
    } catch (e) { return `${e?.message ?? e}. Nothing ran and nobody was asked.`; }
    return null;
  }

  // Manual and Bypass run with the sandbox open: there is nothing wider to ask for, and the tool refuses the two fields after the person said yes. The run goes
  // without them; the question, the yes and the log keep the call as it was sent.
  ctx.on('tools/execute', async (exec, next) => {
    const sent = exec.arguments;
    if (!exec.agent || !CHANGING.has(exec.name) || !sent || (sent.sandbox_permissions === undefined && sent.justification === undefined)) return next();
    if (![MANUAL_PRESET, BYPASS_PRESET].includes(presetOf(ownerOf(exec.agent.session))) || boxOf(exec.agent.session) !== 'danger-full-access') return next();   // unknown: leave the call as it is
    const { sandbox_permissions, justification, ...args } = sent;
    exec.arguments = args;
    try { return await next(); } finally { exec.arguments = sent; }
  });

  // Without this line the model reads the same sentence in Plan and in Bypass ("approval policy changed to never").
  ctx.inject(['systemPrompt'], scope => {
    scope.systemPrompt.context({ name: 'strata:mode', order: 110, required: true, interpolate: false, text: ({ agent } = {}) => (agent && presetOf(ownerOf(agent.session)) === PLAN_PRESET ? PLAN_ONLY : '') });
  });

  // A check under the right for it runs in the closed box, through the plugin of the goals, or not at all.
  ctx.on('tools/execute', async (exec, next) => {
    if (free.get(exec) === 'once' && !await granted(exec, exec.agent, exec.agent.session, true)) throw new Error(CHANGED);      // used up here, not before: what stopped the call until now left the yes as it was
    if (free.get(exec) !== 'check') return next();
    const run = boxed.get(exec.agent.id); if (!run) throw new Error(CHANGED);
    return run(exec.arguments.command.trim(), exec.signal);
  });

  // A search from a folder above a blocked one leaves out what is inside it.
  ctx.on('tools/execute', async (exec, next) => {
    const key = { glob: 'paths', grep: 'matches' }[exec.name];
    if (!key || !exec.agent) return next();
    const cwd = folderOf(exec.agent.session), closed = blockedNow(), { hidden, open } = hiddenIn(closed, cwd);
    // The search tool names a file it could not read only when this says yes (harness-search-partial.mjs). Without a folder nothing is vouched for.
    exec[Symbol.for('strata.searchMayName')] = path => typeof cwd === 'string' && open(path);
    const result = await next();
    if (result.isError || !closed.length || !Array.isArray(result.value?.[key])) return result;
    const kept = result.value[key].filter(entry => !hidden(entry));
    return kept.length === result.value[key].length ? result : { ...result, value: { ...result.value, [key]: kept } };
  });

  ctx.on('tools/pre-execute', async (exec, next) => {
    if (typeof exec.arguments === 'string') {   // broken JSON: strata-context says what is wrong with it
      const answer = await next();
      return ['deny', 'cancel'].includes(answer?.kind) ? answer : deny('The tool arguments are not one JSON object, so nothing was run.');
    }
    if (exec.name === 'update_goal' && exec.arguments?.action === 'complete' && exec.agent?.session && !askedByPerson(exec.agent.session)) {
      const bad = failedCheck(exec.agent.session.log, inBox(exec.agent.session));
      if (bad) return deny(`The goal is not complete: the last command ended with [${bad}]. Fix the cause and run the check again. If that command was not a check, run the real check first. Run it alone: a pipe or another program behind it hides its exit code.`);
    }
    const agent = exec.agent;
    // Blocked folders hold in every mode, for every tool (run_code included) and for helpers, before anything else decides.
    const here = agent && folderOf(agent.session);
    if (here) chatFolders.add(here);
    const closed = blockedNow(), place = closedPlace(exec, closed, here), blocked = blockedDecision(exec, closed, here, place);
    if (blocked) return blocked;
    if (process.platform === 'win32' && here && SHELLS.has(exec.name)) {
      const { length } = resolve(here, String(argumentsOf(exec).workdir ?? ''));
      if (length > 258) return deny(`Nothing ran. Windows starts no program in a folder whose path has more than 258 characters, and this one has ${length}. Files there can still be read and written. Tell the person that commands need a project folder with a shorter path.`);
    }
    // Strata writes these copies again before the next message: an edit there reports success and is then lost.
    if (skillCopies && EDITS.has(exec.name) && isSkillCopy(exec.arguments?.file_path, skillCopies))
      return deny('This file is a copy that Strata overwrites. Keep a lesson for this project in .agents/skills/<name>/SKILL.md inside the project (frontmatter: name, description).');
    if (!agent || exec.name === 'run_code') return next();
    const owner = ownerOf(agent.session);
    if (!owner) return deny(GONE);
    let preset;
    // A mode that cannot be read (a reset in progress) is treated as Manual: what is not proven to only read still asks.
    try { preset = ctx.permissionPresets.current(owner); } catch (e) {
      preset = MANUAL_PRESET;
      try { console.warn(`[strata-gate] could not read the permission mode for this call (${e?.message ?? e}); treating it as Manual`); } catch { /* logging must never decide a permission */ }
    }
    const manual = preset === MANUAL_PRESET, plan = preset === PLAN_PRESET, helper = agent.session.header?.origin === 'subagent';
    if (!manual && !plan && preset !== BYPASS_PRESET && preset !== UNATTENDED_PRESET) return deny(GONE);
    const revision = planRevision.get(owner);
    reviewed.set(exec, { owner, preset, revision });
    // With the first call after the chat left Manual its helper stops asking.
    if (!manual && helper && ctx.approval.overrideOf(agent.session) === 'ask') agent.session.append('approval/policy', { policy: 'never' });
    // It reaches a closed place without naming it: Manual asks, the other modes refuse. A wildcard right beside one counts in Manual and Plan only.
    if (place && !manual && !(place.near && (!plan || manualDecision(exec)))) return deny(reachRefusal(place));
    if (plan) {
      // An already-running helper can still have its old writable sandbox.
      if (owner !== agent.session && !WEB_TOOLS.has(exec.name) && manualDecision(exec)) return deny(PLAN_ONLY);
      // The read-only sandbox stops file changes only: a command could still send a file out, change something on a server or start a program.
      return planDecision(exec) ?? (((SHELLS.has(exec.name) || exec.name === 'workflow') && manualDecision(exec)) || farPath(exec, owner.header?.cwd) ? deny(PLAN_ONLY) : next());
    }
    const outside = preset === UNATTENDED_PRESET ? unattendedDecision(exec) : null;
    if (outside) return outside;
    // Allow workspace memory writes in Auto (bypass) mode (#12384, #12749); Plan and Unattended remain denied, Manual asks.
    if (!manual && preset !== BYPASS_PRESET && exec.name.startsWith(MEMORY_SERVER) && !MEMORY_LOOKING.has(exec.name.slice(MEMORY_SERVER.length))) return deny('Changes to saved rules need explicit approval. Use the workspace rules in chat.');
    if (!manual) return next();
    let gate = manualDecision(exec, { provider: web.provider });
    const far = gate ? null : farPath(exec, owner.header?.cwd);
    // A nested read has no card of its own (read_batch), so it cannot ask.
    if (far && /^(?:read_batch|subagent)/.test(exec.name)) return deny(`${far} is on another computer. Nothing ran and nobody was asked. Open such files one at a time with read.`);
    if (far) gate = ask(`Open something on another computer: ${clip(far, 200)}`);
    if (place && !(gate && place.near)) gate = ask(place.cut ? TOO_FAR : `${REACHES}: ${place.shown}`);
    if (!gate) return next();
    // The page has no place for the card of a helper's helper (agent-bridge finds a chat for its own session and its direct helpers only).
    if (agent.session !== owner && ctx.sessions.get(agent.session.header?.parentSession) !== owner) return deny('A helper of a helper cannot ask the person, so this did not run. Report what you wanted to do to the agent that started you.');
    const refusal = gate.web ? null : await beforeAsking(exec, agent, owner);
    if (refusal) return deny(refusal);      // before the right: a call that the tool would refuse uses no yes up
    // No right opens a closed place or another computer.
    const right = place || far ? null : await granted(exec, agent, owner);
    if (planRevision.get(owner) !== revision) return deny(MODE_CHANGED);
    if (right) {
      const downstream = await next();
      if (downstream.kind === 'allow') free.set(exec, right);
      return downstream;
    }
    if (SHELLS.has(exec.name) && String(agent.id).startsWith('session-goal-') && !sentBack.has(agent.session)) { sentBack.add(agent.session); return deny(FILES_FIRST); }
    if (gate.web && ((web.skipAsk === true && !webAsks) || webAllowed.has(owner))) return next();
    // G-21 (#7541, #9656): Session-scoped "Allow edits in this chat" (chat folder only) & Settings -> Trusted folders.
    // Applies ONLY to file writes/edits (NEVER shell commands, deletes via shell, or connected MCP tools). Blocked folders always ran & won above.
    if (!place && !far && EDITS.has(exec.name)) {
      if (hasChatEditGrant(owner) && isWithinRealFolder(owner.header?.cwd, argumentsOf(exec).file_path ?? argumentsOf(exec).path, here)) {
        const downstream = await next();
        if (downstream.kind === 'allow') free.set(exec, 'chat-edits');
        return downstream;
      }
      if (isTrustedEditTarget(exec, trustedNow(), here, closed)) {
        const downstream = await next();
        if (downstream.kind === 'allow') free.set(exec, 'trusted-edits');
        return downstream;
      }
    }
    if (helper && ctx.approval.overrideOf(agent.session) !== 'ask') agent.session.append('approval/policy', { policy: 'ask' });
    if (gate.web) return (await askWeb(exec, gate.reason, owner)) ?? next();
    const downstream = await next();
    return downstream.kind === 'allow' ? { ...gate, displayReason: { en: gate.reason } } : downstream;
  }, { prepend: true });

  ctx.inject(['commands'], (commandCtx) => {
    commandCtx.commands.register({
      definitionId: 'strata-gate',
      name: 'strata-gate',
      description: 'Reports that the Strata approval gate is active',
      handler: () => ({ kind: 'success', text: 'strata-gate active' }),
    });
  });
}
