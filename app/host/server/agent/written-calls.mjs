/**
 * Calls that a model wrote as text, and the names of tools from its training (read_file instead of our read). A tool that only reads is really called when such a call stands
 * whole at the end of a reply and fits our tool as it is. A tool that changes something or runs a program is never called out of text: the model reads that nothing was run, and the real name.
 */
import { randomUUID } from 'node:crypto';
import { CUT_OFF } from './reply-cut.mjs';

const OPEN = '<tool_call>', CLOSE = '</tool_call>';
const READING = { read: ['read_file', 'view_file', 'open_file'], glob: ['list_files', 'list_directory', 'ls', 'find_files'], grep: ['search_files', 'grep_search', 'search_file_content'] };
const SHELL = ['run_shell_command', 'execute_command', 'run_command', 'run_terminal_cmd', 'execute_bash', 'shell'];
const OTHERS = { write: ['write_file', 'create_file', 'write_to_file', 'save_file'], edit: ['edit_file', 'str_replace', 'str_replace_editor', 'replace_in_file', 'search_replace'],
  read_batch: ['read_many_files'], bash: ['pwsh', ...SHELL], pwsh: ['bash', ...SHELL], web_search: ['google_web_search'] };
const find = (table, name, declared) => (declared.includes(name) ? undefined : Object.keys(table).find(ours => declared.includes(ours) && table[ours].includes(name)));

/** What the tool is called here that a model knows under another name; undefined when the name is ours or unknown. */
export const ourName = (name, declared) => find(READING, name, declared) ?? find(OTHERS, name, declared);
const noTool = name => `There is no tool ${name}, nothing was run.`, asText = name => `You wrote a call of ${name} as plain text, so nothing was run.`;
export const noSuchTool = (name, ours) => `${noTool(name)} The tool is called ${ours}.`;
export const UNREAD = 'your tool call could not be read', ONLY_SHOWN = 'If it was only an example for the person, run nothing and end your reply.';
/** The correction of a call that ends a reply. In a chat it may be an example that the person asked for (`shown`): then nothing is to be run. */
export const callItself = (name, ours, shown) => `${ours ? noSuchTool(name, ours) : asText(name)} ${shown ? 'If you meant to run it, call the tool itself. ' + ONLY_SHOWN : 'Call the tool itself, not as text.'}`;

/** One call between its tags: { name, args }. args is null when they cannot be read, name is '' when there is none. */
function callIn(body) {
  if (body.startsWith('{')) {
    try { const o = JSON.parse(body), args = o.arguments; return { name: String(o.name ?? ''), args: args && typeof args === 'object' && !Array.isArray(args) ? args : null }; } catch { return { name: /^\{\s*"name"\s*:\s*"([\w.-]+)"/.exec(body)?.[1] ?? '', args: null }; }
  }
  const head = /^<function=([\w.-]+)>/.exec(body);
  if (!head) return { name: '', args: null };
  const args = {}; let rest = body.slice(head[0].length).trim();
  while (rest.startsWith('<parameter=')) {
    const key = /^<parameter=([\w.-]+)>(?:\r?\n)?/.exec(rest), end = rest.indexOf('</parameter>');
    if (!key || end < key[0].length || Object.hasOwn(args, key[1])) return { name: head[1], args: null };
    args[key[1]] = rest.slice(key[0].length, end).replace(/\r?\n$/, '');
    rest = rest.slice(end + '</parameter>'.length).trim();
  }
  return { name: head[1], args: rest === '</function>' ? args : null };
}

/** The calls that stand in a text as text, outside a code fence: on a line of their own, or at its very end. A tag inside a sentence is none. */
export function writtenCalls(text) {
  const calls = []; let from = 0, fences = 0, behind = 0;
  for (let at; (at = text.indexOf(OPEN, from)) >= 0;) {
    fences += text.slice(from, at).split('```').length - 1;
    const close = text.indexOf(CLOSE, at), end = close < 0 ? text.length : close + CLOSE.length, body = text.slice(at + OPEN.length, close < 0 ? end : close).trim();
    const { name, args } = callIn(body), own = !text.slice(text.lastIndexOf('\n', at) + 1, at).trim() || (behind && !text.slice(behind, at).trim());
    if (fences % 2 || !/^[<{]/.test(body) || !(own || !text.slice(end).trim())) { from = at + OPEN.length; continue; }
    calls.push({ at, end, name, args: close < 0 ? null : args, closed: close >= 0, file: /(?:<parameter=file_path>|"file_path"\s*:\s*")\s*([^\n<"]+)/.exec(body)?.[1] ?? '' }); from = behind = end;
  }
  return calls;
}
/** The calls of a reply that were not run: beside a real call all of them, else those that the text ends with. */
export function lostCalls(text, beside) {
  const calls = writtenCalls(text); if (beside) return calls;
  let end = text.trimEnd().length, first = calls.length;
  while (first && calls[first - 1].end >= end) end = text.slice(0, calls[--first].at).trimEnd().length;
  return calls.slice(first);
}

/** What the model reads about such calls when nothing else says that they were not run. */
function notRun(calls, declared, beside) {
  const names = [...new Set(calls.map(c => c.name || 'a tool'))], real = names.filter(n => ourName(n, declared)).map(n => `${n} is called ${ourName(n, declared)} here. `).join('');
  const which = beside ? names : calls.map(c => `${c.name} ${c.file}`.trim());
  return `\n[Not run: ${which.join(', ')}. You wrote this call as text in ${beside ? 'the same' : 'your last'} reply. ${real}If it is still needed, call the tool itself.]`;
}
/**
 * The history without the calls that were never run: a model that reads one writes the next one the same way. That they were not run stands behind: in the correction (tool-fix.mjs,
 * dead-reply.mjs), else in a note, beside real calls at the last of their results. All this only here, the log keeps the reply.
 * What stays: a call with another name that nobody refused, an example that the model did not call when it was asked, and the text of a call that was cut, where the model is
 * asked to go on (reply-cut.mjs). The note names that one all the same, or the model takes the file for written.
 */
export function withoutLostCalls(options) {
  const names = (options?.tools ?? []).map(t => t.name), notes = new Map();   // notes: place of a message -> what is added to it
  let changed = false;
  const messages = options?.messages?.map((m, at, all) => {
    if (notes.has(at)) return { ...m, content: [...m.content, { type: 'text', text: notes.get(at) }] };
    if (m.role !== 'assistant' || !m.content.some(b => b.type === 'text' && b.text?.includes(OPEN))) return m;
    let next = at + 1; while (next < all.length && all[next].role !== 'assistant') next++;
    const behind = all.slice(at + 1, next), beside = m.content.findLast(b => b.type === 'tool-call'), said = beside ? '' : JSON.stringify(behind.map(b => b.content)), last = m.content.findLastIndex(b => b.type === 'text');
    const answered = said.includes(ONLY_SHOWN) && all[next] && !all[next].content.some(b => b.type === 'tool-call' || b.text?.includes(OPEN)), lost = [], untold = [];
    const goes = c => {
      if (beside) return true;
      if (said.includes(noTool(c.name)) || said.includes(asText(c.name))) return !answered;
      if (said.includes(UNREAD) || said.includes(`no such tool: ${c.name}.`)) return true;
      if (!(names.includes(c.name) || ourName(c.name, names))) return false;
      if (c.closed || said.includes(CUT_OFF)) untold.push(c);
      return c.closed;
    };
    const content = m.content.map((b, i) => {
      const out = b.type === 'text' && (beside || i === last) ? lostCalls(b.text, !!beside).filter(goes) : [];
      if (!out.length) return b;
      let text = '', from = 0; for (const c of out) { text += b.text.slice(from, c.at); from = c.end; }
      lost.push(...out); return { ...b, text: (text + b.text.slice(from)).trimEnd() };   // the block stays, also without text: the replay state counts the blocks
    });
    if (!lost.length && !untold.length) return m;
    if (beside) notes.set(at + 1 + behind.findIndex(b => b.toolCallId === beside.id), notRun(lost, names, true));
    else if (untold.length && behind.length) notes.set(next - 1, notRun(untold, names, false));
    changed = true; return { ...m, content };
  });
  return changed ? { ...options, messages } : options;
}

function typed(schema, value) {
  if (schema?.enum && !schema.enum.includes(value)) return undefined;
  switch (schema?.type) {
    case 'string': return typeof value === 'string' ? value : undefined;
    case 'boolean': return typeof value === 'boolean' ? value : { true: true, false: false }[value];
    case 'integer': case 'number': { const n = typeof value === 'number' ? value : /^-?\d+(?:\.\d+)?$/.test(value) ? Number(value) : NaN; return Number.isFinite(n) && (schema.type === 'number' || Number.isSafeInteger(n)) ? n : undefined; }
    default: return undefined;
  }
}
/** The call as our tool takes it, or null: every argument is known and of its kind, and none is missing. Nothing is guessed or left out. */
function realCall({ name, args }, tools) {
  const ours = args && find(READING, name, [...tools.keys()]), schema = tools.get(ours); if (!schema) return null;
  const out = {};
  for (const [key, value] of Object.entries(args)) { const v = Object.hasOwn(schema.properties ?? {}, key) ? typed(schema.properties[key], value) : undefined; if (v === undefined) return null; out[key] = v; }
  return (schema.required ?? []).every(key => Object.hasOwn(out, key)) ? { name: ours, arguments: JSON.stringify(out) } : null;
}

/**
 * Reads the lines of one streamed reply (/chat/completions) and gives them on. From a place that may be such a call on they are kept until the reply ends: then the call is a real
 * one. When something else follows, they go on as they came. `body` is the request, as text.
 */
export function callReader(body) {
  let tools = null, spoken = '', start = -1, held = null, heldFrom = -1, count = 0;
  const real = new Map();   // index of a real call under a foreign name -> { name, args }
  const known = () => { if (!tools) try { tools = new Map(JSON.parse(body).tools.map(t => [t.function?.name, t.function?.parameters])); } catch { tools = new Map(); } return tools; };
  const reads = name => Object.values(READING).some(names => names.includes(name)) && !!find(READING, name, [...known().keys()]);
  const lineOf = o => 'data: ' + JSON.stringify(o);
  /** Where a call may begin at or behind `from`: a tag, or the first letters of one at the very end. Not in a code fence. */
  const begins = from => {
    for (let at = from; (at = spoken.indexOf('<', at)) >= 0; at++) if (OPEN.startsWith(spoken.slice(at, at + OPEN.length)) && spoken.slice(0, at).split('```').length % 2) return at;
    return -1;
  };
  /** The calls from `at` to the end, as ours. null when something else stands there. While the reply still comes (`open`) the last one may be unfinished. */
  const calls = (at, open) => {
    for (const found = []; ;) {
      while (/\s/.test(spoken[at] ?? '')) at++;
      if (at >= spoken.length) return found;
      if (!spoken.startsWith(OPEN, at)) return open && OPEN.startsWith(spoken.slice(at)) ? found : null;
      const close = spoken.indexOf(CLOSE, at), text = spoken.slice(at + OPEN.length, close < 0 ? undefined : close).trim();
      if (close < 0) { const name = /^(?:<function=([\w.-]+)>|\{\s*"name"\s*:\s*"([\w.-]+)")/.exec(text); return open && (name ? reads(name[1] ?? name[2]) && text.length < 8000 : text.length < 100) ? found : null; }
      const call = realCall(callIn(text), known()); if (!call) return null;
      found.push(call); at = close + CLOSE.length;
    }
  };
  const release = () => { const out = (held ?? []).map(h => h.text); held = null; heldFrom = start = -1; real.clear(); return out; };
  /** The reply is over. A reply that was cut stays as it is. */
  const settle = reason => {
    if (!held) return [];
    const good = !/length|filter|error/.test(reason), found = good && start >= 0 ? calls(start, false) : null;
    if (good) for (const [index, { name, args }] of real) {
      let given = null; try { given = JSON.parse(args || '{}'); } catch { /* broken: the tool layer says so */ }
      const call = realCall({ name, args: given }, known()); if (!call) continue;
      let whole = call.arguments;   // with the first piece, as our tool takes them (a number that came as text is a number)
      for (const h of held) for (const t of h.o?.choices?.[0]?.delta?.tool_calls ?? []) {
        if ((t.index ?? 0) !== index || !t.function) continue;
        t.function.arguments = whole; whole = '';
        if (t.function.name) t.function.name = call.name;
        h.text = lineOf(h.o);
      }
    }
    if (!found?.length) return release();
    const last = held.findLast(h => h.o).o, { id, object, created, model } = last, before = spoken.slice(heldFrom, start).trimEnd();
    const chunk = delta => [lineOf({ id, object, created, model, choices: [{ index: 0, delta, finish_reason: null }] }), ''], out = before ? chunk({ content: before }) : [];
    for (const { o, text } of held) if (!o) out.push(text); else { const { content: _markup, ...delta } = o.choices[0].delta ?? {}; if (Object.keys(delta).length) out.push(...chunk(delta)); }
    for (const call of found) out.push(...chunk({ tool_calls: [{ index: count++, id: `call_${randomUUID()}`, type: 'function', function: call }] }));
    if (reason) out.push(lineOf({ ...last, choices: [{ ...last.choices[0], delta: {}, finish_reason: 'tool_calls' }] }));
    release(); return out;
  };
  return {
    line(text) {
      if (/^data:\s*\[DONE\]/.test(text)) return [...settle(''), text];
      let o = null; if (text.startsWith('data:') && (held || /"(?:content|tool_calls)"/.test(text))) try { o = JSON.parse(text.slice(5)); } catch { /* it goes on as it is */ }
      const choice = o?.choices?.[0], content = choice?.delta?.content;
      if (!choice) { if (!held) return [text]; held.push({ text }); return []; }
      for (const t of choice.delta?.tool_calls ?? []) {
        const index = t.index ?? 0, name = t.function?.name; count = Math.max(count, index + 1);
        if (name && !real.has(index) && reads(name)) { real.set(index, { name, args: '' }); held ??= []; }
        if (real.has(index)) real.get(index).args += t.function?.arguments ?? '';
      }
      if (typeof content === 'string' && content) {
        const from = spoken.length; spoken += content;
        if (start < 0 && (start = begins(from)) >= 0) held ??= [];
        if (held && heldFrom < 0) heldFrom = from;
      }
      if (!held) return [text];
      held.push({ text, o });
      while (start >= 0 && !calls(start, true)) start = begins(start + 1);
      if (choice.finish_reason) return settle(String(choice.finish_reason));
      return start < 0 && !real.size ? release() : [];
    },
    /** The connection ended: what is kept goes on. */
    end: () => release(),
  };
}
