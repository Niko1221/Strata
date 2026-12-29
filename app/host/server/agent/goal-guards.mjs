/** What keeps a goal honest and short: unknown tools, a claim with nothing behind it, and a long request sent once. What is said at its end: goal-proof.mjs. */
import { APP_PROMPT } from './tool-fix.mjs';
import { searchLimited } from './turn-guard.mjs';
import { noSuchTool, ourName } from './written-calls.mjs';

/** The first line of the prompt that /plan makes (plan.mjs): that turn only looks. */
export const PLAN_FIRST = 'Make a plan for the request below. Do not change anything: you may only look (read files, list folders, search).';
/** The person's whole request inside the text of a step (plan.mjs) stands between these two lines. */
export const WHOLE = 'The whole request, for its rules only:', WHOLE_END = '(End of the whole request.)';
const GOAL_TOOLS = ['get_goal', 'update_goal', 'create_goal'];

/** A tool that does not exist is refused with the real names before the approval gate asks anybody about it. `sentTo(session)`: the tool list of its last request, in a small window fewer than there are. */
export function refuseUnknownTools(ctx, sentTo = () => null) {
  ctx.inject?.(['tools'], c => {
    c.on('tools/pre-execute', (exec, next) => {
      if (!exec.agent || typeof exec.name !== 'string') return next();
      let names;
      try { names = c.tools.schemas(exec.agent).map(t => t.name); if (!names.length || names.includes(exec.name) || c.tools.get(exec.name, exec.agent)) return next(); } catch { return next(); }
      const ours = ourName(exec.name, names), listed = sentTo(exec.agent.session)?.map(t => t.name) ?? names;
      return { kind: 'deny', reason: ours ? noSuchTool(exec.name, ours) : `unknown tool "${exec.name}". Nothing was run. The tools you can call are: ${listed.slice(0, 40).join(', ')}.${listed.length < names.length && listed.includes('find_tools') ? ' find_tools finds more.' : ''}` };
    }, { prepend: true });
  });
}

const newest = (session, not) => session?.log?.findLast?.(e => e.type === 'user/message' && (e.data?.source?.kind === 'goal' || e.data?.source?.kind === 'user' && !not(e.data.source.rpcId ?? '')))?.data;
/** Is the newest instruction of this session the person's own message? Then the person may end the goal, also with a failing test. */
export const askedByPerson = session => newest(session, id => APP_PROMPT.test(id))?.source.kind === 'user';
/** Is this the turn of /plan? A word sent into it does not change that. */
const makesPlan = session => !!newest(session, id => APP_PROMPT.test(id) || id.startsWith('steer-'))?.content?.some(b => b.text?.split('\n').includes(PLAN_FIRST));

/**
 * A claim goes back once per goal when no tool has succeeded for it, or the last call failed, and once for each command of the goal that still runs.
 * Only in an automatic round: a person may end a goal.
 * A command that ended with an exit code is a result here; the gate (strata-gate failedCheck) refuses the claim until a check passes.
 */
export function guardGoals(ctx) {
  sendRequestOnce(ctx);
  const checks = new WeakMap();
  const checkOf = s => { let c = checks.get(s); if (!c) checks.set(s, c = { ok: false, asked: new Set(), calls: new Map() }); return c; };
  ctx.on?.('session/event', (session, event) => {
    const d = event.data ?? {};
    if (event.type === 'goal/change' && d.operation === 'create') Object.assign(checkOf(session), { ok: false, failed: null });
    else if (event.type === 'tool/call') checkOf(session).calls.set(d.callId, d.name);
    else if (event.type === 'tool/result') {
      const c = checkOf(session), tool = c.calls.get(d.message?.toolCallId); c.calls.delete(d.message?.toolCallId);
      if (!tool || GOAL_TOOLS.includes(tool) || tool === 'todo_write') return;
      if (d.message.isError && searchLimited(tool, (d.message.content ?? []).map(p => p?.text ?? '').join(' '))) return;   // a refused search is no failed call
      c.ok = !d.message.isError; c.failed = c.ok ? null : tool;
    }
  });
  ctx.on?.('tools/pre-execute', (exec, next) => {
    if (['create_goal', 'update_goal'].includes(exec.name) && makesPlan(exec.agent?.session)) return { kind: 'deny', reason: 'This reply only makes a plan, so the goal of this chat stays as it is. Look at what the plan needs, then write the plan.' };
    if (exec.name !== 'update_goal' || exec.arguments?.action !== 'complete' || !exec.agent || askedByPerson(exec.agent.session)) return next();
    const c = checkOf(exec.agent.session), id = String(exec.arguments.goal_id);
    let jobs = [];
    try { jobs = ctx.get('jobs')?.list(exec.agent.id) ?? []; } catch { /* no job service here */ }
    const open = jobs.find(j => j.owner === exec.agent.id && j.status === 'running' && !c.asked.has(j.id));
    if (open) {
      c.asked.add(open.id);
      return { kind: 'deny', reason: `Your command ${JSON.stringify(String(open.label ?? '').slice(0, 160))} still runs (job_id ${open.id}). If the goal needs its result, wait for it with job_output (wait true) and read how it ended. If it is meant to go on running, such as a server, mark the goal complete again.` };
    }
    if (c.ok || c.asked.has(id)) return next();
    c.asked.add(id);
    return { kind: 'deny', reason: 'This result has not been checked yet. ' + (c.failed ? `The last ${c.failed} call failed. ` : 'No tool has done or checked anything for this goal yet. ')
      + 'Do the work, then run one check that would fail if it were wrong (a test, or read the result back), then mark the goal complete.' };
  });
}

const LEFT_OUT = ' left out here to save room. get_goal shows the whole text.]';
/** How deep a line is indented. */
export const blanks = s => /^[^\S\n]*/.exec(s)[0].replace(/\t/g, '    ').length;
/** The same for the line of a number: the signs of a quote do not count, and a heading lies above plain numbers and above headings with more signs. */
const depthOf = head => blanks(head.replace(/^(?:[^\S\n]*>[^\S\n]?)+/, '')) - (head.includes('#') ? 14 - 2 * (head.split('#').length - 1) : 0);
/** How deep the number behind `head` stands, the start of its line; null when words stand before it. "### 1.", "- 1.", "Step 1." and "**1." begin their line too. */
const beginsAt = head => (/^(?:[^\S\n]*(?:#{1,6}|[-*+•>]|step)(?=[^\S\n]))*[^\S\n]*(?:\*\*)?$/i.test(head) ? depthOf(head) : null);
/** The first number of a line that looks like the number of a point, and how deep it stands; null: none. */
function pointIn(line) {
  const m = /(?:^|\s)(?:\*\*)?(\d{1,3})[.)](?:\*\*)?\s/.exec(line + ' ');
  return m && { n: Number(m[1]), depth: beginsAt(line.slice(0, m.index + m[0].search(/\d/))) };
}
/**
 * The ``` or ~~~ of a line that may open or end a block of code. `behind`: words stand before it; code that begins and ends in the line is none.
 * `opens`: only the edge of a block looks like that, a language stands alone behind it or a colon alone before it. `word`: the sign may be a word of the
 * sentence ("the ``` sign", "``` stands for code"), not only the edge of a block.
 */
function fenceIn(line) {
  const plain = line.replace(/(?<!`)(`+)(?!`)[^`]+\1(?!`)/g, code => 'x'.repeat(code.length));
  const [, before, sign, after] = /^([^`]*?)(~{3,}|`{3,})(.*)$/.exec(plain) ?? [];
  if (!sign) return null;
  const behind = /[^\s>]/.test(before), opens = /^\w[\w+#.-]*\s*$/.test(after) || !after.trim() && /[:\uff1a]\s*$/.test(before);
  return { before, sign, behind, opens, ends: behind ? !/^\w/.test(after) : !after.trim(), word: /[^\s\d.)>*+#-]/.test(before) || /^\s*[^\0-\x7f]|^\s+\S+\s+\S/.test(after) };
}
/**
 * The same text with an x for each letter of a block of code. A block that opens behind words ("2. Mend this: ```x = 1") may end behind words too. One that
 * is never closed is text, and so is one that would swallow points of the list. That is asked only where the sign may be a word, or where another sign of
 * its kind lies between (a shorter or another one is a word of the file): a file whose own numbers go on like the list ("2. Add to notes.md: ``` 3. milk ```") is no part of it.
 */
function withoutCode(text) {
  if (!/`{3}|~{3}/.test(text)) return text;
  const lines = text.split('\n'), fences = lines.map(fenceIn), hide = s => s.replace(/\S/g, 'x'), points = lines.map(pointIn), end = lines.length;
  const next = [], prev = [], sign = [], found = {};   // next, prev, sign: the line of the next number, of the last one and of the last sign; found: the end for a sign like this one, and the last sign of its kind before that, so that the same is not looked for twice
  for (let i = end, at = i; i >= 0; i--) next[i] = points[i] ? at = i : at;
  for (let i = 0, at = -1, to = -1; i < end; i++) { prev[i] = points[i] ? at = i : at; sign[i] = fences[i] ? to = i : to; }
  const above = [];   // the last number of each depth; an inner list is over when a number less deep comes. One behind words is none
  for (let i = 0; i < end; i++) {
    const f = fences[i], p = points[i];
    if (p && p.depth !== null) { while (above.at(-1)?.depth >= p.depth) above.pop(); above.push(p); }
    if (!f) continue;
    const kind = f.sign + f.behind;
    if (!(found[kind]?.to > i)) {
      let to = i + 1, between = 0;
      for (; to < end; to++) { const x = fences[to]; if (x && x.sign[0] === f.sign[0] && x.sign.length >= f.sign.length) { if (x.ends && (f.behind || !x.behind)) break; between = to; } }
      found[kind] = { to, between };
    }
    const { to, between } = found[kind];
    if (to === end) continue;
    if (f.word || between > i) {
      const first = pointIn(lines[i].slice(f.before.length)) ?? (next[i + 1] < to ? points[next[i + 1]] : pointIn(fences[to].before)), at = next[to + 1], after = points[at];
      const n = first && (above.findLast(x => x.depth < first.depth + 2)?.n ?? 0), last = first && Math.max(first.n, prev[to] > i ? points[prev[to]].n : 0);
      const on = after?.depth != null && after.n === last + 1 && !(sign[at] > to && fences[sign[at]].opens);   // the list goes on behind the block, not in the words there and not in the next file
      if (first && after?.n !== n + 1 && (on || !f.opens && first.n === n + 1 && n)) continue;   // text: the list goes on inside, and only from there
    }
    lines[i] = f.before + hide(lines[i].slice(f.before.length));
    while (i < to) { i++; lines[i] = hide(lines[i]); }
  }
  return lines.join('\n');
}
/**
 * Every number of a list in a text ("1." or "1)"), where it stands and how deep; those in a block of code are none, nor is the 2 of "1. It ends with
 * code 2. Then ..." when the next point that begins a line is 2. `numbers`: the same text, changed where no number counts.
 */
export function numbersIn(text, numbers = text) {
  const re = /(?<=^|\s)(\*\*)?(\d{1,3})[.)](\1)?(?=(\s+))/g; numbers = withoutCode(numbers);
  let m; const marks = [], points = [];
  let line = 0, end = text.indexOf('\n'), seen = -1;
  while ((m = re.exec(numbers))) {
    const at = m.index + m[0].search(/\d/);
    while (end >= 0 && end < at) { line = end + 1; end = text.indexOf('\n', line); }
    if (seen === line && marks.at(-1).after === m.index) continue;   // "1. 2. floor": the second is a word of the first
    const own = seen === line ? null : beginsAt(text.slice(line, at)); seen = line;
    marks.push({ n: Number(m[2]), at: own === null ? Math.max(0, m.index - 1) : line, after: m.index + m[0].length + m[4].length, depth: own, bold: m[1] && !m[3] });
    if (own !== null) points.push(marks.at(-1));
  }
  let i = 0, next;
  return marks.filter(k => {
    if (k === points[i]) { i++; next = null; return true; }
    if (!i) return true;
    if (!next) { let j = i; while (points[j]?.depth >= points[i - 1].depth + 2) j++; next = points[j] ?? {}; }
    return next.n !== k.n;
  });
}
/**
 * Where the points of the numbered list in a text start. The next number counts only when it stands like the others: a date in the words behind the
 * points, or the numbers of a second or an inner list, are none of them. Of several lists it is the one that takes the most room.
 */
function pointsOf(text) {
  const lists = [];
  for (const { n, at, depth: deep } of numbersIn(text)) {
    let list = lists.findLast(l => l.length === n - 1 && (l.deep === null || deep !== null && Math.abs(deep - l.deep) < 2)) ?? (n === 2 ? lists.findLast(l => l.length === 1) : null);
    if (!list) { if (n !== 1) continue; lists.push(list = []); }
    list.push(at); if (n < 3) list.deep = deep;   // null: words stand before the number
  }
  const span = list => list.at(-1) - list[0];
  return lists.filter(list => list.length > 1).sort((a, b) => span(b) - span(a))[0] ?? [];
}
const cut = (text, most, what) => (text.length <= most ? text : `${text.slice(0, Math.ceil(most / 2))}\n[The middle${what} is${LEFT_OUT}\n${text.slice(-Math.floor(most / 2))}`);
/**
 * A request in about `most` characters: points in the middle go first, then the middle of the first and of the last point. The words around the points
 * are often the rules: they stay, up to `cap` characters.
 */
function shortRequest(text, most, cap) {
  if (text.length <= most) return text;
  const at = pointsOf(text), last = at.at(-1);
  if (!at.length) return cut(text, most, '');
  const without = k => (k > at.length - 2 ? '' : `\n[Point${k === at.length - 2 ? ` ${k + 1} is` : `s ${k + 1} to ${at.length - 1} are`}${LEFT_OUT}\n`), k = at.findLastIndex((p, i) => i > 0 && i < at.length - 1 && p + text.length - last <= most);
  if (k > 0) return text.slice(0, at[k]) + without(k) + text.slice(last);
  const behind = text.slice(last).search(/\n[ \t\r]*\n(?![-*•]?\s)/), end = behind < 0 ? text.length : last + behind, room = Math.max(400, most - at[0] - text.length + end) / 2;
  return cut(text.slice(0, at[0]) + cut(text.slice(at[0], at[1]), room, ' of this point') + without(1) + cut(text.slice(last, end), room, ' of this point') + text.slice(end), cap, '');
}
const NO_POINTS = /\\n\[(?:Points? [\d to]+(?:is|are)|The middle of this point is) left out here to save room\. get_goal shows the whole text\.\]\\n/;   // these notes as a JSON text holds them
const requestIn = text => { const from = text.indexOf(WHOLE), to = text.lastIndexOf(WHOLE_END); return from >= 0 && to > from ? text.slice(from, to + WHOLE_END.length) : null; };
/** The text of a goal as it stands beside a summary. A step's own words stay whole; what they take, the request gives up, down to half its room. */
export function shortGoal(objective, most) { const part = requestIn(objective); return part ? objective.replace(part, () => shortRequest(part, Math.max(most / 2, most - objective.length + part.length), most * 3)) : shortRequest(objective, most, most * 3); }

/** The Harness ends every round with "inspect them instead of assuming earlier narration is still current": finished and tested work was tested again before the goal could end. */
const ROUND_WORDS = /^Continue working toward the objective in this same session\.[^\n]*$/m;
export const GO_ON = 'Go on with the next part that is still missing, and check what you change. What you did and checked above in this session counts: do not do it or look at it again without a reason. Run the last check alone in its call, without a pipe and without another command behind it: only then its exit code counts. When every part is done and was checked after its last change, call update_goal with action "complete". If something is left, the next round goes on with it.';
/**
 * Each step of a list carries the whole request (plan.mjs), and the Harness writes a goal's text into every round, its end and its result. What the
 * chat still shows is not written again. A summary (strata-compaction.mjs, carriedFacts) keeps the request of a list, on a small window without its
 * middle points: that is enough for the next step, so the sentence never says "in full". A long goal without a list goes along once more.
 */
function sendRequestOnce(ctx) {
  const plain = text => JSON.stringify(text).slice(1, -1).replaceAll('<', '\\u003c');   // as the summary writes it
  const shown = (session, stands) => session.surface.nodes.some(seq => {
    const e = session.eventAt(seq);
    return e?.type === 'user/message' && ['goal', 'compact-checkpoint'].includes(e.data?.source?.kind) && e.data.content?.some(b => stands(String(b.text ?? '').replaceAll('<', '\\u003c')));
  });
  /** The request of a list, whole or without points: every piece between the notes of shortRequest is a piece of it, from its first to its last word. */
  const requestStands = (part, all) => {
    const whole = plain(part);
    return text => {
      const pieces = text.slice(text.lastIndexOf(WHOLE), text.lastIndexOf(WHOLE_END) + WHOLE_END.length).split(NO_POINTS);
      return !(all && pieces[1]) && whole.startsWith(pieces[0]) && whole.endsWith(pieces.at(-1)) && pieces.every(p => p && whole.includes(p));
    };
  };
  const brief = (session, text, reading = false) => {
    const part = requestIn(text);
    const less = part && shown(session, requestStands(part, reading)) ? text.replace(part, () => 'The request itself, for its rules only, stands earlier in this conversation.') : text;
    return !reading && less.length > 1000 && shown(session, said => said.includes(plain(text)) || said.includes(plain(less))) ? less.slice(0, 400).toWellFormed() + '… (The rest of this text stands earlier in this conversation.)' : less;
  };
  const inMessage = (session, text) => text.replace(ROUND_WORDS, GO_ON).replace(/^Objective: (".*")$/m, (line, json) => { const goal = JSON.parse(json), less = brief(session, goal); return less === goal ? line : 'Objective: ' + JSON.stringify(less); });
  ctx.on?.('agent/pre-step', async ({ agent }, next) => {
    const decision = await next();
    if (decision.kind !== 'enter' || !decision.messages?.some(m => ['goal', 'tool-goal'].includes(m.source?.kind))) return decision;
    try {
      return { ...decision, messages: decision.messages.map(m => (!['goal', 'tool-goal'].includes(m.source?.kind) ? m
        : { ...m, content: m.content.map(b => (b.type === 'text' ? { ...b, text: inMessage(agent.session, b.text) } : b)) })) };
    } catch { return decision; }   // an unknown log: the whole text travels
  });
  ctx.on?.('tools/execute', async (exec, next) => {
    const result = await next();
    const goal = GOAL_TOOLS.includes(exec.name) && !result?.isError && exec.agent ? result.value?.goal : null;
    if (!goal) return result;
    try {
      const objective = brief(exec.agent.session, goal.objective, exec.name === 'get_goal');
      return objective === goal.objective ? result : { ...result, value: { ...result.value, goal: { ...goal, objective } } };
    } catch { return result; }
  });
}
