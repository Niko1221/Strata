/**
 * Plans (the /plan command) and goal points, as the host sees them. Pure helpers plus a small store; the bridge drives them.
 *
 * A plan is a short numbered list the assistant wrote after looking around (the chat was in Plan mode: nothing could change). The
 * person approves it, edits it, rejects it, or starts it as a goal whose steps are the plan's steps. A /goal whose text already has
 * numbered points ("1. ... 2. ... 3. ...") is run the same way, so a point is a step and each one is reported.
 *
 * Plan shape (also what the page renders, notes-split-agent6.md):
 *   { id, chatId, title, request, source: 'plan'|'goal', state, steps: [{ id, text, detail, state, summary }], createdAt, updatedAt, goalStarted }
 *   plan.state:  proposed | approved | rejected | running | paused | done | stopped
 *   step.state:  pending | running | done | failed | skipped
 */

import { randomUUID } from 'node:crypto';
import { jsonFile, replaceFile, saveOrKeep } from '../atomic-file.mjs';
import { blanks, numbersIn, PLAN_FIRST, WHOLE, WHOLE_END } from './goal-guards.mjs';
import { line as sentence } from './say.mjs';
import { splitReadRule, stepBrief } from './plan-brief.mjs';

export const MAX_STEPS = 40;
const MAX_TEXT = 140;
const MAX_DETAIL = 220;

// Plain words for a card. Only bold around words goes; names such as a/__init__.py and src/**/*.ts stay.
const clean = s => String(s ?? '').replace(/(?<![\w/*])\*\*(?=[^\s/*])(.+?)(?<=[^\s/*])\*\*(?![\w/*])/g, '$1').replace(/`/g, '').replace(/\s+/g, ' ').trim();
const clip = (s, n) => (s.length > n ? s.slice(0, n - 1).trimEnd() + '…' : s);
const withReadRule = (text, rule) => (text && rule ? text + ' ' + rule : text);

/** "Write the file — one file, inline styles" into { text, detail }. */
function splitStep(raw, readProof = false) {
  const { body, rule } = splitReadRule(raw, readProof);
  const s = clean(body).replace(/^(?:step\s*\d+\s*[:.\-]\s*)/i, '');
  const at = s.search(/\s[—–]\s|\s-\s|:\s/);
  const head = at > 8 ? s.slice(0, at) : s;
  const rest = at > 8 ? s.slice(at).replace(/^\s*[—–:\-]\s*/, '') : '';
  return { text: withReadRule(clip(head.replace(/[.;:]+$/, ''), MAX_TEXT), rule), detail: clip(rest, MAX_DETAIL) };
}

/** The instruction a plan turn gets in front of the person's request. */
export function planPrompt(task, readProof = false) {
  return [
    PLAN_FIRST,
    'When you have looked enough, end your reply with the plan as a numbered list: one short line per step, in the order they should be done.',
    'Put a short heading line right before the list, like "## Pagoda page" (two to five words that name the plan).',
    'You may add the reason after a dash. Use 3 to 8 steps. Write nothing after the list.',
    ...(readProof ? ['For a step with an exact file and line to check, append [verify-read relative/file | exact line]. Use this only where the request or the inspected project gives the exact check.'] : []),
    '',
    `Request: ${task}`,
  ].join('\n');
}

/**
 * The plan in a reply: its last run of numbered lines (at least two). Lines that follow a step and are indented or bulleted are that
 * step's detail. Returns null when the reply holds no list, so the page shows the reply as it is and never a made-up plan.
 */
export function parsePlan(text, request = '', readProof = false) {
  const lines = String(text ?? '').replace(/\r/g, '').split('\n');
  const item = /^(\s{0,3})(?:step\s+)?(\d{1,2})[.):]\s+(\S.*)$/i;
  const phase = /^\s*(?:#{1,6}\s+|\*\*)\s*(?:phase|part|stage|milestone)\s+(\d{1,2})\b/i;
  let heading = 0;
  const runs = [];
  let run = null;
  lines.forEach((line, i) => {
    const m = item.exec(line);
    const ph = phase.exec(line);
    if (ph) heading = Number(ph[1]);
    if (m) {
      const n = Number(m[2]), indent = m[1].length;
      if (run && indent >= run.indent + 2) { run.items.at(-1).extra.push(clean(m[3])); run.end = i; return; }
      if (run && n === run.items.length + 1) { run.items.push({ raw: m[3], extra: [] }); run.end = i; return; }
      if (n === 1) { run = { start: i, end: i, indent, phase: heading, items: [{ raw: m[3], extra: [] }] }; heading = 0; runs.push(run); return; }
      run = null; return;
    }
    if (run && /^\s+\S/.test(line)) { run.items.at(-1).extra.push(clean(line.replace(/^\s*[-*•]\s*/, ''))); run.end = i; return; }
    if (run && /^\s*[-*•]\s+\S/.test(line)) { run.items.at(-1).extra.push(clean(line.replace(/^\s*[-*•]\s*/, ''))); run.end = i; return; }
    if (run && line.trim() === '') return;
    run = null;
  });
  let best = runs.filter(r => r.items.length >= 2).at(-1);
  if (runs.at(-1)?.phase > 1) {
    const from = runs.length - runs.at(-1).phase, parts = runs.slice(Math.max(0, from));
    if (from >= 0 && parts.every((r, i) => r.phase === i + 1)) best = { start: parts[0].start, items: parts.flatMap(r => r.items) };
  }
  if (!best) return null;
  const steps = best.items.slice(0, MAX_STEPS).map((it, k) => {
    const { text: t, detail } = splitStep(it.raw, readProof);
    const more = it.extra.join(' '), extra = clip(more, MAX_DETAIL), whole = clean([it.raw, more].filter(Boolean).join('\n'));
    return { id: `s${k + 1}`, text: t, detail: detail || extra, ...((detail && more) || (t + detail + extra).includes('…') ? { whole } : {}), state: 'pending', summary: null };
  }).filter(s => s.text);
  if (steps.length < 2) return null;
  let title = '';
  for (let i = best.start - 1; i >= 0 && i >= best.start - 6; i--) {
    const h = /^\s*#{1,6}\s+(.+?)\s*$/.exec(lines[i]);
    if (h) { title = clean(h[1]); break; }
  }
  return { title: clip(title || clean(request) || 'Plan', 80), steps, left: Math.max(0, best.items.length - MAX_STEPS) };
}

/** Numbered points inside a goal's own words ("1. a 2. b" on lines or in one line); at least two, counting up from 1. */
export function parsePoints(objective, readProof = false) {
  const text = String(objective ?? '').replace(/\r/g, '');
  const found = [];
  const numbers = readProof ? text.replace(/\[verify-read [^\]\r\n]*\]/giu, rule => ' '.repeat(rule.length)) : text;
  const marks = numbersIn(text, numbers);
  const outer = list => {
    let seq = [], first = null, inner = null;
    for (const k of list) {
      // A list inside a point: it begins with 1, deeper than the first point, and ends with the next number that is less deep.
      if (inner === null ? k.n === 1 && seq.length && k.depth >= first + 2 : k.depth === null || k.depth >= inner) { inner ??= k.depth; continue; }
      inner = null;
      if (k.depth === null && (seq[1]?.depth ?? null) !== null) continue;   // the points begin their lines: a number inside a line is a date or an amount
      if (k.n === seq.length + 1) { seq.push(k); first ??= k.depth; }
      else if (k.n === 1) { if (seq.length >= 2) return []; seq = [k]; first = k.depth; }
    }
    return seq;
  };
  let seq = outer(marks);
  // "Fix chapter 1. Then:" and an indented list below it: that 1 was a word of the sentence. "## 1. Setup" alone above a list is its heading.
  const below = marks.slice(marks.indexOf(seq[0]) + 1);
  if (seq.length === 1 && (seq[0].depth < 0 || seq[0].depth === null && below.every(k => k.depth !== null))) seq = outer(below);
  if (seq.length < 2 || seq.length > MAX_STEPS) return null;   // more points than a plan holds: the text runs as one goal, whole
  seq.forEach((k, i) => {
    const raw = text.slice(k.after, i + 1 < seq.length ? seq[i + 1].at : undefined);
    found.push((k.bold ? raw.replace(/^(.*?[^\s/*])\*\*(?![\w/*])/, '$1') : raw).trim());
  });
  // Behind an empty line only what is indented deeper than the last point, or bulleted, still belongs to it. Other words are for the whole goal (each step gets the whole request).
  const rest = found.pop().split('\n'), own = Math.max(0, seq.at(-1).depth);
  const over = rest.findIndex((line, i) => i && line.trim() && !rest[i - 1].trim() && blanks(line) <= own && !/^\s*[-*•]\s/.test(line));
  found.push((over < 0 ? rest : rest.slice(0, over)).join('\n').trim());
  const aim = clean(text.slice(0, seq[0].at)).replace(/[:\-–—]+$/, '').trim();
  const steps = found.map((t, k) => {
    const { text: s, detail } = splitStep(t, readProof);
    const full = clean(t);
    return { id: `s${k + 1}`, text: s, detail, ...(full.length > MAX_TEXT ? { full } : {}), state: 'pending', summary: null };
  }).filter(s => s.text);
  if (steps.length < 2) return null;
  return { title: clip(aim || steps[0].text, 80), steps };
}

/** A step that is about looking at the result in a browser or window: it must never hang or fail a whole run on a machine with no screen. "Check the sliding window in rate-limit.js" is none:
 * a window counts unless a word of code stands beside it. A window size of 800x600 is one on the screen. */
const NOT_A_WINDOW = String.raw`(?<!\b(?:sliding|rolling|moving|tumbling|hopping|fixed|time|rate|limit|context|session|maintenance|second|minute|hour|day)[ -])`;
const NO_WINDOW_OF = String.raw`(?!\.\w|[/(=-]|\s*(?:=|function|size\b(?![^\n]{0,40}(?:\d\s*[x×]\s*\d|\d\s*(?:px|pixels?)\b))|length|object|clause|limit|of \d|in \S+\.\w))`;
const VIEW_STEP = new RegExp(String.raw`\b(open|view|launch|preview|look at|check|confirm|verify)\b[^\n]{0,60}\b(browser|in chrome|in edge|in firefox|on screen|${NOT_A_WINDOW}window\b${NO_WINDOW_OF})`, 'i');
export const isViewStep = text => VIEW_STEP.test(String(text ?? ''));

/** What the person asked for, word for word: a rule that no step repeats must still reach every step. The chat keeps one copy of it (goal-guards.mjs, sendRequestOnce). */
function wholeRequest(plan) {
  const text = plan.whole ?? (plan.source === 'goal' ? plan.request : '');
  return [text && `${WHOLE}\n${text}\n${WHOLE_END}`, plan.amended && `The person has changed the goal since. It now reads: ${plan.amended}`].filter(Boolean).join('\n');
}

/** The goal the Harness runs for step `index` (0-based): one step, with the aim and the steps around it named. */
export function stepObjective(plan, index, brief = false) {
  const n = plan.steps.length; const s = plan.steps[index];
  const view = isViewStep(s.text) ? 'This step is about seeing the result. To show a local image, SVG, HTML page or PDF, use the present tool (a browser cannot open file:// addresses). Never wait for a program to close. If a person is at this computer and you start a browser, start it so the command returns at once (Windows: Start-Process; macOS: open; Linux: xdg-open) and say only that you started it, not that the page rendered. If there is no screen, check the page without a visible window: use the headless browser tool if you have one, otherwise read the file and its script for mistakes, and say in one plain sentence what you could and could not check. Then finish the step.' : '';
  const whole = wholeRequest(plan);
  const retry = s.retry ? `The last try of this step was not accepted: ${s.retry}` : '';
  if (brief) return [...stepBrief(plan, index), s.full && `The step in full: ${s.full}`, whole, retry, view].filter(Boolean).join('\n');
  const done = plan.steps.slice(0, index).map((x, i) => `${i + 1}. ${clip(x.text, 100)}${x.summary ? ' (' + String(x.summary).slice(0, 100) + ')' : ''}`).join('; ');
  return [
    `Overall aim: ${plan.title}.`,
    `You are on step ${index + 1} of ${n}: ${s.full ?? s.text}${s.detail && !s.full ? ` (${s.detail})` : ''}.`,
    done ? `Already done: ${done}.` : '',
    plan.briefing ? String(plan.briefing) : '',
    view, whole && `\n${whole}\n`, retry,
    'Do only this step, check that it worked, and then finish the goal.',
    index + 1 < n ? 'The next steps are handled separately: do not start them.' : '',
  ].filter(Boolean).join(' ');
}

/** The aim and the step in the words of such a goal, when nothing else is left of its list; null for any other goal. */
export function stepIn(objective) {
  const [, aim, index, total, text] = /^Overall aim: ([^]*?)(?:\. You are on|\nCurrent) step (\d+) of (\d+): ([^\n]*?)(?:\. |\.?(?:\n|$))/.exec(objective) ?? [];
  return text ? { objective: aim, step: { index: Number(index), total: Number(total), text: clip(text, MAX_TEXT) } } : null;
}

const WORD = { started: 'started', done: 'done', failed: "didn't finish", stopped: 'stopped', skipped: 'skipped' };
/** One short friendly line for a step: "Write the roof — done" (no step counter: the owner removed it). */
export function stepLine(index, total, text, state) {
  return `${clip(clean(text), 90)} — ${WORD[state] ?? state}`;
}

/** The short summary of a step from the words it closed with: the first sentence, plain. */
export function firstSentence(text, max = 140) {
  const s = clean(String(text ?? '').replace(/^#+\s.*$/gm, '').replace(/^[-*]\s+/gm, ''));
  if (!s) return null;
  const m = /^(.{12,}?[.!?])(?:\s|$)/.exec(s);
  return clip(m ? m[1] : s, max);
}

/**
 * The short summary of a finished step: what it changed (from the tool cards: "Wrote pagoda.html, Changed style.css"), else the first
 * sentence of its closing words when that reads as a result. `said` takes the app's own words in it, with their keys. A sentence about what is NOT done, or about later steps, is never a summary.
 */
export function stepSummary(cards, closing, said = []) {
  const done = [];
  for (const c of cards ?? []) {
    const verb = /^(Wrote|Changed|Created|Edited|Deleted|Removed|Moved|Renamed)\b/.exec(String(c?.verb ?? ''))?.[1];
    const target = String(c?.target ?? '').split(/[\\/]/).filter(Boolean).at(-1);
    if (!verb || !target) continue;
    const line = verb + ' ' + clip(target, 40);
    if (done.includes(line)) continue;
    if (done.push(line) <= 3) said.push(sentence(verb + ' {0}', clip(target, 40)));
  }
  if (done.length > 3) said.push(sentence('and more'));
  if (done.length) return done.slice(0, 3).join(', ') + (done.length > 3 ? ' and more' : '');   // not cut: a cut sentence is not found any more (app-lines.ts)
  const s = firstSentence(closing);
  return s && !/not done|not yet|remaining|handled separately|next steps?|later steps?|still (?:need|to)|todo/i.test(s) ? s : null;
}

/** The points of a plan as goals of the engine (goal-chain.mjs): each one whole, with what the person asked for, so that no rule of it is lost. */
export function planAsGoals(plan, frame) {
  return { goals: plan.steps.map(s => ({ text: `${s.whole ?? s.full ?? [s.text, s.detail].filter(Boolean).join('\n')}${frame(plan.whole ?? plan.request ?? '')}`, check: null })), rules: [], check: null };
}

/** The words a person sees for the plan, as one message the model can carry out (the plain Approve path). */
export function planAsPrompt(plan) {
  return ['Carry out this plan, step by step, and tell me briefly when each step is done.', '', plan.title ? `Plan: ${plan.title}` : '', ...plan.steps.map((s, i) => `${i + 1}. ${s.text}${s.detail ? ` (${s.detail})` : ''}`)].filter((l, i) => l !== '' || i === 1).join('\n');
}

/** Keep a step's identity when another is removed. Never silently drop a user's edits. */
export function editedSteps(input, previous = [], readProof = false) {
  const invalid = message => Object.assign(new Error(message), { code: 'plan-steps' });
  if (!Array.isArray(input)) throw invalid('A plan needs a list of steps.');
  if (input.length > MAX_STEPS) throw invalid(`A plan can have up to ${MAX_STEPS} steps.`);
  const used = new Set();
  let next = 1;
  const steps = input.map(x => {
    const title = splitReadRule(typeof x === 'string' ? x : x?.text, readProof);
    const details = splitReadRule(typeof x === 'string' ? '' : x?.detail, readProof);
    const body = title.body.trim(), note = details.body.trim();
    // Older, free-form verification strings may have an overlong introduction.
    // Keep their literal rule while shortening that introduction as before.
    const legacy = typeof x === 'string' && title.rule;
    if (!legacy && body.length > MAX_TEXT) throw invalid(`Keep each step within ${MAX_TEXT} characters.`);
    if (note.length > MAX_DETAIL) throw invalid(`Keep each detail within ${MAX_DETAIL} characters.`);
    if (!body) return null;
    const text = withReadRule(legacy ? clip(body, MAX_TEXT) : body, title.rule);
    const detail = withReadRule(note, details.rule) || details.rule;
    let id = previous.find(p => p.id === x?.id)?.id;
    if (!id || used.has(id)) {
      do { id = `s${next++}`; } while (previous.some(p => p.id === id) || used.has(id));
    }
    used.add(id); const was = previous.find(p => p.id === id);
    return { id, text, detail, ...(was?.whole && was.text === text && (was.detail ?? '') === detail ? { whole: was.whole } : {}), state: 'pending', summary: null };
  }).filter(Boolean);
  if (!steps.length) throw invalid('A plan needs at least one step.');
  return steps;
}

const UNSAVED = 'The plan could not be saved. Another program may be using its file, or the disk is full. Try again in a moment.';
const HELD = 'Another program is using the file with your plans. Wait a moment, then try again.';

/** The latest plan of each chat, kept in memory and in one small file so a restart does not lose a proposal. */
export class PlanStore {
  constructor(file = null, { log = () => {}, onRead = () => {} } = {}) {
    this.file = file; this.plans = new Map(); this.log = log; this.told = 0;
    if (!file) return;
    const fill = () => {
      for (const plan of this.saved.known()) {
        // Nothing runs when the file is read: a plan that a killed host left running is paused, so Resume goes on with its open step.
        if (plan.state === 'running') { plan.state = plan.steps.length && plan.steps.every(s => s.state === 'done' || s.state === 'skipped') ? 'done' : 'paused'; for (const s of plan.steps) if (s.state === 'running') s.state = 'pending'; }
        this.plans.set(plan.chatId, plan);
      }
    };
    this.saved = jsonFile(file, { empty: () => [], held: HELD, onRead() { fill(); onRead(); },
      valid: v => Array.isArray(v) && v.every(p => p?.chatId && Array.isArray(p.steps)) && new Set(v.map(p => p.chatId)).size === v.length });
    fill();
  }
  /** `keep`: something has already happened that the plan must know (its goal runs). It stays true in memory when the file is locked, and is saved again. `forMs`: how long a locked file is waited for, standing still. */
  #commit(id, value, keep = false, forMs) {
    try { this.saved?.get(); } catch (e) { throw Object.assign(e, { unsaved: true }); }   // nothing is written over a file that nobody could read
    const previous = this.plans.get(id), text = () => JSON.stringify([...this.plans.values()]);
    if (value) this.plans.set(id, value);
    else this.plans.delete(id);
    if (!this.file) return;
    if (keep) { if (!saveOrKeep(this.file, text)) this.told = Date.now(); return; }
    try { replaceFile(this.file, text(), { forMs }); }
    catch (e) {
      if (previous) this.plans.set(id, previous);
      else this.plans.delete(id);
      if (Date.now() - this.told > 60_000) this.log(`agent · the plan of ${id} could not be saved (${e.code ?? e.message})`);
      this.told = Date.now();   // one line for one lock, however often it is tried
      throw Object.assign(new Error(UNSAVED), { code: e.code, details: e.message, unsaved: true });
    }
  }
  get(chatId) { return this.plans.get(chatId) ?? null; }
  /** For an answer to the person: while another program holds the file nobody knows whether there is a plan. That is said (HELD), never "there is none". */
  read(chatId) { this.saved?.get(); return this.get(chatId); }
  create(chatId, { title, steps, request = '', source = 'plan', state = 'proposed', caution = null, replaced = null }, keep = false) {
    const now = new Date().toISOString();
    const plan = { id: randomUUID(), chatId, title, request, source, state, steps, createdAt: now, updatedAt: now, goalStarted: false, ...(caution ? { caution } : {}), ...(replaced ? { replaced } : {}) };
    this.#commit(chatId, plan, keep);
    return plan;
  }
  update(chatId, fn, { keep = false, forMs } = {}) {
    const current = this.plans.get(chatId);
    if (!current) return null;
    const plan = structuredClone(current);
    const last = Date.parse(plan.updatedAt) || 0;
    fn(plan); plan.updatedAt = new Date(Math.max(Date.now(), last + 1)).toISOString();
    this.#commit(chatId, plan, keep, forMs);
    // Reviewers keep a live reference. Publish the new revision to them only
    // once the commit succeeds, including when two edits share a millisecond.
    for (const key of Object.keys(current)) if (!Object.hasOwn(plan, key)) delete current[key];
    Object.assign(current, plan);
    this.plans.set(chatId, current);
    return current;
  }
  /** The plan of before comes back. It may stand in no other place any more, so it is kept also while the file is locked. */
  restore(plan) { this.#commit(plan.chatId, plan, true); }
  clear(chatId, keep = false) { if (this.read(chatId)) this.#commit(chatId, null, keep); }
}

/** What the page gets: a copy with no host-only fields. */
export const planView = plan => (plan ? JSON.parse(JSON.stringify(plan, (key, value) => (key === 'objective' ? undefined : value))) : null);

// ---- /research ------------------------------------------------------------------------------------------------------------------

/** The first research prompt: find and read pages, take notes. What the assistant writes here is not shown; the answer is written in a second step. */
export function researchPrompt(topic) {
  return [
    `Research task: ${topic}`,
    '',
    'Do these steps in order. Do not skip a step.',
    '1. Call web_search to find pages about the task.',
    '2. Call web_fetch to open at least two of the pages you found, and read them. Do not rely on the search results alone.',
    '3. When you have read them, reply with short notes: the facts you found, each with the web address of the page it came from.',
  ].join('\n');
}

/** Sent when the assistant answered without opening pages. */
export const RESEARCH_NUDGE = 'You have not opened enough pages yet. Call web_fetch now on at least two of the pages from your search, read them, then reply with short notes and the web address of each page.';

/** The second research prompt: write the answer in the fixed shape. */
export function researchWritePrompt(topic) {
  return [
    `Now write the final answer to the research task: ${topic}`,
    'Use only what you read on the pages. Do not call any tool. Start your reply with the line "## Summary" and use exactly these three headings:',
    '## Summary',
    'Three to five sentences, in plain words. If the sources disagree or something could not be found, say so.',
    '## Key findings',
    '- One finding per line, each ending with its source number in square brackets, like [1].',
    '## Sources',
    '1. Page title - web address',
    '2. Page title - web address',
    'List only pages you opened.',
  ].join('\n');
}

/** The numbered sources at the end of a research answer: [{ n, title, url }]. Empty when there are none. */
export function parseSources(text) {
  const lines = String(text ?? '').replace(/\r/g, '').split('\n');
  const at = lines.map(l => /^\s{0,3}#{1,6}\s*sources\b/i.test(l) || /^\s*\*{0,2}sources\*{0,2}:?\s*$/i.test(l)).lastIndexOf(true);
  if (at < 0) return linkSources(text);
  const out = [];
  for (const line of lines.slice(at + 1)) {
    if (/^\s{0,3}#{1,6}\s/.test(line)) break;
    const url = /(https?:\/\/[^\s)>\]"']+)/.exec(line)?.[1]?.replace(/[.,;]+$/, '');
    if (!url) continue;
    const md = /\[([^\]]+)\]\(https?:\/\//.exec(line);
    const before = line.slice(0, line.indexOf(url)).replace(/^\s*(?:\d+[.)]|[-*•])\s*/, '').replace(/[\s\-–—:(<[]+$/, '').replace(/\*\*|`/g, '').trim();
    const title = clean(md?.[1] ?? before) || (() => { try { return new URL(url).hostname; } catch { return url; } })();
    if (!out.some(s => s.url === url)) out.push({ n: out.length + 1, title: clip(title, 120), url });
  }
  return out.slice(0, 20);
}

/** No Sources section: the pages the answer links to, in the order they appear, so the page can still list where it came from. */
function linkSources(text) {
  const out = [];
  const re = /\[([^\]]{1,160})\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s)>\]"']+)/g;
  let m;
  while ((m = re.exec(String(text ?? ''))) && out.length < 8) {
    const url = (m[2] ?? m[3]).replace(/[.,;]+$/, '');
    if (out.some(x => x.url === url)) continue;
    let host = url; try { host = new URL(url).hostname; } catch { /* keep the address */ }
    out.push({ n: out.length + 1, title: clip(clean(m[1] ?? '') || host, 120), url });
  }
  return out;
}
