// strata-goal: everything the model meets inside one goal session. One gate, two doors (the tool finish, a reply without a call), limits.
// What decides later (start values, claim, result) is on the disk of the host before this plugin goes on.
import { randomUUID } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { relative, resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { harnessExec, runCheck } from '../check-runner.mjs';
import { farPath, idOf, insideFolder } from '../closed-places.mjs';
import { testCommand } from '../goal-card.mjs';
import { openGate, remains, said } from '../goal-gate.mjs';
import { linkFor } from '../goal-link.mjs';
import { guardOf, kindOf, openLook } from '../goal-look.mjs';
import { currentRoute } from './strata-models.mjs';
import { boxed } from '../goal-rights.mjs';
import { openPlainGate, plainSaves } from '../plain-gate.mjs';
import { keyed } from '../text-diff.mjs';
import { ANGLES, FINISH, FOUND, TEXT } from '../goal-texts.mjs';

export const name = 'strata-goal';
export const inject = ['agents', 'approval', 'goals', 'commands', 'tools', 'jobs', 'sandbox', 'sandboxPolicy', 'subprocess'];
export const TOOLS = ['read', 'edit', 'write', 'glob', 'grep', 'pwsh', 'bash', 'job_output', 'job_kill', 'result_range', 'web_search', 'web_fetch'];
const OUT = 80_000, LOOK_OUT = 50_000, IN = 400_000, HOST_MS = 10_000;      // tokens of one session: written (thoughts too; a second look at a goal has less), newly read; how long the host may take to write a row
const QUICK_MS = 5000, OWN_JOB_MS = 60_000, JOB_MS = 300_000, WHOLE_MS = 60_000;          // a check that may run after an edit; a wait for own commands inside finish, and at a plain reply; all tests of the project before a look, which has six minutes
const LATE = 'The app did not answer, so the goal has not ended yet. It goes on in a moment.', SAVE_MS = 600_000;      // a look at a big project inside the gate
const SHELL = new Set(['pwsh', 'bash']), FILES = new Set(['write', 'edit']), PLACES = new Set(['read', 'write', 'edit', 'glob', 'grep']), TALK = new Set(['question', 'idle', 'cut-replies']);
const short = r => r && { state: r.state, tests: r.tests, failed: r.failed.slice(0, 200), key: r.key, first: r.first, excerpt: r.excerpt, ms: r.ms, exit: r.exit };
/** The person switched "Run commands" off: neither the check nor a test file of the project is started. */
const NO_RUN = { state: 'unknown', cause: 'off', fixable: false, tests: null, failed: [], first: '"Run commands" is turned off in Settings, Tools.', key: 'off', excerpt: '', warn: [], text: '', out: '', exit: null, ms: 0, runs: 0 };
/** Ask first: the person has not allowed this program. Like commands that are switched off it never keeps a goal from ending. */
const NOT_ALLOWED = { ...NO_RUN, first: 'Nobody allowed the app to run it.', key: 'not-allowed' }, SHELL_NAME = process.platform === 'win32' ? 'pwsh' : 'bash';
const NO_SHELL = 'Nothing was run: the person has just turned commands off. Go on with the file tools, then call finish.', NO_TOOL = 'Nothing was done: the person has just turned this tool off. Do not call it again. Go on without it. If the goal needs it, call finish and say so.';
/** The switch in Settings, Tools for each tool of a goal (tools-catalog.mjs). A chat hears of it with its next message; a goal has none, so it counts from the next call on. */
export const SWITCH = { pwsh: 'shell', bash: 'shell', read: 'files', write: 'files', edit: 'files', glob: 'find', grep: 'find', job_output: 'jobs', job_kill: 'jobs', web_fetch: 'fetch', web_search: 'search' };
const outOf = s => (s.look?.angle === 'words' ? LOOK_OUT : OUT);
const turned = s => s.last?.state === 'passed' && s.before?.state === 'failed';
const unsure = s => !!s.box && !s.fit && s.last?.state === 'failed' && (s.edits > 0 || !!s.card?.before);      // red in the closed box and never green there. Without work there is nothing to ask for
const norm = c => String(c ?? '').trim().replace(/\s+/g, ' '), text = t => [{ type: 'text', text: t }], runs = j => j.status === 'running' || j.status === 'stopping';

/** The names of changed files for a person. Output is counted by its folder and stands last. */
export const paths = (list = []) => { const n = new Map(); for (const f of list ?? []) if (f.output) n.set(f.output, [...(n.get(f.output) ?? []), f.path]); return [...(list ?? []).filter(f => !f.output).map(f => f.path).slice(0, 50), ...[...n].map(([d, l]) => (l.length > 1 ? `${d} (${l.length})` : l[0]))]; };
/** A call written as text, in any form that names a tool of this session, is never an answer. */
export function stopKind(event, names) {
  if (event?.stream?.findLast?.(c => c.chunk?.type === 'finish')?.chunk.reason.kind === 'max-tokens') return { kind: 'cut', text: '' };
  const said = (event?.message?.content ?? []).filter(b => b.type === 'text').map(b => b.text).join('\n').trim();
  if (!said) return { kind: 'empty', text: said };
  const tool = names.find(n => new RegExp(`(?:"name"\\s*:\\s*"|<tool_call>\\s*|<function=|<invoke name="|^\\s*\\[)${n}\\b`, 'm').test(said)); if (tool) return { kind: 'call', text: said, tool };
  if (/^\W*done\W*$/i.test(said)) return { kind: 'done', text: said };      // DONE behind other words may be a plan ("then I am DONE") or a no: it is asked like every sentence
  return { kind: /[?\uff1f][\s"')\]*_`]*$/.test(said) ? 'question' : 'words', text: said };
}

/** The saved versions of the host. What a tool changed is asked at the tool itself (around): what the person changes while something waits before it is the person's. */
function hostSaves(id) {
  const tool = linkFor(id), slow = linkFor(id, { limit: SAVE_MS }), did = new Map(), names = list => (list ?? []).filter(d => d && !d.path.endsWith('/')).map(d => d.path);
  return { ...slow, before: tool.before, after: async (key, call) => { if (!call) return names(await tool.after(key, key.startsWith('check-') ? 'check' : 'command')); const list = did.get(key) ?? []; did.delete(key); return list; },
    async around(key, path, next) {
      try { await (path === null ? tool.before(key) : tool.touch(path, false)); } catch (e) { throw new Error(`The files could not be saved before this step, so it was not run: ${e.message}`); }
      try { return await next(); } finally { did.set(key, names(await (path === null ? tool.after(key) : tool.touch(path, true).then(d => [d])).catch(() => []))); }      // the result of the tool counts: the next look finds the rest
    } };
}
/** Does a file tool leave the project? The text of an earlier try may be read, and a long output whose place the app has named in a result (strata-results.mjs). */
function leaves(exec, s) {
  const told = at => ['read', 'grep'].includes(exec.name) && exec.agent.session.log.some(e => e.type === 'tool/result' && e.data?.message?.content?.some(b => b.text?.split('\n').some(l => /(?:Whole [\w ]+|The end of the \w+|full output): /.test(l) && l.split(at).slice(1).some(rest => /^(?:$|\]|\.(?: |$)| and )/.test(rest)))));      // the whole place, never a folder above it
  if (!PLACES.has(exec.name)) return false; const a = exec.arguments ?? {}, from = resolve(s.cwd, String(a.path ?? '')), places = [a.file_path ?? a.path ?? '.', ...(exec.name === 'glob' ? [resolve(from, String(a.pattern ?? '').replace(/[^\\/]*[*?[{][\s\S]*$/, ''))] : [])];
  const id = idOf(s.cwd), own = exec.name === 'read' && s.versions && idOf(s.versions.changes); return !!farPath(exec, s.cwd) || (!!id && places.some(p => { const at = resolve(s.cwd, String(p)); return !insideFolder(at, id) && !(own && insideFolder(at, own)) && !told(String(p)); }));
}

/** What ends all programs of Node by their name ends the app too. Only the start of a command counts, not a text that names it. Words can be hidden from this; then two such ends set the goal aside (goal-chain.mjs). */
const AT_START = /(?:^|[;&|\n({=]|(?:\/c|-c|-command)\s)[^\S\n]*(?:(?:sudo|then|do|else|call|start-process|-filepath)\s+)*["']?/;
const ALL_NODE = new RegExp(AT_START.source + '(?:' + [
  /taskkill\b[^|;&\n]{0,200}?(?:\/im["',\s]{1,4}node(?:\.exe)?(?![\w-])|imagename\s+eq\s+node\b)/,
  /(?:Stop-Process|spps|kill)\b[^|;&\n]{0,200}?(?:-(?:Process)?N(?:ame)?\s+(?:@\()?["']?node(?![\w-])|\((?:Get-Process|gps|ps|pgrep|pidof)\s+(?:-\S+\s+){0,3}["']?node["']?(?:\s+-E\w+\s+\w+)?\s*\)(?!\[))/,
  /(?:Get-Process|gps|ps)\b[^|;&\n]{0,200}?\bnode(?![\w-])[^|;&\n]{0,200}\|\s*(?:(?:ForEach-Object|foreach|%)\s*\{\s*)?(?:Stop-Process|spps|kill\b|\$_\.Kill\()/,
  /(?:Get-Process|gps|ps)\s+(?:-Name\s+)?["']?node["']?\s*\)\.Kill\(/,
  /(?:pkill|killall)(?:\s+-\S+){0,5}\s+["']?node["']?\s*(?:$|[;&|\n>"')}]|\d>)/].map(r => r.source).join('|') + ')', 'i');
/** A command without the lines of its heredocs and here-strings: they are text for a file or a message, when no shell reads them. */
const withoutTexts = command => { let end = null; return command.split('\n').filter(l => { if (end) { if (!l.trimStart().startsWith(end)) return false; end = null; } const m = /@(["'])\s*$|(?<!<)<<-?\s*["']?([A-Za-z_]\w*)/.exec(l); if (m && !/(?<![.\w-])(?:(?:ba|z|da)?sh|pwsh|powershell|iex|Invoke-Expression)(?![\w-])/i.test(l)) end = m[2] ?? m[1] + '@'; return true; }).join('\n'); };

export function apply(ctx, { shell = true, settings = null } = {}) {
  /** Has the person switched this group of tools off since the start? A file that cannot be read: as it was at the start. */
  const isOff = group => { try { return !!settings && !!JSON.parse(readFileSync(settings, 'utf8')).off?.includes(group); } catch { return false; } }, canRun = () => shell && !isOff('shell');
  const goals = new Map(), notes = new Map(), dressed = new WeakSet();
  /** One fact for the host. It answers when the row is written; without an answer the goal must not go on. */
  const tell = (agent, what, data = null) => linkFor(agent.id, { limit: HOST_MS }).tell(what, data);
  const of = agent => agent && goals.get(agent.id), live = agent => { const g = ctx.goals.get(agent); return g?.phase === 'active' ? g : null; }, ref = g => ({ id: g.id, revision: g.revision });
  /** The goal is reached, or blocked: why = { code, message }. */
  const close = (agent, why = null) => { const g = live(agent); if (g) why ? ctx.goals.block(agent, ref(g), why) : ctx.goals.complete(agent, ref(g)); return null; };
  const warn = (what, e) => ctx.logger?.warn?.(`strata-goal: ${what}: ${e.message}`);
  const mine = agent => ctx.jobs.list(agent.id).filter(j => j.owner === agent.id), jobs = (agent, s) => mine(agent).filter(j => runs(j) && !s.waited.has(j.id));
  const wait = async (agent, s, ms, signal) => { const until = Date.now() + ms; let n = 0; for (const j of jobs(agent, s)) { const v = await ctx.jobs.wait(j.id, Math.max(1, until - Date.now()), agent.id, signal); if (runs(v)) s.waited.add(j.id); else n++; } return n; };
  /** What a background command writes is the goal's work, also while the goal rests: the saves hear of its start and end at that moment. s.jobs = its id -> what it wrote, null while it runs. */
  const jobMark = (s, id, on) => { if (on) { s.jobs.set(id, null); s.saves.before(id).catch(() => {}); } else if (s.jobs.get(id) === null) s.jobs.set(id, s.saves.after(id).catch(() => [])); };
  /** The goal takes in what its ended commands wrote. */
  const jobFiles = async s => { for (const [id, wrote] of s.jobs) if (wrote) { s.jobs.delete(id); s.changed = true; if ((await wrote).length) s.edits++; } };
  const stopJobs = async (agent, s, signal) => { for (const j of mine(agent)) if (runs(j)) { s.changed = true; try { ctx.jobs.kill(j.id, agent.id, 'the goal is checked'); await ctx.jobs.wait(j.id, 5000, agent.id, signal); } catch { /* it ended by itself */ } } await jobFiles(s); };
  /** May the app start this program in a chat that asks first? 'check' = by the right for it, in the closed box, which writes nothing. 'once' = a yes for this one start. The card comes only at the start of a session and when the goal is claimed. */
  async function right(agent, command, ask, signal) {
    const call = () => tell(agent, 'grant', { name: SHELL_NAME, args: { command }, app: true }), had = await call(); if (had === 'no') return null; if (had || !ask) return had;
    const said = await ctx.approval.request({ agent, toolName: SHELL_NAME, callId: 'check-' + randomUUID(), reason: command, displayReason: { en: command }, signal }); signal?.throwIfAborted();
    if (said === 'allowed-once') return await call() || 'once'; if (said === 'rejected') await tell(agent, 'grant', { no: command }); return null;
  }
  /** Every start of a check goes through here: what it writes is not the person's. A green one counts until something changes. */
  const runner = (agent, s, signal) => async function run(command, root, o = {}) {
    const here = root === s.cwd, own = command === s.check && here, id = 'check-' + randomUUID(); signal?.throwIfAborted(); if (!canRun()) { if (own) Object.assign(s, { last: NO_RUN, changed: false }); return NO_RUN; }
    if (own && o.claim && s.last?.state === 'passed' && !s.changed) return s.last;      // a red one is asked again: the person may have put it right
    const may = !s.manual ? 'open' : here ? await right(agent, command, own && (o.claim || o.first), signal) : null; if (!may) return NOT_ALLOWED;
    const box = may === 'check'; await tell(agent, 'gate', true); let r;
    try {
      if (here) await s.saves.before(id);
      r = await runCheck({ command, root, exec: harnessExec(ctx, ctx.sandboxPolicy.resolve({ session: agent.session, ...(box && { mode: 'read-only' }) })), before: own ? s.before : undefined, lastKey: s.last?.key, signal, ...((o.quick || may === 'once') && { repeat: false }), ...(o.ms && { limitMs: o.ms }) });
      signal?.throwIfAborted(); if (!box || r.cause !== 'sandbox') {
        if (own) Object.assign(s, { last: r, changed: false, box }); if (box && own && r.state === 'passed' && !s.fit) { s.fit = true; await tell(agent, 'grant', { fit: command }); }
        if (!own || !o.claim || !unsure(s) || (s.fit = await tell(agent, 'grant', { unsure: command }) === false)) return r;
      }
    } finally { if (here && !s.saves.plain) await s.saves.after(id).catch(() => {}); await tell(agent, 'gate', false).catch(() => {}); }
    if (r.cause === 'sandbox') { await tell(agent, 'grant', { unfit: command }); return run(command, root, o); }      // it cannot work in the closed box: from now on it asks each time
    // The box may be the reason, also when the output does not say so: once outside of it, with a card. The same failure there: the box tells the truth from now on.
    const real = await run(command, root, o); if (real.cause !== 'off') { s.fit = real.state === 'failed' && real.key === r.key; await tell(agent, 'grant', { [s.fit ? 'fit' : 'unfit']: command }); } return real;
  };
  /** The model starts its granted check: the same box, the answer in the form of the shell. */
  const inBox = (agent, s) => async (command, signal) => {
    const r = await runner(agent, s, signal)(command, s.cwd, { quick: true }); if (r.cause === 'off') throw new Error('This check cannot run without the person. Nothing is known about the files. Send the same call again: then the person is asked.');
    const stream = t => ({ text: t, truncated: false }); return { isError: false, content: [], value: { kind: 'foreground', cwd: s.cwd, exitCode: r.exit, signal: null, timedOut: r.cause === 'time-limit', aborted: false, timeoutMs: 300_000, stdout: stream(r.text || r.first), stderr: stream(''), sandbox: { mode: 'read-only', denied: false } } };
  };
  const look = (agent, s, signal, o = { quick: true }) => runner(agent, s, signal)(s.check, s.cwd, o);
  const gate = (agent, s, signal) => (s.saves.plain ? openPlainGate : openGate)({ saves: s.saves, ...s.versions, root: s.cwd, old: [...s.old, ...(s.start?.guard ? [s.start.guard] : [])], run: runner(agent, s, signal), goal: s.goal });
  const result = s => ({ ...(s.found && { found: s.found }), label: s.label ?? null, why: s.why ?? null, code: s.code ?? null, note: s.note ?? null, files: s.files ?? [...(s.saves.files ?? [])].slice(0, 50), fixed: s.fixed ?? [], still: s.still ?? [], progress: !!s.progress, worse: s.worse ?? null, stand: !!s.stand, level: s.last ? { state: s.last.state, tests: s.last.tests, first: s.last.first } : null, check: s.check ?? s.own ?? null, ms: s.last?.ms ?? null });
  /** The words of an end are on disk before the goal is closed. */
  async function done(agent, s, r, note) {
    if (!live(agent)) return null; Object.assign(s, { label: r.label, why: r.why, own: r.own, files: paths(r.files), fixed: r.fixed?.slice(0, 20), still: r.still?.slice(0, 20), code: null, note: String(note || '').slice(0, 4000) });
    await tell(agent, 'end', result(s)); return close(agent);
  }
  /** The end without `finish`, or with "stuck". A state that is not the goal is judged first: worse than before, or a part that is worth keeping? */
  async function end(agent, code, message, signal) {
    const s = of(agent); if (!live(agent)) return null; if (s.look) return over(agent, s, null, code); await stopJobs(agent, s, signal); if (s.check && s.changed) await look(agent, s, signal);
    const doors = gate(agent, s, signal), r = await doors.sum(s.check ? s.last : null, { full: ['steps-used', 'tokens-used'].includes(code) });
    if (!s.strict && TALK.has(code) && (r.files.length || turned(s)) && !r.worse && s.last?.state !== 'failed') { const c = await doors.claim(); if (c.ok) return done(agent, s, s.last?.state === 'passed' ? c : { ...c, label: 'look', why: `It stopped by itself. ${c.why}` }, message); }      // SPEC 4.2: talk never throws finished work away. With a green check it is judged like a call of finish
    Object.assign(s, { code, note: String(message || '').slice(0, 4000), why: null, label: null, progress: r.progress, stand: !!r.stand, files: paths(r.files), worse: r.worse?.no ?? null }); await tell(agent, 'end', result(s));
    return close(agent, { code, message: String(message || code).trim().slice(0, 400) || code });
  }
  /** The end of a look. What is in the files is the host's thing. */
  async function over(agent, s, found, code = 'none') {
    if (!s.saves.plain) await s.saves.save(-2).catch(e => warn('the files after a look could not be saved', e));      // what comes back of files with keys is said with this end
    Object.assign(s, { found, label: found && 'found', code: found ? null : code, files: [] }); await tell(agent, 'end', result(s)); return close(agent, found ? null : { code, message: code });
  }
  async function found(agent, s, args, signal) {
    s.open ??= openLook({ saves: { ...s.saves, restore: (_, { but }) => linkFor(agent.id, { limit: SAVE_MS }).tell('clear', { keep: but[0] ?? null }) }, base: s.versions.base, root: s.cwd, ...s.look });
    await stopJobs(agent, s, signal); const r = await s.open(args, { run: runner(agent, s, signal), tried: s.tried }); signal?.throwIfAborted(); if (!live(agent)) return null;
    if (r.again) return words(TEXT.found[r.again], r.data); return over(agent, s, r.goal ? { ...r, before: short(r.before) } : null, r.none);
  }
  const words = (t, data) => (typeof t === 'string' ? t : t(data));
  /** A text = refused, null = the goal has ended. `claimed` stands until there is an answer: cut in between, the gate runs again and no model is asked. */
  async function claim(agent, s, note, signal) {
    if (s.look) return TEXT.found.plain;
    s.claimed = String(note || 'done').slice(0, 1200); await tell(agent, 'claim', s.claimed);
    await wait(agent, s, OWN_JOB_MS, signal); await stopJobs(agent, s, signal);    // a check starts what it needs by itself
    const r = await gate(agent, s, signal).claim(); signal?.throwIfAborted(); if (!live(agent)) return null;
    if (r.no === 'idle' && s.tried) r.no = 'unseen'; const none = ['idle', 'unseen'].includes(r.no);      // a command may have written what is not saved
    if (s.strict && ((r.ok && r.label === 'look') || (none && s.emptied))) return end(agent, r.ok ? 'unproved' : 'idle', r.why ?? note, signal);      // the app found this goal: only what its test shows is kept
    if (r.ok) return done(agent, s, r, note); if (none && s.emptied) return done(agent, s, s.tried ? { label: 'look', why: 'Only commands ran. The app saw no changed file.' } : { label: 'answer', why: 'No file was changed.' }, note);
    if (r.end) return end(agent, 'check-cannot-run', r.data.first, signal);
    await tell(agent, 'claim', null); s.claimed = null; s.wrote = false;
    const d = r.data ?? {}, key = `${r.no} ${said(d)} ${d.tests?.fail ?? ''}`; s.same = key === s.key ? s.same + 1 : 1; s.key = key; s.refused++; if (none) s.emptied = true;
    if (s.same >= 3) return end(agent, 'same-failure', d.first ?? 'Nothing was done.', signal);
    const nothing = s.refused > 1 && s.did === s.didAt; s.didAt = s.did;
    return words(TEXT[r.no === 'left' ? 'leftover' : r.no], { ...d, was: s.before?.tests?.fail, same: s.same, nothing, last: !s.goal.person });
  }
  const steer = t => ({ id: randomUUID(), role: 'user', source: { kind: name, form: 'notice' }, content: text(t) });

  function dress(agent, looks) {      // once for each living agent; the names come from an error of the Harness that lists the real ones
    let known = TOOLS; try { agent.ctx.tools.restrict({ allow: ['-'] }); } catch (e) { known = /known global tools: (.*)$/.exec(e.message)?.[1].split(', ') ?? TOOLS; }
    agent.ctx.tools.restrict({ allow: TOOLS.filter(n => known.includes(n)) });
    agent.ctx.tools.register({ ...(looks ? FOUND : FINISH), output: { schema: { type: 'string' }, render: (_, t) => text(t) }, async execute(args, exec) {
      const a = exec.agent, s = of(a); if (!s || !live(a)) return TEXT.ended;
      if (!looks && !['done', 'stuck'].includes(args?.result)) return TEXT.word;
      if (args.result === 'stuck' && !s.edits && !s.pushed) { s.pushed = true; return TEXT.push; }
      let no = 'The goal has ended.';
      try { no = await (looks ? found(a, s, args, exec.signal) : args.result === 'stuck' ? end(a, 'stuck', args.note, exec.signal) : claim(a, s, args.note, exec.signal)); } catch (e) {
        if (exec.signal?.aborted) throw e; warn('the end of a goal could not be written', e); exec.concludeTurn(); return LATE;      // the next round asks the gate again, not the model
      }
      if (no) return no; exec.concludeTurn(); return 'The goal has ended.';
    } });
    dressed.add(agent);
  }
  const now = s => ({ now: s.changed && canRun() ? 'old' : s.last?.state, tests: s.last?.tests, exit: s.last?.exit, red: s.before?.state === 'failed', was: s.before?.tests?.fail, fail: s.last?.excerpt || s.last?.first });
  const card = s => s.look ? TEXT.look({ ...s.look, angle: s.angle, left: s.max - s.steps }) : TEXT.card({ ...s.card, check: s.check, all: s.all !== false, testable: canRun() && !s.manual, old: s.old.map(o => remains(o.command, s.cwd).rest).filter(Boolean), left: s.max - s.steps, later: s.later, built: s.built, moved: s.moved?.map(m => m.file), window: s.window, ...now(s) });
  /** Before the first request: the first check. Cut in the middle, it comes again. */
  async function begin(agent, s, signal) {
    // Measured once: after a crash the same questions would show the goal's own damage as "red from outside".
    const known = s.start && 'before' in s.start; if (s.start) { s.before = s.start.before ?? undefined; s.old = s.start.old.filter(c => c !== s.check).map(command => ({ command })); }      // a look may name one of them as the check of its find, and the person with new words
    if (s.look) { const of = ANGLES[kindOf((await s.saves.list(s.versions.base)).map(([p]) => p))]; s.angle = s.look.angle === 'words' ? 'words' : of[s.look.angle % of.length]; if (!known) { const c = testCommand(s.cwd) || await guardOf(s.saves, s.versions.base); if (c && !s.old.includes(c)) s.old.push(s.whole = c); } }
    const first = s.check ? short(await look(agent, s, signal, { quick: true, first: true })) : undefined;
    if (s.start && !known) { await tell(agent, 'start', { ...s.start, before: first ?? null }); s.before = first; }      // the person gave the goal another check
    if (!s.start) {
      const run = command => runner(agent, s, signal)(command, s.cwd, { quick: true, ...(command === s.whole && { ms: WHOLE_MS }) }), old = [], green = []; let guard;      // guard = all tests of the project, red already before a look: no other one may turn red
      for (const command of s.old) { const c = command !== s.check && remains(command, s.cwd).rest; if (!c) continue;      // red twice, and the goal has not begun: it broke from outside, unless files of it were removed. The host decides if it is repaired first; else it guards nothing here
        const r = s.known?.includes(command) ? { state: 'passed' } : await run(c); if (r.state === 'passed') old.push({ command }); else if (r.state === 'failed' && c === command && (await run(c)).state === 'failed') {
          if (await tell(agent, 'outside', { check: command, first: r.first }) === true) { s.code = 'outside'; close(agent, { code: s.code, message: `An earlier check fails now: ${command}`.slice(0, 400) }); return; }
          if (command === s.whole) guard = { command, before: short(r) };
        }
      }
      for (const command of s.aside ?? []) if (command !== s.check && (await run(command)).state === 'passed') green.push(command);
      const packs = s.saves.plain ? undefined : await s.saves.packages().catch(() => undefined);
      const kept = s.old.filter(c => (c === s.check ? first.state === 'passed' : old.some(o => o.command === c)));      // its own check too, when an earlier goal has it: it guards as soon as the person gives this goal another one
      await tell(agent, 'start', { before: first ?? null, old: kept, green, packs, guard }); Object.assign(s, { before: first, old, start: { packs, guard } });
    }
    s.goal = { command: s.check, all: s.all !== false, by: s.by, own: !!s.byModel, person: s.by === 'person', before: s.before, level: s.level, stand: s.stand, packs: s.start.packs, whose: s.whose, text: s.card.text, moved: s.moved, said: new Set() }; const route = currentRoute(agent); s.window = (await ctx.get?.('llm')?.resolveModelInfo(route?.provider, route?.model).catch(() => null))?.context?.contextWindow; s.begun = true;
  }

  ctx.on('agent/pre-step', async (step, next) => {
    const { agent, signal } = step, s = of(agent);
    if (!s) { const d = await next(), news = step.step === 1 && notes.get(agent?.id); if (!news || d.kind !== 'enter' || !d.messages.some(m => m.role === 'user' && m.source?.kind !== 'goal')) return d; notes.delete(agent.id); return { ...d, messages: [steer(TEXT.news(news)), ...d.messages] }; }
    if (!live(agent)) return { kind: 'reject' };      // a wake-up after the end
    while (await tell(agent, 'first').catch(() => false) === true) await delay(1000, null, { signal });      // the person's chat goes first: nothing is sent, nothing is used up
    const round = step.messages.find(m => m.source?.kind === 'goal' && m.source.round > 0);
    if (!s.begun) { await begin(agent, s, signal); if (!live(agent)) return { kind: 'reject' }; }
    if (s.claimed) { s.refusal = await claim(agent, s, s.claimed === 'done' ? '' : s.claimed, signal); if (!live(agent)) return { kind: 'reject' }; }
    const full = s.cuts >= 3 ? 'cut-replies' : s.steps >= s.max ? 'steps-used' : s.out >= outOf(s) || s.in >= IN ? 'tokens-used' : null;
    if (full) {
      if (s.check && s.changed) await look(agent, s, signal);
      if (s.last?.state === 'passed' || unsure(s)) await claim(agent, s, '', signal);
      if (live(agent)) await end(agent, full, s.last?.state === 'passed' ? '' : s.last?.first, signal); return { kind: 'reject' };
    }
    const d = await next(); if (d.kind !== 'enter') return d;
    if (s.lost) { s.lost = false; if (!round) return { ...d, messages: [...d.messages, steer(TEXT.again(card(s)))] }; s.told = false; s.again = true; }
    if (!round) return d;
    const back = s.back && TEXT.back({ ...s.back, ...now(s) }), t = !s.told ? [s.again ? TEXT.again(card(s)) : card(s), back, s.refusal].filter(Boolean).join('\n\n') : s.cut ? TEXT.cut : [back ?? TEXT.round({ first: s.last?.state === 'failed' && !s.changed && s.last.first }), s.refusal].filter(Boolean).join('\n\n');
    s.told = true; s.cut = s.again = false; s.back = s.refusal = null;
    return { ...d, messages: d.messages.map(m => (m.id === round.id ? { ...m, content: text(t) } : m)) };
  });
  // One reply may take a quarter of what the session has left: four long thoughts in a row used up a session without a step.
  // And a quarter of the window: at 32K a thought of 15,000 tokens filled it, the summary behind it lost the plan, and it was thought again. One less, because strata-context raises the exact number of a chat.
  ctx.on('agent/request', async ({ agent }, next) => { const c = await next(), s = of(agent); return s ? { ...c, maxTokens: Math.min(c.maxTokens ?? Infinity, s.window > 0 ? Math.max(4096, s.window >> 2) - 1 : Infinity, Math.max(8192, Math.ceil((outOf(s) - s.out) / 4))) } : c; });
  ctx.on('session/event', (session, event) => {
    const s = goals.get(session.id); if (!s) return; const d = event.data ?? {}; if (/^job\/(?:registered|settled)$/.test(event.type)) return jobMark(s, 'job-' + d.jobId, event.type === 'job/registered'); if (event.type === 'assistant/message' && !d.interrupted) s.steps++;      // a step is a reply that came: an outage or a stop uses nothing up
    if (event.type === 'compaction/end' && !d.error) { s.lost = true; s.size = 0; }
    const sum = event.type === 'compaction/summary', u = sum ? d.usage : ['assistant/message', 'assistant/attempt'].includes(event.type) ? d.usage ?? d.stream?.findLast?.(c => c.chunk?.type === 'usage')?.chunk.usage : null; if (!u) return;
    // Newly read: what came from the cache of the provider is not. A provider that says nothing about its cache (most local engines): only what is behind the request before.
    const all = u.inputTokens || 0; s.out += u.outputTokens || 0; s.in += (u.cacheWriteTokens || 0) + (u.cacheReadTokens === undefined && !sum && all >= s.size ? all - s.size : all); if (!sum) s.size = all;
  });
  ctx.on('agent/disposed', ({ agent }) => { const s = goals.get(agent.id); for (const id of s?.jobs.keys() ?? []) jobMark(s, id, false); goals.delete(agent.id); notes.delete(agent.id); boxed.delete(agent.id); });
  ctx.on('tools/pre-execute', (exec, next) => { const s = of(exec.agent), no = !s ? null : !live(exec.agent) ? TEXT.ended : leaves(exec, s) ? TEXT.outside : (s.look || s.by === 'look') && FILES.has(exec.name) && keyed(relative(s.cwd, resolve(s.cwd, String(exec.arguments?.file_path ?? ''))).replaceAll('\\', '/')) ? TEXT.keys(!!s.look) : SHELL.has(exec.name) && !canRun() ? NO_SHELL : SWITCH[exec.name] && isOff(SWITCH[exec.name]) ? NO_TOOL : SHELL.has(exec.name) && ALL_NODE.test(withoutTexts(String(exec.arguments?.command))) ? TEXT.everyNode : null; return no ? { kind: 'deny', reason: no } : next(); }, { prepend: true });
  // A chat that works in a folder with goals is heard as well: what it changes is the person's. It never waits for that.
  ctx.on('tools/execute', async (exec, next) => {
    const { agent } = exec, s = of(agent), path = FILES.has(exec.name) ? String(exec.arguments?.file_path ?? '') : null; if (!agent || !process.send || (path === null && !SHELL.has(exec.name)) || s?.saves.plain) return next(); const id = exec.callId ?? exec.id;
    if (s) return s.saves.around(id, path, next);
    const link = linkFor(agent.id, { limit: 5000 }); await (path === null ? link.before(id) : link.touch(path, false)).catch(() => {});
    try { return await next(); } finally { await (path === null ? link.after(id) : link.touch(path, true)).catch(() => {}); }
  });
  ctx.on('tools/post-execute', async (exec, result, next) => {
    const d = await next(), { agent, signal } = exec, s = of(agent); if (!s) return d;
    const shell = SHELL.has(exec.name), file = FILES.has(exec.name), id = exec.callId ?? exec.id, ok = !result.isError, at = file ? relative(s.cwd, resolve(s.cwd, String(exec.arguments?.file_path ?? ''))).replaceAll('\\', '/') : null;
    const wrote = shell || file ? await s.saves.after(id, { path: at || null, failed: file && !ok }) : [], moved = wrote.length > 0; if (wrote.includes('?')) s.guess = true; if (wrote.some(p => p !== '?')) { s.wrote = true; s.edits++; s.guesses = 0; }      // '?' = a command ran, the app cannot see what it did
    await jobFiles(s);
    if (d.kind !== 'accept' || exec.name === 'finish') return d;
    if (shell) s.tried++; s.work++; s.did++; s.idle = s.asked = 0; const add = []; if (moved) s.cuts = 0; if (moved || shell) s.changed = true;
    const acts = agent.session.log.findLast(e => e.type === 'assistant/message')?.data?.message?.content?.filter(b => b.type === 'tool-call' && (FILES.has(b.name) || SHELL.has(b.name))) ?? [], last = !acts.length || acts.at(-1).id === id;
    const own = shell && ok && norm(exec.arguments?.command) === norm(s.check), quick = !(s.last?.ms >= QUICK_MS);
    // This edit is done. Whatever happens to the check behind it, the model must not hear that the edit failed.
    if (s.check && quick && (own || (file && ok && s.changed && last && s.last?.state !== 'unknown'))) try {
      const r = await look(agent, s, signal, { quick: true, ms: 15_000 }); if (r.state === 'failed') add.push(TEXT.still({ ...r, was: s.before?.tests?.fail }), ...(unsure(s) ? [TEXT.boxed] : [])); if (turned(s)) add.push(TEXT.green);
    } catch (e) { warn('the check after an edit did not run', e); }
    const left = s.max - s.steps; if (left <= s.marks[0]) { while (left <= s.marks[0]) s.marks.shift(); add.push(TEXT.left(left)); }
    return add.length && !Object.hasOwn(d, 'value') ? { ...d, content: [...(d.content ?? result.content), ...text('\n' + add.join('\n'))] } : d;
  });
  ctx.on('agent/turn-stopping', async ({ agent, signal }) => {
    const s = of(agent); if (!s || !live(agent)) return;
    const last = agent.session.log.findLast(e => e.type === 'assistant/message')?.data, stop = stopKind(last, (agent.session.requestHeader?.()?.tools ?? []).map(t => t.name));
    if (stop.kind === 'cut') { s.cut = true; s.cuts++; return; }
    if (last?.message?.content?.some(b => b.type === 'tool-call')) return;
    if (['words', 'question'].includes(stop.kind) && jobs(agent, s).length && await wait(agent, s, JOB_MS, signal)) { await jobFiles(s); return void (live(agent) && agent.steer(steer(TEXT.job))); }   // it waits for its own command: neither a claim nor idle
    const worked = s.work, refused = s.refused, guess = s.guess, note = stop.kind === 'done' && s.words ? s.words : stop.text; s.work = 0; s.guess = false; let say; if (stop.kind === 'words') s.words = stop.text;      // the answer to a question stands before "DONE"
    if (s.check && s.changed && (!(s.last?.ms >= QUICK_MS) || (guess && s.guesses % 4 === 3))) await look(agent, s, signal, {});      // a slow check runs only for a claim, and at each fourth sentence behind commands that may have been repairs
    if (guess && s.last?.state === 'failed') { const key = `${said(s.last)} ${s.last.tests?.fail ?? ''}`; s.guesses = key === s.guessKey ? s.guesses + 1 : 1; s.guessKey = key; }
    const red = s.last?.state === 'failed' && s.goal.all && (!s.changed || s.wrote), did = s.edits || turned(s), first = { first: s.last?.first };      // a slow check that has not run since the last command says nothing about the files as they are
    if (stop.kind === 'empty') say = TEXT.empty;
    else if (s.look && (stop.kind !== 'call' || stop.tool === 'finish')) say = TEXT.found.plain;
    else if (stop.kind === 'call') say = stop.tool === 'finish' && !/\bstuck\b/.test(stop.text) ? await claim(agent, s, /"note"\s*:\s*"((?:\\.|[^"\\])*)"/.exec(stop.text)?.[1] ?? 'Finished.', signal) : TEXT.plain(stop);
    else if (stop.kind === 'done') say = await claim(agent, s, note, signal);
    else if (stop.kind === 'question' && ++s.asked >= 2 && !(did && !red)) return void await end(agent, 'question', stop.text.slice(-400), signal);
    else if (did && !red && s.asks >= 1 && !worked) say = await claim(agent, s, stop.text, signal);          // asked once, nothing more was done: the gate decides, and it says "Please look" when nothing checked it
    else if (red && s.wrote) say = await claim(agent, s, stop.text, signal);
    else if (red && !worked) say = `${TEXT.round(first)}\nYou have done nothing since. Make the next tool call.`;
    else if (red) {      // it read, or ran commands that may have been a look or a repair, and told of it: no claim. The same failure behind commands: all its lines at the fourth time, the end at the eighth
      if (s.guesses >= 8) return void await end(agent, 'same-failure', s.last.first, signal); say = guess && s.guesses === 4 ? TEXT.red({ ...s.last, was: s.before?.tests?.fail }) : TEXT.round(first);
    }
    else { s.asks++; say = stop.kind === 'question' && !s.edits ? TEXT.ask : TEXT.open; }
    if (!live(agent)) return;
    if (!worked && s.refused === refused && ++s.idle >= 3) return void await end(agent, 'idle', stop.text.slice(-400) || 'Three replies in a row without any work.', signal);
    agent.steer(steer(say));
  });
  ctx.on('agent/request-error', async ({ agent, failure }, next) => {
    const s = of(agent); if (!s || !live(agent) || failure?.code !== 'EMPTY_RESPONSE') return next();
    if (++s.idle >= 3) { s.idle = 0; return next(); }      // a server that sends nothing is no goal that stopped working: the turn breaks, and the app asks its small question before it goes on
    const before = agent.session.log.findLast(e => e.type === 'assistant/message' || e.data?.content?.[0]?.text === TEXT.empty);      // it stands there until a reply comes, also behind a break
    if (before?.type !== 'user/message') agent.session.append('user/message', steer(TEXT.empty), { surfaceOp: 'append' }); return { kind: 'retry' };
  });
  // The Harness lets the goal go after a cut reply. The next round is asked for here; the third cut ends the session (pre-step).
  ctx.on('agent/status', ({ agent, status }) => { const s = status === 'idle' && of(agent); if (s?.cut) queueMicrotask(() => { try { const g = live(agent); if (g && g.activation !== 'armed') ctx.goals.resume(agent, ref(g)); } catch (e) { warn('the goal could not go on behind a cut reply', e); } }); });

  ctx.commands.register({ definitionId: name, name, recordInput: false, description: 'Goal state for the Strata host', handler: async ({ agent, rawInput }) => {
    const input = String(rawInput ?? '').trim(), ok = x => ({ kind: 'success', text: JSON.stringify(x) });
    if (input.startsWith('note ')) { notes.set(agent.id, input.slice(5)); return ok({ ok: true }); }
    if (input.startsWith('set ')) {
      if (!process.send) return { kind: 'error', text: 'no channel to the host' };
      const { files = [], acted = false, ...c } = JSON.parse(input.slice(4)), v = ctx.goals.get(agent), max = c.max ?? 40, saves = c.versions ? hostSaves(agent.id) : plainSaves();
      if (saves.plain) { for (const path of files) await saves.after('before', { path }); if (acted) await saves.after('before', {}); }      // what the goal did in the sessions before this one is its work too
      const s = { old: [], ...c, max, saves, steps: c.calls ?? 0, out: 0, in: 0, size: 0, refused: 0, same: 0, idle: 0, asked: 0, asks: 0, cuts: 0, did: 0, tried: +acted, edits: files.length, wrote: files.length > 0, guess: false, guesses: 0, work: 0, changed: true, waited: new Set(), jobs: goals.get(agent.id)?.jobs ?? new Map(), told: !!v?.roundsStarted, marks: [Math.floor(max * .3), Math.floor(max * .1)] };
      if (!dressed.has(agent) && v?.phase !== 'complete') dress(agent, !!c.look); goals.set(agent.id, s); if (s.manual) boxed.set(agent.id, inBox(agent, s)); else boxed.delete(agent.id);
      return ok({ phase: v?.phase ?? null });      // at once: the first check runs in the first step, where no start limit counts
    }
    const s = goals.get(agent.id); return s ? ok(result(s)) : { kind: 'error', text: 'none' };
  } });
}
