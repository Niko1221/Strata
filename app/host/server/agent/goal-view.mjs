/**
 * What a person sees of the goals of a chat, made in one place from the rows on the disk: the goal bar, the answer to "/goal" and the line under
 * the reply of each goal say the same.
 * Every sentence is a line of say.mjs, so the page shows it in the person's language. Its words are in src/locales.
 */
import { quote } from './goal-texts.mjs';
import { line } from './say.mjs';

const WHY = { 'steps-used': 'All steps are used', 'tokens-used': 'The token limit of one session is used', 'same-failure': 'The same failure three times', idle: 'It stopped working', question: 'It asked something', ask: 'Nobody answered its question', no: 'You said no', stuck: 'It needs a person', 'cut-replies': 'Its replies were cut again and again', 'check-cannot-run': 'The check cannot run', unproved: 'Nothing proves it', loop: 'It went in circles', crash: 'The app ended suddenly twice during this goal', engine: 'This goal breaks the engine' };
const LABEL = { proved: 'proved', own: 'passed its own test', broke: 'nothing broke', look: 'please look', answer: 'answer only, no file was changed' };
/** Sentences of the app that may have words of somebody else behind a colon. */
const HEADS = new Set([...Object.values(WHY), 'Could not go on', 'Could not look at the project', 'The goal could not be started', 'The model did not answer', 'A reply was cut off or failed', 'A second look found',
  'Another program holds a file. Close it, then the goal goes on', 'You stopped it, but the end of the session was not confirmed', 'You paused it, but the end of the session was not confirmed']);
/** Behind these stand words of the app too: the saves or the bridge says why. Behind the others a model or a person speaks. */
const OURS = /^(?:Nothing proves it|This goal breaks|Could not go on|You (?:stopp|paus)ed it, )/;
/** With these ends the note is the last answer of the check, not words of the model. */
const CHECKED = ['same-failure', 'steps-used', 'tokens-used', 'cut-replies', 'check-cannot-run', 'unproved'], ANSWERED = new Set(CHECKED.map(c => WHY[c])), BEFORE = /^(?:The check could not run|The saved files alone do not pass the check|Still red, as before): /;
/** Such an answer is a sentence of the app, or a line of a program, which no pattern of the word lists may take apart ("expected 3 files"). */
const SENTENCE = /^(?:[A-Z]:|[^:])*\.(?: |$)|^A program that |^The check could not start: /, SELF = 'It stopped by itself. ', MET = [' A second look found nothing.', ', and a second look found nothing'];
export const NONE = 'No goal is running.', NOTHING = 'There is no goal to continue. Start one with /goal followed by what you want done.';

/** A reason as a line: the words of the app get their key, what a model or a program said stays as it is. */
export function reason(why) {
  const text = String(why ?? ''), answer = rest => (SENTENCE.test(rest) ? reason(rest) : rest); if (text.startsWith(SELF)) return line(SELF + '{0}', reason(text.slice(SELF.length))); const met = MET.find(m => text.endsWith(m)); if (met) return line('{0}' + met, reason(text.slice(0, -met.length)));
  const before = BEFORE.exec(text)?.[0]; if (before) return line(before + '{0}', answer(text.slice(before.length)));
  const at = text.indexOf(': '), head = text.slice(0, at), rest = text.slice(at + 2); return HEADS.has(head) ? line('{0}: {1}', line(head), OURS.test(head) ? reason(rest) : ANSWERED.has(head) ? answer(rest) : rest) : line(text);
}
/** What the model said at the end of a goal. */
export const spoken = g => (CHECKED.includes(g.end) ? '' : g.note ?? '');

/** r: what the plugin said (`result` in the row), or what runGoal returned (then `phase` says whether it was reached). kept: work of it stays as a version. */
export function endOf(r, kept = false) {
  if (r.phase ? r.phase === 'complete' : r.label) return { state: r.label === 'answer' ? 'answered' : 'reached', why: r.why };
  const said = quote(r.why || r.note); return { state: kept ? 'kept' : 'parked', why: `${WHY[r.code] ?? r.code}${said ? `: ${said}` : ''}` };
}

/**
 * Which goals are taken back? run.at is the version whose files lie in the folder, and each goal knows the version `under` it: what is not on that way down is not in the folder.
 * The number alone does not tell it: after 1, 2, 3 and a going back to 1 the next goal is 4, and 2 and 3 are not in it. A damaged row lost its `under`: the next lower number.
 */
export function placed(goals, at) {
  const by = new Map(goals.filter(g => g.n).map(g => [g.n, g])), on = new Set(); for (let g; (g = by.get(at)) && !on.has(g); at = g.under ?? Math.max(...[...by.keys()].filter(n => n < g.n))) on.add(g);
  const all = goals.map(g => ({ ...g, gone: !!g.n && !on.has(g) })); return all.map(g => (g.state === 'reached' && !g.gone ? { ...g, ...second(g, all) } : g));
}
/** What a second look says about a goal that was reached. A find that is not repaired, or whose repair was taken back: the person has to know, so the goal is at most "please look". */
function second(g, all) {
  const find = all.findLast(x => x.of && x.of === g.id && x.look == null && x.endedAt && x.end !== 'asked' && (x.state !== 'reached' || x.gone))?.text ?? (g.met === true ? null : g.met);
  return find ? { label: 'look', why: `A second look found: ${quote(find, 300)}` } : g.met && g.why ? { why: g.why + MET[+!g.why.endsWith('.')] } : {};
}
/** Not reached, and its work is not in the files, or only a part of it. */
export const missed = g => ['parked', 'kept'].includes(g.state) && !g.gone && g.end !== 'asked';
/**
 * One word for each goal. "reached" is the only one that the page draws with a check mark: a check of the app stands behind it.
 */
export function wordOf(g, state) {
  if (g.state === 'dropped') return 'cleared'; if (g.gone) return 'taken back'; if (g.state === 'parked' || g.state === 'kept') return ['stuck', 'question', 'ask'].includes(g.end) && g.by !== 'look' ? 'needs you' : 'not reached';
  if (g.state === 'reached' || g.state === 'answered') return ['proved', 'own', 'broke'].includes(g.label) ? 'reached' : 'please look';
  return { working: 'works', paused: 'paused' }[state] ?? 'waits';
}
/** The app wrote a file with keys back while it was at work on its own. Nobody can tell if the person had saved it meanwhile. */
const keysLine = names => line('Changed while the app was at work on its own: {0}. The text from before is back. If you saved it in these minutes, save it once more.', names.slice(0, 5).join(', ') + (names.length > 5 ? ` … (+${names.length - 5})` : ''));
export const withKeys = (said, names) => line('{0} {1}', said, keysLine(names));
/** The end of a goal in one line. */
export function ending(g) {
  if (g.keys?.length) return withKeys(ending({ ...g, keys: null }), g.keys);
  if (g.unsaved) return line('{0} No version of it is saved: {1}', ending({ ...g, unsaved: null }), reason(quote(g.unsaved))); const about = quote(g.text, 160); if (g.gone) return line('Goal {0} taken back: {1}', g.seq, about);
  if (g.state === 'parked') return line('Goal {0} not reached: {1} ({2})', g.seq, about, reason(g.why)); if (g.state === 'kept') return line('Goal {0} not reached, kept so far: {1} ({2})', g.seq, about, reason(g.why));
  if (g.state === 'reached' && wordOf(g) === 'please look') return line('Goal {0}, please look: {1} ({2})', g.seq, about, reason(quote(g.why, 400)));
  return line(g.state === 'answered' ? 'Goal {0} answered: {1} ({2}: {3})' : 'Goal {0} reached: {1} ({2}: {3})', g.seq, about, line(LABEL[g.label] ?? String(g.label)), reason(quote(g.why, 400)));
}

/** The ends of the last list as numbers: { proved: 2, look: 1, 'not reached': 1 }. A goal that was reached counts under its label. */
const endsOf = rows => rows.reduce((all, r) => { const k = ['reached', 'please look'].includes(r.word) ? r.label : r.word; return { ...all, [k]: (all[k] ?? 0) + 1 }; }, {});
const RANK = ['taken back', 'reached', 'please look', 'not reached', 'needs you'], PHASE = { works: 'active', waits: 'blocked', paused: 'paused', reached: 'complete', 'please look': 'complete', 'taken back': 'complete', looks: 'active', checks: 'active', rests: 'complete' };
/**
 * The run as the page draws it. While something is open: the goal that works or waits now. After that: the last list, by its worst end, so that a goal that
 * was not reached is never hidden behind one that was. `can`: the buttons that do something now (no pencil while a look, a find or a repair works: it would put the words of the app into the next goal of the person). `open`: how many goals
 * are not over. `id`: the run, its list, its goal (sameGoal). `past`: the ended goals (small rows), g: the open one.
 */
export function viewOf(run, { state, why, since = run.since, g: now, past, most, steps, looks = false, asks = [] }) {
  const look = !!now?.look, g = look ? null : now, mine = now ?? run.list[0];      // a look for the next goal is no goal of the list
  const open = !!now || run.list.length > 0 || !!run.more || (!!run.seek && state === 'waiting'), ahead = run.list.filter(x => !x.goal), seq = run.seq - look, total = seq + ahead.length, upon = look && now.of ? past.find(p => p.id === now.of) : null;      // a goal that waits behind a repair has its number already
  const rows = placed([...past, ...(g ? [g] : [])], run.at).map(x => ({ seq: x.seq, by: x.by, text: x.text, word: wordOf(x, state), since: x.endedAt ?? run.since, state: x.state, end: x.end, label: x.label, why: x.why, steps: x.steps, part: x.part, n: x.n, aside: x.aside ?? null, gone: x.gone }));
  // A goal that was asked for once more goes on in a later one: that one counts.
  const over = rows.slice(0, past.length).filter(r => r.seq >= (run.listFrom ?? 0) && r.end !== 'asked'), last = open ? null : (over.some(r => r.by !== 'look') ? over.filter(r => r.by !== 'look') : over).reduce((a, b) => (a && RANK.indexOf(b.word) < RANK.indexOf(a.word) ? a : b), null), hurt = !open && run.hurt;
  const rests = !open && !hurt && state === 'resting' && !['needs you', 'not reached'].includes(last?.word);      // what needs the person goes first
  const word = open ? (look && state === 'working' ? (upon ? 'checks' : 'looks') : wordOf({}, state)) : rests ? 'rests' : hurt || !last ? 'needs you' : last.word, about = hurt || open || rests ? why : last?.why ?? why, phase = open || !hurt ? PHASE[word] ?? 'blocked' : 'paused';
  return {
    id: `${run.id}.${run.listFrom ?? 0}.${g?.seq ?? (run.list[0]?.goal ? run.list[0].seq : seq + 1)}`, objective: g?.whole ?? upon?.text ?? run.list[0]?.text ?? last?.text ?? past.findLast(p => p.by !== 'look')?.text ?? '', phase, round: now?.partSteps ?? 0, maxRounds: steps, ...(g && total > 1 ? { step: { index: g.seq, total, text: g.whole } } : {}),
    word, ...(upon && { of: upon.seq }), since: open || hurt || rests || !last ? since : last.since, ...(about ? { why: about, said: [reason(about)] } : {}), can: { pause: open && state !== 'paused', resume: open && state === 'paused', edit: !!mine && !['look', 'repair'].includes(mine.by), ...(looks && !open && !hurt && { seek: state === 'resting' ? 'Look again' : 'Keep improving' }) }, open: +(!!now || !!run.more) + run.list.length,
    run: { id: run.id, state, why, since: run.since, seek: run.seek ?? null, again: run.again !== false, part: g?.part ?? null, at: run.at ?? null, unsaved: run.unsaved ?? null, left: run.left ?? null, maybe: (run.maybe ?? []).slice(0, 20), more: Math.max(0, (run.maybe?.length ?? 0) - 20), stay: (run.kept ?? []).flatMap(k => (k.path && k.why !== 'yours' ? [k.path] : k.more ? Array(k.more).fill('') : [])), trials: (run.kept ?? []).filter(k => k.trial).map(k => k.path), keys: run.keys ?? [], packs: !!run.packs, ends: endsOf(over), rows, asks: asks.map(({ id, seq, key, right, text, detail, at }) => ({ id, seq, call: !!key, right: right ?? null, text, detail: detail ?? '', at })), rights: run.rights ? { edits: !!run.rights.edits, checks: run.rights.checks.map(c => c.command) } : null, next: run.list.slice(0, most).map(x => ({ seq: x.goal ? x.seq : seq + 1 + ahead.indexOf(x), text: quote(x.text, 160), word: 'waits' })) },
  };
}
/** The card on the task board while the bar asks for the person: the goal and why. Null: it does not. */
export const cardOf = v => (['needs you', 'not reached'].includes(v?.word) ? { at: v.since, said: [line('{0}: {1}', quote(v.objective, 160), v.said?.[0] ?? '')] } : null);
/** New words are for one goal, Pause and Remove for its list. */
export const sameGoal = (id, now, whole) => id === now || (!whole && id.slice(0, id.lastIndexOf('.')) === now.slice(0, now.lastIndexOf('.')));
const NAME = { waits: 'Waiting', works: 'Working', paused: 'Paused', looks: 'Looking for the next improvement', rests: 'Resting' };
/** The answer to "/goal": the words of the bar, then how the last goals ended. */
export function statusOf(v, past, g) {
  if (g?.look != null) g = null; const name = v.word === 'checks' ? line('Checks goal {0} once more', v.of) : line(NAME[v.word]), head = !v.can.pause && !v.can.resume && v.word !== 'rests' ? (v.phase === 'paused' ? v.said[0] : null) : v.why ? line('{0}: {1}', name, v.said[0]) : name;
  const at = g && (g.part > 1 ? line('Goal {0}: {1}. Step {2} of {3}, part {4}', g.seq, quote(g.text), v.round, v.maxRounds, g.part) : line('Goal {0}: {1}. Step {2} of {3}', g.seq, quote(g.text), v.round, v.maxRounds)), ends = past.slice(-8).map(ending);
  const { left, at: stands, packs, maybe, more, stay, trials, keys } = v.run, five = (files, more = 0) => files.slice(0, 5).join(', ') + (files.length + more > 5 ? ` … (+${files.length + more - 5})` : ''), names = Number.isInteger(stands) && left && line('Not saved, so nothing can bring them back: {0}', five(left.files.map(f => f.path), left.more)), first = [head, at].filter(Boolean);
  const said = [...first, ...ends, ...(maybe?.length ? [line('These files went back too. If you saved one of them while a goal worked, your text is still kept: {0}', five(maybe, more))] : []), ...(stay?.length ? [line('These files could not go back: {0}.', five(stay))] : []), ...(trials?.length ? [line('Your text stands in these files on top of something that the app had only tried out. Look through them: {0}.', five(trials))] : []), ...(keys?.length ? [keysLine(keys)] : []), ...(packs ? [line('The list of packages went back. The installed packages may not fit: install them again.')] : []), ...(names ? [names] : [])]; return said.length ? { text: [first.map(l => l.text).join('. '), ...said.slice(first.length).map(l => l.text)].filter(Boolean).join('\n'), said } : { text: v.why ?? NONE, said: v.said ?? [line(NONE)] };
}
