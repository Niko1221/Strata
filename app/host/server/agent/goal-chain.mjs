/**
 * The loop over goals: one run per chat and folder, one goal at a time in the whole app. Each pass reads the run, does one thing, writes the rows.
 * It never decides what is true: a check does (plugins/strata-goal.mjs). What broke (crash, outage, cut, pause) is the same session again.
 * Every change is on the disk before it counts here (`save`), and every pass sets the next look: a run is done, paused with a reason, or looked at again.
 */
import { randomUUID } from 'node:crypto';
import { existsSync, realpathSync, statfsSync } from 'node:fs';
import { isAbsolute, join, relative } from 'node:path';
import { isTestSide, planCommand } from './check-runner.mjs';
import { earlier } from './goal-gate.mjs';
import { changedSince, given as basisOf } from './goal-given.mjs';
import { counted, looked, REST as RESTS, restsFor, STEPS as LOOK_STEPS, WOKEN } from './goal-look.mjs';
import { callKey, callText, EDITS, mayEdit, pinOf, plainCheck, stateOf, stricter } from './goal-rights.mjs';
import { openRows } from './goal-rows.mjs';
import { quote, TEXT } from './goal-texts.mjs';
import { line } from './say.mjs';
import { MAX_IMAGES } from '../chat-uploads.mjs';
import { cardOf, ending, endOf, missed, NONE, NOTHING, placed, spoken, statusOf, viewOf, withKeys, wordOf } from './goal-view.mjs';
import { answerLines, commandOf, eight, parseGoals, picturesGo, refuse, reread, tryChecks } from './goal-words.mjs';

export const STEPS = 40, PARTS = 10, NO_MODEL = 'No model is loaded. Load one in Models';      // the reason of `ready` that only the person can end
const AGAIN_STEPS = 22, FRESH = 60_000, LOOK = 15_000, MOST = 300_000, LIVE = ['working', 'waiting'], SPENT = ['steps-used', 'tokens-used', 'same-failure'], SHOWN = 200;      // steps of a second look; next look at a hindered run; longest pause; rows in a view
const ANSWER = 16_000, ENDS = 2, FAILS = 2, POISON = 2, LIMITS = 18, EMPTY = 3, REST = 20;      // the longest answer to a question; sudden ends of the app in one goal; breaks beside an engine that answers; such goals in a row; refusals for the amount in a row (an hour) before one new session; empty replies in a row before a new session, and such sessions before the goal is set aside; goals between two rests of the Harness
const OFF = 'Goals are turned off in Settings, Tools. Turn them on, then type /goal resume', OFF_NOW = 'Goals are turned off. You can turn them back on in Settings, Tools.', NO_RUN = '"Run commands" is turned off in Settings, Tools.';
const NARROW = 'Goals change files, so nothing starts in Read only. Choose Ask first or Auto for this chat, then type /goal resume', REFUSED = 'Goals change files, so nothing starts in Read only. Choose Ask first or Auto for this chat, then type /goal again.';
const ANEW = { limits: 0, empties: 0, stuck: 0 };      // the person or a new start of the app may have mended the server
const WELL = { breaks: 0, ends: 0, fails: 0, poison: 0, waitUntil: 0 }, RESTED = { going: false, back: null, claimed: null, result: null };      // a run after work, a goal between two sessions
const WAITS = ['ask', 'question', 'stuck'], CLOSED = 'That question is no longer open.', STILL = 'The goal has not stopped yet. Try again in a moment.', TAKEN = 'Another chat works in this folder, or has worked in it since.', WENT = 'You went to another version', AFTER = 'You wanted it to stop after that goal';      // ends that wait for a word of the person
export const inside = (a, b) => { const r = relative(a, b); return !r || (!r.startsWith('..') && !isAbsolute(r)); };
const near = (a, b) => inside(a, b) || inside(b, a);
const SEEKS = 'When the list is done, the app looks for the next improvement until you stop it.', HOUR = 3_600_000;
const FIRST = 'Your chat goes first', AGAIN = '/goal resume goes on from the files as they are now', harm = e => /^(?:DISK|DAMAGED|FOLDER|CLOSED|IN_USE|NO_VERSION|NEWER)$/.test(e.code), lost = e => /^(?:DAMAGED|NO_VERSION)$/.test(e.code);      // the saves of a folder fail; what stood in them is lost
const soft = e => /^(?:DISK|IN_USE|BUSY|OPEN|CLOSED|ENOSPC|EBUSY|EPERM|EACCES)$/.test(e.code) || [5, 6, 10, 13].includes(e.errcode & 255);      // the disk or another program: it goes away
const GONE = 'The project folder is not there', passes = (e, run) => soft(e) || !existsSync(run.folder);      // so does a drive that is not plugged in

/**
 * runGoal ({ run, goal, max, card, old, onStep, onCall }) => { end: ended|stopped|broken, ... } (goal-turn.mjs)
 * points(o) makes the saved versions (goal-points.mjs): a reached goal is a version, and what a goal that is not reached left in the files goes back. Without them, or
 *             in a folder that cannot be saved, the files stay as they are and a half work pauses the run.  without: a Set of 'second' (one try only), 'proof' (nothing runs in side folders), 'look' (a list that is done is done), 'again' (no second look at a goal that was reached).
 * run.seek      'look' or 'better': behind the list the app looks for the next goal by itself (goal-look.mjs). A look is a goal row with `look` = its angle: it becomes the goal that it found, or goes.
 * run.again     false: the person wants no second look. run.more = the goal of the person that waits for one, or is in one. Such a look is a look with `of`; what it found is a goal with `of`.
 * begin(run) the saved start of the run, before the row of a goal is made, so that `from` is on disk with it.
 * ready(run) why this run has to wait, or null.  busy(chat, folder) why no run may start here (an unfinished goal of the old kind), or null. Without a folder: in this chat.
 * off(group) has the person switched this group of tools off?  closed(path) may no tool open this path?  dead(chat) is this chat deleted for good?
 * settings(chat, known) => { dir, opts }: folder, mode, model and thinking of the chat as they are now (chat-now.mjs), `known` = what its open run knew last. Asked before each pass.
 * holdWords(chat): the person stopped, paused or removed the goals: the words that wait behind them are not sent (holdQueue of the bridge).
 * keepWords(chat, queue): these words waited behind goals when the app ended (keepQueue of the bridge).
 * patience  so long a card waits for the person. After one that nobody answered: a tenth of it, until the person does something.  lookMs: so long may a second look take.
 * onCheck(on) a check of a chat that asks first begins or has ended: it is code of the project, and it may not answer its own cards.
 * goOn() may the list go on by itself after a start of the app?
 * ahead(run) asked between goals and before each step of one: 'wait' = a chat of the person needs the model, 'stop' = it needs a new Harness, so the session ends and goes on behind it.
 * rest() between two goals, after every 20: the Harness ends for a moment and what ended goals left on the disk goes. False = somebody works in it: asked again before the next goal.
 * ask(run) one tiny question to the model of the run: true = it answers. Asked before each attempt after a break, so that an outage never costs a whole request.
 */
export function createGoalChain({ root, runGoal, points: make = null, without = new Set(), begin: first = null, stopGoal = async () => {}, leaveGoal = async () => {}, off = () => false, closed: shut = () => false, dead = () => false, ready = () => null, settings = (chat, known) => ({ dir: null, opts: known }), goOn = () => true, ahead = () => null, rest: pauseHarness = async () => true, ask = null, busy = () => null, modes = ['bypass', 'manual'], clean = t => t, onCheck = () => {}, patience = 600_000, lookMs = 360_000, tell = () => {}, holdWords = () => {}, keepWords = () => {}, announce = () => {}, now = Date.now, log = () => {}, point }) {
  const rows = openRows(root, { point, log }), runs = new Map(), open = new Map(), past = new Map(), cleared = new Map();      // chat -> run; run id -> its goal in work; run id -> what a view needs of its ended goals; chat -> its cleared run, for its news and its versions
  const ticked = new Map(), away = new Set(), behind = new Set(), moving = new Set(), owed = new Set(), dirty = r => !!r.op || !!r.tidy;      // chat -> the rights ticked on its start card, with the words they are for; deleted chats whose rows are still there; paused runs whose row does not say so yet; runs whose files a click moves: nothing of them begins; cleared runs whose files still go back. leaving: the app ends, and nothing begins any more
  const points = make?.({ root, rows, now, log, closed: shut, works: folder => [...runs.values()].some(r => r.folder === folder && left(r) && LIVE.includes(r.state)) }), saved = run => !!points && Number.isInteger(run.base);
  /** What an older run could not bring back until now stays as it is: it would go over the work that begins here. */
  const begin = async run => { const none = { op: null, tidy: false, held: null }; for (const r of rows.runs(false).filter(r => dirty(r) && r.id !== run.id && near(r.folder, run.folder)).map(itself)) { rows.putRun({ ...r, ...none }); Object.assign(r, none); } return first ? first(run) : points?.start(run); };
  const looks = !!points && !without.has('look'), looking = run => open.get(run.id)?.look != null, theirs = run => !!left({ ...run, more: null, goal: open.get(run.id)?.by === 'look' ? null : run.goal });      // the app may look; it does; is there an open goal that is not of the app?
  // working: the run in work. halted: the run whose session was told to stop by us. begun: goals since the last rest. polite: the run whose goal lets a chat go first. ours: the word "stop" that comes back now is our own.
  // parking: the run whose goal is being set aside with a question. reaching: the run whose work is being saved as a version. night: the wait for which the computer is kept awake, { asked, since, ms }.
  let tidy = null, leaving = false, working = null, halted = null, closed = false, timer = null, fault = null, begun = 0, polite = null, ours = false, parking = null, reaching = null, night = {};
  /** What a look tries out lies in the files of the person, as long as its row is open. When its session does not go on (a pause, another mode, the app ends or began again, the model is away), that goes back before anything else; then the look begins anew, but not one that broke. */
  const stale = run => { const g = open.get(run.id); return g?.look != null && !run.op && (!!g.anew || run.state === 'paused' || run.opts?.mode !== 'bypass'); }, due = run => stale(run) || (!moving.has(run) && (!!run.op || (!leaving && LIVE.includes(run.state))));      // going back needs no model and waits for nothing but a held file or a full disk
  const waits = run => (stale(run) && !run.failed ? 0 : Math.max(0, run.waitUntil - now())), soon = run => { if (stale(run)) { run.waitUntil = 0; wake(); } };
  const quiet = (what, fn) => { try { return fn(); } catch (e) { log(`goals · ${what}: ${e.message}`); } }, oops = e => log(`goals · ${e.message}`), asksOf = run => rows.asks(run.id).filter(a => a.state === 'open'), filesOf = g => [...new Set([...(g.all_files ?? []), ...g.files])];
  /** A pause of the person stays. */
  const unlessPaused = (run, state, why) => (run.state === 'paused' ? {} : to(run, state, why)), leave = (run, g) => leaveGoal(run, g).catch(oops), worked = async run => saved(run) && !gone(run) && (await points.touched(run)).length > 0;
  /** A run that gave way (giveWay) has no bar any more: another goal has it. */
  const told = run => { if (run.gave) return; quiet('tell', () => tell(run)); if ((run.endedAt && !run.freed) || (run.state === 'paused' && left(run) && /^You (?!wanted)/.test(run.why) && !(run.why === WENT && moving.has(run)))) quiet('words', () => holdWords(run.chat)); }, front = chat => { const run = runs.get(chat); return run && !run.gave ? run : null; };
  const gone = run => closed || runs.get(run.chat) !== run;      // nothing of it is written any more
  const to = (run, state, why = null) => (run.state === state && run.why === why ? {} : { state, why, since: state === 'waiting' && run.state === state ? run.since : now() });      // another reason is the same wait
  const small = g => ({ id: g.id, seq: g.seq, by: g.by ?? 'person', state: g.state, end: g.end ?? null, label: g.label ?? null, why: g.why ?? null, steps: g.steps, part: g.part, n: g.n ?? null, under: g.under, aside: g.aside ?? null, opened: !!g.opened, check: g.check ?? null, unsaved: g.unsaved ?? null, text: quote(g.text, 160), requestId: g.requestId ?? null, seen: !!g.seen, endedAt: g.endedAt ?? null, pictures: g.pictures, of: g.of, met: g.met, keys: g.keys, heard: g.heard });
  // Not reached: the goal goes on in a new session, because it made progress and used up its steps (goesOn), or has one more try from the files as they were (tryAgain).
  const spent = r => r.phase !== 'complete' && !r.label && SPENT.includes(r.code), goesOn = (g, r) => spent(r) && !!r.progress && g.part < PARTS && g.by !== 'look';
  const tryAgain = (run, g, r) => spent(r) && saved(run) && !!r.files?.length && g.tries.length < 2 && g.by !== 'look' && !without.has('second');
  /**
   * The second look goes once through the words of a goal of the person that was reached, before the rest of the list. lookAgain = the row of the look that is due.
   * dueOf = what the end of goal g means for it.
   */
  const mends = run => !!points && !without.has('again') && run.again !== false && run.opts?.mode === 'bypass' && !off('shell') && saved(run);
  const lookAgain = run => { const p = run.more && mends(run) && endsOf(run).find(x => x.id === run.more); return p && p.state === 'reached' && !p.gone ? { text: p.text, by: 'look', look: 'words', of: p.id } : null; };
  const dueOf = (run, g) => (mends(run) && (g.by ?? 'person') === 'person' ? { more: g.state === 'reached' && filesOf(g).some(f => !isTestSide(f)) ? g.id : null } : {});
  /** met: true = every sentence is met; words = a find that went before it was repaired. The end of a find that was tried stands in its own row (placed in goal-view.mjs). */
  const judged = (run, id, met) => { const g = rows.goal(id), p = past.get(run.id).find(x => x.id === id); if (g) rows.putGoal({ ...g, met }); if (p) p.met = met; };
  /** It broke off twice, or its time is over: the list goes on. Without a list nothing has to wait for the model. */
  const dropLook = (run, g, change) => quit(run, g, { ...change, more: null }), behindIt = (run, why) => (run.list.length || stillRed(run) ? pause5(run, why) : { breaks: 0, waitUntil: 0 });
  /** The open goals of the person behind the one in work, with their numbers. Only what fits into a card. */
  const later = run => { let n = run.seq; return run.list.flatMap(x => { const seq = x.goal ? x.seq : ++n; return (x.by ?? 'person') === 'person' ? [{ n: seq, text: x.text.slice(0, 2001) }] : []; }); };
  /** It repeated itself, or got only empty replies, behind work: a new session asks the gate first, once in each part. Finished work is not thrown away for it. */
  const unasked = g => g.looped !== g.part && (g.files.length > 0 || !!g.acted), circled = (g, r) => r.code === 'loop' && !r.label && unasked(g);
  const askGate = (run, g, back, change, more) => save(run, change, g, { ...RESTED, looped: g.part, state: 'claimed', claimed: 'done', back, lastCall: null, used: g.used + 1, ...more });
  /** The person wanted a stop behind the goal run.after, and that one is over: it does not wait behind a repair. */
  const enough = run => !!run.after && !run.list.some(p => p.goal === run.after);
  /** The ended goals of a run, also of one that was removed, each with `gone`. As long as the trials of a look lie in the files, nobody says that it found nothing. */
  const pastOf = run => { const g = open.get(run.id); return (past.get(run.id) ?? rows.goals(run.id)).map(p => (g?.look != null && p.id === g.of ? { ...p, met: null } : p)); }, endsOf = run => placed([...pastOf(run), open.get(run.id) ?? []].flat(), run.at).filter(p => p.endedAt), stands = run => endsOf(run).some(p => p.seq >= (run.listFrom ?? 0) && ['reached', 'kept'].includes(p.state) && !p.gone);
  /** The words of a goal, with what the person answered to its question. */
  const wordsFor = id => { const g = rows.goal(id); return [g?.text, g?.told].filter(Boolean); }, lookSteps = g => (g.of ? AGAIN_STEPS : LOOK_STEPS);
  /** What the person wrote about this list, without the commands of its checks. */
  const wordsOf = run => [...rows.goals(run.id).filter(x => x.seq >= (run.listFrom ?? 0)), ...run.list].filter(x => (x.by ?? 'person') === 'person').map(x => (x.check ? x.text.replaceAll(x.check, '') : x.text)).concat(run.rules).join('\n');
  const movedSince = (run, g) => changedSince({ root: run.folder, goal: g, words: () => wordsOf(run), goals: () => placed(rows.goals(run.id), run.at), saves: saved(run) ? points.of(run.folder) : null, from: run.startVersion, since: run.listFrom, began: run.began });
  /** Does the work stay although the goal was not reached? */
  const stays = (run, g, r) => saved(run) && g.by !== 'look' && !r.label && ((r.code === 'stuck' && !!r.files?.length && !r.worse) || Number.isInteger(g.n));
  /** Our own stop of a session. The bridge tells every stop at once, also this one: one that comes at any other moment is the person's, also while ours is under way. */
  const cut = (run, g) => { halted = run; ours = true; try { return stopGoal(run, g); } finally { ours = false; } }, halt = (run, g) => void cut(run, g).catch(oops);
  /** The disk first, then the memory: when the write fails, the same step comes again. */
  /** A goal that the app began by itself has it in its row, a look in that of the run. */
  const keysBack = (run, names) => { const g = open.get(run.id), all = x => ({ keys: [...new Set([...(x.keys ?? []), ...names])] }); quiet('keys', () => { if (g?.by === 'look' && g.look == null) save(run, {}, g, all(g)); else save(run, all(run)); void points.of(run.folder).keys(names).catch(oops); }); };
  function save(run, change, g = null, more = null) {
    if (gone(run)) return; rows.tx(() => { rows.putRun({ ...run, ...change }); if (g) rows.putGoal({ ...g, ...more }); });
    Object.assign(run, change); if (g) { Object.assign(g, more); if (g.endedAt) past.get(run.id).push(small(g)); } told(run);
  }
  /** A stop holds in every case: what the disk does not take now is written by the next passes. */
  function hold(run, change, g = null, more = null) { try { save(run, change, g, more); } catch (e) { oops(e); Object.assign(run, change); if (g) Object.assign(g, more); behind.add(run); told(run); wake(LOOK); } }
  /** Work on the files, behind what goes back already. The next step waits for it. */
  const afterwards = work => { const before = tidy; return tidy = (async () => { await before; try { await work(); } catch (e) { oops(e); } })(); };
  const sweep = () => away.forEach(chat => [...owed].some(r => r.chat === chat) || quiet('drop', () => chain.drop(chat)));
  const load = () => { for (const r of rows.runs(false)) if (dead(r.chat)) away.add(r.chat); rows.runs(false).filter(r => (!r.endedAt || r.freed) && !away.has(r.chat)).forEach(run => quiet('start', () => {
    const all = rows.goals(run.id), g = all.find(x => x.id === run.goal); for (const x of all) if (x.look != null && x !== g) rows.dropGoal(x.id);      // a look was over, only its row still stood there
    runs.set(run.chat, run); past.set(run.id, all.filter(x => x.endedAt).map(small));
    const off = !goOn() && LIVE.includes(run.state) ? to(run, 'paused', 'The app was closed') : {}; if (!g) return hold(run, { ...off, goal: null });
    open.set(run.id, g); if (g.look != null) g.anew = true; if (!g.going) return off.state && hold(run, off);
    const far = g.steps > (g.stepsAt ?? 0);      // it worked at this moment. An end before the first reply, or while the run waits, says nothing about the goal; a normal closing is no accident
    hold(run, { ...off, clean: false, ends: (run.ends ?? 0) + (far && !run.clean) }, g, { ...((far || !g.back) && { back: run.clean ? 'The app was closed' : 'The app ended suddenly' }), stepsAt: g.steps, ...ANEW });
  }));
    rows.runs(false).filter(r => !runs.has(r.chat) && !away.has(r.chat)).forEach(r => cleared.set(r.chat, { ...r, news: null }));      // the goals were removed: their versions can still be reached, and the words that waited behind them are still shown
    for (const r of rows.runs(false)) { if (away.has(r.chat) && !r.endedAt) r.tidy = tries(r, rows.goal(r.goal)); if (points && dirty(r) && runs.get(r.chat)?.id !== r.id) owed.add(itself(r)); } if (owed.size) void afterwards(pay); sweep(); };      // the app ended while such a run went back to a version, or before a deleted chat gave back what a look tried
  /** What the app began by itself goes back when the run ends here, but not a repair that is just being saved as reached. */
  const tries = (run, g) => g?.by === 'look' && saved(run) && run.base === g.on && reaching !== run && run.op?.do !== 'reach';
  const itself = r => [runs, cleared].map(x => x.get(r?.chat)).find(x => x?.id === r?.id) ?? r;
  /** Does a later run work in the folder of this one, or stand on its own versions? */
  const followed = run => { const all = rows.runs(false); return all.slice(all.findIndex(r => r.id === run.id) + 1).some(r => near(run.folder, r.folder) && (!r.endedAt || Number.isInteger(r.base))); };
  /** A held file, a full disk or a drive that is away: again with the next pass. */
  const pay = async () => { for (const r of owed) try { if (dirty(r) && !existsSync(r.folder)) throw new Error(GONE); let x = { ok: !closed }; while (x.ok && dirty(r)) x = await points.carry(r); if (dirty(r)) r.held = x.locked ?? []; else owed.delete(r); } catch (e) { const why = trouble(e, r); if (r.broke !== why) oops(e); r.held = null; r.broke = why; if (!(dead(r.chat) ? soft(e) : passes(e, r))) owed.delete(r); } sweep(); };
  const wake = (ms = 0) => { if (!closed) { clearTimeout(timer); timer = setTimeout(() => void tick(), ms); timer.unref?.(); } };
  const back = () => chain.waiting().forEach(x => quiet('words', () => keepWords(x.chat, x.queue)));
  /** The rows could not be opened (another window, a scanner): asked again, then the runs go on. */
  const again = () => { if (closed || !rows.failed) return; if (quiet('retry', () => rows.retry())) { load(); back(); wake(); } else { timer = setTimeout(again, 60_000); timer.unref?.(); } };
  const over = (run, freed = false) => rows.putRun({ ...run, endedAt: now(), freed }), forget = run => { if (runs.get(run.chat) === run) runs.delete(run.chat); open.delete(run.id); past.delete(run.id); };
  const stillRed = r => points && r.red && !r.last, left = r => r.goal || r.list.length || r.edit || stillRed(r) || r.more, goes = r => left(r) || (r.seek && ['waiting', 'resting'].includes(r.state));      // left: also what next() could not write yet
  /** What else comes when a goal is over: new words that it did not hear any more, or once in a run the check of the whole list that is still red. On the list at once, so that a pause, another mode and Clear reach it. */
  function next(run) {
    if (run.edit) save(run, { edit: null, list: [run.edit, ...run.list] });
    else if (!run.list.length && stillRed(run)) save(run, { last: true, list: [{ text: `Make this check pass: ${run.red}`, check: run.red, all: true, by: 'check', given: rows.goals(run.id).findLast(g => g.check === run.red)?.given }] });
  }
  const heldBy = files => `Another program holds a file. Close it, then the goal goes on: ${files.map(f => quote(f, 80)).join(', ')}`;
  /** What the person reads of a run. */
  const shown = run => (run.held ? { state: LIVE.includes(run.state) ? 'waiting' : run.state, why: heldBy(run.held) } : run.state === 'working' && polite === run ? { state: 'waiting', why: FIRST, since: null } : run.state === 'working' && working && working.chat !== run.chat ? { state: 'waiting', why: 'The goal of another chat is in work', since: null } : run.after && run.state === 'working' ? { state: 'working', why: 'It stops after this goal' } : run);

  const allowed = opts => { if (!modes.includes(opts?.mode)) throw new Error(REFUSED); };
  /** The chat as it is now. What a run that is over was made with says nothing. */
  const asNow = chat => { const run = runs.get(chat); return settings(chat, run && left(run) ? run.opts : null); };
  /** The end of the rights of a run, and of each yes that was not used yet (`term`). */
  const lapsed = run => ({ rights: null, term: (run.term ?? 0) + 1 }), counts = (run, a) => a.state === 'yes' && a.term === (run.term ?? 0), realOf = dir => { try { return realpathSync.native(dir); } catch { return null; } };
  /** A stricter mode ends the rights of the run, in the same write. */
  const turned = (run, opts) => ({ opts, ...(stricter(opts.mode, run.opts?.mode) && lapsed(run)) });
  /** Has the chat the folder of the run now? Another one ends the rights for good. */
  const atHome = (run, dir) => { const at = realOf(dir); if (at && at !== run.folder && (run.rights || rows.asks(run.id).some(a => counts(run, a)))) hold(run, lapsed(run)); return at === run.folder; };
  const refresh = run => { const { dir, opts } = settings(run.chat, run.opts); atHome(run, dir); if (opts && JSON.stringify(opts) !== JSON.stringify(run.opts)) save(run, turned(run, opts)); };

  // Ask first (goal-rights.mjs). rights: { edits, checks: [{ command, pin }], no: [commands the person refused] }. They stand in the row before they are used, and every call is asked anew.
  const both = (a, b) => (a && b ? { edits: a.edits || b.edits, checks: [...a.checks.filter(c => !b.checks.some(d => d.command === c.command)), ...b.checks], no: (a.no ?? []).filter(c => !b.checks.some(d => d.command === c)) } : b ?? a), pinned = (folder, command) => ({ command, pin: pinOf(folder, command) });
  /** The check that a shell call starts, when it is one of the person. A check that a model wrote gets no right. */
  const checkIn = (run, g, name, args) => { const c = plainCheck(run.folder, name, args); return c && ((c === g.check && !g.byModel) || run.checks.some(x => x.command === c && x.by === 'person')) ? c : null; };
  /** What a yes was given for, beside the words of the call: the file, or the files of a check. A check that nobody can hold on to is never the same again. */
  const standAt = (run, file, check) => (file ? stateOf(run.folder, file) : check ? pinOf(run.folder, check) ?? randomUUID() : null), standOf = (run, g, { name, args }) => standAt(run, EDITS.has(name) && args?.file_path, checkIn(run, g, name, args));
  /** The right that the card of this call offers. */
  const offers = (run, g, { name, args }) => (EDITS.has(name) ? (mayEdit(run.folder, args?.file_path) ? 'edits' : null) : can(run, g, checkIn(run, g, name, args)) ? 'check' : null), can = (run, g, c) => !!c && !boxless(run, g, c) && pinOf(run.folder, c) !== null;
  /** Checks that the closed box is no place for: seen in this list, or (unsure) red there in this goal and never green, so nobody knows. */
  const boxless = (run, g, c) => !!run.unfit?.includes(c) || (!!c && g.unsure === c);
  /** Why a card comes although the person said yes before. */
  const noteOf = (run, g, { name, args = {} }) => { const c = checkIn(run, g, name, args), pin = c ? pinOf(run.folder, c) : undefined, key = callKey(run.folder, name, args), last = rows.asks(run.id).findLast(a => a.goal === g.id && a.key === key); return boxless(run, g, c) ? 'This check may have to change files, and in the closed box it can change none. So it asks.' : run.rights?.checks.some(x => x.command === c && x.pin !== pin) || (last?.state === 'over' && pin !== null) ? 'What you allowed is not the same any more: the file behind it has changed.' : null; };
  /** May this call go without a card? Only while the chat asks first and still has the folder of the run. A late yes is written as used when the tool starts (`use`), before it does anything. */
  function granted(run, g, { name, args = {}, app, use = app }) {
    if (!atHome(run, asNow(run.chat).dir) || run.opts?.mode !== 'manual' || !LIVE.includes(run.state)) return null;
    const r = run.rights, command = plainCheck(run.folder, name, args), c = command && r?.checks.find(x => x.command === command);
    if (r?.edits && EDITS.has(name) && mayEdit(run.folder, args.file_path)) return 'edits'; if (c?.pin && c.pin === pinOf(run.folder, command) && !boxless(run, g, command)) return 'check';
    const key = callKey(run.folder, name, args), a = rows.asks(run.id).find(x => counts(run, x) && x.key === key && [g.id, g.again].includes(x.goal));
    if (a) { const same = a.stand === standOf(run, g, { name, args }); if (use || !same) rows.putAsk({ ...a, state: same ? 'used' : 'over' }); if (same) return 'once'; }
    return app && r?.no?.includes(command) ? 'no' : null;
  }
  /** A question that waits for the person, in a row before the goal is set aside. */
  function askLater(run, g, { name, args, text }) {
    parking = run; const key = name ? callKey(run.folder, name, args) : null, old = asksOf(run).find(a => a.goal === g.id && a.key === key), show = t => clean(String(t ?? '')).slice(0, 20_000);
    const a = { id: old?.id ?? randomUUID(), run: run.id, goal: g.id, seq: g.seq, key, at: now(), state: 'open', text: show(name ? callText(name, args) : text), ...(name && { file: EDITS.has(name) ? args.file_path : null, stand: standOf(run, g, { name, args }), right: offers(run, g, { name, args }), command: checkIn(run, g, name, args), detail: show(EDITS.has(name) ? args.content ?? `${args.old_string}\n->\n${args.new_string}` : plainCheck(run.folder, name, args) ? '' : JSON.stringify(args)) }) }; rows.putAsk(a); return a;
  }
  /** Nobody answered: the goal is set aside with its question. When only the answer of its check is missing (it was claimed), its work stays. */
  async function park(run, g, a) { const stays = !!g.claimed;
    await leave(run, g); const work = await worked(run); if (gone(run)) return;
    await end(run, g, { ...unlessPaused(run, 'working'), ...WELL, away: true }, { ...RESTED, state: stays || (work && Number.isInteger(g.n)) ? 'kept' : 'parked', end: 'ask', why: endOf({ code: 'ask', why: a.text }).why, files: filesOf(g) }, work && (stays ? 'reach' : 'takeBack'));
  }
  /** A check that its model wrote belongs to that try: it gets no right and is not taken for one of the person. */
  const checkOf = g => (g.byTry ? null : g.check ?? null);
  /** Goals whose question has its yes go back into the list, before the ones that have not begun, as a new try. One of which a part is saved keeps its version: it goes on as a new goal. */
  function startAgain(run, asks, once) {
    const goals = [], list = [];
    for (const a of asks) {
      const g = rows.goal(a.goal); if (!g?.endedAt || !WAITS.includes(g.end) || goals.some(x => x.id === g.id)) continue;
      const told = [g.told, a.answer && TEXT.told({ call: a.text, words: a.answer })].filter(Boolean).join('\n\n'), before = TEXT.answered({ call: a.text, words: a.answer, once, path: g.aside && points ? points.path(g) : null }), x = { text: g.text, check: checkOf(g), all: g.all, by: g.by, before, ...(told && { told }), given: g.given, ...(g.pictures && { pictures: g.pictures }) };
      if (Number.isInteger(g.n)) { goals.push({ ...g, end: 'asked' }); list.push({ ...x, again: g.id }); }
      else { goals.push({ ...g, state: 'listed', endedAt: null, end: null, label: null, why: null, result: null, claimed: null, tries: [...g.tries.slice(0, -1), { ...g.tries.at(-1), end: g.end, endedAt: g.endedAt }, { startedAt: now() }], part: 1, partSteps: 0, start: null, level: null, stand: false, files: [], all_files: [], used: g.used + 1 }); list.push({ ...x, goal: g.id, seq: g.seq }); }
    }
    return { goals, change: { list: [...list, ...run.list], listFrom: Math.min(run.listFrom ?? 0, ...list.map(x => x.seq ?? Infinity)), ...(list.length && ['done', 'resting'].includes(run.state) ? to(run, 'working') : {}) } };
  }
  const store = (run, change, goals, more) => {
    rows.tx(() => { more(); for (const g of goals) rows.putGoal(g); rows.putRun({ ...run, ...change }); }); Object.assign(run, change);
    past.set(run.id, past.get(run.id).flatMap(p => { const g = goals.find(x => x.id === p.id); return !g ? [p] : g.endedAt ? [small(g)] : []; })); told(run); wake();
  };
  /** The person answers a question that waited. A yes is for one equal call; `goals`: the right, and it answers all questions that it covers. When the script behind a check is another one by now, it is no right. text: the answer in words. */
  function answerAsk(run, { id, yes, goals: all, text }) {
    const waits = asksOf(run), ended = a => !!rows.goal(a.goal)?.endedAt, a = waits.find(x => x.id === id), words = String(text ?? '').trim(); if (!a) throw new Error(CLOSED); if (words.length > ANSWER) throw new Error(`The answer has ${words.length} characters, ${ANSWER} fit. Put the long part into a file of the project and name that file.`); if (!ended(a)) throw new Error(STILL);      // another program holds a file of it: it cannot start again yet
    if (yes !== true) { const g = rows.goal(a.goal); return store(run, { away: false }, [{ ...g, end: 'no', why: endOf({ code: 'no', why: a.text }).why }], () => rows.putAsk({ ...a, state: 'no' })); }
    const { dir, opts } = settings(run.chat, run.opts), no = run.freed ? TAKEN : (a.key && elsewhere(run, dir)[0]?.text) || busy(run.chat, run.folder); allowed(opts); if (no) throw new Error(no); if (!a.key && !words) throw new Error('Write an answer first.');
    const to_ = turned(run, opts), right = all === true && opts.mode === 'manual' && (a.right !== 'check' || a.stand === pinOf(run.folder, a.command)) ? a.right : null, list = right ? waits.filter(x => x.right === right && x.command === a.command && ended(x)) : [a], done = list.map(x => ({ ...x, state: right || !x.key ? 'used' : 'yes', term: to_.term ?? run.term ?? 0, ...(words && !x.key && { answer: words }) }));
    const { change, goals } = startAgain(run, done, !right); store(run, { ...change, ...to_, away: false, gave: false, ...(right && { rights: both(to_.rights === null ? null : run.rights, right === 'edits' ? { edits: true, checks: [] } : { edits: false, checks: [pinned(run.folder, a.command)] }) }) }, goals, () => done.forEach(x => rows.putAsk(x)));
  }
  /** An open run stays in its folder. When the chat has another one now, the answer names both. */
  const elsewhere = (run, dir) => { const at = realOf(dir); return at && at !== run.folder ? [line('These goals work in {0}. The folder of this chat is {1} now.', run.folder, at)] : []; }, moved = (run, dir) => (left(run) ? elsewhere(run, dir) : []);
  /** Goals for this chat. The person's words are never cut and never dropped. `text`: as typed, or read already ({ goals, rules, check }). */
  function add(chat, text, { dir, opts, images = [], files, rights = null, seek, again, also = () => {} }) {      // rights: { edits, check }, seek: 'stop', 'look' or 'better', again: a second look or not: as the person chose on the card. also: goes into the same write
    if (rows.failed) throw new Error(rows.failed); allowed(opts); if (seek && seek !== 'stop') seeks(opts); if (!existsSync(dir ?? '')) throw new Error('The project folder is not there.');
    const folder = realpathSync.native(dir), words = tryChecks(typeof text === 'string' ? parseGoals(text) : text, c => ({ ...planCommand(c, { root: folder }), ...(off('shell') && { error: NO_RUN, fixable: false }) })), old = runs.get(chat), first = !old || !!old.endedAt || old.folder !== folder, rules = eight([...(first ? [] : old.rules), ...words.rules]);
    if (files) words.goals = words.goals.map(g => ({ ...g, text: `${g.text}\n\n${files}` }));      // each goal has a session of its own
    const no = refuse({ ...words, rules }) ?? busy(chat, folder); if (no) throw new Error(no);
    const last = old ?? cleared.get(chat), before = !first && !!left(old), was = old?.state, kept = !!old?.rules.length, others = [...runs.values()].filter(r => r.chat !== chat && near(folder, r.folder));
    if (old && first && (left(old) || (!old.endedAt && !old.gave && asksOf(old).length))) { const l = line('This chat still has goals in {0}. The folder of this chat is {1} now. Finish or clear them first, or choose their folder again.', old.folder, folder); throw Object.assign(new Error(l.text), { said: [l] }); }
    if (others.some(left)) throw new Error('Another chat already works in this folder. Clear its goals first.');
    sweep(); if (away.size && rows.runs().some(r => away.has(r.chat) && near(folder, r.folder))) throw new Error('A deleted chat still holds this folder, because its goals could not be removed from the disk yet. Try again in a minute.');
    const run = first ? { id: randomUUID().slice(0, 8), chat, folder, list: [], checks: [], rules: [], goal: null, seq: 0, news: chain.news(chat)?.text.split('\n') ?? [], queue: last?.queue ?? [], ends: 0, startedAt: now(), endedAt: null } : old;
    const given = opts.mode === 'manual' && (rights?.edits || rights?.check) ? { edits: rights.edits === true, checks: rights.check === true ? [...new Set(words.goals.map(g => g.check ?? words.check).filter(Boolean))].map(c => pinned(folder, c)) : [] } : null;
    const ends = !before || stricter(opts.mode, run.opts?.mode), pictures = images.map(() => randomUUID()), stand = new Map(), basis = c => stand.get(c) ?? stand.set(c, basisOf(folder, c)).get(c), change = { ...(ends && lapsed(run)), ...(given && { rights: both(ends ? null : run.rights ?? null, given) }), away: false, ...(!before && { unfit: [], fit: [], kept: run.kept?.filter(k => !k.trial), keys: [] }), list: [...run.list, ...words.goals.map(g => ({ text: g.text, check: (g.check ?? words.check) || null, all: !!g.check, given: g.given ?? basis(g.check ?? words.check), ...(g.told && { told: g.told }), ...(images.length && { pictures }) }))], rules, opts, state: 'working', why: null, since: now(), waitUntil: 0, breaks: 0, hurt: false, gave: false, ...(seek && looks && { seek: seek === 'stop' ? null : seek }), ...((!before || again !== undefined) && { again: again !== false }), ...((!before || words.check) && { last: false }), ...(!before && { listFrom: run.seq + 1, began: null, packs: false, red: null }) };      // listFrom: the first number of this list. last: the check above these goals may get its extra goal too
    rows.tx(() => { also(); others.forEach(r => over(r, true)); if (first && old) { over(old); rows.dropPictures(old.id); } if (first && last?.queue?.length) rows.putRun({ ...rows.run(last.id), queue: [] }); rows.putRun({ ...run, ...change }); rows.putPictures(run.id, pictures, images); }); if (first && last) last.queue = []; others.forEach(r => Object.assign(r, { endedAt: now(), freed: true })); if (first && old) forget(old);      // nothing is left to do there: the folder is free. The other chat keeps its results until it gets a new goal
    Object.assign(run, change); runs.set(chat, run); if (first) past.set(run.id, []); told(run); if (working === run && looking(run) && !open.get(run.id).of) halt(run, open.get(run.id)); wake(); return answerLines({ ...words, rules: [...new Set([...words.rules, ...rules])] }, { again: before && was === 'paused', kept: !before && !first && kept, before, seek: run.seek && SEEKS, n: run.seq - looking(run) + run.list.filter(x => !x.goal).length, wait: shown(run) !== run, pictures: images.length });
  }
  const seeks = opts => { if (opts?.mode !== 'bypass') throw new Error(RESTS.auto); };
  const opened = (run, p) => { p.opened = true; rows.putGoal({ ...rows.goal(p.id), opened: true }); };
  /** "Keep improving", "Look again", /goal continue: what the app finds comes behind the list. */
  function improve(chat) {
    const run = need(chat), { opts } = settings(chat, run.opts), no = run.freed ? TAKEN : busy(chat, run.folder); if (no) throw new Error(no); seeks(opts); if (run.why === RESTS.unopened) opened(run, past.get(run.id).at(-1));
    chain.resume(chat, opts, { seek: run.seek ?? 'look', gave: false, ...(run.state === 'resting' ? WOKEN : { looks: 0, missed: 0 }) });
  }
  function hinder(run) {
    try {
      const why = ready(run) ?? ((run.gave || ahead(run)) && FIRST); if (why) return why; if (!existsSync(run.folder)) return GONE;
      return [root, run.folder].some(d => { const f = statfsSync(d); return f.bavail * f.bsize < 1e9; }) ? 'The disk is almost full' : null;
    } catch (e) { return `Could not look at the project: ${quote(e.message)}`; }
  }
  /** One pass of one run. Called by the timer, by the end of a reply of this chat, and right after the pass before it. */
  async function tick(chat = null) {
    if (chat) for (const r of runs.values()) if ((r.chat === chat || r.why === FIRST) && !r.breaks && r.waitUntil - now() <= LOOK) r.waitUntil = 0;      // it waited for this reply. A pause behind a break stays
    if (closed || rows.failed) return; for (const r of behind) try { save(r, {}, open.get(r.id)); behind.delete(r); } catch { /* the next pass */ }
    if (off('goals')) for (const r of runs.values()) if (LIVE.includes(r.state) && (left(r) || r.seek)) void pause(r.chat, OFF).catch(oops);
    if (owed.size) { void afterwards(pay); wake(LOOK); } if (working) { if (behind.size) wake(LOOK); return beside(); } let run = null; const t = now();
    try {
      for (const r of [...runs.values()].filter(x => due(x) || (!moving.has(x) && (x.state === 'resting' && saved(x) && !x.endedAt && !x.gave && !off('goals') && Math.abs(t - Math.max(x.since, x.scanned ?? 0)) >= HOUR))).sort((a, b) => (a.ran ?? 0) - (b.ran ?? 0))) {
        if (waits(r) && r.waitUntil <= t + MOST) continue;      // later than the longest pause: the clock was set back
        run = r; if (r.op || stale(r) || r.state === 'resting') break; refresh(r); const why = left(r) || r.seek ? hinder(r) : null, change = to(r, why || r.breaks ? 'waiting' : 'working', why ?? (r.breaks ? r.broke : null)); r.waitUntil = why ? t + LOOK : 0; if (change.state) save(r, change); if (!why) { for (const x of runs.values()) if (x !== r && looking(x)) open.get(x.id).anew = true; break; } run = null; if (looking(r)) open.get(r.id).anew = true;
      }
      if (run) { working = run; beside(); for (const r of runs.values()) if (shown(r) !== r) told(r); await step(run); run.failed = null; }
    } catch (e) {
      if (run) failed(run, e); else log(`goals · ${e.stack}`);
    } finally { working = halted = fault = polite = parking = reaching = null; }
    const next = Math.min(...[...runs.values()].filter(due).map(waits)); if (next < Infinity || behind.size || owed.size) wake(Math.min(next, behind.size || owed.size ? LOOK : MOST));
  }
  function failed(run, e) {
    const why = trouble(e, run), wait = passes(e, run); if (run.failed !== why) log(`goals · ${e.stack}`); run.failed = why; if (harm(e)) points?.again(run.folder); const x = { ...(LIVE.includes(run.state) ? to(run, wait ? 'waiting' : 'paused', why) : {}), ...(lost(e) && { misfit: true }), waitUntil: now() + (wait ? LOOK : MOST) };
    if (!gone(run)) try { save(run, x); } catch { Object.assign(run, x); }
  }
  /** The files of a run go back, or the small step behind that failed. */
  async function goBack(run) {
    const g = open.get(run.id); if (g && !run.op && run.goal !== g.id) return took(run, { ok: true }); if (!existsSync(run.folder)) throw new Error(GONE); if (run.op) return took(run, await points.carry(run));
    return run.ends >= ENDS || run.fails >= FAILS ? poison(run, g) : quit(run, g, g.broke ? { more: null } : {});
  }
  /** The goal of another chat may work for hours: the files of the other runs go back beside it, and before it begins. */
  function beside() {
    const owes = r => r !== working && !gone(r) && (stale(r) || (!!r.op && !moving.has(r))), all = [...runs.values()].filter(owes); if (all.length) wake(LOOK);
    for (const r of all) if (!waits(r)) void afterwards(async () => { if (owes(r)) try { await goBack(r); r.failed = null; } catch (e) { failed(r, e); } });
  }
  async function step(run) {
    await tidy; if (gone(run) || !(due(run) || run.state === 'resting')) return;
    const owes = !run.goal && [...owed, ...[...runs.values()].filter(r => r !== run && dirty(r) && r.held)].find(r => near(r.folder, run.folder) && existsSync(r.folder)); if (owes) return save(run, { ...unlessPaused(run, 'waiting', owes.held ? heldBy(owes.held) : owes.broke), waitUntil: now() + LOOK });      // else the first saved version of these goals would have what goes back. A folder that is gone inside this one holds up nothing
    if (run.state === 'resting') { const woke = await points.changed(run); return run.state === 'resting' && save(run, { scanned: now(), ...(woke && { ...to(run, 'working'), ...WOKEN }) }); }      // once an hour: did the person change files?
    let g = open.get(run.id), sure = false; const held = () => gone(run) || !LIVE.includes(run.state);
    if (run.op || stale(run) || (g && run.goal !== g.id)) return goBack(run);
    if (saved(run) && !await points.fits(run)) return held() || save(run, { ...to(run, 'paused', 'The saved versions of this folder do not fit these goals. /goal resume goes on from the files as they are now'), misfit: true });
    if (run.edit && g) { const files = saved(run) ? await points.touched(run) : g.files; if (held()) return; save(run, { edit: null }, g, changed(g, run.edit, files)); }
    if (g?.by === 'look' && (run.base !== g.on || run.clicked || run.opts?.mode !== 'bypass' || (g.look != null && !g.of && run.list.length))) return quit(run, g);      // he went to another version, chose another mode, or has a goal of his own
    if (g && (run.ends >= ENDS || run.fails >= FAILS)) return poison(run, g);
    if (!g) next(run);      // when the disk did not take it at the end of the goal before
    if (!g && enough(run)) return save(run, { after: false, seek: null, more: null, ...(left({ ...run, more: null }) && to(run, 'paused', AFTER)) });      // said while the end of that goal was being saved
    if (left(run) && !modes.includes(run.opts?.mode)) return save(run, to(run, 'paused', NARROW));      // the person changed it while a goal worked
    if (run.breaks && ask) { try { sure = await ask(run) === true; } catch { /* no answer */ } if (held()) return; if (!sure) return g?.of && g.broke && g.look != null ? dropLook(run, g, behindIt(run, run.why)) : save(run, pause5(run, run.why ?? 'The model does not answer')); }
    if (!g) {
      const mend = run.list[0]?.by === 'repair', more = mend ? null : lookAgain(run); if (run.more && !more && !mend) save(run, { more: null });      // a repair goes first: the look asks the earlier checks too
      const seek = run.seek && looks, end = run.list.length || more ? null : !seek ? to(run, 'done') : (w => w && to(run, 'resting', w))(off('shell') ? NO_RUN : restsFor(run, endsOf(run))); if (end) return save(run, { ...end, rights: null });
      if (++begun > REST && await pauseHarness()) begun = 1; if (held()) return; await begin(run); if (held()) return; if (!run.list.length && !more && !saved(run)) return save(run, to(run, 'resting', RESTS.unsaved)); const [x = { text: 'Look for the next improvement', by: 'look', look: run.angle ?? 0 }, ...list] = more ? [more, ...run.list] : run.list, had = x.goal && rows.goal(x.goal);
      g = had ? { ...had, text: x.text, check: x.check, all: x.all, pictures: x.pictures, state: 'working', from: run.base ?? null, under: run.at, given: x.given ?? had.given, ...(x.told && { told: x.told }), ...(x.before && { before: x.before }) } : { id: randomUUID().slice(0, 8), run: run.id, seq: run.seq + 1, n: null, text: x.text, by: x.by ?? 'person', byModel: !!x.byModel, check: x.check ?? null, all: x.all, ...(x.look !== undefined && { look: x.look, on: run.base }), ...(x.of && { of: x.of }), given: x.given, ...(x.pictures && { pictures: x.pictures }), ...(x.told && { told: x.told }), ...(x.before && { before: x.before, again: x.again }), state: 'working', tries: [{}], part: 1, from: run.base ?? null, under: run.at, steps: 0, used: 0, start: null, claimed: null, files: [], startedAt: now() };
      open.set(run.id, g); try { save(run, { list, goal: g.id, seq: Math.max(run.seq, g.seq), began: run.began ?? run.base }, g); } catch (e) { open.delete(run.id); throw e; }      // open before the page hears of it: else the bar shows the end before it for a moment
    } else if (points && run.base == null && !run.unsaved) { await begin(run); if (held()) return; }
    // The person went to another version, or its saves were lost: the goal begins anew there.
    if (saved(run) && g.by !== 'look' && (g.n ?? g.from) !== run.base) save(run, {}, g, { from: run.base, under: run.at, n: null, start: null, level: null, state: 'working', ...RESTED, before: null, partSteps: 0, files: [], all_files: [], used: g.used + 1 });
    points?.tried(run, g);
    const stop = () => halt(run, g);
    const reached = new Set(endsOf(run).filter(p => p.state === 'reached' && !p.gone).map(p => p.check)), guards = run.checks.filter(c => !points || reached.has(c.command));      // the check of a goal that was taken back guards nothing
    const last = run.green, known = last && saved(run) && past.get(run.id).find(p => p.id === last.goal)?.n === run.base && Math.abs(now() - last.at) < FRESH ? last.checks : [];      // green a moment ago on exactly these files: not asked again
    const { old, unrun } = earlier(guards.filter(c => !c.aside)), aside = earlier(guards.filter(c => c.aside)).old; const moved = await movedSince(run, g); if (saved(run)) await points.hold(run, g); if (held()) return; save(run, { ran: now(), clean: false, clicked: false }, g, { going: true, stepsAt: g.steps, unrun });
    const all = g.look != null && placed(rows.goals(run.id), run.at).filter(x => x.endedAt), last8 = f => all.filter(f).slice(-8).map(x => x.text.slice(0, 1000)), good = x => x.state === 'reached' && !x.gone;
    const look = all && { angle: g.look, free: !g.of && run.seek === 'better', nameOnly: g.of ? 0 : run.nameOnly ?? 0, wish: [...(g.of ? wordsFor(g.of) : last8(x => (x.by ?? 'person') === 'person')), ...run.rules].join('\n'), done: last8(x => x.by === 'look' && good(x)), refused: last8(x => x.by === 'look' && !good(x)), rows: all.filter(x => x.id !== g.of).slice(-200).map(x => ({ text: x.text.slice(0, 300), key: x.start?.before?.key ?? null })) };
    const { mode } = run.opts; let asked = null, ended = false, low = false, heard = false, gave = false, outside = null, hurt = null; const knew = run.keys ?? [], late = () => ended || gone(run), put = x => { if (late()) throw new Error('This goal is not running.'); rows.putGoal({ ...g, ...x }); Object.assign(g, x); };
    fault = e => { if (!hurt && harm(e)) { hurt = e; stop(); } };      // nothing may be changed that is not saved
    let tired = false; const clock = look && g.of && setTimeout(() => { tired = true; stop(); }, lookMs); if (clock) clock.unref(); const r = await runGoal({ run, goal: g, max: look ? lookSteps(g) : STEPS, look, strict: g.by === 'look' && !look && !!g.check, old, aside, known, whose: Object.fromEntries(run.checks.map(c => [c.command, past.get(run.id).find(p => p.id === c.goal)?.seq])), images: g.pictures ? rows.pictures(g.pictures) : [], versions: saved(run) ? { base: g.from, work: join(root, 'side'), changes: points.changes, proof: !without.has('proof') && mode !== 'manual' } : null, card: { text: g.text, rules: run.rules, before: [g.told, g.before].filter(Boolean).join('\n\n') || null, found: g.by === 'look' }, later: later(run), built: stands(run), moved,
      closing: guard => { const names = (run.keys ?? []).filter(k => !knew.includes(k)), told = line => (names.length ? withKeys(line, names) : line); if (look && g.of) { const f = g.result?.found, n = all.find(x => x.id === g.of)?.seq; return !g.result && !guard && !tired ? null : { line: told(f ? line('The app went through goal {0} once more and found: {1}', n, f.goal) : line(tired && !g.steps ? 'The app had no time to look at goal {0} once more.' : g.result?.code === 'nothing' ? 'The app went through goal {0} once more and found nothing missing.' : 'The app went through goal {0} once more and found nothing that a test shows.', n)) }; } if (look) { const f = g.result?.found; return g.result || guard ? { line: told(f ? line('The app looked for the next improvement and found: {0}', f.goal) : line('The app looked for the next improvement and found nothing.')) } : null; } const x = g.result ?? (guard && { code: 'loop' }); if (!x || x.code === 'outside' || circled(g, x) || goesOn(g, x) || tryAgain(run, g, x)) return null; const how = endOf(x, stays(run, g, x)); return { line: ending({ ...g, ...x, end: x.code, ...how }), missed: ['parked', 'kept'].includes(how.state) }; },      // under the reply of the goal: how it ended, whatever the model said
      onStep: x => quiet('step', () => {
        if (late()) return void (x.steps && !ended && !closed && stop()); if (x.steps) { if (run.state === 'paused' || run.opts.mode !== mode || tired || (look && !g.of && run.list.length)) stop(); else halted = null; }      // a stop that came too early to be heard is said again, here and for a run that is gone, whatever the disk takes
        Object.assign(g, x); rows.putGoal(g); if (x.steps && run.state === 'waiting') save(run, { ...to(run, 'working'), breaks: 0 }, g, { limits: 0, empties: 0 }); else told(run);
      }),
      onCall: (what, data) => {
        if (what === 'stop') { heard = true; if (rests(run) && !ours) hold(run, to(run, 'paused', 'You stopped it')); }      // from the bridge, when the person stops this session: it holds also when the Harness never confirms it, and a Resume behind it counts
        else if (what === 'grant') { if (late()) return null; if (data.unfit) return void save(run, { unfit: [...(run.unfit ?? []), data.unfit] }); if (data.fit) return void (run.fit?.includes(data.fit) || save(run, { fit: [...(run.fit ?? []), data.fit] }, g, { unsure: null })); if (data.unsure) return !run.fit?.includes(data.unsure) && (put({ unsure: data.unsure }), true); if (data.no) return void save(run, { rights: { edits: false, checks: [], ...run.rights, no: [...(run.rights?.no ?? []), data.no] } }); return granted(run, g, data); }
        else if (what === 'offer') return late() ? null : offers(run, g, data); else if (what === 'note') return late() ? null : noteOf(run, g, data);
        else if (what === 'give') { const right = offers(run, g, data); if (late() || run.opts.mode !== 'manual' || right !== data.right) throw new Error(CLOSED); save(run, { away: false, rights: both(run.rights ?? null, right === 'edits' ? { edits: true, checks: [] } : { edits: false, checks: [pinned(run.folder, checkIn(run, g, data.name, data.args))] }) }); }
        else if (what === 'here') { if (run.away && !late()) save(run, { away: false }); }
        else if (what === 'unanswered') { if (asked || late() || !LIVE.includes(run.state) || data.ms < (run.away ? patience / 10 : patience)) return null; if (g.claimed && !boxless(run, g, checkIn(run, g, data.name, data.args))) return 'nobody'; asked = askLater(run, g, data); stop(); }      // the work is done and only its check waits: it ends as "please look". Red in the box: that would hide it, so the question waits
        else if (what === 'gate') { onCheck(!!data && mode === 'manual'); if (data ? g.stepsAt >= g.steps : low) { put({ stepsAt: g.stepsAt + (data ? -1 : 1) }); low = !!data; } }      // a check may end the app. While one runs before the first reply, an end counts as well
        else if (what === 'first') { const x = late() || run.state === 'paused' ? null : ahead(run), to_ = x ? run : null; if (polite !== to_) { polite = to_; told(run); } if (x === 'stop' && halted !== run) { gave = true; stop(); } return !!x; }      // the Harness may be gone before the end of the session is told: no accident
        else if (what === 'start') { const { green = [], ...start } = data; if (!g.start || !('before' in g.start)) put({ start }); if (green.length) save(run, { checks: run.checks.map(c => (green.includes(c.command) ? { ...c, aside: false } : c)) }); }
        else if (what === 'outside') { const c = points && run.checks.find(x => x.command === data.check); if (!c || c.command === g.check || run.list.some(x => x.by === 'repair' && x.check === c.command)) return false; outside = c; return true; } else if (what === 'claim') put({ claimed: data, state: data ? 'claimed' : 'working', result: null }); else if (what === 'end') put({ result: data }); else if (what === 'clear' && look && !late()) return points.clear(run, data.keep ? String(data.keep) : null); else throw new Error(`The host does not know "${what}".`);
      } }).finally(() => { clearTimeout(clock); onCheck(false); });      // also when it threw in the middle of a check
    ended = true; fault = null; if (gone(run)) return;      // the app closes: the goal stays `going` and is taken up at the next start
    const go = unlessPaused(run, 'working');
    if (hurt && r.end !== 'ended') { points.again(run.folder); return hold(run, { ...unlessPaused(run, passes(hurt, run) ? 'waiting' : 'paused', trouble(hurt, run)), ...(lost(hurt) && { misfit: true }), waitUntil: now() + LOOK }, g, { back: 'The files could not be saved', stepsAt: g.steps }); }
    if (tired && r.end !== 'ended') return dropLook(run, g, { ...go, breaks: 0, ends: 0, fails: 0, waitUntil: 0 });
    if (r.end === 'broken' && look && g.of && g.broke && r.by !== 'app' && LIVE.includes(run.state)) return dropLook(run, g, behindIt(run, quote(r.why ?? 'Something broke')));
    if (asked && r.end !== 'ended') return park(run, g, asked);
    if (r.end === 'stopped' || (gave && halted === run && r.end === 'broken')) { hold(run, { breaks: 0, ...(heard || halted === run ? go : to(run, 'paused', 'You stopped it')) }, g, { back: gave && LIVE.includes(run.state) ? 'Another chat went first' : 'The person stopped it for a while', stepsAt: g.steps }); return stale(run) ? quit(run, g) : undefined; }
    if (r.end === 'broken') {
      if (run.state === 'paused' && (heard || halted === run) && r.by === 'engine') hold(run, { why: `${run.why}, but the end of the session was not confirmed: ${quote(r.why)}` });
      const far = g.steps - g.stepsAt, limits = (g.limits ?? 0) + (sure && r.by === 'limit'), fails = far >= 5 ? 0 : (run.fails ?? 0) + !!(sure && r.reached && !['app', 'limit', 'empty'].includes(r.by));      // the engine answers and breaks at this goal, nearly at once. What never reached it, or was refused for its amount, says nothing about the goal
      // Empty replies: the session may be stuck, so a new one. One that did five steps before that starts the count of sessions again.
      const empties = (g.empties ?? 0) + (r.by === 'empty'), mute = empties >= EMPTY, stuck = mute ? (g.steps - g.renewed < 5 ? g.stuck ?? 0 : 0) + 1 : g.stuck ?? 0; if (stuck >= EMPTY && LIVE.includes(run.state)) {
        save(run, {}, g, { back: r.why }); return poison(run, g, true);
      }
      const again = mute || r.fresh || (!r.reached && run.breaks === 1) || (fails > (run.fails ?? 0) && fails < FAILS) || (limits === LIMITS && g.limits !== LIMITS); if (again) await leave(run, g); if (gone(run)) return;      // the session itself may be the trouble: a new one, same try. So may its length, when a small question passes and the session is refused for an hour: once
      return save(run, { ends: (run.ends ?? 0) + (r.by === 'process' && far > 0), fails, ...pause5(run, quote(r.why ?? 'Something broke')) }, g, { back: r.why ?? 'Something broke', limits, empties: mute ? 0 : empties, stuck, ...(look && g.of && { broke: r.by !== 'app' || g.broke }), ...(mute && { renewed: g.steps }), stepsAt: g.steps, used: g.used + (again ? 1 : 0) });
    }
    const fresh = { ...go, ...WELL }, files = r.files ?? [], rest = { ...RESTED, files };
    if (outside && r.code === 'outside') {      // the goal has not begun. It waits behind the repair, its try is unused. New words that came in this moment are for it
      save(run, { ...fresh, goal: look ? g.id : null, edit: null, list: [{ text: `Make this check pass again: ${outside.command}`, check: outside.command, all: true, by: 'repair', byModel: outside.by === 'model' }, ...(look ? [] : [{ goal: g.id, seq: g.seq, text: g.text, check: g.check, all: g.all, by: g.by, ...(g.pictures && { pictures: g.pictures }), ...run.edit }]), ...run.list] }, g, { ...rest, state: 'listed', used: g.used + 1 });
      return look ? lookOver(run, g) : void open.delete(run.id);
    }
    if (look && g.of) { if (r.code === 'nothing' && !run.kept?.some(k => k.trial)) judged(run, g.of, true); return lookOver(run, g, r.found, { ...fresh, more: null }); }
    if (look) return lookOver(run, g, r.found, { ...fresh, ...looked(run, !!r.found) });
    if (circled(g, r)) return askGate(run, g, 'The same call came again and again', fresh);
    const work = r.phase !== 'complete' && await worked(run); if (gone(run)) return;
    if (goesOn(g, r)) {
      const all_files = filesOf({ ...g, files }); return keep(run, g, saved(run) && 'reach', { ...rest, part: g.part + 1, partSteps: 0, level: r.level ?? null, stand: !!r.stand, state: 'working', all_files, before: TEXT.part({ files: all_files.slice(-12).reverse() }) }, fresh);
    }
    if (work && tryAgain(run, g, r)) {
      const tries = [...g.tries.slice(0, -1), { ...g.tries.at(-1), steps: g.partSteps ?? 0, end: r.code, endedAt: now() }, { startedAt: now() }], more = Number.isInteger(g.n) ? [TEXT.part({ files: (g.all_files ?? []).slice(-12).reverse() })] : [];
      return keep(run, g, 'takeBack', { ...rest, state: 'working', tries, partSteps: 0, level: more.length ? g.level : null, stand: false, files: [], acted: false, lastCall: null, before: [...more, TEXT.second({ why: quote(r.why || r.note) || endOf(r).why, path: points.path(g) })].join('\n\n') }, fresh);
    }
    const { state, why } = endOf(r, stays(run, g, r)), check = g.check ?? r.check ?? null, stuck = work && state === 'kept' && r.code === 'stuck' && files.length && !r.worse;
    let checks = run.checks.map(c => (old.includes(c.command) ? { ...c, at: g.seq } : c));
    const shared = !!check && g.check === check && !g.all, open_ = r.level?.state === 'failed', red = shared && state === 'reached' ? { red: open_ ? check : null } : !open_ && state === 'reached' && check === run.red ? { red: null } : {};      // the check of the whole list, and tests of it are still red
    if (g.by === 'repair') checks = checks.map(c => (c.command === g.check ? { ...c, aside: state !== 'reached', at: g.seq } : c));
    else if (state === 'reached' && check && !open_) { checks = [...checks.filter(c => c.command !== check), { command: check, by: (g.check && !g.byModel) || checks.some(c => c.command === check && c.by === 'person') ? 'person' : 'model', ms: r.ms ?? null, goal: g.id, at: g.seq }]; const own = checks.filter(c => c.by === 'model').slice(0, -20); checks = checks.filter(c => !own.includes(c)); }
    const green = state === 'reached' && r.label !== 'look' ? { goal: g.id, at: now(), checks: [...(g.start?.old ?? []).filter(c => c !== check), ...(check && !open_ ? [check] : [])] } : null;
    if (['question', 'stuck'].includes(r.code) && state !== 'reached' && g.by !== 'look') askLater(run, g, { text: r.note || r.why });
    await end(run, g, { ...fresh, ...red, checks, green }, { ...rest, state, why, check, byTry: !g.check && !!check, fixed: r.fixed ?? [], still: r.still ?? [], end: r.code ?? null, label: r.label ?? null, note: r.note ?? null, requestId: r.requestId, seen: !!r.taken }, saved(run) && (state === 'reached' || stuck ? 'reach' : work && 'takeBack'));
  }
  const trouble = (e, run) => !existsSync(run.folder) ? GONE : `Could not go on: ${quote(e.message)}${lost(e) ? ` ${AGAIN}` : ''}`;
  /** The end of a look. What it left in the files goes back, but for the test of the goal x that it found. Its row becomes that goal, or it goes (took). */
  async function lookOver(run, g, x = null, { state, why, since, ...change } = {}) {
    if (state) save(run, { state, why, since }); const { id, seq, on, under, start } = g; if (!x && !saved(run)) { save(run, { ...change, goal: null }); return took(run, { ok: true }); }      // the saved versions are lost: the files stay as they are
    took(run, await points.lookEnd(run, x && { id, run: run.id, seq, on, under, n: null, text: x.goal, by: 'look', byModel: true, check: x.check, all: true, nameOnly: !!x.nameOnly, state: 'working', look: null, tries: [{}], part: 1, steps: 0, used: g.used + 1, ...(g.of && { of: g.of, before: TEXT.belongs(wordsFor(g.of).join('\n')) }), start: { ...start, before: x.before }, claimed: null, files: [], startedAt: now() }, { ...change, goal: x ? id : null }));
  }
  async function quit(run, g, change) { await leave(run, g); if (gone(run)) return; if (g.of && g.look == null) judged(run, g.of, g.text); return lookOver(run, g, null, change); }
  /** The end of a goal, in one write with what the run knows about it. */
  async function end(run, g, change, more, act = null) {
    const x = { ...more, requestId: more.requestId ?? `goal-${g.id}`, endedAt: now(), ...(run.unsaved && { unsaved: run.unsaved.why ?? run.unsaved.code }) }, half = !saved(run) && x.state === 'parked' && x.files.length;      // the next goal must not stand on half a work
    const last = enough(run) && change.state !== 'paused' && !half, comes = left({ ...run, ...change, goal: null, more: null }); await keep(run, g, act, x, { ...change, ...counted(run, { ...g, ...x }), ...dueOf(run, { ...g, ...x }), ...(last ? { after: false, seek: null, more: null, ...(comes ? to(run, 'paused', AFTER) : {}) } : {}), ...(half ? to(run, 'paused', 'A goal was not reached. Its changes are still in your files.') : {}), goal: null });
  }
  /**
   * The next state of a goal. act = 'reach' or 'takeBack': rows and files together (goal-checkpoint.mjs). The state of the run is written before: the person may pause it while a held file is waited for.
   */
  async function keep(run, g, act, x, change) {
    if (!act) { save(run, change, g, x); return g.endedAt && finish(run, g); }
    const { state, why, since, ...rest } = change; save(run, { ...(state && { state, why, since }) }); if (act === 'reach') reaching = run; took(run, await points[act](run, g, x, rest));
  }
  /** An act is over: the memory is what the rows say. Not over: another program holds a file, and it is tried again. */
  function took(run, r) {
    if (gone(run)) return; const packs = r.done?.some(f => /(?:^|\/)(?:package(?:-lock)?\.json|pnpm-lock\.yaml|yarn\.lock|requirements[^/]*\.txt|pyproject\.toml|poetry\.lock)$/.test(f)); save(run, r.ok ? { held: null, ...(run.held && { waitUntil: 0 }), ...(packs && { packs }) } : { held: r.locked.slice(0, 5), waitUntil: now() + LOOK }); if (!r.ok) return;
    const g = open.get(run.id); if (!g) return;
    const row = rows.goal(g.id); if (g.by === 'look' && run.goal !== g.id && !row.endedAt) { rows.tx(() => { rows.dropGoal(g.id); rows.putRun({ ...run, seq: g.seq - 1 }); }); run.seq = g.seq - 1; return finish(run, g); }
    if (g.look != null && row.look == null) return void open.set(run.id, row); Object.assign(g, row);      // a look found a goal: nothing of its session is the goal's
    if (g.endedAt) { const list = past.get(run.id); list.push(small(g)); if (list.at(-2)?.seq > g.seq) list.sort((a, b) => a.seq - b.seq); finish(run, g); } else if (g.tries.length > 1 && g.aside && !g.tries.at(-2).aside) save(run, {}, g, { tries: g.tries.map((t, i) => (i === g.tries.length - 2 ? { ...t, aside: g.aside } : t)) });
  }
  function finish(run, g) {
    open.delete(run.id); quiet('next', () => next(run)); for (const a of asksOf(run)) if (a.goal === g.id) quiet('ask', () => rows.putAsk({ ...a, ...(WAITS.includes(g.end) ? { stand: standAt(run, a.file, a.command) } : { state: 'over' }) }));      // its work went back, so the file that a yes is for may be another one now. Or it was asked before a crash, and the goal ended without it
    if (g.pictures) quiet('pictures', () => rows.dropPictures(run.id, [...run.list, run.edit, ...endsOf(run).filter(missed)].flatMap(p => p?.pictures ?? []))); points?.remove([...open.values()].map(x => x.id)); told(run); quiet('announce', () => announce(run.chat, g.seen ? null : g.requestId)); }
  /** Something broke: again at once, then after 5, 10, 20 ... seconds, at most five minutes. */
  const pause5 = (run, why) => { const n = (run.breaks ?? 0) + 1; return { breaks: n, broke: why, waitUntil: n < 2 ? 0 : now() + Math.min(MOST, 5000 * 2 ** (n - 2)), ...(run.state === 'paused' ? {} : { state: 'waiting', why, since: run.state === 'waiting' ? run.since : now() }) }; };
  /** A goal that ended the app or broke the engine twice is parked without a further request. Its work may be done: only when the app did not end, the gate is asked first, once, in a new session. Two in a row: it is not the goal. mute: it only got empty replies: the list goes on, but the small question is asked first, so that a model that is away costs no goal. */
  async function poison(run, g, mute = false) {
    const code = run.ends >= ENDS ? 'crash' : 'engine', n = (run.poison ?? 0) + !mute; await leave(run, g); if (gone(run)) return;
    if (code === 'engine' && g.look == null && unasked(g)) return askGate(run, g, g.back, { breaks: 0, fails: mute ? 0 : FAILS - 1, waitUntil: 0 }, { ...(mute && { empties: 0, stuck: EMPTY - 1 }), stepsAt: g.steps }); const work = await worked(run); if (gone(run)) return;
    const change = { ...(n >= POISON ? to(run, 'paused', 'Two goals in a row broke the app or the engine') : to(run, run.state === 'paused' ? 'paused' : 'working', run.state === 'paused' ? run.why : null)), ends: 0, fails: 0, breaks: +(mute && run.list.length > 0), poison: n, waitUntil: 0 };
    if (g.look != null) return lookOver(run, g, null, { ...change, ...(g.of ? { more: null } : looked(run, false)) });
    await end(run, g, change, { ...RESTED, state: work && Number.isInteger(g.n) ? 'kept' : 'parked', end: code, why: endOf({ code, why: code === 'engine' && g.back }).why, files: filesOf(g) }, work && 'takeBack');
  }
  const need = chat => { const run = runs.get(chat); if (!run) throw new Error(rows.failed ?? 'There is no goal in this chat yet.'); return run; };
  /** Can it be paused? Also while it only rests for a click on a version: when that is refused, the word of the person holds. */
  const rests = run => [...LIVE, 'resting'].includes(run.state) || (moving.has(run) && run.why === WENT);
  async function pause(chat, why = 'You paused it') {
    const run = need(chat); if (rests(run)) hold(run, to(run, 'paused', why));
    if (working === run && open.has(run.id)) await cut(run, open.get(run.id)); else soon(run);
  }
  /** Ends the run: at once in the rows, so that a goal typed now gets a run of its own; then its session. */
  function clear(chat) {
    const run = need(chat), g = open.get(run.id), tidy = tries(run, g);
    try { rows.tx(() => { if (g) rows.putGoal({ ...g, state: 'dropped', going: false, endedAt: now() }); over({ ...run, state: 'paused', why: 'Cleared', tidy }); rows.dropPictures(run.id); }); }
    catch (e) { void pause(chat).catch(oops); throw Object.assign(new Error(`The goals are stopped, but they could not be cleared: ${e.message}`), { code: e.code }); }
    Object.assign(run, { endedAt: now(), freed: false, state: 'paused', why: 'Cleared', tidy }); forget(run); cleared.set(chat, run); told(run); return afterwards(async () => { if (g) { if (working === run) await stopGoal(run, g).catch(oops); await leave(run, g); } if (dirty(run)) { owed.add(run); await pay(); wake(); } });
  }
  const still = async busy => { for (let i = 0; busy(); i++) { if (i > 600) throw new Error(STILL); await new Promise(r => setTimeout(r, 100)); } };
  /** The last run with versions in this folder, whichever chat it was. */
  function lastIn(dir) { const at = realOf(dir); return at && itself(rows.runs(false).filter(r => r.folder === at && saved(r)).at(-1)); }
  /** The run whose versions a chat sees: its own. When that was cleared or gave way: the last one in its folder. */
  const seen = (chat, dir) => { const own = runs.get(chat); return own && !own.gave ? own : lastIn(dir) ?? need(chat); };
  /** Nothing comes back into a folder in which something else works. A whole version does not either when a later run stands on its own versions; `one` file or text does. */
  const whyNot = (run, chat, one = false) => (!gone(run) && run.chat !== chat && left(run)) || (one ? rows.runs(false).some(r => r.id !== run.id && near(run.folder, r.folder) && (dirty(r) || (!r.endedAt && left(r)))) : followed(run)) ? TAKEN : busy(chat, run.folder), free = (...a) => { const no = whyNot(...a); if (no) throw new Error(no); };
  /** The person changes the files: the run rests first. at = the version at which the page of that click saw the folder: another one now, and nothing moves. Nobody goes on with a run that was cleared: a held file is said at once. */
  async function go(run, chat, n, click, at) {
    await tidy; const live = !gone(run), same = () => { if (run.did?.includes(click)) return; if (at !== run.at) throw new Error('The versions have changed in the meantime. Look at the list and click again.'); points.leads(run, n); }; if (!saved(run)) throw new Error(run.unsaved?.why ?? 'No version of this folder is saved yet.'); free(run, chat); same();
    if (moving.has(run)) await still(() => moving.has(run)); moving.add(run); const went = live && LIVE.includes(run.state) && !!left(run), on = () => { if (went && !run.op && run.state === 'paused' && run.why === WENT) hold(run, to(run, 'working')); };      // the click moved nothing: the list goes on
    try {
      if (went) await pause(chat, WENT); await still(() => working === run || stale(run)); if (live && gone(run)) throw new Error('These goals were cleared.');
      same(); const r = await points.goTo(run, n, { id: click }); if (!live) return whole(r); took(run, r); if (r.again) on(); return r;
    } catch (e) { on(); throw e; }
    finally { moving.delete(run); if (live && !gone(run)) { told(run); wake(); } }
  }
  const whole = r => { if (!r.ok) throw new Error(`Another program holds ${r.locked.join(', ')}. Close it and try again.`); return r; };
  /** New words for the goal in work: its session ends and a new one begins with them. What was done stays, and the saved version before the goal stays the way back. */
  const changed = (g, x, files) => ({ text: x.text, check: x.check, all: x.all, by: x.by ?? g.by, given: x.given, pictures: x.pictures, part: Math.min(PARTS, g.part + 1), used: g.used + 1, partSteps: 0, ...RESTED, level: null, stand: false, start: !g.start || x.check === g.check ? g.start : { old: g.start.old, packs: g.start.packs },
    before: TEXT.changed({ files: filesOf({ ...g, files }).slice(-12).reverse() }) });
  /** They are for the goal of the person, not for a repair that the app put before it. While the app looks at a goal or mends a find they would hit the next goal: refused. */
  function edit(chat, text, files, images = []) {
    const run = need(chat), it = open.get(run.id); if (!theirs(run)) throw new Error(NONE); if (!it) next(run);
    const i = Math.max(0, run.list.findIndex(p => p.by !== 'repair')), g = it?.by === 'repair' && run.list.length ? null : it; if ((g ?? run.list[i]).by === 'look' || (run.more && (it ?? run.list[0]).by === 'repair')) throw new Error(run.state === 'paused' ? 'The app has begun something of its own that comes before your goal, so nothing was changed. Type /goal resume, then change your goal when that is over.' : 'The app works on something of its own now, so nothing was changed. Change your goal when that is over.');
    const at = run.edit ?? g ?? run.list[i], words = tryChecks(reread(text ?? '', at.text), c => planCommand(c, { root: run.folder })), rules = eight([...run.rules, ...words.rules]);
    if (files) words.goals = words.goals.map(g => ({ ...g, text: `${g.text}\n\n${files}` })); const no = refuse({ ...words, rules }); if (no) throw new Error(no);      // the lines of a file are no goals, checks or rules
    if (words.goals.length > 1) throw new Error('These are several goals. Change one goal at a time, or type /goal clear and set the list again.'); const check = (words.goals[0].check ?? words.check ?? at.check) || null;
    const ids = images.map(() => randomUUID()), all = [...(at.pictures ?? []), ...ids], pictures = all.slice(-MAX_IMAGES), x = { text: words.goals[0].text, check, all: check === at.check ? at.all : true, given: check === at.check ? at.given : basisOf(run.folder, check), ...((g ?? at).by === 'check' && { by: 'person' }), ...(at.told && { told: at.told }), ...(pictures.length && { pictures }) }, said = t => [line(t), ...picturesGo(ids.length, all.length > MAX_IMAGES && MAX_IMAGES)]; if (ids.length) rows.putPictures(run.id, ids, images);
    if (!g) { save(run, { rules, list: run.list.with(i, { ...run.list[i], ...x }) }); return said('Changed.'); }
    save(run, { edit: x, rules }); if (working === run) halt(run, g); wake(); return said(LIVE.includes(run.state) ? 'Changed. The goal goes on with the new words.' : 'Changed. /goal resume goes on.');
  }
  /** One typed word. What does nothing says so. */
  function act(chat, run, word, opts) {
    const later = p => void p.catch(oops), moves = ['back', 'go'].includes(run.op?.do);      // files that go back wait for another program
    if (word === 'after') { if (!goes(run)) return NONE; if (!LIVE.includes(run.state) || !open.has(run.id) || looking(run)) return act(chat, run, 'pause'); save(run, { after: open.get(run.id).id }); return 'It stops after this goal. /goal resume takes that back.'; }
    if (word === 'complete') return left(run) ? 'The app decides when a goal is reached: its check, or a look at what was done. /goal pause stops it, /goal clear ends it.' : NONE;
    if (word === 'pause' || word === 'stop') { if (!goes(run)) return NONE; const back = moves || looking(run), is = word === 'stop' ? 'Stopped' : 'Paused'; later(pause(chat, word === 'stop' ? 'You stopped it' : undefined)); return back ? `${is}. Your files still go back to their saved version, as soon as no other program holds one of them. /goal resume goes on.` : `${is}. Your files stay as they are. /goal resume goes on.`; }
    if (word === 'resume') { if (!left(run) && !run.hurt && !(run.seek && run.state === 'paused')) return NOTHING; chain.resume(chat, opts); return 'Going on.'; }
    const own = tries(run, open.get(run.id)); later(clear(chat)); return own ? 'Cleared. What the app had begun by itself goes back.' : moves ? 'Cleared. Your files still go back to their saved version, as soon as no other program holds one of them.' : 'Cleared. Your files stay as they are.';
  }
  const lately = at => now() - at < 600_000, only = text => { const no = line(text); return { text: no.text, said: [no] }; };
  /** It throws where nothing was done. `words`: as typed, or read already (the points of a plan). */
  function reply(chat, words, now = asNow(chat)) {
    const run = front(chat), c = typeof words === 'string' ? commandOf(words, { open: !!run && theirs(run), looks }) : { word: 'new', rest: words }; if (!run && !['new', 'continuous'].includes(c.word)) { if (!rows.failed || busy(chat)) return null; return only(rows.failed); }
    if (['new', 'resume', 'continue', 'continuous'].includes(c.word) && off('goals')) return only(OFF_NOW);
    if (c.word === 'status') { const s = statusOf(chain.view(chat), endsOf(run), open.get(run.id)), m = moved(run, now.dir); return m.length ? { text: `${s.text}\n${m[0].text}`, said: [...s.said, ...m] } : s; }
    const own = ticked.get(chat), rights = typeof words === 'string' && own?.text === words.trim() && lately(own.at) ? own : null; ticked.delete(chat);
    if (c.word === 'continue') improve(chat);
    const said = c.word === 'continue' ? [line('Going on.'), line(SEEKS)] : ['new', 'continuous'].includes(c.word) ? add(chat, c.rest, { ...now, rights, seek: c.word === 'new' ? rights?.seek : 'look', again: rights?.again }) : c.word === 'edit' ? edit(chat, c.rest, now.files, now.images) : [line(act(chat, run, c.word, now.opts)), ...(c.word === 'resume' ? moved(run, now.dir) : [])]; return { text: said.map(l => l.text).join(' '), said };
  }
  const chain = {
    /** Saved versions for the page. again: a goal that is over, once more behind the list. back: to version n, -1 = undo; at = where the page saw the folder. bring: one text back in its place, by its line in the list, or a file of a version. The same click counts once. dir: the folder of the chat now. */
    async page(what, b) {
      if (what === 'rights') { ticked.set(String(b.chatId), { text: String(b.text ?? '').trim(), at: now(), edits: b.edits === true, check: b.check === true, ...(['stop', 'look', 'better'].includes(b.seek) && { seek: b.seek }), ...(typeof b.again === 'boolean' && { again: b.again }) }); return { ok: true }; }      // the start card, a moment before its words come: they count for exactly these words, once, for ten minutes. A card without ticks says so too: ticks of a start that did not happen are gone
      const { chatId, n, text, path, goal, dir, at, click = randomUUID() } = b; if (what === 'answer') { await still(() => parking && parking === runs.get(chatId)); answerAsk(need(chatId), b); return { goal: chain.view(chatId) }; } if (what === 'look') { if (off('goals')) throw new Error(OFF_NOW); improve(chatId); return { goal: chain.view(chatId) }; }      // not while a goal is being set aside: its question would be closed, and the goal would not start again
      const run = seen(chatId, dir), id = Number(text), where = Number.parseInt(n);
      if (what === 'again') { const g = rows.goals(run.id).find(x => x.seq === Number(goal)); if (!g) throw new Error('This goal is not there any more.'); if (off('goals')) throw new Error(OFF_NOW); if (g.end === 'asked') return { said: [] };      // a second click
        const own = runs.get(chatId) === run, also = () => { rows.putGoal({ ...g, end: 'asked' }); for (const a of asksOf(run)) if (a.goal === g.id) rows.putAsk({ ...a, state: 'over' }); };      // with the new goal or not at all: a refusal leaves the question. The mode of a run that is not its own says nothing about this chat
        const now = { ...settings(chatId, own ? run.opts : null), ...(!own && { dir }) }, [no] = elsewhere(run, now.dir); if (no) throw new Error(no.text);
        const said = add(chatId, { goals: [{ text: g.text, told: g.told, check: g.by === 'look' ? null : checkOf(g), given: g.given && { ...g.given, again: true } }], rules: run.rules, check: null }, { ...now, images: rows.pictures(g.pictures ?? []), also }), p = past.get(run.id)?.find(x => x.id === g.id); if (p) { p.end = 'asked'; told(run); } return { said };
      }
      if (!points) throw new Error('Saved versions are off.');
      const p = goal && past.get(run.id)?.find(x => x.seq === Number(goal) && !x.opened); if (p) { opened(run, p); if (run.why === RESTS.unopened) { save(run, to(run, 'working')); wake(); } }
      if (what === 'versions') return text ? { text: await points.text(run, id) } : goal ? { text: points.change(run, Number(goal)) } : points.list(run, !!b.whole).then(l => ({ ...l, closed: l.closed ?? (l.at === null ? null : whyNot(run, chatId)) }));
      if (what === 'back') { if (!Number.isInteger(where)) throw new Error('Which version?'); return go(run, chatId, where, String(click), at); }
      await tidy; free(run, chatId, true); return whole(await points.bring(run, path ? { n: where, path: String(path) } : id, { id: String(click) }));
    },
    /** For a session of the Harness: the saves of the goal in work, or those of the folder in which a chat works beside goals. */
    wire(chat, dir) {
      if (!points || !chat) return null; const id = /^goal:([^:]+):/.exec(chat)?.[1]; if (id) return fault && open.get(working?.id)?.id === id ? { saves: points.of(working.folder), fail: fault, keys: names => keysBack(working, names) } : null;
      const f = realOf(dir); if (!f) return null; const saves = [working, ...runs.values()].filter(r => r && near(r.folder, f)).map(r => points.opened(r.folder)).find(Boolean); return saves ? { saves, person: true, dir: f } : null;
    },
    add, tick, clear, rows, looks,
    async pause(chat, why) { if (!goes(need(chat))) throw new Error(NONE); return pause(chat, why); },
    async edit(chat, text) { edit(chat, text); }, get: front, goalOf: chat => open.get(runs.get(chat)?.id) ?? null, working: () => working?.chat ?? null, failed: () => rows.failed,
    /** Can something still go on with this session (goal:<goal>:...)? Its run is open or can still be taken back. While the rows are away: yes. */
    knows(chat) { const id = chat.split(':')[1]; return !!rows.failed || [...runs.values()].some(r => open.get(r.id)?.id === id || past.get(r.id)?.some(p => p.id === id) || r.list.some(x => x.goal === id)); },
    isOpen: chat => !!runs.get(chat) && !!left(runs.get(chat)),
    /** Has the folder of this chat saved versions to which no bar leads? */
    versions: (chat, dir) => !front(chat) && !!lastIn(dir),
    fit: dir => points?.fit(realpathSync.native(dir)),
    /** Why no goal can start in a chat with this mode, or null. shell: a command of the person is to run. */
    refusal: (mode, shell = false) => (off('goals') ? OFF_NOW : !modes.includes(mode) ? REFUSED : shell && off('shell') ? NO_RUN : null),
    /** Does something go on here that must not end because the computer sleeps? A wait counts too, but for one that only the person can end. After a night of one wait the computer may sleep. Only the time in which it was awake counts, not a sleep or a clock that was set. */
    awake() {
      const at = now(), gap = at - night.asked, live = [...runs.values()].filter(r => (left(r) || r.seek) && LIVE.includes(r.state) && r.why !== NO_MODEL), since = Math.max(...live.map(r => r.since));
      night = { asked: at, since, ms: since !== night.since ? 0 : night.ms + (gap > 0 && gap <= MOST ? gap : 0) }; return live.some(r => r.state === 'working') || (live.length > 0 && night.ms < 12 * HOUR);
    },
    /** An engine run that is not finished in this folder: the old kind of goal may not start beside it. */
    holds: dir => { const f = realOf(dir); return !!f && [...runs.values()].some(r => left(r) && near(f, r.folder)); },
    /** After a start of the app the open runs go on in a moment. */
    start(ms = 0) { back(); if (ms) for (const run of runs.values()) if (LIVE.includes(run.state) && (left(run) || run.seek)) quiet('start', () => save(run, { ...to(run, 'waiting', ms < 60_000 ? 'Going on in a moment' : 'Going on in 1 minute'), since: now(), breaks: 0, waitUntil: now() + ms })); if (!rows.failed) wake(owed.size || [...runs.values()].some(stale) ? 0 : ms); },
    /** The chat is deleted for good. Afterwards nobody can bring anything back: what still has to go back goes first. A held file or a full disk: it throws, as drop() does. */
    async discard(chat) {
      const run = runs.get(chat), old = cleared.get(chat); if (run && (run.op || (old && dirty(old)) || tries(run, open.get(run.id)))) void clear(chat); if (old && dirty(old)) { owed.add(old); void afterwards(pay); } await tidy;
      const r = [...owed].find(r => r.chat === chat); if (r) throw new Error(r.held ? heldBy(r.held) : r.broke); chain.drop(chat);
    },
    /** Nothing of a deleted chat stays. It throws when the rows are still there: ask again later (chat-lifecycle.mjs does). Until then nothing of it runs. */
    drop(chat) { const run = runs.get(chat) ?? cleared.get(chat); if (run) { if (working === run) void stopGoal(run, open.get(run.id)).catch(() => {}); forget(run); run.dropped = true; points?.remove([...open.values()].map(x => x.id)); } for (const r of owed) if (r.chat === chat) owed.delete(r); cleared.delete(chat); away.add(chat); rows.forget(chat); away.delete(chat); },
    resume(chat, opts = asNow(chat).opts, more = {}) { const run = need(chat); if (run.hurt && !left(run)) throw new Error(run.why); if (left(run) && !modes.includes(opts?.mode)) throw new Error(NARROW); save(run, { ...(opts && turned(run, opts)), away: false, ...(run.misfit && { misfit: false, begin: randomUUID(), op: null, base: null, startVersion: null, began: null, first: null, before: null, held: null }), ...to(run, 'working'), after: false, hurt: false, ...WELL, ...more }, open.get(run.id), ANEW); wake(); },
    /** The step of a goal in work ends at once and goes on in the new mode, but not in Read only. A list that is over knows the mode too: a late yes starts a goal of it again. Every message of the person comes by here: he is there. */
    mode(chat, mode) { if (mode === 'plan') ticked.delete(chat); const run = runs.get(chat); if (run?.away) hold(run, { away: false }); if (!run?.opts || run.opts.mode === mode) return; hold(run, turned(run, { ...run.opts, mode })); if (!left(run)) return; if (!modes.includes(mode)) return void pause(chat, NARROW).catch(oops); if (working === run && open.has(run.id)) halt(run, open.get(run.id)); else soon(run); },
    folder(chat, dir) { const run = runs.get(chat); if (run) atHome(run, dir); },
    /** The only thing that the page knows of the goals. */
    view(chat) { const run = front(chat), g = run && open.get(run.id); return run ? viewOf(run, { ...shown(run), g: g && { ...small(g), whole: run.edit?.text ?? g.text, partSteps: g.partSteps, look: g.look != null, of: g.of }, past: pastOf(run).slice(-SHOWN), most: SHOWN, steps: g?.look != null ? lookSteps(g) : STEPS, looks: looks && !run.freed && run.opts?.mode === 'bypass', asks: asksOf(run).filter(a => a.goal !== g?.id) }) : null; },
    /** A goal of the old kind begins in this chat (a plan, or the model set one): a finished run leaves the bar to it, until that goal is over or the run gets a new one. Its versions and the ends that no page saw stay. */
    giveWay(chat, back = false) { const run = runs.get(chat); if (run && !left(run) && !!run.gave === back) hold(run, { gave: !back }); },
    /** Chats whose bar asks for the person: a goal of the last list was not reached. The task board shows the same (src/lib/board.ts), whatever was said in the chat since. */
    missed: () => [...runs.values()].flatMap(run => { const card = !left(run) && cardOf(chain.view(run.chat)); return card ? [{ chatId: run.chat, ...card }] : []; }),
    /** The words after "/goal". -> { text, said }: the answer, and its sentences for the page. Null: not ours. A refusal that names something is an answer too. */
    answer(...a) { try { return reply(...a); } catch (e) { if (!e.said) throw e; return { text: e.message, said: e.said }; } },
    command: (...a) => reply(...a)?.text ?? null,
    /** The same words typed into a running reply. Null: the page sends them as a message of their own. */
    typed: (chat, words) => (front(chat) ? chain.answer(chat, words) : null),
    /** Goals that ended while no page looked: they survive a restart and are given to a page exactly once. */
    unseen: () => [...runs.values()].flatMap(run => past.get(run.id).filter(x => !x.seen && x.requestId).map(x => ({ chatId: run.chat, requestId: x.requestId }))),
    replay(chat, requestId) {
      const run = runs.get(chat), x = run && past.get(run.id).find(p => p.requestId === requestId), g = x && rows.goal(x.id); if (!g) return null;
      rows.putGoal({ ...g, seen: true }); x.seen = true; const { gone, label, why } = endsOf(run).find(p => p.id === g.id), end = ending({ ...g, gone, label, why });
      return [{ type: 'start', requestId, resumed: true, agent: true, model: '', mode: run.opts?.mode, skills: [] }, { type: 'resync', content: `${spoken(g) && spoken(g) + '\n\n'}*${end.text}*`, said: [end], reasoning: '' }, { type: 'done', finishReason: 'stop', ...(['parked', 'kept'].includes(g.state) && { goalPhase: 'missed' }), tokensIn: null, tokensOut: null, usageSource: 'unavailable', durationMs: 0 }];
    },
    /** Messages that wait behind the goals (the queue of the bridge) stand in the row of the run, also when that one was removed. While a goal of the old kind has the bar: only those that were held before it. */
    queued(chat, all) {
      const run = runs.get(chat) ?? cleared.get(chat), queue = run?.gave ? all.filter(m => m.held) : all; if (!run || !(queue.length || run.queue?.length)) return;
      quiet('queue', () => { if (!gone(run)) return save(run, { queue }); rows.putRun({ ...rows.run(run.id), queue }); run.queue = queue; });
    },
    waiting: () => [...runs.values(), ...cleared.values()].filter(r => r.queue?.length).map(r => ({ chat: r.chat, queue: r.queue })),
    /**
     * What the chat's own session has not heard of its goals, as they stand now: a second look or a click may have changed an end that it knows (g.heard). `told` is called when it has it.
     * run.news = lines of the run before this one; null = a run that was removed before this start of the app: only what the chat heard differently.
     */
    news(chat) {
      const of = () => runs.get(chat) ?? cleared.get(chat), run = of(), end = g => [g.endedAt, g.gone || g.label || g.state].join();
      const goals = (run && quiet('news', () => endsOf(run).filter(g => g.state !== 'dropped' && g.heard !== end(g) && (run.news || g.heard)).sort((a, b) => a.endedAt - b.endedAt))) || [], lines = [...(run?.news ?? []), ...goals.map(g => ending(g).text)]; if (!lines.length) return null;
      const also = Object.entries(Object.groupBy(goals.slice(0, -3).filter(g => g.heard), g => wordOf(g))).map(([word, l]) => `Also ${word}: goals ${l.map(g => g.seq).join(', ')}`);      // three whole lines at most, but nothing that it knows stays untrue
      return { text: [...also, ...lines.slice(-3)].join('\n'), told: () => quiet('told', () => {
        rows.tx(() => goals.forEach(g => { const row = rows.goal(g.id), p = past.get(run.id)?.find(x => x.id === g.id), heard = end(g); if (p) p.heard = heard; if (row) rows.putGoal({ ...row, heard }); }));
        const now = of(), news = now?.news?.filter(x => !lines.includes(x) && !also.includes(x)); if (news && news.length < now.news.length) gone(now) ? now.news = news : save(now, { news });
      }) };
    },
    /** Before close(): what a look tried out goes back while the app is still there. Not later than `ms`: then the next start does it. */
    async home(ms = 3000) {
      leaving = true; let before = true; void afterwards(() => { before = false; }); const mine = () => [...runs.values()].filter(looking); for (const run of mine()) { const g = open.get(run.id); g.anew = true; if (working === run) halt(run, g); else soon(run); }
      for (const end = Date.now() + ms; (before || mine().length || owed.size) && Date.now() < end;) await new Promise(r => setTimeout(r, 20));
    },
    close() { if (!rows.failed && !closed) quiet('close', () => rows.tx(() => { for (const run of runs.values()) rows.putRun({ ...run, clean: true }); })); closed = true; clearTimeout(timer); points?.close(); rows.close(); },
  };
  load(); if (rows.failed) { timer = setTimeout(again, 60_000); timer.unref?.(); }
  return chain;
}
