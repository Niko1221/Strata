/**
 * A look for the next goal, when the list is done and the person wants the app to go on (run.seek: 'look', or 'better' = also without a test), and a second look at a goal of the person that was reached. Files and
 * programs answer, never the model. openLook() and guardOf() live in the Harness; what the end of a look or of a goal means for the next choice, in the host.
 */
import { isTestSide } from './check-runner.mjs';
import { asking, CODE, nameOnly as onlyName, ownCommand, PACKS } from './goal-gate.mjs';

export const LOOKS = 2, MISSED = 5, UNOPENED = 10, STEPS = 25, TRIES = 5;      // empty looks in a row, found goals in a row that were not reached, versions that the app made by itself and nobody opened: then the run rests; steps of a look; commands that it runs before "nothing" is believed
export const REST = { nothing: 'Nothing more was found', missed: 'The last five goals that the app found were not reached', unopened: '10 versions wait for your look', auto: 'The app looks for improvements only in Auto', unsaved: 'Without saved versions the app looks for nothing' };
const UNREAD = /^\s*(?:Syntax|Indentation|Tab)Error\b.*/m, TEXTS = /\.(?:md|markdown|txt|rst|adoc|tex|docx?|odt|rtf)$/i, MANY = 40;
/** Which angles fit: three texts for one file of code = a folder of texts. */
export const kindOf = paths => { const code = paths.filter(p => CODE.test(p)).length, texts = paths.filter(p => TEXTS.test(p)).length; return code && code * 3 >= texts ? 'work' : 'text'; };

const WHOLE = /[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/;          // written without spaces: pairs of signs stand for words
const words = s => new Set(String(s ?? '').toLowerCase().split(/[^\p{L}\p{N}]+/u).flatMap(w => (WHOLE.test(w) ? Array.from({ length: Math.max(1, w.length - 1) }, (_, i) => w.slice(i, i + 2)) : w.length > 2 || /\d/.test(w) ? [w] : [])));
/** The same goal again: the same failure, or 8 of 10 words. */
export function sameGoal(x, rows) {
  const a = words(x.goal);
  return rows.find(r => (x.key && r.key === x.key) || (() => { const b = words(r.text), hit = [...a].filter(w => b.has(w)).length; return a.size > 0 && hit / Math.max(a.size, b.size) >= 0.8; })()) ?? null;
}
/** The command of the app for these test files, as they are saved in version n. */
async function commandFor(saves, n, tests) {
  const at = new Map(await saves.list(n)), files = [...PACKS, ...tests].filter(f => at.has(f)), texts = new Map(await saves.texts([...new Set(files.map(f => at.get(f)))])); return ownCommand(tests, f => texts.get(at.get(f)) ?? null);
}
/** The tests that are there before the look: they stay green, also when no goal has named them. */
export async function guardOf(saves, base) { const tests = (await saves.list(base)).map(([p]) => p).filter(p => isTestSide(p) && CODE.test(p)); return tests.length && tests.length <= MANY ? commandFor(saves, base, tests) : null; }

/**
 * saves: as in the gate; saves.restore = the act clear of goal-checkpoint.mjs. rows = [{ text, key }] of goals that were reached, refused or taken back.
 * claim() gives { again: text key } once per broken rule, three in all, { none: reason }, or { goal, check, before, nameOnly }. tried = commands that this look ran.
 */
export function openLook({ saves, base, root, rows = [], free = false, nameOnly = 0 }) {
  const said = new Set(), no = (key, data = {}) => (!said.has(key) && said.size < 3 ? (said.add(key), { again: key, data }) : { none: key, data });
  return async function claim(args, { run: start, tried = 0 }) {
    const run = asking(start), goal = String(args.goal ?? '').replace(/\s+/g, ' ').trim().slice(0, 600), path = String(args.test_file ?? '').trim().replace(/\\/g, '/').replace(/^\.\//, '');
    if (!goal || /^(?:nothing|none|n\/a|-)\W*$/i.test(goal)) return tried >= TRIES ? { none: 'nothing' } : no('untried', { tried });
    await saves.save(-2, { note: 'look' });
    const added = (await saves.compare(base, -2)).filter(d => d.who !== 'person' && d.kind === 'new').map(d => d.path), keep = path ? added.find(p => p.toLowerCase() === path.toLowerCase() || path.toLowerCase().endsWith('/' + p.toLowerCase())) : null;
    if (path ? !keep : !free) return no('file', { path }); if (sameGoal({ goal }, rows)) return no('known');
    const usual = keep && await commandFor(saves, -2, [keep]), command = usual || (keep && String(args.command ?? '').trim().slice(0, 300)) || null; if (keep && !command) return no('command');      // a project may have a test program of its own: then the model names the command
    const names = t => t.replace(/\\/g, '/').split(/[^\p{L}\p{N}_./-]+/u).some(w => [keep, keep.replace(/^.*\//, ''), keep.replace(/^.*\/|\.\w+$/g, '')].includes(w.replace(/^\.\/|[.:]+$/g, '')));
    // First everything but the test goes back, also a repair that the model could not leave: the test is asked in the folder in which the goal will start.
    const back = await saves.restore(base, { but: keep ? [keep] : [] }); if (back && !back.ok) return { none: 'held', data: back }; if (!command) return { goal, check: null, before: null, nameOnly: false };
    const b = await run(command, root, { quick: true }); if (b.state === 'unknown') return no('cannot', b); if (b.state === 'passed') return no('green'); if (!usual && !names(command) && !names(b.text)) return no('command');      // it runs something else
    const gone = added.find(p => p !== keep && !p.endsWith('/') && b.text.replace(/\\/g, '/').includes(p.replace(/^.*\//, ''))); if (gone) return no('alone', { path: gone });      // it needs another new file
    const again = await run(command, root, { quick: true }); if (again.state !== 'failed' || again.key !== b.key) return no('unsteady');
    if (sameGoal({ goal, key: b.key }, rows)) return no('known');
    const absent = onlyName(b); if (!absent && UNREAD.test(b.text) && b.text.replace(/\\/g, '/').includes(keep)) return no('cannot', { first: UNREAD.exec(b.text)[0] });   // a test that its program cannot read is red for ever
    return absent && nameOnly >= 2 ? no('name') : { goal, check: command, before: b, nameOnly: absent };
  };
}

// ---- the host. `run` is the row of the run; what is given back goes into it.
/** After a look. */
export const looked = (run, found) => ({ angle: (run.angle ?? 0) + 1, looks: found ? 0 : (run.looks ?? 0) + 1 });
/** After a goal. One of the person starts the count anew. A repair does not: an unsteady check would keep the run awake for ever. A found goal that changed only tests is no gain. */
export function counted(run, g) {
  if (!run.seek || g.by === 'repair' || g.of) return {}; if (g.by !== 'look') return { looks: 0, missed: 0 };
  return g.state === 'reached' && (run.seek === 'better' || g.files.some(f => !isTestSide(f))) ? { looks: 0, missed: 0, nameOnly: g.nameOnly ? (run.nameOnly ?? 0) + 1 : 0 } : { missed: (run.missed ?? 0) + 1 };
}
/** Nothing is left to do: why the run rests, or null = it looks. goals = the ended ones, newest last. opened = the person used Show at it. */
export function restsFor(run, goals) {
  const last = goals.findLastIndex(g => g.opened || g.gone);
  return run.opts?.mode !== 'bypass' ? REST.auto : (run.looks ?? 0) >= LOOKS ? REST.nothing : (run.missed ?? 0) >= MISSED ? REST.missed : goals.slice(last + 1).filter(g => g.n && g.by === 'look' && !g.of).length >= UNOPENED ? REST.unopened : null;
}
/** A resting run goes on with one look. When that one finds nothing, it rests again. */
export const WOKEN = { looks: LOOKS - 1, missed: 0 };
