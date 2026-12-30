/**
 * The one gate of a goal. It asks files and programs, never the model, and gives one of:
 *   { no, data }                     not yet: which text the model gets (goal-texts.mjs)
 *   { ok: true, label, why, ... }    the goal is reached. label: proved | own | broke | look
 *   { end: 'cannot', data }          the check of this goal cannot run on this computer
 * It throws when the check was stopped (STOPPED) or a saved file is damaged (DAMAGED): the goal stays claimed.
 * All is asked about version -2, the claimed state. What the person changed is no work of the goal.
 */
import { mkdirSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { readdir, rmdir, unlink } from 'node:fs/promises';
import { join, posix, resolve, sep } from 'node:path';
import { against, farScripts, isTestSide, makeSide, parseCommand, scriptText } from './check-runner.mjs';
import { speaker, speaksOf } from './goal-given.mjs';
import { hash } from 'node:crypto';
import { quote } from './goal-texts.mjs';

const SIDE_MS = 600_000, OLD_MS = 120_000, LATEST = 5;      // all side runs of one claim, the checks of earlier goals
export const CODE = /\.(?:[cm]?[jt]sx?|py|go|rs|java|kt|cs|c|cc|cpp|h|hpp|rb|php|swift|vue|svelte|html?|css|scss|sql|sh|ps1|lua|dart)$/i;
const ASSERTS = /(?:from|import|require\()\s*['"]?(?:node:)?assert\b/;
const RUNNER = /^(?!.*(?:import\.meta|__filename)).*process\.argv\[1\]|process\.getBuiltinModule|NODE_TEST_CONTEXT|\bassert(?:\.\w+)+\s*=[^=]|# (?:tests|pass|fail) \d/;
const HUSH = /eslint-disable/;
/** Tests in the source itself: Rust, a doctest. */
const INLINE = /#\[cfg\(test\)\][\s\S]*|(?:^[ \t]*>>>.*\n)+(?:^(?![ \t]*(?:>>>|"""|'''))[ \t]*\S.*\n)*/gm;
const QUIT = /\bprocess\.exit\(\s*0?\s*\)/;
/** A test that may be red and green in turns: chance, the clock, the network. */
const LUCK = /random|\buuid|\bDate\b|hrtime|performance\b|perf_counter|\btime\.|sleep|setTimeout|\bfetch\b|https?:\/\//i;
const LIBRARY = /(?:^|\/)unittest(?:\.\w+)?$/, SETTINGS = /(?:^|\/)(?:vite\.config\.\w+|pyproject\.toml|setup\.cfg|tsconfig[^/]*\.json|Makefile|\.npmrc|\.(?:nyc|c8)rc(?:\.\w+)?|(?:nyc|c8|ava|tap)\.config\.\w+|\.taprc|\.coveragerc|\.?codecov\.ya?ml|\.?(?:eslint|biome|stylelint|prettier|ruff|flake8|mypy|golangci)(?:rc|ignore)?(?:\.\w+)*)$/i;
/** Folders of the work itself. */
const PRODUCT = /(?:^|\/)(?:src|lib|app|source|packages?|public)\//i;
const VALUE = /^-(?:[rCWX]|-(?:require|import|loader|env-file|conditions))$/;      // a flag with a value behind it
/** The word before: what stands behind one of STARTS is a program. */
const starter = (i, all) => (all.slice(0, i).findLast((x, k) => x[0] !== '-' && !VALUE.test(all[k - 1])) ?? '').replace(/^.*[\\/]|\.exe$/g, ''), STARTS = /^(?:node|tsx|ts-node|bun|deno|py(?:thon)?[\d.]*|ruby|php|perl|lua|(?:ba|z)?sh|pwsh|powershell|run)$/;
/** The files that a word of a command can mean. Only a loader finds a file without its ending; for any other program `src` and `.` are folders. */
const wordFiles = (word, i, all) => {
  const w = word.replace(/\\/g, '/').replace(/\/$/, ''), d = w.replaceAll('.', '/'), by = starter(i, all);
  return [w, ...(/^(?:node|tsx|ts-node|bun)$/.test(by) && !all.slice(0, i).includes('--test') ? [w + '.js', w + '/index.js'] : []), ...(all[i - 1] === '-m' && /^py(?:thon)?[\d.]*$/.test(by) ? [d + '.py', d + '/__main__.py'] : [])];
};
/** The files that a word of a text can mean, also an import: '../src/calc', `tests.test_new`. */
const textFiles = word => { const w = word.replace(/\\/g, '/').replace(/\/$/, ''), d = w.replaceAll('.', '/').replace(/\/{2,}/g, '/').replace(/^\//, ''); return [w, ...['.js', '.mjs', '.cjs', '.ts', '.tsx', '.jsx', '/index.js', '/index.mjs', '/index.cjs', '/index.ts'].map(e => w + e), d + '.py', d + '/__main__.py']; };
/** What the command or the script behind it names; starts = what it runs. */
export function namedBy(command, all, packageJson = '') {
  const p = parseCommand(command), words = [...(p.argv ?? []), ...scriptText(command, packageJson).split(/[\s"'`=&|;(),]+/)].filter(Boolean);
  const of = pick => new Set(words.flatMap((w, i) => (pick(i) ? wordFiles(w, i, words) : [])).map(f => posix.join(p.dir ?? '.', f)).filter(f => all.has(f)));
  return { words, named: of(() => true), starts: of(i => !i || words[i - 1].endsWith(':') || STARTS.test(starter(i, words))) };      // `check: ./check.sh` is a line of scriptText
}
/** A judge of the work, by a whole word of its name: checkAll, not checkout or spellcheck. */
export const judging = f => /(?:^|[^a-z])(?:[Tt]est|[Ss]pec|[Vv]erify|[Bb]ench(?:mark)?|(?:[Tt]ype)?[Cc]heck|(?:es)?[Ll]int)(?:er|s)?(?![a-z])[^/]*$/.test(f) && !PRODUCT.test(f);
const ABSENT = /does not provide an export|Cannot find (?:module|name)|ERR_MODULE_NOT_FOUND|ImportError|ModuleNotFoundError|is not (?:a function|defined)|has no attribute|undefined: |unresolved import/;
/** Red only because a name is new: that proves nothing. */
export const nameOnly = r => { const t = [r?.first, r?.excerpt, r?.text].join('\n'); return ABSENT.test(t) && !/AssertionError|^E\s+assert/m.test(t); };

/** The command for new test files. None for a runner (describe, expect) that package.json does not name. */
export function ownCommand(files, read) {
  const pick = re => files.filter(f => re.test(f)), js = pick(/[._-](?:test|spec)\.[cm]?[jt]sx?$/i), py = pick(/(?:^|\/)test_[^/]+\.py$|_test\.py$/i), go = pick(/_test\.go$/i);
  const all = list => list.map(f => (f[0] === '-' ? './' + f : f)).map(f => (/\s/.test(f) ? `"${f}"` : f)).join(' ');
  if (js.length) {
    const lib = ['vitest', 'jest', 'mocha'].find(n => new RegExp(`"${n}"\\s*:`).test(read('package.json'))); if (lib) return `${lib}${lib === 'vitest' ? ' run' : ''} ${all(js)}`;
    return js.every(f => /\.[cm]?js$/i.test(f) && !(/\b(?:describe|it|test|expect)\s*\(/.test(read(f)) && !/node:test/.test(read(f)))) ? `node --test ${all(js.map(f => f.replace(/[[\]]/g, '[$&]')))}` : null;
  }
  if (py.length) return `python -m ${/pytest/.test(PACKS.map(read).join('\n')) || read('conftest.py') || py.some(f => !/unittest/.test(read(f) ?? 'unittest')) ? 'pytest' : 'unittest'} ${all(py)}`;
  return go.length ? `go test ./${go[0].includes('/') ? go[0].replace(/\/[^/]*$/, '') : ''}` : null;
}
/** Three short names: a reason that is cut as a whole is no sentence of the word lists any more. A name begins with file and group, so its end stays. */
const few = names => names.slice(0, 3).map(n => { const t = quote(n, 1000); return t.length > 50 ? '…' + t.slice(-49).toWellFormed() : t; }).join(', ');
/** "1 failing test now passes: adds", "2 failing tests now pass: adds, sums. Still red, as before: divides". */
export const passNow = (names, red = []) => `${names.length} failing ${names.length > 1 ? 'tests now pass' : 'test now passes'}: ${few(names)}${red.length ? `. Still red, as before: ${few(red)}` : ''}`;
export const PACKS = ['package.json', 'pyproject.toml', 'requirements.txt', 'requirements-dev.txt', 'pytest.ini', 'setup.cfg', 'conftest.py'];

/** The first line of a failure with its numbers, without times: "27 missing" is not "8 missing", "after 1003 ms" is "after 998 ms". */
export const said = r => String(r?.first ?? '').replace(/\d+(?:[.:]\d+)*\s*(?:ms|s|sec|seconds?|min)\b/gi, '#').replace(/\b\d{1,2}:\d{2}(?::\d{2})?\b|0x[0-9a-f]+/gi, '#').replace(/\s+/g, ' ').trim();
/**
 * Nothing is worse. Is it progress since the start of this session (level)? Counts decide, else the first line with its numbers.
 * The same line: one more part when the session ended by its limits (full), but not two in a row (stand).
 */
export function progress(level, last, { full = false, stand = false } = {}) {
  if (!last || last.state === 'passed') return { progress: true, stand: false };
  if (level?.state === 'passed') return { progress: false, stand: false };
  if (last.state === 'unknown') return { progress: !stand || level?.state !== 'unknown', stand: true };      // no answer in two sessions in a row: the model cannot repair it
  if (level?.state !== 'failed') return { progress: true, stand: false };
  if (level.tests && last.tests) return { progress: last.tests.fail < level.tests.fail, stand: false };
  if (said(level) !== said(last)) return { progress: true, stand: false };
  return { progress: full && !stand, stand: true };
}

// ---- the parts that the gate without saves (plain-gate.mjs) asks too
export const altered = m => `${m.file}, which checks this goal, was changed${m.n ? ` by goal ${m.n}` : ''}`;
export const UNSURE = 'Nobody can tell if this test was red before';
const OLD_TOO = 'The check passes on the old files too, so something else made it green', NOT_AGAIN = 'The check could not be asked again beside the project', redAlone = r => `The saved files alone do not pass the check: ${r.first}`;
export const asking = run => async (...a) => { const r = await run(...a); if (r?.cause === 'stopped') throw Object.assign(new Error('The check was stopped.'), { code: 'STOPPED' }); return r; };
const refusal = r => ({ no: r.state === 'failed' ? 'red' : 'cannot', data: r });
/** No file was changed. */
export async function untouched({ command, before }, ask, root) { const r = command && before?.state !== 'passed' ? await ask(command, root, { claim: true }) : null; return { r, no: r && r.state !== 'passed' && r.cause !== 'off' ? refusal(r) : { no: 'idle' } }; }
/**
 * r = the answer of the check, else of the goal's new test (own); cmp = against the start; out = the gate says this.
 * blind = why there is no check: that of the project could not run at the start either, or the command of the app does not fit the new test. Said once.
 */
export async function checked({ command, all, before }, own, ask, root, once) {
  const go = c => ask(c, root, { claim: true }), no = r => ({ out: refusal(r) }); let r = command ?? own ? await go(command ?? own) : null, blind = null;
  if (r?.cause === 'off') return { r: null, blind: r.first, cmp: null };      // the person lets the app start no program: that never keeps a goal from ending
  if (r?.state === 'unknown' && command) {
    if (all || before?.state !== 'unknown') return r.fixable ? no(r) : { out: { end: 'cannot', data: r } };
    if (r.fixable && once('cannot')) return no(r); blind = r.first; r = own && own !== command ? await go(own) : null;
  }
  const alone = blind || !command;
  if (r && alone && (r.state === 'unknown' || (r.state === 'failed' && nameOnly(r) && /ModuleNotFoundError|Cannot find package/.test(r.text)))) { if ((r.fixable || r.state === 'failed') && once('own')) return no(r); blind ??= r.first; r = null; }
  const cmp = r && against(before, r); return r?.state === 'failed' && (all || alone || !cmp.known || cmp.worse.length) ? no({ ...r, worse: cmp.worse }) : { r, blind, cmp };
}
/**
 * An earlier check without its tests that are gone (lost): rest = its command, null when its program or all of its tests are gone. What package.json still names is not gone.
 */
export function remains(c, root) {
  const bare = a => a.replace(/^["']|["']$|::.*$/g, '').replace(/\[([[\]])\]/g, '$1'), test = f => isTestSide(f.replace(/[\\/]*$/, CODE.test(f) ? '' : '/x')), files = (parseCommand(c).argv ?? []).slice(1).map(bare).filter(f => !/^-|[*?{]/.test(f) && (CODE.test(f) || (/[\\/]/.test(f) && test(f))));
  const lost = files.filter(f => { try { const p = resolve(root, folder(c), f); if (!statSync(p).isDirectory() || readdirSync(p).length) return false; } catch { /* gone */ } try { return !readFileSync(join(root, pack(c)), 'utf8').includes(CODE.test(f) ? posix.basename(f) : f); } catch { return true; } });
  const left = files.filter(f => test(f) && !lost.includes(f)).length, whole = !lost.length || (!lost.some(test) && lost[0] !== files[0]); return { lost, rest: whole ? c : (!test(files[0]) && lost[0] === files[0]) || !left ? null : c.match(/"[^"]*"|'[^']*'|\S+/g).filter(w => !lost.includes(bare(w))).join(' ') };
}
/** The first earlier check that broke, or that the project keeps from running. before = it was red already: only a new red test counts. blind gets those that cannot be asked, and with `his` (a file that the person changed meanwhile) the red ones: then nobody refuses the goal for it. */
export async function broken(old, { command: own, whose }, ask, root, blind, his = null) {
  for (const { command, before } of old) if (command !== own) {
    const { rest, lost } = remains(command, root); if (rest !== command) blind.push(whose?.[command] ? `The check of goal ${whose[command]} is gone: ${lost[0]}` : `The program of an earlier check is gone: ${command}`); if (!rest) continue;
    const r = await ask(rest, root), worse = before && r.state === 'failed' ? against(before, r).worse : null; if (worse && !worse.length) continue;
    const red = r.state === 'failed' || (r.state === 'unknown' && r.fixable && !/^missing-(?:script|file)$/.test(r.cause));
    if (red && !his) return { no: 'old', data: { check: rest, ...r, ...(worse && { worse }) } }; if (red) blind.push(meanwhile(his, rest)); else if (r.state === 'unknown') blind.push(`An earlier check could not run: ${command}`);
  }
  return null;
}
const meanwhile = (file, c) => `You changed ${file} meanwhile, and this check is red: ${c}`;
/** Red as before the goal, or nobody can tell. */
export const leftover = (r, cmp, once) => { const doubt = cmp?.doubt.length ? cmp.doubt : undefined; return r?.state === 'failed' && once(doubt ? 'doubt' : 'left') ? { no: 'left', data: { ...r, doubt } } : null; };
export const worsened = (before, last) => (last?.state === 'failed' && (before?.state === 'passed' || against(before, last).worse.length) ? { no: 'red', data: last } : null);
/** A changed file that its own program cannot read. read, was = its text now and before. */
export async function unreadable(files, read, was, ask, root) {
  const json = (t, strict) => { try { JSON.parse(t.replace(/^\ufeff/, '')); return null; } catch (e) { return strict && /^\s*(?:\/\/|\/\*)/m.test(t) ? null : e.message; } };
  for (const f of files.slice(0, 10)) {
    const t = read(f); if (t === null) continue;
    if (/\.json$/i.test(f)) { const e = !/(?:^|\/)[jt]sconfig[^/]*$/i.test(f) && json(t, true), old = e && was(f); if (e && (old === null || !json(old))) return { file: f, first: e }; continue; }
    const c = /\.[cm]js$/i.test(f) ? 'node --check' : /\.py$/i.test(f) ? 'python -m py_compile' : null; if (!c) continue;
    const r = await ask(`${c} "${f}"`, root, { quick: true }); if (r.state === 'failed') return { file: f, first: r.first };
  }
  return null;
}
/**
 * Which checks of earlier goals guard the next one. checks: [{ command, ms, at }], newest last, at = the goal that they guarded last.
 * All in two minutes, else the five latest, then the longest unchecked; the longest unchecked one always. unrun = the rest.
 */
export function earlier(checks) {
  const by = (a, b) => (a.at ?? 0) - (b.at ?? 0), pick = new Set(); let ms = 0; const take = c => { pick.add(c); ms += c.ms ?? 0; };
  for (const c of [...checks.slice(-LATEST).reverse(), ...checks.slice(0, -LATEST).sort(by)]) if (ms + (c.ms ?? 0) <= OLD_MS) take(c);
  const left = checks.filter(c => !pick.has(c)).sort(by); if (left.length) take(left.shift());
  return { old: [...pick].map(c => c.command), unrun: left.map(c => c.command) };
}

/** Removes a side folder in small steps, which do not hold the thread. A link is removed, never followed. */
async function drop(dir) { try { await Promise.all((await readdir(dir, { withFileTypes: true })).map(e => (e.isDirectory() && !e.isSymbolicLink() ? drop(join(dir, e.name)) : unlink(join(dir, e.name))))); await rmdir(dir); } catch { /* a program still holds it: a later look removes it */ } }

export const folder = c => { const d = parseCommand(c).dir ?? '.'; return d === '.' ? '' : d + '/'; }, pack = c => folder(c) + 'package.json';      // of `cd folder && program`
const PACK = /(?:^|\/)package\.json$/;
export const cases = t => (t ?? '').match(/^(?!\s*(?:\/\/|#)).*?(?:\b(?:(?:test|it)\s*\(|def test|func Test)|@Test\b)/gm)?.length ?? 0;      // the tests that a file holds
const part = (text, keys) => { try { return JSON.stringify(Object.entries(JSON.parse(text) ?? {}).filter(([k]) => keys.test(k))); } catch { return ''; } }, RUNS = /^(?:jest|vitest|mocha|ava|tap|nyc|c8)$/;      // the parts of package.json that set up a runner, or how much must be covered
/** What a text names, seen from the given folders. under(file) = the named folder in which it lies. */
function namedIn(text, have, ...from) {
  const words = [...new Set(text.split(/[\s"'`=&|;(),]+/))].filter(w => /\w/.test(w)).flatMap(w => from.map(d => posix.join(d, w.replace(/\\/g, '/')))), dirs = new Set(words.map(w => w.replace(/\/$/, '')));
  return { files: new Set(words.flatMap(textFiles).filter(f => have.has(f) && !PACK.test(f))), under: f => { do f = posix.dirname(f); while (f !== '.' && !dirs.has(f)); return f === '.' ? null : f; } };
}
/** The same for a command that starts tests: also tests.test_new.A.test_one and file::test. */
export const testsIn = (command, have) => { const bare = command.replace(/::\S*/g, ''), cut = t => t.replace(/\.\w+(?=\s|$)/g, ''); return namedIn([bare, cut(bare), cut(cut(bare))].join(' '), have, folder(command)); };
/** The programs of the checks: path -> the folder it starts in. Work, unless it is a judge: what only an earlier check starts (`node src/cli.mjs`), and what the check only gets (`node check.mjs story.md`) when the goal names it. That is what the rest is compared with, though, when its name or the goal says so, or when the check looks at another file too, or may (the goal names one). A document to which lines were only added stays work (cut = it lost one). */
const DOCUMENT = /\.(?:md|markdown|rst)$/i, GIVEN = /(?:^|[^a-z])(?:expect|want|gold(?:en)?\b|snap(?:shots?)?(?![a-z])|fixture|baseline|approved|reference\b(?!.*\.(?:md|markdown|rst)$))/i;
/** "exactly like total.txt", "what docs/format.md says": the goal takes this file as given. */
const modelled = (words, f) => new RegExp(`\\b(?:(?<!(?:\\bwould|['’]d)\\s+(?:(?:really|also|just)\\s+)?)like|match(?:es)?|equals?|same as|identical to|compared (?:to|with)|against|what|as (?:in|described in)|(?:described|given|defined|specified|required) (?:in|by)|according to|follow(?:s|ing)?|per)\\s+(?:(?:the|file|in)\\s+)*["'\`]?(?:[\\w.-]*[\\\\/])*${RegExp.escape(posix.basename(f))}(?![\\w-])`, 'i').test(words ?? '');
function madeOf(main, commands, read, have, words, cut) {
  const all = new Map(), says = speaker(words); for (const c of commands) { const { named, starts } = namedBy(c, have, read(pack(c)) ?? ''), sees = new Set([...named, ...(c === main ? [...starts].flatMap(p => reads(p, read, have, folder(c))) : [])].filter(f => !starts.has(f) && !PACK.test(f)));
    for (const f of named) if (!PACK.test(f) && ((c === main && (starts.has(f) || !says(f) || (!PRODUCT.test(f) && (!DOCUMENT.test(f) || cut(f)) && (sees.size > 1 || [...have.keys()].some(x => x !== f && says(x) && !starts.has(x) && !PACK.test(x) && !isTestSide(x)))) || (GIVEN.test(f) && !(PRODUCT.test(f) && CODE.test(f))) || modelled(words, f))) || isTestSide(f) || judging(f))) all.set(f, folder(c)); } return all;
}
const WORDS = /\.(?:md|markdown|txt|rst)$/i, FOLDER = /readdir|opendir|listdir|scandir|iterdir|\bglob|\bwalk/i;
/** A program without what only speaks: comments, and the names of tests. */
const acts = text => text.replace(/\/\*[\s\S]*?\*\/|"""[\s\S]*?"""|^\s*(?:\/\/|#|\*).*$|\s(?:\/\/|#)\s.*$/gm, '').replace(/\b(?:test|it|describe)(?:\.\w+)*\s*\(\s*(["'`])(?:\\.|(?!\1)[^\\])*\1/g, '');
const reads = (p, read, have, from) => [...namedIn(acts(read(p) ?? ''), have, posix.dirname(p), from).files];      // the files that a program names
/**
 * What the old tests and programs of a check (asks) compare with: data named beside code, if the product does not read it; a second program and the folder of the
 * first, if the work lies elsewhere; code that asserts, unless a test names it alone; a file of words (README.md) only when it is opened.
 */
async function yardsticks(asks, changed, have, read, load) {
  const all = new Set(changed.filter(f => CODE.test(f) && !PRODUCT.test(f) && ASSERTS.test(read(f)))), at = posix.dirname, words = changed.filter(f => !PRODUCT.test(f)).flatMap(f => f.replace(/\.\w+$/, '').split('/'));
  for (const [i, [p, from]] of asks.entries()) {
    if (i % 50 === 0) await load(asks.slice(i, i + 50).map(a => a[0]));      // in steps, so that the thread stays free
    const text = read(p) ?? '', test = isTestSide(p, text); if (test && !words.some(w => text.includes(w))) continue;
    const { files, under } = namedIn(text, have, at(p), from);
    let read_ = null; const opens = f => { const { files, under } = read_ ??= namedIn(acts(text), have, at(p), from); return files.has(f) || (FOLDER.test(text) && under(f)); };
    const code = [...files].filter(f => f !== p && CODE.test(f)), work = code.filter(c => PRODUCT.test(c)), inside = f => f.startsWith(at(p) + '/');
    for (const f of changed) if (f !== p && !(PRODUCT.test(f) && (test || CODE.test(f)))) {
      if (CODE.test(f)) { if (test) { if (files.has(f) && !work.length) all.delete(f); } else if ((files.has(f) && work.length) || (inside(f) && code.some(c => !inside(c)))) all.add(f); }
      else if (code.length && (WORDS.test(f) ? opens(f) : files.has(f) || under(f))) { await load(work); if (!work.some(c => [posix.basename(f), f.replace(/[^/]*$/, '') || f].some(n => read(c)?.includes(n)))) all.add(f); }
    }
  }
  return all;
}
/**
 * Which changed files do earlier checks compare with: what their command, their programs and the helpers of these get, name, or find in a folder that they name.
 * Not what the product itself reads (seen from the folder of the check, or of its package), and code only when it holds nothing but data: the rest may be the work.
 */
const holdsData = (f, text) => !CODE.test(f) || GIVEN.test(f) || !/\b(?:function|class|def|import|require)\b|=>/.test(acts(text ?? ''));
async function given(checks, changed, have, read, load) {
  const all = new Set(), data = f => holdsData(f, read(f));
  for (const { from, words, named, starts } of checks) {
    const work = f => PRODUCT.test((f.startsWith(from) ? f.slice(from.length) : f).replace(/^(?:packages|apps)\/[^/]+\//i, ''));
    const seen = new Set([...named, ...changed.filter(namedIn(words.join(' '), have, from).under)]);
    for (let next = [...starts], i = 0; next.length && i < 3; i++) {
      next = next.filter(p => !work(p)); await load(next); const found = next.flatMap(p => { const t = acts(read(p) ?? ''), { files, under } = namedIn(t, have, posix.dirname(p), from); return [...files, ...(FOLDER.test(t) ? changed.filter(under) : [])]; });
      next = [...new Set(found)].filter(f => !seen.has(f)); for (const f of next) seen.add(f); next = next.filter(f => CODE.test(f));
    }
    for (const f of changed) if (seen.has(f) && !starts.has(f) && !work(f) && data(f)) all.add(f);
  }
  return all;
}

/**
 * `run(command, folder, { quick, ms })` starts a check (quick = no repeat, ms = limit).
 * goal: { command, all, own, before, person, packs, said: Set }. all = every test must be green. own = the model wrote the check. person = false: the app set it.
 * old: [{ command, before }] checks that were green at the start of this goal (else `before`) and must stay so. proof = false: nothing runs in side folders.
 * goal.moved: [{ file, n, hash }] what the check stands on and somebody else changed since the person gave the goal (goal-given.mjs). hash = what it was: the same again at the end is no change.
 */
export function openGate({ saves, base, root, work, goal, old = [], run, proof = true, clock = Date.now }) {
  const ask = asking(run), commands = [...new Set([goal.command, ...old.map(o => o.command)].filter(Boolean))]; let side = 0, used = 0;
  const look = async () => {
    for (const n of await readdir(work).catch(() => [])) if (/^side-[\d-]+$/.test(n) && Date.now() - n.split('-')[2] > 3_600_000) await drop(join(work, n));      // left by a crash; a younger one can belong to a claim of another window
    await saves.save(-2);
    const start = new Map(await saves.list(base)), now = new Map(await saves.list(-2)), diff = await saves.compare(base, -2);
    const texts = new Map(), load = async (files, ...at) => { for (const [h, t] of await saves.texts([...new Set(files.flatMap(f => [start, ...at].map(m => m.get(f))))].filter(h => h && !texts.has(h)))) texts.set(h, t); };
    await load([...diff.map(d => d.path).filter(p => CODE.test(p) || (DOCUMENT.test(p) && speaksOf(goal.text, p)) || (goal.command ? PACK : /\.json$/i).test(p)), ...PACKS, ...commands.map(pack)], now);
    const at = (map, f) => texts.get(map.get(f)) ?? null, was = f => at(start, f), is = f => at(now, f), have = new Set([...start.keys(), ...now.keys()]), cut = f => { const now = new Set((is(f) ?? '').split(/\r?\n/)); return (was(f) ?? '').split(/\r?\n/).some(l => l.trim() && !now.has(l)); }, judge = namedBy(goal.command ?? '', start, was(pack(goal.command ?? '')) ?? '').starts; await load([...judge]);
    const made = madeOf(goal.command, commands, was, start, goal.text, cut), side = p => isTestSide(p, was(p) ?? is(p)) && !(judge.size && !start.has(p) && goal.text && speaksOf(goal.text, p)),      // a new test file that the goal asks for by name is its work, when a program of the project judges it
       own = new Set([...namedBy(goal.command ?? '', new Set(diff.filter(d => d.kind === 'new' && d.who !== 'person').map(d => d.path)), is(pack(goal.command ?? ''))).starts].filter(f => !side(f))), tests = p => side(p) || made.has(p) || own.has(p);      // own = the check starts them, and this goal wrote them
    const asks = m => [...m].filter(([p]) => !side(p) && CODE.test(p) && !PRODUCT.test(p)), others = diff.map(d => d.path).filter(f => !tests(f));
    const old = others.some(f => start.has(f) && !PRODUCT.test(f) && (!CODE.test(f) || ASSERTS.test(was(f)))) ? [...start.keys()].filter(f => isTestSide(f) && CODE.test(f)).map(f => [f, folder(goal.command ?? '')]) : [];      // read only when old data or a helper was changed
    const strong = await yardsticks([...asks(made), ...old], others, have, was, load);
    const before = commands.filter(c => c !== goal.command).map(c => ({ from: folder(c), ...namedBy(c, start, was(pack(c)) ?? '') })), gets = await given(before, diff.map(d => d.path), start, was, load);
    const mine = [], bent = [], added = [], person = []; let loud = false;      // loud = the goal changed an old test, not only a check its own data
    for (const d of diff) {
      const old = d.kind !== 'new', check = d.who === 'check';      // what a check writes is no work, but an old test that changes then is looked at
      if (d.who === 'person' || (check && !(old && tests(d.path)))) { now.has(d.path) ? start.set(d.path, now.get(d.path)) : start.delete(d.path); if (d.who === 'person' && side(d.path)) person.push(d.path); continue; }
      if (!check) mine.push(d); if (tests(d.path)) { if (old) { bent.push(d.path); loud ||= !check; } else added.push(d.path); }
    }
    /** Each package.json in which this goal changed what the command runs. */
    const changed = c => [...(scriptText(c, was(pack(c))) !== scriptText(c, is(pack(c))) ? [pack(c)] : []), ...(farScripts(c, was(pack(c))) ? mine.map(d => d.path).filter(p => PACK.test(p) && start.has(p) && part(was(p), /^scripts$/) !== part(is(p), /^scripts$/)) : [])];
    const scripts = commands.filter(c => changed(c).length), hard = [...bent, ...scripts].some(x => side(x) || judging(x)); for (const p of new Set(scripts.flatMap(changed))) { bent.push(p); loud = true; }
    const theirs = diff.filter(d => d.who === 'person').map(d => d.path);
    const programs = [...new Map([...made].filter(([p]) => CODE.test(p)).concat(old))];      // what asks, and the folder that it starts in
    return { mine, own, load, have, programs, his: theirs.find(f => CODE.test(f)) ?? theirs[0] ?? null, start, now, was, is, tests, side, judge, strong, gets, hard, blind: [], bent, added, loud, person, code: mine.some(d => !tests(d.path)), fresh: mine.map(d => d.path).filter(p => side(p) && now.has(p)) };
  };
  /** Lays each state into a folder of its own for use(). null = no room. The check runner knows the folders by their digits. */
  const laid = async (states, use) => {
    const dirs = states.map(() => join(work, `side-${process.pid}-${Date.now()}-${side++}`));
    try { mkdirSync(work, { recursive: true }); for (const [i, files] of states.entries()) await makeSide({ root, side: dirs[i], files, lay: saves.lay }); return await use(...dirs); }
    catch (e) { if (['DAMAGED', 'STOPPED'].includes(e.code) || e.name === 'AbortError') throw e; return null; } finally { for (const d of dirs) await drop(d); }
  };
  /** Several commands in one side folder. An answer is null when the clock is used up, or would be by this check. */
  const beside = async (files, list) => {
    const out = list.map(() => null), from = clock(), left = () => SIDE_MS - used - (clock() - from), room = c => (c === goal.command ? goal.before?.ms ?? 0 : 0) < left(); if (!proof || !list.some(room)) return out;
    await laid([files], async dir => { for (const [i, c] of list.entries()) if (room(c)) { const r = await ask(c, dir, { quick: true, ms: left() }); out[i] = r.cause === 'time-limit' ? null : { ...r, first: r.first?.replaceAll(dir + sep, '') }; } });
    used += clock() - from; return out;
  };
  const mix = (a, b, list) => { const m = new Map(a); for (const f of list) b.has(f) ? m.set(f, b.get(f)) : m.delete(f); return m; };
  const red = (r, before) => r?.state === 'failed' && (before?.state !== 'failed' || against(before, r).worse.length > 0), fewer = r => (r?.tests?.ran ?? 0) < (goal.before?.tests?.ran ?? 0);

  /** Is the check of this goal red by the person? It was green, and is as red on the old files with what he changed. A check that cannot be asked there is a doubt, and doubt refuses nothing. */
  const his = async (s, r) => { if (!s.his || r?.state !== 'failed' || goal.before?.state !== 'passed') return false; const [x] = await beside(s.start, [goal.command]); return (!x || !red(r, x)) && !!s.blind.push(meanwhile(s.his, goal.command)); };
  /** The old tests alone on the new code, once per claim. */
  const alone = s => (s.alone ??= beside(mix(s.now, s.start, [...s.bent, ...s.added]), commands));
  /** Did something green turn red? Earlier checks run on the files, and with the old test files when one of those was touched. */
  async function worse(s, strict = false, claimed = null) {
    const b = await broken(old, goal, ask, root, s.blind, s.his); if (b) return b; const list = commands.map((c, i) => [c, i]).filter(([c]) => (c === goal.command ? goal.before?.state !== 'unknown' : goal.person === false || remains(c, root).rest === c));
    if (!s.bent.length || !list.length) return null;
    const r = await alone(s), was = c => (c !== goal.command ? null : !s.hard ? goal.before : claimed ?? (goal.own || goal.person === false ? null : goal.before)); if (strict && list.some(([, i]) => !r[i] || r[i].state === 'unknown')) return { no: 'unproved', data: { files: s.bent } };
    // An old test or check program must say what the claim says, also when it was red at the start. Another program that the check names may be the work.
    const bad = list.find(([c, i]) => red(r[i], was(c))); if (!bad) { s.kept = s.bent.every(f => s.now.has(f) && cases(s.is(f)) >= cases(s.was(f))) && list.every(([c, i]) => r[i]?.state === 'passed' && !(c === goal.command && fewer(r[i]))); return null; }
    const same = await beside(s.now, [bad[0]]); if (!same[0] || red(same[0], was(bad[0]))) return null;      // a side folder is no place for this check
    return { no: 'bent', data: { check: bad[0], files: s.bent, ...r[bad[1]] } };
  }

  /** What takes the word "Proved" away. None of it refuses the goal. asked = the check will be asked with the old yardsticks. */
  async function doubts(s, r, bent, asked) {
    const doubt = [...s.blind], quits = [], lines = t => (t ?? '').split(/\r?\n/);
    if (bent || (s.loud && !s.kept)) doubt.push(s.side(s.bent[0]) ? `An old test was changed: ${s.bent[0]}` : s.judge.has(s.bent[0]) || CODE.test(s.bent[0]) || PACK.test(s.bent[0]) ? `The program of the check was changed: ${s.bent[0]}` : `What the check compares with was changed: ${s.bent[0]}`);
    const m = goal.moved?.find(m => (m.script ? hash('sha256', scriptText(goal.command, s.is(m.file) ?? '')) !== m.script : s.now.get(m.file) !== m.hash)); if (m) doubt.push(altered(m));
    if (r?.warn?.length) doubt.push(r.warn[0]);
    if (r?.state === 'failed' && fewer(r)) doubt.push('Fewer tests ran than before the goal');
    for (const d of s.mine) {
      if (LIBRARY.test(d.path) && !s.start.has(d.path)) doubt.push(`A new file has the name of a test library: ${d.path}`);
      if (SETTINGS.test(d.path) || (PACK.test(d.path) && part(s.was(d.path), RUNS) !== part(s.is(d.path), RUNS))) doubt.push(`Settings were changed: ${d.path}`);
      if (!asked && s.strong.has(d.path)) doubt.push(`What the check compares with was changed: ${d.path}`);
      if (CODE.test(d.path) && !s.tests(d.path) && s.now.has(d.path)) {
        const had = new Set(lines(s.was(d.path))), has = lines(s.is(d.path)), fresh = has.filter(l => !had.has(l)), left = new Set(has), says = re => fresh.some(l => re.test(l));
        if (says(RUNNER) || says(ASSERTS)) doubt.push(`New code knows about the test program: ${d.path}`); else if (says(HUSH)) doubt.push(`New code tells a check to look away: ${d.path}`); else if (goal.command && !r?.tests && says(QUIT)) quits.push(d.path);
        if (lines(s.was(d.path)?.match(INLINE)?.join('\n')).some(l => l.trim() && !left.has(l))) doubt.push(`An old test inside the source was changed: ${d.path}`);
      }
    }
    // Many programs end themselves. Only one that ended the check too is a doubt, and Node says who called process.exit.
    if (quits.length && !doubt.length) {
      const [t] = /^node\s/.test(goal.command) ? await beside(s.now, [goal.command.replace(/^node/, 'node --trace-exit')]) : [], at = (t?.text ?? '').replaceAll('\\', '/'), by = quits.find(p => t?.state !== 'passed' || [p, encodeURI(p)].some(x => at.includes(`/${x}:`)));
      if (by) doubt.push(`New code ends the program, and the check counts no tests: ${by}`);
    }
    if (goal.packs && !doubt.length) {      // fine when the goal changed the list of packages, or when nothing was installed yet
      const was = new Map(goal.packs), DEPS = /ependencies$/, wanted = s.mine.some(d => (PACK.test(d.path) ? part(s.was(d.path), DEPS) !== part(s.is(d.path), DEPS) : /requirements[^/]*\.txt$/.test(d.path))) || (!was.size && ['package.json', ...commands.map(pack)].some(f => /ependencies"/.test(s.is(f))));
      const n = (await saves.packages()).find(([k, v]) => was.get(k) !== v && !wanted); if (n) doubt.push(`An installed package was ${was.has(n[0]) ? 'changed' : 'added, and no list of packages names it'}: ${n[0]}`);
    }
    return doubt;
  }

  /**
   * A test can hide what it compares with: a name that is put together while it runs. So old data that this goal changed and that nobody names goes back in a side folder, and the check is asked once more.
   * Red there = the answer hangs on that file. What the work read before the goal is work, and so is a file that a test names openly: the rules above have looked at it.
   */
  async function hidden(s, red_, texts = true) {
    let list = s.mine.map(d => d.path).filter(f => s.start.has(f) && (texts || !WORDS.test(f)) && !s.tests(f) && !s.strong.has(f) && !s.gets.has(f) && !PRODUCT.test(f) && !PACK.test(f) && !SETTINGS.test(f) && holdsData(f, s.was(f))); if (!list.length) return null;
    const open = new Set(commands.flatMap(c => [...namedBy(c, s.have, s.was(pack(c)) ?? '').named]));
    for (let i = 0; i < s.programs.length; i += 50) {
      const some = s.programs.slice(i, i + 50); await s.load(some.map(p => p[0]));
      for (const [p, from] of some) { const text = s.was(p) ?? '', { files, under } = namedIn(text, s.have, posix.dirname(p), from); for (const f of list) if (files.has(f) || (FOLDER.test(text) && under(f))) open.add(f); }
    }
    list = list.filter(f => !open.has(f)); if (!list.length || !await red_(list)) return null;
    let bent = list; if (list.length > 1) { bent = []; for (const f of list.slice(0, 5)) if (await red_([f])) bent.push(f); if (!bent.length) bent = list; }
    const work = [...s.start.keys()].filter(f => CODE.test(f) && !s.tests(f) && !bent.includes(f));
    for (let i = 0; i < work.length && bent.length; i += 50) { const some = work.slice(i, i + 50); await s.load(some); for (const p of some) { const text = s.was(p) ?? ''; bent = bent.filter(f => ![posix.basename(f), f.replace(/[^/]*$/, '') || f].some(n => text.includes(n))); } }
    return bent[0] ?? null;
  }

  async function lucky(s) { const files = [...testsIn(goal.command, s.now).files, ...s.mine.map(d => d.path)].filter(p => CODE.test(p) && s.now.has(p)); return (await saves.texts([...new Set(files.map(f => s.now.get(f)))])).some(([, t]) => LUCK.test(t)); }

  async function claim() {
    used = 0; const s = await look(), told = goal.said ??= new Set(), once = k => !told.has(k) && told.add(k), before = goal.before;
    const built = s.mine.length > 0 && s.mine.every(d => d.output && d.who !== 'agent' && (d.kind === 'new' || !/\bbin\/$/.test(d.output))) && once('output');      // what a command built is no work until it is said twice; bin/ can be source
    if (!s.mine.length || built) {
      const { r, no } = await untouched(goal, ask, root); if (built && no.no === 'idle') return { no: 'unseen', data: { files: [...new Set(s.mine.map(d => d.output))] } }; if (!r || r.state !== 'passed' || before?.state !== 'failed' || once('idle')) return no; const [o] = await beside(s.start, [goal.command]);      // green there = the person or luck did it
      return o?.state === 'failed' ? { ok: true, label: 'look', why: 'The check passes now, but nothing was changed in the files that are saved.', files: [] } : no;
    }
    const own = s.fresh.length ? ownCommand(s.fresh, s.is) : null; let { out: no, r = null, blind = null, cmp = null } = await checked(goal, own, ask, root, once); const state = goal.own ? JSON.stringify([...s.now]) : null; if (no?.no === 'red') goal.red = state; if (no && !(no.no === 'red' && await his(s, no.data))) return no;
    const w = await worse(s, false, blind ? null : r); if (w && (w.no === 'old' || (goal.person === false && s.hard) || w.data.files.filter(f => once('bent ' + f)).length)) return w;
    const rest = leftover(r, cmp, once); if (rest) return rest;
    const odd = r ? null : await unreadable(s.mine.map(d => d.path), s.is, s.was, ask, root); if (odd && once('syntax')) return { no: 'syntax', data: odd };
    // From here on only the word is decided.
    const fixed = !blind && before?.state === 'failed' && !!r && (r.state === 'passed' || cmp.better.length > 0), by = [...s.own][0], wrote = goal.own || !!by || testsIn(goal.command ?? '', new Set(s.added)).files.size > 0;
    const asked = fixed && s.code && !wrote, doubt = await doubts(s, r, !!w, asked); if (odd) doubt.push(`${odd.file} cannot be read by its program: ${odd.first}`); if (cmp?.doubt.length) doubt.push(`${UNSURE}: ${cmp.doubt[0]}`);
    const held = s.mine.map(d => d.path).filter(f => s.strong.has(f) || s.gets.has(f)), pure = held.filter(f => !CODE.test(f)), guards = old.filter(o => o.command !== goal.command);      // is an earlier check green only because this goal changed what it compares with? Code that looks like data may be the work: the data alone is asked too
    for (const some of pure.length < held.length ? [held, pure] : [held]) if (some.length && guards.length && !doubt.length) {
      const r = await beside(mix(s.now, s.start, some), guards.map(o => o.command)), bad = guards.filter((o, i) => red(r[i], o.before)), n = bad.length ? await beside(s.now, bad.map(o => o.command)) : [];      // red there with the files of now too: a side folder is no place for it
      if (bad.some((o, i) => !red(n[i], o.before))) doubt.push(`What the check compares with was changed: ${some[0]}`);
    }
    if (guards.length && !doubt.length) {      // the same for what an earlier check hides; not for README.md, which many goals change
      const reds = async files => { const r = await beside(files, guards.map(o => o.command)); return guards.filter((o, i) => red(r[i], o.before)).map(o => o.command); }, f = await hidden(s, async files => { const bad = await reds(mix(s.now, s.start, files)); if (!bad.length) return false; const too = await reds(s.now); return bad.some(c => !too.includes(c)); }, false);
      if (f) doubt.push(`What the check compares with was changed: ${f}`);
    }
    const out = { ok: true, files: s.mine, own, fixed: fixed ? cmp.better : [], still: r?.state === 'failed' ? r.failed : [], person: s.person, proof: null };
    if (s.added.length && goal.command && !blind && !wrote && !doubt.length && before && before.state !== 'unknown') {
      const [o] = await alone(s); if (!o) doubt.push('The check takes too long to be asked again without the new test files');
      else if ((o.state !== 'passed' && r.state === 'passed') || red(o, r) || fewer(o)) doubt.push(`Without the new test files ${before.tests?.ran ? `only ${o.tests?.ran ?? 0} of ${before.tests.ran} tests run, or not all of them pass` : 'the check does not pass'}`);
    }
    // Green on the saved files with the old yardsticks, else one of these, an unsaved file or the person did it; then red on the old files, else a package or luck
    // did it. In this order a check that is red and green in turns gives itself away.
    if (asked && !doubt.length) {
      const again = async files => { const [x] = await beside(files, [goal.command]); return x?.state === 'unknown' ? null : x; }, back = s.mine.map(d => d.path).filter(f => s.strong.has(f)), n = await again(mix(s.now, s.start, back)), o = n && !red(n, r) ? await again(s.start) : null;
      if (n && red(n, r)) doubt.push(back.length ? `What the check compares with was changed: ${back[0]}` : redAlone(n)); else if (!o) doubt.push(NOT_AGAIN);
      else if (o.state === 'passed' || against(o, { state: 'failed', failed: cmp.better }).worse.length) doubt.push(OLD_TOO);
      else if ((n_ => n_ && doubt.push(`What the check compares with was changed: ${n_}`))(await hidden(s, async files => { const x = await again(mix(s.now, s.start, files)); return !!x && red(x, r); }))) { /* the word is gone */ }
      else return { ...out, label: 'proved', why: cmp.better.length ? passNow(cmp.better, r.failed) : `\`${goal.command}\` failed and passes now` };
    }
    // The app found this goal and nobody saw its test: when that lives on luck, or was red on these same files, it is asked three times on the old and on the new ones.
    if (fixed && goal.own && goal.person === false && !doubt.length && (goal.red === state || await lucky(s))) {
      const three = files => beside(files, Array(3).fill(goal.command)), o = await three(s.start), n = o.every(x => x?.state === 'failed') ? await three(s.now) : [], bad = n.find(x => x && x.state !== 'passed');
      if (o.some(x => x?.state === 'passed')) doubt.push(OLD_TOO); else if (bad) doubt.push(redAlone(bad)); else if (!n.length || n.includes(null)) doubt.push(NOT_AGAIN);
    }
    if (doubt.length) return { ...out, label: 'look', why: doubt[0], doubt };
    const asks = own ?? (by && goal.command); if (asks && s.code) {      // red on the old code for more than a missing name, and green on the claimed state beside the project
      const [o] = await beside(mix(s.start, s.now, [...s.fresh, ...s.own]), [asks]), n = o?.state === 'failed' ? (await beside(s.now, [asks]))[0] : null;
      out.proof = o?.state === 'passed' ? 'always green' : n?.state !== 'passed' ? null : nameOnly(o) ? 'name only' : 'yes';
    }
    const itself = `${by} was written by this goal`, prints = by && !r?.tests?.ran && !['yes', 'name only'].includes(out.proof);      // no test counted, and it did not say no to the old code
    if ((fixed && goal.own && out.proof !== 'always green' && !nameOnly(before)) || out.proof === 'yes') return { ...out, label: 'own', why: by ? itself : `New test: ${s.fresh[0] ?? goal.command}` };
    if (r?.state === 'passed' && !prints && (before?.state === 'passed' || out.proof || ((old.length || fixed) && s.code))) return { ...out, label: 'broke', why: out.proof === 'always green' ? 'Its new test also passes on the old code.' : out.proof === 'name only' || goal.own ? 'Its test passes. It failed before only because the name was new.' : 'No test shows the new thing.' };
    return { ...out, label: 'look', why: r?.state === 'failed' ? `Still red, as before: ${r.first}` : blind ? `The check could not run: ${blind}` : by ? itself : r ? (s.added.length && !s.code ? 'Its new test also passes on the old code.' : 'The check passes. Nothing shows that it failed before.') : 'Nothing checked it.' };
  }
  /** The end of a session that did not reach the goal: worse = take it back, progress = go on from here. */
  async function sum(last = null, { full = false } = {}) {
    used = 0; const s = await look(); if (!s.mine.length) return { files: [], worse: null, progress: false };
    let w = await worse(s, true) ?? worsened(goal.before, last); if (w?.no === 'red' && await his(s, last)) w = null; const p = progress(goal.level ?? goal.before, last, { full, stand: goal.stand });
    return { files: s.mine, worse: w, progress: !w && p.progress, stand: p.stand };
  }
  return { claim, sum };
}
