/**
 * What the check of a goal stands on when the person gives the goal: each file of the project that the command names, and the script of package.json
 * behind it. When the goal begins this is read once more. What somebody else than the person changed since takes the word "Proved" from the goal
 * (goal-gate.mjs), and its card says it. Nothing here asks if a file looks like a test. A file that the words of the person name is what the work is
 * about, every other one counts. Nothing is written.
 */
import { createHash } from 'node:crypto';
import { readFileSync, realpathSync, statSync } from 'node:fs';
import { isAbsolute, join, relative, resolve, sep } from 'node:path';
import { scriptText } from './check-runner.mjs';
import { cases, namedBy, pack, testsIn } from './goal-gate.mjs';

const MOST = 5e6, PACKAGES = /(?:^|\/)(?:node_modules|\.?venv|site-packages)\//, hash = x => createHash('sha256').update(x).digest('hex');
/** The path of a file inside the project as the disk spells it, else null. A link counts as the file to which it leads. */
const place = (root, f) => { try { const at = realpathSync.native(resolve(root, f)), p = relative(realpathSync.native(root), at).split(sep).join('/'), s = statSync(at); return s.isFile() && s.size <= MOST && !p.startsWith('../') && !isAbsolute(p) && !PACKAGES.test(p) ? p : null; } catch { return null; } };
const read = (root, f, as) => { try { return readFileSync(join(root, f), as); } catch { return ''; } };

/** -> { files: { path: hash }, script: hash }, small enough for a row. */
export function given(root, check) {
  if (!check) return null; const text = read(root, pack(check), 'utf8'), have = { has: f => place(root, f) !== null }, files = {};
  for (const f of [...testsIn(check, have).files, ...namedBy(check, have, text).named]) { const p = place(root, f); if (p) files[p] ??= hash(read(root, p)); }
  const script = scriptText(check, text); return { files, ...(script && { script: hash(script) }) };
}

/** Do these words name this file? Its path, the end of it, or all of it from the root of the disk. A word without a point or a slash is an ordinary word. */
export const speaker = words => { const all = String(words ?? '').split(/[^\p{L}\p{N}_.\\/-]+/u).map(w => w.replace(/\\/g, '/').replace(/^\.\//, '').replace(/\.+$/, '')).filter(w => /[./]/.test(w)); return f => all.some(w => w === f || f.endsWith('/' + w) || (w[0] === '/' && w.endsWith('/' + f))); }, speaksOf = (words, f) => speaker(words)(f);

const LOAD = /^(?:import|from|use|using)\b|^(?:const|let|var)\s[^=]+=\s*require\(/, UNIT = /^\s*(?:@|(?:(?:export|async|public|static)\s+)*(?:def|function|func|const|let|var|void|test|it)\b)/, NAMES = /^\s*(?:(?:export|async|public|static)\s+)*(?:class|def|function|func|const|let|var|void)\s+([\w$]+)/;
const BOX = /^\s*(?:export\s+)?(?:describe|context|suite|class)\b/, HIDES = /@.*skip|\.(?:only|skip|todo|skipIf)\b|\bskip:|\b(?:describe|context|suite|test|it)\([^=]*\b(?:skip|todo|only)['"]?\s*:|skipTest|xfail|pytestmark|\bprocess\.exit\(/;
/** What runs before or after each test of its group. */
const HOOK = /^\s*(?:@(?:Before|After|.*\bautouse\b)|\w+\.(?:before|after)|(?:async\s+)?def\s+(?:async)?(?:[Ss]et_?[Uu]p|[Tt]ear_?[Dd]own))/;
/** A file of tests in parts, in their order: imports, each test or helper as a whole with the groups that hold it (box), and the lines between them. */
function parts(t) {
  const all = [], boxes = []; let u = null;
  for (const l of t.split(/\r?\n/).map(l => l.trimEnd()).filter(Boolean)) {
    const at = l.search(/\S/), same = u && at === u.at;
    if (u && (at > u.at || (same && (u.mark || /^\s*[)}\]]/.test(l))))) { if (same && u.mark) { u.head = l; u.mark = /^\s*[@)}\]]/.test(l); } u.lines.push(l); continue; }
    while (boxes.length && boxes.at(-1).at >= at) boxes.pop(); const load = LOAD.test(l); u = load || UNIT.test(l) ? { at, load, head: l, mark: /^\s*@/.test(l), lines: [l] } : null;
    all.push(u ?? { rest: l }); all.at(-1).box = boxes.map(b => b.l).join('\n'); if (!u && BOX.test(l)) boxes.push({ at, l });
  }
  return all.map(p => { const head = p.rest ?? p.head, name = NAMES.exec(head)?.[1]; return { ...p, text: `${p.box}\n${p.rest ?? p.lines.join('\n')}`, name, head: `${p.box}\n${name ?? head}`, hook: !p.rest && [p.lines[0], head].some(l => HOOK.test(l)) }; });
}
/** Several goals add to one file of tests. It is the same judge when each part of before is there word for word, in its order, and what is new are tests, helpers and groups with names of their own. */
export function sameTests(was, is) {
  if (!cases(was)) return false; const words = list => new Set(list.filter(p => p.load).flatMap(p => p.lines.join(' ').split(/[\s,{};()]+/))), a = parts(was), b = parts(is), old = a.filter(p => !p.load), had = new Set(a.map(p => p.head)), boxes = new Set(a.map(p => p.box)), loads = words(a); let i = 0;
  const fresh = b.filter(p => p.load || !(p.text === old[i]?.text && ++i)), other = /^from\s+(\S+)\s+import\s+\(?(.*)/;      // Python: an import further down takes the place of the first
  return i === old.length && loads.isSubsetOf(words(b)) && !is.split(/\r?\n/).some(l => HIDES.test(l) && !was.includes(l.trim())) && fresh.every(p => {
    if (p.load) { const [, from, names] = other.exec(p.lines.join(' ')) ?? []; return !from || loads.has(from) || !names.split(/[\s,()]+/).some(n => n === '*' || (n !== 'as' && n && loads.has(n))); }
    if (p.rest && !BOX.test(p.rest)) return /^\s*(?:[)}\]]|\/\/|#)/.test(p.rest);
    return !(p.rest && !/[{:]\s*$/.test(p.rest)) && !(p.hook && boxes.has(p.box)) && !had.has(p.head) && !(p.name && loads.has(p.name)); });      // a group does no more in its line than to open; a hook counts for the old tests around it
}

/**
 * What stands there now as neither the person nor this goal left it: [{ file, n, hash, script }]. n = the goal that changed it, null when nobody knows. hash = what it was, script = the same for the script of package.json.
 * words() = what the person wrote about the list, goals() = the rows of its run, since = the first number of the list, began = its version then. A goal that he adds later is asked about the files as they were when the list began: a goal before it may have changed them already.
 * given.again = it comes from a list before (Try again): only what he gave then counts. saves = the saved versions: they know what the person changed since version `from`. Without them it counts whoever did it.
 */
export async function changedSince({ root, goal, words, goals, saves = null, from = null, since = 0, began = null }) {
  const old = goal.given, own = pack(goal.check ?? ''), line = t => scriptText(goal.check, t); if (!old) return [];
  const all = goals().filter(x => old.again || x.seq >= since), start = new Map(saves && !old.again && began !== null ? await saves.list(began) : []), text = async h => (h && saves ? saves.texts([h]).then(t => t[0][1], () => null) : null);
  let list = Object.entries(old.files).flatMap(([f, h]) => { const p = place(root, f), was = p === null || hash(read(root, p)) !== h ? h : start.get(f) ?? h; return p !== null && hash(read(root, p)) === was ? [] : [[f, was]]; });
  if (old.script) { const now = hash(line(read(root, own, 'utf8'))), first = line(await text(start.get(own)) ?? ''), was = now !== old.script || !first ? old.script : hash(first); if (now !== was) list.unshift([own, null, was]); }
  if (list.length) { const said = words(); list = list.filter(([f]) => !speaksOf(said, f)); } if (!list.length) return [];
  const his = saves ? await saves.his(old.again ? Infinity : from, list.map(x => x[0])) : [], out = [];
  for (const [file, h, script] of list) {
    const by = all.filter(x => x.id !== goal.id && x.endedAt && !x.gone && (!saves || ['reached', 'kept'].includes(x.state)) && x.files.includes(file));
    if (his.includes(file) ? !script || !by.length : !by.length && goal.files.includes(file)) continue;      // the gate looks at what a goal does to its own check. That he wrote elsewhere in package.json says nothing about its script
    const was = await text(h); if (was === null || !sameTests(was, read(root, file, 'utf8'))) out.push({ file, n: script && by.length > 1 ? null : by.at(-1)?.seq ?? null, hash: h, ...(script && { script }) });      // a text that is not kept any more counts as changed
  }
  return out;
}
