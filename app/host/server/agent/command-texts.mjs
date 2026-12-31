/**
 * Which places the words and texts of a command name, for closed-places.mjs. A word is one path. The text of a program, "python -c ...", a script of sed, is no
 * list of paths: only what looks like a path in it counts, and nothing that sed, awk or perl look for.
 */
import { readdirSync } from 'node:fs';
import { basename, dirname, join, relative } from 'node:path';

/** Each answer once. */
export const kept = fn => { const all = new Map(); return key => { if (!all.has(key)) all.set(key, fn(key)); return all.get(key); }; };

/** A comma in quotes joins no places in PowerShell: it stands as "`,". */
export const COMMA = /(?<!`),/, COMMA_LAST = /(?<!`),$/;
/** What stands behind these is no place: a text to compare, and what a search leaves out (the search itself still counts as reaching it). */
const NO_PLACE = /^(?:-[ci]?(?:replace|split|(?:not)?(?:match|like))|--?exclude(?:-dir)?:?|--grep|\/x[df])$/i, LEFT_OUT = /^--?(?:exclude(?:-dir)?|grep)[=:]/i;
/** What stands before a word that only says something: a message, the title of a pull request, the name of a branch. */
const SAYS = /^(?:git (?:-\w \S+ )*(?:commit|tag|merge|stash) (?:[^]* )?(?:-a?m|--message)|gh [^]* (?:-[tb]|--(?:title|body))|git (?:-\w \S+ )*(?:(?:switch|branch)(?: -\S+)*|checkout -[bB]|(?:push|pull|fetch)(?: -\S+)* \w[\w-]*))$/, ECHO = /^(?:echo|printf|write-(?:output|host)) /i;
/**
 * A program text of sed, awk or perl without what it looks for and what it puts there: "/data/p", "s/user data/items/", "m{data/}". That names no place.
 * With a longer name or a wildcard behind it, "/data/x.csv" or "s/data/sub/x.csv", it is a path. What runs in it stays: "$(cat data/x)", "s/a/cat x/e".
 * In awk and perl a text in quotes is read first, for nothing of this begins in it. The text that a, i and c of sed write goes to the end of the line.
 */
const SIGN = String.raw`[^\w\s\\"'()[\]{}<>]`, to = n => String.raw`(?:\\.|(?!\k<${n}>)[^\\\n]){0,1000}\k<${n}>`, BLOCK = String.raw`\{(?:\\.|[^{}\\\n]|\{[^{}\n]{0,50}\}){0,1000}\}`;
const ALONE = String.raw`(?<![\p{L}_\\]\d{0,6})`, NO_PATH = String.raw`\/(?![\p{L}\w][\p{L}\w.-]|[.*?[$])`, QUOTED = `(?<q>["'])${to('q')}`;
// A slash behind a number or a name divides, one behind a sign begins an address.
const FOUND = String.raw`(?:(?<=(?:^|[(;{!~,&|])\s{0,3})\/|(?<=\s)\/(?!\s))(?:\\[^\n]|[^/\\\n'"]|"[^"/\\\n]*"|'[^'/\\\n]*')+${NO_PATH}`;
const SED = new RegExp(String.raw`${ALONE}[sy](?<s>${SIGN})${to('s')}${to('s')}\w*|(?<=^|[\s;{!,])\\(?<m>${SIGN})${to('m')}|(?<=^|[\s;{!,])\/(?:\\[^\n]|[^/\\\n])+${NO_PATH}|(?<=(?:^["']?|[\n;{}/])[\s\d$,!]{0,20})[aic](?=[\s\\])(?:\\[^]|[^\\\n])*`, 'gu');
const PERL = new RegExp(String.raw`${QUOTED}|${ALONE}(?:(?:s|y|tr)(?:(?<s>${SIGN})${to('s')}${to('s')}|${BLOCK}\s*${BLOCK})|(?:m|qr)(?:(?<m>${SIGN})${to('m')}|${BLOCK}))\w*|${FOUND}`, 'gu'), AWK = new RegExp(`${QUOTED}|${FOUND}`, 'gu');
/** The program among these words: how it writes what it looks for, whether it runs a text or the lines that it gets, and whether a text only. */
const programOf = words => {
  const all = {};
  for (const { t } of words) {
    const m = /^(?:.*[\\/])?(?:(g?sed)|([gmn]?awk)|(perl)|(python|py|node|deno|bun|tsx|ruby|php|lua)[\d.]*|(xargs|parallel|(?:ba|da|z)?sh|cmd|powershell|pwsh|iex|invoke-expression|wsl|ssh|eval))(?:\.exe)?$/i.exec(t);
    if (m) { all.kind ??= m[1] ? SED : m[2] ? AWK : m[3] && PERL; all.opens ||= !!m[4]; all.runs ||= !!m[5]; }
  }
  return all;
};
const withoutSought = (text, kind) => {
  if (kind === AWK && /[{}"~]|[!=]=/.test(text) && !/getline|system|ARGV|@include|[>|`]|\$\((?!NF|\w+\)).*\//.test(text)) return ' ';   // it opens nothing
  const rest = text.replace(kind, (m, ...a) => {
    const at = a.at(-3), more = /^[sytmq]/.test(m) && (/e\w*$/.test(m) || /^[\p{L}./-]/u.test(text.slice(at + m.length, at + m.length + 2)));
    return a.at(-1).q || more || (kind === PERL && /[$@%&]\w/.test(text.slice(at - 1, at + 1))) ? m : ` ${(m.match(/`[^`]*`?|\$\([^)]*|@\{[^}]*/g) ?? []).join(' ')} `;
  });
  return kind === SED && /(?<!\w)[gpiImM\d]*e[gpiImM\d]*\s*(?:$|[;}])/.test(rest) ? text : rest;   // "e" of sed runs the lines that it made
};
/** The same for a word of the command: one in quotes, -e's/a/b/' or s/a/b/. Another word without quotes is a path. */
const programText = (w, kind) => ((w.q || /^(?:-|[sy][^\w\s])/.test(w.t)) ? withoutSought(w.t.replace(/^(?:-[a-zA-Z0-9]{0,4}?e|--expression=)/, ''), kind) : w.t);
const signs = text => text.replace(/\W/gu, x => (x === '/' ? '[\\\\/]+' : `[\\\\\`]?\\u{${x.codePointAt(0).toString(16)}}`));
/** Finds a path with a blank or the like in a text. A longer name is another one, "data-2", "data.csv", but not for files with keys (`copies`).
 * In a shell "\\ " goes on with the name. */
const pieceSign = (path, copies) => new RegExp(`(^|[^\\w])${signs(path)}(?=([^\\w\\p{L}${copies ? '' : '.+~@'}\\\\-]|\\\\(?! )|\\.+[\\\\/"']|$))`, 'giu');

/** Behind these stands a key or a text to compare. */
const NO_NAME = /(?:\.(?:get|dig|includes|groupby)\(|->\{|[!=]=|\b(?:eq|ne))\s*$/;
const CUT = /[\s"'`;|&<>(),={}]+/;
/** How a text writes a closed place with a blank or the like: the end of its path, from each of its folders on, "My Files/a b/x" and "a b/x". The case stays, Linux knows it. */
export const namesOf = (shut, top) => shut.flatMap(c => [c.shown, c.keys ? join(c.at, basename(c.shown)) : c.at].flatMap(p => relative(top, p).split(/[\\/]+/).map((_, i, all) => all.slice(i).join('/')).filter(n => CUT.test(n)).map(n => [n, pieceSign(n, c.keys)])));
/** Takes the neighbours of the blocked folders that are there out of a text: "/x/Fotos 2024" beside the blocked "/x/Fotos" is another name. */
export const nearOf = blocked => {
  const inside = kept(dir => { try { return new Set(readdirSync(dir).map(n => n.toLowerCase())); } catch { return new Set(); } });
  const all = blocked.filter(f => f?.shown && !f.keys).map(({ shown }) => { const name = basename(shown); return { dir: dirname(shown), size: name.length, sign: new RegExp(`${signs(name)}(?=[^\\p{L}\\w])(?:\\\\ |[^\\n"'\\\\/]){1,200}`, 'giu') }; });
  return text => all.reduce((t, { dir, size, sign }) => t.replace(sign, m => {
    const s = m.replace(/\\ /g, ' '); for (let i = s.length; i > size; i--) if (inside(dir).has(s.slice(0, i).toLowerCase()) && !/^\w/.test(s.slice(i))) return `x${s.slice(i)}`;
    return m;
  }), text);
};
/** A text without its paths with blanks or signs, and these: 'open("./Fotos 2024/x")', "cat Fotos\\ 2024/x". In quotes a neighbour is one name, also for a shell. */
const oneByOne = (text, isPath, near) => {
  const found = [], rest = text.replace(/(["'])([^"'\n]+)\1|(?<![^\s"'`;|&<>(),={}])(?:[^\s"'`;|&<>(),={}]*\\ )+[^\s"'`;|&<>(),={}]*/g, (m, q, t = m.replace(/\\ /g, ' ')) => (CUT.test(t) && isPath(t) ? (found.push(t), ' ') : near(m)));
  return [rest, found];
};
/** The places in a text: a piece with a slash, or a word alone in quotes that is no key ("data": 1, x["data"], d.get("data")) and is compared with nothing (key == "data"). "Read the data folder" names none. */
export const piecesOf = (text, odd) => new Set([...text.replace(/\\(?=["'|(){}])/g, ' ').split(CUT).filter(x => /[\\/]/.test(x)),
  // A closed place with a blank or the like in its path (`odd`) is one piece.
  ...odd.flatMap(([name, sign]) => [...text.matchAll(sign)].filter(m => /[\\/]/.test(name + m[1] + m[2]) || (/["'`]/.test(m[1]) && /["'`]/.test(m[2]))).map(m => text.slice(Math.max(0, m.index - 300), m.index + m[1].length).split(CUT).at(-1) + name)),
  ...[...text.matchAll(/(["'])([^"'\s]+)\1(?!\s*(?::|[!=]=|in\b))/g)].filter(m => !NO_NAME.test(text.slice(Math.max(0, m.index - 20), m.index)) && (text[m.index - 1] !== '[' || text[m.index + m[0].length] !== ']')).map(m => m[2])]);
/** The same for a word of a command: "a,b", "{a,b}/x" and "NAME=a" hold several. `one`: it is one path, no text. */
export const wordsIn = (w, ours, one) => [...(one || !/\s/.test(w.t) ? [w.t] : []), ...(w.q || w.t.length > 1000 || /\s/.test(w.t) ? [] : w.t.split(/[{},=]+/)), ...(one ? [] : piecesOf(w.t, ours))];

/** A word that begins like a path and holds no sign of a program is one path, also for "python tool.py" and as "$PWD/Fotos 2024". */
const PATH = /^(?:[a-z]:|~|\.{1,2}|\$(?:env:)?\w+|\$\{\w+\}|\$\((?:pwd|get-location)\))?[\\/][^"'`;|&<>(){}=]*$/i;
/**
 * What a command says: `told`, every word that can be a place; `exact`, those that are one path; the `texts` that a program runs, and of these the `lines`, of many
 * lines. A word is one path, whatever stands in it. Only a program that runs a text (python -c, sed, bash -c), or the lines of a pipe, has its words read as texts.
 * In every other word the full path of a closed place counts, wherever it stands: "@/x/data/a", "file:///x/data/a", c='cat /x/data/a'.
 */
export function saidBy(pipes, long, read, bash, ours, isPath, near) {
  const told = new Set(), exact = [], texts = [], about = kept(programOf);
  const text = (t, runs) => { const [some, found] = oneByOne(t, isPath, near), rest = runs ? some : near(some); texts.push(rest); for (const p of found) told.add(p); return rest; };
  for (const pipe of pipes) {
    const last = pipe.findLastIndex(words => about(words).runs);
    for (const [n, words] of pipe.entries()) {
      const { sought, kind, places } = read(words), p = about(words); let before = '', side = false, line = '';
      for (const w of words) {
        side = NO_PLACE.test(before) || (side && (COMMA_LAST.test(before) || w.t.startsWith(','))); before = w.t;
        const [, option, v] = /^((?:--?)?\w[\w-]*=|)([^]*)$/.exec(w.t), says = !w.file && !/\$\(|`(?!,)/.test(v) && ([line, line + option.slice(0, -1)].some(t => SAYS.test(t.trim())) || (n > last && w.q && /\s/.test(v) && ECHO.test(line)));
        if (line.length < 400) line += `${w.t} `;
        if (side || sought.has(w) || LEFT_OUT.test(w.t)) continue;
        if (says) { texts.push(near(v)); continue; }
        // "'a','b/c'" of PowerShell are two paths. In .Replace('data', 'x') a name in quotes is none.
        for (const t of bash ? [v] : v.split(COMMA).filter((t, _, all) => all.length < 2 || !w.q || /[\\/]/.test(t))) {
          const one = (w.file && !(w.file === '<<<' && (n <= last || p.opens))) || !(p.kind || (n <= last && !isPath(t)) || (p.opens && !PATH.test(t)) || (kind === 'write' && !places.includes(t)) || (/[$`]/.test(t) && !PATH.test(t)));
          if (one) { exact.push(t); texts.push(near(t.slice(1))); }
          for (const x of wordsIn({ ...w, t: one ? option + t : text(p.kind ? programText(w, p.kind) : t, n <= last) }, ours, one)) told.add(x);
        }
      }
    }
  }
  // In a text that nobody runs "data" alone in quotes is no place.
  const lines = long.map(({ text: t, words }) => { const p = about(words), rest = text(p.kind ? withoutSought(t, p.kind) : t, p.runs); return p.kind || p.runs || p.opens ? rest : rest.replace(/["'`]/g, ' '); });
  return { told, exact, texts, lines };
}
