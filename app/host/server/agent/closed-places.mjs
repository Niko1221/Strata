/**
 * Places that are closed to the assistant: blocked folders (Settings -> Tools), the files with the saved keys of the app, and other computers.
 * A command is text, and text is no wall: a program can open anything. So nothing here looks for dangerous spellings.
 *  - Manual and Plan run without a card only what is understood: programs that look (the gate's list), with places that are known (`understood`).
 *  - A place is closed when a word of the command lies in it, when its name stands there as a piece of a path, or when a list, a search, a copy or a delete starts at
 *    or above it, the same for every mode. What is not known about such a program (an option, a variable, a filter) counts as reaching: a gap in a table costs a question, no leak.
 *  - The rest runs in Bypass and Time-skip.
 * closed-places-real.test.mjs compares this with the real shell.
 */

import { lstatSync, readdirSync, readlinkSync, realpathSync, statSync } from 'node:fs';
import { homedir, hostname, networkInterfaces } from 'node:os';
import { basename, dirname, isAbsolute, join, parse, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { COMMA, COMMA_LAST, kept, namesOf, piecesOf, nearOf, saidBy, wordsIn } from './command-texts.mjs';
import { DEEPER, EACH, EXTERNAL, FINDSTR, FRONT, GIT, KINDS, PASS, POWER, SPECS, THROUGH, WILD, fits, optionOf, partsOf } from './shell-options.mjs';

/** A path to compare: lower case, forward slashes, no doubled ones, no "/./", "dir/../" folded. */
export function pathForm(text) {
  let s = String(text).toLowerCase().replace(/\\/g, '/').replace(/\/{2,}/g, '/').replace(/\/\.(?=\/|$)/g, '');
  for (let i = 0; i < 20 && /\/[^/]+\/\.\.(?=\/|$)/.test(s); i++) s = s.replace(/\/(?!\.\.\/)[^/]+\/\.\.(?=\/|$)/, '');
  return s;
}
const strings = (value, out = [], depth = 0) => {
  if (typeof value === 'string') out.push(value);
  else if (value && typeof value === 'object' && depth < 6) for (const v of Object.values(value)) strings(v, out, depth + 1);
  return out;
};
/** The blocked folder a call names, or null. `blocked` comes from blockedForms (blocked-folders.mjs): the name the person sees and its spellings. A file with saved
 * keys (`keys`) is closed under every name that starts like it: state.json.damaged-…, .bak. */
export function blockedFolderIn(exec, blocked = []) {
  const a = argumentsOf(exec ?? {}), exact = [...pathsOf(a), a.workdir].filter(p => typeof p === 'string');
  return Array.isArray(blocked) && blocked.length ? formIn(blocked, strings(exec?.arguments).filter(t => !exact.includes(t)).map(nearOf(blocked)), exact) : null;
}
/** The same for texts and for exact paths. A path is the folder, or begins with it and a slash. In a text a blank or a sign ends the name too. */
function formIn(blocked, texts, exact) {
  const all = texts.map(pathForm).join('\n'), paths = exact.map(p => pathForm(bare(p)) + '/');
  for (const folder of blocked) for (const form of folder?.forms ?? []) if (form) {
    const start = folder.keys ? form : form.replace(/\/?$/, '/'); if (paths.some(p => p.startsWith(start))) return folder.shown ?? form;
    for (let at = all.indexOf(form); at >= 0; at = all.indexOf(form, at + 1)) if (!/[a-z0-9_]/.test(all[at - 1] ?? '') && (folder.keys || /^$|[/\s"'`;,|)>]/.test(all[at + form.length] ?? ''))) return folder.shown ?? form;
  }
  return null;
}

/* Paths */

/** A path on another computer, or a Windows device. Opening one sends the person's Windows sign-in there, so it is never "only looking". */
const FAR = /^\s*[\\/]{2}(?!\?[\\/][a-z]:)/i;
/** The path a word names: "-Path:x", "FileSystem::x" and "\\?\x" name x, "~\x" is in the person's folder. A web address stays whole. */
const ntForm = path => path.replace(/^\s*\\\?\?(?=\\)/, '\\\\?').replace(/^\s*[\\/]{2}[?.][\\/]unc[\\/]/i, '\\\\');   // "\??\" is "\\?\"
const bare = word => ntForm(word.replace(/^(?:(?![\\/]{2}|[a-z][\w+.-]*:\/\/)(?:[\w.]+\\)?[^\\/:\s"'=$[]{2,}::?)+/i, '')).replace(/^[\\/]{2}[?.][\\/](?=[a-z]:)/i, '')
  .replace(/^(?:~|\$home|\$(pwd)(?:\.path)?|\$env:(\w+))(?=[\\/]|$)/i, (m, here, name) => (here ? '.' : name ? process.env[name] ?? m : homedir()))
  .replace(/(?<=[^\\/. ])[. ]+(?=[\\/]|$)/g, '');   // Windows drops dots and blanks at the end of a name
/** A sign behind a backtick stands for itself: '`[private`]' is the folder [private]. */
const plain = word => word.replace(/`([^])/g, '$1');
const hostOf = path => /^\s*[\\/]{2}(?:[?.][\\/]unc[\\/])?([^\\/]*)/i.exec(path)?.[1].toLowerCase().replace(/^([\da-f-]+)\.ipv6-literal\.net$/, (_, ip) => ip.replaceAll('-', ':').replace(/^[0:]*:0*1$/, '::1'));
/** A look at another computer already signs in there: only the one of the chat's or a closed folder is looked at. */
export const mayLook = (path, homes) => {
  if (!FAR.test(path)) return true;
  const host = hostOf(path), me = hostname().toLowerCase();
  return ['', '.', '?', 'localhost', '127.0.0.1', me].includes(host) || host.startsWith(me + '.') || homes.some(k => FAR.test(k ?? '') && hostOf(k) === host)
    || Object.values(networkInterfaces()).flat().some(n => n?.address === host);
};
/** A folder's identity: the same under every spelling. */
export const idOf = path => { try { const s = statSync(path, { bigint: true }); return s.ino ? `${s.dev}:${s.ino}` : null; } catch { return null; } };
/** The real path. Of what is not there yet, the folders above it are real. */
const real = path => { try { return realpathSync.native(path); } catch { const up = dirname(path); return up === path ? path : join(real(up), basename(path)); } };
const WIN = process.platform === 'win32';
/**
 * Where a path leads. Windows, and cd in every shell, take ".." as text. Elsewhere "link/.." is the folder above the one that the link opens, so the path is
 * gone step by step. "/proc/42/cwd", also behind a link of ours, is the folder where the program runs: here `dir`.
 */
const lead = (dir, path, left = { n: 40 }) => (WIN ? resolve(dir, ntForm(path)).replace(/(?<=[^\\. ])[. ]+(?=\\|$)/g, '') : path.split('/').reduce((at, x) => {
  const next = join(at, x);
  if (next.startsWith('/proc/')) return real(/\/cwd$/.test(next) ? dir : next);
  let to = null; try { to = lstatSync(next, { throwIfNoEntry: false })?.isSymbolicLink() && left.n-- > 0 && readlinkSync(next); } catch { /* no right to look */ }
  return to ? lead(dir, isAbsolute(to) ? to : `${at}/${to}`, left) : next;
}, isAbsolute(path) ? '/' : real(dir)));
const missing = path => { try { return !statSync(path, { throwIfNoEntry: false }); } catch { return false; } };
const isFolder = path => { try { return statSync(path).isDirectory(); } catch { return false; } };
const DISK = { idOf, real };
/** For one decision: each answer is kept, and in a folder that is not there nobody looks. */
function diskOnce() {
  const gone = new Set(), once = kept(p => {
    const up = dirname(p), above = up === p ? p : once(up);
    if (up === p || !(gone.has(above) || missing(p))) return real(p);
    const at = join(above, basename(p)); gone.add(at); return at;
  });
  return { real: once, idOf: kept(p => (gone.has(p) ? null : idOf(p))) };
}
/** Whether `path` lies in the folder with this identity. */
export function insideFolder(path, id, disk = DISK) {
  for (let p = disk.real(path); ;) { if (disk.idOf(p) === id) return true; const up = dirname(p); if (up === p) return false; p = up; }
}
const namedLike = (entry, path) => basename(path).toLowerCase().startsWith(basename(entry.shown).toLowerCase());
export function closes(entry, path, disk = DISK) {
  if (!entry?.shown || (!mayLook(entry.shown, []) && !FAR.test(disk.real(path)))) return false;   // a dead share holds every call
  const id = disk.idOf(entry.shown);
  if (!entry.keys) return !!id && insideFolder(path, id, disk);
  if (id && disk.idOf(path) === id) return true;
  const at = disk.real(path), home = namedLike(entry, at) && disk.idOf(dirname(entry.shown));
  return !!home && disk.idOf(dirname(at)) === home;
}
export const argumentsOf = exec => (exec.arguments && typeof exec.arguments === 'object' ? exec.arguments : {});
function pathsOf(a) {
  let page = typeof a.url === 'string' && !/^\s*https?:/i.test(a.url) ? a.url.trim() : null;
  if (page) try { page = fileURLToPath(page); } catch { /* a plain name */ }
  return [a.file_path, a.path, a.filePath, a.cd, a.cwd, page, ...(Array.isArray(a.files) ? a.files.map(f => f?.path ?? f) : []), ...(Array.isArray(a.ranges) ? a.ranges.map(r => r?.file_path) : [])].filter(p => typeof p === 'string' && p.trim());
}
/** For what a search tool found: `hidden` is an entry in a closed place, `open` a path that may be named. */
export function hiddenIn(blocked = [], cwd) {
  const inFolder = kept(folder => blocked.some(f => f && !f.keys && closes(f, folder)));   // many matches, few folders
  const at = kept(folder => lead(cwd, folder));
  const hidden = entry => { const path = typeof entry === 'string' ? entry : entry.path, file = join(at(dirname(path)), basename(path)); return inFolder(dirname(file)) || blocked.some(f => f?.keys && namedLike(f, file) && closes(f, file)); };
  return { hidden, open: path => !hidden(path) && !blocked.some(f => f && closes(f, lead(cwd, path))) };
}

export const BLOCKED_REASON = 'This folder is blocked in Settings → Tools. Do not try to reach it another way; tell the person it is blocked.';
/** On the card, and for the model when nobody is asked. */
export const REACHES = 'This command can also open a place that is closed to the assistant';
export const TOO_FAR = 'This command goes through links, or through so many folders that the app cannot see whether one is closed to the assistant';
export const reachRefusal = r => r.cut ? `Nothing ran. ${TOO_FAR}. Name a smaller folder, leave out what follows links (-L, -R, -Include, -Exclude, a wildcard), or use the tools read, grep and glob.`
  : `Nothing ran. ${REACHES}: ${r.keys ? 'a file with the saved keys of the app' : `${r.shown} (blocked in Settings → Tools)`}. Name the files or folders you need instead of a wildcard or a search from above, or use the tools read, grep and glob: they leave it out by themselves. An option that leaves it out is not enough.`;
export function blockedDecision(exec, blocked, cwd, place = closedPlace(exec, blocked, cwd)) {
  if (!place?.named) return null;
  return { kind: 'deny', reason: place.keys ? 'This file holds the saved keys of the app. No tool may open it. Go on without it.' : `${BLOCKED_REASON} (${place.shown})` };
}

/* Reading a command */

/**
 * The pipes of a command, each a list of programs, each a list of words { t, q: begins with a quote, file: behind a redirect, after: behind a bracket that
 * opens the line, "(gci).Count -gt 3", so no word of gci (PowerShell) }, in one pass. The texts of many lines are cut out: they are in `long`.
 * A pipe in brackets that opens a line, "(gci) | gc", is that pipe; any other bracket or block is a pipe of its own, `depth` deep.
 */
function cutUp(command, bash) {
  const s = String(command ?? ''), pipes = [], open = [], docs = [], long = [];
  let i = 0, pipe, words, word = null, file = false;
  const start = () => { if (!pipe || pipe !== pipes.at(-1) || pipe.length > 1 || words.length) pipes.push(pipe = [words = []]); pipe.depth = open.length; };
  const glue = (t, q) => { word ??= { t: '', q, file, after: words.after }; word.t += t; };
  const done = () => { if (word) { words.push(word); file = false; } word = null; };
  const cut = from => long.push({ text: s.slice(from, i), words });
  const skip = (to, size = 0) => { const at = s.indexOf(to, i); i = at < 0 ? s.length : at + size; };
  const sign = t => (bash ? t : t.replaceAll(',', '`,'));
  start();
  while (i < s.length) {
    const c = s[i], two = s.slice(i, i + 2);
    if (c === '\n') {
      done(); i++;
      for (const doc of docs.splice(0)) {
        const from = i;
        while (i < s.length) { const at = i; skip('\n', 1); if (s.slice(at, i).trim() === doc) break; }
        cut(from);
      }
      if (!COMMA_LAST.test(words.at(-1)?.t) && (words.length || pipe.length < 2)) start();   // "a," and "a |" go on in the next line
    } else if (/\s/.test(c)) { done(); i++; }
    else if (c === (bash ? '\\' : '`')) { if (/^\r?\n/.test(s.slice(i + 1, i + 3))) skip('\n', 1); else { glue(sign(s[i + 1] ?? '')); i += 2; } }
    else if (c === '#' && !word) skip('\n');
    else if (two === '<#' && !bash) skip('#>', 2);
    else if (!bash && c === '@' && /^["'][^\S\n]*\n/.test(s.slice(i + 1, i + 40))) { const from = i, end = s[i + 1]; skip('\n'); skip(`\n${end}@`, 3); cut(from); glue('', true); }
    else if (/["']/.test(c) || (!bash && /[\u2018-\u201e]/.test(c))) {
      const end = /['\u2018-\u201b]/.test(c) ? (bash ? /'/ : /['\u2018-\u201b]/) : bash ? /"/ : /["\u201c-\u201e]/, one = end.test("'"), from = i; let t = '';
      for (i++; i < s.length; i++) {
        if (end.test(s[i])) { if (bash || !end.test(s[i + 1] ?? '')) break; i++; }   // PowerShell writes a quote in a text twice
        else if (!one && s[i] === (bash ? '\\' : '`') && (!bash || /["\\$`]/.test(s[i + 1] ?? ''))) i++;
        t += s[i] ?? '';
      }
      i++;
      if (t.includes('\n')) { i = Math.min(i, s.length); cut(from); glue('', true); } else glue(sign(t), true);
    } else if (/[<>]/.test(c)) {
      if (/^[\d*]$/.test(word?.t)) word = null;
      done();
      if (bash && two === '<<' && s[i + 2] !== '<') { const m = /^<<-?[ \t]*(["']?)([\w.-]+)\1/.exec(s.slice(i, i + 100)); if (m) docs.push(m[2]); i += m?.[0].length ?? 2; continue; }
      while (/[<>]/.test(s[i])) i++;
      if (s[i] === '&') while (/[&\d-]/.test(s[i])) i++; else file = s.slice(Math.max(0, i - 3), i);
    } else if (c === '|' && s[i + 1] !== '|') { done(); i += two === '|&' ? 2 : 1; pipe.push(words = []); }
    else if (!bash && !word && /^(?:\.[\s'"]|&[^&])/.test(two) && words.every(w => FRONT.test(w.t))) { i++; words.run = true; }   // "& gc x", "$x = & 'gc' x" and ".'gc' x" run gc
    else if (/[;|&]/.test(c)) { done(); i += /[|&]/.test(c) && s[i + 1] === c ? 2 : 1; start(); }
    else if (c === '(' || (c === '{' && (bash ? !word && /\s/.test(s[i + 1]) : !word?.t.endsWith('$')))) { if (!words.length && /^[@$]$/.test(word?.t)) word = null; done(); file = false; open.push({ pipe, words: words.length ? words : null, call: /(?<!&)[&.]\s*\$?$/.test(s.slice(Math.max(0, i - 9), i)) }); i++; start(); }
    else if (c === ')' || (c === '}' && !word?.t.includes('{'))) {
      done(); i++;
      const was = open.pop();
      if (!was || (c === '}' && !PASS.test(was.words?.[0].t))) start();
      else if (bash && (!was.words || was.words.at(-1).t === 'in')) start();   // "case x in (x) cat a"
      else if (!was.words) words.after = !was.call && words.length > 0;
      else { ({ pipe, words } = was); words.push({ t: '', q: true }); }
    } else { glue(c, false); i++; }
  }
  done();
  return { pipes: pipes.filter(p => p.length > 1 || p[0].length), long };
}
/** The gate asks twice about each command. */
let last = {};
const pipesOf = (command, bash) => (last.command === command && last.bash === bash ? last : (last = { command, bash, ...cutUp(command, bash) }));

/**
 * One program with its words: { cmd, kind, power: a command of PowerShell, places, opts, files: behind a redirect or an option, into: the folders of "git -C",
 * deep: it goes into the folders below, links: it goes through links there, placed: a place stands there however its words are read, sought: the words that a search
 * or find looks for }. With an option that shell-options.mjs does not know, every word can be a place, and it can go deep and through links.
 */
function read(all, bash) {
  // "(gi src).Name, 'x*'": what a comma joins to a bracket is a place too, but not the words of -replace or -like.
  const more = all.filter(w => w.after).map(w => w.t).join(' ').split(/(?<!\S)-\w/)[0].split(COMMA).slice(1).map(t => t.trim());
  const words = all.filter(w => !w.file && !w.after), files = all.filter(w => w.file).map(w => w.t), opts = new Map(), into = [], free = [], sought = new Set(); let places = [], n = 0, sure = true, loose = 0;
  while (n < words.length - 1 && !words[n].q && FRONT.test(words[n].t)) n++;
  let cmd = !bash && words[n]?.q && !all.run && words[n - 1]?.t !== '.' ? '' : (words[n]?.t ?? '').replace(/^\$[\w:]+=/, '').replace(/^.*[\\/]|\.exe$/gi, '').toLowerCase();
  let args = words.slice(n + 1), kind = KINDS.get(cmd) ?? '', git = false, sp = cmd === 'findstr' ? FINDSTR : SPECS.get(cmd);
  if (cmd === 'git') {
    while (/^-/.test(args[0]?.t)) { const o = args.shift().t; if (/^(?:-[cC]|--(?:git-dir|work-tree|namespace))$/.test(o)) { const v = args.shift()?.t; if (o === '-C' && v) into.push(v); } }
    const sub = args.shift()?.t; sp = GIT.get(sub);
    if ((git = sub === 'grep')) { cmd = 'grep'; kind = 'search'; } else if (/^(?:diff|show|log|blame)$/.test(sub)) kind = args.some(w => w.t === '--no-index') ? 'below' : 'open';
  }
  if (!bash && cmd === 'sort' && WIN) kind = '';   // Sort-Object
  files.push(...more);
  const power = !bash && !EXTERNAL.test(cmd), out = { cmd, kind, power, files, opts, into, places, git, sought }, seek = w => { for (const x of w?.of ?? [w]) sought.add(x); };
  if (!kind) { for (const w of args) if (!w.q && /^-exp/i.test(w.t)) opts.set('expandproperty', ''); return out; }
  if (!bash) args = args.reduce((list, w) => { const last = list.at(-1); if (last && (COMMA_LAST.test(last.t) || w.t.startsWith(','))) { last.t += w.t; last.of.push(w); } else list.push({ ...w, of: [w] }); return list; }, []);
  const list = t => (bash ? [t] : t.split(COMMA).filter(Boolean)), family = /grep$/.test(cmd) ? 'grep' : cmd, goes = power ? /^(?:r|s|recurse|depth)$/ : DEEPER[family] ?? /^(?:[rRa]|recursive|archive)$/;
  if (cmd !== 'git' && !/^(?:list|search|below)$/.test(kind) || cmd === 'find') sp = null;
  const known = name => (power ? (POWER[1].has(name) ? 'value' : POWER[0].has(name) ? 'flag' : null) : sp ? optionOf(sp, name) : 'flag');
  let deep = git || cmd === 'rg' || /^(?:below|move)$/.test(kind) || /^(?:xcopy|robocopy)$/.test(cmd);
  for (let i = 0, ended = false; i < args.length; i++) {
    const { t, q } = args[i], next = () => args[++i]?.t ?? '';
    const option = (name, value, glued) => {
      const what = known(name), takes = what === 'value';
      if (!what) { sure = false; if (!value && !glued && !/^(?:[-\u2013-\u2015]|\/\w|$)/.test(args[i + 1]?.t ?? '')) loose++; }   // it may take the next word
      if (goes.test(name)) deep = true;
      opts.set(name, value || (takes && !glued ? next() : ''));
      if (/^(?:e|regexp|pattern)$/.test(name) || (cmd === 'tree' && name === 'I')) seek(args[i]);
      return takes;
    };
    if (q || ended || !(/^[-\u2013-\u2015]./.test(t) || (!bash && !power && /^\/\w/.test(t)))) free.push(t);
    else if (t === '--') ended = true;
    else if (cmd === 'find' && /^-\w\w/.test(t)) {   // its places stand in front of its tests
      for (; i < args.length && !/^-(?:exec|ok)/.test(args[i].t); i++) if (/^-i?(?:name|path|wholename|regex)$/.test(args[i].t)) seek(args[++i]);
      break;
    }
    else if (power) {
      const [, o, v] = /^[-\u2013-\u2015]+([^:]*):?([^]*)$/.exec(t), name = o.toLowerCase();
      if (/^(?:path|literalpath|lp|pspath|filepath)$/.test(name) || (name === 'name' && kind !== 'list')) { places.push(...list(v || next())); out.literal = name[0] === 'l'; }
      else option(v && name === 'name' ? 'force' : name, v);   // "-Name:0" is none
    } else if (cmd === 'findstr') { const [, letters, v] = /^.([^:]*):?([^]*)$/.exec(t.toLowerCase()); for (const x of letters) option(x, v || ' '); }
    else if (t.startsWith('--')) { const [, name, eq, v] = /^--([^=]*)(=?)([^]*)$/.exec(t); option(name, v, eq); }
    else for (let j = 1; j < t.length; j++) if (option(t[j], known(t[j]) === 'value' ? t.slice(j + 1) : '')) break;
  }
  const has = re => [...opts.keys()].some(o => re.test(o)), named = places.length > 0;
  if (kind === 'search' && !power) files.push(...['f', 'file', 'ignore-file'].map(o => opts.get(o)?.trim()).filter(Boolean));   // its patterns
  const wants = kind === 'search' && !has(cmd === 'findstr' ? /^[cg]$/ : /^(?:pattern|e|f|regexp|files?)$/), surely = places.length + free.length - loose - wants > 0;
  if (!sure) { deep = true; sought.clear(); free.push(...[...opts.values()].filter(v => v.trim())); }
  else if (wants) { const t = free.shift(); seek(args.find(w => w.t === t)); }
  else if (kind === 'list' && power) free.splice(named ? 0 : 1);   // a filter
  else if (/^(?:xcopy|robocopy)$/.test(cmd)) free.splice(1);
  else if (/^(?:move|copy)$/.test(kind) && !has(/^(?:dest|destination|newname|t)$/) && free.length + places.length > 1) free.pop();   // where it goes
  else if (kind === 'write') free.splice(named ? 0 : bash ? free.length : 1);   // the rest is the text
  places.push(...free.flatMap(list));
  if (kind === 'script') places = places.filter(p => /[\\/]/.test(p));
  if (/^(?:list|item)$/.test(kind)) places.push(...more);
  return { ...out, places, deep: deep && !(power && kind === 'search') && /^(?:list|search|below|move|copy|remove)$/.test(kind), links: !sure || has(power ? /^(?:include|exclude)$/ : THROUGH[family] ?? /^(?:L|dereference)$/),
    placed: (sure ? places.length > 0 : surely) && !places.some(p => /[$%]/.test(bare(p))) };
}

/**
 * Goes along one pipe. True: it is known where the places of all its programs come from: they stand there, or come from a list that does. Only PowerShell hands on
 * files; what a text or an object becomes there nobody knows. `visit` sees each program with the files that come to it, and gives back the folders and files it hands on.
 */
export function understood(programs, bash, visit = () => {}) {
  let lot = null, clear = true;   // what the pipe hands on: { kind: 'files' | 'text' | 'object', deep: from all folders below, paths }
  programs.forEach((words, n) => {
    const p = read(words, bash), { kind, cmd, opts } = p, takes = p.power && kind && kind !== 'cd', piped = n > 0 && takes && !p.placed;
    if (piped && (lot?.kind === 'text' ? kind !== 'search' : lot?.kind !== 'files' || (lot.deep && !['read', 'search'].includes(kind)))) clear = false;
    const paths = visit(p, n, (piped || EACH.test(cmd)) && lot?.kind === 'files' ? lot : null);
    if (PASS.test(cmd) || (lot && /^(?:write-output|echo)$/.test(cmd))) { if (opts.has('expandproperty') || !lot) lot = { kind: lot && lot.kind !== 'object' ? 'text' : 'object' }; }
    else if (takes && kind === 'list') lot = { kind: opts.has('name') ? 'text' : 'files', deep: p.deep || piped, paths };
    else if (takes && kind === 'item') { if (!piped) lot = { kind: 'files', paths }; }
    else lot = { kind: /^(?:get-content|select-string|out-string|write-output|convertto-json)$/.test(cmd) || !/-|^(?:measure|group|ft|fl|gcm)$/.test(cmd) ? 'text' : 'object' };
  });
  return clear;
}

/** The path on another computer that a call opens, or null. */
export function farPath(exec, home) {
  const a = argumentsOf(exec), bash = exec.name === 'bash', own = FAR.test(home ?? '') ? pathForm(home).replace(/\/$/, '') + '/' : null;
  const names = bash || exec.name === 'pwsh' ? [a.workdir, ...pipesOf(a.command, bash).pipes.flat().map(w => read(w, bash)).flatMap(p => [...p.places, ...p.files]).map(bare)] : [...pathsOf({ ...a, url: null }), exec.name === 'glob' ? a.pattern : null];
  return names.find(n => typeof n === 'string' && FAR.test(ntForm(n)) && !(own && (pathForm(n.trim()) + '/').startsWith(own))) ?? null;
}

/* Asking the disk */

/** Looks into folders for one decision. All chats wait meanwhile, so it ends after half a second (`cut`). */
function looker(base) {
  const opens = dir => p => (WIN ? real(p) : lead(dir, p));
  const me = { cut: false }, late = () => performance.now() > end && (me.cut = true); let end = performance.now() + 500, left = 50;
  const entries = kept(folder => { try { return readdirSync(folder, { withFileTypes: true }); } catch { return []; } });
  me.names = kept(folder => new Set(entries(folder).map(e => e.name.toLowerCase())));
  /** The paths in a folder, the real ones or ("way") as they are written. */
  const inside = (folder, wanted, way = opens(base)) => {
    const all = []; if (late()) return all;
    for (const e of entries(folder)) if (wanted(e)) { const p = join(folder, e.name), link = e.isSymbolicLink(); if (link && late()) break; all.push(link ? way(p) : p); }
    return all;
  };
  /** The folders in some folders, and what the links there lead to. */
  me.folders = paths => paths.flatMap(p => inside(p, e => !e.isFile()));
  /** All folders below, also behind links, in at most 50 ms for one decision. */
  me.behindLinks = tops => {
    const all = new Set(tops), start = performance.now(), until = end; end = Math.min(end, start + left);
    for (const folder of all) { if (late()) break; for (const p of me.folders([folder])) all.add(p); }
    left -= performance.now() - start; end = until; return [...all];
  };
  /** What a place with wildcards finds, and what really has that name: "app/[id]". */
  me.finds = (base, place, way = opens(base)) => {
    if (WIN && /(?:^|[\\/])\.\.(?:[\\/]|$)/.test(place)) place = resolve(base, place);
    const { root } = parse(place); let at = [way(resolve(base, root))];
    for (const text of place.slice(root.length).split(/[\\/]+/).filter(Boolean)) {
      const part = WILD.test(text) && partsOf(text.toLowerCase()), own = text.toLowerCase();
      at = at.flatMap(p => (part ? inside(p, e => e.name.toLowerCase() === own || fits(e.name.toLowerCase(), part), way) : [way(join(p, plain(text)))]));
    }
    return at;
  };
  return me;
}
const slashed = path => pathForm(path).replace(/\/*$/, '/');
const NO_FOLDER = /^(?:env|hk\w+|alias|function|variable|cert|wsman|registry):/i;
/** The first folder of a path stands behind something nobody knows here: "$d\x", "%CD%\x", "~name/x". */
const UNKNOWN_FRONT = /^(?:[^\\/]*[$%]|~)[^\\/]*[\\/]/;

/**
 * The closed place a call names or reaches, or null. `named`: it stands there, so no mode opens it. Else a wildcard finds it, or a list, a search, a copy or a
 * delete starts at or above it. `near`: a wildcard looked right beside it, or there was too much to look at (`cut`).
 */
export function closedPlace(exec, blocked = [], cwd) {
  if (!Array.isArray(blocked) || !blocked.length) return null;
  const answer = (c, more) => ({ shown: c.shown, keys: c.keys, ...more }), named = c => answer(c, { named: true }), a = argumentsOf(exec), bash = exec.name === 'bash', shell = bash || exec.name === 'pwsh';
  const byForm = shown => (shown ? named(blocked.find(f => f?.shown === shown) ?? { shown }) : null);
  // What a search looks for is no place. The words of a command are read below.
  const written = byForm(blockedFolderIn({ ...exec, arguments: { ...a, ...(exec.name === 'grep' && { pattern: '' }), ...(shell && cwd && { command: '' }) } }, blocked));
  if (written || !cwd) return written;
  const base = typeof a.workdir === 'string' ? lead(cwd, a.workdir) : cwd;
  const homes = [cwd, ...blocked.map(f => f?.shown)], disk = diskOnce(), eye = looker(base);
  const closed = kept(path => (mayLook(path, homes) ? blocked.find(f => closes(f, path, disk)) : undefined));
  for (const p of ['.', ...pathsOf(a)]) { const c = closed(lead(base, p)) ?? closed(resolve(base, p)); if (c) return named(c); }
  if (!shell) return null;

  // Of a file with saved keys: its folder, and the names in it.
  const shut = blocked.filter(f => f?.shown).map(f => { const own = f.keys ? dirname(f.shown) : f.shown, at = mayLook(own, []) ? real(own) : own; return { ...f, at, form: slashed(at), names: new Set([f.shown, ...(f.forms ?? [])].map(x => pathForm(x).split('/').at(-1)).filter(Boolean)), home: basename(dirname(f.shown)).toLowerCase() }; });
  const is = (c, p) => (FAR.test(p) ? closes(c, p) : c.keys ? namedLike(c, p) && slashed(dirname(p)) === c.form : slashed(p).startsWith(c.form));
  const holds = (c, p) => { if (!FAR.test(p)) return c.form.startsWith(slashed(p)); const id = idOf(p); return !!id && insideFolder(c.at, id); };
  /** Its name as a piece of a path. "data" is a common name: it is enough only of a place below the folder where the command runs, otherwise the folder above it
   * has to stand in front. `any`: the name is enough for a look at the disk. */
  const top = mayLook(base, homes) ? disk.real(base) : base, inner = slashed(top);
  const byName = (path, any) => { const parts = pathForm(path).split('/'); return shut.find(c => parts.some((x, i) => (c.keys ? x.startsWith([...c.names][0]) : c.names.has(x)) && (any || (!c.keys && c.form.startsWith(inner)) || (c.home && parts[i - 1] === c.home)))); };

  const command = String(a.command ?? ''), git = /\bgit\b/i.test(command), { pipes, long } = pipesOf(command, bash);
  let left = 400, looks = 400, at = [base], hit = null, near = null, there = null;
  /** What one word names. */
  const word = (dir, w, front) => {
    if (!w || w.length > 1000 || (!/[^\w-]/.test(w) && !eye.names(dir).has(w.toLowerCase()))) return null;   // most words of a long text are no path
    for (const f of new Set([w, bare(w), bare(plain(w)), bare(w.replace(/^(?:--?)?\w[\w-]*=/, '')), ...(git ? [w.replace(/^(?:[^:]*:(?!\/\/))+/, '')] : [])])) {
      if (!f || /^\w[\w+.-]+:\/\//.test(f)) continue;
      // "\x" can stand behind a bracket or a text: then there is no such folder at the top of the drive.
      if (front && (UNKNOWN_FRONT.test(f) || (/^[\\/](?![\\/])/.test(f) && !eye.names(parse(resolve(dir)).root).has(pathForm(f).split('/')[1])))) { const c = byName(f); if (c) return c; }
      if (front && WILD.test(f)) {   // a wildcard that fits a file with saved keys
        const at = resolve(dir, dirname(f));
        hit ??= !WILD.test(dirname(f)) && mayLook(at, homes) ? shut.find(x => x.keys && slashed(disk.real(at)) === x.form && eye.finds(dir, f).some(p => is(x, p))) : null;
      }
      // The first piece of a path is there. Of thousands only the first, and those with the name of a closed place, are looked up.
      if ((isAbsolute(f) || /^\.{1,2}(?:[\\/]|$)|[~:]/.test(f) || eye.names(dir).has(/^[^\\/]*/.exec(f)[0].toLowerCase())) && (left-- > 0 || byName(f, true))) { const c = closed(lead(dir, f)); if (c) return c; }
    }
    return null;
  };
  const names = shut.flatMap(c => [...c.names]), holdsName = t => { const low = t.toLowerCase().replace(/[\\`](?=\W)/g, ''); return names.some(n => low.includes(n)); };
  const isThere = path => left-- > 0 && mayLook(path = lead(base, bare(path)), homes) && !missing(path), ours = namesOf(shut, top);
  // In the text of a program a path with blanks is one when the folder above it is there: 'open("./Fotos 2024/x")'. "./run data/x a/../.." is none.
  const { told, texts, lines, exact } = saidBy(pipes, long, w => read(w, bash), bash, ours, t => holdsName(t) && /[\\/][^\\/]/.test(t) && !/^\S*\s.*\.\./.test(t) && isThere(dirname(t)), nearOf(blocked));
  const form = byForm(formIn(blocked, texts, exact)); if (form) return form;
  for (const w of told) { const c = word(base, w, true); if (c) return named(c); }
  // A text of many lines is mostly one that the command writes: there only its own name counts.
  for (const t of lines) if (holdsName(t)) for (const w of piecesOf(t, ours)) { const c = holdsName(w) && word(base, w, false); if (c) return named(c); }

  const seen = new Set(at), done = new Set();
  /** What one place of a program is on the disk, and whether that is or holds a closed one. */
  const look = (dir, place, p) => {
    const path = bare(place), wild = path.search(WILD), from = lead(dir, wild < 0 ? plain(path) : dirname(plain(path.slice(0, wild)) + 'x'));
    if (NO_FOLDER.test(place)) return [];
    if (looks-- <= 0) { eye.cut = true; return []; }   // too much to look at
    if (!mayLook(from, homes)) { hit ??= byName(path); return []; }
    if (wild < 0 && /[$%]/.test(path) && !disk.idOf(from)) return [];   // a variable
    const start = disk.real(from), found = wild < 0 ? [start] : eye.finds(dir, path);
    // A deep list of PowerShell, and findstr, look for the last name of their place in every folder below; a star of git goes through folders.
    // With such a name, a wildcard, -Include or -Exclude Windows PowerShell goes through links.
    const names = p.kind === 'list' && p.power, last = wild < 0 && !isFolder(start);
    const tree = !p.deep ? [] : names || p.cmd === 'findstr' || p.git ? [...found, last ? dirname(start) : start] : found;
    const tops = p.deep && (p.links || (names && (last || wild >= 0))) ? eye.behindLinks(tree) : tree;
    for (const c of shut) {
      if (found.some(f => is(c, f)) || tops.some(f => is(c, f) || holds(c, f))) hit ??= c;
      else if (wild >= 0 && holds(c, start)) near ??= c;
    }
    return found;
  };
  /** Everything below what a pipe hands on. */
  const below = (paths, links) => { if (links) paths = eye.behindLinks(paths); for (const f of [...paths, ...eye.folders(paths)]) for (const c of shut) if (is(c, f) || holds(c, f)) hit ??= c; };
  let outer = null, each = null;   // the folders before a cd in a bracket or a block, and what a block gets, with their depth
  for (const pipe of pipes) {
    if (outer && pipe.depth < outer.depth) { at = [...new Set([...outer.at, ...at])].slice(0, 8); outer = null; }
    if (each && pipe.depth <= each.depth) each = null;
    if (at.some(d => d !== base)) for (const w of pipe.flat()) for (const d of at) for (const x of wordsIn(w, ours)) if (told.has(x) && !done.has(`${d}|${x}`)) { done.add(`${d}|${x}`); there ??= word(d, x, false); }
    understood(pipe, bash, (p, n, lot) => {
      // It starts here by itself, unless it is sure that a place stands there.
      const here = (['list', 'item', 'below'].includes(p.kind) || (p.kind === 'search' && p.deep)) && !(n && (p.power || (/^(?:rg|findstr)$/.test(p.cmd) && !p.opts.has('files'))));   // grep -r and git grep do not read the pipe
      const found = at.map(d => p.into.reduce((x, y) => lead(x, y), d)).flatMap(d => {
        if (p.git && p.places.some(x => /^:(?:\/|\(top)/.test(x))) for (let up = d; ; up = dirname(up)) if (up === dirname(up) || disk.idOf(join(up, '.git'))) { look(up, '.', p); break; }   // ":/" is the top of the project
        for (const f of p.files) look(d, f, {});
        const own = p.places.flatMap(x => look(d, x, p));
        return here && !(p.placed && own.some(f => disk.idOf(f))) ? [...own, ...look(d, '.', p)] : own;
      });
      if (p.kind === 'cd') {
        const [to] = p.places, wild = WILD.test(to ?? '');
        if (pipe.depth) outer ??= { at, depth: pipe.depth };
        if (/^pop/.test(p.cmd) || to === '-') at = [...seen];
        else if (to === undefined) { if (bash) at = [homedir()]; }
        else {   // cd keeps the way through a link as text. Where a wildcard finds nothing or several, or no folder is, the shell stays; at "[id]" it can (with -LiteralPath only if none has that name)
          const text = found.length ? at.flatMap(d => eye.finds(d, bare(to), x => x)) : [];
          at = [...new Set([...(!found.every(isFolder) || (wild && (at.length * found.length !== 1 || !bash && isFolder(resolve(at[0], plain(bare(to)))) !== !!p.literal)) ? at : []), ...found, ...text])].slice(0, 8);
        }
        for (const d of at) if (seen.size < 8) seen.add(d);
      } else if (each && p.kind) below(each.paths, each.deep || p.links);
      if (!lot) return () => found;
      const paths = lot.paths();
      if (EACH.test(p.cmd)) each = { paths, deep: lot.deep, depth: pipe.depth };
      else if (p.kind === 'list' || p.deep) below(paths, lot.deep || p.links);
      else {   // the files in that folder itself, and what the links to files there open. A deep list with such a link: known limit
        const links = lot.deep || /^(?:remove|move)$/.test(p.kind) ? [] : eye.folders(paths);
        hit ??= shut.find(c => (c.keys && paths.some(f => slashed(f) === c.form)) || links.some(f => is(c, f) && !isFolder(f)));
      }
      return () => (p.kind === 'list' ? eye.folders(paths) : paths);
    });
    if (there) return named(there);
  }
  return hit ? answer(hit) : near ? answer(near, { near: true }) : eye.cut ? { near: true, cut: true } : null;
}
