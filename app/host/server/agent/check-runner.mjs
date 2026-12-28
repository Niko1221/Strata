/**
 * Runs one check command and says what the host saw: passed, failed, or could not run ("unknown").
 *
 *   failed    the check ended and is red.
 *   unknown   nothing is known about the work, so it never accepts a goal. `fixable` = something in the project can change it (no tests yet, a missing script), else
 *             it is the computer (a program that is not installed, the sandbox, a stop). A program that was there before the work and is gone is never failed:
 *             when the computer lost it, right work would be taken back.
 *   `before`  the result before the work. What ended properly then and is a fixable unknown now was broken by the work: failed.
 *
 * A check is one program with arguments, started directly (a .cmd through cmd.exe). Never through PowerShell: 5.1 turns every exit code into 1.
 */
import { spawnSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { rm } from 'node:fs/promises';
import { existsSync, lstatSync, mkdirSync, readFileSync, readdirSync, readlinkSync, realpathSync, statSync, symlinkSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { delimiter, dirname, extname, isAbsolute, join, posix, relative, resolve, sep } from 'node:path';
import { savedNames, secretParts } from './plugins/strata-results.mjs';

const WIN = process.platform === 'win32';
export const LEAST_MS = 60_000, WATCH_MS = 5000;
const LIMIT_MS = 300_000, QUIET_MS = 30_000;
export const KEEP = 2 * 1024 * 1024;      // bytes kept of each stream, the end wins
/** No CI=1: it turns warnings into errors in some tools. dotnet speaks the language of Windows; npx would fetch a missing program and run it. */
const CHECK_ENV = { NO_COLOR: '1', FORCE_COLOR: undefined, PAGER: 'cat', GIT_PAGER: 'cat', PYTHONIOENCODING: 'utf-8', NODE_TEST_CONTEXT: undefined, DOTNET_CLI_UI_LANGUAGE: 'en', npm_config_yes: 'false' };

// ---- the command

/** One program and its arguments, or { error }. `cd folder && program` and `npm --prefix folder` are { dir }, everything else that needs a shell is refused: its exit code would lie. */
export function parseCommand(text) {
  let rest = String(text ?? '').trim().replace(/\s+2>&1$/, ''), dir = '.', word = null, quote = '';      // both streams are read anyway
  const go = f => { const to = f.replace(WIN ? /\\/g : /$^/, '/'); dir = posix.normalize(isAbsolute(to) ? to : `${dir}/${to}`).replace(/(?<=[^:/])\/$/, ''); };
  for (let cd; (cd = /^cd\s+(?:\/d\s+)?("[^"]+"|'[^']+'|[^\s"'&|;]+)\s*(?:&&|;)\s*/i.exec(rest)); rest = rest.slice(cd[0].length)) go(cd[1].replace(/^["']|["']$/g, ''));
  const argv = [], bad = c => ({ error: `A check is one program with its arguments. ${c} is not possible here. Put the steps into a script and name the script.` });
  for (let i = 0, c; (c = rest[i]) !== undefined; i++) {
    if (quote === '"' && /^\\"[^\s"]/.test(rest.slice(i, i + 3))) { word += '"'; i++; continue; }      // \" is a letter, but "C:\my folder\" ends there
    if (c === '\n' || c === '\r') return bad('A second line');
    if (quote) { if (c === quote) quote = ''; else if (quote === '"' && (c === '$' || c === '`')) return bad(`"${c}"`); else word += c; } 
    else if (c === '"' || c === "'") { quote = c; word ??= ''; } 
    else if (/\s/.test(c)) { if (word !== null) argv.push(word); word = null; } 
    else if (/[;|&<>`$]/.test(c)) return bad(`"${c}"`);
    else word = (word ?? '') + c;
  }
  if (quote) return { error: 'A quotation mark in the check is not closed.' };
  if (word !== null) argv.push(word);
  if (!argv.length) return { error: 'The check is empty.' };
  if (/^(?:npm|pnpm|yarn|bun)(?:\.cmd)?$/.test(argv[0])) for (let i = 1; i < argv.length && argv[i] !== '--' && (argv[0].startsWith('npm') || argv[i][0] === '-'); i++) {      // the package that is asked. Only npm takes the flag behind the name of the script
    const m = /^(?:--prefix|--dir|--cwd|-C)(?:=(.+))?$/.exec(argv[i]); if (m && (m[1] ?? argv[i + 1])) { go(m[1] ?? argv[i + 1]); argv.splice(i--, m[1] ? 1 : 2); }
  }
  if (/^\w+=/.test(argv[0])) return bad('Setting a variable');
  if (/^(?:[A-Z][a-z]+-[A-Z]\w+|echo|dir|type|exit|true|if|set|cd)$/.test(argv[0])) return bad(`The shell word "${argv[0]}"`);
  return { argv, dir };
}

/** Windows names are equal in any case, a spread copy of process.env is not: {Path, PATH}. The later one wins. */
function mergeEnv(...all) { const got = new Map(); for (const e of all) for (const [k, v] of Object.entries(e ?? {})) got.set(WIN ? k.toUpperCase() : k, [k, v]); return Object.fromEntries(got.values()); }
const isFile = p => { try { return statSync(p).isFile(); } catch { try { return lstatSync(p).isSymbolicLink(); } catch { return false; } } };      // a Windows app alias is a link that nobody can follow
/** Windows has a python.exe that only opens the Store. A real Python from the Store lies in the same folder. */
const isStub = p => { try { return /WindowsApps/i.test(p) && /AppInstallerPythonRedirector/i.test(readlinkSync(p)); } catch { return false; } };
const ALSO = { python: ['python3', 'py'], python3: ['python', 'py'], py: ['python', 'python3'] };      // one program, another name on another computer
/** The folders from the one of the check up to the project folder, whose name may be written in another way. */
const upTo = (cwd, root) => { const up = [cwd]; while (relative(root, up.at(-1)) && dirname(up.at(-1)) !== up.at(-1)) up.push(dirname(up.at(-1))); return up; };
/** A bare name is looked up in the project's own tools (from the folder of the check upwards), then in PATH, never in the current folder. */
function findProgram(name, cwd, env, root = cwd) {
  const ends = WIN && !/\.(?:exe|cmd|bat|com|ps1)$/i.test(name) ? (env.PATHEXT ?? '.COM;.EXE;.BAT;.CMD').split(';').filter(e => /^\.(com|exe|bat|cmd)$/i.test(e)) : [''];
  const inside = (folders, names) => { for (const n of names) for (const f of folders) for (const e of ends) { const p = resolve(f, n + e); if (isFile(p) && !isStub(p)) return p; } return null; };
  if (/[\\/]/.test(name)) return inside([cwd], [name]);
  const up = upTo(cwd, root), path = Object.entries(env).find(([k]) => k.toUpperCase() === 'PATH')?.[1] ?? '', names = [name, ...(Object.hasOwn(ALSO, name) ? ALSO[name] : [])];
  const mine = up.flatMap(d => ['.venv', 'venv', 'env'].map(v => join(d, v)).filter(v => existsSync(join(v, 'pyvenv.cfg'))).map(v => join(v, WIN ? 'Scripts' : 'bin')));
  return inside([...mine, ...up.map(d => join(d, 'node_modules', '.bin'))], names)
    ?? inside([...path.split(delimiter).map(f => f.replaceAll('"', '')).filter(isAbsolute), ...(name === 'node' ? [dirname(process.execPath)] : [])], names);
}

/** -> { argv, cwd } ready to start, or { cause, fixable, error }. */
export function planCommand(command, { root, env: given = process.env }) {
  const env = mergeEnv(given);
  const p = parseCommand(command);
  if (p.error) return { cause: 'bad-command', fixable: false, error: p.error };
  const top = resolve(root), cwd = resolve(top, p.dir), from = relative(top, cwd), name = p.argv[0], own = /[\\/]/.test(name);
  if (from === '..' || from.startsWith('..' + sep) || isAbsolute(from)) return { cause: 'bad-command', fixable: false, error: 'The check leaves the project folder.' };
  if (!existsSync(top)) return { cause: 'system', fixable: false, error: 'The project folder is not there.' };
  if (!existsSync(cwd)) return { cause: 'missing-file', fixable: true, error: `${p.dir} was not found.` };
  const file = findProgram(name, cwd, env, top), args = p.argv.slice(1);
  if (!file) {
    const here = resolve(cwd, name), end = extname(name).toLowerCase(), by = { '.py': 'python', '.sh': 'bash', '.js': 'node', '.mjs': 'node', '.cjs': 'node' }[end];
    if (own && existsSync(here)) return { cause: 'bad-command', fixable: false, error: `${name} cannot be started by itself here. Write the program in front of it${by ? `: ${by} ${name}` : '.'}` };
    if (!own && ['', '.bat', '.cmd'].some(e => existsSync(here + e))) return { cause: 'missing-program', fixable: false, error: `${name} is no installed program. If the file of the project is meant, write ./${name}` };
    const wants = d => { try { return readFileSync(join(d, 'package.json'), 'utf8').includes(`"${name}":`); } catch { return false; } };
    if (!own && !/^(?:npm|pnpm|yarn|bun)$/.test(name) && upTo(cwd, top).some(wants)) return { cause: 'missing-program', fixable: true, error: `${name} was not found. package.json names it, but its packages are not installed.` };
    return { cause: own ? 'missing-file' : 'missing-program', fixable: own, error: `${name} was not found.` };
  }
  const end = extname(file).toLowerCase();
  if (WIN && (end === '.cmd' || end === '.bat')) {
    if ([file, ...args].some(a => /[&|<>^%"]/.test(a))) return { cause: 'bad-command', fixable: false, error: 'The path or an argument of this check holds a sign that cmd.exe would read as an order. Put the command into a script of package.json.' };
    return { cwd, argv: [env.ComSpec ?? env.COMSPEC ?? join(env.SystemRoot ?? 'C:\\Windows', 'System32', 'cmd.exe'), '/d', '/c', 'call', file, ...args] };   // "call": without it cmd.exe drops the first and the last quote
  }
  if (end === '.ps1') return { cwd, argv: [findProgram('powershell', cwd, env) ?? 'powershell.exe', '-NoLogo', '-NoProfile', '-NonInteractive', '-File', file, ...args] };
  return { cwd, argv: [file, ...args] };
}

// ---- starting it. An exec gives { exit, out, err, timedOut, aborted, watch, left, denied, error }

const SECRET = /KEY|TOKEN|SECRET|PASS(?:W|PHRASE|$)|CREDENTIAL|WEBHOOK|_(?:PAT|AUTH)$|_(?:PASS|PWD)(?:_|$)|^STRATA_|^DSH_/i, PASSWORD_IN_ADDRESS = /^[a-z][a-z0-9+.-]*:\/\/[^\s/@]*:[^\s/@]+@|^https?:\/\/[^\s/@]+@|^https:\/\/[^\s?]*hooks?[./]|(?:^|[?&;])\s*(?:password|pwd)=/i;
/** What a check may see. A forbidden name is undefined, the word of the Harness for "take it away". An empty text would be another value. */
export function checkEnv(given) {
  const out = {}; for (const [e, take] of [[process.env, false], [given, true]]) for (const [k, v] of Object.entries(e)) if (v === undefined || SECRET.test(k) || PASSWORD_IN_ADDRESS.test(v)) out[k] = undefined; else if (take) out[k] = v;
  return out;
}
/** The saved keys that no text of a goal may show, the longest first. `names`: what the person called a value of a tool server. */
export const keysIn = (env, names = new Map()) => [...new Set(Object.entries(env).filter(([k, v]) => v && SECRET.test(k)).flatMap(([k, v]) => [...(PASSWORD_IN_ADDRESS.test(v) ? [v] : []), ...secretParts(names.get(k) ?? (/^STRATA_(?:API|LOCAL|SEARCH|MCP)_/.test(k) ? 'KEY' : k), v)]))].sort((a, b) => b.length - a.length);
const WATCHING = /(?:waiting|watching) for (?:file )?changes/i, SURE = /press h (?:\+ enter )?to show help|Watch Usage|changes before (?:re)?start/i;
/** A watch mode says so and is silent then. A server beside the tests can say it too: longer silence. `least`: so long this check is known to work. */
export const listen = (end, least = 0) => { let tail = '', t; return { hear: s => { if (!s) return; clearTimeout(t); tail = (tail + s).slice(-400); const sure = SURE.test(tail); if (sure || WATCHING.test(tail)) t = setTimeout(end, Math.max(least, sure ? WATCH_MS : QUIET_MS)); }, stop: () => clearTimeout(t) }; };

/** Ends a check after `ms` in which the computer was awake. */
export function limit(ms, end, now = () => performance.now()) {
  const step = ms / Math.ceil(ms / 5000); let left = ms, at = now();
  const t = setInterval(() => { const n = now(); left -= Math.min(n - at, step * 2); at = n; if (left <= 1) { clearInterval(t); end(); } }, step); return t;
}

/** Linux & macOS: ends what still carries the mark of a check (a program with its own session is not in the process group), and says whether there was anything. */
async function endMarked(mark) {
  const token = `CHECK_RUN=${mark}`;
  const find = () => {
    if (process.platform === 'linux') {
      return readdirSync('/proc').filter(p => { try { return /^\d+$/.test(p) && readFileSync(`/proc/${p}/environ`, 'latin1').includes(token); } catch { return false; } }).map(Number);
    }
    const r = spawnSync('/bin/ps', ['eww', '-axo', 'pid=,command='], { encoding: 'utf8', maxBuffer: 16 * 1024 * 1024 });
    if (r.status !== 0 || !r.stdout) return [];
    const out = [];
    for (const line of r.stdout.split('\n')) {
      if (!line.includes(token)) continue;
      const m = /^\s*(\d+)\s+/.exec(line);
      const pid = m ? Number(m[1]) : 0;
      if (pid > 0 && pid !== process.pid) out.push(pid);
    }
    return out;
  };
  for (let i = 0; i < 50; i++) {
    const all = find(); if (!all.length) return i > 0;
    for (const p of all) try { process.kill(p, 'SIGKILL'); } catch { /* gone */ }
    await new Promise(ok => setTimeout(ok, 20));
  }
  return true;
}

/** Inside the Harness: its Job object ends every program the check started. Same confinement as the assistant's own commands. */
export const harnessExec = (ctx, policy) => async ({ argv, cwd, env, timeoutMs, quietMs, signal }) => {
  let confined = null;
  if (policy.mode !== 'danger-full-access') { try { confined = await ctx.sandbox.confine(argv, policy, signal); } catch (e) { return { denied: true, error: String(e?.message ?? e), out: '', err: '' }; } }
  const stop = new AbortController(), r = { exit: null, out: '', err: '' };
  const end = why => { if (!stop.signal.aborted) { r[why] = true; stop.abort(); } };
  const onAbort = () => end('aborted'), late = limit(timeoutMs, () => end('timedOut')), watch = listen(() => end('watch'), quietMs);
  signal?.addEventListener('abort', onAbort, { once: true }); if (signal?.aborted) onAbort();
  let h; const seen = { stdout: 0, stderr: 0 }, poll = setInterval(() => { for (const k in seen) { const x = h?.collected[k].readFrom(seen[k]); if (x) { seen[k] = x.nextOffset; watch.hear(x.text); } } }, 1000);
  try {
    const cap = { maxBytes: KEEP }, mark = (process.platform === 'linux' || process.platform === 'darwin') && randomUUID();
    h = ctx.subprocess.spawn({ argv: confined?.argv ?? argv, cwd, env: { ...checkEnv(env), ...(mark && { CHECK_RUN: mark }) }, graceMs: 1000, signal: stop.signal, stdio: { stdin: 'ignore', stdout: cap, stderr: cap } });
    r.exit = (await h.done).exitCode;
    if (!(await h.waitForExit(AbortSignal.timeout(300)))) { if (!stop.signal.aborted) { r.left = true; h.terminate(); } await h.waitForExit(AbortSignal.timeout(5000)); }      // the next check must not start beside it
    if (mark && await endMarked(mark) && !stop.signal.aborted) r.left = true;
  } catch (e) { r.error = String(e?.message ?? e); } finally { clearInterval(late); clearInterval(poll); watch.stop(); signal?.removeEventListener('abort', onAbort); }
  if (h) { r.out = h.collected.stdout.readFrom(0).text; r.err = h.collected.stderr.readFrom(0).text; }
  for (const key of keysIn(process.env, savedNames())) for (const s of ['out', 'err']) r[s] = r[s].replaceAll(key, () => '[redacted]');      // here, so that rows, requests and the comparison with an earlier result have the same words
  if (confined && r.exit) r.denied = [...confined.denialSignatures, 'EPERM', 'EACCES'].some(s => `${r.err}\n${r.out}`.toLowerCase().includes(s.toLowerCase()));
  return r;
};

// ---- reading the output

/** No colours and links, only the end of a progress line. Without the two limits the patterns below need seconds. */
export function tidy(s) {
  const out = []; let empty = 0;
  for (const raw of String(s ?? '').replace(/\u001b(?:\][^\u0007\u001b]*(?:\u0007|\u001b\\)|\[[0-9;?]*[ -/]*[@-~])|\0/g, '').split('\n')) {
    const l = raw.trimEnd(), line = l.slice(l.lastIndexOf('\r') + 1, l.lastIndexOf('\r') + 2001); empty = line ? 0 : empty + 1; if (empty < 3) out.push(line);
  }
  return out.join('\n');
}
const num = (s, word) => { let n = 0; for (const m of String(s ?? '').matchAll(new RegExp(`(\\d+)\\s+(?:${word})\\b`, 'gi'))) n += Number(m[1]); return n; };
const named = (s, word) => { let n = 0; for (const m of s.matchAll(new RegExp(`(?<!expected )(?:${word})\\s*[=:]\\s*(\\d+)`, 'gi'))) n += Number(m[1]); return n; };
/** Every summary a runner prints: [runner, pattern, match -> [pass, fail, skip]]. A test file that cannot even be loaded counts as one failure. */
const SUMMARY = [
  ['node', /^(?:#|\S+) tests \d+\n(?:(?:#|\S+) suites \d+\n)?(?:#|\S+) pass (\d+)\n(?:#|\S+) fail (\d+)\n(?:#|\S+) cancelled (\d+)\n(?:#|\S+) skipped (\d+)\n(?:#|\S+) todo (\d+)$/gm, m => [+m[1], +m[2] + +m[3], +m[4] + +m[5]]],
  ['vitest', /^(?: *Test Files {2}(.*)\n)? *Tests {2,}(no tests|.*\(\d+\))$/gm, m => [num(m[2], 'passed'), Math.max(num(m[2], 'failed'), num(m[1], 'failed')), num(m[2], 'skipped|todo')]],
  ['jest', /^(?:Test Suites: +(.*)\n)? *Tests: +(.*(?:\d+ total|\(\d+ assertions?\)))$/gm, m => [num(m[2], 'passed'), Math.max(num(m[2], 'failed'), num(m[1], 'failed')), num(m[2], 'skipped|todo')]],      // Pest writes the same line
  ['pytest', /^(?:(?:=+ )?(?:no tests ran|[1-9]\d* (?:passed|failed|errors?|skipped|deselected|xfailed|xpassed)\b.*)|=+ \d+ warnings?) in [\d.:]+ ?s.*$/gm, m => [num(m[0], 'passed|xpassed'), num(m[0], 'failed|errors?'), num(m[0], 'skipped|xfailed')]],
  ['unittest', /^Ran (\d+) tests? in .*\n+(OK|FAILED|NO TESTS RAN)(.*)$/gm, m => { const f = named(m[3], 'failures|errors|unexpected successes'), s = named(m[3], 'skipped|expected failures'); return [Math.max(0, m[1] - f - s), f, s]; }],
  ['cargo', /^test result: .*$/gm, m => [num(m[0], 'passed'), num(m[0], 'failed'), num(m[0], 'ignored')]],
  ['dotnet', /^.*Failed:\s*(\d+), Passed:\s*(\d+), Skipped:\s*(\d+), Total:\s*\d+.*$/gm, m => [+m[2], +m[1], +m[3]]],
  ['dotnet', /^(?:Test summary: )? *total: \d+,?\s+failed: (\d+),?\s+succeeded: (\d+),?\s+skipped: (\d+)/gm, m => [+m[2], +m[1], +m[3]]],
  ['dotnet', /^Total tests: \d+\n(?: +(?:Passed|Failed|Skipped): \d+\n?)+/gm, m => [named(m[0], 'Passed'), named(m[0], 'Failed'), named(m[0], 'Skipped')]],
  ['maven', /^.*Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: (\d+)$/gm, m => [m[1] - m[2] - m[3] - m[4], +m[2] + +m[3], +m[4]]],
  ['junit', /^\[ +(\d+) tests skipped +\]\n.*\n.*\n\[ +(\d+) tests successful +\]\n\[ +(\d+) tests failed +\]$/gm, m => [+m[2], +m[3], +m[1]]],
  ['phpunit', /^OK \((\d+) tests?(?:, \d+ assertions?)?\)$|^Tests: (\d+), Assertions: .*$|^Tests run: (\d+), {2}Failures: \d+$/gm, m => { const f = named(m[0], 'Failures|Errors'), s = named(m[0], 'Skipped|Incomplete'); return [(m[1] ?? m[2] ?? m[3]) - f - s, f, s]; }],
  ['rspec', /^(\d+) examples?, (\d+) failures?(.*)$/gm, m => { const s = num(m[3], 'pending'); return [m[1] - m[2] - s, +m[2] + num(m[3], 'errors?'), s]; }],
  ['ctest', /^\d+% tests passed, (\d+) tests? failed out of (\d+)$/gm, m => [m[2] - m[1], +m[1], 0]],
  ['playwright', /^Running \d+ tests? using \d+ workers?[\s\S]*/gm, m => { const n = w => num([...m[0].matchAll(/^ {2}\d+ [a-z ]+(?= \(|$)/gm)].join('\n'), w); return [n('passed|flaky'), n('failed|interrupted'), n('skipped|did not run')]; }],
  ['mocha', /^ {2}(\d+) passing\b.*(?:\n\s+\d+ pending)?(?:\n\s+\d+ failing)?$/gm, m => [+m[1], num(m[0], 'failing'), num(m[0], 'pending')]],
  ['ava', /^ {2}\d+ (?:tests? (?:passed|failed|skipped)|uncaught exceptions?)$(?:\n {2}\d+ .*$)*/gm, m => [num(m[0], 'tests? passed'), num(m[0], 'tests? failed|uncaught exceptions?|unhandled rejections?'), num(m[0], 'tests? (?:skipped|todo)')]],
];
const NONE = /^(?:(?:Error: |\[INFO\] )?No tests? (?:files? )?(?:found|were found|ran|to run|executed|is available)\b.*|collected 0 items|"?Error: no test specified"? *|No examples found\.|1\.\.0(?: .*)?|> Task :\S*[tT]est NO-SOURCE)$/m;

/** How many tests ran, or null when no known runner spoke. Several summaries are added. red = another runner in the same output named failed tests. */
export function testTotals(text) {
  const t = tidy(text), none = runner => ({ runner, pass: 0, fail: 0, skip: 0, ran: 0, lastFail: 0 });
  for (const [i, [runner, re, read]] of SUMMARY.entries()) {
    const all = [...t.matchAll(re)].map(read); if (!all.length) continue;
    const s = all.reduce((a, b) => a.map((x, i) => x + b[i]), [0, 0, 0]);
    // node counts a file without tests as one passed test that has the name of the file
    if (runner === 'node') s[0] = Math.max(0, s[0] - [...t.matchAll(/^(?:✔|ok \d+ -) (?:\S+|(?=.*(?<![a-z])(?:tests?|spec)[\\/.]).*)\.[cm]?[jt]sx?(?: \([\d.]+m?s\))?$/gim)].length);
    const red = SUMMARY.slice(i + 1).some(([other, re, read]) => other !== runner && [...t.matchAll(re)].some(m => read(m)[1]));
    return { runner, pass: s[0], fail: s[1], skip: s[2], ran: s[0] + s[1], lastFail: all.at(-1)[1], ...(red && { red }) };
  }
  // go without -v and Gradle name only the failed tests, so they give no number
  const go = [...t.matchAll(/^\s*--- (PASS|FAIL|SKIP):/gm)].map(m => m[1]), packs = [...t.matchAll(/^(ok|FAIL|\?)\s+\S+.*$/gm)];
  if (go.length || packs.some(m => /\[no test files\]|\t/.test(m[0]))) {
    if (packs.length && packs.every(m => /\[no test(?: files|s to run)\]/.test(m[0]))) return none('go');
    const n = k => go.filter(x => x === k).length;
    return go.includes('PASS') ? { runner: 'go', pass: n('PASS'), fail: n('FAIL'), skip: n('SKIP'), ran: n('PASS') + n('FAIL'), lastFail: n('FAIL') } : null;
  }
  return NONE.test(t) && !/^> Task :\S*[tT]est(?: UP-TO-DATE| FROM-CACHE)?$/m.test(t) ? none('unknown') : null;
}

const FILE = /\.[cm]?[jt]sx?$/, NOT_RED = /^\s*✖ .+ \([\d.]+m?s\) # |^\s*not ok .*(?<!\\)# (?:TODO|SKIP)\b/;
const NAME = [/^\s*✖ (?!failing tests:|\d+ problems? \(|No tests)(.+?)(?: \([\d.]+m?s\))?$/, /^\s*not ok \d+ - (.+)$/, /^\s*FAIL\s{1,2}(\S.* > .+)$/, /^ {2}● (?!Test suite failed|Console$|Cannot log)(\S.*)$/, /^(?:FAILED|ERROR) (\S+?::[^\s[]+(?:\[.*?\](?= - |$))?)/,
  /^(?:FAIL|ERROR): (\w+ \([\w.]+\).*)$/, /^\s*--- FAIL: (\S+)/, /^test (.+?) \.\.\. FAILED$/, /^\s*Failed (\S.*?) \[[^\]]*\d m?s\]$/, /Test\s+#\d+: (\S+) \.+[^*]*\*\*\*(?!Skipped|Not Run \(Disabled)/, /^\d+\) (\w\S*::\S.*)$/, /^rspec \S+ # (.+)$/,
  /^(\S+ > .+) FAILED$/, /^\[ERROR\]\s+(\S+?)\s+(?:-- )?Time elapsed: .*<<< (?:FAILURE|ERROR)!$/, /^\s*\d+\) (.+ › .+?)(?: ─+)?$/];
/** Mocha: the path of a test over several lines, the last one ends with a colon. AVA: the title alone, then the place. */
const NAMES = [/^ {2}\d+\) ((?!Failure:|Error:)\S.*(?:\n {7,}\S.*)*):$/gm, /^ {2}(\S.*)\n\n {2}\S+\.[cm]?[jt]sx?:\d+$/gm];
const nameIn = l => { if (!NOT_RED.test(l)) for (const re of NAME) { const m = re.exec(l); if (m) return m[1].replaceAll('\\#', '#').replace(/:\d+:\d+(?= › )/g, '').trim(); } return null; };
/** The file of a test stands before the name (node, jest, rspec) or behind it (node tap; go: the package, for all names since the last one). */
const BEFORE = /^test at (.+):\d+:\d+$|^\s*FAIL\s+((?:(?! > ).)+\.[cm]?[jt]sx?)(?: \([\d.]+ m?s\))?$|^rspec '?(.+?)(?::\d+|\[[\d:,]+\]'?) # /, BEHIND = /^\s+location: '(.+):\d+:\d+'$|^FAIL\t(\S+)\t[\d.]+s$/;
/** Node writes the groups before a test, less indented. Its list of failures at the end is complete and has the files, but no groups. */
const GROUP = /^\s*(?:▶ |# Subtest: )(.+?)(?: \([\d.]+m?s\))?$/, LINE = /^\s*(?:[✔✖] (.+?)(?: \([\d.]+m?s\).*)?|(?:not )?ok \d+ - (.+?)(?: # .*)?)$/, deep = l => l.length - l.trimStart().length;
function namesIn(t) {
  const red = [], tree = new Map(), count = new Map(), slash = s => s.replace(/\\+/g, '/'), put = (e, file) => { const f = slash(isAbsolute(file) ? file.replace(/^.*[\\/]/, '') : file); if (f !== slash(e.name)) e.file = f; };
  let file = '', last = [], groups = []; for (const l of t.split('\n')) {
    const at = deep(l), g = GROUP.exec(l)?.[1]; if (g) { groups = [...groups.filter(x => x.at < at), { at, name: g.replaceAll('\\#', '#') }]; continue; }
    const b = BEFORE.exec(l)?.slice(1).find(Boolean), n = nameIn(l), a = !n && last.length && BEHIND.exec(l), m = LINE.exec(l), e = { name: n }; if (b) file = b;
    if (m && !file) {
      const own = groups.find(x => x.at === at && x.name === n); groups = groups.filter(x => x.at < at); if (own?.red) continue;      // the end of a group whose red tests are named
      const up = groups.map(x => x.name).join(' › '), key = up + '\n' + (m[1] ?? m[2]), no = (count.get(key) ?? 0) + 1; count.set(key, no);
      if (n) { for (const x of groups) x.red = true; e.at = () => [up, count.get(key) > 1 && `${no} of ${count.get(key)}`].filter(Boolean).join(' › '); tree.set(n, tree.get(n) ?? []).get(n).push(e.at); }
    } else e.list = !!m;
    if (n) { put(e, file); red.push(e); last.push(e); } else if (a) { for (const e of a[1] ? last.slice(-1) : last) put(e, a[1] ?? a[2]); last = []; }
    if (m || (n && !l.startsWith('  ●'))) file = '';
  }
  for (const re of NAMES) for (const m of t.matchAll(re)) red.push({ name: m[1].replace(/\n\s+/g, ' › ') });
  const place = all => { const w = [...new Set(all.map(f => f() || (all[1] ? 'no group' : '')))]; return w.length > 5 ? '' : w.join(' | '); }, full = red.some(e => e.list), all = new Map([...tree].map(([n, x]) => [n, place(x)]));
  return red.filter(e => !full || !e.at).map(e => [e.file, e.at ? e.at() : e.list && all.get(e.name), e.name].filter(Boolean).join(' › '));
}
/** Each red test: package (npm says it), file and group where the runner gives them, then the name. A name that is red in several groups gets all of them, "a.mjs › cart | user › empty". */
export const failedTests = text => tidy(text).split(/^> (\S+)@\S* \S+$/m).flatMap((p, i, all) => (i % 2 ? [] : namesIn(p).map(n => (i ? `${all[i - 1]} › ${n}` : n))));

/** Each bare name with its red tests and the words of their places. More names than red tests: some were said twice. */
const reds = r => { const all = r?.failed ?? [], got = new Map(); for (const n of all.length > r?.tests?.fail ? new Set(all) : all) if (!FILE.test(n)) { const at = n.split(/ [›>|] |::/), k = at.pop(); if (!got.has(k)) got.set(k, { all: [], at: new Set() }); got.get(k).all.push(n); for (const w of at) got.get(k).at.add(w); } return got; };
const rest = (x, y) => { const has = new Set(y), left = x.filter(n => !has.has(n)); return [...new Set(left.length ? left : x)]; }, hidden = r => Math.max(0, (r.tests?.fail ?? 0) - r.failed.length);
/** "2 of 3" among tests of one name says something only beside another "of 3". */
const elsewhere = (y, x) => [...y].some(w => { const of = /^\d+( of \d+)$/.exec(w)?.[1]; return !x.has(w) && (!of || [...x].some(v => v.endsWith(of))); });
/** Certainly worse (the bare name was not red, or is red more often), certainly better, and doubt (only the place is new). known = the runner names its tests. The result from before keeps 200 names. */
export function against(before, now) {
  const a = reds(before), b = reds(now), green = before?.state === 'passed', worse = [], doubt = [], better = [], none = { all: [], at: new Set() }; if (now.state !== 'passed' && (!b.size || (!green && !a.size))) return { known: false, worse, doubt, better };
  const cut = before?.failed?.length >= 200 && now.tests?.fail <= before.tests?.fail;
  for (const k of new Set([...a.keys(), ...b.keys()])) {
    const x = a.get(k) ?? none, y = b.get(k) ?? none, more = y.all.length - x.all.length; if (more < 0) better.push(...rest(x.all, y.all).slice(0, -more)); if (cut || !y.all.length) continue;
    if (more > 0) worse.push(...rest(y.all, x.all)); else if (elsewhere(y.at, x.at) || (!more && elsewhere(x.at, y.at))) doubt.push(...rest(y.all, x.all));
  }
  if (!cut) { worse.push(...now.failed.filter(n => FILE.test(n) && !before?.failed?.includes(n))); if (!green && b.size && hidden(now) > hidden(before)) doubt.push('a test without a name'); }
  return { known: true, worse, doubt, better };
}
const CAUSE = /AssertionError|\b(?:[A-Z]\w*)?(?:Error|Exception)\b(?: \[\w+\])?:|^\s*E\s{2,}\S|panicked at|\berror [A-Z]+\d+: |error\[E\d+\]|\berror: |\bERROR: |^\s*\d+:\d+\s+error\s|got .*want |: error:|^\s*error:? (?:'|\|-)|Expected:|Failure: |^\s*→ |^Failed asserting|^\s+\S+_test\.go:\d+: |: undefined: |: syntax error|threshold .*not met|FATAL ERROR/;
const NO_CAUSE = /^\s*throw |^error: (?:test failed|aborting|could not compile)|npm (?:error|ERR!)/;
const FRAME = /^\s*(?:[#ℹ] )?(?:at |File ".*(?:lib|site-packages)|\^+\s*$|~+)|node:internal|node_modules|^\s*(?:[#ℹ] )?(?:generatedMessage|code|operator|diff|failureType|duration_ms|type|location|stack|suites|cancelled|skipped|todo|test at)\b|^\W*failing tests:?$|^\s*(?:---|\.\.\.|\{|\})\s*$/;
const HERE = /^\s*at .*[\\/].*:\d+(?::\d+)?\)?(?: \{)?$/, VALUES = /^\s*(?:expected|received|actual|left|right|got|but was)\s*:/i;

/** first = the cause in one line, key = equal when the same thing fails again, excerpt = the lines worth reading. */
export function readFailure(text, max = 1200) {
  const lines = tidy(text).split('\n').filter(l => l.trim()), names = failedTests(text), who = names.find(n => !FILE.test(n)) ?? names[0] ?? '', last = who.split(/ [›>] /).at(-1);
  const cause = l => CAUSE.test(l) && !NO_CAUSE.test(l);
  let at = -1;      // the cause under the name of this test, not the first one of the output
  const own = who.split(' › ').find(x => FILE.test(x)) + ':', here = (l, i) => l.includes(last) && [i && /^test at .*/.exec(lines[i - 1])?.[0], ...lines.slice(i + 1, i + 5).filter(x => /^\s+location: /.test(x))].some(x => x && x.replace(/\\+/g, '/').includes(own)), mine = who.includes(' › ') ? lines.findIndex(here) : -1;      // two files can have a test of this name
  if (who) for (let i = mine < 0 ? lines.length - 1 : mine; i >= 0 && at < 0; i--) if (lines[i].includes(last)) for (let k = i; k < lines.length && k <= i + 15 && (k === i || !nameIn(lines[k])); k++) if (cause(lines[k])) { at = k; break; }
  if (at < 0) at = lines.findIndex(cause);
  const sure = at >= 0; if (!sure) at = lines.findLastIndex(l => !FRAME.test(l) && !nameIn(l)); if (at < 0) at = lines.length - 1;
  const bare = (lines[at] ?? '').trim(); let line = bare;      // "strictly equal:" says little without the two values below it
  for (let k = at + 1, n = 0; sure && k < lines.length && k < at + 8 && n < 3; k++) { if (FRAME.test(lines[k]) || /^\s*\+ actual - expected/.test(lines[k])) continue; if (!/:(?: \|-)?$/.test(line) && !VALUES.test(lines[k])) break; line += ' ' + lines[k].trim(); n++; }
  const plain = s => s.toLowerCase().replace(/(?:file:\/\/\/)?[a-z]:[\\/][^\s:)'"]+|(?:\/[\w.@-]+){2,}/gi, 'PATH').replace(/0x[0-9a-f]+/g, '#').replace(/\d+(?:[.:]\d+)*/g, '#').replace(/\s+/g, ' ').trim();
  const keep = new Set(), said = new Set(); let size = 0;
  const add = (i, any) => { const l = lines[i]?.slice(0, 300); if (!l || keep.has(i) || said.has(l) || size + l.length >= max || (!any && FRAME.test(l))) return; const p = plain(l), old = said.has(p); said.add(l).add(p); if (old) return; keep.add(i); size += l.length + 1; };
  if (sure) { for (let k = at - 1; k <= at + 5; k++) add(k); for (let k = at + 1; k < at + 12; k++) if (HERE.test(lines[k] ?? '') && !/node:|node_modules/.test(lines[k])) { add(k, true); break; } }      // the first place in the project
  for (let i = Math.max(0, lines.length - 2); i < lines.length; i++) add(i);
  for (let i = 0; i < lines.length && size < max - 40; i++) if (CAUSE.test(lines[i]) || nameIn(lines[i])) for (let k = i - 1; k <= i + 5; k++) add(k);
  for (let i = lines.length - 3; i >= 0 && i > lines.length - 200 && keep.size < 8; i--) add(i);
  const show = []; let before = -1; for (const i of [...keep].sort((a, b) => a - b)) { if (before >= 0 && lines.slice(before + 1, i).some(l => !FRAME.test(l))) show.push('…'); show.push(lines[i].slice(0, 300)); before = i; }
  const real = names.filter(n => !FILE.test(n));
  return { failed: names, first: (who && !line.includes(last) ? `${who}: ${line}` : line).slice(0, 300), key: `${plain([...(real.length ? real : names)].sort().slice(0, 5).join('|'))}~${plain(bare)}`.slice(0, 300), excerpt: show.join('\n'), sure };
}

// ---- the answer

const answer = (state, cause, more) => ({ state, cause, fixable: false, tests: null, failed: [], first: '', key: '', excerpt: '', warn: [], ...more });
/** What did not run to its end, seen beside the result before the work. */
const halted = (cause, fixable, first, before) => { const had = !!before && before.state !== 'unknown', gone = had && !fixable && cause === 'missing-program'; return { state: had && fixable ? 'failed' : 'unknown', fixable: gone || (fixable && !had), first: gone ? `${first} It was there at the start.` : first, key: cause }; };
const NO_TOOL = /'([^'\n]+)' (?:is not recognized as an internal|n'est pas reconnu en tant que)|"([^"\n]+)" (?:ist entweder falsch geschrieben|no se reconoce como un comando)|^(?:\S*\/)?(?:ba|da|z|k)?sh: (?:(?:line )?\d+: )?([^\s:]+): (?:command )?not found$|npx canceled due to missing packages.*?\["([^"]+)/im;
const FULL = /ENOSPC: no space left|No space left on device|not enough space on the disk|paging file is too small/i;
/** A package manager that starts scripts of other packages, or several at once. */
const WIDE = /\b(?:npm|pnpm|yarn|bun)(?:\.\w+)?\s(?:.*\s)?(?:-ws?|-r|-F|--filter|--recursive|(?:--)?workspaces?)(?=[\s=]|$)|(?:^|[\s"'/])(?:turbo|lerna|nx|npm-run-all2?|run-[sp]|concurrently)(?:\.cmd)?\s/m;
const COUNTS = /(?:^|[\\/ ])(?:node(?:\.exe)? .*--test|pytest|unittest|vitest|jest|mocha|ava|playwright test|phpunit|rspec|ctest|dotnet(?:\.exe)? test|cargo(?:\.exe)? test)(?:\.\w+)?(?: |$)/m;

const TOOL = /^(?:pytest|mypy|ruff|flake8|pylint|black|coverage|tox|nox|build|pip)(?:\.|$)/;

/** `r` comes from an exec above. */
export function judge(r, before = null) {
  const here = r.cwd && (r.cwd + sep).replaceAll('\\', '\\\\'), out = tidy(here ? r.out?.replaceAll(here, '') : r.out), text = [out, tidy(r.err)].filter(Boolean).join('\n'), tests = testTotals(text), base = { exit: r.exit ?? null, tests, text, out }, ran = tests?.ran > 0;
  const read = (more, { sure, ...f } = readFailure(text)) => ({ ...base, ...f, ...more });
  const no = (...why) => { const h = halted(...why, before); return answer(h.state, why[0], h.state === 'failed' ? read(h) : { ...base, ...h, excerpt: text ? readFailure(text, 600).excerpt : '' }); };
  if (r.aborted) return no('stopped', false, 'The check was stopped.');
  if (r.watch) return no('watch-mode', true, 'The check waits for file changes and never ends. Use the form that runs once.');
  if (r.timedOut) return no('time-limit', true, ran ? `The tests ended (${tests.pass} passed, ${tests.fail} failed) but the program did not. Something keeps it open: a server, a timer, a connection, a watch mode.${r.limit ?? ''}` : `The check did not end in time.${r.limit ?? ''}${text.trim() ? ` Its last line: ${text.trim().split('\n').at(-1).trim().slice(0, 160)}` : ''}`);
  if (r.denied) return no('sandbox', false, 'The permission mode does not allow what the check does.');
  if (r.error) return no('system', false, `The check could not start: ${r.error}`);
  if (r.exit === 0xC0000142 || (r.exit && !ran && FULL.test(text))) return no('system', false, 'The computer has no space or memory left for the check.');      // a project may have tests about a full disk
  if (r.exit === 0) {
    if (tests?.lastFail) return answer('failed', 'totals', read({ warn: ['The command ended with 0 although tests failed.'] }));
    if (tests && !ran) return no('no-tests', true, tests.skip ? `No test ran, ${tests.skip} are skipped.` : 'No test ran.');
    const had = before?.tests?.ran ?? 0, warn = [];
    if (tests?.fail || tests?.red || /^\d+ tests? completed, \d+ failed/m.test(text)) warn.push('An earlier part of the output names failed tests, though the command ended with 0.');
    if (tests && had > tests.ran) warn.push(`Fewer tests ran than before: ${tests.ran}, it was ${had}.`);
    if (!tests && had) warn.push(`Before the work ${had} tests ran. Now the output names none.`);
    const what = [(r.argv ?? []).join(' '), ...text.matchAll(/^> .*$/gm)].join('\n');
    if (!tests && !had && (COUNTS.test(what) || /^\[INFO\] Tests are skipped/m.test(text) || (WIDE.test(what) && /\btest/.test(what)))) warn.push('The output does not say how many tests ran.');
    return answer('passed', 'exit', { ...base, warn, ...(r.left && { left: true }) });
  }
  if (!ran && /npm (?:error|ERR!) Missing script|Couldn't find a script named|ERR_PNPM_NO_SCRIPT/i.test(text)) return no('missing-script', true, 'package.json has no such script.');
  const tool = !ran && NO_TOOL.exec(text)?.slice(1).find(Boolean); if (tool) return no('missing-tool', true, `A program that the project needs is missing: ${tool}`);
  if (r.exit === 9009 || r.exit === 127 || (!ran && /has no installed distributions/i.test(text))) return no('missing-program', false, 'A program that the check needs is not installed.');
  const lib = r.argv?.includes('-m') && r.argv[r.argv.indexOf('-m') + 1];      // with a traceback the module was there and something that it needs is missing: red
  if (lib && !tests && !/^Traceback/m.test(text) && new RegExp(`No module named '?${lib.replace(/\W.*$/, '')}\\b`).test(text)) return TOOL.test(lib) ? no('missing-program', false, `${lib} is not installed.`) : no('missing-file', true, `There is no module ${lib}, in the project or installed.`);
  const f = readFailure(text), crash = r.exit === null || (r.exit >= 0xC0000000 && r.exit < 0xFFFFFF00);
  if (tests && !ran) return no('no-tests', true, `No test ran.${f.sure ? ' ' + f.first : ''}`);
  const first = !text.trim() ? r.exit === null ? 'The check was ended by a signal and printed nothing.' : `The check ended with ${r.exit} and printed nothing.` : crash && !f.sure ? `${r.exit === null ? 'The check was ended by a signal' : `The program crashed (0x${r.exit.toString(16).toUpperCase()})`}. Its last line: ${f.first}`.slice(0, 300) : f.first;
  return answer('failed', tests?.fail ? 'tests' : 'exit', read({ first }, f));
}

/**
 * `cacheDir`: Python keeps compiled files by size and second, so a repair of equal length in the same second would test the old code.
 * `lastKey`: the last known failure. A new and quick one is run once more; is that green, a third run decides, and `flaky` stays.
 */
export async function runCheck(o) {
  const env = mergeEnv(o.env ?? process.env), plan = planCommand(o.command, { root: o.root, env });
  if (plan.error) return { ...answer('', plan.cause, halted(plan.cause, plan.fixable, plan.error, o.before)), exit: null, text: '', out: '', ms: 0, runs: 0 };
  const known = o.before?.state === 'passed' ? o.before.ms : 0, most = o.limitMs ?? LIMIT_MS;
  const timeoutMs = known ? Math.min(most, Math.max(LEAST_MS, known * 10)) : most;
  const limit = ` The limit was ${Math.round(timeoutMs / 1000)} s.${known ? ` Before the work it took ${Math.max(1, Math.round(known / 1000))} s.` : ''}`, cache = o.cacheDir ?? join(tmpdir(), 'strata-check-cache');
  const once = async () => { const s = Date.now(), a = judge({ argv: plan.argv, cwd: plan.cwd, limit, ...await o.exec({ argv: plan.argv, cwd: plan.cwd, env: mergeEnv(env, CHECK_ENV, { PYTHONPYCACHEPREFIX: cache }), timeoutMs, quietMs: known * 2, signal: o.signal }) }, o.before), ms = Date.now() - s;
    if (/[\\/]side-[\d-]+$/.test(o.root)) await rm(join(cache, resolve(o.root).replace(/^[a-z]:/i, '')), { recursive: true, force: true }).catch(() => {});      // a side folder lives once, its compiled files would stay for ever
    return { ...a, ms }; };
  const a = await once();
  if (a.state !== 'failed' || o.repeat === false || a.key === o.lastKey || a.ms > LEAST_MS || a.cause === 'time-limit' || o.signal?.aborted) return { ...a, runs: 1 };
  const b = await once(); if (b.state !== 'passed') return { ...a, runs: 2 };
  const c = await once(), flaky = { runs: 3, flaky: true };
  return c.state === 'passed' ? { ...c, ...flaky, first: a.first, key: a.key, failed: a.failed, warn: [...c.warn, `The check failed once and passed twice on the same files: ${a.first}`] } : { ...a, ...flaky, warn: [...a.warn, 'The check is unsteady: it also passed once on the same files.'] };
}

// ---- what belongs to the tests

/** Settings of a test runner, by the name of the file. */
const runnerSettings = f => /(^|\/)(?:(?:vitest|jest|playwright|karma|cypress|\.?mocha)[^/]*\.[\w.]+|\.mocharc[^/]*|pytest\.ini|tox\.ini|phpunit\.xml(?:\.dist)?|\.rspec|conftest\.py)$/i.test(f);
const LOADS = /(?:from|import|require\()\s*['"]?(?:node:test|(?:node:)?assert|unittest|pytest|vitest|chai|@jest)\b/;
/** Files that say what "good" is: tests, their data, snapshots, and the settings of the runners. test-connection.mjs is one only when its text loads a test library. */
export const isTestSide = (f, text) => /(^|\/)(?:[\w.-]+[._-])?(tests?|specs?|e2e|cypress|__(?:tests|mocks|fixtures|\w*snapshots)__|fixtures|testdata)\//i.test(f) || /(?:^|\/|[._-])(tests?|spec|cy|e2e)\.[a-z]+$/i.test(f) || /(^|\/)test_[^/]*\.py$|_test\.(go|py|rb)$|\.(?:snap|feature)$/i.test(f)
  || /[a-z0-9]Tests?\.(?:java|kt|cs|php|swift)$/.test(f) || runnerSettings(f) || (/(^|\/)(?:test[^/]*\.py|test-[^/]+\.[cm]?[jt]sx?)$/i.test(f) && LOADS.test(text));

/** What an `npm test` really runs: the script, its pre and post parts, and the scripts it names. */
export function scriptText(command, packageJson) {
  let scripts; try { scripts = JSON.parse(packageJson ?? '').scripts ?? {}; } catch { return ''; }
  const got = new Map(), add = text => { for (const m of String(text).matchAll(/\b(?:(?:npm|pnpm|yarn|bun)(?:\.cmd)?(?:\s+-\S+)*\s+(?:run\s+|run-script\s+)?(?:-\S+\s+)*|node(?:\.exe)?\s+--run[\s=]+)([\w:.-]+)/g)) for (const n of ['pre' + m[1], m[1] === 't' ? 'test' : m[1], 'post' + m[1]]) if (scripts[n] && !got.has(n)) { got.set(n, scripts[n]); add(scripts[n]); } };
  add(parseCommand(command).argv?.join(' ') ?? command); return [...got].map(([n, s]) => `${n}: ${s}`).join('\n');
}
/** Does the command start scripts that this package.json does not show? Then every package.json of the project can hold them. */
export const farScripts = (command, packageJson) => { const s = scriptText(command, packageJson); return WIDE.test(`${command}\n${s}`) || /\bcd\s|\s(?:--prefix|--cwd|--dir|-C)\b/.test(s) || (!s && /^(?:npm|pnpm|yarn|bun)(?:\.cmd)?$/.test(parseCommand(command).argv?.[0])); };

// ---- the side folder

const DEPS = ['node_modules', '.venv', 'venv', 'env'];        // never a build folder: the side run would write into the project
const link = (to, at) => { mkdirSync(dirname(at), { recursive: true }); symlinkSync(to, at, 'junction'); };
/** One link per package. A workspace package leads to the side folder, caches like .vite stay out of the project. */
function linkModules(root, side, rel) {
  const from = join(root, rel), to = join(side, rel); mkdirSync(to, { recursive: true });
  const one = name => {
    let real; try { real = realpathSync(join(from, name)); if (!statSync(real).isDirectory()) return; } catch { return; }
    const inside = relative(root, real);
    link(!inside.startsWith('..') && !isAbsolute(inside) && !inside.split(sep).includes('node_modules') ? join(side, inside) : join(from, name), join(to, name));
  };
  for (const n of readdirSync(from)) {
    if (n.startsWith('.') && n !== '.bin' && n !== '.pnpm') continue;
    if (n.startsWith('@')) { for (const m of readdirSync(join(from, n))) one(join(n, m)); } else one(n);
  }
}
/** Writes `files` (Map path -> hash) into the new folder `side`. */
export async function makeSide({ root, side, files, lay }) {
  const real = realpathSync(root), folders = new Set(['']);
  for (const [f] of files) for (let x = dirname(f); x !== '.' && !folders.has(x); x = dirname(x)) folders.add(x);
  await lay(side, [...files]);
  for (const d of folders) for (const n of DEPS) { const rel = join(d, n), at = join(real, rel); if (n === 'node_modules') { if (existsSync(at)) linkModules(real, side, rel); } else if (existsSync(join(at, 'pyvenv.cfg'))) link(at, join(side, rel)); }
  return side;
}
