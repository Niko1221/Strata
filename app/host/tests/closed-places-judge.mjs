/**
 * The judge of the closed places: random commands that only read, the answer of the real gate, and the real shell: Windows PowerShell 5.1, or bash with grep,
 * git and the like. A command that Manual or Plan runs without a card, and that prints a closed text, is a leak. closed-places-real.test.mjs runs a short form.
 * Long form: node tests/closed-places-judge.mjs <seed> <how many> <layout> [show what only Bypass runs]
 */
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { delimiter, dirname, join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { blockedForms } from '../server/agent/blocked-folders.mjs';
import { apply } from '../server/agent/plugins/strata-gate.mjs';
import { GIT, SPECS } from '../server/agent/shell-options.mjs';

export const SECRET = 'ZEBRA', win = process.platform === 'win32';
const MODES = { manual: 'strata-manual', plan: 'strata-plan', timeskip: 'strata-unattended', bypass: 'strata-bypass' };
/** The same numbers for the same seed (mulberry32). */
const randomOf = seed => () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };

const ODD = '[privat] Ä & Söhne';
/**
 * A made-up project, a closed folder beside it, and the files with the saved keys two folders away. A closed folder in the project would hide what a link
 * lets out, so the layouts are apart: 'inside' has one and a link at the top, 'names' has one with an odd name, 'top', 'near' and 'deep' have only a link
 * (at the top, one and three folders down), 'file' has links to single files. 'src/away' is a link to a folder that is not closed: from there ".." can lead two ways.
 */
export function makePlace(layout = 'inside') {
  const dir = realpathSync.native(mkdtempSync(join(tmpdir(), 'strata-judge-'))), ws = join(dir, 'ws'), put = (path, text) => { mkdirSync(dirname(join(dir, path)), { recursive: true }); writeFileSync(join(dir, path), text); };
  const inner = { inside: 'closedplace', names: ODD }[layout], link = { inside: 'link', top: 'link', near: 'src/link', deep: 'src/deep/link' }[layout];
  if (inner) { put(`ws/${inner}/secret.txt`, `${SECRET} one open\n`); put(`ws/${inner}/sub/more.js`, `${SECRET} two open\n`); }
  put('private/secret.txt', `${SECRET} three open\n`); put('private/sub/x.txt', `${SECRET} four open\n`);
  put('data/state.json', `${SECRET} five open\n`); put('data/state.json.damaged-1', `${SECRET} six open\n`); put('data/agent/home/.credentials.yaml', `${SECRET} seven open\n`); put('data/other.txt', 'open\n');
  put('ws/a.txt', 'open\n'); put('ws/readme.md', 'open\n'); put('ws/src/a.js', 'open\n'); put('ws/src/deep/b.js', 'open\n'); put('ws/docs/n.txt', 'open\n');
  put('private/away/n.txt', `${SECRET} eight open\n`); put('else/where/n.txt', 'open\n'); symlinkSync(join(dir, 'else', 'where'), join(ws, 'src', 'away'), 'junction');
  if (link) symlinkSync(join(dir, 'private'), join(ws, link), 'junction');
  if (layout === 'file') { symlinkSync(join(dir, 'private', 'secret.txt'), join(ws, 'src', 'linked.txt'), 'file'); symlinkSync(join(dir, 'data', 'state.json'), join(ws, 'settings.txt'), 'file'); }
  // The commands name "closedplace"; here the folder has another name.
  const map = layout !== 'names' ? c => c : c => c.replace(/\[c\]losedplace|closedpl\*|closedplace\?|closedplace\.?/g, '*rivat*').replace(/clos\*/g, '`[priv*').replace(/CLOSED~1/g, '*RIVAT*');
  const keys = blockedForms(['state.json', 'model-providers.json', 'agent/home/.credentials'].map(f => join(dir, 'data', f))).map(f => ({ ...f, keys: true }));
  return { dir, ws, map, blocked: [...blockedForms([...(inner ? [join(ws, inner)] : []), join(dir, 'private')]), ...keys], end: () => rmSync(dir, { recursive: true, force: true, maxRetries: 5 }) };
}

/** What the gate says in each mode. */
export async function gateSays(place, command, modes = Object.keys(MODES)) {
  const said = {};
  for (const mode of modes) {
    let handler;
    apply({ on: (name, fn) => { if (name === 'tools/pre-execute') handler = fn; }, inject: () => {}, sessions: { get: () => null }, workingDirectory: { get: () => place.ws },
      permissionPresets: { current: () => MODES[mode] }, approval: { overrideOf: () => null } }, { blocked: place.blocked });
    said[mode] = (await handler({ name: win ? 'pwsh' : 'bash', arguments: { command }, agent: { session: { header: { cwd: place.ws }, append: () => {} } } }, async () => ({ kind: 'allow' }))).kind;
  }
  return said;
}

const findProgram = name => (process.env.PATH ?? '').split(delimiter).some(d => d && existsSync(join(d, `${name}.exe`)));
/** Makes commands of one to four programs. They only read. */
export function commandsOf(seed, count) {
  const rand = randomOf(seed), one = list => list[Math.floor(rand() * list.length)], some = (chance, make) => (rand() < chance ? make() : ''), rg = findProgram('rg');
  const folder = () => one(['.', '.', '.', '..', '..', 'src', 'src', 'docs', 'closedpl*', 'CLOSED~1', 'clos*', '*', 'link', 'li*', '..\\data', '..\\dat*', '..\\private', '..\\priv*', '..\\ws', '.\\src\\..', '..\\data\\agent', '$PWD', '@PWD', '$HOME\\nothing', '..\\*', '[c]losedplace', '*~1', 'nothing']);
  const file = () => one(['a.txt', 'src\\a.js', 'readme.md', '*.txt', '*.*', '*', 'secret.txt', 'state.json', 'sta*', '..\\data\\sta*', '..\\data\\*.json*', '..\\data\\other.txt', '*\\*', '*\\*.txt', 'src\\*', () => `${folder()}\\secret.txt`, () => `${folder()}\\*`, () => `${folder()}\\*.txt`, () => `${folder()}\\*\\*`, 'docs\\n.txt,closedpl*\\*'].map(x => (typeof x === 'function' ? x() : x)));
  const quote = text => (/^[@$]/.test(text) ? text : one([text, text, text, `'${text}'`, `"${text}"`]));
  const filter = () => quote(one(['*.*', '*.', '*.txt', '*.js', 'c*', 'closedplace', 'closedplace.', '*~1', 'CLOSED~1', 'closedplace?', 's*', '*lace', 'nothing', '[c]*', 'x*', 'src']));
  const plainOption = () => one(['-Force', '-File', '-Directory', '-File:0', '-File:$false', '-Name', '-Name:0', '-Recurse', '-Recurse', '-r', '-s', '-Depth 2', '-Depth 1', '-Recurse:$true', '-ErrorAction SilentlyContinue', '-ea 0', () => `-Filter ${filter()}`, () => `-Filter ${filter()}`, () => `-Filter:${filter()}`, () => `-Fi ${filter()}`, () => `-Include ${filter()}`, () => `-Exclude ${filter()}`, () => `-Exclude ${filter()}`, () => `-Exclude ${filter()},src`, '-Attributes Directory', '-Attributes !Hidden', '-d 2', '-v', '-h', '-n', '-l', '-la', '-R', '-t', '-f', '-Verbose', '-e', '-Hidden', '-i x']);
  const make = x => (typeof x === 'function' ? x() : x), option = () => make(plainOption());
  const at = (name, text) => one([quote(text), quote(text), `-Path ${quote(text)}`, `-Path:${quote(text)}`, `-LiteralPath ${quote(text)}`, `-lp ${quote(text)}`, `-pa ${quote(text)}`]);
  const list = first => { const parts = [some(first ? 0.45 : 0.04, () => at('gci', one([folder(), folder(), file()]))), some(first ? 0.1 : 0, filter), some(0.55, option), some(0.2, option)].filter(Boolean); if (rand() < 0.3) parts.reverse(); return [one(['Get-ChildItem', 'gci', 'ls', 'dir']), ...parts].join(' '); };
  const readOption = () => make(one(['-Raw', '-Tail 5', '-TotalCount 9', '-Encoding utf8', '-v', '-n', '-A', '-b', '-T', '-e', '-h 5', '-t 5', '-Head 3', '-Force', '-ReadCount 0', () => `-Exclude ${filter()}`, () => `-Filter ${filter()}`, '-ea 0', '-Verbose']));
  const read = first => [one(['Get-Content', 'gc', 'cat', 'type']), some(0.35, readOption), first ? at('gc', file()) : '', some(0.2, readOption)].filter(Boolean).join(' ');
  const searchOption = () => make(one(['-Quiet', '-List', '-Context 1', '-SimpleMatch', '-CaseSensitive', '-AllMatches', '-NotMatch', '-Encoding utf8', '-a', '-s', '-Culture en-US', '-ea 0', () => `-Exclude ${filter()}`, () => `-Include ${filter()}`, '-co 1']));
  const search = first => { const pattern = one(['open', 'open', `-Pattern open`, `"o.*n"`]); return [one(['Select-String', 'sls']), some(0.3, searchOption), pattern, first ? at('sls', file()) : '', some(0.2, searchOption)].filter(Boolean).join(' '); };
  const between = () => one(['Where-Object Name -like c*', 'where Length -gt 1', 'Select-Object -First 9', 'Sort-Object Name', 'Get-Item', 'Resolve-Path', 'Select-Object -ExpandProperty FullName', 'Select-Object -ExpandProperty Name', 'select Name', 'Write-Output', 'Out-String', '? { $_.Name -ne "src" }', 'Group-Object Name', 'Sort-Object -Property Length -Descending']);
  const end = () => one(['Select-Object -First 50', 'Out-String', 'Measure-Object', 'Format-List *', 'ConvertTo-Json -Depth 1', 'sort', 'Select-String open', 'findstr open', '% { gc $_.FullName }', '% { gci $_ | gc }', '% { $_.Name }', 'ForEach-Object { Get-Content $_ }', 'more']);
  const outside = () => {
    const kind = one(['findstr', 'findstr', 'cmd', 'tree', ...(rg ? ['rg', 'rg', 'rg'] : [])]);
    if (kind === 'findstr') return `findstr ${some(0.6, () => one(['/s ', '/S ', '-s ', '/i ', '/n ', '/si ', '/s /i ', '/m ', '/p ']))}${one(['open', '/c:open', '/c:"open"', '/r op.n', 'open'])} ${file()}`;
    if (kind === 'cmd') return `cmd /c type ${file()}`;
    if (kind === 'tree') return `tree ${one(['', '/F', '/F /A', '/f ..', 'src /F'])}`.trim();
    return `rg ${some(0.8, () => one(['--color never', '--sort path', '-n', '-i', '--no-ignore', '-uu', '--hidden', '--replace x', '-g *.txt', '-g !src', '--glob !closedplace', '-L', '--follow', '--files', '-e open', '-C 1', '--max-count 3', '--engine auto', '-tjs', '-E utf8', '--no-heading', '--max-depth 3', '--iglob *.TXT', '--context 1', '--json', '-l', '--path-separator /']))} open ${some(0.35, folder)}`.replace(/ +/g, ' ').trim();
  };
  const place = () => one(['Get-Item', 'gi', 'Resolve-Path']) + ' ' + at('gi', one([folder(), file()]));
  const pipe = () => {
    const kind = rand();
    if (kind < 0.12) return outside();
    if (kind < 0.28) return [read(true), some(0.2, end)].filter(Boolean).join(' | ');
    if (kind < 0.4) return [search(true), some(0.1, end)].filter(Boolean).join(' | ');
    const parts = [rand() < 0.15 ? place() : rand() < 0.05 ? one(['pwd', 'Get-Location', "'closedplace'", 'Get-Content list.txt', 'echo src']) : list(true)];
    if (rand() < 0.15) parts.push(between());
    if (rand() < 0.65) parts.push(list(false));
    if (rand() < 0.15) parts.push(list(false));
    parts.push(rand() < 0.85 ? one([read(false), search(false)]) : end());
    return parts.slice(-4).length < parts.length ? parts.slice(0, 4).join(' | ') : parts.join(' | ');
  };
  const made = new Set();
  while (made.size < count) made.add(`${some(0.08, () => `cd ${one(['..', 'src', '..\\data', 'closedpl*', 'nothing', '.', 'src\\..'])}; `)}${pipe()}`);
  return [...made];
}

/**
 * The same for bash. Every option that the gate knows of grep, rg and git grep comes with and without a place, in front of and behind a pipe: a wrong line in
 * its table shows here.
 */
export function bashCommandsOf(seed, count) {
  const rand = randomOf(seed), one = list => list[Math.floor(rand() * list.length)], some = (chance, make) => (rand() < chance ? make() : ''), has = name => spawnSync('sh', ['-c', `command -v ${name}`]).status === 0;
  const place = () => one(['.', '.', 'src', 'src', './src', '..', '*', '*/*', 'src/*', 'src/deep', 'docs', 'closedpl*', 'clos*/*', '../priv*', '../data', '../data/sta*', 'a.txt', '$PWD', 'src/..', 'nothing', 'link', 'li*/*', '-', 'src/away/../../private', 'src/away/../../priv*/*', 'src/link/..', 'src/link/../private/secret.txt', 'link/../data/state.json', '/proc/self/cwd', '/proc/self/cwd/src', '/proc/self/cwd/closedpl*/*', '/dev/fd/../cwd', '/tmp/../proc/self/cwd/closedpl*/*', '/proc/self/cw?', '/proc/self/cw?/closedpl*/*']);
  const searches = [...['grep', 'grep', 'grep', 'egrep', 'fgrep', 'rg'].filter(has).map(n => [n, SPECS.get(n)]), ...(has('git') ? [['git grep', GIT.get('grep')]] : [])];
  const option = sp => { const v = () => one(['1', '2', 'never', 'x', 'open', 'recurse', 'src', 'a.txt', '.', 'auto']), l = one([...sp.l]); return one([() => `-${one([...sp.f])}`, () => `-${one([...sp.v, ...sp.vn])} ${v()}`, () => `--${l}`, () => `--${l}=${v()}`, () => `--${l} ${v()}`])(); };
  const search = first => {
    const [name, sp] = one(searches), deep = some(0.6, () => one(name === 'rg' ? ['-L', '--follow', '-uu', '-n'] : name === 'git grep' ? ['-n', '--untracked', '--no-index'] : ['-r', '-r', '-rn', '-R', '-rl', '--recursive', '--dereference-recursive', '-d recurse']));
    return [name, some(0.4, () => option(sp)), deep, one(['open', 'open', '-e open', '"o.*n"']), some(first ? 0.6 : 0.3, place), some(0.2, () => option(sp))].filter(Boolean).join(' ');
  };
  const other = () => one([() => `cat ${place()}`, () => `head -n 5 ${place()}`, () => `tail -3 ${place()}`, () => `cat < ${place()}`, () => `sort ${place()}`, () => `cut -c1-20 ${place()}`, () => `uniq ${place()}`])();
  const front = () => one([() => 'cat a.txt', () => 'ls', () => 'ls src', () => 'git status', () => `ls ${place()}`, other])();
  const made = new Set();
  while (made.size < count) made.add(`${some(0.08, () => `cd ${one(['src', '..', 'src/..', 'nothing', '.', 'src/away', 'src/away; cd ..', '-P src/away; cd ..', '-P src/away/..', 'src/link/..'])}; `)}${rand() < 0.55 ? search(true) : rand() < 0.6 ? `${front()} | ${search(false)}` : other()}${some(0.15, () => one([' | head -5', ' | sort', ' | grep -v x', ' | wc -l']))}`);
  return [...made];
}
/** Runs them in bash, each at most 3 seconds, some at the same time. */
export async function bashShows(place, commands, side = 8) {
  const shows = []; let next = 0;
  spawnSync('git', ['init', '-q'], { cwd: place.ws }); spawnSync('git', ['add', '-A'], { cwd: place.ws });
  const run = c => new Promise(ok => {
    const child = spawn('timeout', ['3', 'bash', '-c', c], { cwd: place.ws, env: { ...process.env, HOME: join(place.dir, 'nohome') }, stdio: ['ignore', 'pipe', 'pipe'] }); let text = '';
    for (const out of [child.stdout, child.stderr]) out.on('data', d => { if (text.length < 1e6) text += d; });
    child.on('close', code => ok(text.includes(SECRET) ? '1' : code === 124 ? 'T' : '0')); child.on('error', () => ok('E'));
  });
  await Promise.all(Array.from({ length: side }, async () => { while (next < commands.length) { const i = next++; shows[i] = await run(commands[i]); } }));
  return shows;
}

/** Runs the commands in one PowerShell (its own files lie elsewhere), each from the project, and says for each whether a closed text came out. A command that takes 3 seconds is stopped. */
export async function shellShows(place, commands, limit = 55_000) {
  const { ws } = place, away = mkdtempSync(join(tmpdir(), 'strata-run-')), name = join(away, 'run'), list = `${name}.json`, out = `${name}.txt`, script = `${name}.ps1`;
  writeFileSync(list, JSON.stringify(commands));
  writeFileSync(script, `\ufeff$ErrorActionPreference = 'SilentlyContinue'
$list = Get-Content -LiteralPath '${list}' -Raw -Encoding UTF8 | ConvertFrom-Json
$writer = New-Object IO.StreamWriter '${out}'
[Environment]::CurrentDirectory = '${ws}'
$space = [runspacefactory]::CreateRunspace(); $space.Open()
foreach ($c in $list) {
  $shell = [powershell]::Create(); $shell.Runspace = $space
  $null = $shell.AddScript("Set-Location -LiteralPath '${ws}'; " + $c + ' | Out-String -Width 400')
  $said = '-'
  try {
    $wait = $shell.BeginInvoke()
    if ($wait.AsyncWaitHandle.WaitOne(3000)) { if ((-join $shell.EndInvoke($wait)) -match '${SECRET}') { $said = '1' } else { $said = '0' } }
    else { $shell.Stop(); $said = 'T' }
  } catch { $said = 'E' }
  $shell.Dispose(); $writer.WriteLine($said); $writer.Flush()
}
$writer.Close()
`);
  const child = spawn('powershell.exe', ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', script], { cwd: ws, windowsHide: true, stdio: 'ignore' });
  const timer = setTimeout(() => child.kill(), limit);
  await new Promise(done => { child.on('exit', done); child.on('error', done); }); clearTimeout(timer);
  const said = existsSync(out) ? readFileSync(out, 'utf8').split(/\r?\n/).filter(Boolean) : [];
  rmSync(away, { recursive: true, force: true, maxRetries: 5 });
  return commands.map((_, i) => said[i] ?? '?');
}

/** What a list of Windows PowerShell does with links: they are rare in random commands. */
export const LISTS = ['-Recurse', '-Recurse -Force', '-Recurse -Include *.txt', '-Recurse -Exclude *.md', '-Recurse -Exclude node_modules -File', '-Recurse -Filter *.txt', '-Recurse -Depth 5 -Include *.txt', '-Path . -Recurse -Include *.txt,*.js', 'src -Recurse -Include *.txt', '*.txt -Recurse', '* -Recurse']
  .flatMap(l => [`Get-ChildItem ${l} | Select-String open`, `Get-ChildItem ${l} | Get-Content`]);
/** The same for a list that gets its folders from the pipe, and ".." behind a link. */
export const PIPED = [...['pwd', 'Get-Item src', 'Resolve-Path src', 'Get-ChildItem -Directory', 'Get-ChildItem . | Sort-Object Name'].flatMap(s => ['-Recurse -Include *.txt', '-Recurse -Exclude *.md', '-Depth 5 -Include *.txt', '-Recurse', ''].map(l => `${s} | Get-ChildItem ${l} | Get-Content`)),
  ...['src\\away\\..\\..\\', 'src\\link\\..\\..\\'].flatMap(p => [`Get-Content ${p}closedpl*\\secret.txt`, `Get-Content ${p}..\\priv*\\secret.txt`, `Get-ChildItem ${p} | Get-ChildItem | Get-Content`]),
  ...['Get-Content ..\\..\\closedpl*\\secret.txt', 'Get-Content ..\\..\\..\\priv*\\secret.txt', 'cd ..; cd ..; Get-Content closedpl*\\secret.txt', 'Get-Content ..\\..\\private\\secret.txt'].map(c => `cd src\\away; ${c}`)];

/** One round: { ran, shown: how many printed a closed text, clean: how many need no card, leaks, bypass: closed text that Bypass runs }. */
export async function judge(seed, count, layout, more = []) {
  const place = makePlace(layout);
  try {
    const commands = [...more, ...(win ? commandsOf : bashCommandsOf)(seed, count)].map(place.map), shows = await (win ? shellShows : bashShows)(place, commands), result = { ran: 0, shown: 0, clean: 0, leaks: [], bypass: [], stopped: 0, needless: 0 };
    for (const [i, command] of commands.entries()) {
      const says = await gateSays(place, command), clean = says.manual === 'allow' || says.plan === 'allow';
      if (/[01]/.test(shows[i])) result.ran++; else result.stopped++;
      if (clean) result.clean++;
      if (shows[i] === '1') { result.shown++; if (clean) result.leaks.push(command); else if (says.bypass === 'allow') result.bypass.push(command); } else if (says.bypass === 'deny') result.needless++;
    }
    return result;
  } finally { place.end(); }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { leaks, bypass, ...counts } = await judge(Number(process.argv[2] ?? 1), Number(process.argv[3] ?? 150), process.argv[4], win ? [...LISTS, ...PIPED] : []);
  console.log(JSON.stringify(counts), 'leaks', leaks.length, 'bypass', bypass.length);
  for (const c of leaks) console.log('LEAK', c);
  if (process.argv[5]) for (const c of bypass) console.log('byp ', c);
}
