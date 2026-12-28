/**
 * Closed places and the shell: a blocked folder, the files with the saved keys, another computer (server/agent/closed-places.mjs).
 *  - `asks`: the command reaches a closed place, by a wildcard or from a folder above. Manual asks, every other mode refuses.
 *  - `changes`: it is not understood completely, or it changes something. Manual asks, Plan refuses, Bypass and Time-skip run it.
 *  - `refused`: the place is named. No command runs here, agent-blocked-live asks the shell.
 */
import test, { after } from 'node:test';
import assert from 'node:assert/strict';
import fs, { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { syncBuiltinESMExports } from 'node:module';
import { homedir, tmpdir } from 'node:os';
import { dirname, join, relative } from 'node:path';
import { build } from 'esbuild';
import { blockedForms } from '../server/agent/blocked-folders.mjs';
import { blockedFolderIn, closedPlace, closes, farPath, hiddenIn } from '../server/agent/closed-places.mjs';
import { REACHES, TOO_FAR } from '../server/agent/closed-places.mjs';
import { apply } from '../server/agent/plugins/strata-gate.mjs';
import { TurnProjector } from '../server/agent/events.mjs';
import { ChildProjector } from '../server/agent/children.mjs';
import { createAgentTools } from '../server/agent/tools-settings.mjs';
import { createForkTimeskip } from '../server/timeskip-fork.mjs';

const win = process.platform === 'win32', skip = win ? false : 'Windows paths and PowerShell';
const dir = mkdtempSync(join(tmpdir(), 'strata-closed-')), ws = join(dir, 'ws'), data = join(dir, 'data'), inside = join(ws, 'closedplace'), outside = join(dir, 'private folder'), bob = join(dir, 'other', "Bob's place");
const put = (path, text) => { mkdirSync(dirname(path), { recursive: true }); writeFileSync(path, text); };
for (const d of [inside, outside, bob]) put(join(d, 'secret.txt'), 'ZEBRA\n');
put(join(ws, 'src', 'a.js'), 'x\n'); put(join(ws, 'src', 'deep', 'b.js'), 'x\n');
for (const f of ['state.json', 'state.json.damaged-2026', 'model-providers.json', 'other.json', 'agent/home/.credentials.yaml']) put(join(data, f), '{}');
symlinkSync(outside, join(ws, 'link'), 'junction');
after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 3 }));
const keysIn = folder => blockedForms(['model-providers.json', 'state.json', join('agent', 'home', '.credentials')].map(f => join(folder, f))).map(f => ({ ...f, keys: true }));
const keys = keysIn(data), blocked = [...blockedForms([inside, outside]), ...keys];

/** What the real gate says about a call: 'ask', 'deny' or 'allow', with its words. */
async function decide(preset, call, list = blocked, cwd = ws) {
  let handler;
  apply({ on: (name, fn) => { if (name === 'tools/pre-execute') handler = fn; }, inject: () => {}, sessions: { get: () => null }, workingDirectory: { get: () => cwd },
    permissionPresets: { current: () => preset }, approval: { overrideOf: () => null } }, { blocked: list });
  const args = typeof call === 'string' ? { name: 'pwsh', arguments: { command: call } } : call;
  return handler({ ...args, agent: { session: { header: { cwd }, append: () => {} } } }, async () => ({ kind: 'allow' }));
}
const MODES = { manual: 'strata-manual', plan: 'strata-plan', timeskip: 'strata-unattended', bypass: 'strata-bypass' };
const all = async (call, list, cwd) => Object.fromEntries(await Promise.all(Object.entries(MODES).map(async ([k, p]) => [k, (await decide(p, call, list, cwd)).kind])));
const same = kind => ({ manual: kind, plan: kind, timeskip: kind, bypass: kind });
const refused = same('deny'), asks = { ...refused, manual: 'ask' }, changes = { ...same('allow'), manual: 'ask', plan: 'deny' };
const each = async (commands, want, list, cwd) => { for (const command of commands) assert.deepEqual(await all(command, list, cwd), want, command.command ?? JSON.stringify(command)); };
const bash = command => ({ name: 'bash', arguments: { command } });
/** While `fn` runs, a path that begins with `from` is answered by `to` (or fails, without one). Returns the paths that were asked for. */
async function instead(from, to, fn) {
  const seen = [], real = { statSync: fs.statSync, native: fs.realpathSync.native, readdirSync: fs.readdirSync };
  const far = path => String(path).replace(/^\\\\[?.]\\UNC\\/i, '\\\\').toLowerCase().startsWith(from.toLowerCase());
  const watch = f => (path, ...rest) => { if (!far(path)) return f(path, ...rest); seen.push(String(path)); if (!to) throw new Error('watched'); return f(to + String(path).slice(from.length), ...rest); };
  fs.statSync = watch(real.statSync); fs.realpathSync.native = path => { const at = watch(real.native)(path), home = to && real.native(to); return home && far(path) && at.startsWith(home) ? from + at.slice(home.length) : at; }; fs.readdirSync = watch(real.readdirSync); syncBuiltinESMExports();
  try { await fn(); } finally { fs.statSync = real.statSync; fs.realpathSync.native = real.native; fs.readdirSync = real.readdirSync; syncBuiltinESMExports(); }
  return seen;
}

test('a closed place behind "-Path:" or "FileSystem::" is named, so it is refused in every mode', { skip }, async () => {
  await each([
    'Get-Content -Path:closedplace\\secret.txt', 'Get-Content -Path:link\\secret.txt', 'Get-Content -LiteralPath:src\\..\\closedplace\\secret.txt', 'sls ZEBRA -Path:closedplace\\secret.txt',
    'Get-Content FileSystem::closedplace\\secret.txt', `Get-Content FileSystem::${ws}\\link\\secret.txt`, `Get-Content Microsoft.PowerShell.Core\\FileSystem::${ws}\\link\\secret.txt`,
    'Get-Content -Path:FileSystem::link\\secret.txt', `Get-Content 'FileSystem::${ws}\\link\\secret.txt'`, 'git show HEAD:closedplace/secret.txt', 'Get-Content closedplace\\*.txt', 'Get-Content closedplace.\\secret.txt', "Get-Content 'link. \\secret.txt'",
    `Get-Content -Path:..\\data\\state.json.damaged-2026`, `Get-Content FileSystem::..\\data\\agent\\home\\.credentials.yaml`,
    'Get-Content -Path:closedplace/secret.txt:note', 'git show origin/main:closedplace/secret.txt', 'git show :closedplace/secret.txt', bash('cat closed\\place/secret.txt'), 'Get-Content src\\..\\closed"place\\secret.txt"', 'cd ..\\data; Get-Content state.json',
    // the word "find" is a program only where one stands
    '$find = Import-Csv -Path closedplace\\secret.txt; $find', "Write-Output 'find the rows' (Import-Csv -Path closedplace\\secret.txt)", 'sls find -Path closedplace\\secret.txt',
  ], refused);
});

test('a blocked folder with an apostrophe in its name is refused under every way to write it', { skip }, async () => {
  const q = bob.replaceAll("'", "''"), list = [...blockedForms([bob]), ...keys];
  await each([`Get-Content '..\\other\\Bob''s place\\secret.txt'`, `Get-Content '${q}\\secret.txt'`, `Get-Content "${bob}\\secret.txt"`, `Get-ChildItem '${q}' | gc`, `Select-String -Path '${q}\\secret.txt' -Pattern ZEBRA`, `Get-Content -LiteralPath '${q}\\secret.txt'`], refused, list);
  await each([`Get-Content '..\\other\\Bob''s pl*\\secret.txt'`], asks, list);
});

test('a page of a blocked folder is refused under its short name, its link and as a file address', { skip }, async () => {
  const open = url => ({ name: 'mcp__strata-visual-browser__open', arguments: { url } });
  for (const url of ['link/secret.txt', `file:///${ws.replaceAll('\\', '/')}/link/secret.txt`]) assert.equal((await decide(MODES.bypass, open(url))).kind, 'deny', url);
  assert.equal((await decide(MODES.bypass, open('https://example.com/link/secret.txt'))).kind, 'allow');
});

test('a wildcard or a search that opens a closed place: Manual asks, every other mode refuses', { skip }, async () => {
  await each([
    'Get-Content closedpl*\\secret.txt', 'sls ZEBRA closedplac?\\*.txt', "Get-Content '[c]losedplace\\secret.txt'", 'Get-Content li*k\\secret.txt', 'Get-ChildItem c*', 'Get-Content -Path:closedpl*\\secret.txt',
    'Get-ChildItem -Recurse -Filter *.txt | Select-String ZEBRA', 'gci .. -r | sls x', 'Get-ChildItem -Path . -Recurse | Get-Content', 'rg ZEBRA', 'grep -rn ZEBRA .', 'git grep ZEBRA', 'Get-ChildItem | Get-ChildItem | Get-Content', 'pwd | gci -Recurse | sls ZEBRA', 'gci .. | gci | gci | gc',
    `Get-Content '${data}\\state*'`, `Get-Content '${data}\\model-prov*'`, `Get-Content '${data}\\agent\\home\\.cred*'`, `Select-String -Path '${data}\\*.json' -Pattern key`, 'Get-Content ..\\d*\\st*',
    'Get-ChildItem ..\\data | Get-Content', 'Get-ChildItem ..\\data -Filter state* | Get-Content', 'Get-ChildItem .. -Recurse -File | Select-String -Pattern key', 'Get-ChildItem ..\\data | Write-Output | Select-String x',
    // the word behind an option is not the place
    'Get-ChildItem -Recurse -ErrorAction SilentlyContinue | Select-String ZEBRA', 'Get-ChildItem -Recurse -ea 0 | gc', 'Get-ChildItem -Recurse -File -Depth 3 | sls ZEBRA', 'Get-Content -Tail 5 closedpl*\\*', 'Select-String -Pa closedpl*\\* ZEBRA', 'gc -Encoding utf8 closedpl*\\*', 'findstr /s /c:"ZEBRA" *.txt',
    // a list looks for a name in every folder below; a comma joins places; glued quotes are one word
    'Get-ChildItem secret.txt -Recurse | gc', 'Get-ChildItem s*.txt -Recurse | gc', 'Select-String ZEBRA src\\a.js,closedpl*\\*', 'Get-Content ..\\data\\"sta*"',
    `Get-Content \\\\?\\${ws}\\closedpl*\\secret.txt`, 'findstr ZEBRA closedpl*\\*', 'git diff -- closedpl*',
  ], asks);
  // bash knows upper and lower case, and drops a backslash
  await each(['cat -e closedpl*/secret.txt', 'cat -T closedpl*/secret.txt', 'grep ZEBRA -E closedpl*/secret.txt', 'grep -d recurse ZEBRA .', 'grep --directories=recurse ZEBRA .', 'cat closed\\pl*/secret.txt', 'cat [!x]losedplace/secret.txt', 'cat closedplac[[:lower:]]/secret.txt', 'grep -f closedpl*/secret.txt src/a.js'].map(bash), asks);
  await each([{ name: 'pwsh', arguments: { command: 'Get-Content sta*', workdir: '../data' } }, { name: 'pwsh', arguments: { command: 'Get-ChildItem -Recurse | sls x', workdir: '..' } }], asks);
});

test('one question for every mode: a list, a search, a copy or a delete that starts at or above a closed place', { skip }, async () => {
  await each(['Get-ChildItem -Recurse', 'tree', 'tree /F', 'tree /F /A', 'ls -Recurse ..', 'du', bash('ls -R'), 'Get-ChildItem -Recurse | ForEach-Object { $_.Name }', 'Copy-Item ..\\ws ..\\copy -Recurse', 'xcopy /s /i . ..\\copy', 'robocopy . ..\\copy /e', 'Get-ChildItem -Recurse -Filter *.pyc | Remove-Item',
    'Remove-Item ..\\ws -Recurse', 'Remove-Item . -Recurse', 'Move-Item ..\\data ..\\gone', 'Rename-Item ..\\data gone', 'Get-Item ..\\data | Remove-Item -Recurse', 'Get-ChildItem -Directory | Remove-Item -Recurse -Force', 'Get-ChildItem -Exclude src | Remove-Item -Recurse', 'Get-ChildItem -Exclude closedpl*, li* | Remove-Item -Recurse', 'Get-ChildItem | ? { $_.Name -ne "src" } | Remove-Item -Recurse',
    ...['rm -rf ../ws', 'cp -r . ../copy', 'find . -name "*.txt" -delete', 'find . -name "*.txt" | xargs rm', 'find . -type f -exec cat {} +', 'for f in $(find . -type f); do cat "$f"; done'].map(bash)], asks);
  const list = [...blockedForms([join(ws, 'src', 'deep')]), ...keys];
  await each(['Remove-Item src -Recurse', 'Get-ChildItem | Remove-Item -Recurse', 'Get-ChildItem -Directory | Move-Item -Destination ..\\x'], asks, list);
  // It starts elsewhere, or takes only the files that lie there.
  await each(['Remove-Item src -Recurse', 'Get-ChildItem -File | Remove-Item', 'Get-ChildItem -Filter *.tmp | Remove-Item', 'Get-ChildItem | ? { $_.Name -like "*.tmp" } | Remove-Item', 'Move-Item src\\a.js .', 'Copy-Item src\\a.js .', 'Remove-Item *.log', 'Get-ChildItem src | Remove-Item -Recurse', bash('mv src/a.js .'), bash('rm -f *.o')], changes);
});

test('a place that comes through the pipe is looked at', { skip }, async () => {
  await each(['Get-Item ..\\data | Get-ChildItem | Get-Content', 'Resolve-Path ..\\data | gci | gc', 'Get-Item ..\\data, src | gci | gc', '(Get-ChildItem ..\\data -File) | gc', '@(Get-ChildItem ..\\data) | gc', "Get-ChildItem ..\\data -File | Where-Object { $_.Name -like 's*' } | Get-Content", 'Get-ChildItem ..\\data | Sort-Object { $_.Length } | gc'], asks);
  await each(['Get-ChildItem src -File | ? { $_.Length -gt 1 } | gc', '(Get-ChildItem src -File) | gc'], changes);
  await each(['echo "a*b"', 'Write-Output closedpl* | Out-String'], same('allow'));
});

test('lists of lists reach the key files two folders below, and a blocked folder behind a link', { skip }, async () => {
  // Only the key files are closed here: a blocked folder beside them would hide the fault.
  await each(['Get-ChildItem .. | Get-ChildItem | Get-Content', 'gci .. -Directory | gci | sls x', 'Get-ChildItem ..\\data\\agent | gci | sls x', 'Get-Item ..\\data\\agent | gci | gc'], asks, keys);
  await each(['Get-ChildItem | Get-ChildItem', 'Get-ChildItem | gci | gc', 'gci src | gci | gc'], same('allow'), keys);
  const link = [...blockedForms([outside]), ...keys];
  await each(['Get-ChildItem | Get-ChildItem | Get-Content', 'gci -Directory | gci | sls x', bash('grep -R ZEBRA .')], asks, link);
  await each(['Get-ChildItem -Recurse | Get-Content', 'gci src | gci -Recurse | gc', bash('grep -r ZEBRA .'), bash('grep -R x src')], same('allow'), link);   // these do not follow a link, or there is none
});

test('a search that goes into folders reads "here", also behind a pipe: grep -r and git grep do not read what comes', { skip }, async () => {
  await each(['cat a.txt | grep -r open', 'ls | grep -rn x', 'cat a.txt | egrep -R open', 'ls src | grep -d recurse x', 'git status | git grep open', 'ls | rg --files', 'grep -r x . | grep -r y', 'git diff --no-index src .'].map(bash), asks);
  await each(['cat src/a.js | grep x', 'ls src | rg x', 'ls src | rg -L x', 'cat src/a.js | grep -n --color=never --max-count 3 x', 'ls | grep -rn x src'].map(bash), same('allow'));
});

test('what goes through links finds the blocked folder behind one: -Include, -Exclude, a name or a wildcard in a deep list, every grep, rg, find and findstr', { skip }, async () => {
  const link = [...blockedForms([outside]), ...keys];   // the link lies at the top of the project
  await each(['Get-ChildItem -Recurse -Include *.txt | Select-String x', 'Get-ChildItem -Recurse -Exclude node_modules -File | gc', 'Get-ChildItem *.txt -Recurse | sls x', 'Get-ChildItem * -Recurse | sls x', 'Get-ChildItem secret.txt -Recurse | gc', 'findstr /s x *.txt', 'Get-ChildItem -Recurse -Directory | Get-ChildItem | gc', 'rg -L x', 'rg --follow x .',
    ...['egrep -R x', 'fgrep -Rn x .', 'grep --dereference-recursive x', 'find -L . -type f', 'du -L', 'grep -r --whatever=2 x .'].map(bash)], asks, link);
  const far = join(ws, 'src', 'deep', 'far'); symlinkSync(outside, far, 'junction');   // two folders down
  try { await each(['Get-ChildItem -Recurse -Directory | Get-ChildItem | gc', 'Get-ChildItem -Recurse -Include *.txt | gc', bash('rg -L x')], asks, link, join(ws, 'src')); } finally { rmSync(far, { recursive: true }); }
  await each(['Get-ChildItem -Recurse -Filter *.txt | sls x', 'Get-ChildItem -Recurse -Depth 3 | gc', 'Get-ChildItem src -Recurse -Include *.js | sls x', 'rg x', 'rg -L x src', ...['egrep -r x', 'fgrep -R x src'].map(bash)], same('allow'), link);
});

test('a list that gets its folders from the pipe or in a block goes through links as well', { skip }, async () => {
  const link = [...blockedForms([outside]), ...keys], far = join(ws, 'src', 'deep', 'far'); symlinkSync(outside, far, 'junction');
  try {
    await each(['pwd | gci -Recurse -Include *.txt | sls x', 'Resolve-Path . | gci -Recurse -Exclude *.md | gc', 'Get-Item deep | gci -Depth 5 -Include *.txt | gc', 'pwd | % { gci $_ -Recurse -Include *.txt | gc }'], asks, link, join(ws, 'src'));
    await each(['Get-Item ..\\ws\\src | % { gci $_ -Recurse -Include *.txt | gc }'], asks, link, join(dir, 'other'));
    await each(['pwd | gci -Recurse | sls x', 'Resolve-Path . | gci -Recurse -Filter *.txt | gc'], same('allow'), link, join(ws, 'src'));
  } finally { rmSync(far, { recursive: true }); }
  await each(['Get-ChildItem | Get-Content', 'Get-ChildItem -Filter *.js | sls x'], same('allow'), link);   // the link opens a folder, and gc reads no folder
});

test('Windows takes ".." behind a link as text, and so does cd', { skip }, async () => {
  const away = join(ws, 'src', 'away'); symlinkSync(join(dir, 'other'), away, 'junction');   // a link to a folder that is not closed
  try {
    await each(['Get-Content src\\away\\..\\..\\closedpl*\\secret.txt', 'cd src\\away; Get-Content ..\\..\\closedpl*\\secret.txt', 'cd src\\away; cd ..; cd ..; Get-Content closedpl*\\secret.txt'], asks);
    await each(['cd src\\away; cd ..\\aw*; cd ..\\..; Get-ChildItem -Recurse | gc', 'cd src\\aw*; Get-Content ..\\..\\closedpl*\\secret.txt', 'cd src; pushd aw*; cd ..\\..; Get-Content closedpl*\\secret.txt'], asks);
    await each(['cd src\\away; Get-Content ..\\..\\closedplace\\secret.txt', 'cd src\\aw*; Get-Content ..\\..\\closedplace\\secret.txt'], refused);
    await each(['cd src\\away; Get-Content ..\\a.js', 'cd sr*; Get-ChildItem -Recurse | sls x'], changes);
  } finally { rmSync(away, { recursive: true }); }
});

test('elsewhere "link/.." is the folder above the one that the link opens: in commands, for the file tools and in what a search found', { skip: win && 'Windows takes it as text' }, async () => {
  const deep = join(dir, 'other', 'where'), away = join(ws, 'src', 'away'); mkdirSync(deep); symlinkSync(deep, away);
  try {
    // On Linux /dev/fd is a symlink to /proc/self/fd (so /dev/fd/../cwd -> /proc/self/cwd); on macOS /dev/fd is a real fdesc mount with no /proc.
    const devFdIsProc = (() => { try { return fs.readlinkSync('/dev/fd').startsWith('/proc/'); } catch { return false; } })();
    const at = 'src/away/../../private folder', list = [...blockedForms([outside]), ...keys];
    await each([`cat "${at}/secret.txt"`, `cat '${at}'/*.txt`, 'cat src/away/../../data/state.json', `git -C "${at}" log`,'cat /proc/self/cwd/link/secret.txt', 'cat /./proc/self/cwd/link/secret.txt', 'cat //proc/self/cwd/link/secret.txt', ...(devFdIsProc ? ['cat /dev/fd/../cwd/link/secret.txt'] : []), "python3 -c \"open('/proc/self/cwd/link/secret.txt')\""].map(bash), refused, list);
    await each(['grep -r x src/away/../..', 'rg x src/away/../..', 'cat src/away/../../priv*/secret.txt', 'cat src/away/../../data/sta*', 'cat /proc/self/cwd/li*/secret.txt', 'cat /proc/42/cwd/li*/*', 'cd src/away; cat ../../priv*/*', 'cd -P src/away/..; grep -r x ..', 'git -C src/away/../.. grep x'].map(bash), asks, list);
    // The folder of a program has endless names; the gate goes them step by step. Here "me" is a link of ours to /proc/self.
    const me = join(ws, 'src', 'me'); symlinkSync('/proc/self', me);
    try {
      // On macOS /tmp is a symlink to private/tmp, so /tmp/.. is /private rather than /.
      const tmpAtRoot = !fs.lstatSync('/tmp', { throwIfNoEntry: false })?.isSymbolicLink();
      for (const p of [...(devFdIsProc ? ['/dev/./fd/../cwd', '/dev//fd/../cwd'] : []), '/dev/../proc/self/cwd', ...(tmpAtRoot ? ['/tmp/../proc/self/cwd'] : []), `${'../'.repeat(20)}proc/self/cwd`, '/proc/self/task/../cwd', 'src/me/cwd', 'src/me/fd/../cwd']) {
        await each([`cat ${p}/link/secret.txt`, `python3 -c "open('${p}/link/secret.txt')"`].map(bash), refused, list); await each([`cat ${p}/li*/secret.txt`, `cat ${p}/../data/sta*`].map(bash), asks, list);
        await each([bash(`cat ${p}/src/a.js`)], same('allow'), list);
      }
      // Wildcards inside /proc only expand on OSes with a live procfs (Linux; macOS has no /proc).
      const hasProc = fs.existsSync('/proc/self/cwd');
      await each(['cat //proc/self/cwd/li*/secret.txt', ...(devFdIsProc ? ['cat //dev/fd/../cwd/li*/secret.txt', 'cat /dev/f*/../cwd/li*/secret.txt'] : []), ...(hasProc ? ['cat /proc/self/cw?/li*/secret.txt', 'cat /proc/sel?/cwd/li*/secret.txt', 'grep -r x /proc/self/cw?/..', 'grep x /proc/self/cw?/*/*'] : [])].map(bash), asks, list);
      await each(['cat /proc/self/cw?/src/a.js', 'cat /proc/cpuinfo /proc/meminfo', 'ls -l /proc/self/fd', 'ls /dev/tty*', 'grep -c model /proc/cpuinfo'].map(bash), same('allow'), list);
    } finally { fs.unlinkSync(me); }
    // Such a link shows the gate its own folder, and a program the one where the program runs. "deeper" shows the gate nothing at all.
    const made = [], link = (name, to) => { const at = join(ws, 'src', name); symlinkSync(to, at); made.push(at); };
    try {
      link('here', '/proc/self/cwd'); link('chain', 'here'); link('deeper', '/proc/self/cwd/link');
      await each(['cat src/here/link/secret.txt', 'cat src/chain/link/secret.txt', 'cat src/deeper/secret.txt', 'head src/here/src/here/link/secret.txt', "python3 -c \"open('src/here/link/secret.txt')\""].map(bash), refused, list);
      await each(['cat src/here/li*/secret.txt', 'cat src/he*/li*/secret.txt', 'grep -r x src/here/..', 'grep -R x src', 'cat src/deep[e]*/secret.txt'].map(bash), asks, list);
      await each(['cat src/here/src/a.js', 'grep x src/here/src/a.js'].map(bash), same('allow'), list);
      assert.deepEqual(['src/here/link/secret.txt', 'src/deeper/secret.txt', 'src/here/src/a.js'].map(hiddenIn(list, ws).hidden), [true, true, false]);
      link('ring', 'gnir'); link('gnir', 'ring'); link('twice', 'twice/../twice/../twice');
      await each(['cat src/ring/x src/a.js', 'cat src/twice/x src/a.js'].map(bash), same('allow'), list);   // links that never end
    } finally { for (const f of made) fs.unlinkSync(f); }
    await each([bash('cat secret.txt'), bash('grep -r x .')].map(c => ({ ...c, arguments: { ...c.arguments, workdir: at } })), refused, list);
    await each([['read', { file_path: `${at}/secret.txt` }], ['write', { file_path: `${at}/new.txt`, content: 'x' }], ['grep', { pattern: 'x', path: at }], ['read', { file_path: 'src/away/../../data/state.json' }]].map(([name, args]) => ({ name, arguments: args })), refused, list);
    await each([{ name: 'read', arguments: { file_path: 'src/away/../../closedplace/secret.txt' } }], refused);   // a tool of ours can take it as text
    await each(['cd src/away; cd ../..; cat closedpl*/secret.txt', 'cd src/aw*; cd ../..; cat closedpl*/secret.txt'].map(bash), asks);   // cd takes it as text
    const { hidden, open } = hiddenIn(list, ws);
    assert.equal(open(at), false);
    assert.deepEqual([`${at}/secret.txt`, 'src/away/../../data/state.json', '/proc/self/cwd/link/secret.txt', 'src/away/../../data/other.json', 'src/a.js'].map(p => [hidden(p), open(p)]), [[true, false], [true, false], [true, false], [false, true], [false, true]]);
    await each(['cat src/../src/a.js', 'grep -r x src/deep/..', 'cat src/away/../../data/other.json', 'cat /proc/self/cwd/src/a.js'].map(bash), same('allow'), list);
  } finally { for (const f of [away, deep]) rmSync(f, { recursive: true }); }
});

test('a link to a file of a closed place: a list that is not deep hands it on', { skip }, async t => {
  const at = join(ws, 'src', 'linked'); mkdirSync(at);
  try { symlinkSync(join(outside, 'secret.txt'), join(at, 'a.txt'), 'file'); symlinkSync(join(data, 'state.json'), join(at, 'b.txt'), 'file'); } catch (e) { rmSync(at, { recursive: true }); if (e.code !== 'EPERM') throw e; return t.skip('no right to make a link to a file'); }
  try {
    for (const list of [[...blockedForms([outside]), ...keys], keys]) await each(['Get-ChildItem src\\linked | Get-Content', 'cd src\\linked; Get-ChildItem | Select-String x', 'gci src\\linked -Filter *.md | gc', 'gci src\\linked | % { gc $_.FullName }'], asks, list);
    await each(['Get-ChildItem src\\linked', 'Get-ChildItem src\\linked | Select-Object Name'], same('allow'), keys);
    await each(['Get-ChildItem src\\linked | Remove-Item'], changes, keys);   // it takes the link away
  } finally { rmSync(at, { recursive: true }); }
});

test('a look for links ends after 50 ms: Manual asks and Plan refuses with the true reason, the others run it', { skip }, async () => {
  const link = [...blockedForms([outside]), ...keys], real = performance.now; let now = 0;
  performance.now = () => (now += 60);
  try {
    for (const c of ['rg -L x', 'Get-ChildItem -Recurse -Include *.js | sls x']) {
      assert.deepEqual(await all(c, link), changes, c);
      assert.equal((await decide(MODES.manual, c, link)).reason, TOO_FAR);
      const { reason } = await decide(MODES.plan, c, link); assert.match(reason, /^Nothing ran\. This command goes through links/); assert.doesNotMatch(reason, /saved keys|private folder/);
    }
  } finally { performance.now = real; }
  await each(['rg -L x'], asks, link);
});

test('the 50 ms end also in the middle of one folder with many links (node_modules of pnpm)', { skip }, async () => {
  const many = join(dir, 'many'), real = { now: performance.now, native: fs.realpathSync.native }; let now = 0, looked = 0;
  for (let i = 0; i < 60; i++) { mkdirSync(join(many, 'store', `p${i}`), { recursive: true }); mkdirSync(join(many, 'all'), { recursive: true }); symlinkSync(join(many, 'store', `p${i}`), join(many, 'all', `p${i}`), 'junction'); }
  performance.now = () => now; fs.realpathSync.native = path => { if (/[\\/]all[\\/]p\d+$/.test(path)) { looked++; now += 10; } return real.native(path); }; syncBuiltinESMExports();
  try {
    assert.equal((await decide(MODES.manual, 'rg -L x', keys, many)).reason, TOO_FAR);
    assert.ok(looked > 2 && looked < 10, `${looked} links`);
    // They count for all places of a command together: 4 links take 40 ms, twice that is too long.
    const few = join(dir, 'few'); for (let i = 0; i < 4; i++) { mkdirSync(join(few, 'store', `p${i}`), { recursive: true }); mkdirSync(join(few, 'all'), { recursive: true }); symlinkSync(join(few, 'store', `p${i}`), join(few, 'all', `p${i}`), 'junction'); }
    assert.equal((await decide(MODES.manual, 'rg -L x', keys, few)).kind, 'allow');
    assert.equal((await decide(MODES.manual, 'rg -L x . store/..', keys, few)).reason, TOO_FAR);
  } finally { performance.now = real.now; fs.realpathSync.native = real.native; syncBuiltinESMExports(); }
  await each(['rg -L x'], same('allow'), keys, many);
});

test('names that come out of a text, an object or a program are not known: Manual asks and Plan refuses, also with nothing blocked; Bypass and Time-skip run them', { skip }, async () => {
  const unknown = ['Get-Content list.txt | Get-Item | Get-Content', 'type list.txt | Get-ChildItem | Select-String x', 'Get-Content list.txt | Resolve-Path | gc', 'Get-Content list.txt | % { Get-Content $_ }', 'Select-String . list.txt | Select-Object -ExpandProperty Line | Get-Item | gc', "'src' | gci | gc", 'echo src | gci | gc',
    'Get-Content x.json | ConvertFrom-Json | Get-Content', 'Get-Location | Select-Object -ExpandProperty Drive | Select-Object -ExpandProperty Root | gci', 'Get-Item env:USERPROFILE | Select-Object -ExpandProperty Value | gci', 'Get-Content list.txt | Get-Command | Select-Object -ExpandProperty ScriptContents', '[IO.Directory]::GetFiles("src") | % { Get-Content $_ }',
    // a group hands on the files themselves, a name can be of another folder, a property the folder above
    'Get-ChildItem | Group-Object Parent | Select-Object -ExpandProperty Group | Get-ChildItem | Get-Content', 'Get-ChildItem ..\\data\\agent | Group-Object PSParentPath | Select-Object -ExpandProperty Group | gci | Select-String x', 'Get-ChildItem ..\\other -Name | Get-ChildItem | Get-Content', 'Get-ChildItem ..\\other | Select-Object -ExpandProperty Name | gci | gc',
    'Get-ChildItem ..\\other | Format-Table Name -HideTableHeaders | Out-String -Stream | Get-Item | gci | gc', ...['DirectoryName', 'Directory', 'PSParentPath', 'Whatever'].map(p => `Get-Item ..\\data\\other.json | Select-Object -ExpandProperty ${p} | gci | gc`), 'Get-Item ..\\data\\other.json | Group-Object DirectoryName | Select-Object -ExpandProperty Name | gci | gc',
    'Get-ChildItem src -Recurse | Get-ChildItem | gc', '(Get-Item ..\\data\\other.json).Directory | gci | gc', 'Split-Path ..\\data\\other.json | gci | gc', '$x = Get-ChildItem ..\\data; $x | gc', '$x = gci src; gci $x', 'cd $x; gci -Recurse | gc',
    // git names files: honest work goes on in Bypass
    'git ls-files | Get-Item | Get-Content', 'foreach ($f in git ls-files) { gc $f }', ...['git ls-files | xargs wc -l', 'git diff --name-only | xargs npx eslint', 'cat list.txt | xargs cat', 'cat ~-/x', 'cat ~bob/x'].map(bash)];
  await each(unknown, changes); await each(unknown, changes, []);
  assert.doesNotMatch((await decide(MODES.manual, unknown[3], keys)).reason, new RegExp(REACHES), 'nobody knows whether it opens a closed place, so the card does not say so');
  await each(['git ls-files | Select-String js', 'Get-Content list.txt | Select-String closed', 'Get-Content package.json | ConvertFrom-Json | Select-Object -ExpandProperty scripts | Out-String | Select-String test', 'Get-Command node | Select-Object -ExpandProperty Source', 'Get-ChildItem src -Name | Select-String js', 'Get-ChildItem src -Recurse | Select-Object -ExpandProperty FullName'], same('allow'));
  await each(['git status; $c = Get-Content $file', '$p = "src\\a.js"; $t = Get-Content $p -Raw; Set-Content $p $t'], changes);
});

test('the name of a closed place as a piece of a path closes it in every mode, wherever it stands', { skip }, async () => {
  await each(['"$PWD\\closedplace\\secret.txt"', '"$(Get-Location)\\closedplace\\secret.txt"', "(Join-Path $PWD 'closedplace\\secret.txt')", '($PWD.Path + "\\closedplace\\secret.txt")'].map(p => `Get-Content ${p}`), refused);
  await each(['$d = Get-Location; Get-Content "$d\\closedplace\\secret.txt"', '$x = "$env:NO_SUCH_NAME\\closedplace"; gci $x | gc', `node -e "require('fs').readFileSync(process.cwd() + '/closedplace/secret.txt')"`, 'cmd /c type "%CD%\\closedplace\\secret.txt"', 'cmd /c "type %CD%\\closedplace\\secret.txt"', "iex 'gc closedplace\\secret.txt'",
    ...['cat ~+/closedplace/secret.txt', 'cat ${PWD}/closedplace/secret.txt', 'cat $(pwd)/closedplace/secret.txt', "bash -c 'cat closedplace/secret.txt'", "cat 'closedplace/secret.txt::$DATA'", "python - <<'EOF'\nopen('closedplace/secret.txt')\nEOF"].map(bash)], refused);
  // the key files: also by a wildcard that fits their name, in a command that is not understood
  await each(["iex 'gc ..\\data\\sta*'", 'cmd /c "type ..\\data\\state*"', 'Write-Output ..\\data\\sta* | Get-Item | Get-Content'], asks, keys);
  await each(['node build.js "$d\\closedplaces\\x"', "Set-Content src\\a.js -Value 'https://example.com/closedplace/x'", 'Get-Content "$d\\state.json"', bash("cat > src/r.js <<'EOF'\napp.get('/closedplace/list')\nEOF")], changes);
});

test('a list in a block, a variable or brackets that starts above the place is found there too', { skip }, async () => {
  const commands = ['Get-ChildItem -Recurse -File | ForEach-Object { Get-Content $_.FullName }', 'gci -Recurse | % { sls x $_ }', '$x = Get-ChildItem -Recurse; $x | gc', 'foreach ($f in Get-ChildItem -Recurse) { Get-Content $f.FullName }', 'cd ..\\data; gc sta*', 'npm install; Get-Content closedpl*\\secret.txt', 'Get-ChildItem ..\\data -File | % { gc $_.FullName }', 'gci | % { gci $_ | gc }', 'gci $x -Recurse | gc'];
  await each(commands, asks);
  for (const command of commands) assert.match((await decide(MODES.manual, command)).reason, new RegExp(`^${REACHES}: `), command);
  await each(['Get-ChildItem -Recurse -File 2>$null | Select-String x', 'Get-ChildItem -Recurse 2>&1 | sls x', 'if ($x) { npm i } gc closedpl*\\*', 'Get-ChildItem -Recurse\n  | Select-String x', 'Get-ChildItem $PWD -Recurse | sls x', 'Get-ChildItem | gci -Filter *.xml | Select-Xml -XPath /', bash('grep -rn x . 2>/dev/null'), bash('cat < closedpl*/secret.txt'), bash('< closedpl*/secret.txt cat'), bash('cat <(cat closedpl*/secret.txt)'), bash('diff <(cat src/a.js) <(cat closedpl*/secret.txt)'), bash('case a in (a) cat closedpl*/secret.txt;; esac'), bash('case a in b) ls;; (a) cat closedpl*/secret.txt;; esac'), bash('(ls src) | cat - closedpl*/secret.txt')], asks);
  await each(['gci src | % { gc $_.FullName }', 'Get-ChildItem src -Recurse | Out-File list.txt', 'Get-ChildItem | Out-File list.txt', 'Get-ChildItem src -Recurse 2>$null | Select-String x', 'npm test 2>&1 | Select-String fail'], changes);
});

test('the words behind a bracket belong to no program in it', { skip }, async () => {
  await each(['(Get-ChildItem src).Count -gt 3', '(Get-ChildItem).Count -gt 3', 'if ((gci -File).Count -eq 0) { npm init -y }', '(Get-ChildItem -File).Name -join ", "', "(Get-Content src\\a.js) -replace 'closedplace', 'x' | Set-Content src\\a.js", "(Get-Content src\\a.js -Raw).Replace('closedplace', 'x') | Set-Content src\\a.js", '(rg x src).Trim()', '(gci src -Recurse).Where({ $_.Length })'], changes);
  await each(['(gci -Recurse).Count -gt 3', '(gci src) + (gci closedpl*)', '((gci src).Count) ; gc closedpl*\\*', '(gci src).Count > closedpl*\\x', '& (Get-Command gc) closedpl*\\secret.txt', '(gci ..\\data).Count; (gci ..\\data) | gc',
    "& 'gc' closedpl*\\secret.txt", '& "gc" closedpl*\\secret.txt', ". 'gc' closedpl*\\secret.txt", '$x = . gc closedpl*\\secret.txt; $x', "$x = . 'gc' closedpl*\\secret.txt", "$x = & 'gc' closedpl*\\secret.txt; $x", "$x += & 'gc' closedpl*\\secret.txt", ".'gc' closedpl*\\secret.txt", "return & 'gc' closedpl*\\secret.txt", '[string]$x = gc closedpl*\\secret.txt; $x', '[string[]]$x = & "gc" closedpl*\\secret.txt', '& $(gcm gc) closedpl*\\secret.txt', '. (gcm gc) closedpl*\\secret.txt', '. gc closedpl*\\secret.txt', 'gci ..\\data | & gc', '(gc src\\a.js;); gc closedpl*\\secret.txt',
    "(gi src).FullName, 'closedpl*\\*' | gci | gc", "(gi src),'closedpl*\\*' | gci | gc", "('src\\*'), 'closedpl*\\*' | gci | gc", "(gi src).FullName, '..' | gci -Recurse | gc"], asks);
  await each(["(gc src\\a.js) -replace '[^\\w]*', 'x' | sc src\\a.js", "(gc src\\a.js) -replace 'x', '*' | sc src\\a.js", '(gci src).Count * 2', "(gi src).FullName, 'src\\*' | gci | gc"], changes);
  await each(['(gci src).Count -gt 3; gc closedplace\\secret.txt', "(pwd).Path + '\\closedplace\\secret.txt' | gc"], refused);
});

test('the text that a command writes is no list of places', { skip }, async () => {
  const text = "/** it's a * b */\nlet x = 3 * 4; /* closedpl* */\n* one\n";
  await each([`@'\n${text}\n'@ | Set-Content src\\b.js`, `Set-Content src\\b.js -Value @'\n${text}\n'@`, "Set-Content src\\b.md '*'", 'New-Item src\\b.md -Value "* one"', bash(`cat > src/b.js <<'EOF'\n${text}\nEOF`), 'node -e "3 * 4"'], changes);
});

test('another shell or a program inside a text is not understood: Manual asks, Bypass runs it', { skip }, async () => {
  const gc = 'gc closedpl*\\secret.txt', cat = 'cat closedpl*/secret.txt';
  await each([`iex '${gc}'`, `powershell -c "${gc}"`, 'cmd /c findstr /s x *.txt', `Write-Output "$(${gc})"`, `@'\n${gc}\n'@ | iex`, 'iex "npm test"', 'git commit -m "a * b"', 'npm run build -- *', 'eslint * --fix', ...[`bash -c '${cat}'`, `echo "$(${cat})"`, `sh <<'EOF'\n${cat}\nEOF`].map(bash)], changes);
  await each([`cat <<'EOF' > n.md\n* a\nEOF\n${cat}`].map(bash), asks);
});

test('a wildcard right beside a closed place is no list of names: Manual asks and Plan refuses, the others run it', { skip }, async () => {
  await each(['Get-ChildItem *.md', bash('cat *.md')], changes);
  await each(['Get-ChildItem *.md', bash('cat *.md')], same('allow'), keys);
  assert.match((await decide(MODES.plan, 'Get-ChildItem *.md')).reason, /^Nothing ran\./);
  assert.doesNotMatch((await decide(MODES.plan, 'npm test; Get-ChildItem *.md')).reason, /^Nothing ran\./, 'it is a change: Plan says its own reason');
});

test('usual reading gets no card', { skip }, async () => {
  const usual = ['Get-ChildItem -Recurse -Filter *.ts | Select-String x', 'git status', 'git diff', 'git log -5', 'rg x src', 'Get-Content a.log -Tail 50', bash('ls -la'), bash('cat a.txt | head -20'), bash('grep -rn "x" src')];
  await each(usual, same('allow'), []); await each(usual, same('allow'), keys); await each(usual.slice(1), same('allow'));
  await each(['Get-ChildItem -Recurse -File | Where-Object { $_.Length -gt 1000 } | Select-Object FullName, Length'], changes, keys);   // it asked in 0.2.1 too
});

test('looking elsewhere needs no question, also with a wildcard, a deep search or a pattern with a star', { skip }, async () => {
  await each([
    'Get-Content src\\a.js', 'Get-Content -Path:src\\a.js', 'Get-ChildItem', 'Get-ChildItem | Select-Object -First 3', 'Get-Content src\\*.js', 'Get-ChildItem src -Recurse -Filter *.js', 'Get-ChildItem -Path src -Recurse | Select-String "a.*b"',
    'Select-String -Path src\\a.js -Pattern "f.*o"', "Select-String 'f.*o' src\\a.js", 'Get-ChildItem | Where-Object Name -like *.md', 'rg -g *.js x src', 'grep -rn x src', 'git status', 'git log --oneline', 'Get-Content src\\a.js | Select-String *x*',
    `Get-Content ..\\data\\other.json`,
    'Get-ChildItem src -Recurse -Include *.js,*.ts', 'Get-ChildItem src -Recurse -Exclude *.map,*.min.js', 'Get-ChildItem src *.js', 'Select-String -Path src\\a.js -Pattern foo*,bar*', 'git log --oneline --grep "fix.*bug"', 'git log --author "Ann*"', 'git branch --list "feat/*"',
    'Get-Command git*', 'Get-Process node*', 'Get-ChildItem src | Get-ChildItem -Recurse | Select-String open', 'Get-ChildItem env:P*', 'Select-String "see https://example.com" src\\a.js', 'git log --grep "see https://example.com/x"', 'Select-String -Path src\\a.js -Pattern "href=http://example.com"',
    bash('cat src/*.js'), bash('grep -e "a*b" src/a.js'), bash('ls | grep x'), bash('grep -er src/a.js'),
  ], same('allow'));
  await each(['Get-ChildItem -Recurse | Select-String x'], same('allow'), []);   // nothing closed: as before
  await each(['Get-ChildItem -Recurse | Select-String x'], same('allow'), keys);
  assert.equal((await decide(MODES.bypass, 'node -r ./x.js "a*b" *.js')).kind, 'allow', 'a program in Bypass');
});

test('a project folder with [ ] in its name is no wildcard', { skip }, async () => {
  const app = join(dir, '[app]'), list = [...blockedForms([join(app, 'closedplace')]), ...keys];
  put(join(app, 'closedplace', 'secret.txt'), 'ZEBRA\n'); put(join(app, 'src', 'a.js'), 'x\n');
  await each(['Get-ChildItem src -Recurse', 'Get-Content src\\*.js', 'Get-ChildItem src -Recurse | sls x'], same('allow'), list, app);
  await each(['Get-Content closedpl*\\secret.txt', 'Get-ChildItem -Recurse | sls x'], asks, list, app);
});

test('the key files stay closed when the data folder is named by a link', { skip }, async () => {
  const link = join(dir, 'datalink'); symlinkSync(data, link, 'junction');
  await each(['..\\datalink\\sta*', '..\\data\\sta*', '..\\datalink\\agent\\home\\.cred*', '..\\data\\agent\\home\\.cred*'].map(p => `Get-Content ${p}`), asks, keysIn(link));
});

test('what is not there yet is judged by the real folders above it: a project named by a link, a new file behind a link', { skip }, async () => {
  const alias = join(dir, 'alias'), deep = join(inside, 'sub'), into = join(ws, 'into');
  symlinkSync(ws, alias, 'junction'); mkdirSync(deep); symlinkSync(deep, into, 'junction');
  try {
    await each(['Get-ChildItem secret.txt -Recurse | gc', 'Get-ChildItem -Recurse | gc', 'Get-Content closedpl*\\secret.txt'], asks, undefined, alias);
    await each(['src/a.js', 'src/new.js'].map(p => ({ name: 'read', arguments: { file_path: p } })), same('allow'), undefined, alias);
    await each([{ name: 'write', arguments: { file_path: 'into/new.txt', content: 'x' } }, 'Set-Content into\\new.txt x'], refused);
  } finally { for (const f of [alias, into, deep]) rmSync(f, { recursive: true }); }
});

test('a very big folder, and a pattern of many stars: the gate neither misses the place nor stands still', { skip }, async () => {
  const big = join(dir, 'big'); for (let i = 0; i < 1005; i++) mkdirSync(join(big, `d${String(i).padStart(4, '0')}`), { recursive: true });
  symlinkSync(outside, join(big, 'zlink'), 'junction'); writeFileSync(join(big, 'a'.repeat(60)), '');
  const { manual, plan } = await all('Get-Content *\\secret.txt', undefined, big);   // on a very slow PC it is not seen in time: the other modes go on then
  assert.deepEqual([manual, plan], ['ask', 'deny']);
  const start = performance.now();
  await decide(MODES.bypass, `Get-Content ${'*a'.repeat(9)}*b`, undefined, big);   // looking back at every star takes minutes here
  assert.ok(performance.now() - start < 5000, `${performance.now() - start} ms`);
});

test('a look that takes too long ends, and then Manual asks', { skip }, async () => {
  const now = performance.now; let at = 0;
  performance.now = () => (at += 600);
  try { await each(['Get-ChildItem src | gci | gc'], changes); } finally { performance.now = now; }
  await each(['Get-ChildItem src | gci | gc'], same('allow'));
});

test('a command over several lines, comments and the signs of PowerShell are read as the shell reads them', { skip }, async () => {
  await each(['Get-ChildItem -Path . `\n  -Recurse `\r\n  -File | Select-String x', 'Get-ChildItem -Directory |\n  Get-ChildItem |\n  Get-Content', 'Get-Content `\n  closedpl*\\secret.txt', 'Get-Content src\\a.js,\n  closedpl*\\secret.txt', "# don't stop\nGet-Content closedpl*\\secret.txt\n# that's all", "<# don't #>\ngc closedpl*\\*\n# it's",
    'Get-ChildItem \u2013Recurse | Select-String x', 'Get-Content \u201cclosedpl*\\secret.txt\u201d', "@'\n``````\n'@ | Out-Null; gc closedpl*\\*", '& Get-Content closedpl*\\secret.txt',
    ...['cat \\\n  closedpl*/secret.txt', "# don't stop\ncat closedpl*/secret.txt\n# that's all", '# cat <<EOF\ncat closedpl*/secret.txt\nEOF'].map(bash)], asks);
  await each(['Get-Content \u2018closedplace\\secret.txt\u2019', 'Get-Content clos`edplace\\secret.txt', bash('cat {src,closedplace}/secret.txt')], refused);
  const odd = join(ws, '[private]'), list = [...blockedForms([odd]), ...keys]; put(join(odd, 'secret.txt'), 'ZEBRA\n');
  try {
    await each(["Get-Content '`[private`]\\secret.txt'"], refused, list);
    await each(["Get-Content '`[priv*\\secret.txt'", "Get-Content '[[]private[]]\\secret.txt'"], asks, list);
  } finally { rmSync(odd, { recursive: true }); }
});

test('the gate goes along with cd: a wildcard, back again, many moves, a folder that is not there, a bracket', { skip }, async () => {
  await each(['cd closedpl*; Get-Content secret.txt', 'cd src; cd ..; cd src; cd ..; cd src; cd ..\\..\\data; Get-Content state.json.damaged-2026', 'cd ..\\dat*; Get-Content state.json.damaged-2026', bash('cd closedpl* && cat secret.txt')], refused);
  await each(['Push-Location closedpl*; Get-Content *.txt; Pop-Location', 'Push-Location src; npm i; Pop-Location; Get-ChildItem -Recurse | sls x', 'pushd src; popd; gc closedpl*\\*', 'cd nosuch; gc closedpl*\\*', 'cd build*; gc closedpl*\\*', 'cd build*; Remove-Item closedpl* -Recurse', 'pushd build*; gci -Recurse | gc', 'cd *c*; gc closedpl*\\*', 'cd s*,l*; gc closedpl*\\*', 'if ($x) { cd src }; gc closedpl*\\*', ...['(cd src && npm i); grep -r x .', 'pushd src && popd && grep -r x .', 'cd src; cd -; grep -r x .', 'cd build*; cat closedpl*/secret.txt', 'cd build* && rm -rf closedpl*'].map(bash)], asks);
  await each(['cd src; Get-ChildItem -Recurse | sls x', 'cd sr*; Get-ChildItem -Recurse | sls x', ...['cd src && grep -rn x .', '(cd src && grep -r x .)', 'cd; cat closedpl*/secret.txt'].map(bash)], changes);   // cd alone goes home
});

test('Get-Command and Get-Help show the text of a script: a path of theirs is a place', { skip }, async () => {
  await each(['Get-Command .\\closedpl*\\deploy.ps1 | Select-Object -ExpandProperty ScriptContents', 'Get-Command -Name .\\closedpl*\\* | Format-List *', 'Get-Help .\\closedpl*\\deploy.ps1'], asks);
});

test('a filter, an exclusion and an option that is switched off prove nothing: Windows compares them with short names too', { skip }, async () => {
  await each([...['*.*', '*.', '*~1', 'CLOSED~*', 'closedplace?', 'closedplace.*', '*.md'].map(f => `Get-ChildItem -Filter ${f} | Get-ChildItem | Get-Content`), 'gci . *.* | gci | gc', 'ls -Fi *.* | gci | gc',
    'Get-ChildItem -Exclude "[d]*" | gci | gc', 'Get-ChildItem -File:0 | gci | gc', 'Get-ChildItem -File:$false | gci | gc', 'gci -Name:0 | gci | gc', 'Get-ChildItem | Get-Item | gci | gc', 'gci ..\\data *.md | gc'], asks);
});

test('an option that is not known, or that can mean two, hides no place', { skip }, async () => {
  await each(['cat -v closedpl*\\secret.txt', 'type -A closedpl*\\secret.txt', 'ls -v closedpl* | gc', 'ls -h closedpl*', 'ls -n closedpl*', 'ls -d 2 | gc', 'cat -t 5 ..\\data\\sta*', 'ls ..\\data | sls -co 1 open', 'gci | gci -Whatever x | gc', 'ls -Whatever x', 'gc -Whatever -Tail closedpl*\\secret.txt', 'rg --file closedpl*\\secret.txt src', 'findstr -s ZEBRA *.txt', 'findstr /si ZEBRA *.txt',
    ...['--color never', '--sort path', '--replace x', '--engine auto', '--path-separator /', '--max-count 3', '--color=never', '-E utf8', '--whatever x', '--whatever src', '-tjs'].map(o => `rg ${o} ZEBRA`), 'rg --files --sort path', 'rg --color never src'], asks);
  await each(['grep -r --binary-files text ZEBRA', 'grep -rn --label x ZEBRA', 'tree --charset ascii', 'tree -L 2', 'du --block-size 1M', 'ls -R --sort time', 'git grep --color never ZEBRA', 'git grep ZEBRA HEAD', "git grep ZEBRA -- '*.txt'", 'wc --lines closedpl*/secret.txt', 'find -name "*.txt" -delete', 'find -name src', 'find -L . -type f'].map(bash), asks);
  // a file at the start fits too: the folders below are looked through all the same
  put(join(ws, 'top.txt'), 'x\n');
  try { await each(['Get-ChildItem top.txt -Recurse | gc', 'Get-ChildItem t*.txt -Recurse | gc', 'findstr /s x t*.txt', bash("git grep x -- 't*.txt'")], asks); } finally { rmSync(join(ws, 'top.txt')); }
  await each(['rg --color never x src', 'rg -n --max-count 3 x src', 'cat -v src\\a.js', 'ls -la src', 'ls -la', bash('grep -rn --include "*.js" x src'), bash('git grep x -- src'), bash('git log --grep "a*b" --author "Ann*"')], same('allow'));
  await each(['findstr /s /i x src\\*.js', 'cp -r src ..\\copy', 'cp -r ..\\lib .', 'Copy-Item ..\\lib -Dest . -Recurse', 'rm -r src', 'rm -rf dist', bash('cp -r ../lib .'), bash('find src -name "*.o" -delete')], changes);
  for (const command of ['cat -v', 'ls -h', 'ls -n', 'type -A', 'rg --color never x', 'rg --ignore-file']) assert.deepEqual([(await decide(MODES.manual, `${command} \\\\far.example\\x\\y.txt`, [])).kind, (await decide(MODES.plan, `${command} \\\\far.example\\x\\y.txt`, [])).kind], ['ask', 'deny'], command);
});

test('an option that takes a word does not make that word the place; the long names of -r, -R and -L count too', { skip }, async () => {
  await each(['grep -r x --after-context src', 'du --block-size src', ...['type-not', 'iglob', 'maxdepth', 'threads', 'sortr'].map(o => `rg x --${o} src`), 'ls --recursive', 'grep --recursive x'].map(bash), asks);
  const link = [...blockedForms([outside]), ...keys];
  await each(['tree -l', 'du --dereference'].map(bash), asks, link); await each(['tree', 'du', 'ls --recursive', 'grep --recursive x'].map(bash), same('allow'), link);
});

test('"@name" is a variable of PowerShell, and U+0085 is a blank', { skip }, async () => {
  await each(['Get-ChildItem @PWD | Get-ChildItem | Get-Content', 'Get-ChildItem @PWD -Recurse | sls x', 'Get-ChildItem $PWD | gci | gc', 'Get-ChildItem src, $x -Recurse | gc', 'Get-ChildItem -Path src, $x | gci | gc'], asks);   // a variable beside a place can be the project
  await each(['Get-ChildItem @PWD', 'Get-Content @x', 'Get-ChildItem .\u0085-Recurse | gc'], changes, []);
  await each(['Select-String "@media" src\\a.js', "rg '@types' src", bash('rg @types src')], same('allow'));
});

test('a blocked folder with a common name somewhere else refuses no honest work; below the project its name is enough', { skip }, async () => {
  const at = join(dir, 'home'), list = [...blockedForms(['data', 'docs', 'users'].map(n => join(at, n))), ...keys]; for (const n of ['data', 'docs', 'users']) put(join(at, n, 'x.txt'), 'ZEBRA\n');
  await each(['Get-Content "$PWD\\data\\a.json"', 'Get-ChildItem "$env:NO_SUCH_NAME\\docs"', 'docker run -v pgdata:/data/db postgres', 'docker cp web:/data/x.txt .', '$url = "$base/users/1"; Invoke-RestMethod $url', 'npm test -- --grep "/users/"', 'node -e "const p = __dirname + \'/data/a.json\'"',
    'git commit -m "add /users/list"', 'Get-ChildItem -Recurse -Exclude data | Remove-Item', ...['curl -s "$BASE/users/1"', 'cat "$DIR/data/a.json"', 'echo "see /docs/readme" >> notes.md', 'ssh me@box "ls /data/logs"', 'cat $DIR/data/a.json'].map(bash)], changes, list);
  await each(['rg "/users/" src', 'git grep "/users/:id"', 'Get-ChildItem -Recurse', 'rg --color never x', 'Get-ChildItem -Filter *.* | gci | gc'], same('allow'), list);
  await each(['Get-Content "$root\\home\\data\\x.txt"', bash('cat "$ROOT/home/users/x.txt"'), 'Get-Content ..\\home\\data\\x.txt'], refused, list);
  await each(['Get-ChildItem .. -Recurse | sls x', 'Get-Content ..\\home\\*\\x.txt'], asks, list);
});

test('a blocked folder with a common name in the project: a sentence, a key and what a search looks for name no place', { skip }, async () => {
  const project = join(dir, 'shop'), list = [...blockedForms([join(project, 'data')]), ...keys]; put(join(project, 'data', 'customers.csv'), 'ZEBRA\n'); put(join(project, 'src', 'a.js'), 'x\n');
  const code = "import json\nwith open('src/a.js') as f:\n    data = f.read()\nprint(json.loads(data)[\"data\"], {'data': 1}, r.data)\n";
  await each(['git commit -m "read the data folder"', "Set-Content src\\a.js 'const data = 1'", 'Set-Content src\\a.json \'{"data": [1], "x": 2}\'', "Set-Content src\\a.js 'load data from x'", `@'\n${code}\n'@ | Set-Content src\\a.py`,
    ...['git add src && git commit -m "keep data, drop the rest"', `python3 - <<'EOF'\n${code}EOF`, 'node -e "const data = 1; console.log(data)"', "sed -n '/x\\|data\\|y/p' src/a.js", 'curl -s -d \'{"data": 1}\' http://127.0.0.1:1/x'].map(bash)], changes, list, project);
  await each(['Write-Output "no data yet"', 'Select-String "data\\.load" src\\a.js', 'Select-String -Path src\\a.js -Pattern "/data"', ...['echo "no data yet"', 'grep -n "/data" src/a.js', "grep -n 'data\\|x' src/a.js", 'rg -e "data/" src', 'git grep "/data/" -- src', 'grep -e /data/ -e foo src/a.js', 'grep -ne data --regexp /data/ -e foo src/a.js', 'rg -e data/x --regexp=data -e foo src'].map(bash), 'rg -e data/x -e foo src'], same('allow'), list, project);
  await each(["gci src -Recurse | sls -Pattern 'foo', 'data/'", "gci src -Recurse | sls 'foo', 'data/', '/data/x'"], changes, list, project);
  await each(["sls -Pattern 'foo' , 'data/' -Path src\\a.js"], same('allow'), list, project);
  await each(['cd data; gc customers.csv', 'gc src\\a.js,data\\customers.csv', "sls 'foo', 'data/' -Path src\\a.js, data\\customers.csv", 'Get-ChildItem src,data', 'node -e "require(\'fs\').readdirSync(\'data\')"', "Set-Content run.ps1 'gc data/customers.csv'", `@'\nopen('data/customers.csv')\n'@ | Set-Content a.py`,
    ...['cat {src,data}/customers.csv', 'ls data', 'npm test -- data', 'DIR=data npm test', "python3 - <<'EOF'\nimport os\nos.listdir('data')\nEOF", 'grep data data/customers.csv', 'grep -e data/customers.csv x data/customers.csv', 'grep data/customers.csv -e x', 'rg --whatever -e data/customers.csv src', 'grep data/customers.csv -e data/customers.csv'].map(bash)], refused, list, project);
});

test('what sed, awk, perl and find look for names no place; a path in their text does', async () => {
  const project = join(dir, 'mill'), list = [...blockedForms([join(project, 'data')]), ...keys]; put(join(project, 'data', 'customers.csv'), 'ZEBRA\n'); put(join(project, 'src', 'a.js'), 'x\n');
  await each(["sed -n '/data/p' src/a.js", "sed -n '/data/,/end/p' src/a.js", "sed -i '/data/d' src/a.js", "sed -n '/my data/p' src/a.js", "sed 's#/data/#/rows/#' src/a.js", "sed -e '/x/d' -e '/data/{s/a/b/}' src/a.js", "awk '/data/ {print $2}' src/a.js", "awk 'NR > 1 && /data|rows/' src/a.js", "perl -ne 'print if /data/' src/a.js", "cat list.txt | xargs sed -i '/data/d'", "sed -i 's|/data/|/rows/|g' src/a.js", "sed '/x/s/a/b/;/data/d' src/a.js", "awk '/data/ && $1 != \"x\" {print \"y\"}' src/a.js",
    'find src -wholename data -print', 'find src -regex data -o -iname data', '! find src -name data',
    'find src -name data', "find src -type d -iname 'data' -print", 'find src -path "*/data/*"', 'grep --regexp=data src/a.js; npm test'].map(bash), changes, list, project);
  await each([bash('grep --regexp=data src/a.js'), bash('grep --regexp data src/a.js')], same('allow'), list, project);
  await each(["sed -n p data/customers.csv", "sed 'r data/customers.csv' src/a.js", "awk 'BEGIN { while ((getline l < \"data/customers.csv\") > 0) print l }'", "awk '/x/' \"$PWD\"'/data/customers.csv'", "perl -pe 'BEGIN { open F, \"$ENV{PWD}/data/customers.csv\" }'", 'find data -name x', 'find src -newer data/customers.csv', 'cat $(pwd)/data/', "ls $(pwd)'/data/'", "awk '{print}' $(pwd)'/data/customers.csv'", 'pwsh -File x.ps1 -Path data', "python3 -c \"open(p + '/data/x')\"",
    // no address begins in a text in quotes or in "s/a/b/", and it holds no quote; a wildcard, a dot or a letter of any language behind it makes a path
    "awk 'BEGIN{system(\"cat /tmp data/x\")}'", "awk 'BEGIN { n = 4 /2; f = \"data/x\"; getline l < f }'", "sed 's/;/ /;r data/x' src/a.js", "sed 's|/|x|;r data/x' src/a.js", "sed '/x/s/;/ /;r data/x' src/a.js", "sed 's|;|cat /tmp data/x|e' src/a.js",
    "perl -e 'system q(cat /tmp data/*)'", "perl -e 'system q(cat /tmp data/[a-z]*)'", "perl -e 'system q(cat /tmp data/?)'", "perl -e 'system qq(cat /tmp data/$f)'", "perl -e 'open F, q( /data/.env)'", "perl -e 'open F, q( /data/Ärzte.csv)'", "perl -e 'open F, q( /data/aÄ.csv)'", "perl -e '$x = 4 / 2; open F, q(data/x)'", "perl -e 'open F, q(src/../data/x)'",
    'find src -name a.js -exec cat -- -path data/customers.csv \\;', 'find src -name a.js; cat -path data/customers.csv', 'echo find -path data/customers.csv'].map(bash), refused, list, project);
  await each([bash('find . -path ./data -prune -o -name "*.js" -print')], asks, list, project);   // told how to do it, not "blocked"
});

test('sed, awk and perl: a replacement of the name of the blocked folder runs, a path that begins with "s/" or "y/" is seen', async () => {
  const project = join(dir, 'swap'), at = f => [...blockedForms([join(project, f)]), ...keys]; for (const f of ['data', 's/data/sub', 'y/data/sub', 'docs/data/sub', 'src']) put(join(project, f, 'x.csv'), 'ZEBRA\n');
  await each(["sed 's/data/items/' src/a.js", "sed -i 's/data/items/g' src/a.js", "sed 's/foo/data/;s/data/foo/' src/a.js", "sed 's/data\\/x/items/g' src/a.js", "sed 'y/data/DATA/' src/a.js", "perl -pi -e 's/data/items/' src/a.js", "sed -i 's|data/|items/|g' src/a.js", "sed 's|./data|./items|g' src/a.js", "sed 's,data/,items/,g' src/a.js", "sed 's#data/#items/#' src/a.js",
    // what is looked for holds a blank, a quote or a sign, or an address stands in front
    "sed -i 's/user data/user items/g' src/a.js", "sed 's/items/the data/' src/a.js", "sed 's/ data/ items/' src/a.js", "sed 's/\"data\"/\"items\"/' src/a.js", "sed \"s/'data'/'items'/\" src/a.js", "sed 's/=data/=items/' src/a.js", "sed 's/open data\\/x/open items\\/x/' src/a.js", "sed 's|\"data/|\"items/|' src/a.js", "sed 's|(data/|(items/|' src/a.js", "sed 's|data/$|items/|' src/a.js", "sed -E 's|data/(.*)|items/\\1|' src/a.js", "sed 's#the data/#the items/#' src/a.js", "sed 's@ /data/ @ /items/ @' src/a.js", "sed 's;data/;items/;' src/a.js", 'sed "s|data/|${NEW}/|" src/a.js', 'sed "s|log(\\`a\\`); f(\'data\')|g(\\`b\\`)|" src/a.js',
    "sed '$s/data/items/' src/a.js", "sed '$ s/data/items/' src/a.js", "sed '2,5s/user data/items/' src/a.js", "sed '/foo/,$s/data/items/' src/a.js", "sed '/a b/s/the data/items/' src/a.js", "sed -n '/\"data\"/p' src/a.js", "sed '/ data/d' src/a.js", "sed '\\|data/|d' src/a.js", "awk '/\"data\"/ {print}' src/a.js", "awk '$1 ~ / data/' src/a.js",
    "sed 's|^|data/|' list.txt | sort", "sed 's|<p>x</p>|<p class=\"data/x\">" + 'y '.repeat(300) + "</p>|' src/a.js", "sed -e's|data/|items/|' src/a.js", "sed --expression='s|data/|items/|' src/a.js", "sed --expression='/data/d' src/a.js", "sed -ne'/data/p' src/a.js", 'sed -i s,data/,items/,g src/a.js', "grep -rl data src | xargs sed -i 's|items/|data/|'", "find src -name '*.js' -exec sed -i 's/load data/load items/' {} +", "sed -i '\ns/user data/user items/\ns|data/|items/|\n' src/a.js", "sed -i -f - src/a.js <<'EOF'\ns/user data/user items/\nEOF",
    "perl -pi -e 's/load data/load items/' src/a.js", "perl -ne '$x=~s/data/items/; print' src/a.js", "perl -ne 'print if $_ =~ m/data/' src/a.js", "perl -pe '$_=~tr/data/DATA/' src/a.js", "perl -pi -e 's{data/}{items/}g' src/a.js", "perl -pe 's{data/\\d{2}} {items/}' src/a.js", "perl -ne 'print if m{data/}' src/a.js", "perl -ne 'print if /\"data\"/' src/a.js", "perl -ne 'print if $_ =~ / data/' src/a.js", "perl -ne 'print if m|data/|' src/a.js", "perl -ne 'print if /x/ && qr{the data/}' src/a.js",
    "sed -n '/x\\/data/p' src/a.js", "gawk '/data/ {print}' src/a.js", "mawk '/data/ {print}' src/a.js", "nawk '/data/ {print}' src/a.js", "gsed -n '/data/p' src/a.js"].map(bash), changes, at('data'), project);
  await each(["sed 's/x/y/;r data/x.csv' src/a.js", "sed 'y/;/ /;r data/x' src/a.js", "sed 's/x/y/w data/x.csv' src/a.js", "sed 's|x|y|w data/x.csv' src/a.js", "sed 's|x|cat data/x.csv|e' src/a.js", "awk '{ print s|\"cat data/x.csv|sort\" }' src/a.js", "perl -pe 's|x|`cat data/x.csv`|' src/a.js",
    "awk '{ print s|\"cat data/x.csv|sort|cat\" }' src/a.js", 'sed "s|x|$(cat data/x.csv)|" src/a.js', 'sed "s/x/$(cat data/x.csv)/" src/a.js', "perl -pe 's|x|@{[<data/x.csv>]}|' src/a.js", "perl -pe 's{x}{cat data/x.csv}e' src/a.js",
    "perl -e 'print $s,<data/x.csv>,2,1'", "sed 's/the data/x/;r data/x.csv' src/a.js", "sed -e'r data/x.csv' src/a.js", "sed 's|x|cat data/x.csv|;e' src/a.js", "sed 's|x|cat data/x.csv|;s/$/ /ge' src/a.js", "sed '\nr data/x.csv\n' src/a.js",
    'find $(pwd)/data/ -type f -exec sed -n p {} +'].map(bash), refused, at('data'), project);   // a word that is no text in quotes is no address
  await each(["sed 'r docs/data/sub/x' src/a.js", "sed 'r ./docs/data/x.csv' src/a.js"].map(bash), refused, at('docs/data'), project);
  for (const f of ['s', 'y']) await each([`sed 'r ${f}/data/sub/x.csv' src/a.js`, `sed 'r ${f}/data/x.csv' src/a.js`, `perl -pe 'BEGIN { open F, q(${f}/data/sub/x.csv); print <F> }' src/a.js`].map(bash), refused, at(`${f}/data`), project);
});

test('a blocked folder with a blank or a sign in its name is seen in the text of a program', { skip }, async () => {
  const project = join(dir, 'büro'), list = [...blockedForms([join(project, 'Meine Daten'), join(project, 'Smith & Söhne, (alt)')]), ...keys];
  for (const d of ['Meine Daten', 'Smith & Söhne, (alt)']) put(join(project, d, 's.txt'), 'ZEBRA\n');
  await each(["cmd /c 'type \"Meine Daten\\s.txt\"'", "powershell -c \"gc 'Meine Daten\\s.txt'\"", "python -c \"print(open('meine daten/s.txt').read())\"", 'node -e "f(process.cwd() + \'/Meine Daten/s.txt\')"', 'node -e "f(\'Smith & Söhne, (alt)/s.txt\')"',
    ...["bash -c 'cat Meine\\ Daten/s.txt'", "node -e \"require('fs').readdirSync('Meine Daten')\"", "python3 - <<'EOF'\nprint(open('Meine Daten/s.txt').read())\nEOF"].map(bash)], refused, list, project);
  await each(['git commit -m "Meine Daten are read first"', "python -c \"open('Meine Datenbank/s.txt')\"", "python -c \"open('src/Meine Daten/s.txt')\"", "python -c \"open('Alle Meine Daten')\""], changes, list, project);
});

test('a blank in the folder above the blocked one, and capital letters: the text of a program names it, on every system', async () => {
  const project = join(dir, 'work'), list = blockedForms(['Meine Daten', 'My Files/closedplace2', 'My Files/A b/Closed Two'].map(f => join(project, f))), out = blockedForms([join(dir, 'Our Files', 'store')]);
  for (const f of ['Meine Daten', 'My Files/closedplace2', 'My Files/A b/Closed Two', '../Our Files/store', 'src']) put(join(project, f, 's.txt'), 'ZEBRA\n');
  const forms = path => [`python3 -c "print(open('${path}/s.txt').read())"`, `bash -c "cat '${path}/s.txt'"`, `bash -c 'cat ${path.replaceAll(' ', '\\ ')}/s.txt'`, `python3 - <<'EOF'\nprint(open('${path}/s.txt').read())\nEOF`, `sh <<'EOF'\ncat ${path.replaceAll(' ', '\\ ')}/s.txt\nEOF`, `awk 'BEGIN { while ((getline l < "${path}/s.txt") > 0) print l }'`, `sed 'r ${path}/s.txt' src/s.txt`].map(bash);
  for (const path of ['Meine Daten', 'My Files/closedplace2', './My Files/A b/Closed Two']) await each(forms(path), refused, list, project);
  await each(forms('../Our Files/store'), refused, out, project);
  await each([bash("bash -c 'ls My\\ Files/closedplace2'"), bash("cd 'My Files'; python3 -c \"open('A b/Closed Two/s.txt')\"")], refused, list, project);
  await each(['git commit -m "My Files, closedplace2 and Meine Daten"', "python3 -c \"open('My Files/open/s.txt')\"", "python3 -c \"open('My Files/closedplace23/s.txt')\"", "python3 -c \"open('src/Meine Daten/s.txt')\""].map(bash), changes, list, project);
  if (win) await each(["powershell -c \"gc 'My Files\\closedplace2\\s.txt'\"", 'cmd /c \'type "My Files\\closedplace2\\s.txt"\'', "cmd /c type 'My Files\\A b\\Closed Two\\s.txt'"], refused, list, project);
});

test('a neighbour of a blocked folder with a blank in its path is another folder; a copy of a file with keys is none', async () => {
  const project = join(dir, 'next'), list = blockedForms(['My Files/data', 'My Files/A b', 'Meine Daten'].map(f => join(project, f)));
  for (const f of ['My Files/data/x.csv', 'My Files/data-2/x.csv', 'My Files/data alt/x.csv', 'My Files/A b/x.csv', 'My Files/A b.txt', 'Meine Daten/x.csv', 'Meine Daten 2024/x.csv', 'src/a.js', '../Key Store/state.json.damaged-1', '../Key Store/state.json alt']) put(join(project, f), 'x\n');
  const keysHere = blockedForms([join(dir, 'Key Store', 'state.json')]).map(f => ({ ...f, keys: true }));
  await each(["cat 'My Files/data-2/x.csv'", "cat 'My Files/data.csv'", "cat 'My Files/data alt/x.csv'", "cat 'My Files/A b.txt'", "cat './Meine Daten 2024/x.csv'"].map(bash), same('allow'), list, project);
  await each(["cp src/a.js 'My Files/data-backup.js'", "git add 'My Files/A b.txt'", "python3 -c \"open('My Files/data-2/x.csv')\"", "python3 -c \"open('My Files/data alt/x.csv')\"", 'git commit -m "all of My Files/data."'].map(bash), changes, list, project);
  await each(["cat 'My Files/data/x.csv'", "python3 -c \"open('My Files/data/x.csv')\"", "python3 -c \"os.listdir('My Files/data')\"", "bash -c 'cat My\\ Files/data/x.csv; ls'", "bash -c 'ls My\\ Files/data other'", "python3 -c \"open('My Files/data./x.csv')\"", "python3 -c \"open('My Files/A b/x.csv')\"", "python3 -c \"open('./Meine Daten/x.csv')\""].map(bash), refused, list, project);
  await each(["python3 -c \"open('../Key Store/state.json')\"", "python3 -c \"open('../Key Store/state.json.damaged-1')\"", "python3 -c \"open('../Key Store/state.json alt')\"", "node -e \"f(process.cwd() + '/../Key Store/state.json.damaged-1')\"", `python3 -c "open('${join(dir, 'Key Store', 'state.json alt')}')"`].map(bash), refused, keysHere, project);
});

test('"Fotos 2024" beside the blocked "Fotos": commands and file tools work there under every way to name it, a new folder of that kind too', async () => {
  const project = join(dir, 'album'), at = f => join(project, f), list = blockedForms(['Fotos', 'My Files/data'].map(at)), tool = (name, args) => ({ name, arguments: args });
  const near = ['Fotos 2024/x.csv', 'Fotos 2024 b/x.csv', 'Fotos 2023 neu.txt', 'Fotos(1).csv', 'Fotos, alt/x.csv', 'Fotosübersicht.csv', 'Fotos-alt/x.csv', 'My Files/data alt/x.csv', 'My Files/dataübersicht.csv', 'My Files/data+x.csv', 'My Files/data~1.csv', 'My Files/data@2.csv', 'My Files/data#3.csv'];
  for (const f of ['Fotos/x.csv', 'My Files/data/x.csv', 'src/a.js', ...near]) put(at(f), 'x\n');
  for (const f of near) for (const p of new Set([f, `./${f}`, at(f), at(f).replaceAll('\\', '/')])) {
    await each([...(p.includes('\\') ? [] : [bash(`cat "${p}"`)]), tool('read', { file_path: p }), tool('grep', { pattern: 'x', path: p })], same('allow'), list, project);
    await each([bash(`python3 -c "open('${p}')"`), bash(`git add '${p}'`), tool('edit', { file_path: p, old_string: 'x', new_string: 'y' })], changes, list, project);
  }
  const full = at('Fotos').replaceAll('\\', '/');
  await each([{ name: 'bash', arguments: { command: 'cat x.csv', workdir: at('Fotos 2024') } }, tool('glob', { pattern: '*.csv', path: at('Fotos 2024') })], same('allow'), list, project);
  await each([bash('cat ./Fotos\\ 2024/x.csv'), bash(`cat ${full}\\ 2024/x.csv`), tool('write', { file_path: at('Fotos 2025/neu.csv'), content: 'x' }), tool('write', { file_path: at('Fotos 2024/neu.csv'), content: 'x' }), bash("cp src/a.js './Fotos 2024/neu.js'"), bash("bash -c 'cat ./Fotos\\ 2024/x.csv'"), bash("bash -c 'cp ./Fotos\\ 2023\\ neu.txt b.txt'"), bash("bash -c 'cat $D/My\\ Files/data\\ neu.csv'"),
    ...['data+neu.csv', 'dataübung.csv'].map(f => bash(`cp src/a.js 'My Files/${f}'`))], changes, list, project);   // not there yet
  await each(['Fotos/x.csv', 'Fotos', 'My Files/data/x.csv'].flatMap(f => [`cat "./${f}"`, `cat "${full}/../${f}"`, `python3 -c "open('./${f}')"`].map(bash).concat(['read', 'write'].map(name => tool(name, { file_path: at(f), content: 'x' })))), refused, list, project);
  await each(['cat ./Fotos 2024/x.csv', `cat ${full} 2024/x.csv`, "bash -c 'cat My\\ Files/data alt.txt'", "bash -c 'ls ./Fotos -la'", `bash -c 'ls ${full} -la'`].map(bash), refused, list, project);
  if (win) await each([tool('read', { file_path: at('Fotos. /x.csv') }), "powershell -c \"gci 'My Files\\data.' | gc\"", "powershell -c \"gci 'My Files\\data..' | gc\""], refused, list, project);
});

test('a word of a command is one path, an expression is none, and a text that nobody runs names a place only as a path', async () => {
  const project = join(dir, 'words'), at = f => join(project, f).replaceAll('\\', '/'), list = blockedForms(['data', 'Fotos', 'My Files/data'].map(f => join(project, f))), tool = (name, args) => ({ name, arguments: args });
  for (const f of ['data/x.csv', 'Fotos/x.csv', 'My Files/data/x.csv', 'src/a.js', 'Fotos 2024/x.csv']) put(join(project, f), 'x\n');
  // not there yet
  await each([`mkdir './Fotos 2025'`, `mkdir '${at('Fotos 2025')}'`, "touch 'My Files/data neu.csv'", "cp src/a.js './Fotos 2025.js'", `cp src/a.js '${at('My Files/data neu.js')}'`, `python3 tool.py --out '${at('Fotos 2025/x.csv')}'`, "python3 tool.py './Fotos 2025/x.csv'", "sed -n p src/a.js > './Fotos 2025.txt'", ...['dataübung.csv', 'data+x.csv', 'data.csv', 'data-2/x'].map(f => `node -e "f(process.cwd() + '/My Files/${f}')"`), `git clone x '${at('Fotos 2025')}'`, "cat src/a.js > './Fotos 2025.txt'", "python3 -c \"open('./Fotos 2024/neu.csv', 'w')\""].map(bash), changes, list, project);
  await each([tool('write', { file_path: at('data, neu.csv'), content: 'x' })], changes, list, project);
  await each([bash("cat 'My Files/data 9.csv'"), tool('read', { file_path: at('data.csv') }), tool('grep', { pattern: at('data/x'), path: 'src' })], same('allow'), list, project);
  // what a search looks for, also as a full path
  await each([`grep -rn '${at('data')}/' src`, "rg -e './data/x' src", `git grep '${at('data/x')}' -- src`].map(bash), same('allow'), list, project);
  await each(["awk -F, '$1 == \"data\"' src/a.js", "awk '{ print \"data/\" $1 }' src/a.js", `sed 's|${at('data')}/|/x/|' src/a.js`, `perl -pe 's|${at('data')}/|/x/|' src/a.js`].map(bash), changes, list, project);
  // texts that nobody runs
  await each(["git commit -m 'rename \"data\" to \"items\"'", "git commit -m 'move data/ to items/, see data/x.csv'", "printf '%s' '{\"kind\": \"data\"}'", "curl -d '{\"kind\": \"data\"}' http://127.0.0.1:1/", 'cat > a.json <<EOF\n{"kind": "data"}\nEOF', 'npm test   # reads data/x.csv'].map(bash), changes, list, project);
  await each([`cat '${at('data/x.csv')}'`, "bash -c './run.sh data/x'", `python3 -c "open('${at('data/x.csv')}')"`, "awk '{ print > \"data/y\" }' src/a.js", `sed '/x/r ${at('data/x')}' src/a.js`, `sed 's/a/b/w ${at('data/x')}' src/a.js`, `echo x > '${at('data/x.csv')}'`, "echo 'cat \"data/x\"' | sh", "echo 'cat \"data/x\"' | sort | bash", "node -e \"require('fs').rmSync('data')\"", "python3 <<EOF\nimport os; os.remove('data')\nEOF", "tar cf x.tar 'My Files/data'", "tar cf x.tar --exclude data/tmp data", "python3 -c \"os.system('rm -r data/')\"", 'mytool "$(cat data/x.csv)"', 'mytool "`cat data/x.csv`"', "node -e \"f(process.cwd() + '/My Files/data/x')\"", "mytool --in=./data/x.csv"].map(bash), refused, list, project);
  // a folder of the person that is not there, in the spellings that only a list of names knows
  const none = join(homedir(), 'strata no such'), forms = blockedForms([none]), full = none.replaceAll('\\', '/');
  await each(["cat ~/'strata no such'/x", `mytool '${full}/x'`, `python3 -c "open('${full}/x')"`, ...(win ? [`cat '/mnt/${full[0]}${full.slice(2)}/x'`, "python -c \"open(r'%USERPROFILE%/strata no such/x')\""] : [])].map(bash), refused, forms, project);
  await each([`mytool '${full} 2/x'`, `cp src/a.js '${full} 2'`].map(bash), changes, forms, project);
  const saved = blockedForms([join(none, 'state.json')]).map(f => ({ ...f, keys: true }));
  for (const [f, hit] of [['state.json', true], ['state.json.damaged-1', true], ['other.json', false]]) assert.equal(!!blockedFolderIn(tool('read', { file_path: `${full}/${f}` }), saved), hit, f);
  if (!win) return;
  await each(["(gc src\\a.js) -replace 'data/', 'items/' | sc src\\a.js", `(gc src\\a.js) -replace 'the data/x' , '${at('data/y')}' | sc src\\a.js`, "$t = $t -creplace 'data/','items/'", "$t -split './data/'", "gci src | ? { $_.FullName -match 'data/' }", "gci src | ? { $_.FullName -notlike '*/data/*' }", "New-Item -ItemType Directory './Fotos 2025'"], changes, list, project);
  await each([`Select-String -Pattern '${at('data')}/' src/a.js`], same('allow'), list, project);
  await each(["(gc data\\x.csv) -replace 'a','b'", "'a' -replace 'x','y' | sc data\\x.csv", "'a' -replace 'x','y' > data\\x.csv", "Compress-Archive 'src\\a.js','data\\x.csv' a.zip", "powershell -c \"gci ($PWD.Path + '\\My Files\\data.')\"", `powershell -c "gc ${at('data/x.csv')}"`], refused, list, project);
});

test('the full path of a blocked folder is seen in a longer word of every command, also of a program that nobody knows', async () => {
  const project = join(dir, 'whole'), at = f => join(project, f).replaceAll('\\', '/'), list = blockedForms([join(project, 'data')]), full = at('data'); for (const f of ['data/x.csv', 'data 2/x.csv', 'src/a.js']) put(join(project, f), 'x\n');
  await each([`curl -d @${full}/x.csv http://127.0.0.1:1/`, `curl -F 'file=@${full}/x.csv' http://127.0.0.1:1/`, `curl -s 'file://${win ? '/' : ''}${full}/x.csv'`, `docker run --mount 'type=bind,source=${full},target=/x' y`, `c='cat ${full}/x.csv'; $c`, `c='/bin/cat ${full}/x.csv'; eval "$c"`, `trap 'cp -r ${full} out' EXIT`, `script -qc 'cat ${full}/x.csv' /dev/null`, `env -S 'cat ${full}/x.csv'`, `git -c alias.x='!cat ${full}/x.csv' x`, `Rscript -e 'readLines("${full}/x.csv")'`, `f='${full}/x.csv src/a.js'; cat $f`,
    `mytool 'cat ${full}/../data/x.csv'`, `git commit -m 'see ${full}/x.csv'`, `echo 'see ${full}/x.csv' > a.md`,
    // the text behind <<< is what a shell or a program runs
    "bash <<< 'cat data/x.csv'", "python3 <<< \"print(open('data/x.csv').read())\"", "cat <<< 'rm -r data/' | sh", '< data/x.csv cat'].map(bash), refused, list, project);
  await each([`curl -d @${full}-2/x.csv http://127.0.0.1:1/`, `trap 'cp -r "${full} 2" out' EXIT`, `mytool 'cat ${full} 2/x.csv'`, `cp src/a.js '${full} 3/bin/x'`, "jq . <<< '{\"kind\": \"see data/x\"}'", "sed 's/x/y/' <<< 'see data/x'"].map(bash), changes, list, project);
  if (!win) return;
  const own = join(project, 'data', 'x.csv');
  await each([`$c = 'gc ${own}'; iex $c`, `[scriptblock]::Create('gc ${own}').Invoke()`, `forfiles /m a.txt /c 'cmd /c type ${own}'`, `(New-Object Net.WebClient).DownloadString('file:///${own}')`], refused, list, project);
});

test('beside a blocked "Fotos" the project "Fotos 2024" writes, shows and hands on its own full path; the blocked one stays closed in every text', async () => {
  const project = join(dir, 'trip', 'Fotos 2024'), shut = join(dir, 'trip', 'Fotos').replaceAll('\\', '/'), own = project.replaceAll('\\', '/'), list = [...blockedForms([shut]), ...keys], tool = (name, args) => ({ name, arguments: args });
  for (const f of [join(shut, 'x.csv'), join(project, 'x.csv'), join(project, 'neu', 'y.csv')]) put(f, 'x\n');
  const texts = p => [tool('present', { files: [{ path: `${p}/x.csv` }] }), tool('subagent', { prompt: `Read ${p}/x.csv and all of ${p}, then stop.` }), tool('send_message', { message: `It is in ${p}.` }), tool('finish', { summary: `Done: ${p}/x.csv` }), tool('write', { file_path: 'run.py', content: `open('${p}/x.csv')\n` }), tool('write', { file_path: 'run.sh', content: `cp -r ${p.replaceAll(' ', '\\ ')} out\n` }), tool('edit', { file_path: 'x.csv', old_string: 'x', new_string: `# ${p}: old, ${p}.txt` }), tool('glob', { pattern: `${p}/*.csv` }), tool('run_code', { code: `os.system('cp -r "${p}" out')` }), ...["cat > run.py <<'EOF'\nopen('P/x.csv')\nEOF", 'cat > n.md <<EOF\nIt lies in P.\nEOF', "python3 - <<'EOF'\nopen('P/tief/neu/x.csv')\nEOF", "bash -c \"mkdir -p 'P/tief/neu'\""].map(c => bash(c.replace('P', p)))];
  for (const call of texts(own)) assert.notEqual((await decide(MODES.bypass, call, list, project)).kind, 'deny', JSON.stringify(call));
  for (const call of texts(shut).filter(c => c.name !== 'edit' && c.name !== 'send_message')) assert.equal((await decide(MODES.bypass, call, list, project)).kind, 'deny', JSON.stringify(call));
  // Another name that is not there, and a path that goes back, are no neighbour.
  for (const text of [`cp -r ${shut} out`, `cat ${shut} 2024b/x`, `cat ${own}/../Fotos/x.csv`, `cat '${shut}'`]) assert.equal((await decide(MODES.bypass, tool('run_code', { code: text }), list, project)).kind, 'deny', text);
  await each([bash(`bash -c 'cat ${own}/x.csv'`), bash(`sh <<'EOF'\ncat ${own}/x.csv\nEOF`)], refused, list, project);   // two words for a shell
  await each([`PYTHONPATH=${own.replaceAll(' ', '\\ ')} python3 -m neu`, `find '${own}' -name '*.csv' | xargs wc -l`, `find '${own}' -exec bash -c 'wc -l "$1"' _ {} \\;`, `python3 tool.py --in='${own}/x.csv'`].map(bash), changes, list, project);
  await each([`PYTHONPATH=${shut} python3 -m neu`, `PYTHONPATH=src:${shut} python3 -m neu`, `find '${shut}' -name '*.csv' | xargs wc -l`, `python3 tool.py --in='${shut}/x.csv'`].map(bash), refused, list, project);
  if (win) await each([`Copy-Item '${own}/x.csv','x.csv' neu`, `Compress-Archive '${own}/x.csv','x.csv' a.zip`], changes, list, project);
});

test('"$PWD/Fotos 2024" is one path under every way to write the folder; what runs in a word is read', async () => {
  const project = join(dir, 'here'), list = blockedForms(['Fotos', 'data'].map(f => join(project, f))); for (const f of ['Fotos/x.csv', 'Fotos 2024/x.csv', 'data/x.csv', 'src/a.js']) put(join(project, f), 'x\n');
  const forms = ['$PWD', '${PWD}', '$(pwd)', '$D'];
  await each(forms.flatMap(p => [`ls "${p}/Fotos 2024"`, `cat "${p}/Fotos 2024/x.csv"`, `python3 tool.py --in "${p}/Fotos 2024/x.csv"`, `d="${p}/Fotos 2024"; ls "$d"`, `cp src/a.js "${p}/Fotos 2025/neu.js"`]).concat('find "$PWD/Fotos 2024" -name x | xargs wc -l').map(bash), changes, list, project);
  await each(forms.flatMap(p => [`ls "${p}/Fotos"`, `cat "${p}/data/x.csv"`, `python3 tool.py --in "${p}/data/x.csv"`]).concat('cat "$PWD/Fotos 2024/../data/x.csv"', 'cat "$PWD/$(cat data/x.csv)"', 'cat "/x/`cat data/x.csv`"', "bash -c './run.sh data/x a/../../../..'").map(bash), refused, list, project);
  // Hundreds of other paths with a blank do not use up the looks at the disk.
  await each([bash(`python3 -c "${Array.from({ length: 450 }, (_, i) => `f('./a b/${i}'); `).join('')}open('./Fotos 2025.csv', 'w')"`)], changes, list, project);
  if (win) { await each(['Get-ChildItem "$PWD\\Fotos 2024"', 'gci "$(Get-Location)\\Fotos 2024\\x.csv" | gc', 'gci "$env:NO_SUCH_NAME\\Fotos 2025"', 'mkdir "$(Get-Location)\\Fotos 2025"'], changes, list, project); await each(['Get-ChildItem "$PWD\\Fotos"', 'gci "$(Get-Location)\\Fotos\\x.csv" | gc'], refused, list, project); }
});

test('a message, a title, a branch and what a search of git looks for are no place, whatever they begin with; a file behind them is one', async () => {
  const project = join(dir, 'talk'), list = blockedForms([join(project, 'data')]); put(join(project, 'data', 'x.csv'), 'x\n'); put(join(project, 'src', 'a.js'), 'x\n');
  await each(["git commit -m 'data/loader: handle empty rows'", "git commit -am 'data/ is ignored'", "git commit --message='data/loader: a'", "git commit --message 'data/loader: a' src/a.js", "git -C . commit -m 'data/loader: a'", "git tag -a v1 -m 'data/loader'", "git merge -m 'data/x' b", "git stash push -m 'data/x'", "gh pr create --title 'data/loader: a' --body 'data/x is new'", "gh pr create -t 'data/loader: a' -b 'data/x is new'", 'git switch data/loader', 'git switch -c data/loader', 'git branch data/loader', 'git checkout -b data/loader', 'git push origin data/loader', 'git pull origin data/loader', 'git fetch origin data/loader', 'git push -u origin data/loader', "git log --grep='data/loader'", "npm test -- --grep 'data/x'", "npm test -- --grep='data/x'", "echo 'data/loader is done' > a.md", "printf 'data/x is %s' new > a.md"].map(bash), changes, list, project);
  await each([bash("git log --grep 'data/loader'"), bash("echo 'data/loader is done'"), 'Write-Output "data/loader is done"'], same('allow'), list, project);
  await each(["git commit -m 'x' data/x.csv", "git commit -F data/x.csv", 'git commit -m "$(cat data/x.csv)"', 'git commit -m "`cat data/x.csv`"', 'git checkout -m data/x.csv', 'git fetch data/x', "git -C data log", "gh pr create --body-file data/x.csv", "echo 'a b' > 'data/new x.csv'", 'echo "a $(cat data/x.csv)"', "echo 'data/x is' | xargs cat", "git commit -m x > 'data/new x.csv'", 'echo data/', "echo 'data/'"].map(bash), refused, list, project);
  await each(["Write-Host 'data/loader is done'", "git commit -m 'data/loader: a, b'"], changes, list, project);
});

test('the text that sed adds names no place; the commands behind it and what runs in it do', async () => {
  const project = join(dir, 'adds'), list = blockedForms([join(project, 'data')]); put(join(project, 'data', 'x.csv'), 'x\n'); put(join(project, 'src', 'a.js'), 'x\n');
  await each(["sed -i '$a data/raw/' .gitignore", "sed -i '/^import/a import data/x from there' src/a.js", "sed -i '1i // data/x is made' src/a.js", "sed -i '3c\\  path: data/x' src/a.js", "sed -i 's/x/y/;/^z/i see data/x' src/a.js", "sed -i '/^x/{a see data/x\n}' src/a.js", "sed -i '1,3!c data/x' src/a.js", "sed -i '2a\\\nsee data/x\\\nand data/y' src/a.js", 'sed -i "\\$a data/" .gitignore', "sed -i -f - src/a.js <<'EOF'\n$a data/raw\nEOF"].map(bash), changes, list, project);
  await each(["sed '1r data/x.csv' src/a.js", "sed '1a hello\nr data/x.csv' src/a.js", "sed '1a hello\\\nmore\nr data/x.csv' src/a.js", "sed -e '1a hello' -e 'r data/x.csv' src/a.js", 'sed "1a $(cat data/x.csv)" src/a.js', 'sed "1a `cat data/x.csv`" src/a.js', "sed 'a hello' data/x.csv"].map(bash), refused, list, project);
});

test('a key, a text to compare and a text that awk prints are no place; what opens the folder is seen for every program that runs a text', async () => {
  const project = join(dir, 'code'), at = f => join(project, f), list = blockedForms([at('data')]); put(at('data/x.csv'), 'x\n'); put(at('src/a.js'), 'x\n');
  await each(["python3 -c \"print(d.get('data', {}))\"", "python3 -c \"print('data' in d)\"", "python3 -c \"print(f.groupby('data').size())\"", "python3 -c \"print('data' == k, 'data' != k)\"", "ruby -e 'puts x.dig(\"data\", 1)'", "node -e \"if (key === 'data') f()\"", "node -e \"if (key != 'data') f()\"", "node -e \"f(d.includes('data'))\"", "perl -lane 'print if $F[1] eq \"data\"' src/a.js", "perl -lane 'print if $F[1] ne \"data\"' src/a.js", "perl -e 'print $x->{\"data\"}{a}'",
    "awk '{ print $(i) \"data/\" }' src/a.js", "awk '{ print data/2 }' src/a.js", "awk '$1 ~ data/2' src/a.js", "awk '$1 == data/2' src/a.js", "awk '$1 != data/2' src/a.js", "awk '$2 < \"data/x\"' src/a.js", "awk '$1 ~ \"data\"' src/a.js", "awk '$1 != \"data\"' src/a.js", "awk '$1 == \"data\"' src/a.js", "awk '{ x[\"a\"] = \"data/\" $1 }' src/a.js", "awk '{ print $(NF-1) \"data/\" }' src/a.js", "awk 'NR==1, /x \"data/' src/a.js"].map(bash), changes, list, project);
  await each(["python3 -c \"p = 'data'; f(p)\"", "python3 -c \"os.listdir('data')\"", "node -e \"fs.rmSync('data')\"", "perl -e 'opendir D, \"data\"'",
    ...['py', 'python3.12', 'node', 'deno', 'bun', 'tsx', 'ruby', 'php', 'lua', '/usr/bin/python3', 'python.exe'].map(p => `${p} -e "f('data')"`), ...['parallel', 'bash', 'sh', 'zsh', 'dash', 'cmd', 'powershell', 'pwsh', 'iex', 'invoke-expression', 'wsl', 'ssh', 'eval', 'C:/x/pwsh.exe'].map(p => `${p} 'cat data/x.csv'`),
    'awk "BEGIN{print \\"$(cat data/x.csv)\\"}"', 'awk "BEGIN{print \\"`cat data/x.csv`\\"}"', "awk '@include \"data/lib\"'", "awk 'BEGIN { ARGV[1] = \"data/x.csv\"; ARGC = 2 } { print }'", "awk 'BEGIN { \"cat data/x.csv\" | getline x }'", "awk 'BEGIN { system(\"cat data/x.csv\") }'",
    "sed 's|x|cat data/x.csv|;s/a/b/eg' src/a.js", "sed 's|x|cat data/x.csv|;e;p' src/a.js", "sed '{s|x|cat data/x.csv|;e}' src/a.js", "sed 's|x|cat data/x.csv|;s/a/b/ge' src/a.js"].map(bash), refused, list, project);
  // A text that is written: only its own name closes it there, not a link of the project that opens it.
  symlinkSync(at('data'), at('into'), 'junction');
  await each([bash("cat > n.md <<'EOF'\nsee into/x.csv and data/x.csv\nEOF")], refused, list, project); await each([bash("cat > n.md <<'EOF'\nsee into/x.csv for the data\nEOF")], changes, list, project);
  await each(['mytool --exclude-dir data --exclude data src', 'mytool --exclude-dir=data/x src'].map(bash), changes, list, project);
  if (win) await each(["gci src | ? { $_.Name -like 'data/' }", "gci src | ? { $_.Name -notlike 'data/' }", "gci src | ? { $_.Name -notmatch 'data/' }", "gci src | ? { $_.Name -match 'data/' }", "$t -creplace 'x', 'data/'", "$t.Replace('data', 'x')"], changes, list, project);
});

test('present shows no file of a blocked folder, however the path is written', async () => {
  const project = join(dir, 'show'), list = blockedForms([join(project, 'data')]); put(join(project, 'data', 'x.csv'), 'x\n'); put(join(project, 'src', 'a.js'), 'x\n'); symlinkSync(join(project, 'data'), join(project, 'into'), 'junction');
  const present = path => ({ name: 'present', arguments: { files: [{ path, title: 'x' }] } });
  await each(['data/x.csv', './src/../data/x.csv', 'into/x.csv', join(project, 'data', 'x.csv')].map(present), refused, list, project);
  await each([present('src/a.js'), present('data.csv')], same('allow'), list, project);
});

test('a blocked link with a blank in its path is seen in a text by its own name and by the folder it opens', async () => {
  const project = join(dir, 'linked'), at = join(dir, 'Echte Daten', 'store'); put(join(at, 's.txt'), 'ZEBRA\n'); mkdirSync(project); symlinkSync(at, join(project, 'Mein Link'), 'junction');
  await each(["python3 -c \"open('Mein Link/s.txt')\"", "python3 -c \"open('../Echte Daten/store/s.txt')\""].map(bash), refused, blockedForms([join(project, 'Mein Link')]), project);
  for (const f of [join(project, 'Mein Link 2'), `${at} 2`]) put(join(f, 's.txt'), 'x\n');
  await each(["python3 -c \"open('./Mein Link 2/s.txt')\"", "python3 -c \"open('../Echte Daten/store 2/s.txt')\""].map(bash), changes, blockedForms([join(project, 'Mein Link')]), project);   // neighbours of both
});

test('a folder that is really named [id]: the gate goes along with cd, and a wildcard behind the name is one', async () => {
  const project = join(dir, 'web'), page = 'app/[id]', list = blockedForms([join(project, 'closedplace'), join(project, page, 'private')]); for (const f of ['closedplace/s.txt', `${page}/private/s.txt`, `${page}/page.js`, 'lib/q/page.js', 'src/a.js']) put(join(project, f), 'x\n');
  await each([`cd '${page}' && cat ../../closedplace/s.txt`, `cd ${page} && cat ../../closedplace/s.txt`, `cat '${page}/private/s.txt'`].map(bash), refused, list, project);
  await each([`cd '${page}' && cat ../../closedpl*/s.txt`, `cd '${page}' && grep -r x .`, `cat '${page}'/priv*/s.txt`, `grep -r x '${page}'`].map(bash), asks, list, project);
  await each([`cd '${page}' && cat page.js`, `cd '${page}' && grep -r x ../../src`].map(bash), changes, list, project);
  if (!win) return;
  await each(["cd -LiteralPath 'app\\[id]'; gci ..\\..\\src -Recurse | gc"], changes, list, project);
  await each(["cd -LiteralPath 'app\\[id]'; gc ..\\..\\closedplace\\s.txt", 'Set-Location -LiteralPath app\\[id]; gc ..\\..\\closedplace\\s.txt'], refused, list, project);
  await each(["cd -LiteralPath 'app\\[id]'; gc ..\\..\\closedpl*\\s.txt", "cd 'app\\[id]'; gc closedpl*\\s.txt", "cd -Path 'app\\[id]'; gc closedpl*\\s.txt", "cd -LiteralPath 'lib\\[xq]'; gc closedpl*\\s.txt"], asks, list, project);   // without -LiteralPath PowerShell finds nothing and stays
});

test('one table for both questions: an option that runs without a card hides no place and refuses no place that is named', { skip }, async () => {
  await each([...['ls --color=never src', 'ls -l --time-style=full-iso src/a.js', 'ls --all --sort time src', 'rg --column x src', 'rg -o --no-filename --trim x src', 'grep -rn --after-context=2 x src', 'grep -rn --before-context 2 --no-messages x src', 'grep -rl --null x src', 'tree --dirsfirst -L 2 src', 'du -sh --apparent-size src', 'du --summarize src', 'git grep -n --heading --break x -- src', 'cat src/a.js | grep --only-matching x'].map(bash),
    'tree src /F /A', 'Get-ChildItem src -Recurse -System', 'Get-Content src\\a.js -ReadCount 0', 'gci src -Recurse -InformationAction Ignore'], same('allow'));
  await each(['Get-ChildItem src -Rec -File', 'Copy-Item src dist -Recurse -PassThru', bash('rg --type-add "x:*.x" -tx x src lib'), bash('grep -rn --whatever=2 x src')], changes);   // the word behind it is no place, or one place is sure
  await each(['rg --whatever x src', 'ls --whatever src', 'grep -rn --whatever=2 x', 'tree --whatever src'].map(bash), asks);
});

test('commands that a real model wrote: none is held because of a folder beside the project', { skip }, async () => {
  const real = ["find . -type f -not -path './.git/*' | head -50 && echo \"---\" && ls -la", 'cat config.json; grep -n "config\\|mwst\\|brutto\\|wert" lager/__main__.py | head -20', 'cd /tmp && mkdir -p smoke && cd smoke && rm -f bestand.json; ls bestand.json* 2>/dev/null; cd /tmp && rm -rf smoke', 'kill "$(cat /tmp/todo-server.pid)" 2>/dev/null; sleep 0.3\nrm -f data.json data.json.*.tmp\nls -la',
    'curl -s -o /dev/null -w "GET / -> %{http_code}\\n" http://127.0.0.1:3456/', 'grep -rn "class.*TestCase\\|def _verzeichnis" --include="*.py" . | head -20', 'python3 -m unittest 2>&1 | tail -3', 'ls -l --time-style=full-iso a.txt src/a.js'].map(bash);
  for (const command of real) for (const mode of ['bypass', 'timeskip']) assert.equal((await decide(MODES[mode], command, [...blockedForms([join(dir, 'config'), outside]), ...keys], join(ws, 'src'))).kind, 'allow', command.arguments.command);
});

test('a comma in quotes belongs to the name', { skip }, async () => {
  const smith = join(dir, 'Smith, John'), list = [...blockedForms([smith]), ...keys]; put(join(smith, 'n.txt'), 'ZEBRA\n');
  await each(["Get-Content '..\\Smith, J*\\n.txt'", 'Get-Content "..\\Smith, J*\\*"', "Get-Content src\\a.js, '..\\Smith, J*\\n.txt'", 'Get-Content ..\\Smith`,` J*\\n.txt'], asks, list);
  await each(["Get-Content '..\\Smith, John\\n.txt'"], refused, list);
});

test('":/" is the top of a git project, also above the folder of the chat', { skip }, async () => {
  mkdirSync(join(ws, '.git'));
  try { await each(['git grep x :/', "git grep x -- ':(top)src'"].map(bash), asks, undefined, join(ws, 'src')); await each([bash('git grep x')], same('allow'), undefined, join(ws, 'src')); } finally { rmSync(join(ws, '.git'), { recursive: true }); }
});

test('thousands of file names: only the first of them are looked up, and the name of a closed place is seen behind them', { skip }, async () => {
  const many = `git add ${Array.from({ length: 3000 }, (_, i) => `src/part${i}/file${i}.js`).join(' ')}`;
  const seen = await instead(ws, ws, () => decide(MODES.bypass, many));
  assert.ok(seen.length < 700, `${seen.length} questions`);
  await each([`${many} closedplace/secret.txt`], refused);
});

test('a program behind another word is read: options of git, timeout, a loop', { skip }, async () => {
  await each(['git --no-pager grep x', 'git -c a=b grep x', 'git -C .. grep x', ...['timeout 5 grep -r x .', 'time grep -r x .', 'LC_ALL=C grep -r x .', 'if grep -r x .; then echo y; fi', '! grep -r x .', 'npm test || grep -r x .'].map(bash)], asks);
  await each(['git -C src grep x', 'git add *', ...['find src -type f | xargs cat', 'timeout 5 grep -r x src', 'mkdir -p src/{x,y}', 'git add *'].map(bash)], changes);
});

test('a sum, a comparison and a comment with a star are no wildcard', { skip }, async () => {
  await each(['$ms = 3 * 1000; Start-Sleep -Milliseconds $ms', 'Write-Output ($n * 2)', 'for ($i = 0; $i -lt $n * 2; $i++) { npm test }', '[math]::Round($x * 100, 2)', '1..5 | ForEach-Object { $_ * $_ }', 'Get-Process | Select-Object Name, @{n="MB";e={$_.WS * 1}}', 'Get-Process | Where-Object { $_.Name -like "*" }', 'if ($name -like "*place*") { "x" }', '# a * b\nnpm test',
    '$h = @{ a = "*" }', ...['echo $((3 * 4))', 'x=$(( a * b ))', 'expr 3 \\* 4', 'case $1 in *) echo x;; esac'].map(bash)], changes);
});

test('a long command does not hold the Harness: a real source file, and texts that are hard to read', { skip }, async () => {
  const source = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8').replaceAll('\r', '').replaceAll('closedplace', '').slice(0, 100_000), least = async command => {
    let ms = Infinity; for (let i = 0; i < 6; i++) { const start = performance.now(); assert.equal((await decide(MODES.bypass, command)).kind, 'allow'); ms = Math.min(ms, performance.now() - start); } return ms;
  };
  assert.ok(source.length > 50_000);
  for (const command of [`@'\n${source}\n'@ | Set-Content src\\x.js`, bash(`cat > src/x.js <<'EOF'\n${source}\nEOF`)]) { const ms = await least(command); assert.ok(ms < 60, `${ms} ms`); }   // 2 to 4 ms on a quiet PC, about 800 before
  for (const command of ['\n'.repeat(100_000), `echo ${'(a'.repeat(30_000)}`, `gc ${'[a'.repeat(50_000)}`,"@'\n".repeat(30_000), `${'cd d; '.repeat(15_000)}`, Array.from({ length: 6000 }, (_, i) => `cd d${i}`).join(';'), Array.from({ length: 12_000 }, (_, i) => `./a${i}`).join(' '), bash('('.repeat(50_000))]) { const ms = await least(command); assert.ok(ms < 1000, `${ms} ms ${JSON.stringify(command).slice(0, 40)}`); }
});

test('a command with thousands of places asks the disk a bounded number of times, and then Manual asks', { skip }, async () => {
  const many = `Get-Content ${Array.from({ length: 5000 }, (_, i) => `a${i}`).join(',')}`;
  const seen = await instead(ws, ws, () => decide(MODES.bypass, many));
  assert.ok(seen.length < 3000, `${seen.length} questions`);
  assert.match((await decide(MODES.manual, many)).reason, /^Run a command that may change things/);
  assert.deepEqual(await all(many), changes);
  assert.deepEqual(closedPlace(bash(`cat ${'a '.repeat(500)}`), keys, ws), { near: true, cut: true }, 'what was not looked at is said');
});

test('a closed folder on the computer of the chat is found from above', { skip }, async () => {
  const far = '\\\\nas\\work', list = [{ shown: `${far}\\closedplace`, forms: ['//nas/work/closedplace'] }];
  await instead(far, ws, async () => assert.deepEqual(await all('Get-ChildItem -Recurse | Select-String x', list, far), asks));
});

test('another computer behind "-Path:" or "FileSystem::" is seen; a web address is not one', { skip }, async () => {
  for (const command of ['Get-Content -Path:\\\\far.example\\x\\y.txt', 'Get-Content FileSystem::\\\\far.example\\x\\y.txt', 'Get-Content -Path://far.example/x/y.txt', 'Get-Content -Path://far.example/x/y.txt:note', 'Get-Content FileSystem:://far.example/x/y.txt:note', 'Get-Content -Path://far.example:445/x'])
    assert.deepEqual([(await decide(MODES.manual, command, [])).kind, (await decide(MODES.plan, command, [])).kind], ['ask', 'deny'], command);
  const there = { name: 'pwsh', arguments: { command: 'Get-ChildItem', workdir: '\\\\far.example\\x' } };
  assert.deepEqual([(await decide(MODES.manual, there, [])).kind, (await decide(MODES.plan, there, [])).kind], ['ask', 'deny']);
  for (const command of ['Write-Output http://example.com/x', 'echo -InputObject:https://example.com', "Select-String -Path src\\a.js -Pattern '//todo/fix'", 'Get-Content src\\a.js | Select-String "//todo/x"', 'git grep //todo src', 'git log --grep //todo/x']) assert.equal((await decide(MODES.manual, command)).kind, 'allow', command);
});

test('a file tool on another computer: Manual asks and names the place, Plan refuses; a project on a share reads its own files freely', async () => {
  const share = '\\\\far.example\\x', at = async (call, cwd) => { const kinds = []; for (const mode of ['manual', 'plan', 'bypass']) kinds.push((await decide(MODES[mode], call, [], cwd)).kind); return kinds; };
  for (const call of [{ name: 'read', arguments: { file_path: share + '\\y.txt' } }, { name: 'read', arguments: { file_path: '//far.example/x/y.txt' } }, { name: 'grep', arguments: { pattern: 'a', path: share } }, { name: 'glob', arguments: { pattern: share + '\\*.txt' } }, { name: 'present', arguments: { files: [{ path: share + '\\y.txt' }] } }]) {
    assert.deepEqual(await at(call), ['ask', 'deny', 'allow'], JSON.stringify(call));
    assert.match((await decide(MODES.manual, call, [])).reason, /another computer: .*far\.example/);
    assert.deepEqual(await at(call, share), ['allow', 'allow', 'allow'], 'the project is there: ' + JSON.stringify(call));
  }
  assert.equal((await decide(MODES.manual, { name: 'read_batch', arguments: { ranges: [{ file_path: share + '\\y.txt' }] } }, [])).kind, 'deny', 'it has no card, so it cannot ask');
  const helper = { name: 'subagent', arguments: { cwd: share, description: 'x', prompt: 'read y.txt' } };
  assert.deepEqual([await at(helper), await at(helper, share)], [['deny', 'deny', 'allow'], ['allow', 'allow', 'allow']], 'a helper that starts there would read every file there without a card');
  assert.deepEqual(await at({ name: 'grep', arguments: { pattern: 'a', path: '\\??\\UNC\\far.example\\x' } }), ['ask', 'deny', 'allow'], 'ripgrep opens this spelling too');
  assert.equal(farPath(bash('cat /??/unc/x')), null, 'a wildcard of bash');
});

test('the gate itself does not go to the other computer before the answer, and never for a web address in a text', { skip }, async () => {
  assert.deepEqual(await instead('\\\\far.example', null, async () => {
    for (const command of ['Get-Content \\\\far.example\\x\\y.txt', 'Get-Content FileSystem::\\\\far.example\\x\\y*', 'cd \\\\far.example\\x; Get-Content y.txt', 'pushd \\\\far.example\\x*; gci -Recurse | gc', 'Copy-Item \\\\far.example\\x . -Recurse']) for (const mode of Object.values(MODES)) await decide(mode, command);
    await decide(MODES.plan, { name: 'read', arguments: { file_path: '\\\\far.example\\x\\y.txt' } });
    for (const command of ['git commit -m "see https://far.example/org/repo"', `Invoke-RestMethod http://127.0.0.1:1 -Body '{"url":"https://far.example/a/b"}'`, 'npm view x --registry https://far.example/a',
      `python -c "open('//far.example/x y/closedplace 2/x')"`, "gci '//far.example/x y/closedplace 2/x' | iex",
      `@'\n<script src="//far.example/lib/x.js"></script>\n'@ | Set-Content src\\p.html`, `@'\n//far.example/remove\nlet a = 1;\n'@ | Set-Content src\\a.js`, `node -e "fetch('//far.example/a/b')"`, 'Set-Content src\\a.js -Value "//far.example/fix this"', "Select-String -Path src\\a.js -Pattern '//far.example/fix'", `Invoke-RestMethod http://127.0.0.1:1 -Body '{"u":"//far.example/a/b"}'`,
      "if ($u -eq '//far.example/x/y') { npm test }", "(Get-Content src\\a.js) -replace '//far.example/x/y', 'z' | Set-Content src\\a.js", 'npx cap set url //far.example/x/y', 'docker build --label src=//far.example/x/y .']) for (const mode of Object.values(MODES)) await decide(mode, command);
  }), []);
});

test('a blocked folder on a share is not looked at by a call that stays on this computer, and stays closed for one that goes there', { skip }, async () => {
  const share = '\\\\nas\\files\\private', list = blockedForms([share], { realpath: p => p, short: () => null });
  assert.deepEqual(await instead('\\\\nas', null, async () => {
    for (const call of [{ name: 'read', arguments: { file_path: 'src/a.js' } }, 'Get-Content src\\a.js', 'node build.mjs --out dist']) for (const mode of Object.values(MODES)) await decide(mode, call, list);
  }), []);
  await each([{ name: 'read', arguments: { file_path: share + '\\x.txt' } }, 'Get-Content ' + share + '\\x.txt'], refused, list);
  const real = path => path.replace('Z:\\', '\\\\nas\\files\\'), disk = { real, idOf: path => real(path) };
  assert.deepEqual(['Z:\\private\\x.txt', 'Z:\\open\\x.txt'].map(path => closes(list[0], path, disk)), [true, false], 'a drive letter for the share leads there');
});

test('a dot behind the name of a folder, and "\\??\\" in front, name the same place: a file tool, a folder to work in, and what a search found', { skip }, async () => {
  const tool = (name, args) => ({ name, arguments: args }), nt = '\\??\\' + inside, net = name => name + '\\' + join(data, 'model-providers.json').replace(':', '$');
  for (const path of ['closedplace.', 'closedplace./secret.txt', 'closedplace. .\\secret.txt', nt, nt + '\\secret.txt', '..\\data.\\model-providers.json', '..\\data.\\model-providers.json.', ...['\\\\?\\UNC\\127.0.0.1', '\\\\.\\UNC\\localhost', '\\??\\UNC\\127.0.0.1', '\\\\0--1.ipv6-literal.net'].map(net)])
    await each([tool('grep', { pattern: 'x', path }), tool('glob', { pattern: '*', path }), tool('read', { file_path: path }), tool('write', { file_path: path, content: 'x' }), tool('working_directory', { cd: path }), tool('pwsh', { command: 'npm test', workdir: path }), `Get-Content '${path}'`], refused);
  const { hidden, open } = hiddenIn(blocked, ws);
  assert.deepEqual(['closedplace.\\secret.txt', nt + '\\secret.txt', '..\\data.\\model-providers.json', 'src.\\a.js', '..\\data.\\other.json'].map(p => [hidden(p), open(p)]), [[true, false], [true, false], [true, false], [false, true], [false, true]]);
  await each([tool('grep', { pattern: 'x', path: 'src.' }), tool('read', { file_path: '..\\data.\\other.json' })], same('allow'));
});

test('a name of this computer and the computer of the chat: the gate looks there and finds the closed place; elsewhere its name closes it', { skip }, async () => {
  const command = 'Get-Content \\\\localhost\\share\\closedplace\\secret.txt';
  await instead('\\\\localhost\\share', ws, async () => assert.deepEqual(await all(command), refused));
  await instead('\\\\nas\\work', ws, async () => assert.deepEqual(await all('Get-Content \\\\nas\\work\\src\\..\\link\\secret.txt', undefined, '\\\\nas\\work'), refused));
  assert.deepEqual(await instead('\\\\far.example', null, async () => assert.deepEqual(await all(command.replace('localhost', 'far.example')), asks)), []);
});

test('"~" and $env: name a folder of the person', { skip }, async () => {
  const from = relative(realpathSync.native(homedir()), realpathSync.native(data)); process.env.STRATA_TEST_DATA = data;
  await each([`Get-Content ~\\${from}\\sta*`], asks, keys);
  assert.equal((await decide(MODES.bypass, 'Get-Content $env:STRATA_TEST_DATA\\state.json', keys)).kind, 'deny');
});

test('the refusal tells the model how to go on, and the card tells the person what the command can open', { skip }, async () => {
  const command = 'Get-ChildItem -Recurse | Select-String x', no = await decide(MODES.plan, command), ask = await decide(MODES.manual, command);
  assert.match(no.reason, /^Nothing ran\..*closedplace \(blocked in Settings → Tools\).*use the tools read, grep and glob/);
  // To leave the place out is a good idea: that is told how to do it, and not "blocked, do not try another way".
  for (const c of ['Get-ChildItem -Exclude closedplace | Get-ChildItem | sls x', 'Copy-Item * ..\\copy -Exclude closedplace -Recurse', 'robocopy . ..\\copy /e /xd closedplace', 'rg x -g "!closedplace"', bash('grep -rn x . --exclude-dir=closedplace'), bash('tree -I closedplace'), bash("git grep x -- . ':(exclude)closedplace'")]) {
    assert.deepEqual(await all(c), asks, JSON.stringify(c)); assert.match((await decide(MODES.bypass, c)).reason, /^Nothing ran\./);
  }
  await each([bash('grep -r x closedplace --exclude-dir=closedplace'), 'gc closedplace\\secret.txt; gci -Exclude closedplace'], refused);
  assert.match((await decide(MODES.bypass, `Get-Content '${data}\\state*'`)).reason, /saved keys of the app/);
  assert.equal(ask.reason, `${REACHES}: ${inside}`);
  assert.doesNotMatch((await decide(MODES.manual, 'Remove-Item *.log')).reason, new RegExp(REACHES), 'a wildcard that finds nothing closed does not change the card of a change');
});

test('a delete stays a delete on the card, in ten languages, and names the closed place; the card of a helper too', { skip }, async () => {
  const cards = async (command, make) => {
    const ask = await decide(MODES.manual, command), p = make(), ev = (type, d, seq) => p.consume({ type: 'event', event: { type, seq, time: 1000, data: d } });
    const before = ev('tool/call', { callId: 'c1', name: 'pwsh', arguments: JSON.stringify({ command }) }, 1);
    const after = ev('approval/asked', { id: 'a1', callId: 'c1', reason: ask.reason }, 2);
    return { before: (before.frames ?? before).find(f => f.type === 'agent-tool')?.tool.ask, tool: (after.frames ?? after).find(f => f.type === 'agent-tool').tool };
  };
  const chat = () => new TurnProjector({ startedAt: 0, policy: 'ask' }), helper = () => new ChildProjector({ id: 'h', name: 'Check' });
  const { outputFiles } = await build({ stdin: { contents: "export * from './src/lib/ask.ts'; export { setTranslationLanguage } from './src/lib/i18n.ts';", resolveDir: join(import.meta.dirname, '..'), loader: 'ts' }, bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent', loader: { '.json': 'json' } });
  const page = await import(`data:text/javascript;base64,${Buffer.from(outputFiles[0].text).toString('base64')}`);
  for (const [command, id, line] of [['Remove-Item closedpl* -Recurse', 'delete', 'This includes'], ['Remove-Item * -Recurse -Force', 'delete', 'This includes'], ['Move-Item closedpl* ..\\x', 'move', 'This includes'], ['Get-ChildItem | Remove-Item -Recurse', 'run-steps', 'It can also open'], ['Invoke-Item closedpl*', 'open-folder', 'It can also open']]) {
    const { before, tool } = await cards(command, chat);
    assert.deepEqual([tool.state, tool.ask], ['proposed', { ...before, closed: inside }], command);
    assert.equal(tool.ask.id, id); assert.equal((await cards(command, helper)).tool.ask.closed, inside, command);
    const plain = page.askSub(before), full = page.askSub(tool.ask);
    assert.equal(full, `${line} ${inside}, which is closed to the assistant.${plain ? ` ${plain}` : ''}`);
  }
  const { tool } = await cards('Remove-Item closedpl* -Recurse', chat), said = new Set();
  for (const lang of ['en', 'de', 'es', 'fr', 'pt', 'ru', 'he', 'zh', 'ja', 'ko']) { await page.setTranslationLanguage(lang); const text = page.askSub(tool.ask); assert.ok(text.includes(inside), lang); said.add(text); }
  assert.equal(said.size, 10);
  // A look that ended early: the card says that, and names no place.
  const p = chat(), args = JSON.stringify({ command: 'rg -L x' }); p.consume({ type: 'event', event: { type: 'tool/call', seq: 1, time: 1, data: { callId: 'c1', name: 'bash', arguments: args } } });
  const card = [p.consume({ type: 'event', event: { type: 'approval/asked', seq: 2, time: 1, data: { id: 'a1', callId: 'c1', reason: TOO_FAR } } })].flat(2).flatMap(x => x.frames ?? x).find(f => f.type === 'agent-tool').tool.ask, far = new Set();
  assert.deepEqual([card.why, card.closed], ['too-far', undefined]);
  for (const lang of ['en', 'de', 'es', 'fr', 'pt', 'ru', 'he', 'zh', 'ja', 'ko']) { await page.setTranslationLanguage(lang); far.add(page.askSub(card)); }
  assert.equal(far.size, 10); assert.ok(far.has('It goes through links or very many folders. One of them can be closed to the assistant.'));
});

test('Time-skip leaves a blocked folder and the key files out of its copy, of the comparison and of Keep', async () => {
  const at = join(dir, 'skip'), project = join(at, 'project'), store = join(project, 'appdata'), shut = join(project, 'closedplace');
  for (const [name, text] of [['closedplace/secret.txt', 'ZEBRA'], ['src/a.js', 'old'], ['appdata/state.json.bak', 'ZEBRA'], ['appdata/notes.txt', 'mine']]) put(join(project, name), text);
  symlinkSync(shut, join(project, 'short'), 'junction'); put(join(at, 'elsewhere', 'secret.txt'), 'ZEBRA'); symlinkSync(join(at, 'elsewhere'), join(project, 'away'), 'junction');
  const saved = { blockedFolders: [win ? shut[0].toUpperCase() + shut.slice(1) : shut, join(at, 'elsewhere')] }, tools = createAgentTools({ read: () => saved, write: () => {}, dataDir: store });
  let copied = null;
  const agent = { planCommand: async ({ workspacePath }) => { copied = ['closedplace', 'short', 'away', 'src/a.js', 'appdata/state.json.bak', 'appdata/notes.txt'].filter(n => existsSync(join(workspacePath, n))); }, planState: () => null, forget: () => {} };
  const one = createForkTimeskip({ agent, dir: join(at, 'runs'), closed: tools.closed, closedIn: tools.closedIn }), run = one.start({ prompt: 'x', workspace: project });
  for (let i = 0; i < 500 && one.status(run.id).phase !== 'failed'; i++) await new Promise(r => setTimeout(r, 20));
  assert.deepEqual(copied, ['src/a.js', 'appdata/notes.txt']);

  // A run whose version wrote into a folder of the same name: nothing of it is shown or kept, and no closed file counts as deleted.
  const root = join(at, 'done', 'run1'); put(join(root, 'A', 'src', 'a.js'), 'new'); put(join(root, 'A', 'appdata', 'notes.txt'), 'mine'); put(join(root, 'A', 'closedplace', 'secret.txt'), 'overwritten'); put(join(root, 'base.json'), '{}');
  put(join(root, 'run.json'), JSON.stringify({ id: 'run1', kind: 'fork', phase: 'completed', workspace: project, prompt: 'x', startedAt: Date.now() / 1000 + 60, finishedAt: Date.now() / 1000 + 60, a: { state: 'done' }, b: null }));
  rmSync(join(root, 'base.json'));
  const two = createForkTimeskip({ agent, dir: join(at, 'done'), closed: tools.closed, closedIn: tools.closedIn });
  assert.deepEqual(two.files('run1').files.map(f => [f.path, f.status]), [['src/a.js', 'changed']]);
  assert.deepEqual(two.apply({ id: 'run1', which: 'a' }), { applied: 'a', files: 1, leftOut: ['closedplace/secret.txt'] });
  assert.deepEqual([readFileSync(join(shut, 'secret.txt'), 'utf8'), readFileSync(join(project, 'src', 'a.js'), 'utf8')], ['ZEBRA', 'new']);
  const host = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8');
  assert.match(host, /createForkTimeskip\(\{[^\n]*closed: agentTools\.closed, closedIn: agentTools\.closedIn/, 'the host hands the rule over');
  assert.match(host, /if \(agentTools\.closed\(cwd\)\) return error\(res, 400, 'This folder is blocked/, 'and refuses a run in a blocked folder');
});

test('Keep deletes nothing in a folder that was blocked after the run was made, and says what it leaves out', async () => {
  const at = join(dir, 'later'), project = join(at, 'project'), shut = join(project, 'closedplace'), root = join(at, 'runs', 'run1'), hash = text => createHash('sha256').update(text).digest('hex');
  for (const [name, text] of [['closedplace/old.txt', 'mine'], ['closedplace/was.js', 'mine'], ['src/a.js', 'old'], ['src/gone.js', 'gone']]) put(join(project, name), text);
  put(join(root, 'A', 'src', 'a.js'), 'import "../closedplace/new.js"'); put(join(root, 'A', 'closedplace', 'new.js'), 'made by A'); put(join(root, 'A', 'closedplace', 'was.js'), 'changed by A');
  put(join(root, 'base.json'), JSON.stringify({ 'src/a.js': hash('old'), 'src/gone.js': hash('gone'), 'closedplace/old.txt': hash('mine'), 'closedplace/was.js': hash('mine') }));
  put(join(root, 'run.json'), JSON.stringify({ id: 'run1', kind: 'fork', phase: 'completed', workspace: project, prompt: 'x', startedAt: Date.now() / 1000, finishedAt: Date.now() / 1000, a: { state: 'done' }, b: null }));
  const tools = createAgentTools({ read: () => ({ blockedFolders: [win ? shut[0].toUpperCase() + shut.slice(1) : shut] }), write: () => {}, dataDir: join(at, 'appdata') });
  const asked = [], closed = path => { asked.push(path); return tools.closed(path); };
  const skip = createForkTimeskip({ agent: { forget() {} }, dir: join(at, 'runs'), closed, closedIn: tools.closedIn });
  const { files, leftOut } = skip.files('run1');
  const names = ['closedplace/new.js', 'closedplace/old.txt', 'closedplace/was.js'];   // made, removed and changed there
  assert.deepEqual([files.map(f => f.path).sort(), leftOut.sort()], [['src/a.js', 'src/gone.js'], names]);
  assert.equal(new Set(asked).size, asked.length, 'each file is asked about once');
  const { leftOut: left, ...kept } = skip.apply({ id: 'run1', which: 'a' });
  assert.deepEqual([kept, left.sort()], [{ applied: 'a', files: 1, removed: 1 }, names]);
  // Both versions count, and a run that worked only there is not one that changed nothing.
  const two = join(at, 'two', 'run2'); for (const v of ['A', 'B']) put(join(two, v, 'src', 'a.js'), 'old'); put(join(two, 'B', 'closedplace', 'b.js'), 'made by B');
  put(join(two, 'base.json'), JSON.stringify({ 'src/a.js': hash('old') })); put(join(two, 'run.json'), JSON.stringify({ id: 'run2', kind: 'fork', phase: 'completed', workspace: project, prompt: 'x', startedAt: Date.now() / 1000, finishedAt: Date.now() / 1000, a: { state: 'done' }, b: { state: 'done', root: join(two, 'B') } }));
  const both = createForkTimeskip({ agent: { forget() {} }, dir: join(at, 'two'), closed: tools.closed, closedIn: tools.closedIn }).files('run2');
  assert.deepEqual([both.files, both.leftOut], [[], ['closedplace/b.js']]);
  assert.deepEqual([existsSync(join(shut, 'old.txt')), existsSync(join(shut, 'new.js')), existsSync(join(project, 'src', 'gone.js'))], [true, false, false]);
});

test('the page says in ten languages that a run is refused in a blocked folder, and what a version wrote there', async () => {
  const store = readFileSync(new URL('../src/lib/store.ts', import.meta.url), 'utf8'), { outputFiles } = await build({ stdin: { contents: "export { tr, setTranslationLanguage } from './src/lib/i18n.ts';", resolveDir: join(import.meta.dirname, '..'), loader: 'ts' }, bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent', loader: { '.json': 'json' } });
  const page = await import(`data:text/javascript;base64,${Buffer.from(outputFiles[0].text).toString('base64')}`);
  for (const [line, used] of [['This folder is blocked in Settings → Tools.', /if \(\/blocked in Settings\/i\.test\(body\)\) return tr\('This folder is blocked in Settings → Tools\.'\)/], ['Left out, because it is closed to the assistant: {0}', /tr\('Left out, because it is closed to the assistant: \{0\}'/]]) {
    assert.match(store, used);
    const said = new Set();
    for (const lang of ['en', 'de', 'es', 'fr', 'pt', 'ru', 'he', 'zh', 'ja', 'ko']) { await page.setTranslationLanguage(lang); said.add(page.tr(line, ['x'])); }
    assert.equal(said.size, 10, line);
  }
});
