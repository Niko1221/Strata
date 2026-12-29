// A red test looked like any other end of a command, > wrote UTF-16, and in "shop [1]" the shell worked in "shop 1". The staged Harness's
// PowerShell executor is patched at staging (app/desktop/scripts/harness-shell-command.mjs). Old files and names with [ ]: harness-shell-old-files.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { linkSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { HARNESS_SHELL_PATCH, patchStagedHarnessShell, patchedShellSource } from '../../desktop/scripts/harness-shell-command.mjs';
import { POWERSHELL, Patched, Shipped, argv, environment, load, original, shell, skip } from './helpers/shell-patch.mjs';

const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const NOTE = '[a program in this command ended with exit code 7]', CUT = '[a program in this command was stopped before its end; its exit code is not known]';

test('the pinned source and the patch: one exact place for every edit, and a mismatch refuses', () => {
  assert.equal(sha256(Buffer.from(original)), HARNESS_SHELL_PATCH.beforeSha256, 'the fixture is the pinned file');
  const patched = patchedShellSource(original);
  assert.throws(() => patchedShellSource(patched), /expected exactly one/, 'a second application refuses');
  assert.throws(() => patchedShellSource(original.replace('${ENCODING_PREAMBLE}${spec.command}', '${spec.command}')), /expected exactly one/, 'a missing text refuses');
  assert.match(patched, /const ENCODING_PREAMBLE = "\[Console\]/, 'dsh-terminal-bash still gets the text it had');
});

test('unpatched (the bug): exit code 7 is 1 or nothing, a warning is a failure', { skip }, t => {
  const s = shell(t, Shipped);
  assert.equal(s.run('node seven.cjs').code, 1);
  assert.deepEqual(s.run('node seven.cjs; Write-Output finished'), { code: 0, out: 'out\nfinished', err: '' });
  assert.equal(s.run('node warn.cjs 2>&1').code, 1);
});
test('unpatched (the bug): a file is read in the old code page and > writes UTF-16', { skip }, t => {
  const s = shell(t, Shipped);
  assert.doesNotMatch(s.run("Get-Content u.txt; '\u00e9' > o.txt").out, /Gr\u00fc\u00dfe/);
  assert.equal(readFileSync(join(s.top, 'o.txt')).readUInt16LE(0), 0xfeff);
});
test('unpatched (the bug): in a folder with [ ] the shell works in the neighbour', { skip }, t => {
  const s = shell(t, Shipped); mkdirSync(join(s.top, 'shop [1]')); mkdirSync(join(s.top, 'shop 1'));
  assert.match(s.run('(Get-Location).ProviderPath', join(s.top, 'shop [1]')).out, /shop 1$/);
});

const ends = [
  ['a red program', 'node seven.cjs', 7, 'out'], ['a red program in a pipe', 'node seven.cjs | Select-Object -Last 1', 7, 'out'], ['the last program of a pipe', 'node warn.cjs 2>$null | node seven.cjs', 7, 'out'], ['an assignment', '$x = node seven.cjs', 7, ''],
  ['a red program, then a cmdlet', 'node seven.cjs; Write-Output finished', 0, `out\nfinished\n${NOTE}`], ['a red program in brackets', '(node seven.cjs)', 0, `out\n${NOTE}`], ['a red program, then a red cmdlet', 'node seven.cjs; Get-Item nope', 7, 'out'],
  ['a warning', 'node warn.cjs', 0, 'built'], ['a warning with 2>&1', 'node warn.cjs 2>&1', 0, 'built'], ['red with 2>&1', 'node seven.cjs 2>&1', 7, 'out'], ['exit 3', 'exit 3', 3, ''], ['throw', "throw 'x'", 1, ''],
  ['a cmdlet', 'Get-Item nope', 1, ''], ['a good program, then a red cmdlet', 'node warn.cjs; Get-Item nope', 1, 'built'], ['a program that is not there', 'nosuchprogram', 1, ''], ['a clean cmdlet', 'Write-Output fine', 0, 'fine'],
  ['Select-Object -First stops the program', 'node many.cjs | Select-Object -First 1', 0, `row 0\n${CUT}`], ['that, then a red cmdlet', 'node many.cjs | Select-Object -First 1; Get-Item nope', 1, `row 0\n${CUT}`],
  ['a red test that is cut off does not look green', 'node manyred.cjs | Select-Object -First 1', 0, `row 0\n${CUT}`], ['cut over two lines', 'node many.cjs | Select-Object `\n -First 1', 0, `row 0\n${CUT}`],
  ['-1 with words that only look like -First', 'node -e "process.exit(-1)" | Select-Object -Last 5 | Out-File -FilePath o.txt', 4294967295, ''],
  ['a program that really ends with -1', 'node -e "process.exit(-1)"', 4294967295, ''], ['strict mode', 'Set-StrictMode -Version Latest; Write-Output a', 0, 'a'], ['a comment at the end', 'node seven.cjs # done', 7, 'out'],
  ['a backtick at the end', 'node seven.cjs `', 7, 'out'], ['a text over two lines', "@'\nhere\n'@", 0, 'here'],
];
for (let i = 0; i < 4; i++) test(`patched: how a command ended (${i + 1} of 4)`, { skip }, async t => {
  const s = shell(t, Patched);
  for (const [name, command, code, out] of ends.filter((_, k) => k % 4 === i)) await t.test(name, () => { const r = s.run(command); assert.deepEqual([r.code, r.out], [code, out], r.err); });
});

test('patched: a table that PowerShell still holds back is printed before the end, in Plan too', { skip }, t => {
  const s = shell(t, Patched);
  for (const plan of [false, true]) { const r = s.run('Get-Item u.txt | Select-Object Name,Length; cmd /c exit 5', undefined, plan); assert.equal(r.code, 5); assert.match(r.out, /u\.txt +13/); }
});
test('patched: an unfinished command is told in its own words', { skip }, t => {
  const s = shell(t, Patched);
  for (const [command, want] of [['if (', /Missing condition/], ['Get-ChildItem |', /empty pipe element/], ['Write-Output "abc', /missing the terminator/]]) { const r = s.run(command); assert.equal(r.code, 1); assert.match(r.err, want); assert.doesNotMatch(r.err, /strata|PSDefault|Encoding/); }
  assert.match(s.run('1\n2\nGet-Item nope').err, /At line:3 char:1/, 'the line numbers of the model');
});
test('patched: an error that the command writes itself quotes the command and not our text', { skip }, t => {
  const s = shell(t, Patched), r = s.run("1..3 | ForEach-Object { Write-Error \"no $_\" }; gc u.txt"); assert.deepEqual([r.code, r.out], [0, 'Gr\u00fc\u00dfe \u2713']); assert.ok(r.err.length < 1800, r.err); assert.doesNotMatch(r.err, /OutputEncoding|function/); assert.equal(r.err.match(/^;.* : no \d$/gm).length, 3);
  for (const [command, code, out] of [["Write-Error 'a'", 1, ''], ["Write-Error 'a' # end", 1, ''], ["node seven.cjs; Write-Error 'a'", 7, 'out'], ["Write-Error 'a'; exit 4", 4, ''], ["$x = 1; Write-Error 'a'; $x", 0, '1']]) { const r = s.run(command); assert.deepEqual([r.code, r.out], [code, out], command); }
});
test('patched: a program that is not there is told also when more follows it, unless the command deals with it', { skip }, t => {
  const s = shell(t, Patched), GONE = NOTE.replace('7', '127');
  for (const [command, out] of [['nosuch run; $x = 1', GONE], ["nosuch run 2>&1; 'done'", 'done\n' + GONE], ["nosuch run; node seven.cjs; 'done'", 'out\ndone\n' + NOTE], ["nosuch run; node warn.cjs 2>$null; 'done'", 'built\ndone'], ["try { nosuch } catch { 'other way' }", 'other way'], ["if (Get-Command nosuch -ErrorAction SilentlyContinue) { 1 }; Get-Item nope; 'x'", 'x']]) assert.deepEqual([s.run(command).out, s.run(command).code], [out, 0], command);
});
test('Plan adds two errors of our own to each command (shipped), or none (patched)', { skip }, t => {
  assert.match(shell(t, Shipped).run('Write-Output fine', undefined, true).err, /OutputEncoding[\s\S]*OutputEncoding/, 'the bug');
  const r = shell(t, Patched).run('Write-Output fine', undefined, true);
  assert.deepEqual(r, { code: 0, out: 'fine', err: '' });
});

test('patched: files are read and written as UTF-8', { skip }, t => {
  const s = shell(t, Patched), text = readFileSync(join(s.top, 'u.txt')), bytes = name => readFileSync(join(s.top, name));
  assert.equal(s.run("Get-Content u.txt; '\u00e9 \u2713' > o.txt; '\u00e9' | Out-File p.txt; Get-Content o.txt, p.txt").out, 'Gr\u00fc\u00dfe \u2713\n\u00e9 \u2713\n\u00e9');
  assert.equal(bytes('o.txt').toString('utf8'), '\ufeff\u00e9 \u2713\r\n');
  assert.equal(s.run("$env:X='1'; Get-Content env:X; (Get-Content u.txt -Encoding Byte).Count").out, '1\n13', 'other providers and a named encoding');
  s.run("(Get-Content u.txt) -replace 'zz','y' | Set-Content u.txt");
  assert.deepEqual(bytes('u.txt'), text, 'the round trip without -Encoding keeps every byte');
  s.run("(Get-Content u.txt) -replace 'zz','y' | Set-Content u.txt; Get-Content u.txt -Encoding utf8");
  assert.deepEqual(bytes('u.txt'), text, 'also beside a command that names one');
  writeFileSync(join(s.top, 'trip.ps1'), '(Get-Content u.txt) | Set-Content u.txt\r\n');
  s.run('powershell -NoProfile -ExecutionPolicy Bypass -File trip.ps1; & ([scriptblock]::Create((Get-Content trip.ps1 -Raw)))');
  assert.deepEqual(bytes('u.txt'), text, 'and in a script');
  for (const c of ['& ./trip.ps1', '. ./trip.ps1', './trip.ps1; Get-Content u.txt']) { s.run(c); assert.deepEqual(bytes('u.txt'), text, 'a script keeps the defaults of PowerShell: ' + c); }
  writeFileSync(join(s.top, 'say.ps1'), "'Gr\u00fc\u00dfe'\r\n");
  assert.equal(s.run('Get-Content say.ps1').out, "'Gr\u00fc\u00dfe'", 'to look at a script');
  s.run("(Get-Content say.ps1) -replace 'zz','y' | Set-Content say.ps1 -Encoding utf8"); assert.equal(bytes('say.ps1').toString('utf8'), "\ufeff'Gr\u00fc\u00dfe'\r\n", 'to change a script');
  const asked = Buffer.from('Gr\u00fc\u00dfe ?\r\n', 'latin1');   // a named encoding is what PowerShell does with the text: the code page has no check mark
  s.run("$e='default'; (Get-Content u.txt) | Set-Content u.txt -Encoding $e"); assert.deepEqual(bytes('u.txt'), asked, 'an encoding in a variable'); writeFileSync(join(s.top, 'u.txt'), text);
  s.run('(Get-Content u.txt) | Out-File u.txt -Encoding default'); assert.deepEqual(bytes('u.txt'), asked, 'Out-File in the code page'); writeFileSync(join(s.top, 'u.txt'), text);
  s.run("(Get-Content u.txt) -replace 'z;z','y' | Set-Content u.txt -Encoding utf8");
  assert.equal(bytes('u.txt').toString('utf8'), '\ufeffGr\u00fc\u00dfe \u2713\r\n');
});

test('patched: more lines for a UTF-16 file stay UTF-16, for a UTF-8 file UTF-8', { skip }, t => {
  const s = shell(t, Patched), put = name => writeFileSync(join(s.top, name), Buffer.from('\ufeffone\r\n', 'utf16le')), text = name => readFileSync(join(s.top, name)).toString('utf16le');
  mkdirSync(join(s.top, 'my logs'));
  for (const [name, command] of [['a.log', "'\u00e9' >> a.log"], ['b.log', "'\u00e9' | Out-File -Append b.log"], ['c.log', "'\u00e9' | Tee-Object -FilePath 'c.log' -Append"], ['my logs/d.log', "'\u00e9' >> 'my logs/d.log'"]]) { put(name); s.run(command); assert.equal(text(name), '\ufeffone\r\n\u00e9\r\n', command); }
  writeFileSync(join(s.top, 'e.log'), 'one\r\n'); s.run("'\u00e9' >> e.log"); assert.equal(readFileSync(join(s.top, 'e.log'), 'utf8'), 'one\r\n\u00e9\r\n');
});
test('patched: a command near the limit of Windows still runs, as it did before', { skip }, t => {
  const s = shell(t, Patched);
  for (const n of [29000, 32300]) { const command = '$x = 1 # ' + 'a'.repeat(n) + '\nWrite-Output ran'; assert.equal(s.run(command).out, 'ran', String(n)); assert.equal(argv(Patched, command).at(-1).includes('__strata_end $?'), n === 29000); }
});

test('patched: a folder with [ ] is the real one, and without it nothing runs', { skip }, t => {
  const s = shell(t, Patched), where = '(Get-Location).ProviderPath';
  for (const name of ['shop [1]', "it's \u2019[2]"]) { const own = join(s.top, name); mkdirSync(own); assert.equal(s.run(where, own).out, own); }
  const line = argv(Patched, 'Write-Output ran', join(s.top, 'gone [3]')), r = spawnSync(line[0], line.slice(1), { cwd: s.top, encoding: 'utf8', windowsHide: true });
  assert.equal(r.status, 1); assert.doesNotMatch(r.stdout, /ran/);
});

test('patched: what the command line holds, on every system', () => {
  const text = (command, path = POWERSHELL, workdir = '/work/shop') => argv(Patched, command, workdir, path).at(-1);
  assert.ok(text('a\nb').endsWith(' a\nb\n;__strata_end $? $LASTEXITCODE') && !text('a\nb').split(' a\nb')[0].includes('\n'), 'our text stands on line 1');
  assert.doesNotMatch(text('Get-Content x', 'pwsh'), /PSDefaultParameterValues|STRATA_SHELL/, 'PowerShell 7 already uses UTF-8'); assert.ok(!('STRATA_SHELL' in environment(Patched, 'pwsh')));
  assert.match(environment(Patched).STRATA_SHELL, /^\$__strata=.*function Get-Content\{.*function Set-Content\{/); for (const c of ['node a.js', 'gc x | sc x', '. ./fix.ps1']) assert.ok(text(c).includes('.([scriptblock]::Create($env:STRATA_SHELL))') && text(c).length < 2000, 'every command gets the functions, and none of them on the line: ' + c);
  assert.doesNotMatch(text('x').split(' x\n')[0], /(?:Set|Get|New|Clear)-Variable|Out-(?:Null|String)|Write-|New-Object|Add-Type/, 'no cmdlet that loads a module before the command: a quarter of a second');
  assert.doesNotMatch(text('x'), /Set-Location/); assert.match(text('x', 'pwsh', "/work/it's [1]"), /Set-Location -LiteralPath '[^']*it''s \[1\]' -ErrorAction Stop;/);
});
test('patched: the shared console is set once, only for a sandboxed command and only on Windows', () => {
  const ran = [], Class = load(patchedShellSource(original), ran), run = mode => argv(Class, 'x', tmpdir(), POWERSHELL, mode ? { sandboxPolicy: { mode } } : {});
  run(); run('danger-full-access'); assert.equal(ran.length, 0);
  run('read-only'); run('read-only'); assert.deepEqual(ran.map(r => r.slice(0, 2)), process.platform === 'win32' ? [['chcp.com', ['65001']]] : []);
});

function staged(t, { source = original, manifest = { name: '@deepseek-ai/dsh-pwsh-local', version: '0.2.1-alpha.3' } } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'strata-harness-shell-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const file = join(root, HARNESS_SHELL_PATCH.file);
  mkdirSync(join(file, '..'), { recursive: true });
  writeFileSync(file, source); writeFileSync(join(root, 'node_modules', '@deepseek-ai', 'dsh-pwsh-local', 'package.json'), JSON.stringify(manifest));
  return { root, file };
}
test('staging patches the copy once and records it; another version, other bytes, a link or a second run refuse', t => {
  const f = staged(t), provenance = patchStagedHarnessShell(f.root);
  assert.deepEqual(provenance, { ...HARNESS_SHELL_PATCH, afterSha256: sha256(readFileSync(f.file)) });
  assert.equal(readFileSync(f.file, 'utf8'), patchedShellSource(original));
  assert.throws(() => patchStagedHarnessShell(f.root), /unexpected lib\/index\.js SHA-256/, 'a second run');
  assert.equal(sha256(readFileSync(f.file)), provenance.afterSha256, 'a second run changes nothing');
  assert.throws(() => patchStagedHarnessShell(staged(t, { manifest: { name: '@deepseek-ai/dsh-pwsh-local', version: '0.2.2-rc.3' } }).root), /expected @deepseek-ai\/dsh-pwsh-local 0\.2\.1-alpha\.3/);
  assert.throws(() => patchStagedHarnessShell(staged(t, { source: original + '\n' }).root), /unexpected lib\/index\.js SHA-256/);
  const l = staged(t);
  linkSync(l.file, l.file + '.other');
  assert.throws(() => patchStagedHarnessShell(l.root), /expected an unlinked staged module/);
  assert.equal(readFileSync(l.file, 'utf8'), original, 'nothing written when it refuses');
});
