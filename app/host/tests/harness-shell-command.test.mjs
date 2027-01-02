// AV-clean Harness shell patch (strata-pwsh-command-v13, #12270):
// - Zero AMSI/AV triggers (no OutputEncoding preamble, no STRATA_SHELL stager, no [scriptblock]::Create,
//   no LanguageMode check, no NonPublic DisposingEvent reflection, no cmdlet shadowing, no ExecutionPolicy Bypass).
// - Direct-Exec & cmd.exe fast-path for standard CLI tools + optional STRATA_AGENT_SHELL (auto | git-bash | cmd).
// - Pure-JS [ ] wildcard collision guard BEFORE spawn (zero PowerShell spawns on collision).
// - Accurate exit codes and line numbers when PowerShell IS used.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, linkSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { HARNESS_SHELL_PATCH, patchStagedHarnessShell, patchedShellSource } from '../../desktop/scripts/harness-shell-command.mjs';
import { POWERSHELL, Patched, Shipped, argv, environment, load, original, shell, skip } from './helpers/shell-patch.mjs';

const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const NOTE = '[a program in this command ended with exit code 7]', CUT = '[a program in this command was stopped before its end; its exit code is not known]';

test('the pinned source and the v13 patch: one exact place for every edit, zero AMSI triggers, and a mismatch refuses', () => {
  assert.equal(sha256(Buffer.from(original)), HARNESS_SHELL_PATCH.beforeSha256, 'the fixture is the pinned file');
  const patched = patchedShellSource(original);
  assert.throws(() => patchedShellSource(patched), /expected exactly one/, 'a second application refuses');
  assert.throws(() => patchedShellSource(original.replace('${ENCODING_PREAMBLE}${spec.command}', '${spec.command}')), /expected exactly one/, 'a missing text refuses');
  assert.match(patched, /const ENCODING_PREAMBLE = "";/, 'ENCODING_PREAMBLE export stays defined as empty string so dsh-terminal-bash injects zero OutputEncoding');
  for (const forbidden of [
    /\[Console\]::OutputEncoding/i,
    /\$OutputEncoding\s*=/i,
    /STRATA_SHELL/,
    /\[scriptblock\]::Create/i,
    /ExecutionContext\.SessionState\.LanguageMode/i,
    /DisposingEvent/i,
    /NonPublic,Instance/i,
    /PSDefaultParameterValues/i,
    /ExecutionPolicy\s+Bypass/i,
    /-EncodedCommand/i,
  ]) {
    assert.doesNotMatch(patched, forbidden, `v13 patched dsh-pwsh-local must not contain ${forbidden}`);
  }
});

test('unpatched (the bug): exit code 7 is 1 or nothing, a warning is a failure', { skip }, t => {
  const s = shell(t, Shipped);
  assert.equal(s.run('node seven.cjs').code, 1);
  assert.deepEqual(s.run('node seven.cjs; Write-Output finished'), { code: 0, out: 'out\nfinished', err: '', argv: s.run('node seven.cjs; Write-Output finished').argv });
  assert.equal(s.run('node warn.cjs 2>&1').code, 1);
});

const ends = [
  ['a red program (direct-exec)', 'node seven.cjs', 7, 'out'],
  ['a red program in a pipe', 'node seven.cjs | Select-Object -Last 1', 7, 'out'],
  ['the last program of a pipe', 'node warn.cjs 2>$null | node seven.cjs', 7, 'out'],
  ['an assignment', '$x = node seven.cjs', 7, ''],
  ['a red program, then a cmdlet', 'node seven.cjs; Write-Output finished', 0, `out\nfinished\n${NOTE}`],
  ['a red program in brackets', '(node seven.cjs)', 0, `out\n${NOTE}`],
  ['a red program, then a red cmdlet', 'node seven.cjs; Get-Item nope', 7, 'out'],
  ['a warning (direct-exec)', 'node warn.cjs', 0, 'built'],
  ['a warning with 2>&1', 'node warn.cjs 2>&1', 0, 'built'],
  ['red with 2>&1', 'node seven.cjs 2>&1', 7, 'out'],
  ['exit 3', 'exit 3', 3, ''],
  ['throw', "throw 'x'", 1, ''],
  ['a cmdlet', 'Get-Item nope', 1, ''],
  ['a good program, then a red cmdlet', 'node warn.cjs; Get-Item nope', 1, 'built'],
  ['a program that is not there', 'nosuchprogram', 1, ''],
  ['a clean cmdlet', 'Write-Output fine', 0, 'fine'],
  ['Select-Object -First stops the program', 'node many.cjs | Select-Object -First 1', 0, `row 0\n${CUT}`],
  ['that, then a red cmdlet', 'node many.cjs | Select-Object -First 1; Get-Item nope', 1, `row 0\n${CUT}`],
  ['a red test that is cut off does not look green', 'node manyred.cjs | Select-Object -First 1', 0, `row 0\n${CUT}`],
  ['cut over two lines', 'node many.cjs | Select-Object `\n -First 1', 0, `row 0\n${CUT}`],
  ['-1 with words that only look like -First', 'node -e "process.exit(-1)" | Select-Object -Last 5 | Out-File -FilePath o.txt', 4294967295, ''],
  ['a program that really ends with -1', 'node -e "process.exit(-1)"', 4294967295, ''],
  ['strict mode', 'Set-StrictMode -Version Latest; Write-Output a', 0, 'a'],
  ['a comment at the end', 'node seven.cjs # done', 7, 'out'],
  ['a backtick at the end', 'node seven.cjs `', 7, 'out'],
  ['a text over two lines', "@'\nhere\n'@", 0, 'here'],
];
for (let i = 0; i < 4; i++) test(`patched: how a command ended (${i + 1} of 4)`, { skip }, async t => {
  const s = shell(t, Patched);
  for (const [name, command, code, out] of ends.filter((_, k) => k % 4 === i)) await t.test(name, () => { const r = s.run(command); assert.deepEqual([r.code, r.out], [code, out], r.err); });
});

test('patched: Direct-Exec and cmd.exe fast-path avoid spawning powershell.exe for standard CLI tools (#12270)', { skip }, t => {
  const s = shell(t, Patched);
  const direct = argv(Patched, 'node seven.cjs', s.top, POWERSHELL);
  assert.match(direct[0], /node(?:\.exe)?$/i, 'node seven.cjs executes node directly without powershell.exe');
  assert.deepEqual(direct.slice(1), ['seven.cjs']);
  const cmdShim = argv(Patched, 'npm --version', s.top, POWERSHELL);
  assert.match(cmdShim[0], /cmd\.exe$/i, 'npm.cmd runs through cmd.exe cleanly without ExecutionPolicy Bypass');
  const cmdChain = argv(Patched, 'node -e "console.log(1)" && node -e "console.log(2)"', s.top, POWERSHELL);
  assert.match(cmdChain[0], /cmd\.exe$/i, 'simple && chain routes through cmd.exe');
  const psCmd = argv(Patched, 'Get-ChildItem | Select-Object -First 2', s.top, POWERSHELL);
  assert.equal(psCmd[0], POWERSHELL, 'PowerShell cmdlets still route to PowerShell');
  const forcedCmd = argv(Patched, 'echo hello', s.top, POWERSHELL, { env: { STRATA_AGENT_SHELL: 'cmd' } });
  assert.match(forcedCmd[0], /cmd\.exe$/i, 'STRATA_AGENT_SHELL=cmd forces cmd.exe');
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
  const s = shell(t, Patched), r = s.run("1..3 | ForEach-Object { Write-Error \"no $_\" }; Write-Output ok"); assert.deepEqual([r.code, r.out], [0, 'ok']); assert.ok(r.err.length < 1800, r.err); assert.doesNotMatch(r.err, /OutputEncoding|function/); assert.equal(r.err.match(/^;.* : no \d$/gm).length, 3);
  for (const [command, code, out] of [["Write-Error 'a'", 1, ''], ["Write-Error 'a' # end", 1, ''], ["node seven.cjs; Write-Error 'a'", 7, 'out'], ["Write-Error 'a'; exit 4", 4, ''], ["$x = 1; Write-Error 'a'; $x", 0, '1']]) { const r = s.run(command); assert.deepEqual([r.code, r.out], [code, out], command); }
});
test('patched: a program that is not there is told also when more follows it, unless the command deals with it', { skip }, t => {
  const s = shell(t, Patched), GONE = NOTE.replace('7', '127');
  for (const [command, out] of [['nosuch run; $x = 1', GONE], ["nosuch run 2>&1; 'done'", 'done\n' + GONE], ["nosuch run; node seven.cjs; 'done'", 'out\ndone\n' + NOTE], ["nosuch run; node warn.cjs 2>$null; 'done'", 'built\ndone'], ["try { nosuch } catch { 'other way' }", 'other way'], ["if (Get-Command nosuch -ErrorAction SilentlyContinue) { 1 }; Get-Item nope; 'x'", 'x']]) assert.deepEqual([s.run(command).out, s.run(command).code], [out, 0], command);
});
test('Plan adds two errors of our own to each command (shipped), or none (patched)', { skip }, t => {
  assert.match(shell(t, Shipped).run('Write-Output fine', undefined, true).err, /OutputEncoding[\s\S]*OutputEncoding/, 'the bug');
  const r = shell(t, Patched).run('Write-Output fine', undefined, true);
  assert.deepEqual([r.code, r.out, r.err], [0, 'fine', '']);
});

test('patched: a command near the limit of Windows still runs', { skip }, t => {
  const s = shell(t, Patched);
  for (const n of [29000, 32300]) { const command = '$x = 1 # ' + 'a'.repeat(n) + '\nWrite-Output ran'; assert.equal(s.run(command).out, 'ran', String(n)); assert.equal(argv(Patched, command).at(-1).includes('__strata_end $?'), n === 29000); }
});

test('patched: a folder with [ ] is the real one, and without it nothing runs', { skip }, t => {
  const s = shell(t, Patched), where = '(Get-Location).ProviderPath';
  for (const name of ['shop [1]', "it's [2]"]) { const own = join(s.top, name); mkdirSync(own); assert.equal(s.run(where, own).out, own); }
  // Curly apostrophe (U+2019) is also a PowerShell quote char; verify Set-Location enters the exact directory on disk
  // (Windows PowerShell 5.1 stdout uses OEM CP437 without injecting an OutputEncoding preamble, so verify via file creation).
  const curly = join(s.top, "it's \u2019[2]");
  mkdirSync(curly);
  const cr = s.run('New-Item -ItemType File -Name arrived.txt | Out-Null', curly);
  assert.equal(cr.code, 0, cr.err);
  assert.equal(existsSync(join(curly, 'arrived.txt')), true);
  const line = argv(Patched, 'Write-Output ran', join(s.top, 'gone [3]')), r = spawnSync(line[0], line.slice(1), { cwd: s.top, encoding: 'utf8', windowsHide: true });
  assert.equal(r.status, 1); assert.doesNotMatch(r.stdout, /ran/);
});

test('patched: what the command line and environment hold, on every system (zero STRATA_SHELL / zero OutputEncoding)', () => {
  const text = (command, path = POWERSHELL, workdir = '/work/shop') => argv(Patched, command, workdir, path).at(-1);
  assert.ok(text('a\nb').endsWith(' a\nb\n;__strata_end $? $LASTEXITCODE') && !text('a\nb').split(' a\nb')[0].includes('\n'), 'our text stands on line 1');
  assert.ok(!('STRATA_SHELL' in environment(Patched, POWERSHELL)), 'no fileless STRATA_SHELL stager in env');
  assert.ok(!('STRATA_SHELL' in environment(Patched, 'pwsh')));
  assert.equal(environment(Patched).PYTHONUTF8, '1');
  assert.doesNotMatch(text('Write-Output x').split(' Write-Output x\n')[0], /OutputEncoding|scriptblock|LanguageMode|PSDefaultParameterValues|DisposingEvent|Get-Item/, 'no AMSI-triggering preamble');
  assert.doesNotMatch(text('Write-Output x'), /Set-Location/);
  assert.match(text('Write-Output x', 'pwsh', "/work/it's [1]"), /Set-Location -LiteralPath '[^']*it''s \[1\]' -ErrorAction Stop;/);
});

test('patched: the shared console is set once, only for a sandboxed command and only on Windows', () => {
  const ran = [], Class = load(patchedShellSource(original), ran), run = mode => argv(Class, 'Write-Output x', tmpdir(), POWERSHELL, mode ? { sandboxPolicy: { mode } } : {});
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
