// Set-Content and Add-Content of the shell patch (app/desktop/scripts/harness-shell-command.mjs) wrote the files themselves, and every review found text
// that was lost. Now PowerShell's own cmdlet writes, and PowerShell itself is the judge: helpers/shell-judge.ps1 runs random commands with and without us.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { POWERSHELL, Patched, Shipped, environment, shell, skip } from './helpers/shell-patch.mjs';

/** `node:test` runs the parts one after the other; each PowerShell judges its commands in a folder of its own. */
for (const from of [1, 51]) test(`the judge: 50 random commands from ${from} write the same text, errors and output as PowerShell's own cmdlets`, { skip }, t => {
  const dir = mkdtempSync(join(realpathSync.native(tmpdir()), 'strata-shell-judge-')); t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 5 }));
  const r = spawnSync(POWERSHELL, ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', fileURLToPath(new URL('./helpers/shell-judge.ps1', import.meta.url)), '-Dir', dir, '-From', String(from), '-Count', '50'],
    { env: { ...process.env, ...environment(Patched) }, encoding: 'utf8', timeout: 110000, windowsHide: true, maxBuffer: 1 << 26 });
  assert.match(r.stdout, new RegExp(`JUDGED 50 commands from ${from}, 0 different`), r.stdout.split(/\r?\n/).filter(l => l && !l.startsWith('What if')).join('\n') + r.stderr);
});

test('our text in the shell only looks at files: nothing in it opens one for writing, empties, copies or deletes one', () => {
  const text = environment(Patched).STRATA_SHELL, opened = text.match(/\[IO\.File\]::(?!Exists)\w+\([^)]*\)|FileStream|SetLength|\.IsReadOnly/g);
  assert.deepEqual(opened, ["[IO.File]::Open($f,'Open','Read','ReadWrite,Delete')"]);
  assert.doesNotMatch(text, /\.Write\(|WriteAll|AppendAll|(?:Clear|Remove|Move|Copy|New|Rename|Set)-Item|Out-File|Clear-Content|-Value \$null|>/i);
  assert.equal(text.match(/GetSteppablePipeline/g).length, 1, 'the cmdlet of PowerShell writes');
});

/** A shell in a folder with these files. */
function rig(t, files = {}, Class = Patched) {
  const s = shell(t, Class), at = f => join(s.top, f), put = (f, bytes) => { mkdirSync(join(at(f), '..'), { recursive: true }); writeFileSync(at(f), bytes); };
  for (const [f, bytes] of Object.entries(files)) put(f, bytes);
  return { ...s, bytes: f => readFileSync(at(f)), text: f => readFileSync(at(f), 'utf8') };
}
const old = text => Buffer.from(text, 'latin1');

test('a letter that the old code page lacks is told with the file and the way out, also beside an error for another file', { skip }, t => {
  const s = rig(t, { 'a.cs': old('\u00fc\r\n'), 'b.cs': old('\u00fc\r\n'), 'ro.cs': old('\u00fc\r\n') }), LOST = "'. Another sign stands there now. To keep it, read the file, then write the whole text with Set-Content -Encoding utf8.]", HEAD = ': the old Windows code page of this file has no \'';
  const cpFallback = ch => Buffer.from(s.run(`[Convert]::ToBase64String([Text.Encoding]::Default.GetBytes([char]0x${ch.codePointAt(0).toString(16)}))`).out, 'base64').toString('latin1');
  const arrow = cpFallback('\u2192'), check = cpFallback('\u2713');
  assert.equal(s.run("'x', '\u00e4 \u2192', '\u2713' | Set-Content a.cs").out, '[a.cs' + HEAD + '\u2192' + LOST); assert.equal(s.bytes('a.cs').toString('latin1'), `x\r\n\u00e4 ${arrow}\r\n${check}\r\n`);
  assert.equal(s.run("Add-Content b.cs '\ud83d\ude00'").out, '[b.cs' + HEAD + '\ud83d\ude00' + LOST, 'a whole sign'); assert.equal(s.run("$x = Set-Content b.cs '\u2192'; \"$($null -eq $x)\"").out, '[b.cs' + HEAD + "\u2192'. It is UTF-8 now.]\nTrue"); assert.equal(s.text('b.cs'), '\u2192\r\n');
  assert.equal(s.run("Add-Content a.cs, ro.cs, a.cs '\u2192' 2>$null").out, '[a.cs, ro.cs, a.cs' + HEAD + '\u2192' + LOST); assert.equal(s.bytes('ro.cs').toString('latin1'), `\u00fc\r\n${arrow}\r\n`); writeFileSync(join(s.top, 'ro.cs'), old('\u00fc\r\n'));
  const r = s.run("attrib +r ro.cs; Set-Content ro.cs '\u2192' 2>$null; 'a', '\u2192' | Add-Content ro.cs 2>$null; 'a', '\u2192' | Set-Content ro.cs 2>$null; Set-Content a.cs '\u2713' -WhatIf; attrib -r ro.cs"); assert.doesNotMatch(r.out, /code page/, 'nothing was written'); assert.deepEqual(s.bytes('ro.cs'), old('\u00fc\r\n'));
  for (const f of ['ro.cs', 'rp.cs', 'o.cs']) writeFileSync(join(s.top, f), old('\u00fc\r\n')); mkdirSync(join(s.top, 'sub'));
  assert.equal(s.run("attrib +r ro.cs; attrib +r rp.cs; Add-Content ro.cs, rp.cs '\u2192' 2>$null; 'a', '\u2192' | Add-Content ro.cs, rp.cs 2>$null; attrib -r ro.cs; attrib -r rp.cs").out, '', 'two files, and none was written');
  for (const [i, c] of ["Add-Content no/x.cs, no/y.cs, o.cs '\u2192'", "Add-Content sub, o.cs '\u2192'", "'a', 'b', '\u2192' | Add-Content sub, o.cs"].entries()) { assert.equal(s.run(c + ' 2>$null').out, '[o.cs' + HEAD + '\u2192' + LOST, c); assert.equal(s.bytes('o.cs').toString('latin1').split(arrow).length - 1, i + 1); }
  assert.equal(s.run("Add-Content b.cs '\u0101 \u221e' -Encoding Default; Set-Content none*.cs, ro.cs '\u2192' 2>$null").out, '[ro.cs' + HEAD + "\u2192'. It is UTF-8 now.]", 'who names the encoding gets it, and beside a pattern without a match it is told too');
  writeFileSync(join(s.top, 'c.cs'), old('\u00fc\r\n')); s.run("Add-Content c.cs '\u2192'; $t = @(Get-Content c.cs)[0]; Set-Content c.cs $t, '\u2192' -Encoding utf8"); assert.equal(s.text('c.cs'), '\ufeff\u00fc\r\n\u2192\r\n', 'the way out is right');
});
test('a file that is held or locked in part: the error is told at once and once, not for each line, and $? is false, as by PowerShell alone', { skip }, t => {
  const s = rig(t, { 'f.txt': 'x\r\n' }), held = (access, more, end = '') => "$s = [IO.File]::Open(\"$PWD\\f.txt\", 'Open', '" + access + "', 'ReadWrite'); $s.Lock(5000, 1000000); $Error.Clear(); foreach ($i in 1) { 1..4000 | ForEach-Object { " + end + "\"line $_\" } | Add-Content f.txt" + more + ' }; "$? $($Error.Count)"; $s.Dispose()', errors = r => r.err.split('FullyQualifiedErrorId').length - 1, words = r => r.err.replace(/\s+/g, ' ');   // 5.1 breaks the line at the width of the window: where, depends on the length of the folder
  for (const more of ['', ' -Encoding utf8']) {
    let r = s.run(held('Read', more)); assert.equal(r.out, 'False 1', more); assert.match(words(r), /being used by another/); assert.equal(errors(r), 1, 'cannot be opened');
    r = s.run(held('Write', more, 'if ($_ -eq 3999) { break }; ')); assert.match(words(r), /locked a portion/, 'told although a break ends the pipe before its end'); assert.ok(errors(r) < (more ? 100 : 4), errors(r) + ' errors for 4000 lines');   // 5.1 itself: one for each full buffer
    assert.match(s.run("try { " + held('Write', more + ' -ErrorAction Stop') + " } catch { \"caught $_\" }").out, /^caught The process cannot[^\n]+locked a portion/);
  }
  assert.equal(s.run("$Error.Clear(); [byte]65, [byte]66, 'x', [byte]67 | Set-Content b.bin -Encoding Byte 2>$null; \"$? $($Error.Count)\"").out, 'False 1'); assert.equal(s.text('b.bin'), 'ABC');
});
test('one call has one encoding: lines for files of different kinds are told, UTF-16 beside plain text too', { skip }, t => {
  const wide = Buffer.from('\ufeff\u00fc\r\n', 'utf16le'), s = rig(t, { 'plain.txt': 'x\r\n', 'wide.txt': wide, 'old.txt': old('\u00fc\r\n') }), TOLD = '[These files need different encodings; all got UTF-8. Write to one file at a time.]';
  assert.equal(s.run('Add-Content plain.txt, wide.txt n').out, TOLD); assert.equal(s.text('plain.txt'), 'x\r\nn\r\n');
  assert.equal(s.run("Add-Content plain.txt, old.txt '\u00e4'").out, '', 'plain text is no other kind'); assert.deepEqual(s.bytes('old.txt'), old('\u00fc\r\n\u00e4\r\n'));
  assert.equal(s.run("Set-Content *.txt '\u00e4 \u2713'").out, '', 'the old text goes anyway'); for (const f of ['plain.txt', 'wide.txt', 'old.txt']) assert.equal(s.text(f), '\u00e4 \u2713\r\n', f);
  writeFileSync(join(s.top, 'old.txt'), old('\u00fc\r\n')); assert.equal(s.run("'a \u00fc' | Set-Content old.txt, new.json").out, ''); for (const f of ['old.txt', 'new.json']) assert.equal(s.text(f), 'a \u00fc\r\n', f + ': a new file never gets the old code page');
  assert.equal(s.run("Set-Content a.ps1, a.txt \"'\u00fc'\"").out, TOLD, 'the script needs a mark, the other file none'); assert.equal(s.run("'a', 'b', '\u00fc', '\u00e4' | Set-Content a.ps1, a.txt").out, TOLD, 'by the pipe with its first letter, once');
  for (const c of ["Set-Content b.ps1, b.txt plain", "'a', 'b' | Add-Content *.* -Exclude wide.txt", "Set-Content a.ps1, a.txt '\u00fc' -WhatIf", 'Add-Content wide.txt, old.txt x -WhatIf']) assert.doesNotMatch(s.run(c).out, /different encodings/, c + ': plain text is the same everywhere, or nothing is written');
  const m = rig(t, { 'a.json': '\ufeff{}\r\n', 'b.json': '{}\r\n', 's.ps1': "'x'\r\n", 'm.ps1': "\ufeff'\u00fc'\r\n", 'w.txt': '\ufeff\u00fc\r\n', 'p.txt': 'x\r\n', 'q.txt': 'x\r\n', 'wide.txt': wide });
  assert.equal(m.run("Set-Content *.json '{}'; Add-Content a.json, new.json '[]'; Set-Content w.txt, new.txt '\u00fc'; Add-Content w.txt, p.txt '\u00e4'").out, ''); assert.deepEqual(['b.json', 'new.json', 'new.txt', 'p.txt'].map(m.text), ['{}\r\n', '[]\r\n', '\u00fc\r\n', 'x\r\n\u00e4\r\n'], 'a file without a mark gets none from its neighbour: JSON.parse refuses it');
  assert.equal(m.run("Add-Content s.ps1, m.ps1 '# x'; Add-Content s.ps1, m.ps1 \"'\u00fc'\"").out, TOLD, 'a script without a mark gets lines that 5.1 reads wrong'); assert.equal(m.run("Add-Content m.ps1, q.txt \"'\u00e4'\"").out, '', 'a script with its mark beside plain text: both get UTF-8, nothing is wrong'); assert.equal(m.text('m.ps1').slice(-5), "'\u00e4'\r\n");
  assert.equal(m.run("'a', 'b' | Add-Content p.txt, wide.txt").out, TOLD, 'plain letters too spoil UTF-16, once for all lines');
});
test('a script that Set-Content writes as a whole in UTF-8 has the mark, so 5.1 reads it right; lines added to an ASCII one are in the old code page', { skip }, t => {
  const s = rig(t, { 'old.ps1': old("'\u00fc'\r\n"), 'utf8.ps1': "'\u00fc'\r\n", 'pipe.ps1': "'\u00fc'\r\n", 'add.ps1': "'x'\r\n", 'empty.ps1': '' });
  const r = s.run("Set-Content old.ps1 \"'\u00fc \u2192'\"; ./old.ps1; Set-Content utf8.ps1 \"'\u00e4'\"; ./utf8.ps1; (Get-Content pipe.ps1) -replace 'x', 'y' | Set-Content pipe.ps1; ./pipe.ps1; Add-Content add.ps1 '# plain'; Add-Content add.ps1 \"'\u00fc'\"; ./add.ps1; Add-Content empty.ps1 \"'\u00fc\u2713'\"; Add-Content empty.ps1 \"'\u2713'\"; ./empty.ps1");
  assert.deepEqual([r.code, r.err, r.out.split('\n').slice(1)], [0, '', ['\u00fc \u2192', '\u00e4', '\u00fc', 'x', '\u00fc', '\u00fc\u2713', '\u2713']]); assert.equal(r.out.split('\n')[0], "[old.ps1: the old Windows code page of this file has no '\u2192'. It is UTF-8 now.]");
  assert.deepEqual(s.bytes('add.ps1'), old("'x'\r\n# plain\r\n'\u00fc'\r\n")); assert.match(s.run("Add-Content add.ps1 '# \u2192'").out, /^\[add\.ps1: the old Windows code page of this file has no '\u2192'\. Another sign/);
});
test('in "shop [1]" the text lands in the own files, by a plain name, a full path, -LiteralPath or a pattern; a full path with a pattern is an error', { skip }, t => {
  const own = 'shop [1]', s = rig(t, Object.fromEntries(['list.txt', 'sub/list.txt', 'app/[id]/page.tsx', 'app/i/page.tsx', 'n[1].md'].map(f => [own + '/' + f, 'was\r\n']))), at = f => s.text(own + '/' + f), run = c => s.run(c, join(s.top, own));
  let r = run("'one' | Set-Content list.txt; Add-Content list.txt two; Set-Content sub/list.txt sub -Encoding ascii; Set-Content fresh.txt, 'app/`[id`]/new.tsx' new; Set-Content 'app/`[id`]/page.tsx' page; Set-Content -LiteralPath lit.txt lit; Add-Content \"$PWD\\lit.txt\" more; (Get-Content \"$PWD\\list.txt\") -join '|'");
  assert.deepEqual([r.code, r.err], [0, '']); assert.match(r.out, /-LiteralPath "\$PWD\\name\.txt"\]\none\|two$/);
  assert.deepEqual(['list.txt', 'sub/list.txt', 'fresh.txt', 'app/[id]/new.tsx', 'app/[id]/page.tsx', 'app/i/page.tsx', 'lit.txt'].map(at), ['one\r\ntwo\r\n', 'sub\r\n', 'new\r\n', 'new\r\n', 'page\r\n', 'was\r\n', 'lit\r\nmore\r\n']);
  r = run('$root = "$PWD"; cd sub; Add-Content "$root\\list.txt" three; Add-Content (Join-Path $root "list.txt").ToLower() four; Set-Content "$root/later.txt" new; Get-Content "$root\\later.txt"; Set-Content list.txt deep; Get-ChildItem .. -File -Filter l*.txt | ForEach-Object { @(Get-Content $_.FullName) + "b" | Set-Content $_.FullName }'); assert.deepEqual([r.code, r.out, r.err], [0, 'new', '']);
  assert.deepEqual(['list.txt', 'sub/list.txt', 'later.txt'].map(at), ['one\r\ntwo\r\nthree\r\nfour\r\nb\r\n', 'deep\r\n', 'new\r\nb\r\n']);
  r = run("Set-Content 'n[1].md' new; Get-Content 'n[1].md'; Set-Content *.txt all; Get-Content list.txt"); assert.deepEqual([r.code, r.out, r.err, at('fresh.txt'), at('sub/list.txt')], [0, 'new\nall', '', 'all\r\n', 'deep\r\n']);
  for (const c of ['Set-Content "$PWD\\*.txt" no', 'Get-Content "$PWD\\*.txt"', 'Get-Content gone.txt', "Set-Content 'z[1].md' no"]) { r = run(c); assert.deepEqual([r.code, r.out], [1, ''], c); assert.match(r.err, /does\s+not\s+exist/, c); } assert.equal(at('list.txt'), 'all\r\n');
});
test('a call with -Filter, -Include or -Exclude goes to the cmdlet as it came: a file with [ ] in its name is written, and no other one', { skip }, t => {
  const s = rig(t, { 'c[1].txt': 'was\r\n', 'c1.txt': 'was\r\n', 'd.txt': 'was\r\n', 'a.cs': 'a\r\n', 'b.cs': 'b\r\n', 'Program.cs': old('\u00fc\r\n') });
  let r = s.run("Set-Content -LiteralPath 'c[1].txt' one -Include *.txt; Get-Item -LiteralPath 'c[1].txt' | Add-Content -Value two -Include *.txt; Get-Item -LiteralPath 'c[1].txt' | Add-Content -Value three -Exclude *.md; Add-Content -LiteralPath 'c[1].txt' '\u00fc \u2713' -Filter *.txt; Get-Content -LiteralPath 'c[1].txt' -Include *.txt");
  assert.deepEqual([r.code, r.out, r.err], [0, 'one\ntwo\nthree\n\u00fc \u2713', '']); assert.deepEqual(['c[1].txt', 'c1.txt', 'd.txt'].map(s.text), ['one\r\ntwo\r\nthree\r\n\u00fc \u2713\r\n', 'was\r\n', 'was\r\n']);
  for (const Class of [Patched, Shipped]) for (const [c, dir] of [["Get-Content 'c[1].txt' -Exclude c*", '.'], ['Get-Content list.txt -Exclude l*', 'shop [1]']]) { const o = rig(t, { 'c[1].txt': 'own\r\n', 'shop [1]/list.txt': 'own\r\n' }, Class); r = o.run(c, join(o.top, dir)); assert.deepEqual([r.code, r.out], [1, ''], c + ': left out, so not read'); }
  const both = Object.fromEntries(['', ' -Encoding ascii'].map((more, i) => [i, "Set-Content c*.txt x -Exclude c1.txt" + more + "; Add-Content '*.txt' y -Include c*" + more + "; Get-Item -LiteralPath 'c[1].txt', c1.txt | Add-Content -Value z -Exclude c1.txt" + more]));
  const after = Class => { const o = rig(t, { 'c[1].txt': 'a\r\n', 'c1.txt': 'b\r\n', 'd.txt': 'c\r\n' }, Class); return Object.values(both).map(c => { const { out, code } = o.run(c); return [out, code, ...['c[1].txt', 'c1.txt', 'd.txt'].map(o.text)]; }); }; assert.deepEqual(after(Patched), after(Shipped), 'the same files as with the cmdlets of PowerShell alone');
  s.run("Set-Content a.cs, Program.cs '\u00e4' -Exclude Program.cs; Set-Content *.cs, Program.cs z -Include b.cs"); assert.deepEqual([s.text('a.cs'), s.text('b.cs')], ['\u00e4\r\n', 'z\r\n']); assert.deepEqual(s.bytes('Program.cs'), old('\u00fc\r\n'));
});
test('a path given as a script block sees the variables of the command, also those with the names of our parameters', { skip }, t => {
  const s = rig(t, { 'src/a.cs': 'a\r\n', 'src/b.cs': 'b\r\n', 'out/none': '' });
  const r = s.run("$path = $value = $p = $x = $name = 'out'; Get-ChildItem src | Set-Content -Path { \"$path/$value$p$x$name\" + $_.Name } -Value 'v'; Get-ChildItem src | Get-Content -Path { \"$path/outoutoutout\" + $_.Name }"); assert.deepEqual([r.code, r.out, r.err], [0, 'v\nv', '']);
  assert.deepEqual([s.text('src/a.cs'), s.text('out/outoutoutouta.cs')], ['a\r\n', 'v\r\n']);
});
test('a pattern that finds nothing, first in a list too, costs the other files neither text nor encoding, and its error names it', { skip }, t => {
  const s = rig(t, { 'a.txt': 'x\r\n', 'b.txt': 'K\u00fc \u2713\r\n', 'wide.txt': Buffer.from('\ufeff\u00fc\r\n', 'utf16le') });
  let r = s.run("Set-Content nothing*.txt, a.txt '\u00e4 \u2192'; \"$? $($Error.Count)\""); assert.equal(r.out, 'False 1'); assert.match(r.err, /specified path nothing\*\.txt does\s+not\s+exist/); assert.equal(s.text('a.txt'), '\u00e4 \u2192\r\n');
  r = s.run("Add-Content *.log, *.zip, b.txt '\u00fc' 2>$null; Add-Content b.txt, *.log '\u00e4' 2>$null; Add-Content *.log, wide.txt '\u2713' 2>$null"); assert.equal(r.out, ''); assert.equal(s.text('b.txt'), 'K\u00fc \u2713\r\n\u00fc\r\n\u00e4\r\n'); assert.equal(s.bytes('wide.txt').toString('utf16le'), '\ufeff\u00fc\r\n\u2713\r\n');
  s.run("Set-Content *.log, a.txt no -ErrorAction Stop"); assert.equal(s.text('a.txt'), '\u00e4 \u2192\r\n', 'Stop writes nothing, as in 5.1'); assert.ok(!existsSync(join(s.top, '*.log')));
});
test('a pattern that finds nothing beside a file with [ ] takes nothing from it: its text, its neighbour, the error for the pattern', { skip }, t => {
  const files = { 'c[1].txt': 'was\r\n', 'c1.txt': 'was\r\n', 'app/[id]/page.tsx': 'was\r\n', 'app/x/page.tsx': 'was\r\n' };
  for (const [c, f] of [["Set-Content 'c`[1`].txt', zz*.txt new", 'c[1].txt'], ["Set-Content zz*.txt, 'c`[1`].txt' new", 'c[1].txt'], ["Set-Content 'app/`[id`]/page.tsx', 'app/*.md' new", 'app/[id]/page.tsx'], ["Add-Content zz*.tsx, 'app/`[id`]/page.tsx' new", 'app/[id]/page.tsx'], ["'new' | Set-Content 'c`[1`].txt', zz*.txt, yy*.txt", 'c[1].txt']]) {
    const s = rig(t, files), r = s.run(c + '; "$? $($Error.Count)"'), missing = c.match(/[*]/g).length; assert.equal(r.out, 'False ' + missing, c); assert.match(r.err, /specified path [\w/]*\*\.\w+ does\s+not\s+exist/, c);
    for (const [n, b] of Object.entries(files)) assert.equal(s.text(n), n === f ? (c.startsWith('Add') ? b : '') + 'new\r\n' : b, c + ': ' + n);
  }
});
const FOLDER = 'PowerShell takes the signs [ ] in the name of this folder for a pattern, and "shop 1" beside it fits that pattern, so a command could change the wrong folder. Nothing was run. The file tools work. Rename one of the two folders to run commands here.';
const files = s => Object.fromEntries(readdirSync(s.top, { recursive: true, withFileTypes: true }).filter(e => e.isFile()).map(e => [join(e.parentPath, e.name), readFileSync(join(e.parentPath, e.name), 'latin1')]));
test('beside a folder that its name fits as a pattern no command runs in "shop [1]" or below it, and one sentence says why; without that folder all run', { skip }, t => {
  const s = rig(t, { 'shop [1]/list.txt': 'own\r\n', 'shop [1]/only/x.txt': 'own\r\n', 'shop [1]/in [2]/x.txt': 'own\r\n', 'shop 1/list.txt': 'near\r\n', "it's `[3]/x.txt": 'own\r\n', 'y[1/x.txt': 'own\r\n', 'z]/x.txt': 'own\r\n' }), before = files(s), run = (c, dir) => s.run(c, join(s.top, dir));
  // Three rounds guarded single commands, and each next reader found more of them.
  for (const dir of ['shop [1]', 'shop [1]/only', 'shop [1]/in [2]']) for (const c of ["'ran'", 'Remove-Item "$PWD\\list.txt"; Remove-Item "$PWD\\..\\list.txt"', "'x' > (Join-Path $PWD 'list.txt')", 'cd ..; Get-ChildItem "$PWD\\*.txt" | Remove-Item', 'node -v', "@'\n$PWD\n'@ | Set-Content -LiteralPath a.txt"]) assert.deepEqual(run(c, dir), { code: 1, out: FOLDER, err: '' }, dir + ': ' + c);
  assert.deepEqual(s.run("'ran'", join(s.top, 'shop [1]'), true), { code: 1, out: FOLDER, err: '' }, 'in Plan too: it would read the wrong files'); assert.deepEqual(files(s), before);
  renameSync(join(s.top, 'shop 1'), join(s.top, 'other')); mkdirSync(join(s.top, 'shop [1]', 'in 2')); assert.equal(run("'ran'", 'shop [1]/in [2]').out, FOLDER.replace('shop 1', 'in 2'), 'the lower one of two');
  for (const dir of ['shop [1]', 'shop [1]/only', "it's `[3]", 'y[1', 'z]', 'shop [1]/in 2']) assert.deepEqual(run('(Get-Location).ProviderPath', dir), { code: 0, out: join(s.top, dir), err: '' }, dir);
});
test('a name with [ ] in a command that is there and fits another thing too: nothing runs, and the sentence names the other one and the way', { skip }, t => {
  const s = rig(t, { 'app/[id]/page.tsx': 'own\r\n', 'app/i/page.tsx': 'near\r\n', 'app/i/only.tsx': 'near\r\n', 'c[1].txt': 'own\r\n', 'c1.txt': 'near\r\n', 'd1.txt': 'x\r\n', 'shop [1]/a.txt': 'own\r\n', 'shop 1/a.txt': 'near\r\n', 'lone/[slug]/p.txt': 'x\r\n' }), before = files(s), other = f => `PowerShell takes [ ] in a name for a pattern, and a name in this command also fits "${join(s.top, f)}". Nothing was run. Use -LiteralPath, or the file tools.`;
  for (const [c, f] of [["Remove-Item 'app/[id]/page.tsx'", 'app/i/page.tsx'], ['Remove-Item "$PWD\\app\\[id]\\page.tsx"', 'app/i/page.tsx'], [`ri "${join(s.top, 'app/[id]/page.tsx')}"`, 'app/i/page.tsx'], ["Remove-Item `\n'app/[id]/only.tsx'", 'app/i/only.tsx'], ["'x' > c[1].txt", 'c1.txt'], ["$p = 'c[1].txt'; Remove-Item $p", 'c1.txt'], ["Get-Content 'c[1].txt'", 'c1.txt'], ["cd app; Remove-Item '[id]/page.tsx'", 'app/i/page.tsx'], ["cd 'shop [1]'; Remove-Item a.txt", 'shop 1'],
    ["Copy-Item -Destination d.txt -Path 'c[1].txt'", 'c1.txt'], ["Get-Item -LiteralPath d1.txt; Remove-Item 'c[1].txt'", 'c1.txt']]) assert.deepEqual(s.run("'ran'; " + c), { code: 1, out: other(f), err: '' }, c);
  assert.deepEqual(files(s), before);
  const r = s.run("Set-Content 'lone/[slug]/p.txt' new; Set-Content 'lone/[slug]/n.txt' made; [int]$n = @(1, 2)[1]; $n; Get-Content 'd[0-9].txt'; Get-Content 'app/`[id`]/page.tsx'; Copy-Item c1.txt -Destination 'app/[id]/only.tsx'; Remove-Item -Force -LiteralPath `\n'c[1].txt', 'app/[id]/page.tsx'; @'\nRemove-Item 'shop [1]'\n'@ | Set-Content n.md"); assert.deepEqual([r.code, r.out, r.err], [0, '2\nx\nown', '']);
  assert.deepEqual(['lone/[slug]/p.txt', 'lone/[slug]/n.txt', 'app/[id]/only.tsx', 'n.md', 'app/i/page.tsx', 'c1.txt'].map(s.text), ['new\r\n', 'made\r\n', 'near\r\n', "Remove-Item 'shop [1]'\r\n", 'near\r\n', 'near\r\n']); assert.ok(!existsSync(join(s.top, 'c[1].txt')) && !existsSync(join(s.top, 'app/[id]/page.tsx')));
});
test('a long log is not read again for each line that is added', { skip }, t => {
  const s = rig(t, { 'log.txt': 'a'.repeat(6 << 20) + '\r\n', 'old.txt': old('\u00fc\r\n'), 'plain.ps1': "'x'\r\n" }), seen = f => `$__strata["$PWD\\${f}"][0] -eq (__strata_stamp "$PWD\\${f}"); $__strata["$PWD\\${f}"][1]`;
  assert.equal(s.run(['log.txt', 'old.txt', 'plain.ps1'].map(f => "Add-Content " + f + " '\u00e4 1'; Add-Content " + f + " '\u00e4 2'; " + seen(f)).join('; ')).out, 'True\nutf8\nTrue\nold\nTrue\nold', 'what the file is now is known after a write');
  assert.match(s.bytes('log.txt').subarray(-200).toString('utf8'), /\u00e4 1\r\n\u00e4 2\r\n$/); assert.deepEqual(s.bytes('plain.ps1'), old("'x'\r\n\u00e4 1\r\n\u00e4 2\r\n"));
});
