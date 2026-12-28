// Read as UTF-8 a file in the old Windows code page lost its umlauts for good when the command wrote it back. In a folder with [ ] in its name
// Windows PowerShell said that files are not there. Both are mended or told by the shell patch (app/desktop/scripts/harness-shell-command.mjs).
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { Patched, Shipped, argv, environment, shell, skip } from './helpers/shell-patch.mjs';

const OLD = Buffer.from('M\u00fcller zahlt 5\r\nzweite Zeile\r\n', 'latin1'), NEW = Buffer.from('K\u00e4ufer \u2713\r\nzweite Zeile\r\n');
const OLD_NOW = 'M\u00fcller zahlt 5\r\ndritte Zeile\r\n', NEW_NOW = 'K\u00e4ufer \u2713\r\ndritte Zeile\r\n';
/** A shell with files; `text`: a file as UTF-8 without its mark. */
function rig(t, files = {}) {
  const s = shell(t, Patched), at = f => join(s.top, f), put = (f, bytes) => { mkdirSync(dirname(at(f)), { recursive: true }); writeFileSync(at(f), bytes); };
  for (const [f, bytes] of Object.entries(files)) put(f, bytes);
  return { ...s, at, put, bytes: f => readFileSync(at(f)), text: f => readFileSync(at(f), 'utf8').replace('\ufeff', '') };
}
/** What stands in the result when the code page of the file lacks a letter. */
const NO_LETTER = (c, f, then) => `[${f}: the old Windows code page of this file has no '${c}'. ${then}]`, LOST = 'Another sign stands there now. To keep it, read the file, then write the whole text with Set-Content -Encoding utf8.', NO_ARROW = f => NO_LETTER('\u2192', f, LOST);
const change = "(Get-Content $_.FullName) -replace 'zweite','dritte' | Set-Content $_.FullName -Encoding utf8";

test('patched: a file in the old code page keeps its letters, however the command names and writes it', { skip }, t => {
  const ways = [['p1/a.txt', "(Get-Content p1/a.txt) -replace 'zweite','dritte' | Set-Content p1/a.txt -Encoding utf8"], ['p2/a.txt', "$x = (gc .\\p2\\a.txt) -replace 'zweite','dritte'; $x > p2/a.txt"],
    ['p3/a.txt', "$f = \"$PWD\\p3\\a.txt\"; $t = Get-Content $f -Raw; Set-Content $f $t.Replace('zweite','dritte') -Encoding UTF8 -NoNewline"],
    ["b's/a.txt", "(cat 'b''s\\a.txt') -replace 'zweite','dritte' | Set-Content 'b''s\\a.txt' -Encoding utf8"], ['p5/a.txt', "cd p5; (Get-Content -Path:'a.txt') -replace 'zweite','dritte' | Out-File a.txt -Encoding utf8"]];
  const s = rig(t, Object.fromEntries(ways.map(([f]) => [f, OLD]))), r = s.run(ways.map(w => w[1]).join('\n')); assert.deepEqual([r.code, r.out], [0, ''], r.err);
  for (const [f, how] of ways) assert.equal(s.text(f), OLD_NOW, how);
  s.put('p4/a.txt', OLD); s.run("$d = 'p4'; (Get-Content \"$d\\a.txt\") -replace 'zweite','dritte' | Set-Content \"$d\\a.txt\" -Encoding utf8"); assert.equal(s.text('p4/a.txt'), OLD_NOW, 'a name that exists only while the command runs');
});
test('patched: files in the old code page and in UTF-8 in one command: each keeps its letters, also with the same name in two folders', { skip }, t => {
  const s = rig(t, { 'a.txt': OLD, "b's.txt": NEW, 'README.md': OLD, 'src/README.md': NEW });
  const r = s.run("(Get-Content a.txt) -replace 'zweite','dritte' | Set-Content a.txt -Encoding utf8; (Get-Content \"b's.txt\") -replace 'zweite','dritte' | Set-Content \"b's.txt\" -Encoding utf8; cd src; (Get-Content README.md) -replace 'zweite','dritte' | Set-Content README.md -Encoding utf8");
  assert.deepEqual([r.code, r.out], [0, '']); assert.deepEqual([s.text('a.txt'), s.text("b's.txt"), s.text('src/README.md')], [OLD_NOW, NEW_NOW, NEW_NOW]); assert.deepEqual(s.bytes('README.md'), OLD);
  s.put('a.txt', OLD); for (const f of ["b's.txt", 'src/README.md']) s.put(f, NEW);   // without the mark that the change wrote
  assert.equal(s.run('Get-Content a.txt, src/README.md -TotalCount 1').out, 'M\u00fcller zahlt 5\nK\u00e4ufer \u2713');
  assert.equal(s.run('Get-Content *.* -Include a.txt, b*.txt -TotalCount 1').out, 'M\u00fcller zahlt 5\nK\u00e4ufer \u2713', 'one pattern for both, and only what it names');
});
for (const [name, list] of [['by a pattern', 'Get-ChildItem src -Recurse -Filter *.cs'], ['without a pattern', 'Get-ChildItem src -Recurse -File'], ['by the extension', "Get-ChildItem -Recurse | Where-Object Extension -eq '.cs'"]])
  test(`patched: a change of many files ${name}: each keeps its letters`, { skip }, t => {
    const s = rig(t, { 'src/a.cs': OLD, 'src/deep/b.cs': NEW, 'src/node_modules/c.cs': OLD, 'src/plain.cs': 'zweite' });
    const r = s.run(`${list} | ForEach-Object { ${change} }`); assert.deepEqual([r.code, r.out], [0, ''], r.err);
    assert.deepEqual(['a.cs', 'deep/b.cs', 'node_modules/c.cs', 'plain.cs'].map(f => s.text('src/' + f)), [OLD_NOW, NEW_NOW, OLD_NOW, 'dritte\r\n']);
  });
test('patched: the last of 1,200 files is looked at too', { skip }, t => {
  const s = rig(t, { 'src/zz.cs': OLD }); for (let i = 0; i < 1200; i++) s.put(`src/f${i}.cs`, 'x');
  assert.equal(s.run("Get-ChildItem src -Filter *.cs | ForEach-Object { $t = Get-Content $_.FullName -Raw; if ($t -match 'zweite') { Set-Content $_.FullName ($t -replace 'zweite','dritte') -Encoding utf8 -NoNewline } }").code, 0); assert.equal(s.text('src/zz.cs'), OLD_NOW);
});
test('patched: what counts as the old code page: half of the letters are no UTF-8; a UTF-8 file with a broken byte stays UTF-8', { skip }, t => {
  const cut = Buffer.concat([NEW, Buffer.from([0xc3]), Buffer.from(' Ende\r\n')]), s = rig(t, { 'cut.log': cut, 'late.txt': Buffer.concat([Buffer.alloc(3 << 20, 0x61), Buffer.from([0xfc, 0x62])]), 'far.txt': Buffer.concat([NEW, Buffer.alloc(3 << 20, 0x61), Buffer.from([0xc3, 0x62])]), 'quote.txt': Buffer.from('\x84Spa\xdf\x93', 'latin1'), 'wide.txt': Buffer.from('\ufeff\u00e9', 'utf16le'), 'wide2.txt': Buffer.from('\ufeff\u00e9', 'utf16le').swap16() });
  assert.deepEqual(s.run("(gc late.txt).Substring(3145728); gc far.txt -First 1; gc quote.txt; gc wide.txt; gc wide2.txt; gc cut.log").out.split('\n'), ['\u00fcb', 'K\u00e4ufer \u2713', '\u201eSpa\u00df\u201c', '\u00e9', '\u00e9', 'K\u00e4ufer \u2713', 'zweite Zeile', '\ufffd Ende']);
  s.run("(Get-Content cut.log) -replace 'zweite','dritte' | Set-Content cut.log -Encoding utf8"); assert.equal(s.text('cut.log'), NEW_NOW + '\ufffd Ende\r\n');
});
test('patched: as many good letters as broken ones: a cut UTF-8 log stays UTF-8, a sharp s before an end quote does not make one', { skip }, t => {
  const cut = Buffer.concat([Buffer.from('ok \u2713 zweite\r\n'), Buffer.from([0xe2, 0x9c])]), quote = Buffer.from('\x84Spa\xdf\x93\r\n', 'latin1'), smile = Buffer.concat([Buffer.from('gut f\u00fcr\r\n'), Buffer.from([0xf0, 0x9f, 0x98])]);
  const s = rig(t, { 'cut.log': cut, 'smile.log': smile, 'quote.txt': quote, 'more.txt': quote, 'on.log': cut, 'pl.log': Buffer.concat([Buffer.from('Pawe\u0142\r\n'), Buffer.from([0xc5, 13, 10])]) });
  assert.equal(s.run('gc pl.log -First 1').out, 'Pawe\u0142');
  assert.deepEqual(s.run("gc cut.log -First 1; gc smile.log -First 1; gc quote.txt; (gc cut.log) -replace 'zweite','dritte' | sc cut.log -Encoding utf8").out.split('\n'), ['ok \u2713 zweite', 'gut f\u00fcr', '\u201eSpa\u00df\u201c']); assert.match(s.text('cut.log'), /^ok \u2713 dritte\r\n/);   // PowerShell itself drops the cut letter at the very end
  s.run("'\u00e9' >> more.txt"); assert.deepEqual(s.bytes('more.txt'), Buffer.concat([quote, Buffer.from([0xe9, 13, 10])])); s.run("'\u00e9' >> on.log"); assert.deepEqual(s.bytes('on.log'), Buffer.concat([cut, Buffer.from('\u00e9\r\n')]));
  s.put('on.log', cut); for (const c of ['(gc on.log -First 1) -eq "ok $([char]0x2713) zweite"', '(gc quote.txt)[0] -eq [char]0x201e']) assert.equal(s.run(c, undefined, true).out, 'True', 'in Plan too');
});
test('patched: what the command does with the lines of Get-Content is its own: continue, break, throw and a line that fails', { skip }, t => {
  const s = rig(t, { 'keep.txt': 'x\r\nKEEP\r\n', 'gone.txt': 'x\r\n', 'n.txt': '10\r\n20\r\nn/a\r\n30\r\n40\r\n' }), eachLine = then => `foreach ($f in 'keep.txt','gone.txt') { Get-Content $f | ForEach-Object { if ($_ -eq 'KEEP') { ${then} } }; Remove-Item $f; "removed $f" }; 'end'`;
  assert.equal(s.run(eachLine('break')).out, 'end', 'break leaves the loop of the command'); assert.equal(s.text('keep.txt'), 'x\r\nKEEP\r\n');
  assert.equal(s.run(eachLine('continue')).out, 'removed gone.txt\nend', 'continue goes to the next file and does not delete this one'); assert.equal(s.text('keep.txt'), 'x\r\nKEEP\r\n');
  let r = s.run('$sum = 0; Get-Content n.txt | ForEach-Object { $sum += [int]$_ }; "sum $sum"'); assert.deepEqual([r.code, r.out], [0, 'sum 100'], 'the lines after a bad one still count'); assert.match(r.err, /"n\/a"/);
  r = s.run("Get-Content n.txt | ForEach-Object { if ($_ -eq 'n/a') { throw 'bad line' }; $_ }; 'after'"); assert.deepEqual([r.code, r.out], [1, '10\n20'], 'a throw ends the command'); assert.match(r.err, /bad line/);
  assert.equal(s.run("try { gc n.txt | % { if ($_ -eq '20') { throw 'bad' }; $_ } } catch { \"caught $_\" }").out, '10\ncaught bad');
});
test('patched: a function, & { }, a script block and a calculated column and a script file read as the command does', { skip }, t => {
  const s = rig(t, { 'a.cs': NEW, 'b.cs': OLD, 'c.cs': NEW, 'd.cs': NEW, 'e.cs': NEW, 'x.ps1': '(Get-Content e.cs)[0].Length; (Get-Content e.cs) | Set-Content e2.cs' }), one = f => `(Get-Content ${f}) -replace 'zweite','dritte' | Set-Content ${f} -Encoding utf8`;
  const r = s.run(`function Fix($p) { ${one('$p')} }; Fix a.cs; Fix b.cs; & { ${one('c.cs')} }; $do = { param($p) ${one('$p')} }; & $do d.cs; Get-Item e.cs | Select-Object @{n='x';e={(Get-Content $_.FullName)[0]}} | % x`);
  assert.deepEqual([r.code, r.out], [0, 'K\u00e4ufer \u2713'], r.err); assert.deepEqual(['a.cs', 'b.cs', 'c.cs', 'd.cs'].map(s.text), [NEW_NOW, OLD_NOW, NEW_NOW, NEW_NOW]);
  assert.equal(s.run('./x.ps1; (gc e.cs)[0]').out, '8\nK\u00e4ufer \u2713'); assert.deepEqual(s.bytes('e2.cs'), NEW);
  s.put('e.cs', NEW); s.put('b.cs', OLD); s.put('fix.ps1', "foreach ($f in 'e.cs','b.cs') { " + one('$f') + ' }'); s.run('./fix.ps1'); assert.deepEqual([s.text('e.cs'), s.text('b.cs')], [NEW_NOW, OLD_NOW], 'a change in a script file');
});
/** One command for many files: each step [name, what it does to the file F], F is there before as given. Returns the bytes of each as text. */
const each = (s, steps, before) => { for (const [f] of steps) s.put(f, before); const r = s.run(steps.map(([f, c]) => c.replace(/\bF\b/g, f)).join('\n')); assert.deepEqual([r.code, r.err], [0, '']); return Object.fromEntries(steps.map(([f]) => [f, s.bytes(f).toString('utf8')])); };
const allAre = (steps, want) => Object.fromEntries(steps.map(([f]) => [f, want]));
test('patched: Set-Content without -Encoding keeps the letters of what was read, whatever way the text took', { skip }, t => {
  const s = rig(t), raw = '$t = Get-Content F -Raw\n', steps = [['01', '(gc F) | sc F'], ['02', raw + 'Set-Content F @"\n$t\n"@ -NoNewline'], ['03', raw + '@"\n$t\n"@ | Set-Content F -NoNewline'], ['04', raw + '$new = @"\n$($t.Trim())\n\n"@\nSet-Content -Path F -Value $new.Replace("\x60r", "").Replace("\x60n", "\x60r\x60n") -NoNewline'], ['05', raw + 'Set-Content F "' + '$t" -NoNewline'],
    ['06', "$o = '' | Select-Object text; $o.text = Get-Content F -Raw; Set-Content F $o.text -NoNewline"], ['07', '$o = New-Object PSObject; $o | Add-Member name (Get-Content F -Raw); Set-Content F $o.name -NoNewline'], ['08', '$env:T = Get-Content F -Raw; Set-Content F $env:T -NoNewline'], ['09', "$t = ''; sv t (Get-Content F); Set-Content F $t"], ['10', "$a = ''; $a, $b = (Get-Content F -Raw), 1; Set-Content F $a -NoNewline"],
    ['11', '$w = New-Object IO.StringWriter; foreach ($l in Get-Content F) { $w.WriteLine($l) }; Set-Content F $w.ToString() -NoNewline'], ['12', "$j = @{ name = (gc F -Raw).Trim() + [Environment]::NewLine } | ConvertTo-Json | ConvertFrom-Json; Set-Content F $j.name -NoNewline"], ['13', 'function W($t) { sc F $t }; W (gc F)'], ['14', "(gc F) | ForEach-Object { $_ } | Set-Content F"], ['15', '$x = gc F -Raw; $null = ri F; foreach ($l in $x.Trim() -split "\x60r\x60n") { ac F $l }'],
    ['16', '$x = gc F -Raw; gi F | sc -Value $x -NoNewline'], ['17', "iex '(gc F) | sc F'"], ['18', '(gc F) | sc F -PassThru | Out-Null'], ['19', 'attrib +r F; (gc F) | sc F -Force; attrib -r F']];
  assert.deepEqual(each(s, steps, NEW), allAre(steps, NEW.toString('utf8')));
  assert.equal(s.run('(gc 01)[0]; gc 01 | sc new.txt').out, 'K\u00e4ufer \u2713'); assert.deepEqual(s.bytes('new.txt'), NEW);
});
test('patched: Set-Content and Add-Content without -Encoding save every sign, and a file keeps its encoding', { skip }, t => {
  const MARK = Buffer.from('\ufeffK\u00e4se\r\n'), WIDE = Buffer.from('\ufeff\u00fc\r\n', 'utf16le'), s = rig(t, { 'new.js': NEW, 'old.cs': OLD, 'sign.cs': OLD, 'mark.txt': MARK, 'wide.txt': WIDE, 'log.txt': 'a\r\n', 'd/1.txt': OLD, 'd/2.txt': NEW });
  const change = (f, to) => `(Get-Content ${f}) -replace 'zweite','${to}' | Set-Content ${f}`;
  const r = s.run(["Set-Content page.html 'Gr\u00fc\u00dfe \u2713 5 \u20ac \u2192'", "@('a \u2713', 'b') | sc list.txt", "node -e \"console.log('\u2713')\" | Set-Content said.txt", change('new.js', '\u00fcbrig'), change('old.cs', 'dr\u00fcb'), change('sign.cs', '\u2192'),
    '(gc mark.txt) | sc mark.txt', '(gc wide.txt) | sc wide.txt', "ac log.txt '\u00fc \u2713'", "ac old.cs '\u00e9'", "ac wide.txt '\u00e9'", "Get-ChildItem d/*.txt | Set-Content -Value 'n\u00fc'", "[pscustomobject]@{ n = 'J\u00fcrgen \u2713' } | Export-Csv list.csv -NoTypeInformation"].join('\n'));
  assert.deepEqual([r.code, r.out, r.err], [0, NO_ARROW('sign.cs'), '']);
  assert.deepEqual(['page.html', 'list.txt', 'said.txt', 'new.js', 'log.txt'].map(f => s.bytes(f).toString()), ['Gr\u00fc\u00dfe \u2713 5 \u20ac \u2192\r\n', 'a \u2713\r\nb\r\n', '\u2713\r\n', 'K\u00e4ufer \u2713\r\n\u00fcbrig Zeile\r\n', 'a\r\n\u00fc \u2713\r\n'], 'UTF-8 without a mark');
  const arrow = Buffer.from(s.run('[Convert]::ToBase64String([Text.Encoding]::Default.GetBytes([char]0x2192))').out, 'base64').toString('latin1');
  assert.equal(s.bytes('old.cs').toString('latin1'), 'M\u00fcller zahlt 5\r\ndr\u00fcb Zeile\r\n\u00e9\r\n'); assert.equal(s.bytes('sign.cs').toString('latin1'), `M\u00fcller zahlt 5\r\n${arrow} Zeile\r\n`, 'a sign that the code page lacks is told, for the line was written already');
  assert.deepEqual(s.bytes('mark.txt'), MARK); assert.equal(s.bytes('wide.txt').toString('utf16le'), '\ufeff\u00fc\r\n\u00e9\r\n'); assert.deepEqual([s.bytes('d/1.txt').toString('latin1'), s.text('d/2.txt'), s.text('list.csv')], ['n\u00fc\r\n', 'n\u00fc\r\n', '"n"\r\n"J\u00fcrgen \u2713"\r\n']);
});
test('patched: Set-Content does what the one of PowerShell does: errors, values, bytes, a named encoding, a script that 5.1 can read', { skip }, t => {
  const s = rig(t, { 'keep.txt': NEW, 'locked.txt': 'a' });
  const all = ["sc no/x.txt 'x' 2>$null; \"$?\"", "try { sc no/x.txt 'x' -ErrorAction Stop } catch [IO.DirectoryNotFoundException] { 'caught' }", "sc p.txt '\u00fc' -PassThru | % { $_.Length }", 'sc b.bin ([byte[]](1,2,255)) -Encoding Byte; (gc b.bin -Encoding Byte) -join 1', "sc a.txt '\u00fc' -Encoding ascii; gc a.txt",
    "@('a', $null, 1.5, [char]0xfc) | sc v.txt; (gc v.txt) -join ','", 'sc e.txt $null; (Get-Item e.txt).Length', "sc x.ps1 \"'\u00fc'.Length\"; ./x.ps1", "sc w.txt 'x' -WhatIf | Out-Null; Test-Path w.txt", "$env:X='1'; sc env:X '22'; $env:X", 'try { gc keep.txt | sc keep.txt } catch { }; (gc keep.txt)[0]'];
  assert.deepEqual(s.run(all.join('\n')).out.split('\n').filter(l => !l.startsWith('What if')), ['False', 'caught', '1', '1121255', '?', 'a,1.5,\u00fc', '0', '1', 'False', '22', 'K\u00e4ufer \u2713']);
  const r = s.run("'before'; Set-Content no/x.txt 'x'"); assert.deepEqual([r.code, r.out], [1, 'before']); assert.match(r.err, /Could not find a part[\s\S]*\+ .*'before'; Set-Content no\/x\.txt/); assert.doesNotMatch(r.err, /function|PSCmdlet/); assert.equal(r.err.split('FullyQualifiedErrorId').length, 2, 'one error');
});
test('patched: whatever writes what was read, no letter is lost', { skip }, t => {
  const both = { 'a.cs': NEW, 'b.cs': OLD }, s = rig(t, { ...both, 'x.ps1': '(gc a.cs) | sc a.cs; (gc b.cs) | sc b.cs' });
  for (const c of ['foreach ($f in "a.cs","b.cs") { $t = gc $f\n$u = $t -replace 1,2\nsc $f $u }', "$p=@{Path='a.cs'}; (gc a.cs) | sc @p; $t = if (1) { gc b.cs }; sc b.cs $t", 'function W($f, $t) { sc $f $t }; W a.cs (gc a.cs); W b.cs (gc b.cs)', "$e='utf8'; (gc b.cs) | sc c.cs -Encoding $e; (gc a.cs) | sc a.cs; (gc b.cs) | sc b.cs", 'iex (gc x.ps1 -Raw)', '. ./x.ps1; ./x.ps1', '$do = [scriptblock]::Create((gc x.ps1 -Raw)); & $do', "(gc b.cs) | sc b.cs -Encoding Default"]) {
    const r = s.run(c); assert.deepEqual([r.code, r.err], [0, ''], c); for (const [f, bytes] of Object.entries(both)) assert.deepEqual(s.bytes(f), bytes, f + ': ' + c);
  }
  assert.equal(s.text('c.cs'), OLD.toString('latin1'));
  const r = s.run(`Get-ChildItem [ab].cs | ForEach-Object { ${change}; Add-Content changes.log "changed $($_.Name)" }; Set-Content done.txt ok`); assert.deepEqual([r.code, r.out], [0, ''], r.err);
  assert.deepEqual([s.text('a.cs'), s.text('b.cs'), s.text('changes.log'), s.text('done.txt')], [NEW_NOW, OLD_NOW, 'changed a.cs\r\nchanged b.cs\r\n', 'ok\r\n']);
});
test('patched: a change with -Encoding utf8 stays right beside any note without -Encoding', { skip }, t => {
  const s = rig(t), fix = "(Get-Content F) -replace 'zweite','dritte' | Set-Content F -Encoding utf8", steps = [['01', "function Fix($p) { (Get-Content $p) -replace 'zweite','dritte' | Set-Content $p -Encoding utf8; Add-Content log.txt \"fixed $p\" }\nFix 'F'"], ['02', "$files = Get-ChildItem F | Where-Object { $_.Length -gt 3 }\nforeach ($f in $files) { " + fix + '; Add-Content log.txt "changed $f" }'],
    ['03', '$script:n = 0; ' + fix + '; $script:n++; Set-Content n.txt $script:n'], ['04', '$done = Get-ChildItem F | ForEach-Object { ' + fix + '; $_.Name }\nSet-Content done.txt $done'], ['05', '$t = @{ files = 0 }; ' + fix + '; $t.files += 1; Set-Content count.txt $t.files'], ['06', fix + '; Add-Content log.txt "in $HOME"']];
  assert.deepEqual(each(s, steps, NEW), allAre(steps, '\ufeff' + NEW_NOW));
});
test('patched: Set-Content decides for each file: old stays old, a mark stays, a new one is UTF-8, no letter becomes a question mark', { skip }, t => {
  const s = rig(t, { 'a.cs': NEW, 'b.cs': NEW, 'old.cs': OLD, 'old2.cs': OLD, 'old3.cs': OLD, 'old4.cs': OLD, 'mark.cs': Buffer.from('\ufeff' + NEW), 'wide.cs': Buffer.from('\ufeff' + NEW, 'utf16le'), 'plain.txt': 'x' });
  const r = s.run("foreach ($f in 'a.cs','b.cs') { $t = (Get-Content $f -Raw) -replace 'zweite','dritte'; if ($f -eq 'a.cs') { Set-Content $f $t -NoNewline } else { Set-Content $f $t -NoNewline -Encoding utf8 } }; foreach ($f in 'old.cs','mark.cs','wide.cs') { (gc $f) -replace 'zweite','dritte' | sc $f }; ac old2.cs '\u00e9'; ac mark.cs '\u00e9'; gc old.cs, a.cs | sc both.txt; sc old3.cs (gc a.cs)");
  assert.deepEqual([r.code, r.err], [0, '']); assert.equal(s.bytes('a.cs').toString('utf8'), NEW_NOW); assert.equal(s.bytes('b.cs').toString('utf8'), '\ufeff' + NEW_NOW); assert.equal(s.bytes('old.cs').toString('latin1'), OLD_NOW); assert.equal(s.bytes('mark.cs').toString('utf8'), '\ufeff' + NEW_NOW + '\u00e9\r\n');
  assert.equal(s.bytes('wide.cs').toString('utf16le'), '\ufeff' + NEW_NOW); assert.deepEqual(s.bytes('old2.cs'), Buffer.concat([OLD, Buffer.from([0xe9, 13, 10])])); assert.equal(s.bytes('both.txt').toString('utf8'), OLD_NOW + NEW_NOW); assert.equal(s.bytes('old3.cs').toString('utf8'), NEW_NOW, 'a whole UTF-8 text over an old file');
  assert.equal(r.out, NO_LETTER('\u2713', 'old3.cs', 'It is UTF-8 now.'));
  assert.equal(s.run("'\u00e9', '\u2713', '\u2713' | ac old4.cs; gc old4.cs | select -Last 1").out, NO_LETTER('\u2713', 'old4.cs', LOST) + '\n?', 'one line'); assert.equal(s.bytes('old4.cs').toString('latin1'), OLD.toString('latin1') + '\u00e9\r\n?\r\n?\r\n', 'what stood there stays');
  s.run("$null = gc plain.txt; sc n.txt '\u00fc'; ac n.txt '\u2713'"); assert.equal(s.bytes('n.txt').toString('utf8'), '\u00fc\r\n\u2713\r\n');
  s.put('old.cs', OLD); s.run('$t = gc old.cs -Raw; sc old.cs "$t \u2713" -NoNewline; gc old2.cs | sc copy.cs; gc old2.cs | sc plain.txt'); assert.equal(s.bytes('old.cs').toString('utf8'), OLD.toString('latin1') + ' \u2713'); for (const f of ['copy.cs', 'plain.txt']) assert.equal(s.bytes(f).toString('utf8'), s.bytes('old2.cs').toString('latin1'), 'a new file and one with plain ASCII');
  s.put('b.cs', NEW); s.run('gc b.cs -Encoding utf8 | sc given.txt -Encoding Default'); assert.equal(s.bytes('given.txt').toString('latin1'), 'K\u00e4ufer ?\r\nzweite Zeile\r\n', 'who names both encodings gets them');
});
test('patched: text that stands in a script file with a mark, as the write tool makes it, is written right, text of the command that a script or module writes too', { skip }, t => {
  const save = 'Set-Content $p $t -NoNewline', s = rig(t, { 'a.cs': NEW, 'plain.txt': 'x', 'out.txt': NEW, 'made.ps1': "\ufeffGet-Content a.cs; '\u00c4rger \u2713'", 'mix.ps1': "\ufeffSet-Content mix.txt ((Get-Content a.cs -Raw) + '\u00c4rger \u2713')", 'save.ps1': 'param($p, $t) ' + save, 'lib.ps1': 'function Save-Lib($p, $t) { ' + save + ' }', 'mod.psm1': 'function Save-Mod($p, $t) { ' + save + ' }' }), want = NEW + '\u00c4rger \u2713\r\n';
  s.run('./made.ps1 | sc out.txt; ./made.ps1 | sc new.txt; ./mix.ps1'); assert.equal(s.bytes('mix.txt').toString('utf8'), want, 'text of the script beside text that was read'); assert.equal(s.bytes('out.txt').toString('utf8'), want); assert.equal(s.bytes('new.txt').toString('utf8'), want);
  s.run('$t = gc a.cs -Raw; ./made.ps1 | sc out.txt; ./save.ps1 1.cs $t; . ./lib.ps1; Save-Lib 2.cs $t; Import-Module ./mod.psm1; Save-Mod 3.cs $t'); assert.equal(s.bytes('out.txt').toString('utf8'), want); for (const f of ['1.cs', '2.cs', '3.cs']) assert.deepEqual(s.bytes(f), NEW, f);
  const table = Buffer.from("x = 'zweite'\r\n'\u00c3\u00a4',\r\n'\u00e4'\r\n"); s.put('table.py', table); s.run("(gc table.py) -replace 'zweite','dritte' | sc table.py"); assert.equal(s.bytes('table.py').toString('utf8'), table.toString('utf8').replace('zweite', 'dritte'), 'pairs of letters that look like UTF-8 read wrong stay as they are'); s.run("sc pair.txt '\u00c3\u00a4'"); assert.equal(s.bytes('pair.txt').toString('utf8'), '\u00c3\u00a4\r\n', 'and a command that names one');
  s.put('say.cjs', "console.log('\\u201e\\u00c4\\u201c')"); s.run('node say.cjs | sc quote.txt'); assert.equal(s.bytes('quote.txt').toString('utf8'), '\u201e\u00c4\u201c\r\n', 'a capital umlaut before an end quote is no pair');
});
test('patched: a new script of PowerShell gets a mark, so 5.1 reads it right, any other file none', { skip }, t => {
  const s = rig(t, { 'plain.ps1': "'x'\r\n", 'marked.ps1': Buffer.from("\ufeff'\u00fc'\r\n") }), MARK = '\ufeff';
  assert.equal(s.run("'# a', \"'\u00fc\u2713'.Length\", '# \u00e9' | sc x.ps1; ./x.ps1; ac y.psm1 '# a'; ac plain.ps1 '# \u00fc'; ac plain.ps1 '# \u00e9'; ./plain.ps1; ac marked.ps1 '# \u00e9'; sc z.txt '\u00fc'").out, '2\nx');
  assert.equal(s.bytes('plain.ps1').toString('latin1'), "'x'\r\n# \u00fc\r\n# \u00e9\r\n", 'lines for a plain one: only the old code page is read right');
  assert.deepEqual(['x.ps1', 'y.psm1', 'marked.ps1', 'z.txt'].map(f => s.bytes(f).toString()), [MARK + "# a\r\n'\u00fc\u2713'.Length\r\n# \u00e9\r\n", MARK + '# a\r\n', MARK + "'\u00fc'\r\n# \u00e9\r\n", '\u00fc\r\n']);
});
test('patched: a file that is changed by a program between two writes is looked at again', { skip }, t => {
  const s = rig(t, { 'w.cjs': "require('fs').writeFileSync('a.txt', Buffer.from('Stra\\u00dfe\\r\\n', 'latin1'))" }); s.run("ac a.txt '\u00e9'; gc a.txt; node w.cjs; ac a.txt '\u00e9'"); assert.equal(s.bytes('a.txt').toString('latin1'), 'Stra\u00dfe\r\n\u00e9\r\n');
});
test('patched: what is no file goes to the Set-Content of PowerShell; the environment of the command and of its programs is as before', { skip }, t => {
  const s = rig(t, { 'n.txt': 'one\r\n', 'env.cjs': "console.log(Object.keys(process.env).filter(k => /strata_shell/i.test(k)).length)" });
  assert.equal(s.run("Set-Content function:Say { 'said' }; Say; sc variable:q 5; $q; sc variable:script:z 6; $z; Set-Content env:X 'of env'; $env:X; 'a','b' | sc env:X; $env:X.Length; sc n.txt -Stream z hi; gc n.txt -Stream z; gc n.txt").out, 'said\n5\n6\nof env\n1\nhi\none');
  assert.equal(s.run('node env.cjs; Test-Path env:STRATA_SHELL').out, '0\nFalse'); assert.equal(s.run('Test-Path env:STRATA_SHELL', undefined, true).out, 'False', 'in Plan too');
  assert.ok(environment(Patched).STRATA_SHELL.length < 32000, 'Windows takes no longer variable'); assert.deepEqual(environment(Patched, 'pwsh'), environment(Shipped, 'pwsh'));
});
test('patched: Set-Content does what the one of PowerShell does: errors, values, places, and what stands in the file after a break', { skip }, t => {
  const s = rig(t, { 'n.txt': 'one\r\ntwo\r\nthree\r\n' }), lines = ["1, 2.5, $true, @{a=1}, [pscustomobject]@{b=2}, $null, [xml]'<a/>', 'z' | sc 1.txt; (gc 1.txt) -join '|'", "sc 1.txt 1,$null,(2,3); ac 1.txt 'c' -NoNewline; ac 1.txt 'd'; (gc 1.txt) -join '|'", ",@('a','b') | sc 1.txt -PassThru | % { \"p$_\" }; (gc 1.txt).Count", "gc n.txt | select -First 1 | sc 1.txt; gc 1.txt", '1..5 | sc 1.txt -PassThru | select -First 2; (gc 1.txt).Count',
    "sc 1.txt, 2.txt both; 'x' | ac [12].txt; (gc 2.txt) -join '|'", "sc 1.txt, no/such/x.txt, 2.txt v 2>$null; (gc 1.txt, 2.txt) -join '|'; sc 2.txt w -Exclude 2*; gc 2.txt", "sc -LiteralPath 'x[1].txt' lit; gc -LiteralPath 'x[1].txt'", "sc 1.txt ([byte[]](65,66)) -Encoding Byte; gc 1.txt", "'k' | sc 3.txt -Encoding ascii; 'k' | sc 4.txt -Encoding unicode; ((gi 3.txt, 4.txt) | % Length) -join '|'", '@() | sc none.txt; Test-Path none.txt; $null | sc none.txt; (gi none.txt).Length',
    "sc no/such/x.txt 1 -ErrorAction SilentlyContinue; \"$?\"; try { sc no/such/x.txt 1 -ErrorAction Stop } catch [IO.DirectoryNotFoundException] { 'caught' }", "$Error.Clear(); 'x' | sc no/such/x.txt 2>$null; \"$? $($Error.Count)\"", "attrib +r n.txt; sc n.txt x 2>$null; \"$?\"; attrib -r n.txt; gc n.txt | sc n.txt 2>$null; \"$?\"; (gc n.txt).Count", '$WhatIfPreference = $true; sc n.txt x | Out-Null; $WhatIfPreference = $false; (gc n.txt).Count'];
  assert.deepEqual(s.run(lines.join('\n')).out.split('\n').filter(l => !l.startsWith('What if')), ['1|2.5|True|System.Collections.Hashtable|@{b=2}|System.Xml.XmlDocument|z', '1|2|3|cd', 'pa b', '2', 'one', '1', '2', '2', 'both|x', 'v|v', 'v', 'lit', 'AB', '3|8', 'False', '0', 'False', 'caught', 'False 1', 'False', 'False', '3', '3']);
  for (const [how, then, code] of [['throw "bad"', '', 1], ['exit 3', '', 3], ['break', '', 0]]) { s.run('ri 1.txt -ErrorAction Ignore'); assert.equal(s.run("gc n.txt | % { if ($_ -eq 'three') { " + how + ' }; $_ } | sc 1.txt' + then).code, code, how); assert.equal(s.text('1.txt'), 'one\r\ntwo\r\n', how + ': the lines before it are in the file'); }
  assert.equal(s.run("foreach ($i in 1,2) { gc n.txt | % { if ($_ -eq 'three') { continue }; $_ } | sc 1.txt }; gc 1.txt; [IO.File]::ReadAllText(\"$PWD\\1.txt\").Length; sc 1.txt free; gc 1.txt").out, 'one\ntwo\n10\nfree', 'and the file is free again');
  assert.equal(s.run("foreach ($i in 1) { 'one','two','three' | % { if ($_ -eq 'three') { break }; $_ } | sc 1.txt }; node -p \"require('fs').readFileSync('1.txt','utf8').length\"").out, '10', 'and a program sees all of it at once');
  assert.equal(s.run("sc 1.txt ([datetime]0); (gc 1.txt) -eq ([datetime]0).ToString(); ni 3.txt, 4.txt -Force | sc -Value '\u00fc'; \"$(gc 3.txt)|$(gc 4.txt)\"").out, 'True\n\u00fc|\u00fc');
  assert.equal(s.run("$Error.Clear(); sc no/such/x.txt 1 -EA 0; 'x' | sc no/such/x.txt -EA 0; try { sc no/such/x.txt 1 -EA Stop } catch {}; ac no/such/x.txt 1 -EA 0; sc no/such/x.txt 1 -EA Ignore; sc 1.txt '\u00fc'; $Error.Count").out, '4', 'each error once in $Error');
  const r = s.run("$null = gc n.txt; 'before'; Set-Content no/such/x.txt 'v'"); assert.deepEqual([r.code, r.out], [1, 'before']); assert.match(r.err, /Could not find a part of the path[\s\S]*\+ .*Set-Content no\/such\/x\.txt 'v'/); assert.equal(r.err.split('FullyQualifiedErrorId').length, 2, 'one error');
});
test('patched: Set-Content and Add-Content write a new file whose path has escaped brackets', { skip }, t => {
  const s = rig(t, { 'app/[id]/page.tsx': 'old\r\n' });
  const r = s.run("mkdir 'new/[...slug]' | Out-Null; Set-Content 'app/`[id`]/new.tsx' 'one'; \"$?\"; Add-Content -Path 'app/`[id`]/log.tsx' -Value 'line'; 'K\u00e4se \u2713' | Set-Content 'app/`[id`]/pipe.tsx' -Encoding utf8; 'a', 'b' | sc 'new/`[...slug`]/`[x`].tsx'; sc 'app/`[id`]/two.tsx', plain.txt 'both'; sc 'tick``s.txt' 'x'; sc -LiteralPath 'l`[1`].txt' 'y'");
  assert.deepEqual([r.code, r.out, r.err], [0, 'True', '']);
  assert.deepEqual(['app/[id]/new.tsx', 'app/[id]/log.tsx', 'app/[id]/pipe.tsx', 'new/[...slug]/[x].tsx', 'app/[id]/two.tsx', 'plain.txt', 'tick`s.txt', 'l`[1`].txt'].map(s.text), ['one\r\n', 'line\r\n', 'K\u00e4se \u2713\r\n', 'a\r\nb\r\n', 'both\r\n', 'both\r\n', 'x\r\n', 'y\r\n']);
});
test('patched: a path from a script block names a file for each object, and each file gets its own text once', { skip }, t => {
  const s = rig(t, { 'a.cs': OLD, 'b.cs': NEW, 'c.cs': 'x\r\n' });
  const r = s.run("Get-ChildItem *.cs | Add-Content -LiteralPath { $_.FullName } -Value '// \u00fc'; Get-ChildItem *.cs | Set-Content -Path { $_.FullName + '.bak' } -Value 'saved'; Get-ChildItem *.cs | Set-Content -Path { $_.BaseName + '.md' } -Value 'n' -Encoding ascii");
  assert.deepEqual([r.code, r.out, r.err], [0, '', '']);
  assert.deepEqual(s.bytes('a.cs'), Buffer.concat([OLD, Buffer.from('// \u00fc\r\n', 'latin1')])); assert.deepEqual(s.bytes('b.cs'), Buffer.concat([NEW, Buffer.from('// \u00fc\r\n')])); assert.equal(s.text('c.cs'), 'x\r\n// \u00fc\r\n');
  for (const f of ['a', 'b', 'c']) assert.deepEqual([s.text(f + '.cs.bak'), s.text(f + '.md')], ['saved\r\n', 'n\r\n']);
});
test('patched: in the Cyrillic code page a word before an end quote stays', { skip }, t => {
  class Russian extends Patched { spawnSpec(...given) { const spec = super.spawnSpec(...given); spec.env.STRATA_SHELL = spec.env.STRATA_SHELL.replaceAll('[Text.Encoding]::Default', '[Text.Encoding]::GetEncoding(1251)'); return spec; } }
  const s = shell(t, Russian), word = '\u00ab\u0415\u0421\u00bb, \u00ab\u0421\u0421\u0421\u0420\u00bb';
  writeFileSync(join(s.top, 'say.cjs'), `console.log(${JSON.stringify(word)})`);
  s.run('node say.cjs | sc word.txt');
  assert.equal(readFileSync(join(s.top, 'word.txt'), 'utf8'), word + '\r\n');
});
test('patched: 20,000 lines with umlauts are written in a few seconds', { skip }, t => {
  const s = rig(t), r = s.run('$x = foreach ($i in 1..20000) { "\u00fc $i" }; $s = [Diagnostics.Stopwatch]::StartNew(); $x | sc a.txt; sc b.txt $x; $s.ElapsedMilliseconds'); assert.ok(Number(r.out) < 9000, r.out + ' ms'); assert.equal(s.bytes('a.txt').length, 188894); assert.deepEqual(s.bytes('b.txt'), s.bytes('a.txt'));
});
test('patched: the command line is made at once, whatever stands in the command', t => {
  const numbers = '$m0 = 1000\n' + Array.from({ length: 20 }, (_, i) => `$m${i + 1} = $m${i} + $m${i} * 0.03`).join('\n') + '\n$t = Get-Content a.txt\nAdd-Content plan.txt "After: $m20"', fill = c => c.repeat(32000 / c.length);
  for (const [name, c, dir] of [['numbers', numbers], ['many', '$t = Get-Content a.txt\n' + Array.from({ length: 400 }, (_, i) => `$n${i} = ${i} + 1\nSet-Content out/f${i}.txt "part $n${i} of $total"`).join('\n')], ['select', fill('select ')], ['here-strings', fill("@'\n"), 'C:\\shop [1]'], ['brackets', '('.repeat(16000) + ')'.repeat(16000), 'C:\\shop [1]']]) {
    let ms = Infinity; for (let i = 0; i < 5 && ms > 20; i++) { const t0 = performance.now(); argv(Patched, c, dir, 'C:\\powershell.exe'); ms = Math.min(ms, performance.now() - t0); } assert.ok(ms < 60, name + ' took ' + Math.round(ms) + ' ms');
  }
});
test('patched: a long command keeps all of it: UTF-8 for > and for reading, the exit code, old files and the writers', { skip }, t => {
  const s = rig(t, { 'a.txt': NEW, 'old.txt': OLD }), long = then => "@'\n" + 'export type Row = { id: number; name: string };\n'.repeat(626) + "'@ > types.ts; " + then, r = s.run(long('(gc a.txt)[0]; node seven.cjs'));
  assert.deepEqual([r.code, r.out], [7, 'K\u00e4ufer \u2713\nout']); assert.match(s.text('types.ts'), /^export type Row/); assert.equal(s.bytes('types.ts')[0], 0xef);
  assert.equal(s.run(long('(gc old.txt)[0]')).out, 'M\u00fcller zahlt 5');
  s.run(long('(gc a.txt) | sc a.txt')); assert.deepEqual(s.bytes('a.txt'), NEW); s.run(long('(gc a.txt) | sc a.txt -Encoding utf8')); assert.equal(s.text('a.txt'), NEW.toString('utf8'));
});
test('patched: in Plan a named file in the old code page is shown right, and a UTF-8 file too', { skip }, t => {
  const s = rig(t, { 'src/a.txt': OLD, 'b.txt': NEW }), plan = c => s.run(c, undefined, true);
  const MUELLER = '"M$([char]0xfc)ller zahlt 5"', KAEUFER = '"K$([char]0xe4)ufer $([char]0x2713)"';   // compared inside PowerShell: the console here is not the one of the sandbox
  assert.deepEqual(plan('(gc $PWD\\src\\a.txt)[0] -eq ' + MUELLER + '; cd src; (Get-Content a.txt)[0] -eq ' + MUELLER), { code: 0, out: 'True\nTrue', err: '' }); assert.equal(plan('(gc b.txt)[0] -eq ' + KAEUFER).out, 'True');
  assert.equal(plan('gc nope.txt').code, 1);
});
test('patched: lines added to an old file have its encoding; a new file of the same command is UTF-8', { skip }, t => {
  const s = rig(t, { 'old.log': OLD, 'wide.log': Buffer.from('\ufeffone\r\n', 'utf16le') });
  s.run("'\u2713 K\u00e4ufer' > new.md; '\u2713' | Out-File next.md; '\u00e9' >> old.log");
  assert.deepEqual(s.bytes('old.log'), Buffer.concat([OLD, Buffer.from([0xe9, 13, 10])])); assert.equal(s.text('new.md'), '\u2713 K\u00e4ufer\r\n'); assert.equal(s.text('next.md'), '\u2713\r\n');
  s.put('mixed.log', Buffer.concat([Buffer.from('\ufeffStart\r\n'), Buffer.from('K\u00e4ufer\r\n', 'latin1')])); s.run("'\u2713' >> mixed.log"); assert.match(s.text('mixed.log'), /\r\n\u2713\r\n$/, 'a file with the mark of UTF-8 is one');
  s.run("'\u2713' | Tee-Object tee.md; 'x' >> old.log"); assert.equal(s.text('tee.md'), '\u2713\r\n', 'nothing becomes a question mark');
  s.run("'\u2713' > last.md; '\u2713' >> wide.log"); assert.equal(s.bytes('wide.log').toString('utf16le'), '\ufeffone\r\n\u2713\r\n'); assert.equal(s.text('last.md'), '\u2713\r\n');
});
test('patched: a command that reads nothing with Get-Content runs, whatever files it names', { skip }, t => {
  const s = rig(t, { 'old.ts': Buffer.concat([OLD, Buffer.from('type')]), 'new.ts': Buffer.concat([NEW, Buffer.from('type')]) });
  assert.equal(s.run("Select-String -Pattern 'type' -Path old.ts, new.ts > hits.txt; Write-Output 'type => shorter' old.ts new.ts > said.txt; 'ran'").out, 'ran'); assert.match(s.text('hits.txt'), /old\.ts:3:type\r\n.*new\.ts:3:type/); assert.match(s.text('said.txt'), /^type => shorter\r\n/);
});
test('patched: Get-Content does what the one of PowerShell does: errors, limits, pipes, bytes, other places', { skip }, t => {
  const s = rig(t, { 'n.txt': 'one\r\ntwo\r\nthree\r\n' });
  const all = ["gc n.txt | Select-Object -First 1", 'cat n.txt -Tail 1', '(gc n.txt -Raw).Length', '(gc n.txt -ReadCount 0).GetType().Name', "(type n.txt -ReadCount 2 | ForEach-Object { $_.Count }) -join ','", '(gc n.txt)[1].ReadCount', '(gc n.txt)[0].PSChildName', 'Get-ChildItem n.txt | Get-Content -Head 1', '(gc n.txt -Encoding Byte -TotalCount 2) -join 1',
    "$env:X='of env'; Get-Content env:X", 'try { gc nope.txt -ErrorAction Stop } catch [System.Management.Automation.ItemNotFoundException] { "caught" }', 'gc n.txt -OutVariable o | Out-Null; $o.Count', 'gc nope.txt 2>$null; "$?"', 'gc nope.txt -ErrorAction SilentlyContinue; "$?"', 'Set-StrictMode -Version Latest; gc n.txt -First 1',
    "$c='text c'; $p='text p'; gc variable:c; gc variable:p", '$Error.Clear(); gc nope.txt -ErrorAction Ignore; $Error.Count', 'gc n.txt -Wait -Tail 2 | Select-Object -First 2'];
  assert.deepEqual(s.run(all.join('\n')).out.split('\n'), ['one', 'three', '17', 'Object[]', '2,1', '2', 'n.txt', 'one', '1111110', 'of env', 'caught', '3', 'False', 'False', 'one', 'text c', 'text p', '0', 'two', 'three']);
  assert.deepEqual(s.run('Set-StrictMode -Version Latest; gc n.txt -First 1'), { code: 0, out: 'one', err: '' });
  const two = s.run('Get-Content n.txt -Raw -Tail 1'); assert.equal(two.code, 1); assert.match(two.err, /'Raw' and 'Tail'[\s\S]*\+ .*Get-Content n\.txt -Raw -Tail 1/); assert.equal(two.err.split('FullyQualifiedErrorId').length, 2);
  s.put('sub/x', ''); assert.match(s.run('Get-Content s*, n.txt -TotalCount 1').err.replace(/\s+/g, ' '), /Access to the path '.*\\\s*s\s*u\s*b' is denied/, 'a folder among the files is told');
  const r = s.run("'before'; Get-Content nope.txt"); assert.deepEqual([r.code, r.out], [1, 'before']); assert.match(r.err, /Cannot find path[\s\S]*\+ .*'before'; Get-Content nope\.txt/); assert.doesNotMatch(r.err, /function|PSCmdlet/, 'the error quotes the command, not ours');
  assert.match(s.run('Get-Content n.txt -Encoding klingon').err, /\+ .*Get-Content n\.txt -Encoding klingon/);
});
test('patched: a file that a program writes is looked at too, a locked one gives the error of PowerShell, a hidden one needs -Force', { skip }, t => {
  const s = rig(t, { 'old.log': OLD, 'hidden.log': NEW }), held = (share, then) => s.run(`$f = [IO.File]::Open("$PWD\\old.log", 'Open', 'ReadWrite', '${share}'); ${then}; $f.Dispose()`);
  assert.deepEqual(held('ReadWrite', 'gc old.log -First 1'), { code: 0, out: 'M\u00fcller zahlt 5', err: '' });
  const r = held('None', 'gc old.log'); assert.match(r.err, /being\s+used\s+by\s+another\s+process/); assert.equal(r.err.split('FullyQualifiedErrorId').length, 2, 'one error');
  assert.equal(s.run('attrib +h hidden.log; gc *.log -First 1; "--"; gc *.log -First 1 -Force').out, 'M\u00fcller zahlt 5\n--\nK\u00e4ufer \u2713\nM\u00fcller zahlt 5');
});
test('patched: in a folder with [ ] PowerShell misses files after -LiteralPath; one line names the way that works, and our functions find them', { skip }, t => {
  const s = rig(t, { 'shop [1]/enc/a.txt': 'text of a', 'made/c.txt': '' }), own = s.at('shop [1]'), NAME = /^\[The name of this folder has \[ \] in it\..+-LiteralPath "\$PWD\\name\.txt"\]/;
  const told = (c, dir = own) => /The name of this folder/.test(argv(Patched, c, dir).at(-1)), missed = "Get-Content -LiteralPath 'enc/a.txt'; Test-Path -LiteralPath:.\\enc\\a.txt; Set-Content enc/b.txt 'y'", r = s.run(missed, own);
  assert.match(r.out, NAME); assert.match(r.out, /\]\ntext of a\nFalse$/, 'PowerShell mends this itself now: take the line out'); assert.equal(s.text('shop [1]/enc/b.txt'), 'y\r\n');
  for (const c of missed.split('; ').slice(0, 2)) assert.ok(told(c), c);
  for (const c of ['Get-Content -LiteralPath "$PWD\\enc\\a.txt"', 'Get-Content enc/a.txt', "Set-Content enc/b.txt 'y'"]) assert.ok(!told(c), c); assert.ok(!told(missed, s.top), 'not in other folders');
  // In a folder with a backtick such a name is found. The line about [ ] stood there too, and was wrong.
  const tick = s.at('a`b'); mkdirSync(join(tick, 'enc'), { recursive: true }); writeFileSync(join(tick, 'enc', 'a.txt'), 'text of a\r\n'); assert.ok(!told(missed, tick)); assert.equal(s.run("Get-Content -LiteralPath 'enc/a.txt'; Test-Path -LiteralPath:.\\enc\\a.txt; Set-Content enc/b.txt 'y'; (Get-Location).ProviderPath", tick).out, 'text of a\nTrue\n' + tick); assert.equal(readFileSync(join(tick, 'enc', 'b.txt'), 'utf8'), 'y\r\n');
  assert.equal(s.run('Get-Content -LiteralPath "$PWD\\enc\\a.txt"; Set-Content -LiteralPath "$PWD\\enc\\b.txt" y; Get-Content enc/a.txt', own).out, 'text of a\ntext of a', 'the advice is right'); assert.equal(s.text('shop [1]/enc/b.txt'), 'y\r\n');
  assert.equal(s.run(`Set-Content '${s.at('made\\c.txt')}' z; Write-Output 'sc'`, own).out, 'sc', 'a full path somewhere else works, a word is no command'); assert.equal(s.text('made/c.txt'), 'z\r\n');
});
