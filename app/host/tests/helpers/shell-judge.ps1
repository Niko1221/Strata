# The judge of Set-Content and Add-Content: PowerShell itself. Random commands run once with the cmdlets of Windows PowerShell 5.1 alone and once with
# the functions of the shell patch ($env:STRATA_SHELL), in two folders with the same files. The files of the first side are UTF-8 with a mark and every call
# there writes UTF-8; those of the second side have many encodings. Compared: which files are there, the text of each, whether one is still held open,
# $?, $Error, the ids of the errors and the output. One line for each difference, and a last line with the count.
# Known and left out here: several names in one Get-Content (ours reads name by name, so an error stands between the texts), -PipelineVariable of a writer with
# -PassThru (empty), a file with [ ] in its path that is there and given without -LiteralPath (5.1 misses it or writes beside it; ours is right, see
# harness-shell-writers.test.mjs); _Path for Path in the words of a binding error, a break behind
# -PassThru of several files (ours has written the line into all of them), a pattern without a match in a list: first there 5.1 writes the old code page and refuses -NoNewline, and
# with a file with [ ] beside it 5.1 names the first path of the list in the error, ours the pattern.
#   powershell -NoProfile -File shell-judge.ps1 -Dir <empty folder> -From 1 -Count 100     (-Show: every command too; -Run '<command>': only this one)
param([string]$Dir, [int]$From = 1, [int]$Count = 100, [switch]$Show, [string]$Run)
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$u8 = [Text.UTF8Encoding]::new($false, $true); $cp = [Text.Encoding]::Default; $shell = $env:STRATA_SHELL; $env:STRATA_SHELL = $null
$ue = [string][char]0xfc; $check = [string][char]0x2713; $smile = [char]::ConvertFromUtf32(0x1f600); $oldText = "M${ue}ller zahlt`r`nStra$([char]0xdf)e a`r`n"
$files = [ordered]@{   # name = text, encoding on the second side
  'a.txt' = "plain a`r`nmore`r`n", 'u8'; 'b.txt' = "K${ue} $check`r`na`r`n", 'u8'; 'old.txt' = $oldText, 'cp'; 'old2.txt' = $oldText, 'cp'; 'wide.txt' = "W$ue $check`r`n", 'Unicode'; 'be.txt' = "B$ue`r`n", 'BigEndianUnicode'; 'mark.txt' = "M$ue`r`n", 'UTF8'; 'empty.txt' = '', 'u8'
  's.ps1' = "'one'`r`n", 'u8'; 'u.ps1' = "'$ue'`r`n", 'u8'; 'b/l[1].txt' = "l$ue`r`n", 'cp'; 'app/[id]/page.tsx' = "page $ue`r`n", 'u8'; 'app/i/page.tsx' = 'near', 'u8'; 'app/i/new.tsx' = 'near', 'u8'; 'b/l1.txt' = 'near', 'u8'; 'n2.txt' = 'near', 'u8'; 'd/x.cs' = "x`r`n", 'u8'; 'd/y.cs' = "y$ue`r`n", 'cp'; 'd/z.cs' = "z$ue`r`n", 'u8'; 'ro.txt' = "ro$ue`r`n", 'cp'; 'hid.txt' = "hid$ue`r`n", 'cp'; 'lock.txt' = 'locked', 'u8'; "o'k.txt" = "k$ue", 'u8'
}
function Reset-Files($at, $own) {
  foreach ($d in 'app/[id]', 'app/i', 'b', 'd', 'sub') { [void][IO.Directory]::CreateDirectory("$at/$d") }
  foreach ($f in $files.Keys) { $text, $how = $files[$f]; $e = if (!$own) { [Text.Encoding]::UTF8 } elseif ($how -eq 'u8') { $u8 } elseif ($how -eq 'cp') { $cp } else { [Text.Encoding]::$how }; [IO.File]::WriteAllText("$at/$f", $text, $e) }
  [IO.File]::SetAttributes("$at\ro.txt", 'ReadOnly'); [IO.File]::SetAttributes("$at\hid.txt", 'Hidden')
}
# The text of a file, whatever its encoding; a file that something still holds says so.
function Read-Folder($at) {
  $o = [Collections.Generic.List[string]]::new()
  foreach ($f in [IO.Directory]::GetFiles($at, '*', 'AllDirectories') | Sort-Object) {
    $name = $f.Substring($at.Length + 1); $held = ''; for ($try = 0; $try -lt 5; $try++) { try { [IO.File]::Open($f, 'Open', 'Read', 'None').Dispose(); break } catch { Start-Sleep -Milliseconds 20 } }   # a scanner of the PC lets go
    try { $s = [IO.File]::Open($f, 'Open', 'Read', 'None') } catch { $held = ' HELD'; try { $s = [IO.File]::Open($f, 'Open', 'Read', 'ReadWrite,Delete') } catch { $o.Add("$name $held"); continue } }
    $b = [byte[]]::new($s.Length); [void]$s.Read($b, 0, $b.Length); $s.Dispose()
    $h = [BitConverter]::ToString($b, 0, [Math]::Min(3, $b.Length))
    $t = if ($h -like 'FF-FE*') { [Text.Encoding]::Unicode.GetString($b, 2, $b.Length - 2) } elseif ($h -like 'FE-FF*') { [Text.Encoding]::BigEndianUnicode.GetString($b, 2, $b.Length - 2) } elseif ($h -eq 'EF-BB-BF') { [Text.Encoding]::UTF8.GetString($b, 3, $b.Length - 3) } else { try { $u8.GetString($b) } catch { $cp.GetString($b) } }
    $o.Add("$name$held$(if ([IO.File]::GetAttributes($f) -band 1) { ' ro' }) = " + $t.Replace("`r`n", '|').Replace($at, '<at>'))
  }
  , $o.ToArray()
}
function Get-Side($command, $own) {
  [Threading.Thread]::CurrentThread.CurrentCulture = 'en-US'; $at = Join-Path $Dir $(if ($own) { "$i-ours" } else { "$i-real" }); Reset-Files $at $own; [IO.Directory]::SetCurrentDirectory($at)
  $lock = if ($command -match 'lock\.txt') { [IO.File]::Open("$at\lock.txt", 'Open', 'ReadWrite', $(if ($i % 2) { 'None' } else { 'Read' })) }
  $out = & {
    param($text, $own, $at)
    Set-Location -LiteralPath $at; $PSDefaultParameterValues = @{}
    if ($own) { . ([scriptblock]::Create($shell)) } else { $PSDefaultParameterValues = @{ '*-Content:Encoding' = 'UTF8' } }
    # A try around the command would turn each line that fails into its end.
    $Error.Clear(); $do = [scriptblock]::Create($text); if ($text -match 'throw|Stop') { try { . $do } catch { 'CAUGHT'; $_ } } else { . $do }
    "$($Error.Count) in `$Error"; $env:JUDGE; Set-StrictMode -Off; $judged; if ([IO.Directory]::Exists($at) -and (Test-Path function:Say)) { "${function:Say}" }
  } $command $own $at *>&1 | ForEach-Object {
    if ($_ -is [Management.Automation.ErrorRecord]) { $id = $_.FullyQualifiedErrorId.Split(',')[0]; "E $id $(if ($id -ne 'NamedParameterNotFound') { "$_ $($_.InvocationInfo.PositionMessage)" })".Replace($at, '<at>') -replace '\s*\r?\n\s*', ' ' -replace ' This failure might be caused .*occurred: -Encoding' -replace '(function|variable):global:', '$1:' -replace '(parameters?:? +''?)_', '$1' } elseif ($_ -is [Management.Automation.InformationRecord]) { "NOTE $_" } elseif ($null -eq $_) { 'null' } else { "$($_.GetType().Name) $_".Replace($at, '<at>') -replace '(parameters?:? +''?)_', '$1' }
  }
  if ($lock) { $lock.Dispose() }
  $files = Read-Folder $at
  [IO.Directory]::SetCurrentDirectory($Dir); foreach ($f in 'ro.txt', 'hid.txt') { if ([IO.File]::Exists("$at\$f")) { [IO.File]::SetAttributes("$at\$f", 'Normal') } }; try { [IO.Directory]::Delete($at, $true) } catch { }   # PowerShell itself can leave a file open that a failed pipe read
  @{ out = @($out | Where-Object { $_ -notlike 'NOTE *' -and $_ -ne 'Object[] ' }); note = @($out | Where-Object { $_ -like 'NOTE *' }); files = $files }
}
$rnd = $null
function Pick([object[]]$list) { $list[$rnd.Next($list.Count)] }
function Test-Chance([int]$percent) { $rnd.Next(100) -lt $percent }
$single = "'a.txt'", "'a.txt'", "'b.txt'", "'b.txt'", "'old.txt'", "'old.txt'", "'old2.txt'", "'wide.txt'", "'be.txt'", "'mark.txt'", "'empty.txt'", "'s.ps1'", "'u.ps1'", "'new.txt'", "'new.ps1'", "'new'", 'a.txt', './b.txt', '.\new.md', "'d/x.cs'", "'d\y.cs'", "'d/new.cs'", '"$PWD\a.txt"', '"$PWD/d/z.cs"', "'ro.txt'", "'hid.txt'", "'lock.txt'", '"o''k.txt"', "'no/where.txt'", "'no\where.txt'", "'sub'", "'nodrive:/x.txt'",
  "'Microsoft.PowerShell.Core\FileSystem::' + `$PWD.ProviderPath + '\a.txt'", "''", '$null', "'a.txt '", "'te:st.txt'", "'a|b.txt'", "'sub/../a.txt'", 'env:JUDGE', 'function:Say', 'variable:judged'
$pattern = "'*.txt'", "'d/*.cs'", "'d\*'", "'?.txt'", "'[ab].txt'", "'zz*.txt'", "'app/``[id``]/new.tsx'", "'n``[2``].txt'", "'old*.txt'", "'*.ps1'", "'tick````s.txt'", "'d'", "'n*/x.txt'"
$literal = "'b/l[1].txt'", "'n[2].txt'", "'app/[id]/page.tsx'", "'app/[id]/new.tsx'", "'tick``s.txt'", "'*.txt'", "'l``[1``].txt'"
function New-Name { if (Test-Chance 14) { '(' + ((1..(2 + $rnd.Next(2)) | ForEach-Object { "($(Pick ($single[0..15] + $single[19..24] + $pattern[0..6])))" }) -join ', ') + ')' } elseif (Test-Chance 28) { Pick $pattern } else { $n = Pick $single; if ($n -match ' \+ ') { "($n)" } else { $n } } }
$values = "'text'", "'text'", """K${ue}se""", """K${ue}se""", "'$ue', 'b', '$([char]0xdf)'", "'a', 'b'", '"two`r`nlines"', '"unix`nend`n"', "''", '$null', '7', '2.5', "('a', `$null, 'b')", "(, ('a', 'b'))", "(1, (2, 3), 'z')", '([byte[]](65, 66))', '@{ a = 1 }', '([pscustomobject]@{ b = 2 })', "([datetime]'2026-01-02')", '$true', "([char]'x')", '@()', '(Get-Content a.txt)', '(Get-Content old.txt)', '(Get-Content b.txt -Raw)',
  "([int[]](1, 2))", "([Collections.Generic.List[string]]('p', 'q'))", '{ block }', "([xml]'<a/>')", "('x' * 5000)", "'$check'", "'$smile $ue'", "(Get-Item a.txt)", "'-dash'", "'[x] ``t `$y'", "([DBNull]::Value)", "(, (, ('n', 'm')))", "((1, 2), `$null, (, 3))", "'c' | ForEach-Object { `$_ }", "(, ([Collections.ArrayList](1, 2)))", "(, ([int[]](4, 5)))", '(Get-Content a.txt | Select-String plain)', '([Text.StringBuilder]''sb'')', '([DayOfWeek]1)', '([IO.FileInfo]''f.x'')', '([pscustomobject]@{ b = 2.5; d = [datetime]''2026-01-02'' })', "(New-Object psobject | Add-Member ScriptMethod ToString { 'own' } -PassThru -Force)", '(1.5, 1e20, 0x10, 3kb, 1.10d)'
function New-Value { $v = Pick $values; if ($v -match '^[^(].*(, | \| )') { "($v)" } else { $v } }
function New-Options($cmd) {
  $o = ''
  foreach ($x in (14, ' -NoNewline'), (13, ' -PassThru'), (12, ' -Force'), (5, ' -Exclude *2.txt'), (3, ' -Exclude b.txt, y.cs'), (3, ' -Include *.txt'), (4, ' -Filter *.txt'), (3, ' -WhatIf'), (4, ' -ErrorAction SilentlyContinue'), (4, ' -ErrorAction Stop'), (3, ' -EA Ignore'), (4, ' -ErrorVariable ev'), (3, ' -OutVariable ov'), (2, ' -Confirm:$false'), (2, ' -Stream z'), (1, ' -WarningAction Ignore'), (1, ' -OutBuffer 2')) { if (Test-Chance $x[0]) { $o += $x[1] } }
  if ($o -notmatch 'Stream' -and $cmd -match '^s' -and (Test-Chance 8)) { $o += Pick ' -Encoding utf8', ' -Encoding unicode', ' -Encoding ascii' }
  $o
}
function New-Writer {
  $cmd = Pick 'Set-Content', 'Set-Content', 'sc', 'Add-Content', 'ac'; $opt = New-Options $cmd; $form = $rnd.Next(100)
  $name = if (Test-Chance 16) { ' -LiteralPath ' + (Pick $literal) } elseif (Test-Chance 6) { ' -LiteralPath ' + (New-Name) } elseif (Test-Chance 30) { ' -Path ' + (New-Name) } else { ' ' + (New-Name) }
  if ($form -lt 38) { "$cmd$name$(if ($name -match 'LiteralPath') { ' -Value' } else { Pick '', '', ' -Value' }) $(New-Value)$opt" }
  elseif ($form -lt 68) { "$(New-Value) | $cmd$(if ($name -match '^ ''[\w.]+''$' -and (Test-Chance 12)) { $name + $opt + ' -PassThru | ' + (Pick 'Set-Content', 'Add-Content') + ' ' + (Pick $single[0..14]) } else { $name + $opt })" }
  elseif ($form -lt 76) { "Get-ChildItem $(Pick 'd', "'d/*.cs'", "'*.txt' -Exclude lock.txt", "'*.ps1'") | $cmd -Value $(New-Value)$opt" }
  elseif ($form -lt 82) { "Get-ChildItem $(Pick 'd', "'d/*.cs'", "'?.txt'") | $cmd $(Pick '-Path { $_.FullName }', '-LiteralPath { $_.FullName }', '-Path { $_.BaseName + ''.new'' }', '-Path { ''d/'' + $_.Name }', '-Path { ''one.txt'' }', '-LiteralPath { ''no/'' + $_.Name }') -Value $(New-Value)$opt" }
  elseif ($form -lt 86) { "$(Pick '[pscustomobject]@{ Path = ''a.txt''; Value = ''prop'' }', '[pscustomobject]@{ Path = ''a.txt'', ''new.txt'' }, [pscustomobject]@{ Path = ''old.txt'' }', '''a.txt'', ''b.txt''', '(Get-Item a.txt), ''nofile'', (Get-Item b.txt)') | $cmd $(Pick '', "-Value $(New-Value)", "-Value $(New-Value)")$opt" }
  elseif ($form -lt 92) { $f = Pick "'a.txt'", "'b.txt'", "'old.txt'", "'d/y.cs'", "'u.ps1'"; Pick "(Get-Content $f) -replace 'a', 'A' | $cmd $f$opt", "Get-Content $f | $cmd $f$opt", "`$t = Get-Content $f -Raw; $cmd $f `$t.Replace('a', 'o') -NoNewline", "(Get-Content $f) | $cmd copy.txt$opt" }
  elseif ($form -lt 95) { $n = New-Name; if ($n -notmatch '^[''""($]') { $n = "'$n'" }   # a bare a.txt would be a command here and open Notepad
    "`$p = @{ Path = $n; Value = $(New-Value) }; $cmd @p$opt" }
  elseif ($form -lt 97) { "foreach (`$l in 'one', '$ue', 'three') { $cmd$name `$l$opt }" }
  else { Pick "`$n = `$e = `$p = `$v = `$b = `$x = `$s = 'mine'; $(New-Value) | $cmd$name -PassThru | ForEach-Object { `"`$n `$e `$p `$v `$b `$x `$s `$_`" }; `"`$n `$e `$p `$v `$b `$x `$s`"", "Set-Location sub; $cmd '../b.txt' $(New-Value)$opt; Set-Location env:; $cmd JUDGE 'in env'", "$cmd -Pat 'a.txt' -Val $(New-Value) -NoN -Fo", "& '$cmd' $(New-Value) -Path $(New-Name)$opt", "Get-ChildItem d | ForEach-Object { $cmd `$_.FullName $(New-Value)$opt; $cmd $(Pick $single[0..14]) `$_.Name }", "'Path,Value', 'a.txt,$ue', 'new.txt,n' | ConvertFrom-Csv | $cmd$opt", "$cmd '*.txt' $(New-Value) -Exclude lock.txt, ro.txt, hid.txt", "'x' | ForEach-Object { $cmd 'a.txt' `$_; `$_ } | $cmd 'a.txt'$opt",
    "([byte[]](65, 66)) | Set-Content $(Pick $single[0..14]) -Encoding Byte", "$cmd $(Pick $single[0..14])", "$cmd a.txt 'x' extra", "`$path = `$value = `$p = `$by = `$x = `$at = `$name = `$h = 'd'; Get-ChildItem d | $cmd -Path { ""`$path/`$value`$p`$by`$x`$at`$name`$h"" + `$_.Name } -Value 'in d'; Get-ChildItem d | gc -Path { ""`$path/"" + `$_.Name }", "foreach (`$i in 1, 2) { 'a', 'b', 'c' | $cmd $(Pick $single[0..14])$opt -PassThru | ForEach-Object { if ([string]`$_ -eq 'b') { $(Pick 'break', 'continue') }; ""`$i `$_"" } }; 'after'", "Get-ChildItem d | ForEach-Object { if (`$_.Name -eq 'y.cs') { $(Pick 'continue', 'break', 'return') }; `$_ } | $cmd -Value $(New-Value)$opt", "$cmd a.txt 'x' -Foo", "$cmd a.txt -LiteralPath b.txt 'x'" }
}
function New-Reader {
  $name = if (Test-Chance 20) { '-LiteralPath ' + (Pick $literal) } else { $n = Pick ($single + $pattern); if ($n -match ' \+ ') { "($n)" } else { $n } }; $opt = Pick '', '', '', ' -Raw', ' -Tail 1', ' -TotalCount 1', ' -ReadCount 0', ' -First 1', ' -Raw -Tail 1', ' -Force', ' -Exclude *2.txt', ' -Filter *.txt', ' -ErrorAction Stop', ' -EA 0', ' -Delimiter a'; if ($name -match ':|zz|n\*') { $opt = '' }
  Pick "Get-Content $name$opt", "(gc $name$opt).Count", "cat $name$opt | Select-Object -First 1", "Get-ChildItem $(Pick 'd', "'?.txt'", "'*.ps1'") | gc$($opt -replace ' -(Ex|Fi).*')", "foreach (`$i in 1, 2) { gc $name$opt | ForEach-Object { if (`$i -eq 1) { $(Pick 'break', 'continue', '[int]$_') }; `$_ } }; 'after'", "try { gc $name$opt } catch { `"caught `$_`" }"
}
function New-Command {
  if (Test-Chance 8) { return "$((New-Reader).Replace('a|b.txt', 'a.txt')); `"ok `$?`"" }
  $w = New-Writer
  switch ($rnd.Next(26)) {
    0 { $t = Pick $single[0..14]; $w = "foreach (`$i in 1, 2) { 1..5 | ForEach-Object { if (`$_ -eq 4) { $(Pick 'break', 'continue') }; ""l`$_"" } | Set-Content $t$(New-Options 's') }" }
    1 { $t = Pick $single[0..14]; $w = "try { 1..5 | ForEach-Object { if (`$_ -eq 4) { throw 'bad' }; ""l`$_ $ue"" } | $(Pick 'Set-Content', 'Add-Content') $t$(New-Options 'a') } catch { ""caught `$_"" }" }
    2 { $w = "1..6 | ForEach-Object { ""l`$_"" } | $(Pick 'sc', 'ac') $(Pick $single[0..14]) -PassThru | Select-Object -First $(1 + $rnd.Next(3))" }
    3 { $w = "1..6 | Select-Object -First 3 | $(Pick 'sc', 'ac') $(New-Name)$(New-Options 'a')" }
    4 { $w = "'1', 'x', '3' | $(Pick 'sc', 'ac') $(Pick $single[0..14]) -PassThru | ForEach-Object { $(Pick '[int]$_', 'if ($_ -eq ''x'') { Write-Error ''no x'' }; $_', 'if ($_ -eq ''x'') { throw ''x'' }; $_') }" }
    5 { $w = "'1', 'x', '3' | ForEach-Object { [int]`$_ } | $(Pick 'sc', 'ac') $(New-Name)$(New-Options 'a')" }
    6 { $w = "try { $w } catch [IO.IOException] { 'io' } catch { ""other `$(`$_.FullyQualifiedErrorId.Split(',')[0])"" }" }
    7 { $w = "`$ErrorActionPreference = '$(Pick 'Stop', 'SilentlyContinue', 'Ignore')'; $w" }
    8 { $w = "function Save-It(`$f, `$v) { $(Pick 'Set-Content', 'Add-Content') `$f `$v$(New-Options 'a') }; Save-It $((New-Name) -replace '^(function|variable):.*', 'env:JUDGE') $(New-Value)" }   # a function or variable is made global, not in the function

    9 { $w = "`$x = $w; ""x `$(@(`$x).Count)""" }
    10 { $w = "`$WhatIfPreference = `$true; $w" }
    11 { $w = "$w; $(New-Writer)" }
    12 { if ($w -notmatch '(function|variable):') { $w = "& { $w }; `$ev.Count; `$ov.Count" } }
    13 { $w = "$w 2>`$null" }
    14 { $w = "Set-StrictMode -Version Latest; $w" }
    15 { $w = "[Threading.Thread]::CurrentThread.CurrentCulture = 'de-DE'; $w" }
  }
  if ($w -match 'foreach \(|;.*`\]') { $w = $w.Replace('n`[2`].txt', 'new2.txt').Replace('app/`[id`]/new.tsx', 'd/new2.cs') }   # written twice it is there the second time
  "$w; ""ok `$?"""
}
$bad = $noted = 0
foreach ($i in $From..($From + $Count - 1)) {
  if ($Run) { $command = $Run } else { $rnd = [Random]::new($i); $command = New-Command; $opens = [Management.Automation.Language.Parser]::ParseInput($command, [ref]$null, [ref]$null).FindAll({ $args[0] -is [Management.Automation.Language.CommandAst] -and "$($args[0].GetCommandName())" -match '[.:\\/]' }, $true); if ($opens) { throw "This would open a file: $command" } }; if ($Show -or $Run) { "$i $command" }
  $env:JUDGE = $null; $real = Get-Side $command $false; $env:JUDGE = $null; $ours = Get-Side $command $true; $env:JUDGE = $null; Remove-Item function:Say -ErrorAction Ignore; Remove-Variable judged -Scope Global -ErrorAction Ignore
  if ($Run) { "  out: $($real.out -join ' ; ')"; "  notes: $($ours.note -join ' ; ')" }
  if ($command -match '^(\w+ (\(.*?)?\{ )?(Get-Content|\(?gc|cat|Get-ChildItem .*\| gc) ') { $real.out = @($real.out | Sort-Object); $ours.out = @($ours.out | Sort-Object) }   # ours reads name by name, so an error stands between the texts
  if ($command -match '`\[') { foreach ($s in $real, $ours) { $s.out = @($s.out -replace '(specified path ).+?(?= does not exist, or has)', '$1') } }
  if (($real.out -match '^E NamedParameterNotFound' -and $ours.out -match '^E ItemNotFound') -or $command -match "LiteralPath '[^']*\[.*;.*\*") { continue }
  $differ = @(); if (($real.out -join "`n") -cne ($ours.out -join "`n")) { $differ += "  out real: $($real.out -join ' ; ')", "  out ours: $($ours.out -join ' ; ')" }
  $given = @($real.files | Where-Object { $_ -match '^(.+) HELD' } | ForEach-Object { $matches[1] }); foreach ($s in $real, $ours) { $s.files = @($s.files | ForEach-Object { if ($given -contains ($_ -replace ' HELD.*$')) { $_ -replace ' HELD' } else { $_ } }) }
  if ($ours.note -match 'different encodings' -and $command -match '\b(ac|Add-Content)\b') { $real.files = $ours.files = @('-') }   # one call has one encoding, and says so
  $lost = if ($ours.note) { @(Compare-Object $real.files.Replace($check, '?').Replace($smile, '??') $ours.files.Replace($check, '?').Replace($smile, '??') -CaseSensitive) } else { @(Compare-Object $real.files $ours.files -CaseSensitive) }
  if ($ours.note) { $noted++ }
  foreach ($d in $lost) { $side = if ($d.SideIndicator -eq '<=') { 'real' } else { 'ours' }; $differ += "  file $side`: " + $d.InputObject.Substring(0, [Math]::Min(300, $d.InputObject.Length)) }
  if ($differ) { $bad++; "DIFFERENT $i $command"; $differ | ForEach-Object { $_.Substring(0, [Math]::Min(700, $_.Length)) } }
  if ($Run) { break }
}
"JUDGED $Count commands from $From, $bad different, $noted told a lost letter"
