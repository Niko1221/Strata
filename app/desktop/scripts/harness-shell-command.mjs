/**
 * Corrects the PowerShell executor of the staged Harness. Windows PowerShell 5.1
 * - makes every exit code 1, or hides it behind the next command: now it arrives, or one line names it (strata-gate.mjs, failedCheck, reads that line);
 * - writes > as UTF-16, the rest in the old code page, and reads in it: now > and Out-File are UTF-8 (not in a function or script; >> keeps that of the
 *   file), and Get-Content, Set-Content and Add-Content look at each file;
 * - takes [ ] in a path for a pattern, "shop [1]" for "shop 1": now it is the real one, and beside such a neighbour nothing runs.
 */
import { patchStagedFile, patchedSource } from './harness-patch.mjs';

export const HARNESS_SHELL_PATCH = Object.freeze({
  id: 'strata-pwsh-command-v12',
  package: '@deepseek-ai/dsh-pwsh-local',
  version: '0.2.1-alpha.3',
  file: 'node_modules/@deepseek-ai/dsh-pwsh-local/lib/index.js',
  beforeSha256: '8b7b57eb7f6c597caa5ee72e4dfd88cec7b5ac51e450ed3521b6b6b29306b88e',
});

const HELPERS = String.raw`/** Strata patch ${HARNESS_SHELL_PATCH.id}: all on line 1, so line numbers stay right. */
const STRATA_BEGIN = "try{[Console]::OutputEncoding=$OutputEncoding=[Text.UTF8Encoding]::new($false)}catch{};$LASTEXITCODE=$null;$__n=$Error.Count;";
/** Sandboxed commands write in the code page of this console. With windowsHide chcp gets its own. */
let strataConsoleSet = process.platform !== "win32";
function strataConsole(spec) {
	if (strataConsoleSet || (spec.sandboxPolicy?.mode ?? "danger-full-access") === "danger-full-access") return;
	strataConsoleSet = true;
	spawnSync("chcp.com", ["65001"], { stdio: "ignore", timeout: 5e3 });
}
/**
* -1: Select-Object -First stopped the program. 127: it is not there, nothing else ran. SetShouldExit first prints a table that PowerShell holds back; in Plan
* a text after 300 ms does.
*/
const STRATA_END = (stopped, caught) => "function __strata_end($ok,$c){Set-StrictMode -Off;" + (stopped ? "if($c -eq -1){$c=0;\"[a program in this command was stopped before its end; its exit code is not known]\";if($Error.Count -le $__n){$ok=$true}};" : "") + (caught ? "" : "if($ok -and $null -eq $c -and $Error.Count -gt $__n -and @($Error[0..($Error.Count-$__n-1)]).FullyQualifiedErrorId -contains 'CommandNotFoundException'){$c=127};") + "if($ok){if($c){\"[a program in this command ended with exit code $c]\"};return};if(!$c){$c=if($null -ne $c -and $Error.Count -gt $__n -and \"$($Error[0].FullyQualifiedErrorId)\" -like 'NativeCommandError*'){0}else{1}};try{$host.SetShouldExit($c)}catch{Start-Sleep -Milliseconds 350;'';exit $c}};";
/** Letters that old text does not make by chance. */
const STRATA_SURE = "[\\x80-\\u017f\\u0380-\\u045f\\u0800-\\ufffc]";
/** "default": the old code page, more broken than valid UTF-8. "": ASCII, binary, none. As many of both: a sure letter makes it UTF-8. */
function strataEncoding(path) {
	let file;
	try {
		const info = lstatSync(path);
		if (!info.isFile()) return "";
		file = openSync(path, "r");
		for (const most of [1 << 20, 1 << 24]) {
			const part = new Uint8Array(Math.min(info.size, most)), bytes = part.subarray(0, readSync(file, part, 0, part.length, 0)), mark = bytes.slice(0, 3).join();
			if (mark.startsWith("255,254")) return "unicode";
			if (mark.startsWith("254,255")) return "bigendianunicode";
			if (mark === "239,187,191") return "utf8";
			if (bytes.includes(0)) return "";
			const text = new TextDecoder().decode(bytes).replace(/[\x00-\x7f]+/g, ""), good = text.replaceAll("\ufffd", "").length, broken = text.length - good;
			if (Math.abs(good - broken) > 8 || info.size <= most || most > 1 << 20)
				return broken > good || broken > 0 && broken === good && !new RegExp(STRATA_SURE).test(text) ? "default" : good > 0 ? "utf8" : "";
		}
	} catch {} finally {
		if (file) closeSync(file);
	}
	return "";
}
/** For > and Out-File. After >> or -Append: that of the file named there. */
function strataWrites(command, workdir) {
	const adds = command.split(/[;|\n]|(?=>>)/).filter((part) => /^>>|\s-append\b/i.test(part)).join(";");
	const added = [...strataNames(adds, workdir)].map(([, path]) => strataEncoding(path)).find((found) => found && found !== "utf8");
	// Tee-Object counts as adding: no ? in its new file
	if (!added || added === "default" && /(?<![\w-])tee(?:-object)?(?![\w.-])(?![^;|\n]*\s-append)/i.test(command)) return "'utf8'";
	return "{if($args[0].BoundParameters -contains 'Append'){'" + added + "'}else{'utf8'}}";
}
/**
* Our functions, in an environment variable that the command clears. __strata_look is strataEncoding (none: ASCII, empty, not there), __strata_find gives the files
* that a path means. Names begin with _: a script block as a path runs in our scope.
*/
const STRATA_LOOK = "$__strata=@{};$__real='Microsoft.PowerShell.Management';function __strata_full($x){$v=$d=$null;$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($x,[ref]$v,[ref]$d);$v.Name};function __strata_stamp($f){if([IO.File]::Exists($f)){$i=[IO.FileInfo]$f;\"$($i.Length) $($i.LastWriteTimeUtc.Ticks)\"}};function __strata_look($f){$e='none';$n=__strata_stamp $f;if($n){$c=$__strata[$f];if($c -and $c[0] -eq $n){return $c[1]};"
	+ "try{$s=[IO.File]::Open($f,'Open','Read','ReadWrite,Delete');try{foreach($m in 1MB,16MB){$s.Position=0;$b=[byte[]]::new([Math]::Min($s.Length,$m));$null=$s.Read($b,0,$b.Length);"
	+ "$h=\"$($b[0..2])\";$e=if($h -eq '239 187 191'){'UTF8'}elseif($h -like '255 254*'){'Unicode'}elseif($h -like '254 255*'){'BigEndianUnicode'}else{'none'};if($e -ne 'none'){break};"
	+ "$t=[Text.Encoding]::UTF8.GetString($b) -creplace '[\\x00-\\x7f]+';$d=0;if($t){$g=$t -creplace '\\ufffd';$d=$t.Length-2*$g.Length;$e=if($d -gt 0 -or ($d -eq 0 -and $g -cnotmatch '" + STRATA_SURE + "')){'old'}else{'utf8'}};if([Math]::Abs($d) -gt 8 -or $s.Length -le $m){break}};$__strata[$f]=$n,$e}finally{$s.Dispose()}}catch{$Error.RemoveAt(0)}};$e};"
	// 5.1 misses a file with [ ] in its path: the exact name goes first, for a new file its folder.
	+ "function __strata_find($by,$x,$p,$new){$r=$y=$null;$q=@{$by=$x;Force=$p.Force -or $by -ne 'Path' -or $x -notmatch '[*?\\[\\x60]'};if($by -eq 'Path'){foreach($k in $p.Keys -match 'lter|clude'){$q[$k]=$p[$k]}};"
	+ "try{$l,$v=__strata_full $x;if($v -ne 'FileSystem'){return};$y=if($by -eq 'Path'){[WildcardPattern]::Unescape($l)}else{$l};"
	+ "if($y -match '[[\\]]' -and $q.Count -eq 2 -and [IO.File]::Exists($y)){return $y};$r=@(Get-Item @q -ea 4|%{if($_.FullName){$_.FullName}})}catch{$y=$null;$Error.RemoveAt(0)};"
	+ "if($r){$r}elseif($y -and $q.Count -eq 2 -and $(if($by -eq 'Path' -and $x -match '(?<!\x60)[[*?]'){$x -notmatch '(?<!\x60)[[*?][^\\\\/]*$' -and [IO.Directory]::Exists([IO.Path]::GetDirectoryName($y))}else{$new})){$y}};";
/** [string]Filter becomes [string][Alias('Filter')]$_Filter. */
const strataOwn = (list) => list.replaceAll("@", "ValueFromPipelineByPropertyName").replace(/\](\w+)/g, "][Alias('$1')]$$_$1");
const STRATA_PATH = "DefaultParameterSetName='Path')]param(" + strataOwn("[Parameter(ParameterSetName='Path',Mandatory,Position=0,@)][string[]]Path,[Parameter(ParameterSetName='LiteralPath',Mandatory,@)][Alias('PSPath')][string[]]LiteralPath,"
	+ "[string]Filter,[string[]]Include,[string[]]Exclude,[switch]Force,[pscredential]Credential,[Microsoft.PowerShell.Commands.FileSystemCmdletProviderEncoding]Encoding,[object]Stream,");
/** No loop, no try around the real cmdlet: continue, break and throw of the command run inside. $PSCmdlet writes the errors: they quote the command. */
const STRATA_GET = "function Get-Content{[CmdletBinding(" + STRATA_PATH
	+ strataOwn("[switch]Raw,[switch]Wait,[object]Delimiter,[Parameter(@)][long]ReadCount,[Parameter(@)][Alias('First','Head')][long]TotalCount,[Parameter(@)][Alias('Last')][int]Tail") + ")process{Set-StrictMode -Off;"
	+ "$_by=$PSCmdlet.ParameterSetName;$_p=@{};foreach($_k in $PSBoundParameters.Keys){if($_k -notmatch '^(Out|Pipe)'){$_p[$_k -replace '^_']=$PSBoundParameters[$_k]}};if($_p.ErrorAction -ne 'Ignore'){$_p.ErrorAction='SilentlyContinue'};$_p.ErrorVariable='_bad';"
	+ "$_p[$_by]|%{$_p[$_by]=$_;$_f=if(!$_p.Encoding){@(__strata_find $_by $_ $_p (\"$PWD\" -match '[[\\]]'))};if(!$_f){$_f=''};"
	+ "$_f|%{$_c=$_p.Clone();if($_){foreach($_k in 'Path','Filter','Include','Exclude'){$_c.Remove($_k)};$_c.LiteralPath=$_;$_e=__strata_look $_;$_c.Encoding=if($_e -eq 'old'){'Default'}elseif($_e -eq 'none'){'UTF8'}else{$_e}};"
	+ "if($_c.Count -gt 5){try{$null=&\"$__real\\Get-Content\" @_c|Select-Object -First 1}catch{$PSCmdlet.ThrowTerminatingError($_)}};&\"$__real\\Get-Content\" @_c;if($_bad){$_bad|%{$PSCmdlet.WriteError($_)}}}}}};";
/**
* PowerShell's own cmdlet writes. We name an encoding when the call has none; paths go on as they came, files with [ ] by -LiteralPath (not with a filter). All old or all one mark: that. A whole or new script: with the mark that 5.1 needs; lines for an ASCII one: old,
* so 5.1 reads them. Else UTF-8 without a mark, which 5.1 writes only as bytes ($_raw). After a break or throw in the pipe only a hidden event closes the files.
*/
const STRATA_SET = "function Set-Content{[CmdletBinding(SupportsShouldProcess," + STRATA_PATH
	+ strataOwn("[Parameter(Mandatory,Position=1,ValueFromPipeline,@)][AllowNull()][AllowEmptyCollection()][object[]]Value,[switch]PassThru,[switch]NoNewline") + ")"
	+ "begin{Set-StrictMode -Off;$_hot=$null;$_h=@{};$_name=$MyInvocation.MyCommand.Name;$_add=$_name -eq 'Add-Content';$_bound=$_Path -or $_LiteralPath;$_u8=[Text.UTF8Encoding]::new($false);$_cp=[Text.Encoding]::Default;$_nl=if(!$_NoNewline){[Environment]::NewLine};"
	+ "try{$null=$PSCmdlet.GetType().GetEvent('DisposingEvent','NonPublic,Instance').GetAddMethod($true).Invoke($PSCmdlet,@([EventHandler](&{param($_h){if($_h.w){$_h.w.Dispose()}}.GetNewClosure()}$_h)))}catch{};"
	+ "$_lost={param($_s)$t=$_cp.GetString($_cp.GetBytes($_s));if(!$t.Equals($_s)){for($i=0;[int]$t[$i] -eq [int]$_s[$i];$i++){};$_s.Substring($i,1+[char]::IsHighSurrogate($_s[$i]))}};"
	+ "$_text={-join$(foreach($_v in $_Value){foreach($_x in @(if($_v -is [object[]]){$_v}else{,$_v})){if($null -ne $_x){[Convert]::ToString($_x)+$_nl}}})};"
	+ "$_run={param($_do)$_n=$Error.Count;$_err=$null;try{$_out=.$_do}catch{$_err=$_};if($_err -or $_bad){$_all=@($_bad)+$_err;if($_bad){$_bad.Clear()};while($Error.Count -gt $_n){$Error.RemoveAt(0)};"
	+ "foreach($_q in $_all){if($_q.CategoryInfo){$_no++;if($_q -ne $_err -or $ErrorActionPreference -eq 'Stop'){$PSCmdlet.WriteError($_q)}else{$PSCmdlet.ThrowTerminatingError($_q)}}}}};"
	+ "$_open={$_by=$PSCmdlet.ParameterSetName;$_p=@{};foreach($_k in $_b.Keys){if($_k -notmatch '^(Out|Pipe|Error|_Value)'){$_p[$_k -replace '^_']=$_b[$_k]}};$_p.ErrorAction=if($ErrorActionPreference -eq 'Stop'){'Stop'}else{'SilentlyContinue'};$_p.ErrorVariable='_bad';$_raw=$_old=$_e=$_mix=$_no=$_tell=$null;$_none=@();"
	+ "if(@(try{foreach($_x in $_p[$_by]){(__strata_full $_x)[1]}}catch{$Error.RemoveAt(0);''}) -ne 'FileSystem'){"
	+ "$_p[$_by]=@($_p[$_by] -replace '^(function|variable|alias):[\\\\/]?(?!\\w+:)','$1:global:')}else{"
	+ "$_to=@(foreach($_x in $_p[$_by]){$_a=@(__strata_find $_by $_x $_p 1);if($_a){$_a}else{$_none+=$_x}});if($_to -and !($_p.Keys -match 'lter|clude')){$_x=$_to -match '[[\\]]';"
	// 5.1 asks only the first path for -Encoding. A pattern without a match has none: its error comes alone.
	+ "if($_none -and ($_x -or $_none[0] -eq $_p[$_by][0])){.$_run {&\"$__real\\$_name\" $_none '' -WhatIf -ea 0 -ev _bad};$_p[$_by]=$_p[$_by].Where({$_ -notin $_none})};"
	+ "if($_x){$_p.Remove($_by);$_by='LiteralPath';$_p[$_by]=$_to}};"
	+ "if(!$_Stream -and !$_b.ContainsKey('_Encoding') -and $_none[0] -ne $_p[$_by][0]){$_at=$_to.Where({[IO.File]::Exists($_)});$_are=@(foreach($_x in $_to){__strata_look $_x});$_k=@($_are -ne 'none');$_y=@($_to -match '\\.ps[md]?1$');$_ps=$_y.Count -eq $_to.Count;"
	+ "$_mix=$_k -and ($_k -cne $_k[0] -or ($_are -eq 'none' -and $_k[0] -cmatch ('code|old|UTF8','code|UTF8')[$_add]));"
	+ "$_e=if($_k -and !$_mix){$_k[0]}elseif($_k -or !$_ps){'utf8'}elseif($_add -and $_at.Where({([IO.FileInfo]$_).Length})){'old'}else{'UTF8'};"
	+ "if($_e -eq 'old'){$_old=$_at -replace '^.*\\\\';if(!$_add -and $_b.ContainsKey('_Value') -and (&$_lost (&$_text))){$_e='utf8'}};if($_ps -and !$_add -and $_e -ceq 'utf8'){$_e='UTF8'};"
	+ "$_raw=$_e -ceq 'utf8';$_p.Encoding=if($_raw){$_p.Remove('NoNewline');'Byte'}elseif($_e -eq 'old'){'Default'}else{$_e};"
	+ "$_tell=if($_raw){if($_add -and $_are -match 'code'){'^'}elseif($_y.Where({!$_add -or (__strata_look $_) -eq 'none'}) -or ($_add -and $_are -eq 'old')){'[^\\x00-\\x7f]'}}}};"
	+ ".$_run {$_h.w={&\"$__real\\$_name\" @_p}.GetSteppablePipeline();$_h.w.Begin($true)}};"
	+ "$_close={.$_run {$_h.w.End()};if($_add -and $_e -and !$_mix){foreach($_x in $_at){$__strata[$_x]=(__strata_stamp $_x),$(if($_k){$_k[0]}elseif($_old){'old'}else{'utf8'})}}};if($_bound){$_b=$PSBoundParameters;.$_open}}"
	+ "process{$_b=$PSBoundParameters;if(!$_bound){.$_open};$_s=if($_hot -and ($_ -is [string] -or $_ -is [int])){[Convert]::ToString($_)+$_nl}elseif($_raw -or $_old){&$_text};$_v=if($_raw){,$_u8.GetBytes($_s)}else{,$_Value};if($_hot){try{$null=$_h.w.Process($_v)}catch{$_c=$_;.$_run {throw $_c}};if($_bad){if(2 -eq $_hot){$_bad.Clear()}else{$_hot=2;.$_run {}}};return};.$_run {,$_h.w.Process($_v)};"
	+ "if(!$WhatIfPreference -and $_no -lt $_to.Count+$_none.Count){if($_old -and ($_c=&$_lost $_s)){Write-Host \"[$($_old -join ', '): the old Windows code page of this file has no '$_c'. $(if($_e -ne 'old'){'It is UTF-8 now.'}else{'Another sign stands there now. To keep it, read the file, then write the whole text with Set-Content -Encoding utf8.'})]\";$_old=$null};if($_tell -and $_s -match $_tell){Write-Host '[These files need different encodings; all got UTF-8. Write to one file at a time.]';$_tell=$null}};"
	+ "$_out|%{if($_raw){,$_Value}else{,$_}};if(!$_bound){.$_close};$_hot=$_bound -and !$_old -and !$_tell -and !$_PassThru}end{if($_bound){.$_close}}};\x24{function:Add-Content}=\x24{function:Set-Content};";
const strataOld = (pwshPath) => /powershell(?:\.exe)?$/i.test(pwshPath);
const strataQuote = (path) => "'" + path.replace(/['\u2018-\u201b]/g, "$&$&") + "'";
/** [name, path, folder] for the names in a command, also in the folders that it names. */
function* strataNames(command, workdir) {
	const all = (command.match(/"[^"\n]+"|'[^'\n]+'|[^\s"';|&(){}<>,=]+/g) ?? []).map((name) => name.replace(/^["']?(?:\$\{?PWD\}?[\\/]|-\w+:)?|["']$/gi, ""));
	const names = [...new Set(all)].filter((name) => !/^(?:-|[\\/]{2}|$)/.test(name)).slice(0, 100), places = [workdir];
	for (const place of places) for (const name of names) {
		const path = resolve(place, name);
		yield [name, path, place];
		if (places.length < 4 && existsSync(path) && lstatSync(path).isDirectory()) places.push(path);
	}
}
/**
* PowerShell takes [ ] in a path for a pattern: a command in "shop [1]" can change "shop 1", Remove-Item 'app/[id]/a.ts' deletes app/i/a.ts. A list of commands was
* never whole. So nothing runs when the pattern fits something: that of the start folder, or of a name without -LiteralPath or -Destination.
*/
function strataPatterns(command, workdir) {
	const plain = (path) => path.replace(/[[\]\x60*?]/g, "\x60$&"), folders = [], names = [];
	for (const { 0: name, index } of workdir.matchAll(/[^\\]*\[[^\\]+\][^\\]*/g)) folders.push(plain(workdir.slice(0, index)) + name);
	// A here-string is text
	const text = command.replace(/@(['"])\r?\n[^]*?(?:\n\1@|$)/g, "").replace(/\s-(?:li\w*|lp|pspath|dest\w*)(?:(?:(?<=\s-\w+)[\s:]+|\s*,\s*)(?:"[^"\n]*"|'[^'\n]*'|[^\s;|,(){}"']+))+/gi, "");
	if (text.includes("[")) for (const [name, path, place] of strataNames(text, workdir)) if (/\[.+\]/.test(name) && existsSync(/^.*\[[^\\]*/.exec(path)[0])) names.push(path.replace(place, plain));
	const ask = (paths, say) => paths.length ? "Get-Item " + paths.map(strataQuote) + " -Force -ea 4|%{'PowerShell takes " + say + ";exit 1};" : "";
	return ask(folders, "the signs [ ] in the name of this folder for a pattern, and \"'+$_.Name+'\" beside it fits that pattern, so a command could change the wrong folder. Nothing was run. The file tools work. Rename one of the two folders to run commands here.'")
		+ ask(names, "[ ] in a name for a pattern, and a name in this command also fits \"'+$_.FullName+'\". Nothing was run. Use -LiteralPath, or the file tools.'");
}
/** In a folder with [ ]: a name that misses. */
const STRATA_MISSES = /\s-(?:literalpath|lp|pspath)[\s:]+["']?(?!["']|[a-z]:|[\\/$(@])/i;
const STRATA_FULL = "'[The name of this folder has [ ] in it. Windows PowerShell finds files here by a plain name without cd, or by -LiteralPath \"$PWD\\name.txt\"]';";
function strataCommand(spec, pwshPath) {
	strataConsole(spec);
	const command = String(spec.command), workdir = resolve(String(spec.workdir)), joined = command.replace(/\x60\r?\n/g, " "), old = strataOld(pwshPath);
	let folder = "", utf8 = "";
	if (/[[\]\x60]/.test(workdir)) folder = "Set-Location -LiteralPath " + strataQuote(workdir) + " -ErrorAction Stop;";
	folder += strataPatterns(joined, workdir) + (/[[\]]/.test(workdir) && old && STRATA_MISSES.test(joined) ? STRATA_FULL : "");
	if (old) {
		const plan = spec.sandboxPolicy?.mode === "read-only" && /(?<![\w-])(?:get-content|gc|cat|type)(?![\w-])/i.test(joined) && ![...strataNames(joined, workdir)].some(([, path]) => strataEncoding(path) === "default");
		utf8 = "$PSDefaultParameterValues['Export-Csv:Encoding']='utf8';$PSDefaultParameterValues['Out-File:Encoding']=" + strataWrites(joined, workdir) + ";if($ExecutionContext.SessionState.LanguageMode -eq 'FullLanguage'){if($env:STRATA_SHELL){.([scriptblock]::Create($env:STRATA_SHELL))};$ExecutionContext.SessionState.PSVariable.Get('PSDefaultParameterValues').Options='Private'}" + (plan ? "else{$PSDefaultParameterValues['Get-Content:Encoding']='utf8'}" : "") + ";$env:STRATA_SHELL=$null;";
	}
	const stopped = joined.split(/[;|\n]/).some((part) => /-(?:f\w*|ind?e?x?)\b/i.test(part.split(/\bselect(?:-object)?\s/i).slice(1).join(" ")));
	// Write-Error prints the block that it stands in. An error quotes the 60 characters before it.
	const [open, close] = /write-error/i.test(joined) ? [".{", "}"] : ["", ""];
	const line = STRATA_BEGIN + STRATA_END(stopped, /\bcatch\b/i.test(joined)) + utf8 + folder + " ".repeat(64) + open + command + "\n;__strata_end $? $LASTEXITCODE" + close;
	// Windows takes 32,767 characters, a quote costs two. What does not fit runs as shipped.
	return process.platform === "win32" && line.length + line.split('"').length > 32200 ? ENCODING_PREAMBLE + folder + command : line;
}
`;

const NEXT = '/** Default SIGTERM→SIGKILL grace period (the `graceMs` config). */\n';
/** [old, new], each `old` once in the pinned source. ENCODING_PREAMBLE stays: dsh-terminal-bash sends it too. */
const EDITS = [
  ['import { join } from "node:path";', 'import { join, resolve } from "node:path";\nimport { spawnSync } from "node:child_process";'],
  ['import { lstatSync } from "node:fs";', 'import { closeSync, existsSync, lstatSync, openSync, readSync } from "node:fs";'],
  [NEXT, HELPERS + NEXT],
  ['`${ENCODING_PREAMBLE}${spec.command}`', 'strataCommand(spec, this.pwshPath)'],
  ['\t\t\t\t...ENV_OVERRIDES,\n', '\t\t\t\t...ENV_OVERRIDES,\n\t\t\t\t...strataOld(this.pwshPath) ? { STRATA_SHELL: STRATA_LOOK + STRATA_GET + STRATA_SET } : {},\n'],
];

export const patchedShellSource = source => patchedSource('shell', EDITS, source);

/** Returns the BUNDLE.json entry. */
export const patchStagedHarnessShell = stagedRoot => patchStagedFile('shell', HARNESS_SHELL_PATCH, EDITS, stagedRoot);
