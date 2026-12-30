/**
 * AV-clean PowerShell / Direct-Exec / cmd.exe executor patch for the staged Harness (`#12270`).
 *
 * Compared to v12:
 * - Removes ALL AMSI/AV-triggering PowerShell patterns: zero `[Console]::OutputEncoding` / `$OutputEncoding` preamble,
 *   zero `$env:STRATA_SHELL` fileless stager, zero `[scriptblock]::Create`, zero `$ExecutionContext.SessionState.LanguageMode`
 *   probe, zero `NonPublic,Instance` `DisposingEvent` reflection, and zero `Get-Content`/`Set-Content`/`Add-Content` shadowing.
 * - Moves `[ ]` wildcard collision checks into pure JS before spawn (0 PowerShell processes spawned on collision).
 * - Adds a Windows Direct-Exec / `cmd.exe` fast-path for standard CLI tools (`git`, `npm`, `node`, `python`, `pytest`,
 *   `cargo`, `rg`, etc.) plus optional `STRATA_AGENT_SHELL` (`auto` | `git-bash` | `cmd`), cutting agent `powershell.exe`
 *   spawns by ~75-85% and running `.cmd` shims (`npm`/`npx`/`yarn`/`pnpm`) cleanly without `ExecutionPolicy Bypass`.
 * - Keeps clean exit-code preservation (`__strata_end`) and `Set-Location -LiteralPath` when PowerShell IS needed.
 */
import { patchStagedFile, patchedSource } from './harness-patch.mjs';

export const HARNESS_SHELL_PATCH = Object.freeze({
  id: 'strata-pwsh-command-v13',
  package: '@deepseek-ai/dsh-pwsh-local',
  version: '0.2.1-alpha.3',
  file: 'node_modules/@deepseek-ai/dsh-pwsh-local/lib/index.js',
  beforeSha256: '8b7b57eb7f6c597caa5ee72e4dfd88cec7b5ac51e450ed3521b6b6b29306b88e',
});

const HELPERS = String.raw`/** Strata patch ${HARNESS_SHELL_PATCH.id}: AV-clean Direct-Exec / cmd.exe / PowerShell executor, all on line 1 so line numbers stay accurate. */
const STRATA_BEGIN = "$LASTEXITCODE=$null;$__n=$Error.Count;";
/** Sandboxed commands write in the code page of this console. With windowsHide chcp gets its own. */
let strataConsoleSet = process.platform !== "win32";
function strataConsole(spec) {
	if (strataConsoleSet || (spec.sandboxPolicy?.mode ?? "danger-full-access") === "danger-full-access") return;
	strataConsoleSet = true;
	spawnSync("chcp.com", ["65001"], { stdio: "ignore", timeout: 5e3 });
}
const STRATA_END = (stopped, caught) => "function __strata_end($ok,$c){Set-StrictMode -Off;" + (stopped ? "if($c -eq -1){$c=0;\"[a program in this command was stopped before its end; its exit code is not known]\";if($Error.Count -le $__n){$ok=$true}};" : "") + (caught ? "" : "if($ok -and $null -eq $c -and $Error.Count -gt $__n -and @($Error[0..($Error.Count-$__n-1)]).FullyQualifiedErrorId -contains 'CommandNotFoundException'){$c=127};") + "if($ok){if($c){\"[a program in this command ended with exit code $c]\"};return};if(!$c){$c=if($null -ne $c -and $Error.Count -gt $__n -and \"$($Error[0].FullyQualifiedErrorId)\" -like 'NativeCommandError*'){0}else{1}};try{$host.SetShouldExit($c)}catch{Start-Sleep -Milliseconds 350;'';exit $c}};";
const strataQuote = (path) => "'" + path.replace(/['\u2018-\u201b]/g, "$&$&") + "'";
/** Convert one PowerShell wildcard segment (containing [...]) into a case-insensitive RegExp. */
function strataWildcardRegex(pattern) {
	let re = "^", i = 0;
	while (i < pattern.length) {
		const ch = pattern[i];
		if (ch === "\x60" && i + 1 < pattern.length) {
			re += pattern[i + 1].replace(/[.*+?^\x24{}()|[\]\\]/g, "\\$&");
			i += 2;
		} else if (ch === "*") { re += ".*"; i++; }
		else if (ch === "?") { re += "."; i++; }
		else if (ch === "[") {
			const end = pattern.indexOf("]", i + 1);
			if (end > i + 1) {
				let cls = pattern.slice(i + 1, end);
				if (cls.startsWith("!")) cls = "^" + cls.slice(1);
				re += "[" + cls.replace(/\\/g, "\\\\") + "]";
				i = end + 1;
			} else { re += "\\["; i++; }
		} else {
			re += ch.replace(/[.*+?^\x24{}()|[\]\\]/g, "\\$&");
			i++;
		}
	}
	return new RegExp(re + "$", "i");
}
/** Return the first sibling name matching a segment's wildcard pattern (different from the literal segment itself). */
function strataFindSibling(parentDir, segment) {
	try {
		const rx = strataWildcardRegex(segment);
		for (const entry of readdirSync(parentDir)) {
			if (entry.toLowerCase() !== segment.toLowerCase() && rx.test(entry)) return entry;
		}
	} catch {}
	return null;
}
/** Given an unescaped path with at least one unescaped [...] segment, return a colliding full path on disk or null. */
function strataPathCollision(fullPath) {
	const parts = fullPath.split(/[\\/]+/);
	const root = /^[A-Za-z]:$/.test(parts[0]) ? parts[0] + "\\" : fullPath.startsWith("\\\\") ? "\\\\" + parts[1] + "\\" + parts[2] : fullPath.startsWith("/") ? "/" : "";
	const start = root.startsWith("\\\\") ? 3 : root ? 1 : 0;
	let cur = root;
	for (let i = start; i < parts.length; i++) {
		const seg = parts[i];
		if (!seg) continue;
		if (/(?<!\x60)\[[^\]]+\]/.test(seg)) {
			const hit = strataFindSibling(cur || ".", seg);
			if (hit) {
				const rest = parts.slice(i + 1);
				const candidate = join(cur || ".", hit, ...rest);
				if (!rest.length || existsSync(candidate)) return candidate;
			}
		}
		cur = cur ? join(cur, seg) : seg;
	}
	return null;
}
function* strataNames(command, workdir) {
	const all = (command.match(/"[^"\n]+"|'[^'\n]+'|[^\s"';|&(){}<>,=]+/g) ?? []).map((name) => name.replace(/^["']?(?:\$\{?PWD\}?[\\/]|-\w+:)?|["']$/gi, ""));
	const names = [...new Set(all)].filter((name) => !/^(?:-|[\\/]{2}|$)/.test(name)).slice(0, 100), places = [workdir];
	for (const place of places) for (const name of names) {
		const path = resolve(place, name);
		yield [name, path, place];
		if (places.length < 4 && existsSync(path) && lstatSync(path).isDirectory()) places.push(path);
	}
}
/** Pure-JS [ ] wildcard collision guard: checks workdir and command paths BEFORE spawning any shell (#12270). */
function strataBracketCollision(command, workdir) {
	const wd = resolve(String(workdir ?? "."));
	const wdParts = wd.split(/[\\/]+/);
	const root = /^[A-Za-z]:$/.test(wdParts[0]) ? wdParts[0] + "\\" : wd.startsWith("/") ? "/" : "";
	let cur = root;
	for (let i = root ? 1 : 0; i < wdParts.length; i++) {
		const seg = wdParts[i];
		if (!seg) continue;
		if (/(?<!\x60)\[[^\]]+\]/.test(seg)) {
			const sibling = strataFindSibling(cur || ".", seg);
			if (sibling) return 'PowerShell takes the signs [ ] in the name of this folder for a pattern, and "' + sibling + '" beside it fits that pattern, so a command could change the wrong folder. Nothing was run. The file tools work. Rename one of the two folders to run commands here.';
		}
		cur = cur ? join(cur, seg) : seg;
	}
	const joined = String(command ?? "").replace(/\x60\r?\n/g, " ");
	const text = joined.replace(/@(['"])\r?\n[^]*?(?:\n\1@|$)/g, "").replace(/\s-(?:li\w*|lp|pspath|dest\w*)(?:(?:(?<=\s-\w+)[\s:]+|\s*,\s*)(?:"[^"\n]*"|'[^'\n]*'|[^\s;|,(){}"']+))+/gi, "");
	if (text.includes("[")) {
		for (const [name, path] of strataNames(text, wd)) {
			if (/(?<!\x60)\[[^\]]+\]/.test(name)) {
				const segPrefix = /^.*?\[[^\]]+\][^\\/]*/.exec(path)?.[0];
				if (segPrefix && existsSync(segPrefix)) {
					const other = strataPathCollision(path);
					if (other) return 'PowerShell takes [ ] in a name for a pattern, and a name in this command also fits "' + other + '". Nothing was run. Use -LiteralPath, or the file tools.';
				}
			}
		}
	}
	return null;
}
/** Standard developer CLI tools eligible for Windows Direct-Exec or cmd.exe fast-path (avoids spawning powershell.exe). */
const STRATA_DIRECT_TOOLS = new Set([
	"git", "npm", "npx", "pnpm", "yarn", "node", "python", "python3", "py", "pytest", "pip", "pip3", "uv",
	"cargo", "rustc", "rustup", "go", "rg", "fd", "gh", "cmake", "ninja", "make", "dotnet",
	"java", "javac", "mvn", "gradle", "curl", "tar", "ssh", "scp", "docker", "kubectl",
	"where", "dir", "findstr", "type", "tree", "find", "chcp", "tasklist", "reg", "pnputil",
	"cl", "msbuild", "clang", "gcc", "g++", "ctest", "tsc", "eslint", "prettier", "vitest", "jest", "vite",
	"bun", "deno", "ruff", "mypy", "winget", "choco", "scoop"
]);
const STRATA_CMD_BUILTINS = new Set(["dir", "type", "tree", "where", "find", "findstr", "chcp"]);
const STRATA_PS_SYNTAX = /(^|[\s;|(&])[A-Z][A-Za-z]+-[A-Z][A-Za-z]+\b|\$(?:\w|\(|\{|env:|PWD|\?)|@[({'"]|\|\s*(?:%|\?)\s*\{|\s-(?:eq|ne|gt|lt|ge|le|like|notlike|match|notmatch|replace|in|notin|contains|and|or|not|is|as)\b|[23456*]>|>>|[\x60;{}']/i;
function strataSplitArgs(cmd) {
	const out = [];
	let cur = "", inQuote = false;
	for (let i = 0; i < cmd.length; i++) {
		const ch = cmd[i];
		if (ch === "\\" && cmd[i + 1] === '"') return null;
		if (ch === '"') { inQuote = !inQuote; continue; }
		if (!inQuote && /\s/.test(ch)) { if (cur.length) { out.push(cur); cur = ""; } continue; }
		cur += ch;
	}
	if (inQuote) return null;
	if (cur.length) out.push(cur);
	return out;
}
function strataUnquotedScan(cmd) {
	let inQuote = false, hasMeta = false, hasComment = false;
	for (let i = 0; i < cmd.length; i++) {
		const ch = cmd[i];
		if (ch === '"') { inQuote = !inQuote; continue; }
		if (!inQuote) {
			if (ch === "#" && (i === 0 || /\s/.test(cmd[i - 1]))) hasComment = true;
			if (/[|&><%*?^()]/.test(ch)) hasMeta = true;
		}
	}
	return { hasMeta, hasComment, unclosed: inQuote };
}
function strataResolveExe(program, env = process.env) {
	if (/[\\/]/.test(program)) return candidateExists(program) && /\.exe$/i.test(program) ? program : null;
	const lower = program.toLowerCase();
	if (STRATA_CMD_BUILTINS.has(lower)) return null;
	const want = lower.endsWith(".exe") ? program : program + ".exe";
	const pathStr = env.PATH ?? env.Path ?? process.env.PATH ?? process.env.Path ?? "";
	for (const dir of pathStr.split(";")) {
		const d = dir.trim().replace(/^"|"$/g, "");
		if (!d) continue;
		const full = join(d, want);
		if (candidateExists(full)) return full;
	}
	return null;
}
function strataResolveGitBash(env = process.env) {
	const pf = env.ProgramFiles ?? process.env.ProgramFiles ?? "C:\\Program Files";
	const lad = env.LOCALAPPDATA ?? process.env.LOCALAPPDATA ?? "";
	const candidates = [
		join(pf, "Git", "bin", "bash.exe"),
		join(pf, "Git", "usr", "bin", "bash.exe"),
		...lad ? [join(lad, "Programs", "Git", "bin", "bash.exe")] : []
	];
	const pathStr = env.PATH ?? env.Path ?? process.env.PATH ?? process.env.Path ?? "";
	for (const dir of pathStr.split(";")) {
		const d = dir.trim().replace(/^"|"$/g, "");
		if (d) candidates.push(join(d, "bash.exe"));
	}
	for (const c of candidates) if (candidateExists(c)) return c;
	return null;
}
function strataComSpec(env = process.env) {
	return env.ComSpec ?? env.COMSPEC ?? process.env.ComSpec ?? process.env.COMSPEC ?? join(env.SystemRoot ?? process.env.SystemRoot ?? "C:\\Windows", "System32", "cmd.exe");
}
/** Route simple Windows developer CLI commands directly or via cmd.exe without spawning powershell.exe (#12270). */
function strataFastPathArgv(command, env = process.env) {
	const trimmed = String(command ?? "").trim();
	if (!trimmed || /[\r\n]/.test(trimmed) || STRATA_PS_SYNTAX.test(trimmed)) return null;
	const scan = strataUnquotedScan(trimmed);
	if (scan.hasComment || scan.unclosed) return null;
	const firstMatch = /^(?:"([^"]+)"|([^\s|&><]+))/.exec(trimmed);
	if (!firstMatch) return null;
	const rawTool = firstMatch[1] ?? firstMatch[2];
	const base = rawTool.split(/[\\/]/).pop().toLowerCase().replace(/\.(?:exe|cmd|bat)$/i, "");
	if (!STRATA_DIRECT_TOOLS.has(base)) return null;
	if (!scan.hasMeta) {
		const parts = strataSplitArgs(trimmed);
		if (parts && parts.length > 0) {
			const exe = strataResolveExe(parts[0], env);
			if (exe) return [exe, ...parts.slice(1)];
		}
	}
	// .cmd/.bat shims (npm, npx, pnpm, yarn), cmd built-ins (dir, type), or simple && / || / | chains run cleanly in cmd.exe
	return [strataComSpec(env), "/d", "/s", "/c", trimmed];
}
function strataCommand(spec, pwshPath) {
	strataConsole(spec);
	const command = String(spec.command), workdir = resolve(String(spec.workdir)), joined = command.replace(/\x60\r?\n/g, " ");
	const folder = /[[\]\x60]/.test(workdir) ? "Set-Location -LiteralPath " + strataQuote(workdir) + " -ErrorAction Stop;" : "";
	const stopped = joined.split(/[;|\n]/).some((part) => /-(?:f\w*|ind?e?x?)\b/i.test(part.split(/\bselect(?:-object)?\s/i).slice(1).join(" ")));
	const [open, close] = /write-error/i.test(joined) ? [".{", "}"] : ["", ""];
	const line = STRATA_BEGIN + STRATA_END(stopped, /\bcatch\b/i.test(joined)) + folder + " ".repeat(64) + open + command + "\n;__strata_end $? $LASTEXITCODE" + close;
	return process.platform === "win32" && line.length + line.split('"').length > 32200 ? folder + command : line;
}
function strataPlanArgv(spec, pwshPath) {
	const refusal = strataBracketCollision(spec.command, spec.workdir);
	if (refusal) return [process.execPath, "-e", "process.stdout.write(" + JSON.stringify(refusal) + ");process.exit(1)"];
	const env = { ...process.env, ...spec.env, ...spec.dshEnv };
	const choice = String(env.STRATA_AGENT_SHELL ?? "auto").trim().toLowerCase();
	if (process.platform === "win32") {
		if (choice === "git-bash") {
			const bash = strataResolveGitBash(env);
			if (bash) return [bash, "-lc", String(spec.command)];
		}
		if (choice === "cmd") return [strataComSpec(env), "/d", "/s", "/c", String(spec.command)];
		if (choice === "auto" || !choice) {
			const fast = strataFastPathArgv(spec.command, env);
			if (fast) return fast;
		}
	}
	return [pwshPath, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", strataCommand(spec, pwshPath)];
}
function strataRefusalHandle(spec, refusal) {
	const buf = Buffer.from(refusal, "utf8");
	const empty = { readFrom: () => ({ text: "", lossy: false, nextOffset: 0 }) };
	const outReader = { readFrom: (from = 0) => ({ text: buf.subarray(Math.min(from, buf.length)).toString("utf8"), lossy: false, nextOffset: buf.length }) };
	let read = false;
	return {
		status: "completed",
		exitCode: 1,
		signal: null,
		observed: { stdout: outReader, stderr: empty },
		done: Promise.resolve(),
		readOutput: () => { if (read) return { delta: "", lossy: false }; read = true; return { delta: refusal, lossy: false }; },
		kill: () => false,
		result: () => Promise.resolve({
			exitCode: 1, signal: null, timedOut: false, aborted: false, timeoutMs: spec.timeoutMs,
			stdout: { text: refusal, truncated: false }, stderr: { text: "", truncated: false }
		})
	};
}
`;

const NEXT = '/** Default SIGTERM→SIGKILL grace period (the `graceMs` config). */\n';
const PREAMBLE_OLD = 'const ENCODING_PREAMBLE = "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); $OutputEncoding = [System.Text.UTF8Encoding]::new($false); ";';
const ARGV_OLD = `\targv(spec) {
\t\treturn [
\t\t\tthis.pwshPath,
\t\t\t"-NoLogo",
\t\t\t"-NoProfile",
\t\t\t"-NonInteractive",
\t\t\t"-Command",
\t\t\t\`\${ENCODING_PREAMBLE}\${spec.command}\`
\t\t];
\t}`;
const ARGV_NEW = `\targv(spec) {
\t\treturn strataPlanArgv(spec, this.pwshPath);
\t}`;
const EXEC_OLD = '\tasync executeArgv(spec, argvOrPrepare, onStarted) {\n';
const EXEC_NEW = '\tasync executeArgv(spec, argvOrPrepare, onStarted) {\n\t\tconst strataRefusal = strataBracketCollision(spec.command, spec.workdir);\n\t\tif (strataRefusal) return strataRefusalHandle(spec, strataRefusal);\n';

const EDITS = [
  ['import { join } from "node:path";', 'import { join, resolve } from "node:path";\nimport { spawnSync } from "node:child_process";'],
  ['import { lstatSync } from "node:fs";', 'import { existsSync, lstatSync, readdirSync } from "node:fs";'],
  ['\tGIT_PAGER: "cat"\n};', '\tGIT_PAGER: "cat",\n\tPYTHONUTF8: "1"\n};'],
  [PREAMBLE_OLD, 'const ENCODING_PREAMBLE = "";'],
  [NEXT, HELPERS + NEXT],
  [ARGV_OLD, ARGV_NEW],
  [EXEC_OLD, EXEC_NEW],
];

export const patchedShellSource = source => patchedSource('shell', EDITS, source);

/** Returns the BUNDLE.json entry. */
export const patchStagedHarnessShell = stagedRoot => patchStagedFile('shell', HARNESS_SHELL_PATCH, EDITS, stagedRoot);
