/**
 * Strata's correction for the staged Harness search tools (#5964): one unreadable folder no longer blanks a whole glob / grep.
 *
 * @deepseek-ai/dsh-tool-fs-search 0.2.1-alpha.3 treats every ripgrep exit code other than 0 and 1 as a failure. ripgrep exits 2 when it
 * walked past a folder it may not read (on Windows an ordinary case: "rg: C:\...\locked: IO error for operation on ...: Access is denied.
 * (os error 5)") and still prints everything it found, so the tool threw the found paths and matches away. After this patch an exit 2
 * whose stderr lines are ALL errors of the system about single files or folders (no access, held open, gone meanwhile, a file named nul) returns what was found, and the result says that it is
 * partial and how much was skipped. A search root that cannot be there (missing, or a pattern given as path), a pattern ripgrep rejects, any other stderr line, a stderr tail that was cut short, a signal and an abort fail as before.
 *
 * The note travels from the tool body to its result text by the call's argument object: the Harness runs execute(exec.arguments, exec)
 * and later render(exec.arguments, value) with that same object (dsh-tools createSuccessResult), while the value itself is snapshotted.
 * The output schema is unchanged.
 *
 * The NAME of a skipped file or folder can lie in a folder that the person blocked, and this package does not know those. It prints a name only when
 * the gate vouches for it: a function (path as ripgrep printed it) => true at exec[Symbol.for('strata.searchMayName')]. Without the gate: the number.
 *
 * More repairs of the same calls: on Windows a backslash in a glob is a separator (src\**\*.js found nothing), but \[id\] and \{a\} stay escaped;
 * [id] in a glob also means a folder or file with exactly that name (app/[id]/*.js, as glob itself prints it); grep reads hidden files such as
 * .github and obeys .gitignore without a repository, and says so when it found nothing and such a file lies at the search root or above it in
 * the project; a line that is too long is cut around the match and not behind its first 2,000 bytes.
 *
 * Because of that, grep leaves out files that usually hold secrets (STRATA_SECRET below), whatever their case. The matches are dropped here, before the
 * value, the text, the card and the saved full result exist, and the result does not count them: a count would tell whether a guess at a key is right.
 * (They still count for the cap of the raw output, 20 MB.) .env.example, .env.sample, .env.template and *.pub stay. A file that `path` names directly
 * is searched; whether it may be opened is the gate's business. A folder that `path` names is a search like any other, judged by its real path, so a
 * link, a short name or a dot at its end hides nothing. When it lies in a left-out folder itself (.aws, an environment named .env) the result says so;
 * that depends on the path alone. glob is unchanged: it shows names, as before the patch, and never text.
 *
 * $ also means the end of a line in a file with Windows line ends (--crlf; ripgrep refuses that beside \r in the pattern). A glob with a / counts from the
 * folder in `path`, and may begin with ./ or be a full path (strataGlobs). A letter such as ä is found in files in the old code page too.
 *
 * A bad line in an ignore file is no fault of the search. ripgrep prints it on stderr and goes on, so it is not taken for an error of the pattern.
 */
import { patchStagedFile, patchedSource } from './harness-patch.mjs';

export const HARNESS_SEARCH_PATCH = Object.freeze({
  id: 'strata-fs-search-partial-v8',
  package: '@deepseek-ai/dsh-tool-fs-search',
  version: '0.2.1-alpha.3',
  file: 'node_modules/@deepseek-ai/dsh-tool-fs-search/lib/index.js',
  // the npm tarball's lib/index.js and the staged copy in the 0.2.15 app are byte-identical (checked 11-16)
  beforeSha256: '8d64d2e8a5310b442ae66bc0daf7d6957ec095dbe43cabd9eb208f7370e381ed',
});

const HELPERS = `/**
* Strata patch ${HARNESS_SEARCH_PATCH.id} (#5964): ripgrep exits 2 when it walked past a folder it may not read and still prints what it
* found. When every stderr line is an error of the system about one file or folder, the found results are returned and marked partial; anything else fails as before.
*/
const strataPartialSearches = new WeakMap();
const STRATA_UNREADABLE_LINE = /^rg: (.+?): (?:IO error for operation on .+|.*\\(os error \\d+\\)\\s*|.*(?:Permission denied|Access is denied).*)$/;
function strataUnreadablePaths(text, lossy, root) {
	if (lossy || /regex parse error|error parsing glob/i.test(text)) return null;
	const lines = String(text).split(/\\r?\\n/).filter((line) => line.trim().length > 0);
	if (lines.length === 0) return null;
	const paths = [];
	for (const line of lines) {
		const match = STRATA_UNREADABLE_LINE.exec(line.trimEnd());
		if (match === null || match[1] === root && !/\\(os error (?:5|13|32|33)\\)$/.test(line.trimEnd())) return null;
		if (!paths.includes(match[1])) paths.push(match[1]);
	}
	return paths;
}
/** Without the lines about ignore files. The first of a file starts with "rg: ", the next ones do not. */
const STRATA_IGNORE_LINE = /^(?:rg: )?.*(?:\\.(?:git|rg)?ignore|[\\\\/](?:ignore|exclude)): line \\d+: /;
function strataOwnErrors(text) {
	return text.split("\\n").filter((line) => !STRATA_IGNORE_LINE.test(line)).join("\\n").replace(/Consider enabling multiline mode[^]*/, "grep looks at each line alone. Search for one of the lines.").replace(/(?:rg: )?No files were searched[^]*/, "No file was searched: none fits include, or .gitignore leaves them out. An include looks like *.js or src/**.");
}
/** Only the gate knows the blocked folders of the person: a name is printed when it vouches for it. */
function strataMayName(exec, path) {
	const may = exec[Symbol.for("strata.searchMayName")];
	return typeof may === "function" && may(path) === true;
}
/** The stderr of a failed search without the lines about files that nobody vouches for. The search root was named by the call itself. */
function strataFailureText(exec, text, lossy, root) {
	const lines = String(text).split(/\\r?\\n/), kept = (lossy ? lines.slice(1) : lines).filter((line) => {
		const path = /^rg: (.+?): /.exec(line)?.[1];
		return path === void 0 || path === root || /^(?:regex parse error|error parsing glob)/.test(path) || strataMayName(exec, path);
	});
	return kept.length === lines.length ? text : [...kept, "(some files or folders could not be read)"].join("\\n").trim();
}
function strataNotePartial(args, exec, paths = [], folder = false) {
	if (paths.length === 0 && !folder || args === null || typeof args !== "object") return;
	const names = [];
	for (const path of paths) if (names.length < 5 && strataMayName(exec, path)) names.push(path);
	strataPartialSearches.set(args, { count: paths.length, names, folder });
}
function strataPartialText(args) {
	const note = args !== null && typeof args === "object" ? strataPartialSearches.get(args) : void 0;
	if (note === void 0) return "";
	const { names } = note, shown = names.length === 0 ? "" : ": " + names.join(", ") + (note.count > names.length ? ", ..." : "");
	return (note.ignored ? "\\n\\n(Files named in .gitignore were not searched. Name one in path to search it.)" : "") + (note.folder ? "\\n\\n(This folder is left out of searches: folders with such a name usually hold secrets. Only a file that path names is searched there.)" : "") + (note.count === 0 ? "" : note.count === 1 ? \`\\n\\n(Partial result: 1 file or folder could not be read and was skipped\${shown}. Its matches are not listed.)\`
		: \`\\n\\n(Partial result: \${note.count} files or folders could not be read and were skipped\${shown}. Their matches are not listed.)\`);
}
/**
* A backslash is a separator on Windows, but not in \\[id\\] and \\{a\\}, nor before [ or { where a name begins (app/\\[id]). Inside a name of a glob that
* also has a / (app/x\\[1]) it can be either, so both are asked for. [id] also stands for the name [id] itself: the glob gets both readings, or only the
* name when the letters are no range (user-id). What is escaped already stays: \\[ or [[] or []].
*/
function strataGlob(glob) {
	const win = process.platform === "win32", mark = glob.includes("/") ? "\\x01" : "/";
	const text = win ? glob.replace(/(?<=[^\\\\/{,])\\\\(?=\\[\\[?[^[\\]\\\\]*\\]|\\{[^{}\\\\]*\\})/g, mark).replace(/\\\\(?![[\\]{}])/g, "/") : glob;
	return text.replace(/(\\\\.|\\[[!^]?[[\\]]\\])|\\x01?(\\[\\[[^[\\]\\\\/]+\\]\\]|\\[[^[\\]\\\\/]+\\])/gs, (found, escaped, part) => {
		if (escaped !== void 0) return found;
		const name = part.replace(/[[\\]{},*?]/g, "\\\\$&"), ways = [...part.matchAll(/(.)-([^\\]])/gs)].some(([, from, to]) => from > to) ? [name] : [part, name];
		if (found !== part) ways.splice(0, 9, ...ways.map((way) => "/" + way), name);
		return ways.length === 1 ? name : "{" + ways.join(",") + "}";
	}).replaceAll("\\x01", "/");
}
/**
* The globs for ripgrep. It compares a glob that has a / with each path as it prints it, and that begins with the search root as the call named it: so the
* root goes in front. "src/*.js" beside the path "src" was meant from the working directory, and is still found. A pattern that leaves the root would find
* nothing: the error says how to ask, and that new call is judged by the gate like any other.
*/
function strataGlobs(glob, path = ".", workdir) {
	const flat = (name) => process.platform === "win32" ? name.replaceAll("\\\\", "/") : name, same = (name) => process.platform === "win32" ? name.toLowerCase() : name;
	const raw = flat(glob);
	if (!raw.includes("/") || /^(?:!|\\*\\*\\/)/.test(raw)) return ["--glob=" + strataGlob(glob)];
	const top = flat(resolve(workdir, path)).replace(/\\/$/, "") + "/", full = raw.startsWith("../") ? posix.normalize(top + raw) : raw;
	if (same(full).startsWith(same(top))) glob = (full === raw ? glob : full).slice(top.length);
	else if (full !== raw || /^[a-z]:\\//i.test(raw)) {
		const at = full.search(/[^/]*[*?[{]|[^/]*$/);
		throw new Error(\`\${JSON.stringify(glob)} is outside the folder that is searched. Nothing was searched. Send \${JSON.stringify(full.slice(0, at))} as path and \${JSON.stringify(full.slice(at))} as the glob.\`);
	}
	const text = strataGlob(glob).replace(/^(?:\\.?\\/+)+/, ""), root = flat(toWorkdirRelative(path, workdir)).replace(/^(?:\\.\\/+)+|^\\.$/, "").replace(/\\/+$/, "").replace(/[[\\]{},*?]/g, "\\\\$&");
	return [...root === "" ? [] : [\`--glob=\${root}/\${text}\`], "--glob=/" + text];
}
/** The pattern, in which a letter of U+00A0 to U+00FF also stands for its one byte in the old code page. Not beside a class: there it would mean other signs. */
function strataPattern(pattern) {
	return pattern.includes("[") ? pattern : pattern.replace(/\\\\[^]|[\\xa0-\\xff]/g, (sign) => sign.length > 1 ? sign : \`(?:\${sign}|(?-u:\\\\x\${sign.charCodeAt().toString(16)}))\`);
}
/** Where the first match of each line starts, in bytes. Travels like the note of a partial result. */
const strataStarts = new WeakMap();
/** Whether a .gitignore holds for a search of this folder: in it, or above it up to the working directory and the top of its repository. */
function strataIgnoreFile(root, workdir) {
	const has = (dir, name) => statSync(join(dir, name), { throwIfNoEntry: false }) !== void 0;
	try {
		const home = strataRealPath(workdir), start = strataRealPath(resolve(workdir, root ?? "."));
		if (!statSync(start).isDirectory()) return false;
		let found = has(start, ".gitignore"), own = found;
		for (let dir = start; !has(dir, ".git"); found ||= has(dir, ".gitignore")) {
			if (dir === home) own = found;
			if (dir === (dir = resolve(dir, ".."))) return own;
		}
		return found;
	} catch {
		return false;
	}
}
function strataNoteIgnored(args, root, workdir) {
	const note = strataPartialSearches.get(args) ?? { count: 0, names: [] };
	if (!note.folder && strataIgnoreFile(root, workdir)) strataPartialSearches.set(args, { ...note, ignored: true });
}
/** Files that usually hold secrets, and the few names like them that do not. */
const STRATA_SECRET = /(?:^|[\\\\/])(?:\\.(?:aws|ssh|azure|kube|gnupg|config[\\\\/]gcloud|credentials[^\\\\/]*|env(?:rc|s)?(?:[^a-z\\\\/][^\\\\/]*)?)(?:[\\\\/]|$)|(?:\\.docker[\\\\/]config\\.json|\\.npmrc|[._]netrc|\\.pypirc|\\.git-credentials|\\.pgpass|\\.htpasswd|id_(?:rsa|dsa|ecdsa|ed25519)[^\\\\/]*|[^\\\\/]*\\.(?:pem|key|p12|pfx|kdbx))$)/i;
const STRATA_NO_SECRET = /(?:\\.pub|(?:^|[\\\\/])\\.env\\.(?:example|sample|template))$/i;
const strataSecret = (path) => STRATA_SECRET.test(path) && !STRATA_NO_SECRET.test(path);
/** The one real path behind a spelling. The system drops dots and spaces at the end of a name; the call below would not find it with them. */
function strataRealPath(path) {
	const at = process.platform === "win32" ? path.replace(/([^\\\\/. ])[. ]+(?=[\\\\/]|$)/g, "$1") : path;
	try {
		return realpathSync.native(at);
	} catch {
		return at;
	}
}
/**
* What a grep leaves out. Paths are judged below the working directory, or whole outside of it. The root is looked up once per call; ripgrep prints
* each path as that root, as it was named, and the rest, and follows no links, so the rest is only text. A file named by the call is printed as named.
*/
function strataLeftOut(root, workdir) {
	if (root === void 0) return { of: strataSecret, folder: false };
	const home = strataRealPath(workdir), real = strataRealPath(resolve(workdir, root)), at = toWorkdirRelative(real, home), base = at === "." ? "" : at + sep;
	const down = isAbsolute(base) ? relative(real, home) : "", inner = down === "" || down.startsWith("..") || isAbsolute(down) ? null : down + sep;
	const of = (path) => {
		if (path === root) return false;
		const rest = (path.startsWith(root) ? path.slice(root.length) : path).replace(/^[\\\\/]+/, "");
		return strataSecret(inner !== null && rest.slice(0, inner.length).replaceAll("/", sep) === inner ? rest.slice(inner.length) : base + rest);
	};
	let folder = inner === null && STRATA_SECRET.test(base);
	if (folder) try {
		folder = statSync(real).isDirectory();
	} catch {
		folder = false;
	}
	return { of, folder };
}
`;

/** [old, new] pairs, each `old` present exactly once in the pinned source. */
const EDITS = [
  ['import { isAbsolute, join, parse, relative, sep } from "node:path";', 'import { isAbsolute, join, parse, posix, relative, resolve, sep } from "node:path";'],
  ['import { existsSync } from "node:fs";', 'import { existsSync, realpathSync, statSync } from "node:fs";'],
  ['`--glob=${input.pattern}`,', '...strataGlobs(input.pattern, input.path, workdir),'],
  ['`--glob=${input.include}`', '...strataGlobs(input.include, input.path, workdir)'],
  ['const parts = ["--json", `--regexp=${input.pattern}`', 'const parts = ["--json", "--no-require-git", "--hidden", .../\\r|\\\\r|\\\\x0d/i.test(input.pattern) ? [] : ["--crlf"], `--regexp=${strataPattern(input.pattern)}`'],
  ['function buildGlobCommand(input) {', 'function buildGlobCommand(input, workdir) {'], ['function buildGrepCommand(input) {', 'function buildGrepCommand(input, workdir) {'],
  ['await ctx.workingDirectory.ensure(exec.agent, exec.signal);\n\tlet handle;', 'await ctx.workingDirectory.ensure(exec.agent, exec.signal);\n\targv = argv(workdir);\n\tlet handle;'],
  // folders that only hold secrets, or a virtual environment named .env, are not walked at all; the names of files are judged in execute
  ['\tif (input.path !== void 0) parts.push("--", input.path);\n\treturn parts;\n}\n/**\n* The uniform malformed',
   '\tparts.push("--glob=!.git", "--iglob=!{.env,.aws,.azure,.kube,.gnupg}/");\n\tif (input.path !== void 0) parts.push("--", input.path);\n\treturn parts;\n}\n/**\n* The uniform malformed'],
  ['line: lines.text.replace(/\\r?\\n$/, "")\n', 'line: lines.text.replace(/\\r?\\n$/, ""),\n\t\tstart: data.submatches?.[0]?.start\n'],
  ['function previewLine(line, maxBytes) {\n', 'function previewLine(line, maxBytes, start = 0) {\n\tif (start > maxBytes * .9 && Buffer.byteLength(line) > maxBytes) {\n\t\tconst bytes = Buffer.from(line);\n\t\tlet from = start - (maxBytes >> 2), to = Math.min(from + maxBytes, bytes.length);\n\t\twhile ((bytes[from] & 192) === 128) from++;\n\t\twhile (to < bytes.length && (bytes[to] & 192) === 128) to--;\n\t\treturn "... " + bytes.toString("utf8", from, to) + (to < bytes.length ? " ..." : "") + " (line truncated)";\n\t}\n'],
  ['function retainGrepMatches(matches, maxMatches, maxLineBytes) {', 'function retainGrepMatches(matches, maxMatches, maxLineBytes, starts = []) {'],
  ['\tfor (const match of matches) retainer.push({\n\t\t...match,\n\t\tline: previewLine(match.line, maxLineBytes)\n\t});', '\tmatches.forEach((match, i) => retainer.push({\n\t\t...match,\n\t\tline: previewLine(match.line, maxLineBytes, starts[i])\n\t}));'],
  ['presentationMeta: (_args, value) => grepSearchMeta(retainGrepMatches(value.matches, caps.maxMatches, caps.maxLineBytes),', 'presentationMeta: (_args, value) => grepSearchMeta(retainGrepMatches(value.matches, caps.maxMatches, caps.maxLineBytes, strataStarts.get(_args)),'],
  ['matches.map((match) => ({\n\t\t\t...match,\n\t\t\tline: previewLine(match.line, caps.maxLineBytes)', 'matches.map((match, i) => ({\n\t\t\t...match,\n\t\t\tline: previewLine(match.line, caps.maxLineBytes, strataStarts.get(exec.arguments)?.[i])'],
  ['\t\t\tif (run.noMatches) return { matches: [] };\n', '\t\t\tif (run.noMatches) {\n\t\t\t\tstrataNoteIgnored(args, input.path, run.workdir);\n\t\t\t\treturn { matches: [] };\n\t\t\t}\n'],
  ['\t\t\t\tall.push(match);\n\t\t\t}\n\t\t\treturn { matches: all };', '\t\t\t\tall.push(match);\n\t\t\t\tstarts.push(raw.start);\n\t\t\t}\n\t\t\tstrataStarts.set(args, starts);\n\t\t\tif (all.length === 0) strataNoteIgnored(args, input.path, run.workdir);\n\t\t\treturn { matches: all };'],
  ['let rgPathPromise;\n', `${HELPERS}let rgPathPromise;\n`],
  ['\tif (outcome.exitCode !== 0 && outcome.exitCode !== 1) throw classifyRunFailure(toolName, outcome.exitCode, stderr.text, stderr.lossy);\n\treturn {\n\t\tstdout: completeStdout(toolName, stdout, rawOutputMaxBytes),\n\t\tnoMatches: outcome.exitCode === 1,\n\t\tworkdir\n\t};',
   '\tconst errors = strataOwnErrors(stderr.text), unreadable = outcome.exitCode === 2 ? strataUnreadablePaths(errors, stderr.lossy, argv.at(-1)) : null;\n\tif (outcome.exitCode !== 0 && outcome.exitCode !== 1 && unreadable === null) throw classifyRunFailure(toolName, outcome.exitCode, strataFailureText(exec, errors, stderr.lossy, argv.at(-1)), stderr.lossy);\n\tconst complete = completeStdout(toolName, stdout, rawOutputMaxBytes);\n\treturn {\n\t\tstdout: complete,\n\t\tnoMatches: outcome.exitCode === 1 || unreadable !== null && complete.trim().length === 0,\n\t\tworkdir,\n\t\t...unreadable !== null ? { unreadable } : {}\n\t};'],
  ['\t\t\tconst run = await runRipgrep(ctx, exec, "glob", buildGlobCommand(input), caps.rawOutputMaxBytes, caps.graceMs, caps.stderrMaxBytes);\n',
   '\t\t\tconst run = await runRipgrep(ctx, exec, "glob", (workdir) => buildGlobCommand(input, workdir), caps.rawOutputMaxBytes, caps.graceMs, caps.stderrMaxBytes);\n\t\t\tstrataNotePartial(args, exec, run.unreadable);\n'],
  ['\t\t\tconst run = await runRipgrep(ctx, exec, "grep", buildGrepCommand(parseGrepArgs(args)), caps.rawOutputMaxBytes, caps.graceMs, caps.stderrMaxBytes);\n',
   '\t\t\tconst input = parseGrepArgs(args);\n\t\t\tconst run = await runRipgrep(ctx, exec, "grep", (workdir) => buildGrepCommand(input, workdir), caps.rawOutputMaxBytes, caps.graceMs, caps.stderrMaxBytes);\n\t\t\tconst leftOut = strataLeftOut(input.path, run.workdir);\n\t\t\tstrataNotePartial(args, exec, run.unreadable?.filter((path) => !leftOut.of(path)), leftOut.folder);\n'],
  ['\t\t\tfor (const raw of parseGrepMatches(run.stdout)) {\n',
   '\t\t\tconst starts = [];\n\t\t\tlet file, skip = false;\n\t\t\tfor (const raw of parseGrepMatches(run.stdout)) {\n\t\t\t\tif (raw.path !== file) skip = leftOut.of(file = raw.path);\n\t\t\t\tif (skip) continue;\n'],
  ['Returns matching lines with line numbers, grouped by file. Returns up to', 'Returns matching lines with line numbers, grouped by file. Skips .env, key and locked files. Returns up to'],
  ['\t\t\t\ttext: renderGlobPaths(value.paths, caps, value.root)\n', '\t\t\t\ttext: renderGlobPaths(value.paths, caps, value.root) + strataPartialText(_args)\n'],
  ['\t\t\t\ttext: renderGlobPaths(paths, caps, value.root, spillRef)\n', '\t\t\t\ttext: renderGlobPaths(paths, caps, value.root, spillRef) + strataPartialText(exec.arguments)\n'],
  ['\t\t\t\ttext: formatRetainedGrep(retainGrepMatches(value.matches, caps.maxMatches, caps.maxLineBytes))\n', '\t\t\t\ttext: formatRetainedGrep(retainGrepMatches(value.matches, caps.maxMatches, caps.maxLineBytes, strataStarts.get(_args))) + strataPartialText(_args)\n'],
  ['\t\t\t\ttext: formatRetainedGrep(retainGrepMatches(matches, caps.maxMatches, caps.maxLineBytes), spillRef)\n', '\t\t\t\ttext: formatRetainedGrep(retainGrepMatches(matches, caps.maxMatches, caps.maxLineBytes, strataStarts.get(exec.arguments)), spillRef) + strataPartialText(exec.arguments)\n'],
];

/** The patched text of the pinned source (exported for the tests). Throws when an edit does not find its text exactly once. */
export const patchedSearchSource = source => patchedSource('search', EDITS, source);

/**
 * Patch only a flattened, disposable staged Harness. Returns the BUNDLE.json provenance entry, as harness-budget.mjs does.
 * An unknown package, version or source, a linked file or a repeat application fails before anything is written.
 */
export const patchStagedHarnessSearch = stagedRoot => patchStagedFile('search', HARNESS_SEARCH_PATCH, EDITS, stagedRoot);
