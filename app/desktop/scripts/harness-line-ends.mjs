/**
 * Strata's correction for the staged Harness file tools: a change of one line leaves every other byte of the file as it was.
 *
 * @deepseek-ai/dsh-fs-local 0.2.1-alpha.3 drops the byte order mark on every edit and write (Windows PowerShell 5.1 then reads the script in
 * the old code page), gives the whole file one kind of line end after an edit, and stores a write with LF in a file that had CRLF. After this
 * patch an edit replaces only its own place in the file. A write keeps the mark and the line ends: the unchanged lines at both ends of the file
 * their own (all lines, when their number stays the same), new lines the usual one of the file. A write whose text itself holds CRLF is stored as
 * given, and so is a new file, only a script of PowerShell that gets its first letters beyond ASCII gets a mark on Windows: without one PowerShell 5.1 reads
 * it in the old code page, and its words come out wrong; one that is UTF-8 without a mark already stays so. A write of exactly the text that the file has is
 * stored as given too: it can only mean the mark and the line ends, which the model cannot see (a JSON file with a mark, a shell script with CRLF); the mark of
 * such a PowerShell script stays. The model sees the same text as before.
 * On Linux and macOS a new file gets the rights that every other program gives it (umask), not 600: a web server could not read a new page.
 * A write to a file that was read and is gone meanwhile (a command moved it) makes a new one. It was refused again and again with "re-read the file".
 */
import { patchStagedFile, patchedSource } from './harness-patch.mjs';

export const HARNESS_LINE_ENDS_PATCH = Object.freeze({
  id: 'strata-fs-line-ends-v5',
  package: '@deepseek-ai/dsh-fs-local',
  version: '0.2.1-alpha.3',
  file: 'node_modules/@deepseek-ai/dsh-fs-local/lib/index.js',
  beforeSha256: '63fbb41d2c33e07111884b798be507e68c2752acab8249c821c20ade436e894f',
});

const HELPERS = String.raw`/**
* Strata patch ${HARNESS_LINE_ENDS_PATCH.id}: the byte order mark and the line ends of a file stay as they are. TextDecoder drops the mark, so
* it is read from the bytes.
*/
const strataBom = (bytes) => bytes[0] === 239 && bytes[1] === 187 && bytes[2] === 191 ? "\ufeff" : "";
const strataWithBom = (bom, text) => text.startsWith("\ufeff") ? text : bom + text;
const strataBeyond = (text) => /[^\x00-\x7f]/.test(text);
/** The mark of the new text: the one of the file, or one for a script that gets its first letters beyond ASCII. */
const strataMark = (path, text, { raw, bom } = { raw: "", bom: "" }) => bom || (process.platform === "win32" && /\.ps[md]?1$/i.test(path) && strataBeyond(text) && !strataBeyond(raw) ? "\ufeff" : "");
/** What new lines of the file end with: its more frequent line end. */
const strataUsualEnd = (raw) => (raw.split("\r\n").length - 1) * 2 > raw.split("\n").length - 1 ? "\r\n" : "\n";
/** text (LF) with the line ends of old: with as many lines as before each line keeps its own, else the unchanged ones at both ends do. */
function strataKeepEnds(old, text, usual) {
	const was = old.split("\n"), now = text.split("\n"), ends = new Array(now.length).fill(usual);
	const end = (i) => i === was.length - 1 ? usual : was[i].endsWith("\r") ? "\r\n" : "\n";
	const same = (i, j) => was[i] === now[j] || was[i] === now[j] + "\r";
	const sameCount = was.length === now.length;
	let head = 0;
	for (; head < was.length && head < now.length && (sameCount || same(head, head)); head++) ends[head] = end(head);
	for (let k = 1; k <= Math.min(was.length, now.length) - head && same(was.length - k, now.length - k); k++) ends[now.length - k] = end(was.length - k);
	return now.map((line, i) => i === now.length - 1 ? line : line + ends[i]).join("");
}
/** The edit made in the text as it stands in the file. original.content is original.raw with LF; the caller has checked the edit on it. */
function strataEditRaw(original, edited, edit) {
	const { raw } = original;
	if (!raw.includes("\r\n")) return edited;
	const oldText = normalizeLineEndings(edit.oldString), newText = normalizeLineEndings(edit.newString), usual = strataUsualEnd(raw);
	let at = 0, crlf = raw.indexOf("\r\n");
	const take = (count) => {
		const from = at;
		for (; crlf !== -1 && crlf - at < count; crlf = raw.indexOf("\r\n", at)) {
			count -= crlf - at + 1;
			at = crlf + 2;
		}
		at += count;
		return raw.slice(from, at);
	};
	return original.content.split(oldText).map((part, i) => (i === 0 ? "" : strataKeepEnds(take(oldText.length), newText, usual)) + take(part.length)).join("");
}
/** What a write stores over an existing text file. */
function strataWriteForm(form, content, path) {
	if (content === normalizeLineEndings(form.raw)) return /\.ps[md]?1$/i.test(path) && strataBeyond(content) ? strataWithBom(form.bom, content) : content;
	return strataWithBom(strataMark(path, content, form), !form.raw.includes("\r\n") || content.includes("\r\n") ? content : strataKeepEnds(form.raw, content, strataUsualEnd(form.raw)));
}
`;

/** [old, new] pairs, each `old` present exactly once in the pinned source. */
const EDITS = [
  ['if (mode !== void 0) await handle.chmod(mode);', 'if (platform !== "win32" || mode !== void 0) await handle.chmod(mode ?? 438 & ~process.umask());'],
  ['function countOccurrences(content, needle) {\n', `${HELPERS}function countOccurrences(content, needle) {\n`],
  ['\t\tlineEndings: detectLineEndings(raw)\n', '\t\tlineEndings: detectLineEndings(raw),\n\t\traw,\n\t\tbom: strataBom(buffer)\n'],
  ['const content = restoreLineEndings(edited.content, original.lineEndings);', 'const strataEdited = strataEditRaw(original, edited.content, edit), content = original.raw.startsWith("\\ufeff") ? original.bom + strataEdited : strataWithBom(strataMark(target.targetKey, strataEdited, original), strataEdited);'],
  ['async function readTextForDiff(absolutePath, maxBytes, signal) {', 'async function readTextForDiff(absolutePath, maxBytes, signal, form) {'],
  ['\t\t\treturn normalizeLineEndings(new TextDecoder("utf-8", { fatal: true }).decode(basis));\n',
   '\t\t\tconst raw = new TextDecoder("utf-8", { fatal: true }).decode(basis);\n\t\t\tObject.assign(form, { raw, bom: strataBom(basis) });\n\t\t\treturn normalizeLineEndings(raw);\n'],
  ['\t\t\tif (expected?.kind === "replaceIfVersion") {\n\t\t\t\tif (!existing) throw new FsError(`cannot write "${target.displayPath}": file no longer exists`, "FS_STALE_VERSION");\n', '\t\t\tif (expected?.kind === "replaceIfVersion" && existing) {\n'],
  ['\t\t\tconst before = existing !== null && Buffer.byteLength(content, "utf8") < this.config.diffBasisMaxBytes ? await readTextForDiff(target.targetKey, this.config.diffBasisMaxBytes, signal) : null;\n\t\t\tawait writeFileAtomic(target.targetKey, content, existing?.mode, signal,',
   '\t\t\tconst form = {};\n\t\t\tconst before = existing !== null && Buffer.byteLength(content, "utf8") < this.config.diffBasisMaxBytes ? await readTextForDiff(target.targetKey, this.config.diffBasisMaxBytes, signal, form) : null;\n\t\t\tawait writeFileAtomic(target.targetKey, before === null ? strataWithBom(strataMark(target.targetKey, content), content) : strataWriteForm(form, content, target.targetKey), existing?.mode, signal,'],
];

/** The patched text of the pinned source (exported for the tests). Throws when an edit does not find its text exactly once. */
export const patchedLineEndsSource = source => patchedSource('line ends', EDITS, source);

/** Patch only a flattened, disposable staged Harness; returns the BUNDLE.json provenance entry. Refuses before writing on any mismatch. */
export const patchStagedHarnessLineEnds = stagedRoot => patchStagedFile('line ends', HARNESS_LINE_ENDS_PATCH, EDITS, stagedRoot);
