/**
 * Strata's correction for the text of a read page in the staged Harness (@deepseek-ai/dsh-tool-web 0.2.1-alpha.3).
 *
 * - A page that shows nothing without JavaScript came back as a plain success with an empty text. Now one sentence says so. It is there only for an
 *   answer below HTTP 400 with a script and fewer than 60 characters of text beside the title.
 *   server/agent/agent-bridge.mjs (openedPages) reads the words "This page shows almost no text without JavaScript": change both or none.
 * - The check of the nesting depth looked up tag names in html.toLowerCase(). The Turkish capital I with a dot becomes two characters there, so
 *   after one of them every name was read from the wrong place, no tag was closed, and a page with more than 512 elements was left out as "unable
 *   to convert safely". Only A to Z are made small now; tag names have no other letters. The depth limit is unchanged.
 * - The same check looked for the end of an open comment again at every "<". A page of open comments, 500,000 characters, stopped the Harness for
 *   more than a minute. The place of the end is kept now; the answer is the same.
 * - The converter asks a table for its rows again for every row and every column, and the page listed them anew each time. A list of 500 rows and
 *   8 columns stopped the Harness, and so every chat, for 15 seconds, one of 7,000 rows for minutes. They are listed once now; the text is the same.
 */
import { patchStagedFile, patchedSource } from './harness-patch.mjs';

export const HARNESS_WEB_PAGE_PATCH = Object.freeze({
  id: 'strata-fetch-script-page-v2',
  package: '@deepseek-ai/dsh-tool-web',
  version: '0.2.1-alpha.3',
  file: 'node_modules/@deepseek-ai/dsh-tool-web/lib/index.js',
  beforeSha256: 'a8313d4e02c751f79d0f91dceb8dfcaa29e7c7a0299ab0d7f8db65471217b0c8',
});

const HELPER = `/** Strata patch ${HARNESS_WEB_PAGE_PATCH.id}: a page with a script and almost no text beside its title says so. The host reads this sentence. */
function strataScriptPageNote(result, text) {
	const html = result.body.content;
	if (result.body.kind !== "html" || result.statusCode >= 400 || text.length > 5e3 || text.startsWith("[HTML content omitted") || !/<script\\b/i.test(html)) return "";
	// The title as the converter writes it, not one in a comment or a script.
	const head = html.replace(/<!--[\\s\\S]*?(?:--!?>|$)|<(script|style)(?=[\\s>/])[\\s\\S]*?(?:<\\/\\1(?=[\\s>/])|$)/gi, "");
	const title = /<title(?=[\\s>])[^<>]*>([^<]{1,5000})/i.exec(head)?.[1];
	let chars = text.trim().length;
	try {
		if (title !== void 0) chars -= turndown.turndown("<title>" + title + "</title>").length;
	} catch {}
	if (chars >= 60 || chars > 0 && html.length <= 500) return "";
	return "\\n\\n(This page shows almost no text without JavaScript. Try another source, or the browser tool if you have it.)";
}
`;

/** A rule that converts nothing. Its filter sees a table before the rows and cells in it. */
const ROWS = `turndown.addRule("strataTableRows", {
	filter(node) {
		if (node.nodeName === "TABLE" && !Object.hasOwn(node, "rows")) Object.defineProperty(node, "rows", { value: Array.from(node.rows) });
		return false;
	},
	replacement: () => ""
});
`;

/** [old, new] pairs, each `old` present exactly once in the pinned source. */
const EDITS = [
  ['\tlet inComment = false;\n', '\tlet inComment = false;\n\tlet commentEnd = -2;\n'],
  ['\t\t\tconst end = html.indexOf("-->", offset);\n', '\t\t\tif (commentEnd !== -1 && commentEnd < offset) commentEnd = html.indexOf("-->", offset);\n\t\t\tconst end = commentEnd;\n'],
  ['\tconst lowerHtml = html.toLowerCase();\n', '\tconst lowerHtml = html.replace(/[A-Z]+/g, (letters) => letters.toLowerCase());\n'],
  ['/** Render one GFM table cell without interpreting HTML span counts. */\n', `${ROWS}/** Render one GFM table cell without interpreting HTML span counts. */\n`],
  ['/**\n* The uncached conversion behind {@link renderFetchOutput}.', `${HELPER}/**\n* The uncached conversion behind {@link renderFetchOutput}.`],
  ['\tconst prefix = `${header}${rendered.text}`;\n', '\tconst prefix = `${header}${rendered.text}${strataScriptPageNote(result, rendered.text)}`;\n'],
];

/** The patched text of the pinned source (exported for the tests). Throws when an edit does not find its text exactly once. */
export const patchedWebPageSource = source => patchedSource('web page', EDITS, source);

/** Patch only a flattened, disposable staged Harness; returns the BUNDLE.json provenance entry. Refuses before writing on any mismatch. */
export const patchStagedHarnessWebPage = stagedRoot => patchStagedFile('web page', HARNESS_WEB_PAGE_PATCH, EDITS, stagedRoot);
