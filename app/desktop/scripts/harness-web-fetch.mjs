/**
 * Strata's correction for the staged Harness page reader (@deepseek-ai/dsh-web-fetch-http 0.2.1-alpha.3). Five faults of reading one page:
 *
 * - A page that names its character set only in its own <meta> was read as UTF-8, and Node reads windows-1252 as latin1, so umlauts, the euro
 *   sign and quotes were lost. The name in the page counts when the HTTP header has none; a page without any name stays UTF-8.
 * - The limit of characters was applied to the raw page, so long styles and scripts pushed the article out. Only when a page is longer than the
 *   limit, the contents of scripts and styles and the comments go first (the converter drops them anyway), then drawings (svg). The empty script
 *   tags stay: harness-web-page.mjs looks for them. Such words inside an attribute or a text field are no script and no comment.
 * - A redirect to another site was refused without its address. The message names it now. It is still not followed, and an address with a user
 *   name or password is refused before this message.
 * - Without an answer for ipv4only.arpa no site with an IPv6 address could be read. That name shows whether this network turns IPv6 into IPv4
 *   (NAT64). Without the answer an IPv6 address is used only if it cannot stand for an IPv4 address of the own network, in none of the forms of
 *   RFC 6052; the other addresses of the site are used instead. So nothing can be reached that was refused before. Most IPv6 addresses hold a row of
 *   zeros, which reads as 0.0.0.0/8, and are not used: in such a network a site is read over IPv4, and one that has only IPv6 often not at all.
 * - The refusal of an address of this computer (a dev server) named no way that works. It is still refused; the message names the shell, but not for
 *   the name of another site that points to this computer. The refusal of a file that is no text names the shell too.
 *
 * Pages that fit the limit reach the model as before, byte for byte. Limits of size and time and the address checks are unchanged.
 */
import { patchStagedFile, patchedSource } from './harness-patch.mjs';

export const HARNESS_WEB_FETCH_PATCH = Object.freeze({
  id: 'strata-fetch-pages-v4',
  package: '@deepseek-ai/dsh-web-fetch-http',
  version: '0.2.1-alpha.3',
  file: 'node_modules/@deepseek-ai/dsh-web-fetch-http/lib/index.js',
  beforeSha256: '489fef91b0c11c063029ea7aed27b312817570b9c3177aeaa44983b9a25aedcd',
});

const HELPERS = `/**
* Strata patch ${HARNESS_WEB_FETCH_PATCH.id}: the decoder for the character set an HTML page names in its first 4096 bytes, for an answer whose
* header names none. A UTF-8 mark at the start wins; a page that can be read as ASCII is not UTF-16, whatever it says; and a page whose letters are
* valid UTF-8 is UTF-8, whatever name was found.
*/
function strataPageDecoder(bytes) {
	if (bytes[0] === 239 && bytes[1] === 187 && bytes[2] === 191) return void 0;
	const head = new TextDecoder("latin1").decode(bytes.subarray(0, 4096)).replace(/<!--[\\s\\S]*?-->/g, "");
	const label = /<meta\\b(?![^>]*\\b(?:name|property)\\s*=)[^>]*?\\bcharset\\s*=\\s*(?:["']\\s*)?([\\w:.-]+)/i.exec(head)?.[1];
	if (label === void 0) return void 0;
	let decoder;
	try {
		decoder = new TextDecoder(label);
	} catch {
		return void 0;
	}
	if (decoder.encoding.startsWith("utf-16")) return void 0;
	if (!bytes.some((byte) => byte > 127)) return decoder;
	try {
		new TextDecoder("utf-8", { fatal: true }).decode(bytes, { stream: true });
		return void 0;
	} catch {
		return decoder;
	}
}
/** Node decodes windows-1252 as latin1: the 32 places that differ (euro sign, quotes, dashes). Does nothing where Node decodes them itself. */
const STRATA_WINDOWS_1252 = "\\u20ac\\x81\\u201a\\u0192\\u201e\\u2026\\u2020\\u2021\\u02c6\\u2030\\u0160\\u2039\\u0152\\x8d\\u017d\\x8f\\x90\\u2018\\u2019\\u201c\\u201d\\u2022\\u2013\\u2014\\u02dc\\u2122\\u0161\\u203a\\u0153\\x9d\\u017e\\u0178";
` + String.raw`/**
* Empty the scripts and styles and drop the comments of a page that is too long, then its drawings if it still is. Every other tag is taken as a whole
* with its quoted attributes, and so are text fields and frames: what stands in them is given back as it is. Each expression runs on to the end of the
* page when an end is missing, so it never looks twice at a place and a hostile page costs linear time.
*/
const STRATA_TAG = "<[a-z](?:=\\s*(?:\"[^\"]*(?:\"|$)|'[^']*(?:'|$))|[^=>]+|=)*(?:>|$)";
const STRATA_UNREAD = new RegExp("<!--(?:-?>|[\\s\\S]*?(?:--!?>|$))|<(script|style)(?=[\\s>/])[\\s\\S]*?(?:</\\1(?=[\\s>/])[^>]*>?|$)|<(textarea|title|xmp|iframe|noembed|noframes)(?=[\\s>/])[\\s\\S]*?(?:</\\2(?=[\\s>/])|$)|" + STRATA_TAG, "gi");
const STRATA_DRAWING = new RegExp("<svg(?=[\\s>/])[\\s\\S]*?(?:</svg>|$)|" + STRATA_TAG, "gi");
function strataDropUnread(html, maxChars) {
	const text = html.replace(STRATA_UNREAD, (found, name) => name !== void 0 ? "<" + name + "></" + name + ">" : found.startsWith("<!--") ? "" : found);
	if (text.length <= maxChars) return text;
	return text.replace(STRATA_DRAWING, (found) => /^<svg(?=[\s>/])/i.test(found) && /<\/svg>$/i.test(found.slice(-6)) && !/^<svg[^>]*\/>/i.test(found) ? "" : found);
}
`;

const NAT64_HELPER = `/** Strata: what the refusal adds when the call itself wrote an address of this computer. */
const strataOwnComputer = (hostname) => /^(?:localhost|127\\.[\\d.]+|0\\.0\\.0\\.0|\\[::1?\\])$/.test(hostname) ? ". For a server on this computer use the shell: " + (process.platform === "win32" ? "Invoke-WebRequest -UseBasicParsing" : "curl") + " and the address" : "";
/** Strata: whether an IPv6 address, read in any layout of RFC 6052, stands for an IPv4 address that is not public. */
function strataMayHidePrivateIpv4(address) {
	const bytes = ipaddr.parse(address).toByteArray();
	return RFC6052_PREFIX_LENGTHS.some((length) => {
		const embedded = embeddedIpv4Address(bytes, length);
		return embedded !== void 0 && !isPublicIpAddress(embedded);
	});
}
`;

/** [old, new] pairs, each `old` present exactly once in the pinned source. */
const EDITS = [
  ['resolves to a non-public IP address`', 'resolves to a non-public IP address${strataOwnComputer(hostname)}`'],
  ['cross-origin redirect to ${validatedTarget.origin} is not followed', 'cross-origin redirect to ${validatedTarget.href} is not followed'],
  ['\t\tconst decoded = decoder.decode(bytes);\n',
   '\t\tif (kind === "html" && parseCharset(contentType) === void 0) decoder = strataPageDecoder(bytes) ?? decoder;\n\t\tlet decoded = decoder.decode(bytes);\n\t\tif (decoder.encoding === "windows-1252") decoded = decoded.replace(/[\\x80-\\x9f]/g, (char) => STRATA_WINDOWS_1252[char.charCodeAt(0) - 128]);\n\t\tif (kind === "html" && decoded.length > this.limits.maxBodyChars) decoded = strataDropUnread(decoded, this.limits.maxBodyChars);\n'],
  ['/** HTTP redirect status codes that carry a `Location`. */\n', `${HELPERS}/** HTTP redirect status codes that carry a \`Location\`. */\n`],
  ['`unsupported content type "${contentType ?? "unknown"}"`', '`unsupported content type "${contentType ?? "unknown"}". To download the file use the shell: ${process.platform === "win32" ? "Invoke-WebRequest -UseBasicParsing -OutFile" : "curl -L -o"} with a file name and the address`'],
  // ipv4only.arpa: a network that does not know the name
  ['\tconst discovered = await raceWithSignal(resolver(IPV4ONLY_DISCOVERY_HOST, {\n\t\tall: true,\n\t\torder: "verbatim"\n\t}), signal);\n',
   '\tconst discovered = await raceWithSignal(resolver(IPV4ONLY_DISCOVERY_HOST, {\n\t\tall: true,\n\t\torder: "verbatim"\n\t}).catch((error) => {\n\t\tif (error?.code !== "ENOTFOUND" && error?.code !== "ENODATA") throw error;\n\t}), signal);\n\tif (discovered === void 0) return void 0;\n'],
  ['\t\tconst translatedIpv4 = translatedIpv4Address(entry.address, nat64Prefixes);\n',
   '\t\tif (nat64Prefixes === void 0 && entry.family === 6 && strataMayHidePrivateIpv4(entry.address)) continue;\n\t\tconst translatedIpv4 = translatedIpv4Address(entry.address, nat64Prefixes ?? []);\n'],
  ['\treturn addresses;\n}\n/** Discover the active DNS64 prefix set using RFC 7050\'s reserved hostname. */\n',
   `\tif (addresses.length === 0) throw new WebError(\`hostname "\${hostname}" has only IPv6 addresses that cannot be checked in this network\`, "WEB_PROVIDER_ERROR");\n\treturn addresses;\n}\n${NAT64_HELPER}/** Discover the active DNS64 prefix set using RFC 7050's reserved hostname; undefined when this network does not know that name. */\n`],
];

/** The patched text of the pinned source (exported for the tests). Throws when an edit does not find its text exactly once. */
export const patchedWebFetchSource = source => patchedSource('web fetch', EDITS, source);

/** Patch only a flattened, disposable staged Harness; returns the BUNDLE.json provenance entry. Refuses before writing on any mismatch. */
export const patchStagedHarnessWebFetch = stagedRoot => patchStagedFile('web fetch', HARNESS_WEB_FETCH_PATCH, EDITS, stagedRoot);
