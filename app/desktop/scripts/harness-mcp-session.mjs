/**
 * Strata's correction for the staged Harness MCP client (#6014): an MCP server at an address that was restarted (the UE5 editor) no
 * longer knows the client's session, and every later tool call failed ("-32600 Unknown session id ...; client should reinitialize")
 * until the model was unloaded and loaded again.
 *
 * @deepseek-ai/dsh-mcp-client 0.2.1-alpha.3 reconnects (a new transport, initialize, a fresh tool list) only when the transport closes. A
 * Streamable HTTP server that forgot the session answers the request instead, so nothing closed. After this patch a request that fails
 * with an expired-session answer (HTTP 404, or an error naming an unknown, invalid, expired or missing session id) closes that connection,
 * and the client's own reconnect starts a new session (its usual policy: first try after 500 ms). The failed call is not sent again:
 * it fails with the server's answer, and the next call runs on the new session.
 *
 * Version 2 also: no call is ever sent twice, and a call without a usable answer says whether the action may have been done; a program that
 * hangs in one call, or was stopped in it, is asked for a sign of life and started again only after 30 s without any message and without an older
 * call that still has time; the start of the Harness waits at most 10 s for each server, all at once;
 * a program is started once and not a second time to ask for its protocol version; one faulty entry in a tool list does not hide the
 * others; on Windows the whole process tree of a program ends.
 *
 * Version 3 also: a program that refuses the old handshake and is asked again at once is not logged as failed; only the end of that second try counts.
 *
 * Version 4 also: the text of an embedded resource, and a structured answer without any other content, reach the model. They were thrown away.
 *
 * Version 5 also: a picture of more than 3.3 MB is no longer lost to a pattern that runs out of stack; a call refused for its lost session reads like
 * every call that found no connection.
 */
import { patchStagedFile, patchedSource } from './harness-patch.mjs';

export const HARNESS_MCP_SESSION_PATCH = Object.freeze({
  id: 'strata-mcp-session-reconnect-v5',
  package: '@deepseek-ai/dsh-mcp-client',
  version: '0.2.1-alpha.3',
  file: 'node_modules/@deepseek-ai/dsh-mcp-client/lib/index.js',
  // the npm tarball's lib/index.js and the staged copy in the 0.2.15 app are byte-identical (checked 11-16)
  beforeSha256: '758d8fc473b700b5d351158d06ce9f9e92c16e8b25497b08bb7bd2122a87f5dd',
});

/** On Windows a server started through npx or a .cmd is a child of a shell. The SDK ends only the shell; its own kill now ends the tree. */
const TREE = `/** Strata: on Windows the SDK's kill of a server program ends its whole process tree, not only the shell it was started with. */
if (process.platform === "win32") {
	const start = StdioClientTransport.prototype.start;
	StdioClientTransport.prototype.start = function() {
		const started = start.call(this), server = this._process, kill = server?.kill.bind(server);
		if (server?.pid) server.kill = (signal) => {
			if (server.exitCode !== null || server.signalCode !== null) return false;
			execFile(\`\${process.env.SystemRoot ?? "C:\\\\Windows"}\\\\System32\\\\taskkill.exe\`, ["/PID", String(server.pid), "/T", "/F"], { windowsHide: true }, (error) => {
				if (error) kill(signal);
			});
			return true;
		};
		return started;
	};
}
`;

const HELPERS = `/**
* Strata patch ${HARNESS_MCP_SESSION_PATCH.id} (#6014): a server that was restarted no longer knows the session and answers every call
* with an error instead of closing the transport. Such a call closes its connection, so the reconnect below starts a new session.
*/
const strataRestart = new WeakMap(), strataSeen = new WeakMap(), strataOpen = new WeakMap();
/** A numeric code is an answer of the server's own tool (JSON-RPC; 404 is none of its codes): there the word session can mean anything, for example a browser's. */
function strataIsSessionGone(error) {
	const text = String(error?.message ?? error ?? ""), answered = typeof error?.code === "number" && error.code !== 404;
	if (!answered && error?.data?.status === 404) return true;
	return (answered ? /\\bsession.?id\\b|reinitiali[sz]e/i : /\\bsession\\b/i).test(text) && /unknown|invalid|expired|not found|no valid|missing|terminated|reinitiali[sz]e/i.test(text);
}
/** After a failed or stopped request: is the session gone, or does the program hang? */
function strataCheckServer(client, error, signal) {
	if (client.transport instanceof StreamableHTTPClientTransport && strataIsSessionGone(error)) strataRestart.get(client)?.("the server no longer knows this session (was it restarted?)");
	if (client.transport instanceof StdioClientTransport && (error?.code === "REQUEST_TIMEOUT" || signal?.aborted)) strataAskForLife(client, Date.now());
}
/**
* Only silence ends a program. One that does one request after the other answers late: every message that came meanwhile is a sign of life, and a
* call that was open before the first question keeps its own time limit. Then the question is asked again.
*/
function strataAskForLife(client, first) {
	const asked = Date.now(), life = { timeout: 3e4 };
	(client.getProtocolEra() === "modern" ? client.discover(life) : client.ping(life)).catch((late) => {
		if (late?.code !== "REQUEST_TIMEOUT") return;
		if (strataSeen.get(client) > asked || [...strataOpen.get(client) ?? []].some((call) => call.since < first)) strataAskForLife(client, first);
		else strataRestart.get(client)?.("the server does not answer any more");
	});
}
/** What is known about a failed call: it never left, the server refused it, or nobody can say. */
const STRATA_NOT_SENT = ["NOT_CONNECTED", "ECONNREFUSED", "ENOTFOUND", "EAI_AGAIN", "UND_ERR_CONNECT_TIMEOUT"];
function strataOutcome(error, aborted) {
	const text = String(error?.message ?? error).slice(0, 500), code = error?.code, cause = error?.cause?.code, gone = !(error?.data?.status >= 500) && strataIsSessionGone(error);
	if (aborted) return new Error("Stopped. The action may have been done.", { cause: error });
	if (text === "Not connected" || STRATA_NOT_SENT.includes(code) || STRATA_NOT_SENT.includes(cause) || gone && (typeof code !== "number" || code === 404)) return new Error("The tool server is not connected right now, so nothing was done. It is being connected again: try once more in a moment.", { cause: error });
	if (error?.data?.status < 500 || gone || typeof code === "number" && !/structured content/i.test(text) && !([-32e3, -32001, -32603].includes(code) && /connection closed|timed? ?out/i.test(text))) return error;
	return new Error(\`No usable answer from the tool server (\${text}\${cause ? \`, \${cause}\` : ""}). The action may have been done. Check the result before calling it again.\`, { cause: error });
}
function strataCallTool(client, request, options) {
	const call = { since: Date.now() }, open = strataOpen.get(client) ?? new Set();
	strataOpen.set(client, open.add(call));
	return client.callTool(request, options).catch((error) => {
		strataCheckServer(client, error, options.signal);
		throw strataOutcome(error, options.signal?.aborted);
	}).finally(() => open.delete(call));
}
/** The SDK refuses a whole tool list for one faulty entry. A faulty entry is cut to its name, description and parameters, or left out. */
function strataRepairToolList(result, warn, modern) {
	if (!Array.isArray(result?.tools) || result.content !== void 0) return;
	if (result.nextCursor === null) delete result.nextCursor;
	// Before the protocol of 2026-07-28 an output schema must be an object, and the SDK checks the list of such a server by that rule.
	const faulty = (tool) => specTypeSchemas.Tool["~standard"].validate(tool).issues !== void 0 || !modern && tool.outputSchema !== void 0 && tool.outputSchema.type !== "object";
	result.tools = result.tools.flatMap((tool) => {
		if (!faulty(tool)) return [tool];
		const plain = {
			name: tool?.name,
			...typeof tool?.description === "string" ? { description: tool.description } : {},
			inputSchema: { type: "object", properties: {}, ...isRecord(tool?.inputSchema) ? tool.inputSchema : {} }
		}, usable = !faulty(plain);
		warn(\`server listed tool \${JSON.stringify(tool?.name)} with a faulty definition; \${usable ? "only its name, description and parameters are used" : "it is left out"}\`);
		return usable ? [plain] : [];
	});
}
`;

/** [old, new] pairs, each `old` present exactly once in the pinned source. */
const EDITS = [
  ['import { createHash } from "node:crypto";\n', 'import { createHash } from "node:crypto";\nimport { execFile } from "node:child_process";\n'],
  ['//#endregion\n//#region lib/types/tools.js\n', `${TREE}//#endregion\n//#region lib/types/tools.js\n`],
  ['async function syncTools(client, ctx, opts, previous) {\n', `${HELPERS}async function syncTools(client, ctx, opts, previous) {\n`],
  ['\t\t\tcall: (args, execution) => client.callTool({\n', '\t\t\tcall: (args, execution) => strataCallTool(client, {\n'],
  // the comparison with the bytes, one line below, refuses the same things
  ['/** Canonical RFC 4648 base64, excluding whitespace and URL-safe aliases. */\nconst CANONICAL_BASE64 = /^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/;\n', ''],
  ['\tif (!CANONICAL_BASE64.test(block.data)) throw new Error("the image data is not canonical base64");\n', ''],
  // one tool that is listed twice must not hide the others
  ['if (definitions.has(publicName)) throw new Error(`mcp-client(${opts.serverName}): server listed tool "${tool.name}" more than once — invalid tool list`);',
   'if (definitions.has(publicName)) {\n\t\t\tctx.logger.warn(`mcp-client(${opts.serverName}): server listed tool "${tool.name}" more than once; the first one is used`);\n\t\t\tcontinue;\n\t\t}'],
  ['\t\t\ttransport = createTransport(config);\n',
   '\t\t\ttransport = createTransport(config);\n\t\t\ttransport.onmessage = (message) => {\n\t\t\t\tstrataSeen.set(generation, Date.now());\n\t\t\t\tstrataRepairToolList(message?.result, (text) => ctx.logger.warn(`${label}: ${text}`), generation.getProtocolEra() === "modern");\n\t\t\t};\n'],
  ['\t\tclient = generation;\n\t\tcloseClient = closeGeneration;\n',
   '\t\tclient = generation;\n\t\tcloseClient = closeGeneration;\n\t\tstrataRestart.set(generation, (why) => {\n\t\t\tif (!isCurrent(generation) || connectedAt === void 0) return;\n\t\t\tctx.logger.warn(`${label}: ${why}; reconnecting`);\n\t\t\tfailedAttempts = 0;\n\t\t\tvoid closeGeneration();\n\t\t});\n'],
  // a program is started once. Only one that refuses the usual handshake, or ends at it, is asked at once for its protocol version (a second process)
  ['\tlet syncChain = Promise.resolve();\n', '\tlet syncChain = Promise.resolve();\n\tlet strataMode = config.transport === "stdio" ? "legacy" : "auto";\n'],
  ['versionNegotiation: { mode: "auto" }', 'versionNegotiation: { mode: strataMode }'],
  ['\t\t\tif (firstAttemptError === void 0) firstAttemptError = error;\n\t\t\tif (isCurrent(generation)) ctx.logger.warn(`${label}: connection attempt failed: ${String(error)}`);\n\t\t\tconst quiesced = await closeGeneration();\n',
   '\t\t\tif (firstAttemptError === void 0) firstAttemptError = error;\n\t\t\tconst strataRefused = strataMode === "legacy" && generation.getNegotiatedProtocolVersion() === void 0 && error?.code !== "ENOENT" && error?.code !== "REQUEST_TIMEOUT";\n\t\t\tstrataMode = "auto";\n\t\t\tconst quiesced = await closeGeneration();\n\t\t\tif (strataRefused && quiesced && isCurrent(generation)) return connectGeneration(startup);\n\t\t\tif (isCurrent(generation)) ctx.logger.warn(`${label}: connection attempt failed: ${String(error)}`);\n'],
  ['\t\tconnectedAt = Date.now();\n', '\t\tconnectedAt = Date.now();\n\t\tif (config.transport === "stdio" && generation.getProtocolEra() !== "modern") strataMode = "legacy";\n'],
  // reading a resource finds a lost session too
  ['\t\t\tswitch (request.method) {\n\t\t\t\tcase "resources/list": return await generation.listResources(request.cursor === void 0 ? void 0 : { cursor: request.cursor }, options);\n\t\t\t\tcase "resources/templates/list": return await generation.listResourceTemplates(request.cursor === void 0 ? void 0 : { cursor: request.cursor }, options);\n\t\t\t\tcase "resources/read": return await generation.readResource({ uri: request.uri }, options);\n',
   '\t\t\tconst check = (error) => {\n\t\t\t\tstrataCheckServer(generation, error, exec.signal);\n\t\t\t\tthrow error;\n\t\t\t};\n\t\t\tswitch (request.method) {\n\t\t\t\tcase "resources/list": return await generation.listResources(request.cursor === void 0 ? void 0 : { cursor: request.cursor }, options).catch(check);\n\t\t\t\tcase "resources/templates/list": return await generation.listResourceTemplates(request.cursor === void 0 ? void 0 : { cursor: request.cursor }, options).catch(check);\n\t\t\t\tcase "resources/read": return await generation.readResource({ uri: request.uri }, options).catch(check);\n'],
  ['\t\t\t\ttext.push("[embedded resource unsupported;', '\t\t\t\ttext.push(typeof block.resource?.text === "string" ? block.resource.text : "[embedded resource unsupported;'],
  ['\t\tconst content = result.content;\n', '\t\tconst content = result.content.length === 0 && result.structuredContent !== void 0 ? [{ type: "text", text: JSON.stringify(result.structuredContent) }] : result.content;\n'],
  // one server that does not answer must not hold up the start: its tools come later
  ['\tconst outcome = await connection.ready;\n',
   '\tlet slow;\n\tconst outcome = await (config.failOnStartupError ? connection.ready : Promise.race([connection.ready.finally(() => clearTimeout(slow)), new Promise((resolve) => slow = setTimeout(() => {\n\t\tctx.logger.warn(`mcp-client(${config.serverName}): no answer after 10 s; its tools are added when it answers`);\n\t\tresolve({});\n\t}, 1e4).unref())]));\n'],
];

/** The patched text of the pinned source (exported for the tests). Throws when an edit does not find its text exactly once. */
export const patchedMcpSource = source => patchedSource('MCP session', EDITS, source);

/** Patch only a flattened, disposable staged Harness; returns the BUNDLE.json provenance entry. Refuses before writing on any mismatch. */
export const patchStagedHarnessMcpSession = stagedRoot => patchStagedFile('MCP session', HARNESS_MCP_SESSION_PATCH, EDITS, stagedRoot);
