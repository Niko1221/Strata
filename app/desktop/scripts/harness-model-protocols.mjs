/**
 * Strata's corrections for the Anthropic and the Responses protocol in the staged @earendil-works/pi-ai.
 *
 * Cache counts of zero (both files): pi-ai turns a missing cache count into 0, and dsh-llm-pi-ai leaves every 0 out. So a request that read
 * nothing from the cache looked like a provider that does not report its cache, and the count of uncached input was missing. The files now set
 * the same transient marker as harness-usage.mjs does for Chat Completions: bit 1 = the provider said 0 tokens read, bit 2 = 0 written.
 * strata-llm-cache-zero-v1 of harness-usage.mjs reads it. The marker is not enumerable: it never enters JSON, costs or a session file. Anthropic
 * states the counts in message_start; a server that states them only in message_delta is read there.
 *
 * Whole calls (Responses only): a server may send the arguments of a call only in output_item.added or output_item.done, without a delta. pi-ai
 * then closed half JSON by guesswork and nobody downstream could see the raw text, so half a file was written. When the call is complete, the
 * text that no delta carried is now handed on as one more delta, and the plugin strata-stream-repair refuses a call that is not whole, as it
 * does for the other protocols. A server that sends deltas gives exactly the same events as before.
 */
import { patchStagedFiles } from './harness-patch.mjs';

const PI = { package: '@earendil-works/pi-ai', version: '1.1.0' }, API = 'node_modules/@earendil-works/pi-ai/dist/api/';
const flag = 'Symbol.for("strata.explicitCacheZeros")';
const zeros = (read, write) => `{ const strataZeros = (${read} === 0 ? 1 : 0) | (${write} === 0 ? 2 : 0); if (strataZeros) Object.defineProperty(output.usage, ${flag}, { value: strataZeros, configurable: true }); }\n`;

export const HARNESS_PROTOCOL_PATCHES = Object.freeze([
  Object.freeze({ id: 'strata-anthropic-cache-zero-v1', ...PI, file: `${API}anthropic-messages.js`,
    beforeSha256: '320ae8d5d8f459f9f0e01c83a0da8990196363d9fac071497ed27f21fdfbb1ca' }),
  Object.freeze({ id: 'strata-responses-cache-zero-whole-calls-v1', ...PI, file: `${API}openai-responses-shared.js`,
    beforeSha256: '21fb0ec9278949ff00cb7af59849e5e3a8c278c807fedd1d7d6e27a024153bda' }),
]);
/** The [old, new] pairs of each file, each `old` present exactly once in the pinned source. */
const after = (text, more) => [text, text + more];
const EDITS = [
  [
    after('                    output.usage.cacheWrite1h = event.message.usage.cache_creation?.ephemeral_1h_input_tokens || 0;\n',
      `                    ${zeros('event.message.usage.cache_read_input_tokens', 'event.message.usage.cache_creation_input_tokens')}`),
    after('                            output.usage.cacheWrite = event.usage.cache_creation_input_tokens;\n                        }\n',
      `                        { const strataZeros = (output.usage[${flag}] ?? 0) | (event.usage.cache_read_input_tokens === 0 ? 1 : 0) | (event.usage.cache_creation_input_tokens === 0 ? 2 : 0); if (strataZeros) Object.defineProperty(output.usage, ${flag}, { value: strataZeros, configurable: true }); }\n`),
  ],
  [
    after('                cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },\n            };\n',
      `            ${zeros('inputDetails?.cached_tokens', 'inputDetails?.cache_write_tokens')}`),
    ['        if (delta === undefined)\n            return;\n        stream.push({\n            type: "toolcall_delta",\n',
      '        if (delta === undefined)\n            return;\n        slot.strataSent = (slot.strataSent ?? "") + delta;\n        stream.push({\n            type: "toolcall_delta",\n'],
    ['                slot.block.arguments = parseStreamingJson(item.arguments || slot.block.partialJson || "{}");\n',
      '                const strataText = item.arguments || slot.block.partialJson, strataSent = slot.strataSent ?? "";\n                if (strataText.length > strataSent.length && strataText.startsWith(strataSent))\n                    pushToolCallDelta(slot, strataText.slice(strataSent.length));\n                slot.block.arguments = parseStreamingJson(item.arguments || slot.block.partialJson || "{}");\n'],
  ],
];

/** The patched text of one pinned file (exported for the tests). Throws when an edit does not find its text exactly once, or runs a second time. */
export function patchedProtocolSource(source, index) {
  const { id } = HARNESS_PROTOCOL_PATCHES[index];
  if (source.includes(flag)) throw Error(`${id}: already patched`);
  let out = source;
  for (const [before, text] of EDITS[index]) {
    if (out.split(before).length !== 2) throw Error(`${id}: expected exactly one ${JSON.stringify(before.trim().slice(0, 60))}`);
    out = out.replace(before, () => text);
  }
  return out;
}

/** Check both inputs before changing either file of a flattened, disposable staged Harness; returns the BUNDLE.json provenance entries. */
export const patchStagedHarnessProtocols = stagedRoot => patchStagedFiles(HARNESS_PROTOCOL_PATCHES, patchedProtocolSource, stagedRoot);
