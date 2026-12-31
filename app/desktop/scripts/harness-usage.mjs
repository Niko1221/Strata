/**
 * pi-ai initializes missing cache counts to zero. Preserve only explicit zeros on
 * OpenAI Chat Completions chunks until the pinned adapter translates their usage.
 * The transient marker carries no provider data and never enters JSON or costs.
 */
import { patchStagedFiles } from './harness-patch.mjs';

export const HARNESS_USAGE_PATCHES = Object.freeze([
  Object.freeze({
    id: 'strata-pi-ai-cache-zero-v1',
    package: '@earendil-works/pi-ai',
    version: '1.1.0',
    file: 'node_modules/@earendil-works/pi-ai/dist/api/openai-completions.js',
    beforeSha256: 'fba125cffc926f44bbbad10ecb6301516cff027a3ef526cefe25076a96c5c8fb',
  }),
  Object.freeze({
    id: 'strata-llm-cache-zero-v1',
    package: '@deepseek-ai/dsh-llm-pi-ai',
    version: '0.2.1-alpha.3',
    file: 'node_modules/@deepseek-ai/dsh-llm-pi-ai/lib/index.js',
    beforeSha256: '99b5c20830a52f69641df8a18a39206079b0c725201958cce2c4a934f1d4f7cd',
  }),
]);
const flag = 'Symbol.for("strata.explicitCacheZeros")';
const edits = [
  [
    '    calculateCost(model, usage);\n    return usage;\n}\nfunction mapStopReason(reason)',
    `    const strataRead = rawUsage.prompt_tokens_details?.cached_tokens ?? rawUsage.prompt_cache_hit_tokens ?? rawUsage.cached_tokens;
    const strataZeros = (strataRead === 0 ? 1 : 0) | (rawUsage.prompt_tokens_details?.cache_write_tokens === 0 ? 2 : 0);
    if (strataZeros) Object.defineProperty(usage, ${flag}, { value: strataZeros });
    calculateCost(model, usage);
    return usage;
}
function mapStopReason(reason)`,
  ],
  [
    '\t\t...usage.cacheRead > 0 ? { cacheReadTokens: usage.cacheRead } : {},\n\t\t...usage.cacheWrite > 0 ? { cacheWriteTokens: usage.cacheWrite } : {}',
    `\t\t...usage.cacheRead > 0 || (usage.cacheRead === 0 && (usage[${flag}] & 1)) ? { cacheReadTokens: usage.cacheRead } : {},
\t\t...usage.cacheWrite > 0 || (usage.cacheWrite === 0 && (usage[${flag}] & 2)) ? { cacheWriteTokens: usage.cacheWrite } : {}`,
  ],
];

export function patchedUsageSource(source, index) {
  const [before, after] = edits[index];
  if (source.split(before).length !== 2 || source.includes(flag)) throw Error('Harness cache usage patch expected one unpatched target.');
  return source.replace(before, () => after);
}

/** Check both inputs and the paired output hashes before changing either staged dependency. */
export const patchStagedHarnessUsage = (out, pin) => patchStagedFiles(HARNESS_USAGE_PATCHES, patchedUsageSource, out, entry => {
  const expected = pin.patches.find(p => p.id === entry.id);
  if (!expected || Object.entries(expected).some(([k, v]) => entry[k] !== v) || !expected.afterSha256)
    throw Error('Harness cache usage output differs from pin for ' + entry.id);
});
