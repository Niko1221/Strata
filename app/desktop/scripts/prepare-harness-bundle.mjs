import { fileURLToPath } from 'node:url';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { prepareStagedHarnessBudget } from './harness-budget.mjs';
import { HARNESS_SEARCH_PATCH, patchStagedHarnessSearch } from './harness-search-partial.mjs';
import { HARNESS_MCP_SESSION_PATCH, patchStagedHarnessMcpSession } from './harness-mcp-session.mjs';

const staged = fileURLToPath(new URL('../src-tauri/resources/harness/', import.meta.url));
const patch = prepareStagedHarnessBudget(staged);
if (patch) console.log(`Verified ${patch.id}: ${patch.afterSha256}`);
const bundlePath = join(staged, 'BUNDLE.json');
if (existsSync(bundlePath)) {
  const bundle = JSON.parse(readFileSync(bundlePath, 'utf8'));
  const patches = bundle.patches ?? [];
  for (const [specification, apply] of [
    [HARNESS_SEARCH_PATCH, patchStagedHarnessSearch],
    [HARNESS_MCP_SESSION_PATCH, patchStagedHarnessMcpSession],
  ]) {
    let recorded = patches.find(item => item.id === specification.id);
    if (recorded) {
      const actual = createHash('sha256').update(readFileSync(join(staged, specification.file))).digest('hex');
      if (Object.entries(specification).some(([key, value]) => recorded[key] !== value)
          || recorded.afterSha256 !== actual) {
        throw new Error(`Harness ${specification.id}: staged bytes do not match their provenance. Stage the Harness again.`);
      }
    } else {
      recorded = apply(staged);
      patches.push(recorded);
    }
    console.log(`Verified ${recorded.id}: ${recorded.afterSha256}`);
  }
  writeFileSync(bundlePath, JSON.stringify({ ...bundle, patches }, null, 2) + '\n');
}
