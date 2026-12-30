import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { HARNESS_USAGE_PATCHES as patches, patchStagedHarnessUsage, patchedUsageSource } from '../../desktop/scripts/harness-usage.mjs';

const pin = JSON.parse(readFileSync(new URL('../../desktop/harness-pin.json', import.meta.url), 'utf8'));
const hash = data => createHash('sha256').update(data).digest('hex');
// Small extracts for source-only tests. A staged run also checks the actual pinned adapter functions.
const parser = `function parseChunkUsage(rawUsage, model) {
    const cacheRead = rawUsage.prompt_tokens_details?.cached_tokens ?? rawUsage.prompt_cache_hit_tokens ?? rawUsage.cached_tokens ?? 0;
    const cacheWrite = rawUsage.prompt_tokens_details?.cache_write_tokens || 0;
    const usage = { cacheRead, cacheWrite };
    calculateCost(model, usage);
    return usage;
}
function mapStopReason(reason) {}`;
const mapper = `function mapUsage(usage) {
	return {
		...usage.cacheRead > 0 ? { cacheReadTokens: usage.cacheRead } : {},
		...usage.cacheWrite > 0 ? { cacheWriteTokens: usage.cacheWrite } : {}
	};
}`;
// The released bytes again: the staged files are patched already. The hash says whether this gives them back.
const released = body => body.replace(/    const strataRead = [^\n]*\n    const strataZeros = [^\n]*\n    if \(strataZeros\) [^\n]*\n/, '')
  .replace(/ \|\| \(usage\.cache(?:Read|Write) === 0 && \(usage\[[^\]]+\] & [12]\)\)/g, '');

function exercise(first, second) {
  // Execute just these two pure functions. Hash verification precedes evaluation of staged bytes.
  const parse = new Function('calculateCost', first + '\nreturn parseChunkUsage;')(() => {});
  const map = new Function(second + '\nreturn mapUsage;')();
  const check = (raw, expected, valid = true) => {
    const result = map(parse({ prompt_tokens: 16, completion_tokens: 3, ...raw }, {}));
    assert.deepEqual(Object.fromEntries(Object.entries(result).filter(([k]) => k.startsWith('cache'))), expected);
    if (valid && 'totalTokens' in result) assert.equal(result.totalTokens, 19);
  };
  check({}, {});
  check({ prompt_tokens_details: {} }, {});
  for (const invalid of [null, false, '0', '']) {
    check({ prompt_tokens_details: { cached_tokens: invalid, cache_write_tokens: invalid } }, {}, false);
  }
  check({ prompt_cache_hit_tokens: 0 }, { cacheReadTokens: 0 });
  check({ cached_tokens: 0 }, { cacheReadTokens: 0 });
  check({ prompt_tokens_details: { cached_tokens: 0 }, prompt_cache_hit_tokens: 3 }, { cacheReadTokens: 0 });
  check({ prompt_tokens_details: { cache_write_tokens: 0 } }, { cacheWriteTokens: 0 });
  check({ prompt_tokens_details: { cached_tokens: 0, cache_write_tokens: 0 } }, { cacheReadTokens: 0, cacheWriteTokens: 0 });
  check({ prompt_tokens_details: { cached_tokens: 3, cache_write_tokens: 2 } }, { cacheReadTokens: 3, cacheWriteTokens: 2 });
  check({ prompt_tokens_details: { cached_tokens: 3, cache_write_tokens: 0 } }, { cacheReadTokens: 3, cacheWriteTokens: 0 });
  const unrelated = map({ cacheRead: 0, cacheWrite: 0 });
  assert.equal('cacheReadTokens' in unrelated || 'cacheWriteTokens' in unrelated, false);
  assert.doesNotMatch(JSON.stringify(parse({ cached_tokens: 0 }, {})), /strata/i);
}

test('cache patches preserve explicit cold reads and writes independently without inventing reports', () => {
  const sources = [parser, mapper].map(patchedUsageSource);
  exercise(...sources);
  sources.forEach((s, i) => assert.throws(() => patchedUsageSource(s, i)));
  assert.throws(() => patchedUsageSource(parser + parser, 0));
  assert.throws(() => patchedUsageSource('changed dependency', 1));
  assert.deepEqual(pin.patches.slice(-2).map(p => [p.id, p.package, p.file]), patches.map(p => [p.id, p.package, p.file]));
});

test('both pinned usage modules agree with the staged bundle and keep original counts intact', t => {
  const root = process.env.STRATA_HARNESS_DIR;
  if (!root) return t.skip('Set STRATA_HARNESS_DIR to check full adapter bytes.');
  const sources = patches.map((p, i) => {
    const body = readFileSync(join(root, p.file), 'utf8');
    const active = hash(body) === p.beforeSha256 ? patchedUsageSource(body, i) : body;
    assert.equal(hash(active), pin.patches.find(r => r.id === p.id).afterSha256);
    return active;
  });
  const parse = sources[0].match(/function parseChunkUsage\(rawUsage, model\) \{[\s\S]*?\n\}/)[0];
  const map = sources[1].match(/function mapUsage\(usage\) \{[\s\S]*?\n\}/)[0];
  exercise(parse, map);

  // A mismatch in the second input, or in the pin, leaves both staged dependencies untouched.
  const scratch = mkdtempSync(join(tmpdir(), 'strata-usage-'));
  t.after(() => rmSync(scratch, { recursive: true, force: true }));
  for (const p of patches) {
    const target = join(scratch, p.file);
    mkdirSync(join(target, '..'), { recursive: true });
    writeFileSync(join(scratch, 'node_modules', p.package, 'package.json'), JSON.stringify({ name: p.package, version: p.version }));
    writeFileSync(target, released(readFileSync(join(root, p.file), 'utf8')));
    assert.equal(hash(readFileSync(target)), p.beforeSha256);
  }
  const files = patches.map(p => join(scratch, p.file)), old = files.map(f => readFileSync(f, 'utf8')), now = () => files.map(f => readFileSync(f, 'utf8'));
  writeFileSync(files[1], 'unknown bytes');
  assert.throws(() => patchStagedHarnessUsage(scratch, pin), /input SHA-256/);
  assert.equal(now()[0], old[0]);
  writeFileSync(files[1], old[1]);
  for (const wrong of [{ afterSha256: '0'.repeat(64) }, { version: '9.9.9' }]) {
    const other = { ...pin, patches: pin.patches.map(p => p.id === patches[1].id ? { ...p, ...wrong } : p) };
    assert.throws(() => patchStagedHarnessUsage(scratch, other), /differs from pin/);
    assert.deepEqual(now(), old);
  }
  const result = patchStagedHarnessUsage(scratch, pin);
  assert.deepEqual(result.map(p => p.afterSha256), pin.patches.slice(-2).map(p => p.afterSha256));
  assert.deepEqual(now().map(hash), result.map(p => p.afterSha256));
  assert.throws(() => patchStagedHarnessUsage(scratch, pin), /input SHA-256/);
});
