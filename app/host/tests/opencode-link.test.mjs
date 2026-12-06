import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { buildStrataProvider, linkOpenCode, mergeStrataProvider, opencodeStatus, removeStrataProvider, unlinkOpenCode } from '../server/opencode-link.mjs';

test('opencode link: provider shape and merge preserve existing config', () => {
  const provider = buildStrataProvider(
    [{ id: 'inkling-2-mini-sq-10', name: 'Inkling-2-Mini SQ-10' }],
    'http://127.0.0.1:47837/v1',
  );
  assert.equal(provider.npm, '@ai-sdk/openai-compatible');
  assert.equal(provider.options.baseURL, 'http://127.0.0.1:47837/v1');
  assert.deepEqual(provider.models, { 'inkling-2-mini-sq-10': { name: 'Inkling-2-Mini SQ-10' } });

  const existing = { model: 'numes/x', provider: { lamq: { npm: '@ai-sdk/openai-compatible' } } };
  const merged = mergeStrataProvider(existing, provider);
  assert.equal(merged.model, 'numes/x');
  assert.ok(merged.provider.lamq);
  assert.ok(merged.provider.strata);
  const removed = removeStrataProvider(merged);
  assert.ok(removed.provider.lamq);
  assert.equal(removed.provider.strata, undefined);
});

test('opencode link: round-trip on a temp config writes a backup and refuses invalid JSON', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-opencode-link-'));
  try {
    const path = join(dir, 'opencode.json');
    writeFileSync(path, JSON.stringify({ model: 'lamq/x', provider: { lamq: { npm: 'x' } } }));
    const linked = linkOpenCode([{ id: 'q2_0', name: 'qwen3.8-flash-next-q2_0' }], 'http://127.0.0.1:47837/v1', path);
    assert.deepEqual(linked.models, ['q2_0']);
    assert.ok(linked.backup && existsSync(linked.backup));
    const onDisk = JSON.parse(readFileSync(path, 'utf8'));
    assert.equal(onDisk.model, 'lamq/x');
    assert.deepEqual(Object.keys(onDisk.provider), ['lamq', 'strata']);
    assert.deepEqual(opencodeStatus(path), { configPath: path, linked: true, models: ['q2_0'] });

    const unlinked = unlinkOpenCode(path);
    assert.equal(unlinked.removed, true);
    assert.equal(opencodeStatus(path).linked, false);

    writeFileSync(path, '{not json');
    assert.throws(() => linkOpenCode([{ id: 'q2_0' }], 'http://127.0.0.1:47837/v1', path), /Refusing to modify/);
    assert.throws(() => linkOpenCode([], 'http://127.0.0.1:47837/v1', path), /No installed models/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
