import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { makePrivate, makePrivateDir } from '../server/private-file.mjs';
import { lazyModelEntries } from '../server/native-models.mjs';

test('#12518 makePrivateDir and makePrivate degrade gracefully when Windows HIPS blocks icacls.exe', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-priv-'));
  const file = join(dir, 'chat.db');
  writeFileSync(file, 'ok');
  const blockedExec = () => {
    const err = new Error('Command failed: icacls.exe');
    err.status = 4294967295;
    throw err;
  };
  try {
    assert.doesNotThrow(() => makePrivateDir(dir, { platform: 'win32', exec: blockedExec }));
    assert.doesNotThrow(() => makePrivate(file, { platform: 'win32', exec: blockedExec }));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('#12568 lazyModelEntries exposes unloaded lazy_load models without duplicating live instances', () => {
  const rows = lazyModelEntries([
    { model: 'qwen4-35b-a3b-compact', apiModelId: 'qwen4-35b-a3b-compact', label: 'Qwen4 Compact', context: 65536, vision: true, aliases: ['qwen4'] },
    { model: 'loaded-one', apiModelId: 'loaded-one', label: 'Loaded', context: 32768, vision: false, aliases: [] },
  ], new Set(['loaded-one']));
  assert.equal(rows.length, 2);
  assert.equal(rows[0].id, 'qwen4-35b-a3b-compact');
  assert.equal(rows[0].status.value, 'unloaded');
  assert.equal(rows[0].status.lazy_load, true);
  assert.equal(rows[0].context_length, 65536);
  assert.deepEqual(rows[0].architecture.input_modalities, ['text', 'image']);
  assert.equal(rows[1].id, 'qwen4');
  assert.equal(rows[1].alias_of, 'qwen4-35b-a3b-compact');
});
