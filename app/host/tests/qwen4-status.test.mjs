import assert from 'node:assert/strict';
import { test } from 'node:test';
import { buildQwen4Command, parseQwen4Process, qwen4Paths, stopQwen4Process } from '../server/qwen4-status.mjs';

test('qwen4 status: process parser finds only the custom engine', () => {
  const ps = [
    '  101 /opt/homebrew/bin/node server/index.mjs',
    '  202 /Users/giathinh/strata/engine/build-q4lite/strata --pack /Users/giathinh/Documents/Strata/packs/qwen4-q2k --max-context 32768 --greedy',
    '  303 /usr/bin/python3 -m http.server',
  ].join('\n');
  assert.deepEqual(parseQwen4Process(ps), { pid: 202, contextMax: 32768 });
  assert.equal(parseQwen4Process('  101 node server/index.mjs\n'), null);
  assert.equal(parseQwen4Process(''), null);
  assert.equal(parseQwen4Process(null), null);
});

test('qwen4 status: command names the pack, both shards and the profile', () => {
  const paths = qwen4Paths('/Users/giathinh');
  const command = buildQwen4Command(paths, [
    'Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf',
    'Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf',
  ]);
  assert.match(command, /cd \/Users\/giathinh\/strata\/engine/);
  assert.match(command, /--pack \/Users\/giathinh\/Documents\/Strata\/packs\/qwen4-q2k/);
  assert.match(command, /00001-of-00002\.gguf/);
  assert.match(command, /--ple-gguf .*00002-of-00002\.gguf/);
  assert.match(command, /--expert-profile \/Users\/giathinh\/Documents\/Strata\/qwen4-profile\.bin/);
  assert.match(command, /STRATA_METAL_ARENA_GB=7\.0/);
});

test('qwen4 status: stop refuses a PID that is not the matched engine', async () => {
  await assert.rejects(() => stopQwen4Process(999999), /No Qwen4 engine process/);
});
