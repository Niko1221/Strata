import assert from 'node:assert/strict';
import { test } from 'node:test';
import { buildQwen4Command, buildQwen4ServeArgs, parseQwen4Process, qwen4LaunchBlocker, qwen4Paths, stopQwen4Process } from '../server/qwen4-status.mjs';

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

test('qwen4 shards: sorted names still pick 00001 as native and 00002 as PLE', () => {
  // Regression: "00001-of-00002" contains "00002", so a bare substring search
  // silently used shard 1 for both roles and the engine exited at PLE open.
  const paths = qwen4Paths('/Users/giathinh');
  const sorted = [
    'Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf',
    'Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf',
  ];
  const args = buildQwen4ServeArgs(paths, sorted);
  assert.equal(args[args.indexOf('--native') + 1].endsWith('-00001-of-00002.gguf'), true);
  assert.equal(args[args.indexOf('--ple-gguf') + 1].endsWith('-00002-of-00002.gguf'), true);
  const command = buildQwen4Command(paths, sorted);
  assert.match(command, /--native .*00001-of-00002\.gguf/);
  assert.match(command, /--ple-gguf .*00002-of-00002\.gguf/);
});

test('qwen4 launch: serve argv is the measured run in --serve mode', () => {
  const paths = qwen4Paths('/Users/giathinh');
  const args = buildQwen4ServeArgs(paths, [
    'Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf',
    'Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf',
  ]);
  assert.deepEqual(args, [
    '--serve',
    '--pack', '/Users/giathinh/Documents/Strata/packs/qwen4-q2k',
    '--native', '/Users/giathinh/Documents/Strata/qwen4-35b-a3b-q2k/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf',
    '--ple-gguf', '/Users/giathinh/Documents/Strata/qwen4-35b-a3b-q2k/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf',
    '--expert-profile', '/Users/giathinh/Documents/Strata/qwen4-profile.bin',
    '--max-context', '32768',
    '--mmap-experts',
    '--spec', '2',
    '--prefill', 'auto',
  ]);
  assert.equal(buildQwen4ServeArgs(paths, ['only-one.gguf']), null);
});

test('qwen4 launch: blocker names the first missing piece', () => {
  const paths = qwen4Paths('/Users/giathinh');
  const shards = ['Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf', 'Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf'];
  assert.match(qwen4LaunchBlocker(paths, shards, { pack: true, profile: true, engine: false }), /engine binary is missing/);
  assert.match(qwen4LaunchBlocker(paths, shards, { pack: false, profile: true, engine: true }), /pack is missing/);
  assert.match(qwen4LaunchBlocker(paths, shards, { pack: true, profile: false, engine: true }), /expert profile is missing/);
  assert.match(qwen4LaunchBlocker(paths, [], { pack: true, profile: true, engine: true }), /shards is missing|shard is missing/);
  assert.equal(qwen4LaunchBlocker(paths, shards, { pack: true, profile: true, engine: true }), null);
});
