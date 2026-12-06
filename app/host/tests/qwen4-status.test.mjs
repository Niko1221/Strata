import assert from 'node:assert/strict';
import { test } from 'node:test';
import { buildQwen4Command, buildQwen4ServeArgs, createQwen4Collector, parseQwen4Process, qwen4ArenaPlan, qwen4LaunchBlocker, qwen4Paths, stopQwen4Process } from '../server/qwen4-status.mjs';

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
  ], qwen4ArenaPlan('performance', 16));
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

test('qwen4 arena plan: dynamic per-machine budgets per mode', () => {
  // 16 GB (measured machine): performance is the sweet spot, normal fits
  // its ~8 GB cap, sport trades headroom for a bigger arena.
  assert.deepEqual(qwen4ArenaPlan('performance', 16), { mode: 'performance', ramGb: 16, arenaGb: 7, keepFreeGb: 4.1, plannedGb: 11.9 });
  assert.deepEqual(qwen4ArenaPlan('sport', 16), { mode: 'sport', ramGb: 16, arenaGb: 8, keepFreeGb: 3.1, plannedGb: 12.9 });
  assert.deepEqual(qwen4ArenaPlan('normal', 16), { mode: 'normal', ramGb: 16, arenaGb: 3, keepFreeGb: 8.1, plannedGb: 7.9 });
  // Bigger machines scale, capped so the SSD bottleneck stays fed, not flooded.
  assert.equal(qwen4ArenaPlan('performance', 32).arenaGb, 9);
  assert.equal(qwen4ArenaPlan('sport', 32).arenaGb, 12);
  assert.equal(qwen4ArenaPlan('normal', 32).arenaGb, 6);
  // Small machines clamp at the floors instead of going negative.
  assert.equal(qwen4ArenaPlan('sport', 8).arenaGb, 5);
  assert.equal(qwen4ArenaPlan('normal', 8).arenaGb, 3);
  // Unknown/default mode falls back to performance.
  assert.equal(qwen4ArenaPlan('bogus', 16).mode, 'performance');
  assert.equal(qwen4ArenaPlan(undefined, 16).mode, 'performance');
  assert.equal(qwen4ArenaPlan().mode, 'performance');
});

test('qwen4 collector: T lines accumulate ids, DONE resolves, ERR rejects', async () => {
  const seen = [];
  const c = createQwen4Collector((id) => seen.push(id));
  c.push('READY 32768 stop hold holdb');
  c.push('T 9707');
  c.push('noise line');
  c.push('T 11');
  c.push('T notanumber');
  c.push('DONE 2 5 100 120 stop');
  assert.deepEqual(await c.promise, [9707, 11]);
  assert.deepEqual(seen, [9707, 11]);

  const bad = createQwen4Collector();
  bad.push('ERR boom');
  await assert.rejects(bad.promise, /ERR boom/);
});
