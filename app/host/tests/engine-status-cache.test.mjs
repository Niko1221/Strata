import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { createControl } from '../server/control-runtime.mjs';

const controlConfig = dir => ({ dir, python: 'python3', cli: `${dir}/strata.py` });
const report = version => ({ usable: true, engine: { version } });

test('passive Windows engine status joins a pending CLI read and expires a usable result', async () => {
  let time = 0;
  const reads = [];
  const control = createControl({
    control: controlConfig('/first'),
    now: () => time,
    run: () => new Promise(resolve => reads.push(value => resolve({ code: 0, json: value }))),
  });

  const first = control.engine({ passive: true });
  const parallel = control.engine({ passive: true });
  await Promise.resolve();
  assert.equal(reads.length, 1);
  reads[0](report('0.1.1'));
  assert.deepEqual(await Promise.all([first, parallel]), [report('0.1.1'), report('0.1.1')]);

  time = 44_999;
  assert.deepEqual(await control.engine({ passive: true }), report('0.1.1'));
  assert.equal(reads.length, 1);
  time = 45_000;
  const later = control.engine({ passive: true });
  assert.equal(reads.length, 2);
  reads[1](report('0.1.2'));
  assert.deepEqual(await later, report('0.1.2'));
});

test('passive engine status retries a missing component or subprocess error', async () => {
  const answers = [
    { code: 5, json: { usable: false, notice: 'No engine installed.' } },
    new Error('could not start Control'),
    { code: 0, json: report('0.1.2') },
  ];
  const control = createControl({
    control: controlConfig('/install'),
    run: async () => {
      const next = answers.shift();
      if (next instanceof Error) throw next;
      return next;
    },
  });
  assert.equal((await control.engine({ passive: true })).usable, false);
  await assert.rejects(control.engine({ passive: true }), /could not start Control/);
  assert.deepEqual(await control.engine({ passive: true }), report('0.1.2'));
  assert.deepEqual(await control.engine({ passive: true }), report('0.1.2'));
  assert.equal(answers.length, 0);
});

test('explicit backend bypasses passive cache and fresh default reads invalidate a pending result', async () => {
  const reads = [];
  const control = createControl({
    control: controlConfig('/install'),
    run: args => new Promise(resolve => {
      reads.push({ args, complete: value => resolve({ code: 0, json: value }) });
    }),
  });
  const stale = control.engine({ passive: true });
  const explicit = control.engine({ backend: 'hip', passive: true });
  assert.deepEqual(reads[1].args.slice(-2), ['--backend', 'hip']);
  reads[1].complete(report('explicit'));
  assert.deepEqual(await explicit, report('explicit'));

  const direct = control.engine();
  reads[2].complete(report('direct'));
  assert.deepEqual(await direct, report('direct'));
  reads[0].complete(report('stale'));
  assert.deepEqual(await stale, report('stale'));

  const next = control.engine({ passive: true });
  assert.equal(reads.length, 4);
  reads[3].complete(report('next'));
  assert.deepEqual(await next, report('next'));
});

test('switching Control drops a pending passive result from the old installation', async () => {
  const reads = [];
  const control = createControl({
    control: controlConfig('/old'),
    run: () => new Promise(resolve => reads.push(value => resolve({ code: 0, json: value }))),
  });
  const old = control.engine({ passive: true });
  assert.equal(control.reload({ find: () => controlConfig('/new') }), true);
  const next = control.engine({ passive: true });
  reads[1](report('new'));
  assert.deepEqual(await next, report('new'));
  reads[0](report('old'));
  assert.deepEqual(await old, report('old'));
  const cached = control.engine({ passive: true });
  assert.equal(reads.length, 2);
  assert.deepEqual(await cached, report('new'));
});

test('switching the installed engine invalidates the usable passive report', async () => {
  let version = '0.1.1';
  let polls = 0;
  const control = createControl({
    control: controlConfig('/install'),
    run: async args => {
      if (args[1] === 'use') {
        version = '0.1.2';
        return { code: 0, json: { ok: true } };
      }
      polls++;
      return { code: 0, json: report(version) };
    },
  });
  assert.deepEqual(await control.engine({ passive: true }), report('0.1.1'));
  await control.useEngine({ family: 'sycl', folder: 'new' });
  assert.deepEqual(await control.engine({ passive: true }), report('0.1.2'));
  assert.equal(polls, 2);
});

test('passive engine status caches a shape-only usable report, expires at 45 s, and invalidates on useEngine', async () => {
  let time = 0;
  let version = '0.1.100';
  let polls = 0;
  const shapeReport = v => ({
    ok: false,
    usable: false,
    engine: null,
    shapes: [{ shape: 'q4_lite', component: 'strata-q4-lite', usable: true, engine: { version: v } }],
  });
  const control = createControl({
    control: controlConfig('/install'),
    now: () => time,
    run: async args => {
      if (args[1] === 'use') {
        version = '0.1.101';
        return { code: 0, json: { ok: true } };
      }
      polls++;
      return { code: 5, json: shapeReport(version) };
    },
  });

  assert.deepEqual(await control.engine({ passive: true }), shapeReport('0.1.100'));
  time = 44_999;
  assert.deepEqual(await control.engine({ passive: true }), shapeReport('0.1.100'));
  assert.equal(polls, 1);

  time = 45_000;
  assert.deepEqual(await control.engine({ passive: true }), shapeReport('0.1.100'));
  assert.equal(polls, 2);

  await control.useEngine({ family: 'q4_lite', folder: 'new' });
  assert.deepEqual(await control.engine({ passive: true }), shapeReport('0.1.101'));
  assert.equal(polls, 3);
});

test('passive engine status still retries when generic and all shape engines are unusable', async () => {
  const answers = [
    { code: 5, json: { usable: false, shapes: [{ shape: 'q4_lite', usable: false }] } },
    { code: 5, json: { usable: false, shapes: [{ shape: 'q4_lite', usable: true, engine: { version: '0.1.100' } }] } },
  ];
  let polls = 0;
  const control = createControl({
    control: controlConfig('/install'),
    run: async () => answers[polls++],
  });

  assert.equal((await control.engine({ passive: true })).shapes[0].usable, false);
  assert.equal((await control.engine({ passive: true })).shapes[0].usable, true);
  assert.equal((await control.engine({ passive: true })).shapes[0].usable, true);
  assert.equal(polls, 2);
});

test('/api/control/status enables passive engine polling on all platforms once settled', () => {
  const indexSrc = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8');
  assert.match(indexSrc, /control\.engine\(\{\s*passive:\s*bundledEngineSettled\s*\}\)/);
});
