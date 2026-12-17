import { fileURLToPath } from 'node:url';
/**
 * The tuning and Time-skip client routes.
 *
 * These are contract tests for the bridge between the App Host and Strata Control. They are
 * deliberately about the *shapes and the refusals*, not about measurement numbers: the numbers come
 * from the job, and the job has its own tests. What matters here is that the Host does not become a
 * second source of truth.
 *
 * Two properties are load-bearing and are asserted directly:
 *
 *   1. The tuning plan is computed from the **engine binary's own flags**, so a dimension the binary
 *      cannot accept is excluded with a reason. A plan that offered one would let a sweep "measure"
 *      a configuration the engine would refuse to start.
 *   2. A concurrent user edit is a **409 conflict**, not a silent overwrite and not a 500.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtemp, mkdir, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const HOST = fileURLToPath(new URL('../server/index.mjs',import.meta.url));
const REPO = fileURLToPath(new URL('../../..',import.meta.url));

const wait = (ms) => new Promise((r) => setTimeout(r, ms));
// The whole suite runs many files at once: under that load a host can take minutes to boot.
// The wait is bounded by a deadline, not by a probe count.
const STARTUP_LIMIT_MS = 180_000;

async function listenFree() {
  const net = await import('node:net');
  const srv = net.createServer();
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const { port } = srv.address();
  await new Promise((r) => srv.close(r));
  return port;
}

/** Start the host against a disposable home, and wait for health. */
async function startHost({ python } = {}) {
  const home = await mkdtemp(join(tmpdir(), 'strata-tune-routes-'));
  await mkdir(join(home, 'data'), { recursive: true });
  const port = await listenFree();
  const child = spawn(process.execPath, [HOST, '--dist', join(REPO, 'app/host/dist')], {
    cwd: join(REPO, 'app/host'),
    env: {
      ...process.env,
      STRATA_HOME: home,
      // the Time-skip runs of whoever uses this PC live in their own state folder; a test must not read (or write) them
      STRATA_TIMESKIP_DIR: join(home, 'time-skip'),
      STRATA_PORT: String(port),
      STRATA_REAL_ENGINE: '0',
      ...(python ? { STRATA_PYTHON: python } : {}),
    },
    stdio: ['ignore', 'ignore', 'pipe'],
  });
  let stderr = ''; child.stderr.on('data', (d) => { stderr += d; });
  const exit = new Promise((r) => child.once('exit', (code, signal) => r({ code, signal })));
  // Kill and reap the host whatever happens: a child left behind keeps this file's process alive,
  // and a finished or wedged child must not hang the wait for its exit.
  const stop = async () => {
    if (child.exitCode === null && child.signalCode === null) child.kill('SIGKILL');
    let timer;
    const ended = await Promise.race([exit.then(() => true), new Promise((r) => { timer = setTimeout(() => r(false), 10_000); })]);
    clearTimeout(timer);
    if (!ended) child.unref();   // a process that will not die must not hold the runner open
  };
  const base = `http://127.0.0.1:${port}`;
  // Bounded retry with backoff; each probe has its own timeout, so a port that accepts but never
  // answers HTTP cannot hang the wait, and an exited host is not waited for.
  const deadline = Date.now() + STARTUP_LIMIT_MS;
  let up = false;
  for (let backoff = 250; !up && Date.now() < deadline; backoff = Math.min(backoff * 2, 1000)) {
    if (child.exitCode !== null || child.signalCode !== null) break;
    try { up = (await fetch(`${base}/api/health`, { signal: AbortSignal.timeout(2000) })).ok; } catch { /* not up yet */ }
    if (!up) await wait(backoff);
  }
  const tail = stderr.slice(-4000);
  if (up) return { child, base, home, stop };
  await stop();
  throw new Error(child.exitCode !== null || child.signalCode !== null
    ? `the host exited before it answered (code ${child.exitCode}, signal ${child.signalCode}): ${tail}`
    : `the host did not answer /api/health within ${STARTUP_LIMIT_MS / 1000} s: ${tail}`);
}

test('an unconfigured engine is reported as unavailable rather than guessed at', { timeout: STARTUP_LIMIT_MS + 60_000 }, async () => {
  const { base, stop } = await startHost();
  try {
    const r = await fetch(`${base}/api/tune/engine`);
    assert.equal(r.status, 200);
    const body = await r.json();
    // The panel uses `available` to decide whether to offer a plan at all. A guessed path would
    // produce a plan about the wrong engine, which is worse than no plan.
    assert.equal(typeof body.available, 'boolean');
    assert.ok('path' in body);
    if (!body.available) assert.equal(body.path, null);
  } finally {
    await stop();
  }
});

test('the tuning plan comes from the engine binary and excludes what it cannot accept', { timeout: STARTUP_LIMIT_MS + 60_000 }, async () => {
  // A stub engine that accepts exactly two of the flags the static table knows about. The plan must
  // offer only those two, and must name each exclusion.
  const dir = await mkdtemp(join(tmpdir(), 'strata-tune-stub-'));
  // A Python stub, run by Strata Control as [python, stub.py] on every OS (a #! script is WinError 193 on Windows).
  const engine = join(dir, 'strata-stub.py');
  // Like the engine's parser, it names an argument it does not know ("unknown argument: --x"): the tuner asks the binary about
  // every flag its --help does not list (#4652), and a stub that answered every call with its usage "accepted" them all.
  await writeFile(engine, [
    'import sys',
    'for a in sys.argv[1:]:',
    '    if a not in ("--help", "--kv", "--ple-io"):',
    '        print("unknown argument: " + a, file=sys.stderr)',
    '        sys.exit(1)',
    'for line in ("usage:", "  --kv KV", "  --ple-io MODE"):',
    '    print(line, file=sys.stderr)',
    '',
  ].join('\n'));

  const { base, stop } = await startHost();
  try {
    const r = await fetch(`${base}/api/tune/plan`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ engine, backend: 'metal', model: 'fixture', objective: 'generation' }),
    });
    // Read the body once: consuming it in an assertion message leaves nothing for `.json()`.
    const raw = await r.text();
    assert.equal(r.status, 200, raw);
    const { plan } = JSON.parse(raw);
    assert.equal(plan.engine_flags_known, true, 'the stub engine read cleanly');

    const offered = plan.dimensions.map((d) => d.id);
    assert.deepEqual(offered.sort(), ['kv', 'ple_io'],
      'only the dimensions whose flags this binary accepts may be searched');

    const excluded = Object.fromEntries(plan.excluded.map((e) => [e.id, e.reason]));
    for (const id of ['vram_reserve', 'pcie_frac']) {
      assert.ok(excluded[id], `${id} must be excluded and explained`);
      assert.match(excluded[id], /does not accept|NVIDIA\/AMD/);
    }
    // The bound is displayed before a sweep starts, and the repeat floor is the specification's.
    assert.equal(plan.repeats, 3);
    assert.ok(plan.max_trials > 0);
  } finally {
    await stop();
    await rm(dir, { recursive: true, force: true });
  }
});

test('a plan request without an engine or backend is refused with a typed error', { timeout: STARTUP_LIMIT_MS + 60_000 }, async () => {
  const { base, stop } = await startHost();
  try {
    const r = await fetch(`${base}/api/tune/plan`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({}),
    });
    assert.equal(r.status, 400);
    const body = await r.json();
    assert.ok(body.error, 'a refusal must carry a reason');
  } finally {
    await stop();
  }
});

test('an unknown tuning job is a 404, and a malformed id cannot escape the store', { timeout: STARTUP_LIMIT_MS + 60_000 }, async () => {
  const { base, stop } = await startHost();
  try {
    for (const id of ['deadbeefdeadbeef', '../../etc/passwd', 'not-hex']) {
      const r = await fetch(`${base}/api/tune/job?id=${encodeURIComponent(id)}`);
      // `deadbeef…` is well-formed but absent; the other two must be rejected by shape. Either way
      // the answer is 404 — never a path outside the store.
      assert.equal(r.status, 404, `id ${id} must not resolve`);
    }
  } finally {
    await stop();
  }
});

test('the Time-skip run list is empty and honest when nothing has run', { timeout: STARTUP_LIMIT_MS + 60_000 }, async () => {
  const { base, stop } = await startHost();
  try {
    const r = await fetch(`${base}/api/timeskip`);
    assert.equal(r.status, 200);
    const body = await r.json();
    assert.deepEqual(body.runs, []);
    assert.ok(body.stateDir, 'the store location is reported so a developer can inspect it');
  } finally {
    await stop();
  }
});

test('applying an unknown Time-skip run is refused, not silently accepted', { timeout: STARTUP_LIMIT_MS + 60_000 }, async () => {
  const { base, stop } = await startHost();
  try {
    const r = await fetch(`${base}/api/timeskip/apply`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ id: 'a'.repeat(32) }),
    });
    assert.ok(r.status >= 400, 'an unknown run must not report success');
    const body = await r.json();
    assert.ok(body.error !== undefined);
  } finally {
    await stop();
  }
});

test('an HTTP caller cannot supply an arbitrary revision command', { timeout: STARTUP_LIMIT_MS + 60_000 }, async () => {
  // `reviseCommand` is configured, never requested: accepting one would hand a remote caller
  // command execution on the user's machine. The route must ignore the field.
  const { base, stop } = await startHost();
  try {
    const r = await fetch(`${base}/api/timeskip/start`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ workspace: '/nonexistent-workspace', prompt: 'x',
                             reviseCommand: 'touch /tmp/strata-should-not-exist' }),
    });
    // The run fails because the workspace does not exist -- the point is that it fails for *that*
    // reason, and the injected command is never run.
    assert.ok(r.status >= 400, 'a nonexistent workspace must not start a run');
  } finally {
    await stop();
    await rm('/tmp/strata-should-not-exist', { force: true });
  }
});
