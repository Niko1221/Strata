import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { ROOMY_HOST } from './helpers/hardware.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));

async function unusedPort() {
  const server = createServer().listen(0, '127.0.0.1');
  await once(server, 'listening');
  const { port } = server.address();
  await new Promise((resolve, reject) => server.close(error => error ? reject(error) : resolve()));
  return port;
}

test('diagnostics retain the last recorded model startup after progress scrolls past it', { timeout: 60000 }, async () => {
  const home = await mkdtemp(join(tmpdir(), 'strata-native-log-export-'));
  const runtime = join(home, 'runtime');
  let host, exited;
  try {
    await mkdir(runtime);
    const loading = 'loading the model (the first start takes a minute or two) ...';
    const cache = "[strata] filling the GPU's expert cache (4027 experts, 7.08 GiB of VRAM) ...";
    const ready = 'ready: http://127.0.0.1:18500/v1  (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, context 32768 tokens, API key required)';
    const tail = Array.from({ length: 205 }, (_, i) => `[strata] thinking: ${i} of budget 4096 tokens`);
    tail.push('[strata] done: 206 tokens in 50 s');
    await writeFile(join(runtime, 'app-1.server.log'), [
      loading, "[strata] filling the GPU's expert cache (1234 experts, 1 GiB of VRAM) ...", ready,
      loading, 'example internal argument SECRET_SENTINEL', cache, ready,
      "[strata] filling the GPU's expert cache (9999 experts, 16 GiB of VRAM) ...",
      ...tail,
    ].join('\r\n'));
    await writeFile(join(runtime, 'app-2.server.log'), [loading, cache, ready].join('\n'));
    await writeFile(join(runtime, 'app-3.server.log'), [
      loading, cache, ready, ...tail, 'model unloaded; the first request loads it ...',
    ].join('\n'));
    const port = await unusedPort();
    const env = {
      ...process.env, HOME: home, USERPROFILE: home, STRATA_HOME: home,
      LOCALAPPDATA: join(home, 'Local'), APPDATA: join(home, 'Roaming'),
      STRATA_WORKSPACE: join(home, 'workspace'), STRATA_MODELS_DIR: join(home, 'models'),
      STRATA_SETTINGS_FILE: join(home, 'settings.json'), STRATA_COMPONENTS_DIR: join(home, 'components'),
      STRATA_CONTROL_DIR: join(home, 'no-control'), STRATA_HARNESS_DIR: join(home, 'no-harness'),
      STRATA_NATIVE_REPO: join(home, 'no-repo'), STRATA_RUNTIME_DIR: runtime,
      STRATA_PORT: String(port), STRATA_SHARE_PORT: String(await unusedPort()),
      STRATA_TUNNEL_PORT: String(await unusedPort()), STRATA_BIND: '127.0.0.1',
      STRATA_REAL_ENGINE: '0', STRATA_AGENT: 'off', STRATA_NO_ACQUIRE: '1', STRATA_TEST_HARDWARE: ROOMY_HOST,
    };
    host = spawn(process.execPath, ['server/index.mjs'], { cwd: root, env, stdio: ['ignore', 'ignore', 'pipe'] });
    let startError = '';
    host.stderr.setEncoding('utf8');
    host.stderr.on('data', chunk => { startError = (startError + chunk).slice(-2000); });
    exited = once(host, 'exit');
    const url = `http://127.0.0.1:${port}`;
    let up = false;
    for (let i = 0; i < 200 && !up && host.exitCode === null; i++) {
      try { up = (await fetch(url + '/api/health')).ok; } catch { await delay(150); }
    }
    assert.ok(up, `the real Host started\n${startError}`);
    const response = await fetch(url + '/api/native/logs/save', {
      method: 'POST', headers: { 'content-type': 'application/json', 'x-strata-client': 'ui' }, body: '{}',
    });
    assert.equal(response.status, 200);
    const { path } = await response.json();
    const report = (await readFile(path, 'utf8')).replaceAll('\r\n', '\n');
    const startup = report.split('== app-1.server.log (last recorded startup) ==\n')[1]?.split('\n\n')[0];
    assert.ok(startup, 'the model startup is present before the server tail');
    assert.ok(startup.includes(cache));
    assert.doesNotMatch(report, /1234 experts|9999 experts|SECRET_SENTINEL|app-[23]\.server\.log \(last recorded startup\)/);
    assert.ok(report.includes(['== app-1.server.log (last lines) ==', ...tail.slice(-200)].join('\n')));
    assert.ok(report.includes(['== app-2.server.log (last lines) ==', loading, cache, ready].join('\n')));
  } finally {
    if (host?.exitCode === null) host.kill();
    if (exited) await exited;
    await rm(home, { recursive: true, force: true });
  }
});
