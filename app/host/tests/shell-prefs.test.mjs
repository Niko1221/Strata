/**
 * ALL-06 Shell/Tauri preferences tests (#11733, #5245):
 * - `windowDrawing` (`'auto' | 'gpu' | 'cpu'`) default, validation, persistence, and fallback clearing.
 * - `GET /api/shell` and `POST /api/shell/prefs` expose `windowDrawing`, `windowDrawingFallback`, and `platform`.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import net from 'node:net';
import { fileURLToPath } from 'node:url';
import { shellPrefsFile, readShellPrefs, writeShellPrefs, validWindowDrawing, WINDOW_DRAWING_MODES } from '../server/shell-prefs.mjs';

test('shell preferences follow relocated components before the desktop override', () => {
  const env = { STRATA_DESKTOP_DATA_DIR: 'desktop' };
  assert.equal(shellPrefsFile({ env }), join('desktop', 'shell-prefs.json'));
  env.STRATA_COMPONENTS_DIR = 'custom/components/';
  assert.equal(shellPrefsFile({ env }), join('custom', 'shell-prefs.json'));
  env.STRATA_COMPONENTS_DIR = '';
  assert.equal(shellPrefsFile({ env }), join('desktop', 'shell-prefs.json'));
});

const root = fileURLToPath(new URL('..', import.meta.url));
const delay = ms => new Promise(r => setTimeout(r, ms));
async function freePort() {
  const s = net.createServer();
  await new Promise(r => s.listen(0, '127.0.0.1', r));
  const p = s.address().port;
  await new Promise(r => s.close(r));
  return p;
}

test('ALL-06: shell-prefs validates, persists, and clears fallback for windowDrawing', () => {
  assert.deepEqual([...WINDOW_DRAWING_MODES], ['auto', 'gpu', 'cpu']);
  assert.equal(validWindowDrawing('auto'), true);
  assert.equal(validWindowDrawing('gpu'), true);
  assert.equal(validWindowDrawing('cpu'), true);
  assert.equal(validWindowDrawing('vulkan'), false);

  const dir = mkdtempSync(join(tmpdir(), 'strata-shell-prefs-'));
  const file = join(dir, 'shell-prefs.json');
  try {
    // Missing file defaults to auto
    assert.equal(readShellPrefs(file).windowDrawing, 'auto');
    assert.equal(readShellPrefs(file).windowDrawingFallback, undefined);

    // Save gpu
    const savedGpu = writeShellPrefs({ windowDrawing: 'gpu' }, file);
    assert.equal(savedGpu.windowDrawing, 'gpu');
    assert.equal(readShellPrefs(file).windowDrawing, 'gpu');

    // Simulate Rust supervisor persisting CPU fallback
    writeFileSync(file, JSON.stringify({ port: 0, tray: false, language: 'en', windowDrawing: 'cpu', windowDrawingFallback: true }));
    const afterFallback = readShellPrefs(file);
    assert.equal(afterFallback.windowDrawing, 'cpu');
    assert.equal(afterFallback.windowDrawingFallback, true);

    // When user explicitly picks a drawing mode again, windowDrawingFallback clears
    const cleared = writeShellPrefs({ windowDrawing: 'auto' }, file);
    assert.equal(cleared.windowDrawing, 'auto');
    assert.equal(cleared.windowDrawingFallback, undefined);
    assert.equal(JSON.parse(readFileSync(file, 'utf8')).windowDrawingFallback, undefined);

    // Invalid mode throws plain error
    assert.throws(() => writeShellPrefs({ windowDrawing: 'metal' }, file), /Automatic, Graphics card, or Processor/i);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('ALL-06 HTTP API: GET /api/shell and POST /api/shell/prefs expose windowDrawing and platform', async () => {
  const home = mkdtempSync(join(tmpdir(), 'strata-shell-api-'));
  const port = await freePort();
  const env = {
    ...process.env,
    STRATA_HOME: home,
    STRATA_MODELS_DIR: join(home, 'models'),
    STRATA_PORT: String(port),
    STRATA_SHARE_PORT: String(await freePort()),
    STRATA_TUNNEL_PORT: String(await freePort()),
    STRATA_REAL_ENGINE: '1',
    STRATA_SETTINGS_FILE: join(home, 'app-settings.json'),
    STRATA_COMPONENTS_DIR: join(home, 'components'),
    LOCALAPPDATA: join(home, 'Local'),
    APPDATA: join(home, 'Roaming'),
    XDG_DATA_HOME: join(home, 'xdg-data'),
    XDG_STATE_HOME: join(home, 'xdg-state'),
    XDG_CONFIG_HOME: join(home, 'xdg-config'),
  };
  const host = spawn(process.execPath, ['server/index.mjs'], { cwd: root, stdio: 'ignore', env });
  const exit = new Promise(r => host.once('exit', (code, signal) => r({ code, signal })));
  try {
    let up = false;
    for (let i = 0; i < 150 && !up; i++) {
      try { up = (await fetch(`http://127.0.0.1:${port}/api/health`)).ok; } catch { await delay(100); }
    }
    assert.ok(up, 'host started');
    const base = `http://127.0.0.1:${port}`;

    const initial = await (await fetch(`${base}/api/shell`)).json();
    assert.equal(initial.windowDrawing, 'auto');
    assert.equal(initial.platform, process.platform);

    const updated = await (await fetch(`${base}/api/shell/prefs`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ windowDrawing: 'cpu' }),
    })).json();
    assert.equal(updated.windowDrawing, 'cpu');

    const bad = await fetch(`${base}/api/shell/prefs`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ windowDrawing: 'bogus' }),
    });
    assert.equal(bad.status, 400);
  } finally {
    host.kill('SIGKILL');
    await exit;
    rmSync(home, { recursive: true, force: true });
  }
});

test('#12754 HTTP API: POST /api/shell/prefs verifies /shell/autostart via dynamic window bridge before saving shell-prefs.json', async () => {
  const http = await import('node:http');
  const home = mkdtempSync(join(tmpdir(), 'strata-autostart-12754-'));
  const port = await freePort();
  const secret = 's'.repeat(64);
  const bridgeToken = 't'.repeat(32);
  let failBridge = true;
  const bridgeCalls = [];
  const bridgeServer = http.createServer((req, res) => {
    const u = new URL(req.url, 'http://127.0.0.1');
    if (req.headers.authorization !== `Bearer ${bridgeToken}`) { res.writeHead(403); res.end(); return; }
    if (req.method === 'POST' && u.pathname === '/shell/autostart') {
      const enabled = u.searchParams.get('enabled') === '1';
      bridgeCalls.push(enabled);
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify(failBridge
        ? { updated: false, enabled, error: 'autostart dir unwritable' }
        : { updated: true, enabled }));
      return;
    }
    res.writeHead(404); res.end();
  });
  await new Promise(r => bridgeServer.listen(0, '127.0.0.1', r));
  const bridgePort = bridgeServer.address().port;
  const env = {
    ...process.env,
    STRATA_HOME: home,
    STRATA_MODELS_DIR: join(home, 'models'),
    STRATA_PORT: String(port),
    STRATA_SHARE_PORT: String(await freePort()),
    STRATA_TUNNEL_PORT: String(await freePort()),
    STRATA_UI_MODE: 'window',
    STRATA_SHUTDOWN_TOKEN: secret,
    STRATA_NO_ACQUIRE: '1',
    STRATA_NO_BUNDLED_ENGINE: '1',
  };
  const host = spawn(process.execPath, ['server/index.mjs'], { cwd: root, stdio: 'ignore', env });
  const exit = new Promise(r => host.once('exit', (code, signal) => r({ code, signal })));
  try {
    let up = false;
    for (let i = 0; i < 150 && !up; i++) {
      try { up = (await fetch(`http://127.0.0.1:${port}/api/health`)).ok; } catch { await delay(100); }
    }
    assert.ok(up, 'host started');
    const base = `http://127.0.0.1:${port}`;
    // Register the window bridge dynamically (just like desktop supervisor does after host startup).
    const reg = await fetch(`${base}/api/control/ui`, {
      method: 'POST',
      headers: { 'x-strata-shutdown': secret, 'content-type': 'application/json' },
      body: JSON.stringify({ bridge: { url: `http://127.0.0.1:${bridgePort}`, token: bridgeToken } }),
    });
    assert.equal(reg.status, 200);

    // 1) Bridge refuses -> POST /api/shell/prefs returns 500 with error and does NOT persist autoStart: true.
    const failed = await fetch(`${base}/api/shell/prefs`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-strata-client': 'ui' },
      body: JSON.stringify({ autoStart: true }),
    });
    assert.equal(failed.status, 500);
    const failedBody = await failed.json();
    assert.match(failedBody.error, /autostart dir unwritable/);
    assert.equal((await (await fetch(`${base}/api/shell`)).json()).autoStart, false);

    // 2) Bridge succeeds -> POST /api/shell/prefs returns 200 and persists autoStart: true.
    failBridge = false;
    const ok = await fetch(`${base}/api/shell/prefs`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-strata-client': 'ui' },
      body: JSON.stringify({ autoStart: true }),
    });
    assert.equal(ok.status, 200);
    assert.equal((await ok.json()).autoStart, true);
    assert.deepEqual(bridgeCalls, [true, true]);
  } finally {
    host.kill('SIGKILL');
    await exit;
    await new Promise(r => bridgeServer.close(r));
    rmSync(home, { recursive: true, force: true });
  }
});
