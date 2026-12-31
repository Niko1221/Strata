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
import { readShellPrefs, writeShellPrefs, validWindowDrawing, WINDOW_DRAWING_MODES } from '../server/shell-prefs.mjs';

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
