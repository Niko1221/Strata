/**
 * Regression tests for Lane 1 Desktop App, Monitor & Shell fixes in v0.2.47:
 * - #12311: single-flight inventory() deduplication in engine-library.mjs
 * - #12309: wide-window chat column width and wide/full prose alignment in chat-redesign.css
 * - #12338: Monitor Detailed layout places MonitorRequests below System resources & Caches + pop-out floating window
 * - #12318: startMinimized shell pref persistence + Linux run_window_process CloseRequested tray hide
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createEngineLibrary } from '../server/engine-library.mjs';
import { cleanPrefs, readShellPrefs, writeShellPrefs } from '../server/shell-prefs.mjs';

const read = rel => readFileSync(new URL(`../${rel}`, import.meta.url), 'utf8').replaceAll('\r\n', '\n');

test('#12311: createEngineLibrary.inventory() deduplicates overlapping refreshes in flight', async () => {
  let calls = 0, release;
  const control = {
    engines: () => {
      calls++;
      return new Promise(resolve => {
        release = () => resolve({ policy_version: 1, families: [{ family: 'qwen', engines: [] }], total_bytes: 0, serving: false });
      });
    },
  };
  const native = { state: () => ({ instances: [], jobs: [], installed: { models: [] }, hardware: { gpus: [] } }) };
  const lib = createEngineLibrary({ control, native, fetchReleases: null });
  const p1 = lib.inventory();
  const p2 = lib.inventory();
  const p3 = lib.inventory();
  assert.equal(calls, 1, 'concurrent inventory() calls share one Control read');
  release();
  const [r1, r2, r3] = await Promise.all([p1, p2, p3]);
  assert.equal(r1.status, 200);
  assert.deepEqual(r2, r1);
  assert.deepEqual(r3, r1);
  // After settling, a new refresh starts a fresh read
  const p4 = lib.inventory();
  assert.equal(calls, 2);
  release();
  assert.equal((await p4).status, 200);
});

test('#12309: chat-redesign.css scales wide windows cleanly and lets wide/full prose fill the column', () => {
  const css = read('src/styles/chat-redesign.css');
  assert.match(css, /--chat-width:\s*780px;/, 'default base width preserved');
  assert.match(css, /@container conversation \(min-width: 1120px\)/);
  assert.match(css, /:root\[data-measure='wide'\] \.chatcol \{ --chat-width: min\(1160px, 88cqi\); --st-measure: 100%; \}/);
  assert.match(css, /:root\[data-measure='full'\] \.chatcol \{ --chat-width: 100%; --st-measure: 100%; \}/);
});

test('#12338: Monitor Detailed view renders MonitorRequests below System resources and Caches, and wires Pop out window', () => {
  const monitor = read('src/screens/Monitor.tsx');
  const sysIdx = monitor.indexOf('<section className="mon-system">');
  const cacheIdx = monitor.indexOf('<MonitorCaches data={data} />');
  const reqIdx = monitor.indexOf('<MonitorRequests key={selection}');
  assert.ok(sysIdx > 0 && cacheIdx > sysIdx && reqIdx > cacheIdx, 'MonitorRequests sits below System resources and MonitorCaches');
  assert.match(monitor, /\/api\/shell\/monitor-window/);
  assert.match(monitor, /tr\('Pop out'\)/);
  const app = read('src/app/App.tsx');
  assert.match(app, /params\.get\('monitorWindow'\) === '1'/);
  const rustMain = readFileSync(new URL('../../desktop/src-tauri/src/main.rs', import.meta.url), 'utf8');
  assert.match(rustMain, /fn open_monitor_window\(/);
  const rustUpdater = readFileSync(new URL('../../desktop/src-tauri/src/updater.rs', import.meta.url), 'utf8');
  assert.match(rustUpdater, /\/shell\/monitor-window/);
});

test('#12318: startMinimized persists cleanly without altering legacy defaults, and Linux run_window_process hides on CloseRequested', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-startmin-'));
  try {
    const file = join(dir, 'shell-prefs.json');
    assert.equal('startMinimized' in cleanPrefs({}), false, 'omitted when unset so legacy shape stays intact');
    const saved = writeShellPrefs({ startMinimized: true }, file);
    assert.equal(saved.startMinimized, true);
    assert.equal(readShellPrefs(file).startMinimized, true);
    const turnedOff = writeShellPrefs({ startMinimized: false }, file);
    assert.equal(turnedOff.startMinimized, false);
    assert.equal(readShellPrefs(file).startMinimized, false);
  } finally { rmSync(dir, { recursive: true, force: true }); }

  const rustMain = readFileSync(new URL('../../desktop/src-tauri/src/main.rs', import.meta.url), 'utf8');
  const linuxBlock = rustMain.slice(rustMain.indexOf('fn run_window_process()'));
  assert.match(linuxBlock, /WindowEvent::CloseRequested[\s\S]*shell::read_prefs\(\)\.tray[\s\S]*tray::hide/);
  assert.match(linuxBlock, /apply_start_minimized/);
});
