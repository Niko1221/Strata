import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { trayEngineSummary } from '../src/lib/tray-engine.ts';

const baseNative = {
  available: true,
  catalog: {
    families: [{ title: 'Qwen4-35B-A3B', sizes: [{ id: 'qwen4-35b-a3b-compact' }] }],
  },
  installed: {
    models: [{ model: 'qwen4-35b-a3b-compact', ready: true }],
  },
  instances: [],
  jobs: [],
  lastLoadedModel: 'qwen4-35b-a3b-compact',
};

test('G-24 (#5088): trayEngineSummary projects stopped, loading, running, and error states cleanly', () => {
  const stopped = trayEngineSummary(baseNative);
  assert.deepEqual(stopped, {
    engineState: 'stopped',
    engineModel: '',
    canLoadLast: true,
    canUnload: false,
    lastModelId: 'qwen4-35b-a3b-compact',
  });

  const loading = trayEngineSummary({
    ...baseNative,
    instances: [{ id: 'i1', model: 'qwen4-35b-a3b-compact', label: 'Qwen4', status: 'loading' }],
  });
  assert.equal(loading.engineState, 'loading');
  assert.equal(loading.engineModel, 'Qwen4-35B-A3B');
  assert.equal(loading.canLoadLast, false);
  assert.equal(loading.canUnload, true);

  const running = trayEngineSummary({
    ...baseNative,
    instances: [{ id: 'i1', model: 'qwen4-35b-a3b-compact', label: 'Qwen4', status: 'ready' }],
  });
  assert.equal(running.engineState, 'running');
  assert.equal(running.engineModel, 'Qwen4-35B-A3B');
  assert.equal(running.canLoadLast, false);
  assert.equal(running.canUnload, true);

  const errored = trayEngineSummary({
    ...baseNative,
    instances: [{ id: 'i1', model: 'qwen4-35b-a3b-compact', label: 'Qwen4', status: 'error' }],
  });
  assert.equal(errored.engineState, 'error');
  assert.equal(errored.engineModel, 'Qwen4-35B-A3B');
  assert.equal(errored.canLoadLast, true);
  assert.equal(errored.canUnload, false);
});

test('G-24 (#5088): trayEngineSummary strips paths from model labels and disables load_last when uninstalled', () => {
  const pathLike = trayEngineSummary({
    ...baseNative,
    catalog: { families: [] },
    installed: { models: [] },
    instances: [{ id: 'i1', model: 'C:\\secret\\weights.gguf', label: '/home/user/model.gguf', status: 'ready' }],
  });
  assert.equal(pathLike.engineModel, '');
  assert.equal(pathLike.canLoadLast, false);
  assert.equal(pathLike.lastModelId, null);
});

test('G-24 (#5088): tray.rs, index.mjs, and DesktopActions wire engine status, load_last, and unload while preserving Lane 4 tray fixes', () => {
  const trayRs = readFileSync(new URL('../../desktop/src-tauri/src/tray.rs', import.meta.url), 'utf8');
  const indexMjs = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8');
  const desktopActions = readFileSync(new URL('../src/components/DesktopActions.tsx', import.meta.url), 'utf8');

  assert.match(trayRs, /engine-status/);
  assert.match(trayRs, /engine-load/);
  assert.match(trayRs, /engine-unload/);
  assert.match(trayRs, /is_restoring\(\)/);
  assert.match(trayRs, /show_menu_on_left_click\(cfg!\(target_os = "macos"\)\)/);
  assert.match(trayRs, /configure_system_command/);
  assert.match(indexMjs, /engine_state/);
  assert.match(indexMjs, /can_load_last/);
  assert.match(indexMjs, /can_unload/);
  assert.match(desktopActions, /kind === 'load_last'/);
  assert.match(desktopActions, /kind === 'unload'/);
  assert.match(desktopActions, /kind === 'engine_error'/);
});
