/**
 * Unit tests for built-in Cua Driver desktop control (Option B):
 * - cua-probe.mjs discovery, manifest parsing, self-test, and revoke
 * - tools-settings.mjs persistence, validation, and profileView wiring
 * - profile.mjs & preset.mjs MCP wiring, --text-only selection, prompt guidance, and protectedPids
 * - computer-use-guard.mjs & strata-gate.mjs approval rules and self-protection
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  clearCuaCache,
  cuaCandidates,
  findCuaDriver,
  revokeCuaSessions,
  runCuaSelfTest,
} from '../server/agent/cua-probe.mjs';
import {
  COMPUTER_USE_LOOKING,
  COMPUTER_USE_SERVER,
  computerUseManualDecision,
  computerUseSelfGuard,
  isComputerUseReadOnly,
} from '../server/agent/computer-use-guard.mjs';
import {
  computerUseSelfGuardDecision,
  manualDecision,
  planDecision,
  unattendedDecision,
} from '../server/agent/plugins/strata-gate.mjs';
import { createAgentTools } from '../server/agent/tools-settings.mjs';
import { askFor } from '../server/agent/ask.mjs';
import { buildProfile } from '../server/agent/profile.mjs';
import { COMPUTER_USE_WORDS, agentPromptFor } from '../server/agent/preset.mjs';

const tmp = () => mkdtempSync(join(tmpdir(), 'strata-cua-'));
const cleanup = dir => { try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } };
const entriesOf = profile => JSON.parse(profile.patch.split('\n').slice(1).join('\n'));
const makeTools = (dir, state = {}, cuaProbe) => {
  let saved = state;
  return {
    tools: createAgentTools({
      read: () => saved,
      write: v => { saved = v; },
      dataDir: dir,
      computerUse: cuaProbe,
    }),
    saved: () => saved,
  };
};

// ---------------------------------------------------------------- cua-probe.mjs

test('cuaCandidates includes explicit env overrides first and platform defaults', () => {
  const win = cuaCandidates('win32', {
    CUA_DRIVER_PATH: 'C:\\Custom\\cua-driver.exe',
    STRATA_CUA_DRIVER_PATH: 'D:\\Alt\\cua-driver.exe',
    LOCALAPPDATA: 'C:\\Users\\Test\\AppData\\Local',
    USERPROFILE: 'C:\\Users\\Test',
    PROGRAMFILES: 'C:\\Program Files',
  });
  assert.equal(win[0], 'C:\\Custom\\cua-driver.exe');
  assert.equal(win[1], 'D:\\Alt\\cua-driver.exe');
  assert.ok(win.some(p => p.endsWith('Programs\\Cua\\cua-driver\\bin\\cua-driver.exe')));
  assert.ok(win.some(p => p.endsWith('.local\\bin\\cua-driver.exe')));
  assert.ok(win.some(p => p.endsWith('Cua\\cua-driver\\bin\\cua-driver.exe')));

  const mac = cuaCandidates('darwin', { HOME: '/Users/test' });
  assert.ok(mac.includes('/Users/test/.local/bin/cua-driver'));
  assert.ok(mac.includes('/opt/homebrew/bin/cua-driver'));
  assert.ok(mac.includes('/Applications/Cua Driver.app/Contents/MacOS/cua-driver'));

  const lin = cuaCandidates('linux', { HOME: '/home/test' });
  assert.ok(lin.includes('/home/test/.local/bin/cua-driver'));
  assert.ok(lin.includes('/usr/local/bin/cua-driver'));
  assert.ok(lin.includes('/usr/bin/cua-driver'));
});

test('findCuaDriver parses version & manifest, respects customPath, and falls back when missing', () => {
  clearCuaCache();
  const fakeBin = 'C:\\Users\\Test\\AppData\\Local\\Programs\\Cua\\cua-driver\\bin\\cua-driver.exe';
  const manifestJson = JSON.stringify({
    binary_version: '0.73.1',
    mcp_invocation: { command: fakeBin, args: ['mcp'] },
    subcommands: [{ name: 'mcp', args: [{ name: '--text-only', type: 'flag' }] }],
  });

  const found = findCuaDriver({
    platform: 'win32',
    env: { LOCALAPPDATA: 'C:\\Users\\Test\\AppData\\Local' },
    exists: p => p === fakeBin,
    spawnImpl: (_cmd, args) => {
      if (args[0] === '--version') return { status: 0, stdout: 'cua-driver 0.73.1 — desktop driver\n', stderr: '' };
      if (args[0] === 'manifest') return { status: 0, stdout: manifestJson, stderr: '' };
      return { status: 1, stdout: '', stderr: '' };
    },
    cache: false,
  });
  assert.deepEqual(found, {
    found: true,
    path: fakeBin,
    version: '0.73.1',
    mcpArgs: ['mcp'],
    supportsTextOnly: true,
  });

  // customPath overrides default discovery and reports not found when invalid.
  const badOverride = findCuaDriver({
    platform: 'win32',
    customPath: 'C:\\Missing\\cua-driver.exe',
    exists: p => p === fakeBin,
    spawnImpl: () => { throw new Error('must not spawn when customPath missing'); },
    cache: false,
  });
  assert.equal(badOverride.found, false);
  assert.equal(badOverride.path, null);

  // PATH fallback via where/which.
  const pathBin = '/opt/bin/cua-driver';
  const viaWhich = findCuaDriver({
    platform: 'linux',
    env: { HOME: '/home/none' },
    exists: p => p === pathBin,
    spawnImpl: (cmd, args) => {
      if (cmd === 'which' && args[0] === 'cua-driver') return { status: 0, stdout: `${pathBin}\n`, stderr: '' };
      if (args[0] === '--version') return { status: 0, stdout: 'cua-driver 0.74.0\n', stderr: '' };
      if (args[0] === 'manifest') return { status: 1, stdout: '', stderr: 'no manifest' };
      return { status: 1, stdout: '', stderr: '' };
    },
    cache: false,
  });
  assert.deepEqual(viaWhich, {
    found: true,
    path: pathBin,
    version: '0.74.0',
    mcpArgs: ['mcp'],
    supportsTextOnly: false,
  });

  // Missing everywhere.
  const missing = findCuaDriver({
    platform: 'linux',
    env: { HOME: '/home/none' },
    exists: () => false,
    spawnImpl: () => ({ status: 1, stdout: '', stderr: '' }),
    cache: false,
  });
  assert.deepEqual(missing, { found: false, path: null, version: null, mcpArgs: ['mcp'], supportsTextOnly: false });
});

test('runCuaSelfTest and revokeCuaSessions handle pass, failure, and thrown errors', () => {
  const pass = runCuaSelfTest('/bin/cua-driver', {
    spawnImpl: () => ({
      status: 0,
      stdout: JSON.stringify({
        ok: true,
        steps: [{ id: 'screen_read', message: 'Read screen', status: 'pass', fix: null }],
        fixes: [],
        note: 'Ready',
        example_prompt: 'Open Calculator',
      }),
      stderr: '',
    }),
  });
  assert.equal(pass.ok, true);
  assert.equal(pass.steps.length, 1);
  assert.equal(pass.examplePrompt, 'Open Calculator');

  const probesPass = runCuaSelfTest('/bin/cua-driver', {
    spawnImpl: () => ({
      status: 0,
      stdout: JSON.stringify({
        ok: true,
        build: { version: '0.91.0' },
        probes: [
          { label: 'binary', message: 'cua-driver 0.91.0', status: 'ok' },
          { label: 'UI Automation', message: 'CoCreateInstance succeeded', status: 'ok' },
          { label: 'optional', message: 'Needs setup', status: 'warn', fix: 'Check setting' },
        ],
      }),
      stderr: '',
    }),
  });
  assert.equal(probesPass.ok, true);
  assert.deepEqual(probesPass.steps, [
    { id: 'binary', message: 'cua-driver 0.91.0', status: 'pass', fix: null },
    { id: 'UI Automation', message: 'CoCreateInstance succeeded', status: 'pass', fix: null },
    { id: 'optional', message: 'Needs setup', status: 'fail', fix: 'Check setting' },
  ]);

  const fail = runCuaSelfTest('/bin/cua-driver', {
    spawnImpl: () => ({
      status: 1,
      stdout: JSON.stringify({ ok: false, steps: [{ id: 'pointer', message: 'Denied', status: 'fail', fix: 'Grant permission' }], fixes: ['Grant permission'] }),
      stderr: '',
    }),
  });
  assert.equal(fail.ok, false);
  assert.deepEqual(fail.fixes, ['Grant permission']);

  const thrown = runCuaSelfTest('/bin/cua-driver', { spawnImpl: () => { throw new Error('ENOENT'); } });
  assert.equal(thrown.ok, false);
  assert.match(thrown.error, /ENOENT/);

  assert.deepEqual(revokeCuaSessions(null), { ok: false, skipped: true, revokedCount: 0 });
  const emptyRevoke = revokeCuaSessions('/bin/cua-driver', {
    spawnImpl: (_cmd, args) => {
      assert.deepEqual(args, ['sessions', 'list', '--json']);
      return { status: 0, stdout: JSON.stringify({ count: 0, sessions: [] }), stderr: '' };
    },
  });
  assert.deepEqual(emptyRevoke, { ok: true, revokedCount: 0 });

  const calls = [];
  const multiRevoke = revokeCuaSessions('/bin/cua-driver', {
    spawnImpl: (_cmd, args) => {
      calls.push(args);
      if (args[0] === 'sessions') {
        return { status: 0, stdout: JSON.stringify({ sessions: [{ session: 's-1' }, { id: 's-2' }, 's-3'] }), stderr: '' };
      }
      return { status: 0, stdout: 'ok', stderr: '' };
    },
  });
  assert.deepEqual(multiRevoke, { ok: true, revokedCount: 3 });
  assert.deepEqual(calls, [
    ['sessions', 'list', '--json'],
    ['revoke', '--session', 's-1'],
    ['revoke', '--session', 's-2'],
    ['revoke', '--session', 's-3'],
  ]);

  const thrownRevoke = revokeCuaSessions('/bin/cua-driver', { spawnImpl: () => { throw new Error('boom'); } });
  assert.equal(thrownRevoke.ok, false);
  assert.equal(thrownRevoke.revokedCount, 0);
  assert.match(thrownRevoke.error, /boom/);
});

// ---------------------------------------------------------------- tools-settings.mjs

test('tools-settings persists and validates computerUse options and exposes profileView', () => {
  const dir = tmp();
  try {
    const probed = [];
    const probe = customPath => {
      probed.push(customPath);
      return customPath === 'C:\\Bad\\cua.exe'
        ? { found: false, path: null, version: null, mcpArgs: ['mcp'], supportsTextOnly: false }
        : { found: true, path: customPath || 'C:\\Cua\\cua-driver.exe', version: '0.73.1', mcpArgs: ['mcp'], supportsTextOnly: true };
    };
    const { tools } = makeTools(dir, {}, probe);
    const initial = tools.view();
    assert.deepEqual(initial.computerUse, {
      enabled: false,
      mode: 'auto',
      customPath: '',
      found: true,
      path: 'C:\\Cua\\cua-driver.exe',
      version: '0.73.1',
      supportsTextOnly: true,
    });
    assert.equal(tools.profileView().computerUseEnabled, false);

    assert.throws(() => tools.update({ computerUse: { mode: 'invalid' } }), /Automatic, Text-only or Visual/);
    assert.throws(() => tools.update({ computerUse: { customPath: 'a\nb' } }), /one line/);

    const updated = tools.update({ computerUse: { enabled: true, mode: 'text-only', customPath: 'C:\\Alt\\cua-driver.exe' } });
    assert.equal(updated.computerUse.enabled, true);
    assert.equal(updated.computerUse.mode, 'text-only');
    assert.equal(updated.computerUse.customPath, 'C:\\Alt\\cua-driver.exe');

    const pv = tools.profileView();
    assert.equal(pv.computerUseEnabled, true);
    assert.equal(pv.computerUsePath, 'C:\\Alt\\cua-driver.exe');
    assert.equal(pv.computerUseMode, 'text-only');
    assert.deepEqual(pv.computerUseMcpArgs, ['mcp']);
    assert.equal(pv.computerUseSupportsTextOnly, true);

    tools.update({ computerUse: { customPath: 'C:\\Bad\\cua.exe' } });
    assert.equal(tools.profileView().computerUseEnabled, false);
    assert.ok(probed.includes('C:\\Alt\\cua-driver.exe'));
  } finally { cleanup(dir); }
});

// ---------------------------------------------------------------- profile.mjs & preset.mjs

test('profile wires mcp-strata-computer-use, --text-only mode logic, prompt guidance, and protectedPids', () => {
  const baseTools = (overrides = {}) => ({
    off: new Set(),
    search: { provider: 'builtin', key: '' },
    servers: {},
    hasInstructionTools: false,
    hasCommandTools: false,
    toolFile: null,
    browserEnabled: false,
    computerUseEnabled: true,
    computerUsePath: 'C:\\Cua\\cua-driver.exe',
    computerUseMode: 'auto',
    computerUseMcpArgs: ['mcp'],
    computerUseSupportsTextOnly: true,
    ...overrides,
  });

  const textModel = [{ id: 'm1', baseUrl: 'http://127.0.0.1:8080/v1', modelId: 'qwen4-text', context: 32768, vision: false }];
  const visionModel = [{ id: 'm2', baseUrl: 'http://127.0.0.1:8080/v1', modelId: 'glimmer-vis', context: 32768, vision: true }];

  const disabled = buildProfile({ local: textModel, connections: [], tools: baseTools({ computerUseEnabled: false }) });
  const disabledEntries = entriesOf(disabled);
  assert.equal(disabledEntries.flatMap(e => e.insert ?? []).find(r => r.id === 'mcp-strata-computer-use'), undefined);
  assert.ok(!disabledEntries.find(e => e.id === 'preset-standard').config.plugins.find(p => p.id === 'persona').config.prefix.includes(COMPUTER_USE_WORDS));
  assert.ok(!agentPromptFor('win32', { computerUse: false }).includes(COMPUTER_USE_WORDS));

  const autoText = buildProfile({ local: textModel, connections: [], tools: baseTools({ computerUseMode: 'auto' }) });
  const autoTextRow = entriesOf(autoText).flatMap(e => e.insert ?? []).find(r => r.id === 'mcp-strata-computer-use');
  assert.equal(autoTextRow.config.serverName, 'strata-computer-use');
  assert.equal(autoTextRow.config.command, 'C:\\Cua\\cua-driver.exe');
  assert.deepEqual(autoTextRow.config.args, ['mcp', '--text-only']);
  assert.ok(entriesOf(autoText).find(e => e.id === 'preset-standard').config.plugins.find(p => p.id === 'persona').config.prefix.includes(COMPUTER_USE_WORDS));

  const gateRow = entriesOf(autoText).flatMap(e => e.insert ?? []).find(r => r.id === 'strata-gate');
  assert.ok(Array.isArray(gateRow.config.protectedPids));
  assert.ok(gateRow.config.protectedPids.includes(process.pid));

  const autoVision = buildProfile({ local: visionModel, connections: [], tools: baseTools({ computerUseMode: 'auto' }) });
  const autoVisionRow = entriesOf(autoVision).flatMap(e => e.insert ?? []).find(r => r.id === 'mcp-strata-computer-use');
  assert.deepEqual(autoVisionRow.config.args, ['mcp']);

  const forcedTextOnVision = buildProfile({ local: visionModel, connections: [], tools: baseTools({ computerUseMode: 'text-only' }) });
  const forcedTextRow = entriesOf(forcedTextOnVision).flatMap(e => e.insert ?? []).find(r => r.id === 'mcp-strata-computer-use');
  assert.deepEqual(forcedTextRow.config.args, ['mcp', '--text-only']);

  const forcedVisualOnText = buildProfile({ local: textModel, connections: [], tools: baseTools({ computerUseMode: 'visual' }) });
  const forcedVisualRow = entriesOf(forcedVisualOnText).flatMap(e => e.insert ?? []).find(r => r.id === 'mcp-strata-computer-use');
  assert.deepEqual(forcedVisualRow.config.args, ['mcp']);

  assert.notEqual(disabled.toolsSignature, autoText.toolsSignature);
  assert.notEqual(forcedTextOnVision.toolsSignature, autoVision.toolsSignature);
});

// ---------------------------------------------------------------- computer-use-guard.mjs & strata-gate.mjs

test('gate allows read-only Cua tools in Manual/Plan, asks for mutations in Manual, and denies clipboard_read & mutations in Plan/Unattended', () => {
  const readTools = ['list_windows', 'get_window_state', 'get_desktop_state', 'verify_state', 'health_report', 'check_permissions', 'active_context', 'browser_window_tabs', 'screen_lock'];
  for (const action of readTools) {
    assert.ok(COMPUTER_USE_LOOKING.has(action));
    const tool = `${COMPUTER_USE_SERVER}${action}`;
    assert.equal(isComputerUseReadOnly(tool), true);
    assert.equal(manualDecision({ name: tool, arguments: {} }), null, `Manual must allow ${action}`);
    assert.equal(planDecision({ name: tool, arguments: {} }), null, `Plan must allow ${action}`);
    assert.equal(unattendedDecision({ name: tool, arguments: {} })?.kind, 'deny', `Unattended must deny ${action}`);
  }

  // clipboard_read is intentionally NOT read-only (privacy-sensitive).
  const clipRead = `${COMPUTER_USE_SERVER}clipboard_read`;
  assert.equal(isComputerUseReadOnly(clipRead), false);
  assert.equal(manualDecision({ name: clipRead, arguments: {} })?.reason, 'Read the system clipboard');
  assert.equal(planDecision({ name: clipRead, arguments: {} })?.kind, 'deny');
  assert.equal(unattendedDecision({ name: clipRead, arguments: {} })?.kind, 'deny');

  const cases = [
    ['click', { element_token: 'btn_save' }, /Click on element btn_save/],
    ['click', { pid: 4242, x: 100.4, y: 200.6 }, /Click on PID 4242 at \(100, 201\)/],
    ['double_click', { x: 10, y: 20 }, /Double-click on \(10, 20\)/],
    ['hover', { x: 50, y: 60 }, /Hover over \(50, 60\)/],
    ['right_click', { pid: 77 }, /Right-click on PID 77/],
    ['type_text', { text: 'hello world' }, /Type text into an app: “hello world”/],
    ['hotkey', { keys: ['ctrl', 's'] }, /Press the keyboard shortcut ctrl\+s/],
    ['launch_app', { app: 'Notepad' }, /Open the app Notepad/],
    ['launch_app', { name: 'Calculator' }, /Open the app Calculator/],
    ['launch_app', { launch_path: 'C:\\Tools\\demo.exe' }, /Open the app C:\\Tools\\demo\.exe/],
    ['kill_app', { pid: 1234 }, /Close the app \(PID 1234\)/],
    ['run_steps', { steps: [{ tool: 'click' }, { tool: 'type_text' }] }, /Run 2 desktop actions: click, type_text/],
    ['run_script', { script: 'return 1;' }, /Run a desktop automation script/],
    ['clipboard_write', { text: 'abc' }, /Replace the system clipboard/],
  ];
  for (const [action, args, re] of cases) {
    const tool = `${COMPUTER_USE_SERVER}${action}`;
    const decision = manualDecision({ name: tool, arguments: args });
    assert.equal(decision?.kind, 'ask', `Manual must ask for ${action}`);
    assert.match(decision.reason, re);
    assert.equal(planDecision({ name: tool, arguments: args })?.kind, 'deny', `Plan must deny ${action}`);
    assert.equal(unattendedDecision({ name: tool, arguments: args })?.kind, 'deny', `Unattended must deny ${action}`);
  }

  assert.equal(computerUseManualDecision('get_window_state', {}), null);
});

test('computerUseSelfGuardDecision blocks Strata Desktop and active engine PIDs across direct calls, run_steps, and run_script', () => {
  const opts = { hostPid: 1111, parentPid: 2222, protectedPids: [3333], enginePids: [4444] };

  // Direct PID matches.
  for (const pid of [1111, 2222, 3333, 4444]) {
    assert.equal(computerUseSelfGuardDecision({ name: `${COMPUTER_USE_SERVER}kill_app`, arguments: { pid } }, opts)?.kind, 'deny');
    assert.equal(computerUseSelfGuardDecision({ name: `${COMPUTER_USE_SERVER}click`, arguments: { target_pid: pid, x: 5, y: 5 } }, opts)?.kind, 'deny');
  }

  // Direct name matches.
  assert.equal(computerUseSelfGuardDecision({ name: `${COMPUTER_USE_SERVER}click`, arguments: { window_title: 'Strata Desktop' } }, opts)?.kind, 'deny');
  assert.equal(computerUseSelfGuardDecision({ name: `${COMPUTER_USE_SERVER}type_text`, arguments: { app: 'strata-glimmer.exe', text: 'x' } }, opts)?.kind, 'deny');
  assert.equal(computerUseSelfGuardDecision({ name: `${COMPUTER_USE_SERVER}kill_app`, arguments: { process_name: 'strata-desktop' } }, opts)?.kind, 'deny');
  assert.equal(computerUseSelfGuardDecision({ name: `${COMPUTER_USE_SERVER}launch_app`, arguments: { launch_path: 'D:\\Strata\\strata-desktop.exe' } }, opts)?.kind, 'deny');
  assert.equal(computerUseSelfGuardDecision({ name: `${COMPUTER_USE_SERVER}launch_app`, arguments: { aumid: 'strata-desktop' } }, opts)?.kind, 'deny');

  // Nested run_steps match.
  const nestedHit = computerUseSelfGuardDecision({
    name: `${COMPUTER_USE_SERVER}run_steps`,
    arguments: {
      steps: [
        { tool: 'click', args: { pid: 9999, x: 1, y: 1 } },
        { tool: 'type_text', args: { pid: 4444, text: 'oops' } },
      ],
    },
  }, opts);
  assert.equal(nestedHit?.kind, 'deny');
  assert.match(nestedHit.reason, /PID 4444/);

  // run_script matches on protected PID and on protected engine/app name with mutating call.
  assert.equal(computerUseSelfGuardDecision({
    name: `${COMPUTER_USE_SERVER}run_script`,
    arguments: { script: 'await cua.kill_app({ pid: 2222 });' },
  }, opts)?.kind, 'deny');
  assert.equal(computerUseSelfGuardDecision({
    name: `${COMPUTER_USE_SERVER}run_script`,
    arguments: { script: 'await cua.click({ app: "Strata Desktop", x: 10, y: 10 });' },
  }, opts)?.kind, 'deny');
  assert.equal(computerUseSelfGuardDecision({
    name: `${COMPUTER_USE_SERVER}run_script`,
    arguments: { script: 'await cua.kill_app({ app: "strata-glimmer" });' },
  }, opts)?.kind, 'deny');

  // Safe targets & read-only tools pass.
  assert.equal(computerUseSelfGuardDecision({ name: `${COMPUTER_USE_SERVER}get_window_state`, arguments: { pid: 2222 } }, opts), null);
  assert.equal(computerUseSelfGuardDecision({ name: `${COMPUTER_USE_SERVER}click`, arguments: { pid: 9999, app: 'Calculator', x: 10, y: 20 } }, opts), null);
  assert.equal(computerUseSelfGuard({ name: `${COMPUTER_USE_SERVER}run_script` }, { script: 'const w = await cua.list_windows(); return w;' }, opts).blocked, false);
});

test('askFor returns plain-English desktop approval card descriptors for Cua Driver tools', () => {
  assert.deepEqual(
    askFor(`${COMPUTER_USE_SERVER}launch_app`, { name: 'calc.exe' }),
    { id: 'desktop-open-app', params: ['calc.exe'], why: 'desktop-action-why' },
  );
  assert.deepEqual(
    askFor(`${COMPUTER_USE_SERVER}launch_app`, { launch_path: 'C:\\Tools\\demo.exe' }),
    { id: 'desktop-open-app', params: ['demo.exe'], why: 'desktop-action-why', detail: 'C:\\Tools\\demo.exe' },
  );
  assert.deepEqual(
    askFor(`${COMPUTER_USE_SERVER}click`, { element_token: 's1:4' }),
    { id: 'desktop-click', params: ['Click'], why: 'desktop-action-why', detail: 'element s1:4' },
  );
  assert.deepEqual(
    askFor(`${COMPUTER_USE_SERVER}hover`, { x: 50, y: 60 }),
    { id: 'desktop-click', params: ['Hover'], why: 'desktop-action-why', detail: '(50, 60)' },
  );
  assert.deepEqual(
    askFor(`${COMPUTER_USE_SERVER}type_text`, { text: 'hello world' }),
    { id: 'desktop-type', params: [], why: 'desktop-action-why', detail: 'hello world' },
  );
  assert.deepEqual(
    askFor(`${COMPUTER_USE_SERVER}hotkey`, { keys: ['ctrl', 's'] }),
    { id: 'desktop-keys', params: ['ctrl+s'], why: 'desktop-action-why' },
  );
  assert.deepEqual(
    askFor(`${COMPUTER_USE_SERVER}kill_app`, { pid: 4321 }),
    { id: 'desktop-close-app', params: ['PID 4321'], why: 'desktop-close-why' },
  );
  assert.deepEqual(
    askFor(`${COMPUTER_USE_SERVER}run_steps`, { steps: [{ tool: 'click' }, { tool: 'type_text' }] }),
    { id: 'desktop-steps', params: [2], why: 'run-steps-why', detail: 'click, type_text' },
  );
  assert.deepEqual(
    askFor(`${COMPUTER_USE_SERVER}clipboard_read`, {}),
    { id: 'desktop-read-clipboard', params: [], why: 'desktop-clipboard-read-why' },
  );
});
