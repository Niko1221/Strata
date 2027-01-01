import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { apply, isTrustedEditTarget, isWithinRealFolder, MANUAL_PRESET, PLAN_PRESET } from '../server/agent/plugins/strata-gate.mjs';
import { blockedForms } from '../server/agent/blocked-folders.mjs';
import { createAgentTools } from '../server/agent/tools-settings.mjs';

function makeGate(opts = {}) {
  let preExec = null;
  const listeners = new Map();
  let guardFn = null;
  const sessions = new Map();
  const ctx = {
    on(event, fn) {
      if (event === 'tools/pre-execute') preExec = fn;
      else (listeners.get(event) ?? listeners.set(event, []).get(event)).push(fn);
    },
    inject() {},
    sessions,
    permissionPresets: { current: opts.current ?? (() => MANUAL_PRESET) },
    approval: { overrideOf: () => 'ask', request: async () => 'allowed-once' },
    workingDirectory: { get: s => s.header?.cwd },
    tools: { guard(fn) { guardFn = fn; }, get: () => null },
  };
  apply(ctx, opts);
  const emitEvent = (session, event) => {
    for (const fn of listeners.get('session/event') ?? []) fn(session, event);
  };
  return { preExec, guardFn, sessions, emitEvent };
}

const allow = async () => ({ kind: 'allow' });

test('G-21 (#7541): trusted folder allows file writes/edits only, blocks .. escape & nested blocked folder, and STILL asks for shell commands', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-g21-'));
  try {
    const trusted = join(root, 'trusted');
    const nestedBlocked = join(trusted, 'secret');
    const outside = join(root, 'outside');
    mkdirSync(nestedBlocked, { recursive: true });
    mkdirSync(outside, { recursive: true });
    const insideFile = join(trusted, 'app.js');
    const outsideFile = join(outside, 'leak.js');
    const secretFile = join(nestedBlocked, 'key.txt');
    writeFileSync(insideFile, 'console.log(1);\n');
    writeFileSync(outsideFile, 'outside\n');
    writeFileSync(secretFile, 'top-secret\n');

    const trustedEntries = blockedForms([trusted]);
    const blockedEntries = blockedForms([nestedBlocked]);
    const session = { id: 'sess-1', header: { origin: 'user', cwd: trusted } };

    const { preExec } = makeGate({ trusted: trustedEntries, blocked: blockedEntries });

    // 1. Write & edit inside trusted folder succeed without asking.
    const editRes = await preExec({ name: 'edit', agent: { session }, arguments: { file_path: insideFile } }, allow);
    assert.equal(editRes.kind, 'allow');
    const writeNewRes = await preExec({ name: 'write', agent: { session }, arguments: { file_path: join(trusted, 'new-file.txt') } }, allow);
    assert.equal(writeNewRes.kind, 'allow');

    // 2. Windows case variation on trusted path still matches cleanly.
    if (process.platform === 'win32') {
      const toggled = insideFile[0].toLowerCase() + insideFile.slice(1);
      assert.equal(isTrustedEditTarget({ name: 'edit', arguments: { file_path: toggled } }, trustedEntries, trusted, blockedEntries), true);
    }

    // 3. `..` path traversal escaping the trusted folder MUST NOT be trusted.
    assert.equal(isTrustedEditTarget({ name: 'edit', arguments: { file_path: join(trusted, '..', 'outside', 'leak.js') } }, trustedEntries, trusted, blockedEntries), false);

    // 4. Nested blocked folder inside trusted folder: BLOCKED ALWAYS WINS!
    assert.equal(isTrustedEditTarget({ name: 'write', arguments: { file_path: secretFile } }, trustedEntries, trusted, blockedEntries), false);
    const blockedRes = await preExec({ name: 'write', agent: { session }, arguments: { file_path: secretFile } }, allow);
    assert.equal(blockedRes.kind, 'deny');

    // 5. Shell commands (pwsh / bash) and connected MCP tools STILL ask even inside a trusted folder!
    const shRes = await preExec({ name: 'pwsh', agent: { session }, arguments: { command: 'rm -rf something' } }, allow);
    assert.equal(shRes.kind, 'ask');
    const bashRes = await preExec({ name: 'bash', agent: { session }, arguments: { command: 'rm -f app.js' } }, allow);
    assert.equal(bashRes.kind, 'ask');
    const mcpRes = await preExec({ name: 'mcp__custom-demo__deploy', agent: { session }, arguments: {} }, allow);
    assert.equal(mcpRes.kind, 'ask');

    // 6. Outbound symlink inside trusted folder pointing outside MUST NOT be trusted.
    const linkPath = join(trusted, 'escape-link.js');
    let symlinkCreated = false;
    try {
      symlinkSync(outsideFile, linkPath);
      symlinkCreated = true;
    } catch { /* Windows without Developer Mode may refuse symlinks */ }
    if (symlinkCreated) {
      assert.equal(isWithinRealFolder(trusted, linkPath, trusted), false);
      assert.equal(isTrustedEditTarget({ name: 'edit', arguments: { file_path: linkPath } }, trustedEntries, trusted, blockedEntries), false);
    }
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('G-21 (#9656): Allow edits in this chat applies to chat folder & helpers, still asks for shell, revokes on Plan mode, and clears on restart', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-g21-chat-'));
  try {
    const work = join(root, 'workspace');
    mkdirSync(work, { recursive: true });
    const f1 = join(work, 'index.ts');
    writeFileSync(f1, 'export const a = 1;\n');
    const grantsFile = join(root, 'chat-grants.json');
    writeFileSync(grantsFile, JSON.stringify({ grants: {} }));

    const owner = { id: 'sess-owner', header: { origin: 'user', cwd: work } };
    const helper = { id: 'sess-helper', header: { origin: 'subagent', parentSession: 'sess-owner', cwd: work } };
    const { preExec, sessions, emitEvent } = makeGate({ chatGrants: grantsFile });
    sessions.set('sess-owner', owner);
    sessions.set('sess-helper', helper);

    // Before grant: Manual mode asks for edit.
    const before = await preExec({ name: 'edit', agent: { session: owner }, arguments: { file_path: f1 } }, allow);
    assert.equal(before.kind, 'ask');

    // Grant "Allow edits in this chat" for owner session.
    writeFileSync(grantsFile, JSON.stringify({ grants: { 'sess-owner': Date.now() } }));

    // Owner AND direct helper can edit inside chat folder without asking.
    const ownerAfter = await preExec({ name: 'edit', agent: { session: owner }, arguments: { file_path: f1 } }, allow);
    assert.equal(ownerAfter.kind, 'allow');
    const helperAfter = await preExec({ name: 'write', agent: { session: helper }, arguments: { file_path: join(work, 'helper.ts') } }, allow);
    assert.equal(helperAfter.kind, 'allow');

    // Shell commands STILL ask even when edits are allowed in this chat!
    const shellAfter = await preExec({ name: 'pwsh', agent: { session: owner }, arguments: { command: 'npm test && rm -f x' } }, allow);
    assert.equal(shellAfter.kind, 'ask');

    // Switching to Plan revokes the chat grant immediately.
    emitEvent(owner, { type: 'permission/preset', data: { preset: PLAN_PRESET } });
    const afterPlanRevoke = await preExec({ name: 'edit', agent: { session: owner }, arguments: { file_path: f1 } }, allow);
    assert.equal(afterPlanRevoke.kind, 'ask');

    // Restart simulation: clearing grantsFile removes chat grant completely.
    writeFileSync(grantsFile, JSON.stringify({ grants: {} }));
    const afterRestart = await preExec({ name: 'edit', agent: { session: owner }, arguments: { file_path: f1 } }, allow);
    assert.equal(afterRestart.kind, 'ask');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('G-21 (#7541): tools-settings persists trustedFolders, validates paths, and exports trusted forms', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-tools-trusted-'));
  try {
    let saved = {};
    const tools = createAgentTools({
      read: () => saved,
      write: v => { saved = structuredClone(v); },
      dataDir: dir,
      platform: 'win32',
    });
    assert.deepEqual(tools.view().trustedFolders, []);
    assert.throws(() => tools.update({ trustedFolders: { add: 'relative/path' } }));
    const after = tools.update({ trustedFolders: { add: 'D:\\Projects\\Demo' } });
    assert.deepEqual(after.trustedFolders, ['D:\\Projects\\Demo']);
    assert.equal(tools.profileView().trustedFolders.length, 1);
    assert.equal(tools.profileView().trustedFolders[0].shown, 'D:\\Projects\\Demo');
    const removed = tools.update({ trustedFolders: { remove: 'D:\\Projects\\Demo' } });
    assert.deepEqual(removed.trustedFolders, []);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
