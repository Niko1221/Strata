/**
 * #7633: "Update Strata" failed with "The Harness process has no confirmed exit." whenever `agent/harness.pid` was left by a Harness that is already
 * gone (a crash, a reboot, a host closed with its window). The update guard took the file for a running process, and only a chat that started a
 * Harness again (startRuntime → stopStaleAgent) cleared it, so restarting the app alone did not help. No Harness is needed here: the bridge never
 * starts one.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { spawn } from 'node:child_process';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';

function bridgeWithRecord(t, pid) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-7633-'));
  t.after(() => { try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });
  mkdirSync(join(dir, 'agent'), { recursive: true });
  const pidFile = join(dir, 'agent', 'harness.pid');
  writeFileSync(pidFile, JSON.stringify({ pid, at: new Date().toISOString() }));
  const bridge = createAgentBridge({ dataDir: dir, localInstances: () => [], connections: () => [], env: process.env });
  t.after(() => bridge.close());
  return { bridge, pidFile };
}

async function exitedPid() {
  const child = spawn(process.execPath, ['-e', ''], { stdio: 'ignore' });
  await new Promise(resolve => child.once('exit', resolve));
  return child.pid;
}

test('a PID record whose process is gone does not block the update, and the record is removed (#7633)', async t => {
  const { bridge, pidFile } = bridgeWithRecord(t, await exitedPid());
  const report = await bridge.prepareForUpdate();
  assert.ok(existsSync(report.checkpoint), 'the preparation saved its checkpoint');
  assert.equal(existsSync(pidFile), false, 'the stale record is gone');
});

test('a record that points at an unrelated live process does not block the update, and that process is left alone (#7633)', async t => {
  const bystander = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 60000)'], { stdio: 'ignore' });
  t.after(() => bystander.kill());
  const { bridge, pidFile } = bridgeWithRecord(t, bystander.pid);
  await bridge.prepareForUpdate();
  assert.equal(existsSync(pidFile), false);
  await new Promise(resolve => setTimeout(resolve, 300));
  assert.equal(bystander.exitCode, null, 'an unrelated process is never stopped');
});
