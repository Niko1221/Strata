import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { existsSync, mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';

function fixture(t) {
  const root = mkdtempSync(join(tmpdir(), 'strata-update-7633-'));
  const dataDir = join(root, '更新');
  mkdirSync(dataDir);
  const bridge = createAgentBridge({ dataDir, localInstances: () => [], connections: () => [] });
  t.after(async () => {
    try { await bridge.close(); } finally { await rm(root, { recursive: true, force: true }); }
  });
  return { bridge, dataDir };
}

test('update preparation clears a dead Harness PID record in a non-ASCII path', async t => {
  const { bridge, dataDir } = fixture(t);
  const child = spawn(process.execPath, ['-e', ''], { stdio: 'ignore' });
  const [code] = await once(child, 'exit');
  assert.equal(code, 0);

  const agentDir = join(dataDir, 'agent');
  mkdirSync(agentDir, { recursive: true });
  const pidFile = join(agentDir, 'harness.pid');
  writeFileSync(pidFile, JSON.stringify({ pid: child.pid }));

  const report = await bridge.prepareForUpdate();
  assert.ok(existsSync(report.checkpoint));
  assert.equal(existsSync(pidFile), false);
});

test('resuming work clears the pause marker in a non-ASCII path and keeps the checkpoint', async t => {
  const { bridge } = fixture(t);
  const report = await bridge.prepareForUpdate();
  const pauseMarker = join(dirname(report.checkpoint), 'paused');
  assert.ok(existsSync(pauseMarker));

  assert.deepEqual(await bridge.resumeAfterUpdate(), { resumed: true });
  assert.equal(existsSync(pauseMarker), false);
  assert.ok(existsSync(report.checkpoint));
  assert.equal(bridge.status().paused, false);
});
