import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { createTaskService, nextRun, validateTask } from '../server/tasks.mjs';
import { createCognitiveMemoryStore } from '../server/cognitive-memory.mjs';
import { estimateModelSpeed } from '../server/speed-estimate.mjs';
import { selfTerminationDecision } from '../server/agent/plugins/strata-gate.mjs';
import { listSnapshots, restoreSnapshot, snapshotFile } from '../server/agent/snapshot-undo.mjs';
import { discoverAdapters, inspectSm120AbbaStatus, resolveAdapterLaunchFlags } from '../server/adapter-prefs.mjs';
import { createChatVault } from '../server/chat-vault.mjs';
import { createAcceptanceTracker, shouldRunIdleCycle, validatePersonalizeConfig } from '../server/drafter-personalize.mjs';

test('E2E P1: multi-bot chain hands off context, schedules monthly day 15, and writes cognitive memory SQLite', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-e2e-p1-'));
  const mem = createCognitiveMemoryStore({ dataDir: dir });
  try {
    const after = Date.parse('2026-12-10T10:00:00Z');
    const validatedMonthly = validateTask({
      title: 'Monthly Audit',
      prompt: 'Audit repo.',
      frequency: 'monthly',
      monthDay: 15,
      at: '09:00',
      timeZone: 'UTC',
      enabled: true,
    });
    assert.equal(nextRun(validatedMonthly, after), '2026-12-15T09:00:00.000Z');

    let disk = [];
    const prompts = [];
    const service = createTaskService({
      read: () => disk,
      write: next => { disk = next; },
      onRecordMemory: task => {
        mem.remember({
          title: `Task summary: ${task.title}`,
          content: `[Task: ${task.title}] ${task.lastLine || task.output}`,
          kind: 'convention',
          tags: ['task-cycle'],
          workspacePath: dir,
          source: 'approved-tool',
        });
      },
      run: async task => {
        prompts.push(task.prompt);
        return {
          text: task.title === 'Stage A' ? 'Found 2 regressions.' : 'Published final report.',
          files: task.title === 'Stage A' ? [{ name: 'diff.txt', path: join(dir, 'diff.txt') }] : [],
        };
      },
    });

    const b = service.put({ title: 'Stage B', prompt: 'Publish.', frequency: 'daily', at: '09:00', timeZone: 'UTC' });
    const a = service.put({
      title: 'Stage A', prompt: 'Triage.', frequency: 'monthly', monthDay: 15, at: '09:00', timeZone: 'UTC',
      nextTaskId: b.id, handoffKeys: ['lastLine', 'files', 'memory'], catchUpMissed: true, alertMode: 'os',
    });

    await service.execute(a.id, { awaitChain: true });
    assert.equal(prompts.length, 2);
    assert.match(prompts[1], /\[Previous task handoff: Stage A\]/);
    assert.match(prompts[1], /Found 2 regressions\./);
    assert.match(prompts[1], /diff\.txt/);

    const savedMemories = mem.list({ workspacePath: dir, limit: 10 });
    assert.ok(savedMemories.some(m => String(m.content).includes('[Task: Stage A] Found 2 regressions.')));
  } finally {
    mem.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test('E2E P2: realistic RTX 5080 speed estimates across Qwen3.8, Qwen4, Glimmer, NemoChonk, and SSD spill', () => {
  const hw = {
    memory: { totalGb: 62 },
    accelerator: { backend: 'cuda', label: 'CUDA', usableVramGb: 16, unified: false },
    gpus: [{ name: 'NVIDIA GeForce RTX 5080', vramGb: 16, unified: false, backend: 'cuda' }],
  };
  const qwen38 = estimateModelSpeed({ id: 'qwen-iq3_s', sourceFamily: 'qwen', model: 'IQ3_S', experts_gb: 50, fit_gb: 54.8 }, hw, { drafter: 'mtp' });
  const qwen4 = estimateModelSpeed({ id: 'qwen4-35b-a3b', label: 'Qwen4-35B-A3B', quant: 'Q2_K_XL', diskGb: 12 }, hw, { drafter: 'dflash2' });
  const glimmer = estimateModelSpeed({ id: 'glimmer', label: 'Muse-Glimmer-1.5-30B', quant: 'IQ2_XS', glimmer: { dflash: true }, diskGb: 11 }, hw);
  const nemo = estimateModelSpeed({ id: 'nemochonk', label: 'NemoChonk-Nano-95B-A7B', quant: 'IQ2_XXS', diskGb: 28 }, hw, { drafter: 'mtp' });
  const huge = estimateModelSpeed({ id: 'giant', label: 'Giant-200B-A20B', quant: 'Q8_0', diskGb: 140 }, hw);

  assert.ok(qwen38.chatTokS >= 40, `qwen38=${qwen38.chatTokS}`);
  assert.equal(qwen4.bottleneck, 'vram');
  assert.ok(qwen4.codingTokS > qwen38.chatTokS);
  assert.ok(glimmer.chatTokS > 10);
  assert.equal(nemo.bottleneck, 'pcie');
  assert.equal(huge.bottleneck, 'ssd');
});

test('E2E P3: self-guard denies live host PID and Strata exe; snapshot undo restores and reverses cleanly', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-e2e-p3-'));
  const snapRoot = join(dir, 'snaps');
  const file = join(dir, 'work.txt');
  try {
    assert.equal(selfTerminationDecision({ name: 'pwsh', arguments: { command: `Stop-Process -Id ${process.pid}` } }, { hostPid: process.pid })?.kind, 'deny');
    assert.equal(selfTerminationDecision({ name: 'pwsh', arguments: { command: 'taskkill /IM strata-desktop.exe /F' } })?.kind, 'deny');
    assert.equal(selfTerminationDecision({ name: 'pwsh', arguments: { command: 'taskkill /IM notepad.exe' } }), null);

    writeFileSync(file, 'original bytes', 'utf8');
    const s = snapshotFile(file, { root: snapRoot, reason: 'write' });
    assert.ok(s);
    writeFileSync(file, 'overwritten bytes', 'utf8');
    assert.equal(listSnapshots({ root: snapRoot, filePath: file }).length, 1);

    const restored = restoreSnapshot(s.id, { root: snapRoot });
    assert.equal(readFileSync(file, 'utf8'), 'original bytes');
    assert.ok(restored.backupId);

    restoreSnapshot(restored.backupId, { root: snapRoot });
    assert.equal(readFileSync(file, 'utf8'), 'overwritten bytes');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('E2E P4: discovers safetensors, gates flags to glimmer high/xhigh, and leaves profiles untouched', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-e2e-p4-'));
  const adDir = join(dir, 'adapters');
  const instDir = join(dir, 'install');
  try {
    mkdirSync(adDir, { recursive: true });
    mkdirSync(instDir, { recursive: true });
    const adFile = join(adDir, 'thinkingless.safetensors');
    writeFileSync(adFile, 'stub');
    const profileFile = join(instDir, 'qwen4-test.json');
    const rawProfile = JSON.stringify({ env: { STRATA_SM120_QWEN4_OPS: '0' } });
    writeFileSync(profileFile, rawProfile, 'utf8');
    const mtimeBefore = statSync(profileFile).mtimeMs;

    const found = discoverAdapters([adDir]);
    assert.equal(found.length, 1);
    const prefs = { enabled: true, adapterPath: found[0].path, scale: 1.0, effortGate: 'high-xhigh' };
    assert.equal(resolveAdapterLaunchFlags(prefs, { family: 'glimmer', effort: 'high' }).length, 4);
    assert.equal(resolveAdapterLaunchFlags(prefs, { family: 'glimmer', effort: 'low' }).length, 0);
    assert.equal(resolveAdapterLaunchFlags(prefs, { family: 'qwen4', effort: 'high' }).length, 0);

    const status = inspectSm120AbbaStatus(instDir, { gpus: [{ name: 'NVIDIA GeForce RTX 5080' }] });
    assert.equal(status.isSm120, true);
    assert.equal(status.profiles[0].sm120Qwen4Ops, '0');
    assert.equal(readFileSync(profileFile, 'utf8'), rawProfile);
    assert.equal(statSync(profileFile).mtimeMs, mtimeBefore);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('E2E P5: vault encrypts on disk, denies locked reads with 423, rekeys cleanly, and leaves regular chats intact', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-e2e-p5-'));
  const regularFile = join(dir, 'chats', 'normal.json');
  try {
    mkdirSync(join(dir, 'chats'), { recursive: true });
    writeFileSync(regularFile, '{"text":"regular"}', 'utf8');

    const vault = createChatVault({ dataDir: dir });
    vault.enable('4242', { autoLockMin: 15, maxFailedAttempts: 0 });
    vault.savePrivateChat('smoke-1', { text: 'classified note 12345' });
    const raw = readFileSync(join(dir, 'chats', 'vault', 'smoke-1.vault.json'), 'utf8');
    assert.doesNotMatch(raw, /classified note 12345/);

    vault.lock();
    assert.throws(() => vault.loadPrivateChat('smoke-1'), err => err.status === 423);
    assert.equal(vault.unlock('4242').ok, true);
    assert.equal(vault.changePin('4242', '5656').reencryptedCount, 1);

    vault.lock();
    assert.equal(vault.unlock('4242').ok, false);
    assert.equal(vault.unlock('5656').ok, true);
    assert.deepEqual(vault.loadPrivateChat('smoke-1'), { text: 'classified note 12345' });
    assert.equal(vault.disable('5656').ok, true);
    assert.equal(readFileSync(regularFile, 'utf8'), '{"text":"regular"}');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('E2E P6: idle personalization scheduler gates cleanly and tracker flags >4 pp acceptance drift', () => {
  const cfg = validatePersonalizeConfig({ enabled: true, dutyCycle: 0.4, minIdleMinutes: 10 });
  assert.equal(shouldRunIdleCycle(cfg, { idleMs: 12 * 60_000, activeInference: false, onBattery: false }).reason, 'awaiting-logit-kl-trainer');
  const tracker = createAcceptanceTracker();
  for (let i = 0; i < 5; i++) tracker.record({ modelId: 'glimmer', acceptRate: 0.45 });
  for (let i = 0; i < 5; i++) tracker.record({ modelId: 'glimmer', acceptRate: 0.39 });
  const sum = tracker.summary('glimmer');
  assert.equal(sum.driftAlert, true);
  assert.equal(sum.deltaPp, -6);
});
