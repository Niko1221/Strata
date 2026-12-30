/** A chat on an own model, a second own server with a key and an online one, all scripted, on the real Harness (paid-helpers*.test.mjs). */
import { mkdtempSync, mkdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { startScriptedWorker } from './scripted-worker.mjs';
import { createAgentBridge } from '../../server/agent/agent-bridge.mjs';
import { resolveHarness } from '../../server/agent/harness-runtime.mjs';
import { createAgentTools } from '../../server/agent/tools-settings.mjs';

export const skip = !process.env.STRATA_HARNESS_DIR || !resolveHarness({ env: process.env }).ok ? 'STRATA_HARNESS_DIR is not set to a built Harness' : false;
export const PRIVATE = 'PRIVATE-SALARY-LIST-4711';
export const sleep = ms => new Promise(r => setTimeout(r, ms));
export const until = async (fn, ms = 45_000) => { for (const end = Date.now() + ms; Date.now() < end; await sleep(100)) if (fn()) return true; return false; };

export function settings(dir, saved = {}) {
  let state = saved;
  return createAgentTools({ read: () => state, write: s => { state = structuredClone(s); }, dataDir: dir });
}

export async function rig(t, saved, onlineDelay = 5) {
  const local = await startScriptedWorker({ chunkDelayMs: 5, echoChars: 4000 });
  const lm = await startScriptedWorker({ chunkDelayMs: 5, echoChars: 4000, model: 'qwen-own' });
  const online = await startScriptedWorker({ chunkDelayMs: onlineDelay, model: 'cloud-model' });
  const dir = mkdtempSync(join(tmpdir(), 'strata-paid-'));
  const ws = join(dir, 'ws'); mkdirSync(ws);
  const tools = settings(dir, saved), woken = [];
  const bridge = createAgentBridge({
    dataDir: dir, onWake: (chatId, requestId) => woken.push({ chatId, requestId }), env: process.env, startTimeoutMs: 90_000, tools: () => tools.profileView(),
    localInstances: () => [{ id: 'i', label: 'Local Scripted', baseUrl: local.url, modelId: 'scripted-model', context: 32768, slots: 2 }],
    connections: () => [{ id: 'lm', name: 'LM Studio', baseUrl: lm.url, protocol: 'openai-chat', apiKey: 'lm-studio', models: [{ id: 'qwen-own', name: 'Qwen Own', contextMax: 32768 }] },
      { id: 'paid', name: 'Paid Cloud', baseUrl: online.url, protocol: 'openai-chat', apiKey: 'sk-paid-0123456789', models: [{ id: 'cloud-model', name: 'Cloud Large', contextMax: 64000 }, { id: 'cloud-two', name: 'Cloud Two', contextMax: 64000 }] }],
  });
  t.after(async () => { await bridge.close(); await local.close(); await lm.close(); await online.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });
  const turn = async (chatId, tool, args, { mode = 'bypass', choice = { instanceId: 'i' } } = {}) => {
    const frames = [];
    await bridge.runTurn({ chatId, message: `SCRIPT:call ${tool} ${JSON.stringify(args)}`, workspacePath: ws, mode, choice, onFrame: f => {
      frames.push(f);
      if (f.type === 'agent-tool' && f.tool.state === 'proposed') void bridge.approve({ chatId, callId: f.tool.id, approvalKey: f.tool.approvalKey, decision: 'approve' }).catch(() => {});
    } });
    return { frames, text: frames.filter(f => f.type === 'delta').map(f => f.text).join('') };
  };
  /** What the chat's model read as the result of its last tool call. */
  const read = (from = local) => { const q = from.requests.findLast(q => q.lastRole === 'tool'); return JSON.stringify(JSON.parse(q.raw).messages.at(-1).content); };
  /** Every result and notice that the chat's model has read, once each. */
  const heard = re => [...new Set(local.requests.flatMap(q => JSON.parse(q.raw).messages.filter(m => m.role === 'tool' || m.role === 'user').map(m => (typeof m.content === 'string' ? m.content : (m.content ?? []).map(p => p.text ?? '').join('')))))].filter(s => re.test(s));
  return { local, lm, online, tools, bridge, ws, woken, turn, read, heard, leaks: () => online.requests.filter(q => q.raw.includes(PRIVATE)).length };
}
export const NOTE = 'paid-helper', REASON = /Nothing was sent to the online model/;
export const notes = frames => frames.filter(f => f.noteReason === NOTE).map(f => f.values[0]);
