/** The real Harness with a scripted model in a folder of its own, for the tests of what a turn lists as its results. */
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { startScriptedWorker } from './scripted-worker.mjs';
import { createAgentBridge } from '../../server/agent/agent-bridge.mjs';
import { resolveHarness } from '../../server/agent/harness-runtime.mjs';

export const skip = !process.env.STRATA_HARNESS_DIR || !resolveHarness({ env: process.env }).ok ? 'STRATA_HARNESS_DIR is not set to a built Harness' : false;
export const wait = ms => new Promise(r => setTimeout(r, ms));
export const until = async (fn, ms = 40_000) => { for (const end = Date.now() + ms; Date.now() < end; await wait(50)) if (fn()) return; assert.fail('waited too long'); };
export const shell = process.platform === 'win32' ? 'pwsh' : 'bash';
/** A background command that writes a file when the test makes `../go`. */
export const onGo = (file, first = '', go = 'go', last = '') => ({ command: node(`const fs=require('fs');${first}const i=setInterval(()=>{if(fs.existsSync('../${go}')){clearInterval(i);${last}fs.writeFileSync('${file}','ok')}},100)`), description: 'Build', run_in_background: true });
export const call = args => `SCRIPT:call ${shell} ${JSON.stringify(args)}`;
export const made = frames => frames.filter(f => f.type === 'deliverable').map(f => `${f.status} ${f.path}`).sort();
export const node = code => `${process.platform === 'win32' ? '& ' : ''}'${process.execPath}' -e "${code}"`;

export async function rig(t, options = {}, worked = {}, context = 32768) {
  const worker = await startScriptedWorker(worked), dir = mkdtempSync(join(tmpdir(), 'strata-results-')), ws = join(dir, 'ws'), wakes = [];
  mkdirSync(ws);
  const bridge = createAgentBridge({ dataDir: join(dir, 'data'), localInstances: () => [{ id: 'i', label: 'S', baseUrl: worker.url, modelId: 'scripted-model', context, slots: 2 }], connections: () => [], env: process.env, startTimeoutMs: 90_000, onWake: (_, id) => wakes.push(id), ...options });
  t.after(async () => { await bridge.close(); await worker.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 20, retryDelay: 200 }); });
  const send = async (chatId, message, onFrame = () => {}, { mode = 'bypass', folder = ws } = {}) => { const frames = []; await bridge.runTurn({ chatId, message, workspacePath: folder, mode, onFrame: f => { frames.push(f); onFrame(f); } }); return frames; };
  /** A long answer that is stopped as soon as `when` holds. `first` runs at its first word. */
  const slow = async (chatId, when, first = () => {}) => {
    let began = null, stopped = null; const go = async () => { await first(); await until(when); await bridge.stop(chatId); };
    const frames = await send(chatId, 'SCRIPT:slow 4000', f => { if (f.type === 'delta') began ??= stopped = go(); }); await stopped; return frames;
  };
  const chat = id => bridge._debug().chats.get(id), put = (name, text = 'x') => writeFileSync(join(ws, name), text), go = (name = 'go') => writeFileSync(join(dir, name), '');
  return { bridge, dir, ws, wakes, send, slow, chat, put, go, running: id => chat(id).turn.jobs.size, idleJobs: id => chat(id).running?.jobs.length, drop: name => rmSync(join(ws, name)) };
}
