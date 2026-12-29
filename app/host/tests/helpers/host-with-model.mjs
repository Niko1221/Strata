/**
 * Preloaded into a host process (`node --import`): the whole host with one local model "big", without Strata Control, an engine or a GPU.
 * server/index.mjs gets its native control from here: the real one, with a stand-in for Control that serves the model from this process.
 * A message that names HOLD is answered as the server does once it no longer starts its crashing engine (503); any other one runs the engine again.
 */
import http from 'node:http';
import { EventEmitter } from 'node:events';
import { registerHooks } from 'node:module';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import * as real from '../../server/native-control.mjs';

export * from '../../server/native-control.mjs';
registerHooks({ resolve: (name, context, next) => (name === './native-control.mjs' && context.parentURL?.endsWith('/server/index.mjs') ? { url: import.meta.url, shortCircuit: true } : next(name, context)) });

export const REFUSAL = 'The engine stopped 3 times in 10 minutes, so it is not started again for now (restarting does not help when the same fault repeats). The last thing it said: CUDA error: out of memory. A request after 10 minutes tries again; restarting the model from Strata does too.';

/** What the native control asks `strata_mcp` at its start: this computer's hardware, and what else the installer knows (`more`). */
export const statusClientWith = more => () => {
  const client = Object.assign(new EventEmitter(), { stdout: new EventEmitter(), stderr: new EventEmitter(), kill() {} });
  const hardware = { ram_gb: 128, engine_vendor: 'nvidia', gpus: [{ index: 0, vendor: 'nvidia', name: 'RTX 4090', vram_gb: 24, usable: true }] };
  client.stdin = { write(line) {
    const { id, method } = JSON.parse(line);
    if (id == null) return;
    const result = method === 'initialize' ? { protocolVersion: '2024-11-05' } : method === 'tools/list' ? { tools: [{ name: 'strata_status' }] } : { structuredContent: { hardware, ...more } };
    queueMicrotask(() => client.stdout.emit('data', JSON.stringify({ jsonrpc: '2.0', id, result }) + '\n'));
  } };
  return client;
};
export const statusClient = statusClientWith({});

let state = 'idle', server;
function engine(req, res) {
  let body = ''; req.on('data', c => { body += c; });
  req.on('end', () => {
    const answer = (code, value) => res.writeHead(code, { 'content-type': 'application/json' }).end(JSON.stringify(value));
    if (req.url.startsWith('/metrics')) return answer(200, { engine: { max_context: 32768 }, live: { state }, requests: [], totals: { requests: 0 } });
    if (!req.url.endsWith('/chat/completions')) return answer(200, {});
    const held = body.includes('HOLD'); state = held ? 'unloaded' : 'idle';
    return held ? answer(503, { error: { message: REFUSAL, type: 'server_error' } }) : answer(200, { choices: [{ message: { role: 'assistant', content: 'Hello.' } }] });
  });
}

export function createNativeControl(options) {
  const install = process.env.STRATA_INSTALL_DIR, profiles = new Map();
  return real.createNativeControl({ ...options, spawnProcess: statusClient, control: {
    control: { dir: join(install, 'control') }, version: '0.1.45',
    installedModels: async () => ({ install_dir: install, models: [{ id: 'big', name: 'big', source_config: join(install, 'strata-big.json'), component_status: 'present', context_tokens: 32768, backend: 'cuda' }] }),
    engine: async () => ({ usable: true, backend: 'cuda', components_dir: join(install, 'c'), previous: null, engine: { version: '0.1.45', platform: 'windows-x86_64', backend: 'cuda', exe: 'e', root: 'r' } }),
    async saveProfile(profile, path) { profiles.set(profile, JSON.parse(readFileSync(path, 'utf8'))); return {}; },
    async start(profile) { server = http.createServer(engine); await new Promise(r => server.listen(profiles.get(profile).port, '127.0.0.1', r)); return { ok: true, state: 'ready' }; },
    async stop() { server?.closeAllConnections(); server?.close(); server = null; return { ok: true }; },
    status: async () => ({ ok: true, state: 'ready' }),
  } });
}
