// The command list asked the old engine, which no longer exists: "Unload model" said that no model is loaded beside a loaded one,
// and "Restart engine" (Ctrl+Shift+R) could only fail.
import assert from 'node:assert/strict';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const { outputFiles } = await build({
  stdin: { resolveDir: import.meta.dirname, contents: `
    export { getCommands, handleAppShortcut, runCommand } from '../src/lib/commands';
    export { getState } from '../src/lib/store';
    export { applyNativeEvent } from '../src/lib/native';
  ` },
  bundle: true, write: false, format: 'esm', platform: 'node',
  alias: { react: fileURLToPath(new URL('./helpers/react-stub.mjs', import.meta.url)) },
});
const data = new Map(), storage = { getItem: k => data.get(k) ?? null, setItem: (k, v) => data.set(k, v), removeItem: k => data.delete(k) };
let sent = [], answer = () => Response.json({});
for (const [key, value] of Object.entries({
  window: { location: { hash: '#/chat' }, history: { replaceState() {} } }, localStorage: storage, sessionStorage: storage,
  document: { documentElement: { dataset: {} }, hasFocus: () => true },
  fetch: async (url, { method }) => { if (method === 'POST') sent.push(url); return answer(url, method); },
})) Object.defineProperty(globalThis, key, { configurable: true, writable: true, value });
const ui = await import('data:text/javascript;base64,' + Buffer.from(outputFiles[0].text).toString('base64'));

const native = (...instances) => ({ available: true, jobs: [], instances, defaultId: instances[0]?.id ?? null });
const model = { id: 'one', model: 'fixture', label: 'Fixture 8B', status: 'ready', phase: 'idle', loadedAt: 'now', gpus: [] };
const toasts = () => ui.getState().toasts.map(t => t.title);
function start({ running = 0, instances = [model] } = {}) {
  sent = [];
  Object.assign(ui.getState(), { connection: 'live', serving: { stats: { running, waiting: 0 } }, library: { mode: 'real', variants: [], loaded: null }, busy: {}, toasts: [] });
  ui.applyNativeEvent(native(...instances));
}
const settle = () => new Promise(resolve => setTimeout(resolve, 50));

test('"Unload model" unloads the loaded model of Strata\'s own engine', async () => {
  start();
  answer = (url, method) => Response.json(method === 'POST' ? {} : native());
  ui.runCommand('unload'); ui.runCommand('unload'); await settle();
  assert.deepEqual(sent, ['/api/native/instances/one/unload'], 'one time, also when the keys are pressed twice');
  assert.ok(toasts().includes('Model unloaded'), toasts().join(' | '));
  assert.equal(ui.getState().busy.unload, false);
});

test('it sends nothing while a request runs or no model is loaded, and says a refusal of the host', async () => {
  start({ running: 1 }); ui.runCommand('unload'); await settle();
  assert.deepEqual([sent, toasts()], [[], ['Model change unavailable']]);
  start({ instances: [] }); ui.runCommand('unload'); await settle();
  assert.deepEqual([sent, toasts()], [[], ['No model is loaded.']]);
  start(); answer = () => Response.json({ error: 'Finish or cancel this model’s requests first.' }, { status: 500 });
  ui.runCommand('unload'); await settle();
  assert.deepEqual([sent.length, toasts()], [1, ['Unload failed']]);
});

test('no command is offered that cannot work', () => {
  start();
  assert.equal(ui.getCommands().some(c => c.id === 'restart'), false);
  ui.handleAppShortcut({ key: 'r', ctrlKey: true, shiftKey: true, preventDefault() { assert.fail('Ctrl+Shift+R is not Strata\'s any more'); } });
});
