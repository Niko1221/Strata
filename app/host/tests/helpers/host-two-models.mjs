/**
 * The whole host with local models that are loaded already, without an engine: started in place of server/index.mjs (lab({ host })). STRATA_TEST_MODELS =
 * [{ id, port, apiModelId }]: each one is a model server of the test. The first one is chosen; POST /api/native/instances/<id>/default chooses another one.
 */
import { registerHooks } from 'node:module';
import * as real from '../../server/native-control.mjs';

export * from '../../server/native-control.mjs';
registerHooks({ resolve: (name, context, next) => (name === './native-control.mjs' && context.parentURL?.endsWith('/server/index.mjs') ? { url: import.meta.url, shortCircuit: true } : next(name, context)) });

export function createNativeControl(options) {
  const control = real.createNativeControl(options), models = JSON.parse(process.env.STRATA_TEST_MODELS).map(m => ({ label: m.id, model: m.id, status: 'ready', phase: 'idle', context: 32768, parallel: 2, gpus: [0], aliases: [], key: 'k', ...m })); let chosen = models[0].id;
  const one = (id = chosen) => { const m = models.find(m => m.id === id); if (!m) throw new Error('This model is no longer loaded.'); return m; };
  return { ...control, readyInstances: () => models, resolveInstance: id => one(id ?? undefined), defaultInstanceId: () => chosen, hasLive: () => true, state: () => ({ ...control.state(), instances: models, defaultId: chosen }), setDefault: id => { chosen = one(id).id; return {}; } };
}
// Not awaited: the host imports this file.
import('../../server/index.mjs').catch(e => { console.error(e); process.exit(1); });
