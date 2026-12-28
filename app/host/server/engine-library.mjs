import { createHash, randomUUID } from 'node:crypto';
import { plainEngineError } from './update-messages.mjs';

/**
 * Settings > Engine: the engines installed on this computer, switched and deleted through Control (`strata components engines | use | remove`),
 * the same code the Terminal runs. This module only asks, and turns Control's answer into plain words; it never touches an engine folder itself.
 * Nothing here downloads: a switch uses what is installed.
 */

const FAMILIES = ['qwen'];
/** The engine of a Qwen4 model shape (strata_control/engine_library.py SHAPE_PREFIX, shape_engine.SHAPE_RE). */
const SHAPE_FAMILY = /^shape:[a-z][a-z0-9_]{1,21}[a-z0-9]$/;

/** { status, body } for GET /api/engines. Without Control (a source checkout) the list is not available and the page says so. */
export async function listEngines(control) {
  if (typeof control?.engines !== 'function') return { status: 200, body: { available: false, families: [], total_bytes: 0 } };
  try {
    const listing = await control.engines();
    return { status: 200, body: { available: true, policy_version: listing.policy_version, comparison: listing.comparison === true, reservations: listing.reservations === true, families: structuredClone(listing.families ?? []), total_bytes: listing.total_bytes ?? 0, serving: listing.serving === true } };
  } catch (error) {
    return { status: 500, body: { error: "The installed engines couldn't be read.", details: String(error?.message ?? error) } };
  }
}

/**
 * { status, body } for POST /api/engines/use and /api/engines/remove. `modelsRunning()` says whether the app has a model loaded: a switch then
 * answers at once with the one next step (stop it first); a delete of an engine nothing uses is allowed, Control refuses the one in use.
 */
export async function changeEngine(control, action, body, { modelsRunning = () => false } = {}) {
  if (typeof control?.useEngine !== 'function') return { status: 501, body: { error: 'Engines can be switched and deleted in the installed Strata app.' } };
  const family = body?.family, folder = body?.folder;
  if (!(FAMILIES.includes(family) || SHAPE_FAMILY.test(String(family ?? ''))) || typeof folder !== 'string' || !/^[0-9A-Za-z][\w.+-]*$/.test(folder)) {
    return { status: 400, body: { error: 'Choose an engine from the list.' } };
  }
  if (action === 'use' && modelsRunning()) {
    return { status: 409, body: { error: 'A model is running, so nothing was changed. Unload the model in Models, then try again.' } };
  }
  try {
    const result = action === 'use' ? await control.useEngine({ family, folder }) : await control.removeEngine({ family, folder });
    return { status: 200, body: { ok: true, ...result } };
  } catch (error) {
    const plain = plainEngineError(error, action === 'use' ? 'switch' : 'delete');
    return { status: plain.message.startsWith('A model is running') ? 409 : 400, body: { error: plain.message, details: plain.details } };
  }
}

/** One host-owned intent. It can wait through replies and unloads, never unloads a model,
 * and expires on host restart. Idle is checked again by Control under its update lock. */
export function createEngineLibrary({ control, native, otherWork = () => false, pollMs = 3000 }) {
  let queued = null, timer = null, checking = false, notice = '', offers = [];
  let reservation = null, closed = false;
  const fail = (error, status = 409) => ({ status, body: { error } });
  const reply = body => ({ status: 200, body });
  const idle = state => !state.instances.some(i => i.status !== 'error') &&
    !state.jobs.some(job => job.state === 'running') && !native.hasActiveWork?.() && !otherWork();
  const running = list => list.serving || list.families.some(group => group.engines.some(engine => engine.running));
  async function inventory() {
    const response = await listEngines(control);
    const list = response.body;
    if (!list.available) return response;
    const state = native.state();
    const installed = state.installed?.models ?? [];
    for (const group of list.families) {
      const component = group.engines[0]?.component ?? (group.family === 'qwen' ? 'strata-engine' : null);
      group.models = installed.filter(model => component && model.engineComponent === component)
        .map(model => ({ id: model.model, name: model.display_name || model.model_name || model.model, ready: model.ready }));
      group.revision = createHash('sha256').update(JSON.stringify([component, group.models,
        group.engines.map(e => [e.folder, e.identity, e.active, e.fits, e.pinned, e.previous, e.backend, e.variant]),
        state.hardware?.gpus?.map(g => [g.name, g.arch, g.bus])])).digest('hex');
    }
    return reply({ ...list, busy: !idle(state) || running(list), queued, notice, offers });
  }
  async function check() {
    if (typeof control?.updateCheck !== 'function') return fail('Update Strata to check for engines.', 501);
    try {
      const report = await control.updateCheck({ wantEngine: true });
      const main = report.engine ?? {};
      offers = [{ ...main, family: 'qwen', identity: main.offered?.manifest_sha256, version: main.offered?.version },
        ...(report.shape_engines ?? []).map(row => ({ ...row, family: 'shape:' + row.shape, version: row.offered }))]
        .filter(row => ['install', 'available', 'failed-before', 'skipped'].includes(row.status) &&
          !row.installed_locally && /^[a-f0-9]{64}$/.test(row.identity))
        .map(row => ({ family: row.family, version: row.version, identity: row.identity, bytes: row.download_bytes, retry: row.status === 'failed-before' }));
      return reply({ offers });
    } catch { return fail('Could not check the signed engine feed. Try again later.', 503); }
  }
  function stopWaiting(release = true) {
    const intent = queued;
    clearInterval(timer);
    timer = null;
    queued = null;
    if (release && intent?.expires) return control.reserveEngine(intent, true).catch(() => {});
  }
  async function act(action, request, waiting = false) {
    if (closed) return fail('Strata is closing.');
    if (action === 'cancel') {
      if (!queued || request?.id !== queued.id) return fail('This switch is no longer waiting.');
      await stopWaiting();
      notice = 'Switch cancelled.';
      return reply({ ok: true });
    }
    if (action === 'check') return check();
    if (reservation || (queued && !waiting)) return fail('Cancel the queued switch first.');
    const { family, identity, revision, policy, whenIdle } = request ?? {};
    if ((action === 'use' || action === 'remove') && identity == null) {
      // A Control from before the version policy names an engine by its folder alone. It switches and deletes all the same, at once or not at all.
      const { status, body: list } = await inventory();
      if (status !== 200 || !list.available) return { status, body: list };
      if (list.policy_version === 1) return fail('Choose an engine from the list.', 400);
      const group = list.families.find(group => group.family === family);
      if (!group || group.revision !== revision || !group.engines.some(e => e.folder === request.folder)) return fail('Engines or models changed. Review the versions again.');
      return changeEngine(control, action, { family, folder: request.folder }, { modelsRunning: () => !idle(native.state()) || running(list) });
    }
    if (!['use', 'remove', 'stage', 'compare'].includes(action) || !/^[a-f0-9]{64}$/.test(identity)) return fail('Choose an engine from the list.', 400);
    const response = await inventory();
    if (closed) return fail('Strata is closing.');
    if (reservation || (queued && !waiting)) return fail('Cancel the queued switch first.');
    const list = response.body;
    if (response.status !== 200) return response;
    if (list.policy_version !== 1) return fail('Update Strata to manage engine versions.', 501);
    const group = list.families.find(group => group.family === family);
    if (action === 'stage') {
      if (group && group.revision !== revision) return fail('Engines or models changed. Review the versions again.');
      if (!offers.some(offer => offer.family === family && offer.identity === identity)) return fail('Check for engine updates again.');
      if (list.busy || !idle(native.state())) return fail('Unload models and wait for active work to finish first.');
      return reply({ job: await native.operation('update-engine', { stageEngine: identity }) });
    }
    if (!group || group.revision !== revision) return fail('Engines or models changed. Review the versions again.');
    const engine = group.engines.find(e => e.identity === identity && e.folder === request.folder);
    if (!engine) return fail('Choose an installed engine from the list.', 400);
    if (action === 'remove' && (!engine.can_delete || engine.previous || engine.pinned || engine.active || engine.running)) return fail('This engine is protected.');
    if (action === 'use' && (!engine.fits || engine.other_card || !['keep','follow'].includes(policy) || !(engine.active || engine.can_use))) return fail('Choose a compatible engine.', 400);
    if (waiting && queued !== request) return fail('This switch was cancelled.');
    const busy = list.busy || !idle(native.state());
    const switching = action === 'use' && !engine.active;
    if (busy && switching && whenIdle === true) {
      if (!waiting) {
        const intent = { id: randomUUID(), family, identity, revision, policy, whenIdle, folder: engine.folder, version: engine.version };
        if (list.reservations) {
          intent.expires = Date.now() + 3600000;
          // A second renderer can submit a switch while Control takes its lock.
          // Claim this slot before yielding and release it even on shutdown.
          try {
            reservation = control.reserveEngine(intent);
            await reservation;
          } catch {
            return fail('Could not reserve the engine. Review the versions again.');
          } finally {
            reservation = null;
          }
        }
        queued = intent;
        if (closed) return fail('Strata is closing.'); // close() releases this reservation
        notice = '';
        timer = setInterval(tick, pollMs);
        timer.unref?.();
      }
      return reply({ queued });
    }
    if (busy && (switching || action === 'compare')) return fail('Wait for all models to stop first.');
    if (waiting) stopWaiting(false);
    notice = '';
    const options = { family, folder: engine.folder, identity };
    const comparing = action === 'compare';
    const model = comparing && group.models.find(m => m.id === request.model && m.ready);
    const baseline = group.engines.find(e => e.active)?.identity;
    if (comparing && (!baseline || family !== 'qwen' || !model || !list.comparison || !engine.can_use || !engine.fits || engine.other_card)) return fail('Choose a compatible installed model.', 400);
    const job = native.engineJob(comparing ? 'compare-engines' : 'engine-choice', async (job, emit) => {
      job.summary = comparing ? 'Comparing installed engines…' : 'Checking the engine…';
      emit();
      if (comparing) {
        const result = await control.compareEngines({ ...options, baseline, modelConfig: native.settingsFile(model.id).path });
        return { summary: 'Comparison complete.', comparison: result.comparison };
      }
      if (action === 'remove') {
        await control.removeEngine(options);
        return { summary: 'Engine ' + engine.version + ' was deleted.' };
      }
      try {
        await control.useEngine({ ...options, policy, baseline });
      } catch (error) {
        if (waiting && request.expires) await control.reserveEngine(request, true).catch(() => {});
        throw error;
      }
      return { summary: 'Engine ' + engine.version + (policy === 'keep' ? ' is selected and kept.' : ' is selected. Following updates.') };
    });
    return reply({ job });
  }
  async function tick() {
    if (!queued || checking) return;
    if (queued.expires && Date.now() >= queued.expires) {
      await stopWaiting();
      notice = 'The switch expired. Review the versions again.';
      return;
    }
    if (!idle(native.state())) return;
    const intent = queued;
    checking = true;
    try {
      const result = await act('use', intent, true);
      if (queued === intent && result.status !== 200) { stopWaiting(); notice = result.body.error; }
    } catch (error) {
      if (queued === intent) { stopWaiting(); notice = error.message; }
    } finally { checking = false; }
  }
  async function close() {
    closed = true;
    await reservation?.catch(() => {});
    await stopWaiting();
  }
  return { inventory, act, tick, close };
}
