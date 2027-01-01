/**
 * Opt-in serialized multi-model hot-switch coordinator for the unified API endpoint
 * (#6332, #6931, #7078, #7914 / F-01 / G-37).
 *
 * Strictly OFF by default (`serving.hotSwitchModels === false`). When enabled:
 * - Resolves the requested `model` name against locally installed ready Strata models.
 * - Serializes switches through a single lock (one model at a time; zero orphan processes).
 * - Coalesces concurrent requests targeting the same installed model.
 * - Waits cleanly for in-flight answers to finish, unloads current instance(s), loads the
 *   requested model with its saved config, and serves the request under the same API key.
 * - Returns HTTP 503 with a clear message on timeout/load error; returns null (letting
 *   the gateway return 404) when the requested model is not installed.
 */
import { sameModelName } from './model-ids.mjs';

export class HotSwitchError extends Error {
  constructor(message, { status = 503, code = 'model_switch_failed' } = {}) {
    super(message);
    this.name = 'HotSwitchError';
    this.status = status;
    this.code = code;
  }
}

function norm(value) {
  return typeof value === 'string' ? value.trim().toLowerCase() : '';
}

function matchesInstalled(asked, entry) {
  const needle = norm(asked);
  if (!needle || !entry) return false;
  const candidates = [
    entry.model,
    entry.model_name,
    entry.display_name,
    ...(Array.isArray(entry.aliases) ? entry.aliases : []),
  ].filter(v => typeof v === 'string' && v.trim());
  return candidates.some(c => norm(c) === needle || sameModelName(asked, c));
}

function matchesInstance(asked, inst, targetModel = null) {
  if (!inst || inst.status !== 'ready') return false;
  if (targetModel && norm(inst.model) === norm(targetModel)) return true;
  const candidates = [
    inst.apiModelId,
    inst.model,
    inst.label,
    ...(Array.isArray(inst.aliases) ? inst.aliases : []),
  ].filter(v => typeof v === 'string' && v.trim());
  const needle = norm(asked);
  return candidates.some(c => norm(c) === needle || sameModelName(asked, c));
}

/** Find a locally installed, ready Strata model matching `asked` (or null if not installed). */
export function findInstalledModel(control, asked) {
  if (typeof asked !== 'string' || !asked.trim()) return null;
  const installed = control?.state?.()?.installed?.models ?? [];
  return installed.find(m => m?.ready === true && matchesInstalled(asked, m)) ?? null;
}

/** List installed ready models suitable for GET /v1/models discovery when hot-switch is enabled. */
export function readyInstalledModels(control) {
  const installed = control?.state?.()?.installed?.models ?? [];
  return installed.filter(m => m?.ready === true && m.model).map(m => ({
    model: m.model,
    apiModelId: (typeof m.model_name === 'string' && m.model_name.trim()) ? m.model_name.trim() : m.model,
    label: m.display_name || m.model_name || m.model,
    context: m.context ?? null,
    vision: m.visionEnabled === true || m.images === 'gpu' || m.images === 'cpu',
    aliases: Array.isArray(m.aliases) ? m.aliases.filter(a => typeof a === 'string' && a) : [],
  }));
}

async function waitMs(ms, signal) {
  if (signal?.aborted) throw new HotSwitchError('Request cancelled while waiting for model switch.', { status: 499, code: 'request_cancelled' });
  await new Promise((resolve, reject) => {
    const onAbort = () => { clearTimeout(t); reject(new HotSwitchError('Request cancelled while waiting for model switch.', { status: 499, code: 'request_cancelled' })); };
    const t = setTimeout(() => { signal?.removeEventListener('abort', onAbort); resolve(); }, ms);
    t.unref?.();
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

export function createHotSwitcher({ control, serving, log = () => {}, defaultTimeoutMs = 120_000, pollMs = 50 }) {
  let tail = Promise.resolve();
  let inflightTarget = null;
  let inflightPromise = null;

  async function drainActiveRequests(deadline, signal) {
    while (Date.now() < deadline) {
      const reqs = serving?.state?.()?.requests ?? [];
      const activeReqs = reqs.filter(r => r.state === 'generating' || r.state === 'queued');
      const instances = control.state?.()?.instances ?? [];
      const busyEngine = instances.some(i => i.status === 'loading' || (i.status === 'ready' && ['reading', 'thinking', 'generating'].includes(i.phase)));
      if (!activeReqs.length && !busyEngine) return;
      await waitMs(pollMs, signal);
    }
    throw new HotSwitchError('Timed out waiting for active requests to finish before switching models.', {
      status: 503,
      code: 'model_switch_timeout',
    });
  }

  async function performSwitch(asked, target, timeoutMs, signal) {
    const deadline = Date.now() + Math.max(1000, Number(timeoutMs) || defaultTimeoutMs);
    const readyNow = () => (control.readyInstances?.() ?? control.state?.()?.instances?.filter(i => i.status === 'ready') ?? []);

    // Already loaded by an earlier queued switch?
    const already = readyNow().find(i => matchesInstance(asked, i, target.model));
    if (already) return already;

    await drainActiveRequests(deadline, signal);

    // Unload every currently running instance cleanly (one local model at a time).
    const running = control.state?.()?.instances ?? [];
    for (const inst of running) {
      if (Date.now() >= deadline) {
        throw new HotSwitchError('Timed out unloading the previous model.', { status: 503, code: 'model_switch_timeout' });
      }
      if (norm(inst.model) === norm(target.model) && inst.status === 'ready') return inst;
      log(`hot-switch · unloading ${inst.apiModelId || inst.model} before loading ${target.model}`);
      await control.unload(inst.id);
    }

    if (Date.now() >= deadline) {
      throw new HotSwitchError(`Timed out before loading "${target.model}".`, { status: 503, code: 'model_switch_timeout' });
    }

    log(`hot-switch · loading ${target.model}`);
    let job;
    try {
      job = await control.operation('load', { model: target.model, multiple: false, confirmedUnloads: [] });
    } catch (err) {
      throw new HotSwitchError(`Could not start loading "${target.model}": ${err?.message ?? err}`, {
        status: 503,
        code: 'model_switch_failed',
      });
    }

    const jobId = job?.id;
    while (jobId && Date.now() < deadline) {
      const currentJob = (control.state?.()?.jobs ?? []).find(j => j.id === jobId);
      if (!currentJob || currentJob.state !== 'running') {
        if (currentJob?.state === 'error' || currentJob?.state === 'cancelled') {
          throw new HotSwitchError(currentJob.error || `Failed to load "${target.model}".`, {
            status: 503,
            code: 'model_switch_failed',
          });
        }
        break;
      }
      await waitMs(pollMs, signal);
    }

    const loaded = readyNow().find(i => matchesInstance(asked, i, target.model));
    if (!loaded) {
      const stillRunning = jobId && (control.state?.()?.jobs ?? []).some(j => j.id === jobId && j.state === 'running');
      if (stillRunning) {
        throw new HotSwitchError(`Timed out loading "${target.model}". Try again in a moment.`, {
          status: 503,
          code: 'model_switch_timeout',
        });
      }
      throw new HotSwitchError(`Model "${target.model}" did not become ready after switching.`, {
        status: 503,
        code: 'model_switch_failed',
      });
    }
    return loaded;
  }

  /**
   * Switch to `asked` if it names an installed ready Strata model.
   * Returns the ready instance, or `null` if `asked` does not match any installed model.
   */
  async function switchTo(asked, { signal, timeoutMs = defaultTimeoutMs } = {}) {
    const target = findInstalledModel(control, asked);
    if (!target) return null;
    const targetKey = norm(target.model);

    // Coalesce concurrent requests waiting for the exact same model switch.
    if (inflightPromise && inflightTarget === targetKey) {
      return inflightPromise;
    }

    const run = tail.catch(() => {}).then(async () => {
      inflightTarget = targetKey;
      try {
        return await performSwitch(asked, target, timeoutMs, signal);
      } finally {
        if (inflightTarget === targetKey) {
          inflightTarget = null;
          inflightPromise = null;
        }
      }
    });

    inflightTarget = targetKey;
    inflightPromise = run;
    tail = run.catch(() => {});
    return run;
  }

  return { switchTo, findInstalledModel: asked => findInstalledModel(control, asked) };
}
