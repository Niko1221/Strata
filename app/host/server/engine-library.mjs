import { createHash, randomUUID } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { plainEngineError } from './update-messages.mjs';

const GITHUB_RELEASES_URL = 'https://api.github.com/repos/Niko1221/Strata/releases?per_page=30';
const RELEASE_CACHE_TTL_MS = 15 * 60 * 1000;
let releaseCache = { at: 0, promise: null, data: null };

function normalizeVersion(v) {
  return typeof v === 'string' ? v.trim().replace(/^v/i, '') : '';
}

function readManifestReleaseDate(engine) {
  const dir = engine?.path || engine?.root;
  if (!dir || typeof dir !== 'string') return undefined;
  try {
    const raw = JSON.parse(readFileSync(join(dir, 'engine-component.json'), 'utf8'));
    for (const key of ['released_at', 'published_at', 'built_at', 'created_at', 'date']) {
      if (typeof raw?.[key] === 'string' && raw[key].trim()) return raw[key].trim();
    }
  } catch { /* manifest absent or unreadable */ }
  return undefined;
}

function parseReleaseAsset(asset, publishedAt) {
  const name = String(asset?.name ?? '');
  const m = name.match(/^(strata(?:-[a-z0-9_]+)?|engine)-v?(\d+\.\d+\.\d+(?:\.\d+)?)-([a-z0-9_]+(?:-[a-z0-9_]+)?)-(cuda|hip|sycl|metal|cpu)(?:-([a-z0-9_]+))?\.(?:zip|tar\.(?:gz|xz))$/i);
  if (!m) return null;
  const [, prefix, version, platform, backend, variant = ''] = m;
  let family = 'qwen';
  if (/q4[-_]?lite/i.test(prefix)) family = 'shape:q4_lite';
  else if (/hy4/i.test(prefix)) family = 'shape:hy4';
  else if (/inkling/i.test(prefix)) family = 'shape:inkling2';
  else if (/ling32/i.test(prefix)) family = 'shape:ling32';
  else if (/nemochonk/i.test(prefix)) family = 'shape:nemochonk';
  else if (/glimmer/i.test(prefix)) family = 'shape:glimmer';
  else if (/dsv41/i.test(prefix)) family = 'shape:dsv41';
  return {
    family,
    version,
    platform: platform.toLowerCase(),
    backend: backend.toLowerCase(),
    variant: variant.toLowerCase(),
    bytes: Number.isFinite(asset?.size) ? asset.size : 0,
    released_at: publishedAt || null,
  };
}

function parseReleasesPayload(releases) {
  const dateByVersion = new Map();
  const assets = [];
  if (!Array.isArray(releases)) return { dateByVersion, assets };
  for (const rel of releases) {
    const publishedAt = typeof rel?.published_at === 'string' ? rel.published_at : typeof rel?.created_at === 'string' ? rel.created_at : null;
    const tag = normalizeVersion(rel?.tag_name);
    if (tag && publishedAt && !dateByVersion.has(tag)) dateByVersion.set(tag, publishedAt);
    for (const asset of Array.isArray(rel?.assets) ? rel.assets : []) {
      const parsed = parseReleaseAsset(asset, publishedAt);
      if (parsed) {
        if (publishedAt && !dateByVersion.has(parsed.version)) dateByVersion.set(parsed.version, publishedAt);
        assets.push(parsed);
      } else if (publishedAt && typeof asset?.name === 'string') {
        const vm = asset.name.match(/v?(\d+\.\d+\.\d+(?:\.\d+)?)/);
        if (vm && !dateByVersion.has(vm[1])) dateByVersion.set(vm[1], publishedAt);
      }
    }
  }
  return { dateByVersion, assets };
}

async function fetchReleaseMeta(customFetcher) {
  if (customFetcher === null) return null;
  if (typeof customFetcher === 'function') {
    try { return parseReleasesPayload(await customFetcher()); } catch { return null; }
  }
  if (process.env.STRATA_NO_ACQUIRE === '1' || process.env.STRATA_OFFLINE === '1' || process.env.NODE_ENV === 'test') return null;
  const now = Date.now();
  if (releaseCache.data && now - releaseCache.at < RELEASE_CACHE_TTL_MS) return releaseCache.data;
  if (releaseCache.promise) return releaseCache.promise;
  releaseCache.promise = (async () => {
    try {
      const res = await fetch(GITHUB_RELEASES_URL, {
        headers: { accept: 'application/vnd.github+json', 'user-agent': 'Strata-App' },
        signal: AbortSignal.timeout(4000),
      });
      if (!res.ok) return releaseCache.data;
      const parsed = parseReleasesPayload(await res.json());
      releaseCache = { at: Date.now(), promise: null, data: parsed };
      return parsed;
    } catch {
      releaseCache.promise = null;
      return releaseCache.data;
    }
  })();
  return releaseCache.promise;
}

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
export function createEngineLibrary({ control, native, otherWork = () => false, pollMs = 3000, fetchReleases } = {}) {
  let queued = null, timer = null, checking = false, notice = '', offers = [];
  let reservation = null, closed = false, inFlight = null;
  const fail = (error, status = 409) => ({ status, body: { error } });
  const reply = body => ({ status: 200, body });
  const idle = state => !state.instances.some(i => i.status !== 'error') &&
    !state.jobs.some(job => job.state === 'running') && !native.hasActiveWork?.() && !otherWork();
  const running = list => list.serving || list.families.some(group => group.engines.some(engine => engine.running));
  function matchBackendFor(state) {
    const v = String(state?.hardware?.engine_vendor ?? state?.hardware?.gpus?.find(g => g.usable !== false)?.vendor ?? '').toLowerCase();
    if (v === 'nvidia' || v === 'cuda') return 'cuda';
    if (v === 'amd' || v === 'hip') return 'hip';
    if (v === 'intel' || v === 'sycl') return 'sycl';
    if (v === 'apple' || v === 'metal') return 'metal';
    return '';
  }
  async function loadInventory() {
    const [response, relMeta] = await Promise.all([listEngines(control), fetchReleaseMeta(fetchReleases)]);
    const list = response.body;
    if (!list.available) return response;
    const state = native.state();
    const installed = state.installed?.models ?? [];
    const hostBackend = matchBackendFor(state);
    for (const group of list.families) {
      const component = group.engines[0]?.component ?? (group.family === 'qwen' ? 'strata-engine' : null);
      group.models = installed.filter(model => component && model.engineComponent === component)
        .map(model => ({ id: model.model, name: model.display_name || model.model_name || model.model, ready: model.ready }));
      for (const engine of group.engines) {
        if (!engine.released_at) {
          engine.released_at = readManifestReleaseDate(engine) || relMeta?.dateByVersion?.get(normalizeVersion(engine.version)) || undefined;
        }
      }
      const groupBackend = group.engines[0]?.backend || hostBackend;
      const groupPlatform = group.engines[0]?.platform || '';
      const seenVersions = new Set(group.engines.map(e => normalizeVersion(e.version)));
      const familyOffers = offers.filter(o => o.family === group.family);
      const recent = [];
      for (const o of familyOffers) {
        const nv = normalizeVersion(o.version);
        if (!seenVersions.has(nv)) {
          seenVersions.add(nv);
          recent.push({
            ...o,
            backend: o.backend || groupBackend,
            variant: o.variant || group.engines[0]?.variant || '',
            released_at: o.released_at || relMeta?.dateByVersion?.get(nv) || undefined,
            installable: true,
          });
        }
      }
      if (relMeta?.assets?.length) {
        for (const a of relMeta.assets) {
          if (recent.length >= 3) break;
          if (a.family !== group.family) continue;
          if (groupBackend && a.backend !== groupBackend) continue;
          if (groupPlatform && a.platform !== groupPlatform) continue;
          const nv = normalizeVersion(a.version);
          if (seenVersions.has(nv)) continue;
          seenVersions.add(nv);
          recent.push({ family: group.family, version: a.version, identity: '', bytes: a.bytes, retry: false, backend: a.backend, variant: a.variant, platform: a.platform, released_at: a.released_at || undefined, installable: false });
        }
      }
      group.recent_versions = recent.slice(0, 3);
      group.revision = createHash('sha256').update(JSON.stringify([component, group.models,
        group.engines.map(e => [e.folder, e.identity, e.active, e.fits, e.pinned, e.previous, e.backend, e.variant]),
        state.hardware?.gpus?.map(g => [g.name, g.arch, g.bus])])).digest('hex');
    }
    const enrichedOffers = offers.map(o => ({
      ...o,
      backend: o.backend || hostBackend || undefined,
      released_at: o.released_at || relMeta?.dateByVersion?.get(normalizeVersion(o.version)) || undefined,
    }));
    return reply({ ...list, busy: !idle(state) || running(list), queued, notice, offers: enrichedOffers });
  }
  function inventory() {
    if (inFlight) return inFlight;
    const p = loadInventory().finally(() => { if (inFlight === p) inFlight = null; });
    inFlight = p;
    return p;
  }
  async function check(request = {}) {
    if (typeof control?.updateCheck !== 'function') return fail('Update Strata to check for engines.', 501);
    const requestedShape = typeof request?.family === 'string' && request.family.startsWith('shape:')
      ? request.family.slice('shape:'.length)
      : null;
    try {
      const [report, relMeta] = await Promise.all([
        control.updateCheck({ wantEngine: true, ...(requestedShape ? { wantShape: requestedShape } : {}) }),
        fetchReleaseMeta(fetchReleases),
      ]);
      const feedDate = report.feed?.published_at || report.feed?.generated_at || report.app?.pub_date || undefined;
      const main = report.engine ?? {};
      const mainDamaged = Array.isArray(main.damaged) && main.damaged.length > 0 && !!main.offered?.version;
      const mainId = main.offered?.manifest_sha256 || main.identity || main.manifest_sha256 || '';
      const rawCandidates = [{
          ...main,
          family: 'qwen',
          identity: typeof mainId === 'string' ? mainId : '',
          version: main.offered?.version,
          repair: mainDamaged,
          backend: main.offered?.backend || main.backend,
          variant: main.offered?.variant || main.variant,
          released_at: main.offered?.released_at || main.offered?.published_at || relMeta?.dateByVersion?.get(normalizeVersion(main.offered?.version)) || feedDate,
        },
        ...(report.shape_engines ?? []).map(row => {
          const ver = typeof row.offered === 'string' ? row.offered : row.offered?.version;
          const shapeId = row.identity || row.offered?.manifest_sha256 || row.offered?.identity || row.manifest_sha256 || '';
          const shapeDamaged = Array.isArray(row.damaged) && row.damaged.length > 0 && !!ver;
          return {
            ...row,
            family: 'shape:' + row.shape,
            identity: typeof shapeId === 'string' ? shapeId : '',
            version: ver,
            repair: shapeDamaged,
            backend: row.offered?.backend || row.backend,
            variant: row.offered?.variant || row.variant,
            released_at: row.offered?.released_at || row.offered?.published_at || relMeta?.dateByVersion?.get(normalizeVersion(ver)) || feedDate,
          };
        })];
      offers = rawCandidates
        .filter(row => {
          const eligibleStatus = ['install', 'available', 'failed-before', 'skipped'].includes(row.status) || row.repair === true;
          if (!eligibleStatus) return false;
          if (row.installed_locally && !row.repair) return false;
          return /^[a-f0-9]{64}$/.test(row.identity) || (typeof row.version === 'string' && row.version.trim().length > 0);
        })
        .map(row => ({
          family: row.family,
          version: row.version,
          identity: /^[a-f0-9]{64}$/.test(row.identity) ? row.identity : '',
          bytes: row.download_bytes || row.offered?.size || 0,
          retry: row.status === 'failed-before',
          ...(row.repair ? { repair: true } : {}),
          ...(row.backend ? { backend: row.backend } : {}),
          ...(row.variant ? { variant: row.variant } : {}),
          ...(row.released_at ? { released_at: row.released_at } : {}),
        }));
      const installedShapes = Array.isArray(report.shape_engines) ? report.shape_engines.filter(row => row?.shape && row.installed) : [];
      const shapesCurrent = installedShapes.every(row => ['current', 'none-for-this-pc', 'not-in-feed'].includes(row.status));
      const engineCurrent = offers.length === 0
        && !mainDamaged
        && shapesCurrent
        && (main.status === 'current' || main.status === 'not-in-feed' || (main.status === 'not-used' && installedShapes.some(r => r.status === 'current')));
      if (engineCurrent) {
        native.reconcileEngineJobs?.({ checkedAt: new Date().toISOString(), engineCurrent: true });
      }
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
    if (action === 'check') return check(request);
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
    if (action === 'stage') {
      const hasIdentity = typeof identity === 'string' && /^[a-f0-9]{64}$/.test(identity);
      const reqVersion = typeof request?.version === 'string' ? request.version.trim() : '';
      const stopModel = request?.stopModel === true;
      const response = await inventory();
      if (closed) return fail('Strata is closing.');
      if (reservation || (queued && !waiting)) return fail('Cancel the queued switch first.');
      let list = response.body;
      if (response.status !== 200) return response;
      if (!list.available) return fail('Engines can be managed in the installed Strata app.', 501);
      const group = list.families.find(group => group.family === family);
      const matchedOffer = hasIdentity
        ? offers.find(offer => offer.family === family && offer.identity === identity)
        : offers.find(offer => offer.family === family && (!reqVersion || offer.version === reqVersion));
      if (list.policy_version === 1) {
        if (!hasIdentity && !matchedOffer) return fail('Choose an engine from the list.', 400);
        if (group && revision && group.revision !== revision) return fail('Engines or models changed. Review the versions again.');
        if (!matchedOffer) return fail('Check for engine updates again.');
      } else {
        if (group && revision && group.revision !== revision) return fail('Engines or models changed. Review the versions again.');
        if (hasIdentity && offers.length > 0 && !matchedOffer) return fail('Check for engine updates again.');
      }
      // If a model is loaded in this app and the user confirmed unloading before updating, cleanly unload idle instances first so Control never rejects with ModelGate.
      const stNow = native.state();
      const loadedInstances = stNow.instances.filter(i => i.status !== 'error');
      const hasRunningJobs = stNow.jobs.some(job => job.state === 'running');
      if (stopModel && loadedInstances.length > 0 && !hasRunningJobs && !native.hasActiveWork?.() && !otherWork() && typeof native.unload === 'function') {
        for (const inst of loadedInstances) {
          await native.unload(inst.id, false);
        }
        const refreshed = await inventory();
        if (refreshed.status === 200) list = refreshed.body;
      } else if (stopModel && (hasRunningJobs || native.hasActiveWork?.() || otherWork())) {
        return fail('Finish or stop the active reply before updating the engine.');
      }
      if (list.busy || !idle(native.state())) return fail('Unload models and wait for active work to finish first.');
      const targetFamily = family || 'qwen';
      if (list.policy_version === 1 && hasIdentity && !matchedOffer?.repair) {
        return reply({ job: await native.operation('update-engine', { stageEngine: identity, ...(targetFamily !== 'qwen' ? { family: targetFamily } : {}) }) });
      }
      return reply({ job: await native.operation('update-engine', { wantEngine: targetFamily === 'qwen', family: targetFamily, ...(hasIdentity ? { expectedIdentity: identity } : {}) }) });
    }
    if (!['use', 'remove', 'compare'].includes(action) || !/^[a-f0-9]{64}$/.test(identity)) return fail('Choose an engine from the list.', 400);
    const response = await inventory();
    if (closed) return fail('Strata is closing.');
    if (reservation || (queued && !waiting)) return fail('Cancel the queued switch first.');
    const list = response.body;
    if (response.status !== 200) return response;
    if (list.policy_version !== 1) return fail('Update Strata to manage engine versions.', 501);
    const group = list.families.find(group => group.family === family);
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
