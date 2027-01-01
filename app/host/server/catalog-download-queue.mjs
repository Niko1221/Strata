/**
 * Host-managed background catalog download queue (#8338 / F-02, #10905 / F-19).
 *
 * Queues reviewed catalog model downloads sequentially with `loadAfter: false` so downloading
 * one or more models NEVER unloads or interrupts an actively running chat model. Items are
 * persisted under `<directory>/catalog-download-queue.json` and exposed through
 * `/api/native/downloads` alongside Strata Control's scan-based `download_service` items.
 */
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { randomUUID } from 'node:crypto';

const ACTIVE_STATES = new Set(['queued', 'running', 'verifying']);
const MAX_HISTORY = 30;
const GB = 1e9;

function readJson(path, fallback) {
  try {
    return JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, ''));
  } catch {
    return fallback;
  }
}

function writeJsonAtomic(path, data) {
  mkdirSync(dirname(path), { recursive: true });
  const temp = `${path}.${process.pid}.tmp`;
  writeFileSync(temp, JSON.stringify(data, null, 2), { mode: 0o600 });
  renameSync(temp, path);
}

export function catalogKey(item) {
  const id = typeof item?.catalogId === 'string' && item.catalogId.trim() ? item.catalogId.trim().toLowerCase() : '';
  if (id) return `id:${id}`;
  const fam = typeof item?.family === 'string' ? item.family.trim().toLowerCase() : '';
  const mod = typeof item?.model === 'string' ? item.model.trim().toLowerCase() : '';
  return fam && mod ? `fm:${fam}/${mod}` : '';
}

function progressFromJob(job, item) {
  const inst = job?.result?.install;
  const dl = inst?.download;
  const doneGb = Number(dl?.done_gb);
  const totalGb = Number(dl?.total_gb);
  const pct = Number(dl?.percent);
  const totalBytes = Number.isFinite(totalGb) && totalGb > 0 ? Math.round(totalGb * GB) : item.total_bytes;
  const doneBytes = Number.isFinite(doneGb) && doneGb >= 0 ? Math.round(doneGb * GB) : item.done_bytes;
  const percent = Number.isFinite(pct) && pct >= 0 ? Math.min(100, Math.floor(pct))
    : totalBytes > 0 ? Math.min(100, Math.floor((doneBytes / totalBytes) * 100)) : item.percent;
  const checking = dl?.file === 'checking files';
  const files = Array.isArray(inst?.parts) && inst.parts.length
    ? inst.parts.map(p => ({
        name: String(p.name || p.kind || item.title),
        to: item.folder || '',
        state: String(p.state || (checking ? 'verifying' : 'running')),
        source: p.source,
        speed_bps: Number(p.speed_bps) || 0,
        done_bytes: Math.round((Number(p.done_gb) || 0) * GB),
        total_bytes: Math.round((Number(p.total_gb) || 0) * GB),
      }))
    : item.files;
  return {
    state: checking ? 'verifying' : 'running',
    phase: checking ? 'verifying' : null,
    percent: checking ? null : percent,
    verify_percent: checking ? percent : undefined,
    done_bytes: doneBytes,
    total_bytes: totalBytes,
    speed_bps: Number(dl?.speed_bps) || 0,
    current: checking ? null : (typeof dl?.file === 'string' && dl.file ? dl.file : item.current),
    source: typeof dl?.source === 'string' ? dl.source : item.source,
    files,
  };
}

export function createCatalogDownloadQueue({ directory, native, log = () => {}, onChange = () => {} }) {
  const storePath = join(directory, 'catalog-download-queue.json');
  const saved = readJson(storePath, []);
  // On host restart, any previously running background catalog download becomes paused so the user can resume cleanly.
  let items = (Array.isArray(saved) ? saved : []).slice(-MAX_HISTORY).map(raw => {
    if (!raw || typeof raw !== 'object' || typeof raw.id !== 'string') return null;
    const state = raw.state === 'running' || raw.state === 'verifying' ? 'paused' : raw.state;
    return {
      ...raw,
      state,
      jobId: null,
      speed_bps: 0,
      eta_s: null,
    };
  }).filter(Boolean);

  let pumping = false;
  let closed = false;

  function persist() {
    try {
      const compact = items.slice(-MAX_HISTORY).map(({ ...item }) => item);
      writeJsonAtomic(storePath, compact);
    } catch { /* non-fatal */ }
  }

  function trimHistory() {
    if (items.length <= MAX_HISTORY) return;
    const active = items.filter(i => ACTIVE_STATES.has(i.state) || i.state === 'paused');
    const rest = items.filter(i => !ACTIVE_STATES.has(i.state) && i.state !== 'paused');
    items = [...rest.slice(-(Math.max(0, MAX_HISTORY - active.length))), ...active];
  }

  function toPublicItem(item) {
    const { args, jobId, ...pub } = item;
    return {
      ...pub,
      files: Array.isArray(pub.files) ? pub.files : [],
      backgroundCatalog: true,
    };
  }

  function findById(id) {
    return items.find(i => i.id === id) ?? null;
  }

  function hasActiveFor(catalogId, family = null, model = null) {
    const target = catalogKey({ catalogId, family, model });
    if (!target) return false;
    return items.some(i => ACTIVE_STATES.has(i.state) && catalogKey(i) === target);
  }

  function activeCatalogIds() {
    return items.filter(i => ACTIVE_STATES.has(i.state)).map(i => i.catalogId).filter(Boolean);
  }

  function syncFromNative() {
    const st = native?.state?.();
    const jobs = Array.isArray(st?.jobs) ? st.jobs : [];
    let dirty = false;
    for (const item of items) {
      if (!item.jobId || !['running', 'verifying'].includes(item.state)) continue;
      const job = jobs.find(j => j.id === item.jobId);
      if (!job) continue;
      if (job.state === 'running') {
        const next = progressFromJob(job, item);
        Object.assign(item, next);
        dirty = true;
      } else if (job.state === 'done') {
        item.state = 'done';
        item.phase = null;
        item.percent = 100;
        item.done_bytes = item.total_bytes || item.done_bytes;
        item.speed_bps = 0;
        item.eta_s = null;
        item.error = null;
        item.jobId = null;
        item.finishedAt = new Date().toISOString();
        item.files = (item.files ?? []).map(f => ({ ...f, state: 'done', done_bytes: f.total_bytes || f.done_bytes }));
        dirty = true;
      } else if (job.state === 'cancelled') {
        if (item.state !== 'paused' && item.state !== 'cancelled') {
          item.state = 'cancelled';
        }
        item.phase = null;
        item.speed_bps = 0;
        item.eta_s = null;
        item.jobId = null;
        dirty = true;
      } else if (job.state === 'error') {
        item.state = 'failed';
        item.phase = null;
        item.speed_bps = 0;
        item.eta_s = null;
        item.error = job.error || job.summary || 'The download did not finish.';
        item.jobId = null;
        dirty = true;
      }
    }
    if (dirty) {
      persist();
      onChange();
    }
    void pump();
  }

  async function pump() {
    if (pumping || closed || !native) return;
    pumping = true;
    try {
      const st = native.state?.();
      if (!st?.available) return;
      const nativeBusy = (st.jobs ?? []).some(j => j.state === 'running');
      const runningItem = items.find(i => i.state === 'running' || i.state === 'verifying');
      if (nativeBusy || runningItem) return;
      const next = items.find(i => i.state === 'queued');
      if (!next) return;

      // Never replace a model that is actively loaded and running right now.
      const loadedMatch = (st.instances ?? []).some(i => i.status !== 'error' && next.catalogId && i.model === next.catalogId);
      if (loadedMatch) {
        next.state = 'failed';
        next.error = 'Unload this model before replacing its files. Other chats can keep running.';
        persist();
        onChange();
        return;
      }

      next.state = 'running';
      next.error = null;
      next.phase = null;
      persist();
      onChange();

      try {
        const installArgs = {
          ...(next.args ?? {}),
          loadAfter: false,
          backgroundQueue: true,
          confirmedUnloads: [],
          confirmedUnloadIds: [],
        };
        const job = await native.operation('install', installArgs);
        next.jobId = job?.id ?? null;
        persist();
        onChange();
      } catch (err) {
        next.state = 'failed';
        next.error = String(err?.message ?? err);
        next.jobId = null;
        log(`catalog-download-queue · failed to start ${next.title}: ${next.error}`);
        persist();
        onChange();
      }
    } finally {
      pumping = false;
    }
  }

  function enqueue({ title, catalogId = null, family = null, model = null, folder = null, totalBytes = 0, args = {} }) {
    if (!args || typeof args !== 'object') throw new Error('Review the download before starting it.');
    const label = String(title || [family, model].filter(Boolean).join(' · ') || catalogId || 'Model download').trim();
    const key = catalogKey({ catalogId: catalogId ?? args.catalogId, family: family ?? args.family, model: model ?? args.model });
    if (key && items.some(i => ACTIVE_STATES.has(i.state) && catalogKey(i) === key)) {
      const err = new Error('This model is already in the download queue.');
      err.status = 409;
      throw err;
    }
    const cleanArgs = { ...args, loadAfter: false, backgroundQueue: true };
    const total = Number.isFinite(Number(totalBytes)) && Number(totalBytes) > 0 ? Math.round(Number(totalBytes)) : 0;
    const item = {
      id: `catdl-${randomUUID().slice(0, 12)}`,
      title: label,
      catalogId: catalogId ?? cleanArgs.catalogId ?? null,
      family: family ?? cleanArgs.family ?? null,
      model: model ?? cleanArgs.model ?? null,
      folder: typeof folder === 'string' && folder.trim() ? folder.trim() : (typeof cleanArgs.data_dir === 'string' ? cleanArgs.data_dir : null),
      state: 'queued',
      percent: null,
      done_bytes: 0,
      total_bytes: total,
      speed_bps: 0,
      eta_s: null,
      phase: null,
      current: null,
      error: null,
      files: [{
        name: label,
        to: typeof folder === 'string' && folder.trim() ? folder.trim() : '',
        state: 'queued',
        done_bytes: 0,
        total_bytes: total,
      }],
      args: cleanArgs,
      jobId: null,
      createdAt: new Date().toISOString(),
    };
    items.push(item);
    trimHistory();
    persist();
    onChange();
    const pub = toPublicItem(item);
    queueMicrotask(() => { void pump(); });
    return pub;
  }

  async function pause(id) {
    const item = findById(id);
    if (!item) throw new Error('This download is no longer listed.');
    if (!ACTIVE_STATES.has(item.state)) return toPublicItem(item);
    const jobId = item.jobId;
    item.state = 'paused';
    item.phase = null;
    item.speed_bps = 0;
    item.eta_s = null;
    item.jobId = null;
    persist();
    onChange();
    if (jobId && native?.cancel) {
      await native.cancel(jobId).catch(() => {});
    }
    void pump();
    return toPublicItem(item);
  }

  async function resume(id) {
    const item = findById(id);
    if (!item) throw new Error('This download is no longer listed.');
    if (!['paused', 'failed', 'cancelled'].includes(item.state)) return toPublicItem(item);
    item.state = 'queued';
    item.error = null;
    item.phase = null;
    persist();
    onChange();
    const pub = toPublicItem(item);
    queueMicrotask(() => { void pump(); });
    return pub;
  }

  async function cancel(id) {
    const item = findById(id);
    if (!item) throw new Error('This download is no longer listed.');
    const jobId = item.jobId;
    item.state = 'cancelled';
    item.phase = null;
    item.speed_bps = 0;
    item.eta_s = null;
    item.jobId = null;
    persist();
    onChange();
    if (jobId && native?.cancel) {
      await native.cancel(jobId).catch(() => {});
    }
    void pump();
    return toPublicItem(item);
  }

  function clear() {
    items = items.filter(i => ACTIVE_STATES.has(i.state) || i.state === 'paused');
    persist();
    onChange();
    return { ok: true };
  }

  function list() {
    return items.map(toPublicItem);
  }

  function close() {
    closed = true;
  }

  return {
    enqueue,
    pause,
    resume,
    cancel,
    clear,
    list,
    hasActiveFor,
    activeCatalogIds,
    syncFromNative,
    pump,
    close,
  };
}
