import { createHash, randomUUID } from 'node:crypto';
import { mkdirSync, renameSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const changed = 'The update changed. Check for updates and review the new release.';
const text = v => typeof v === 'string' ? v.slice(0, 16384) : '';
const lines = v => Array.isArray(v) ? v.filter(s => typeof s === 'string' && s.trim()).map(s => s.slice(0, 500)) : [];
const version = v => /^v?\d+\.\d+\.\d+(?:\.\d+)?(?:[-+][\w.-]+)?$/.test(v) ? v : null;

/** Keep feed descriptions out of the action. Only Tauri's separately signed
 * review may describe prerequisites. Plain notes are rendered as text. */
export function releaseReview({ verdict, control, app, appVersion, failed }) {
  const desktop = verdict?.available && version(verdict.version) ? verdict : null;
  const controlOffer = control.status === 'available' ? version(control.offered) : null;
  const summary = desktop?.review;
  const required = Array.isArray(summary?.requires) ? lines(summary.requires) : [];
  const blocked = summary?.requires != null && (!Array.isArray(summary.requires) || summary.requires.length > 0);
  const target = desktop?.version ?? controlOffer;
  const identity = desktop ? desktop.package : control.identity;
  const packageId = typeof identity === 'string' && /^[a-f0-9]{64}$/.test(identity) ? identity : null;
  return {
    component: desktop ? 'app' : 'control', app: { current: appVersion, offered: desktop?.version ?? null },
    control: { current: control.installed ?? null, offered: controlOffer },
    packageId, signed: !!summary, target, required, blocked,
    canStage: !blocked && !failed && !!target && !!packageId,
    bytes: Number.isSafeInteger(summary?.bytes) && summary.bytes > 0 ? summary.bytes : (!desktop && control.download_bytes || null),
    changes: lines(summary?.changes).slice(0, 3), issues: lines(summary?.issues).slice(0, 12),
    notes: text(summary?.notes ?? desktop?.notes ?? (!desktop ? control.notes : app.notes)),
    releaseUrl: target ? 'https://github.com/Niko1221/Strata/releases/tag/v' + target.replace(/^v/, '') : null,
  };
}

export function transfersBusy(files) {
  // Control counts paused items as active even when there is no writer.
  const items = files?.items ?? [];
  const paused = items.filter(f => f.state === 'paused' && !f.child).length;
  return files?.active > paused || items.some(f => f.child || ['queued', 'running', 'verifying'].includes(f.state));
}

export function updateBusy({ chats, requests, tasks, jobs, files, saving, other }) {
  if (chats || saving) return 'Waiting for chats to finish saving.';
  if (requests.some(r => ['queued', 'generating', 'running', 'streaming'].includes(r.state))) return 'Waiting for serving requests.';
  if (tasks.some(t => t.status === 'running')) return 'Waiting for tasks.';
  if (transfersBusy(files)) return 'Waiting for downloads.';
  if (other || jobs.some(j => j.state === 'running' && j.kind !== 'update-strata')) return 'Waiting for model operations.';
  return '';
}

/** The renderer holds only an expiring handle. Download without taking the
 * engine operation lock. Only admit an apply after a fresh idle check. */
export function createUpdateReview({ updater, control, busy, roster, now = Date.now }) {
  const plans = new Map();
  let active;
  function lookup(id) {
    const plan = plans.get(id);
    if (!plan || plan.expires <= now() || plan.roster !== roster()) throw new Error(changed);
    return plan;
  }
  return {
    register(result) {
      const review = result.strata.review;
      if (!review?.canStage) return result;
      const id = randomUUID();
      if (plans.size >= 12) plans.delete([...plans.keys()].find(k => k !== active?.id));
      plans.set(id, { ...structuredClone(review), id, roster: roster(), expires: now() + 30 * 60_000 });
      review.id = id;
      return result;
    },
    stage(id, idle) {
      const plan = lookup(id);
      if (active && active.id !== id) throw new Error('Cancel the scheduled update first.');
      if (active) return;
      const task = active = { id, idle: idle === true, state: 'downloading', abort: new AbortController() };
      plan.expires = now() + 24 * 3600_000;
      void (async () => {
        if (plan.component === 'app') {
          const status = await updater.download({ packageId: plan.packageId, signal: task.abort.signal,
            onProgress: p => { if (p.total > 0) task.percent = Math.min(100, Math.round(100*p.downloaded/p.total)); } });
          if (status.state !== 'staged' || status.version !== plan.target || status.package !== plan.packageId) throw new Error(changed);
        } else if (plan.component === 'control') {
          const result = await control.update({ engine: false, control: true, stageControl: plan.packageId,
            signal: task.abort.signal, onEvent: e => {
              if (e.event === 'progress' && Number.isFinite(e.percent)) task.percent = Math.max(0, Math.min(100, e.percent));
            } });
          const staged = result.results?.[0];
          if (staged?.component !== 'control' || staged.status !== 'staged' || staged.changed !== false ||
              staged.identity !== plan.packageId || staged.version !== plan.target) throw new Error(changed);
        } else {
          throw new Error(changed);
        }
        task.state = 'ready';
      })().catch(e => { task.state = 'error'; task.error = e.message; });
    },
    async status() {
      const task = active;
      if (!task) return { state: 'none' };
      const { abort, ...status } = task;
      if (task.state === 'applying') return status;
      try {
        lookup(task.id);
        if (task.state === 'ready') {
          const reason = await busy();
          if (reason) return { ...status, state: task.idle ? 'waiting' : 'error', error: reason };
        }
        return status;
      } catch (e) { return { ...status, state: 'error', error: e.message }; }
    },
    cancel(id) { if (active?.id === id && active.state !== 'applying') { active.abort.abort(); active = undefined; } },
    claim(id) {
      const plan = lookup(id);
      if (active?.id !== id || active.state !== 'ready') throw new Error(changed);
      active.state = 'applying';
      plans.delete(id);
      return plan;
    },
    finish() { active = undefined; },
  };
}

// A failed handoff must leave the running version's recovery record intact.
export function recoveryRecord(directory, component, target) {
  const key = createHash('sha256').update(component + ':' + target).digest('hex');
  return join(directory, 'previous-components-' + key + '.json');
}

/** A local receipt, never a library backup. Store the old selections and
 * effective run configuration before stopping anything. No paths or secrets
 * are sent to the webview or exported in diagnostics. */
export async function saveRecoverySet({ directory, control, plan, snapshot, resume }) {
  const listing = await control.engines();
  if (!Array.isArray(listing?.families)) throw new Error('Could not verify the installed engine selections.');
  const engines = recoveryEngines(listing);
  const record = {
    schema: 1, chatSchema: 1, savedAt: new Date().toISOString(), app: plan.app.current,
    control: control.version, engines, resume, target: plan.target, component: plan.component,
    models: snapshot.installed?.models?.map(({ model, context, kv, drafting, gpuRoles, visionEnabled, resourceProfile }) =>
      ({ model, context, kv, drafting, gpuRoles, visionEnabled, resourceProfile })),
  };
  mkdirSync(directory, { recursive: true });
  const path = recoveryRecord(directory, plan.component, plan.target);
  const temp = path + '.' + randomUUID();
  writeFileSync(temp, JSON.stringify(record), { mode: 0o600, flag: 'wx', flush: true });
  renameSync(temp, path);
}

export function recoveryEngines(listing) {
  return listing.families.map(group => ({
    family: group.family, policy: group.policy, pin: group.pin ?? group.pinned, selected: group.selected, previous: group.previous,
    packages: group.engines?.map(({ folder, version, backend, platform, variant, build_id, active, pinned, identity, previous }) =>
      ({ folder, version, backend, platform, variant, build_id, active, pinned, identity, previous })),
  }));
}
